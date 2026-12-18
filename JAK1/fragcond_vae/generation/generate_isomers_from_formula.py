"""Generate unique, formula-matched JAK1-domain structures."""

import argparse
import csv
import random
import re
import zlib
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger

from ..core.jtnn_vae import JTNNVAE
from ..core.vocab import Vocab
from .fragment_ranker_pipeline import (
    ELEMENTS,
    canonical_formula,
    mol_formula_counts,
    parse_formula,
)
from .fragment_ranker_selector import FragmentRankerSelector


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("formula")
    parser.add_argument("--run", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--vocab", type=Path)
    parser.add_argument("--ranker", type=Path)
    parser.add_argument("--top-k", type=int, default=200)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--beam", type=int, default=16)
    parser.add_argument("--prob-decode", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.samples, args.top_k, args.beam) < 1:
        parser.error("Samples, top-k and beam size must be positive.")
    target = parse_formula(re.sub(r"[\s·.]", "", args.formula))
    formula = canonical_formula(target)
    if not formula:
        parser.error("At least one atom is required.")
    RDLogger.DisableLog("rdApp.*")
    entries = (args.vocab or args.run / "vocab.txt").read_text().split()
    # Archived training checkpoints include PyTorch's version string subclass.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        checkpoint = torch.load(
            args.checkpoint or args.run / "vae.pt", map_location="cpu", weights_only=True
        )
    if checkpoint.get("domain", "JAK1") != "JAK1":
        raise ValueError("Expected a JAK1 VAE checkpoint.")
    if checkpoint.get("vocab", entries) != entries:
        raise ValueError("The vocabulary does not match the VAE checkpoint.")
    model = JTNNVAE(Vocab(entries), 450, 56, 20, 3)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
    model.to(args.device).eval()
    selector = FragmentRankerSelector(
        args.ranker or args.run / "ranker/fragment_ranker.joblib",
        entries,
        cache_dir=args.run / "cache",
    )
    seed = (args.seed + zlib.crc32(formula.encode())) % (2**32)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    combinations, _ = selector.select(dict(zip(ELEMENTS, target)), top_k=args.top_k)
    seen = set()
    output = args.output or args.run / f"{formula}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["formula", "smiles"])
        for counts in combinations:
            for _ in range(args.samples):
                tree = torch.randn(1, model.latent_size, device=args.device)
                graph = torch.randn(1, model.latent_size, device=args.device)
                pred = model.decode(
                    tree, graph, counts, prob_decode=args.prob_decode, tree_beam_size=args.beam
                )
                mol = Chem.MolFromSmiles(pred) if pred else None
                if mol is None or mol_formula_counts(mol, pred) != target:
                    continue
                smi = Chem.MolToSmiles(mol, isomericSmiles=True)
                if smi not in seen:
                    writer.writerow([formula, smi])
                    seen.add(smi)
    print(f"{len(seen)} unique structures written to {output}")


if __name__ == "__main__":
    main()
