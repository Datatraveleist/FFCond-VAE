"""Build the JAK1 fragment vocabulary and SMILES-to-fragments mapping."""

import argparse
import json
from collections import Counter
from pathlib import Path

from rdkit import Chem, RDLogger

from ..core.mol_tree import MolTree
from ..core.vocab import Vocab


def build_vocab(source, output, mapping_path):
    mapping = {}
    counts = Counter()
    for smi in source.read_text(encoding="utf-8").split():
        fragments = [node.smiles for node in MolTree(smi).nodes]
        mapping[smi] = fragments
        counts.update(fragments)
    # The original ordering determines the rows of the embedding matrix.
    entries = sorted(counts, key=lambda s: (-Chem.MolFromSmiles(s).GetNumAtoms(), -counts[s], s))
    vocab = Vocab(entries)
    if vocab.size() != len(entries):
        raise ValueError("Vocabulary normalization merged entries. Check RDKit version.")
    output.parent.mkdir(parents=True, exist_ok=True)
    mapping_path.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(entries) + "\n", encoding="utf-8")
    mapping_path.write_text(json.dumps(mapping), encoding="utf-8")
    return vocab, mapping


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--input", type=Path, default=Path("data/data.txt"))
    parser.add_argument("-o", "--output", type=Path, default=Path("runs/vocab.txt"))
    parser.add_argument("--smiles2frags", type=Path, default=Path("runs/smiles2frags.json"))
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")
    vocab, mapping = build_vocab(args.input, args.output, args.smiles2frags)
    print(f"{len(mapping)} molecules, {vocab.size()} fragments")


if __name__ == "__main__":
    main()
