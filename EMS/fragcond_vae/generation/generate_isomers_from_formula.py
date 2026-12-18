#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Select H-capped vocabulary fragments by formula and generate isomers."""

import argparse
import csv
import json
import os
import random
import re
import time
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger

from ..core.jtnn_vae import JTNNVAE
from ..core.vocab import Vocab
from ..generation.fragment_ranker_selector import FragmentRankerSelector

RDLogger.DisableLog("rdApp.*")


ELEMENT_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--formula",
        action="append",
        default=None,
        help=(
            "Generate for specific formulas. Repeat this option as needed, e.g. "
            "--formula C2H4N4O6 --formula C3H6N6O6. "
            "If omitted, read --formula-file."
        ),
    )
    parser.add_argument("--formula-file", default=None, help="Optional TXT/CSV formula list")
    parser.add_argument("--formula-column", default="Formula")
    parser.add_argument("--vocab", default="runs/vocab.txt", help="Fragment vocabulary")
    parser.add_argument("--checkpoint", default="runs/vae/checkpoint_final.pt", help="VAE checkpoint")
    parser.add_argument("--fragment-ranker-model", default="runs/ranker/fragment_ranker.joblib")
    parser.add_argument("--fragment-cache-dir", default="runs/cache")
    parser.add_argument("--rank-batch-size", type=int, default=8192)
    parser.add_argument("--output-dir", default="runs/generated")
    parser.add_argument("--output", default="generated_isomers.csv")
    parser.add_argument("--combination-output", default="selected_fragment_combinations.csv")
    parser.add_argument("--summary-output", default="generation_summary.csv")
    parser.add_argument("--combined-output", default="all_generated_isomers.csv")
    parser.add_argument("--combined-combination-output", default="all_fragment_combinations.csv")
    parser.add_argument(
        "--skip-completed",
        dest="skip_completed",
        action="store_true",
        help="Skip formulas already marked status=completed",
    )
    parser.add_argument(
        "--no-skip-completed",
        dest="skip_completed",
        action="store_false",
        help="Regenerate previously completed formulas",
    )
    parser.set_defaults(skip_completed=True)
    parser.add_argument("--hidden_size", type=int, default=450)
    parser.add_argument(
        "--latent_size",
        type=int,
        default=56,
        help="Total latent dimension; must be even to split equally between tree and graph",
    )
    parser.add_argument("--depthT", type=int, default=20, help="Tree message-passing depth")
    parser.add_argument("--depthG", type=int, default=3, help="Molecular graph message-passing depth")
    parser.add_argument("--max-combinations", type=int, default=200)
    search = parser.add_mutually_exclusive_group()
    search.add_argument(
        "--max-search-nodes",
        type=int,
        default=5000,
        help="Maximum search nodes per formula (positive integer, default 5000); rank only combinations found before the limit",
    )
    search.add_argument(
        "--no-search-limit",
        dest="max_search_nodes",
        action="store_const",
        const=None,
        help="Enumerate all valid fragment combinations before ranking, without a node limit",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Bypass the fragment cache for both reads and writes. Also use --no-skip-completed to rerun completed formulas",
    )
    parser.add_argument("--samples-per-combination", type=int, default=10)
    parser.add_argument("--max-generated-per-formula", type=int, default=10000)
    parser.add_argument("--tree-beam-size", type=int, default=5)
    parser.add_argument("--prob-decode", action="store_true")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.max_search_nodes is not None and args.max_search_nodes < 1:
        parser.error("--max-search-nodes must be positive; use --no-search-limit to disable the limit")
    if args.latent_size <= 0 or args.latent_size % 2:
        parser.error("--latent_size must be positive and even")
    if min(args.rank_batch_size, args.max_combinations, args.samples_per_combination,
           args.max_generated_per_formula, args.tree_beam_size) < 1:
        parser.error("Batch size, generation limits and beam size must be positive")
    return args


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_vocab(path):
    with open(path, encoding="utf-8") as handle:
        return [
            line.strip().split()[0]
            for line in handle
            if line.strip() and not line.lstrip().startswith("#")
        ]


def normalize_formula(formula):
    counts = parse_formula(formula)

    order = ["C", "H"] + sorted(element for element in counts if element not in {"C", "H"})

    return "".join(
        element + (str(counts.get(element, 0)) if counts.get(element, 0) != 1 else "")
        for element in order
        if counts.get(element, 0) > 0
    )


def parse_formula(formula):
    text = re.sub(r"[\s·.]", "", str(formula))
    matches = list(ELEMENT_RE.finditer(text))
    if not matches or "".join(x.group(0) for x in matches) != text:
        raise ValueError("Cannot parse formula: %s" % formula)
    counts = Counter()
    for match in matches:
        element = match.group(1)
        count = int(match.group(2) or 1)
        if element not in {"C", "H", "N", "O"} or count < 1:
            raise ValueError(f"Expected a CHNO formula with positive counts: {formula}")
        counts[element] += count
    return dict(counts)


def molecule_counts(mol):
    with_h = Chem.AddHs(Chem.Mol(mol))
    return dict(Counter(atom.GetSymbol() for atom in with_h.GetAtoms()))


def smiles_counts(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return molecule_counts(mol) if mol is not None else None


def read_formulas(args):
    """
    Read target molecular formulas.

    Priority:
    1. If --formula is supplied, use only command-line formulas.
    2. Otherwise read --formula-file.
    3. Raise an error if neither is supplied.
    """
    formulas = []

    if args.formula:
        raw_formulas = [args.formula] if isinstance(args.formula, str) else args.formula
        formulas.extend(
            str(formula).strip()
            for formula in raw_formulas
            if formula is not None and str(formula).strip()
        )

    elif args.formula_file:
        path = args.formula_file

        if Path(path).suffix.lower() != ".csv":
            with open(path, encoding="utf-8-sig") as handle:
                formulas.extend(
                    line.split()[0] for line in handle
                    if line.strip() and not line.lstrip().startswith("#")
                )
        else:
            last_decode_error = None

            for encoding in ("utf-8-sig", "gb18030"):
                try:
                    with open(
                        path,
                        newline="",
                        encoding=encoding,
                    ) as handle:
                        reader = csv.DictReader(handle)

                        if args.formula_column not in (reader.fieldnames or []):
                            raise KeyError(
                                "CSV column not found: %s; available columns: %s"
                                % (
                                    args.formula_column,
                                    reader.fieldnames or [],
                                )
                            )

                        csv_formulas = [
                            row[args.formula_column].strip()
                            for row in reader
                            if row.get(args.formula_column) and row[args.formula_column].strip()
                        ]

                    formulas.extend(csv_formulas)

                    if encoding != "utf-8-sig":
                        print(
                            "[Input] Read %s using %s encoding" % (path, encoding),
                            flush=True,
                        )

                    break

                except UnicodeDecodeError as exc:
                    last_decode_error = exc

            else:
                raise UnicodeError(
                    "Cannot decode CSV as UTF-8-SIG or GB18030: "
                    "%s; last error: %s" % (path, last_decode_error)
                )

    if not formulas:
        raise ValueError("Supply target formulas with --formula or --formula-file")

    return list(dict.fromkeys(normalize_formula(formula) for formula in formulas))


def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                checkpoint = value
                break
    if not isinstance(checkpoint, dict):
        raise TypeError("No state_dict found in checkpoint")
    return {
        key[7:] if key.startswith("module.") else key: value for key, value in checkpoint.items()
    }


def load_model(args, vocab_smiles):
    vocab = Vocab(vocab_smiles)
    model = JTNNVAE(
        vocab,
        args.hidden_size,
        args.latent_size,
        args.depthT,
        args.depthG,
    )
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    if isinstance(checkpoint, dict) and checkpoint.get("domain", "EMS") != "EMS":
        raise ValueError("Expected an EMS VAE checkpoint.")
    if isinstance(checkpoint, dict) and checkpoint.get("vocab", vocab.vocab) != vocab.vocab:
        raise ValueError("Vocabulary entries or order differ from the EMS checkpoint.")
    model.load_state_dict(extract_state_dict(checkpoint), strict=True)
    model.to(torch.device(args.device))
    model.eval()
    return model, vocab


def select_fragment_combinations(
    target_counts,
    fragment_counts,
    min_fragments,
    max_fragments,
    max_combinations,
    max_search_nodes,
):
    """Enumerate vocab multisets satisfying capped_sum - 2H*(k-1)=target."""
    elements = sorted(
        set(target_counts).union(element for counts in fragment_counts for element in counts)
    )
    combinations = []
    search_nodes = 0

    for n_fragments in range(min_fragments, max_fragments + 1):
        required = dict(target_counts)
        required["H"] = required.get("H", 0) + 2 * (n_fragments - 1)

        candidates = []
        for wid, counts in enumerate(fragment_counts):
            if any(counts.get(element, 0) > required.get(element, 0) for element in elements):
                continue
            if any(
                counts.get(element, 0) > 0 and target_counts.get(element, 0) == 0
                for element in counts
                if element != "H"
            ):
                continue
            candidates.append(wid)

        # Larger fragments first reaches useful solutions earlier.
        candidates.sort(
            key=lambda wid: (
                -sum(count for element, count in fragment_counts[wid].items() if element != "H"),
                wid,
            )
        )

        dead_states = set()

        def dfs(start, left, remaining, chosen):
            nonlocal search_nodes
            search_nodes += 1
            if search_nodes > max_search_nodes:
                return False
            if len(combinations) >= max_combinations:
                return True
            if left == 0:
                if all(value == 0 for value in remaining.values()):
                    combinations.append(dict(Counter(chosen)))
                    return True
                return False
            if not candidates:
                return False

            state = (
                start,
                left,
                tuple(remaining.get(element, 0) for element in elements),
            )
            if state in dead_states:
                return False

            found = False
            for pos in range(start, len(candidates)):
                wid = candidates[pos]
                counts = fragment_counts[wid]
                if any(counts.get(element, 0) > remaining.get(element, 0) for element in elements):
                    continue
                new_remaining = {
                    element: remaining.get(element, 0) - counts.get(element, 0)
                    for element in elements
                }
                if dfs(pos, left - 1, new_remaining, chosen + [wid]):
                    found = True
                if len(combinations) >= max_combinations:
                    return True
                if search_nodes > max_search_nodes:
                    break
            if not found:
                dead_states.add(state)
            return found

        dfs(0, n_fragments, required, [])
        if len(combinations) >= max_combinations or search_nodes > max_search_nodes:
            break

    return combinations, search_nodes


def canonical_and_counts(smiles):
    if not smiles:
        return None, None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None
    return (
        Chem.MolToSmiles(
            mol,
            canonical=True,
            isomericSmiles=True,
            kekuleSmiles=True,
        ),
        molecule_counts(mol),
    )


GENERATED_FIELDS = [
    "target_formula",
    "smiles",
    "combination_id",
    "sample_id",
    "fragment_count",
    "frag_batch",
    "fragments",
]
COMBINATION_FIELDS = [
    "target_formula",
    "combination_id",
    "fragment_count",
    "frag_batch",
    "fragments",
]
SUMMARY_FIELDS = [
    "formula_index",
    "target_formula",
    "status",
    "fragment_combinations",
    "search_nodes",
    "generated_isomers",
    "elapsed_seconds",
    "error",
    "result_file",
]


def safe_formula_name(formula):
    name = re.sub(r"[^A-Za-z0-9_.+-]+", "_", str(formula)).strip("._")
    return name or "unknown_formula"


def write_csv_atomic(path, rows, fieldnames):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def read_csv_rows(path):
    path = Path(path)
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_formula_summary(path, summary):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def main():
    args = parse_args()
    seed_everything(args.seed)
    generation_mode = "single" if args.formula else "batch"
    formulas = read_formulas(args)
    raw_vocab_smiles = read_vocab(args.vocab)
    model, vocab = load_model(args, raw_vocab_smiles)

    # Vocab.__init__ may canonicalize and deduplicate the text vocabulary.
    # All formula selection must therefore use the final model vocabulary,
    # otherwise raw line numbers are not valid decoder word IDs.
    vocab_smiles = [vocab.get_smiles(wid) for wid in range(vocab.size())]
    fragment_selector = FragmentRankerSelector(
        model_path=args.fragment_ranker_model,
        vae_vocab_smiles=vocab_smiles,
        cache_dir=args.fragment_cache_dir,
        batch_size=args.rank_batch_size,
    )
    fragment_counts = [smiles_counts(smiles) for smiles in vocab_smiles]
    if any(counts is None for counts in fragment_counts):
        bad = [vocab_smiles[i] for i, x in enumerate(fragment_counts) if x is None]
        raise ValueError("Invalid vocabulary fragments: %s" % bad[:10])

    print(
        "Vocabulary lines=%d, model vocabulary size=%d" % (len(raw_vocab_smiles), vocab.size()),
        flush=True,
    )
    device = torch.device(args.device)
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    generated_rows = []
    combination_rows = []
    summary_rows = []

    for formula_index, formula in enumerate(formulas, 1):
        formula_dir = output_root / safe_formula_name(formula)
        formula_dir.mkdir(parents=True, exist_ok=True)
        if generation_mode == "single":
            file_prefix = safe_formula_name(formula) + "_single"
            generated_filename = file_prefix + "_generated_isomers.csv"
            combination_filename = file_prefix + "_fragment_combinations.csv"
            summary_filename = file_prefix + "_summary.json"
        else:
            generated_filename = Path(args.output).name
            combination_filename = Path(args.combination_output).name
            summary_filename = "formula_summary.json"

        generated_path = formula_dir / generated_filename
        combination_path = formula_dir / combination_filename
        summary_path = formula_dir / summary_filename

        if args.skip_completed and summary_path.is_file():
            try:
                old_summary = json.loads(summary_path.read_text(encoding="utf-8"))
                if (
                    old_summary.get("status") == "completed"
                    and generated_path.is_file()
                    and combination_path.is_file()
                ):
                    print(
                        "[%d/%d] %s: already completed, skipping" % (formula_index, len(formulas), formula),
                        flush=True,
                    )
                    old_summary["formula_index"] = formula_index
                    summary_rows.append(old_summary)
                    generated_rows.extend(read_csv_rows(generated_path))
                    combination_rows.extend(read_csv_rows(combination_path))
                    combined_output = (
                        output_root / "single_generated_formula_isomers.csv"
                        if generation_mode == "single"
                        else output_root / args.combined_output
                    )
                    combined_combination_output = (
                        output_root / "single_selected_fragment_combinations.csv"
                        if generation_mode == "single"
                        else output_root / args.combined_combination_output
                    )
                    run_summary_output = (
                        output_root / "single_generation_summary.csv"
                        if generation_mode == "single"
                        else output_root / args.summary_output
                    )
                    write_csv_atomic(
                        combined_output,
                        generated_rows,
                        GENERATED_FIELDS,
                    )
                    write_csv_atomic(
                        combined_combination_output,
                        combination_rows,
                        COMBINATION_FIELDS,
                    )
                    write_csv_atomic(
                        run_summary_output,
                        summary_rows,
                        SUMMARY_FIELDS,
                    )
                    continue
            except Exception:
                pass

        formula_started = time.perf_counter()
        formula_generated = []
        formula_combinations = []
        search_nodes = 0
        try:
            # Stable per-formula seed: resuming or reordering inputs gives the
            # same random stream for a given formula.
            formula_seed = (args.seed + zlib.crc32(formula.encode("utf-8"))) % (2**32)
            seed_everything(formula_seed)
            target_counts = parse_formula(formula)
            combinations, rank_info = fragment_selector.select(
                target_counts,
                top_k=args.max_combinations,
                max_search_nodes=args.max_search_nodes,
                use_cache=not args.no_cache,
            )

            search_nodes = rank_info["search_nodes"]
            if rank_info["search_truncated"]:
                if not combinations:
                    raise RuntimeError(
                        f"Reached the search limit of {search_nodes} nodes without a valid combination; increase --max-search-nodes"
                    )
                print(
                    f"{formula}: reached the limit of {search_nodes} search nodes; ranking only combinations found so far", flush=True
                )

            print(
                "[%d/%d] %s: found %d valid combinations; using %s to select the top %d"
                % (
                    formula_index,
                    len(formulas),
                    formula,
                    rank_info["complete_candidate_count"],
                    rank_info["ranking_method"],
                    len(combinations),
                ),
                flush=True,
            )
            print(
                "[%d/%d] %s: found %d fragment combinations in %d search nodes"
                % (formula_index, len(formulas), formula, len(combinations), search_nodes),
                flush=True,
            )

            seen = set()
            for combination_id, frag_batch in enumerate(combinations, 1):
                fragment_list = [
                    vocab.get_smiles(wid)
                    for wid, count in sorted(frag_batch.items())
                    for _ in range(count)
                ]
                formula_combinations.append(
                    {
                        "target_formula": formula,
                        "combination_id": combination_id,
                        "fragment_count": sum(frag_batch.values()),
                        "frag_batch": json.dumps(frag_batch, ensure_ascii=False),
                        "fragments": json.dumps(fragment_list, ensure_ascii=False),
                    }
                )

                for sample_id in range(1, args.samples_per_combination + 1):
                    try:
                        z_tree = torch.randn(1, model.latent_size, device=device)
                        z_mol = torch.randn(1, model.latent_size, device=device)
                        with torch.no_grad():
                            prediction = model.decode(
                                z_tree,
                                z_mol,
                                frag_batch,
                                prob_decode=args.prob_decode,
                                tree_beam_size=args.tree_beam_size,
                            )
                        canonical, counts = canonical_and_counts(prediction)
                    except Exception as exc:
                        print(
                            "  combination=%d sample=%d failed: %s: %s"
                            % (combination_id, sample_id, type(exc).__name__, exc),
                            flush=True,
                        )
                        continue

                    if canonical is None or counts != target_counts or canonical in seen:
                        continue
                    seen.add(canonical)
                    formula_generated.append(
                        {
                            "target_formula": formula,
                            "smiles": canonical,
                            "combination_id": combination_id,
                            "sample_id": sample_id,
                            "fragment_count": sum(frag_batch.values()),
                            "frag_batch": json.dumps(frag_batch, ensure_ascii=False),
                            "fragments": json.dumps(fragment_list, ensure_ascii=False),
                        }
                    )
                    if len(seen) >= args.max_generated_per_formula:
                        break
                if len(seen) >= args.max_generated_per_formula:
                    break

            write_csv_atomic(generated_path, formula_generated, GENERATED_FIELDS)
            write_csv_atomic(combination_path, formula_combinations, COMBINATION_FIELDS)
            elapsed_seconds = time.perf_counter() - formula_started
            summary = {
                "formula_index": formula_index,
                "target_formula": formula,
                "status": "completed",
                "fragment_combinations": len(combinations),
                "search_nodes": search_nodes,
                "generated_isomers": len(formula_generated),
                "elapsed_seconds": round(elapsed_seconds, 3),
                "error": "",
                "result_file": str(generated_path.resolve()),
            }
            write_formula_summary(summary_path, summary)
            print(
                "%s: generated %d unique isomers in %.3f seconds"
                % (formula, len(formula_generated), elapsed_seconds),
                flush=True,
            )
        except Exception as exc:
            elapsed_seconds = time.perf_counter() - formula_started
            summary = {
                "formula_index": formula_index,
                "target_formula": formula,
                "status": "failed",
                "fragment_combinations": len(formula_combinations),
                "search_nodes": search_nodes,
                "generated_isomers": 0,
                "elapsed_seconds": round(elapsed_seconds, 3),
                "error": "%s: %s" % (type(exc).__name__, exc),
                "result_file": str(generated_path.resolve()),
            }
            write_formula_summary(summary_path, summary)
            print(
                "%s: failed after %.3f seconds: %s" % (formula, elapsed_seconds, summary["error"]),
                flush=True,
            )
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        generated_rows.extend(formula_generated)
        combination_rows.extend(formula_combinations)
        summary_rows.append(summary)
        # Persist progress after every formula, not only at normal program exit.
        combined_output = (
            output_root / "single_generated_formula_isomers.csv"
            if generation_mode == "single"
            else output_root / args.combined_output
        )
        combined_combination_output = (
            output_root / "single_selected_fragment_combinations.csv"
            if generation_mode == "single"
            else output_root / args.combined_combination_output
        )
        run_summary_output = (
            output_root / "single_generation_summary.csv"
            if generation_mode == "single"
            else output_root / args.summary_output
        )
        write_csv_atomic(combined_output, generated_rows, GENERATED_FIELDS)
        write_csv_atomic(
            combined_combination_output,
            combination_rows,
            COMBINATION_FIELDS,
        )
        write_csv_atomic(run_summary_output, summary_rows, SUMMARY_FIELDS)

    print("Batch output directory:", output_root)
    print("Generation mode:", "command line" if generation_mode == "single" else "batch file")
    print("Combined results:", combined_output)
    print("Run summary:", run_summary_output)
    if any(row["status"] == "failed" for row in summary_rows):
        raise SystemExit("One or more formulas failed. See the run summary for details.")


if __name__ == "__main__":
    main()
