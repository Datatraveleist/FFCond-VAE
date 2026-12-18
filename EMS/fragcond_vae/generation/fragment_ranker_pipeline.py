#!/usr/bin/env python3
"""Exhaustive fragment enumeration and LambdaRank scoring for CHNO formulas.

Inputs
----
1. vocab.txt: one fragment SMILES per line.
2. smiles2frags.json: {molecule SMILES: [fragment SMILES, ...]}.

Subcommands
------
audit : Check the vocabulary, reference combinations and formula conservation.
train : Split by formula and train LambdaRank on all positives and sampled negatives.
rank  : Enumerate a CHNO formula and return the top K by model or rule score.

Exhaustive enumeration
--------------
Enumerate unordered multisets of vocabulary fragments satisfying the equations below.
Each fragment has a heavy atom, and interfragment bonds are single bonds forming a tree:

    sum(C_i) = C_target
    sum(N_i) = N_target
    sum(O_i) = O_target
    sum(H_i) - 2 * (K - 1) = H_target

K is the total number of fragments. Nondecreasing vocabulary indices ensure that
[A, A, B] and [A, B, A] count only once. Memoization caches only whether a valid
suffix exists, preserving distinct combinations reached through different prefixes.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import heapq
import json
import math
import os
import random
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Iterator, Sequence

import joblib
import numpy as np

try:
    from rdkit import Chem, rdBase
    from rdkit.Chem import rdMolDescriptors
except ImportError as exc:
    raise SystemExit("RDKit is required. Install it with: conda install -c conda-forge rdkit") from exc


ELEMENTS = ("C", "H", "N", "O")
FORMULA_PATTERN = re.compile(r"([A-Z][a-z]?)(\d*)")
FEATURE_NAMES = [
    "target_C",
    "target_H",
    "target_N",
    "target_O",
    "fragment_count",
    "unique_fragment_count",
    "repeat_count",
    "max_multiplicity",
    "mean_heavy_atoms",
    "min_heavy_atoms",
    "max_heavy_atoms",
    "std_heavy_atoms",
    "mean_rings",
    "max_rings",
    "mean_aromatic_atoms",
    "mean_attach_capacity",
    "min_attach_capacity",
    "max_attach_capacity",
    "required_tree_degree",
    "capacity_slack",
    "zero_capacity_count",
    "leaf_capacity_count",
    "connectivity_feasible",
    "sum_log_occurrence",
    "mean_log_occurrence",
    "min_log_occurrence",
    "sum_log_document_frequency",
    "mean_log_document_frequency",
    "rare_fragment_count",
    "unseen_fragment_count",
    "mean_pair_cooccurrence",
    "min_pair_cooccurrence",
    "max_pair_cooccurrence",
    "mean_pair_pmi",
    "min_pair_pmi",
    "max_pair_pmi",
    "unseen_pair_fraction",
]


@dataclass(frozen=True)
class FragmentInfo:
    index: int
    smiles: str
    formula: tuple[int, int, int, int]  # C, H, N, O
    heavy_atoms: int
    rings: int
    aromatic_atoms: int
    attach_capacity: int


@dataclass
class FrequencyStats:
    molecule_count: int
    occurrence: list[int]
    document_frequency: list[int]
    pair_document_frequency: dict[tuple[int, int], int]


def canonical_formula(counts: Sequence[int]) -> str:
    return "".join(f"{e}{n if n != 1 else ''}" for e, n in zip(ELEMENTS, counts) if n)


def parse_formula(text: str) -> tuple[int, int, int, int]:
    """Parse a formula containing only C, H, N and O."""
    text = text.strip()
    tokens = FORMULA_PATTERN.findall(text)
    if not tokens or "".join(e + n for e, n in tokens) != text:
        raise ValueError(f"Cannot parse molecular formula: {text!r}")
    counts: Counter[str] = Counter()
    for element, number in tokens:
        if element not in ELEMENTS:
            raise ValueError(f"Only CHNO formulas are supported; found {element} in {text}")
        counts[element] += int(number or 1)
    return tuple(counts[e] for e in ELEMENTS)


def mol_formula_counts(mol: Chem.Mol, source: str) -> tuple[int, int, int, int]:
    """Count atoms after adding explicit hydrogens to include implicit hydrogens."""
    with_h = Chem.AddHs(mol)
    counts = Counter(atom.GetSymbol() for atom in with_h.GetAtoms())
    unsupported = sorted(set(counts) - set(ELEMENTS))
    if unsupported:
        raise ValueError(f"{source} contains elements outside CHNO: {unsupported}")
    return tuple(counts[e] for e in ELEMENTS)


def read_vocab(path: Path) -> list[str]:
    vocab = [
        line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()
    ]
    if not vocab:
        raise ValueError(f"Empty vocabulary: {path}")
    duplicates = [s for s, n in Counter(vocab).items() if n > 1]
    if duplicates:
        raise ValueError(f"Duplicate vocabulary entries, for example: {duplicates[:5]}")
    return vocab


def build_fragment_info(vocab: Sequence[str]) -> list[FragmentInfo]:
    infos: list[FragmentInfo] = []
    for index, smiles in enumerate(vocab):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Cannot parse vocabulary line {index + 1}: {smiles}")
        formula = mol_formula_counts(mol, f"fragment {smiles}")
        heavy = sum(formula[i] for i in (0, 2, 3))
        if heavy <= 0:
            raise ValueError(f"Each fragment must have at least one heavy atom: {smiles}")
        infos.append(
            FragmentInfo(
                index=index,
                smiles=smiles,
                formula=formula,
                heavy_atoms=heavy,
                rings=int(rdMolDescriptors.CalcNumRings(mol)),
                aromatic_atoms=sum(atom.GetIsAromatic() for atom in mol.GetAtoms()),
                attach_capacity=formula[1],
            )
        )
    return infos


def combo_formula(
    combo: Sequence[int], fragments: Sequence[FragmentInfo]
) -> tuple[int, int, int, int]:
    total = [0, 0, 0, 0]
    for index in combo:
        for j, value in enumerate(fragments[index].formula):
            total[j] += value
    if combo:
        total[1] -= 2 * (len(combo) - 1)
    return tuple(total)


def connectivity_feasible(combo: Sequence[int], fragments: Sequence[FragmentInfo]) -> bool:
    """Check whether a tree degree sequence can satisfy all fragment connection limits."""
    k = len(combo)
    if k <= 1:
        return True
    capacities = [min(fragments[i].attach_capacity, k - 1) for i in combo]
    return min(capacities, default=0) >= 1 and sum(capacities) >= 2 * (k - 1)


def load_mapping(
    mapping_path: Path,
    vocab: Sequence[str],
    fragments: Sequence[FragmentInfo],
) -> tuple[list[dict], dict[str, set[tuple[int, ...]]], dict[str, int]]:
    raw = json.loads(mapping_path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError("smiles2frags.json must contain a JSON object: {SMILES: [fragment, ...]}")
    index = {smiles: i for i, smiles in enumerate(vocab)}
    records: list[dict] = []
    formula_to_true: dict[str, set[tuple[int, ...]]] = defaultdict(set)
    errors: list[str] = []
    skipped_disconnected = 0

    for molecule_smiles, frag_smiles in raw.items():
        mol = Chem.MolFromSmiles(molecule_smiles)
        if mol is None:
            errors.append(f"Cannot parse molecule: {molecule_smiles}")
            continue
        if len(Chem.GetMolFrags(mol)) != 1:
            skipped_disconnected += 1
            continue
        if not isinstance(frag_smiles, list) or not frag_smiles:
            errors.append(f"Empty or malformed fragment list: {molecule_smiles}")
            continue
        missing = [s for s in frag_smiles if s not in index]
        if missing:
            errors.append(f"Vocabulary missing {missing[:3]} for {molecule_smiles}")
            continue

        target = mol_formula_counts(mol, f"molecule {molecule_smiles}")
        combo = tuple(sorted(index[s] for s in frag_smiles))
        reconstructed = combo_formula(combo, fragments)
        if reconstructed != target:
            errors.append(
                f"Formula mismatch: molecule={molecule_smiles}, target={canonical_formula(target)}, "
                f"from_fragments={canonical_formula(reconstructed)}, fragments={frag_smiles}"
            )
            continue
        formula = canonical_formula(target)
        records.append({"smiles": molecule_smiles, "formula": formula, "combo": combo})
        formula_to_true[formula].add(combo)

    if errors:
        preview = "\n".join(errors[:10])
        raise ValueError(f"Data validation failed with {len(errors)} errors:\n{preview}")
    return records, formula_to_true, {"skipped_disconnected_molecules": skipped_disconnected}


class SearchLimitReached(Exception):
    """Stop searching this formula without caching partial results."""


class ExactEnumerator:
    """Enumerate unordered fragment multisets using memoized reachability."""

    def __init__(
        self,
        fragments: Sequence[FragmentInfo],
        require_connectivity: bool = False,
        max_search_nodes: int | None = None,
    ):
        if max_search_nodes is not None and max_search_nodes < 1:
            raise ValueError("max_search_nodes must be positive")
        self.max_search_nodes = max_search_nodes
        self.fragments = fragments
        self.require_connectivity = require_connectivity
        self.states_visited = 0

    def enumerate_formula(
        self,
        target: tuple[int, int, int, int],
        order_seed: int | None = None,
    ) -> Iterator[tuple[int, ...]]:
        initial_states = self.states_visited
        c_t, h_t, n_t, o_t = target
        target_heavy = c_t + n_t + o_t
        eligible = [
            f
            for f in self.fragments
            if f.formula[0] <= c_t and f.formula[2] <= n_t and f.formula[3] <= o_t
        ]
        if order_seed is not None:
            random.Random(order_seed).shuffle(eligible)
        if not eligible:
            return

        min_heavy = min(f.heavy_atoms for f in eligible)
        max_k = target_heavy // min_heavy
        vectors = [f.formula for f in eligible]
        m = len(eligible)

        suffix_min = [[0] * 4 for _ in range(m)]
        suffix_max = [[0] * 4 for _ in range(m)]
        suffix_min[-1] = list(vectors[-1])
        suffix_max[-1] = list(vectors[-1])
        for pos in range(m - 2, -1, -1):
            suffix_min[pos] = [min(vectors[pos][d], suffix_min[pos + 1][d]) for d in range(4)]
            suffix_max[pos] = [max(vectors[pos][d], suffix_max[pos + 1][d]) for d in range(4)]

        for k in range(1, max_k + 1):
            raw_h_target = h_t + 2 * (k - 1)
            remaining0 = (c_t, raw_h_target, n_t, o_t)

            @lru_cache(maxsize=None)
            def can_complete(start: int, c: int, h: int, n: int, o: int, left: int) -> bool:
                if (
                    self.max_search_nodes is not None
                    and self.states_visited - initial_states >= self.max_search_nodes
                ):
                    raise SearchLimitReached
                self.states_visited += 1
                rem = (c, h, n, o)
                if left == 0:
                    return rem == (0, 0, 0, 0)
                if start >= m or min(rem) < 0:
                    return False
                for d in range(4):
                    if rem[d] < left * suffix_min[start][d] or rem[d] > left * suffix_max[start][d]:
                        return False
                for pos in range(start, m):
                    vec = vectors[pos]
                    if all(vec[d] <= rem[d] for d in range(4)):
                        nxt = tuple(rem[d] - vec[d] for d in range(4))
                        if can_complete(pos, *nxt, left - 1):
                            return True
                return False

            if not can_complete(0, *remaining0, k):
                continue

            chosen: list[int] = []

            def emit(
                start: int, rem: tuple[int, int, int, int], left: int
            ) -> Iterator[tuple[int, ...]]:
                if left == 0:
                    if rem == (0, 0, 0, 0):
                        combo = tuple(sorted(chosen))
                        if not self.require_connectivity or connectivity_feasible(
                            combo, self.fragments
                        ):
                            yield combo
                    return
                for pos in range(start, m):
                    vec = vectors[pos]
                    if not all(vec[d] <= rem[d] for d in range(4)):
                        continue
                    nxt = tuple(rem[d] - vec[d] for d in range(4))
                    if not can_complete(pos, *nxt, left - 1):
                        continue
                    chosen.append(eligible[pos].index)
                    yield from emit(pos, nxt, left - 1)
                    chosen.pop()

            yield from emit(0, remaining0, k)


def vocab_fingerprint(vocab: Sequence[str], require_connectivity: bool) -> str:
    payload = "\n".join(vocab) + f"\nconnectivity={int(require_connectivity)}\nversion=1"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def cached_candidates(
    formula: str,
    enumerator: ExactEnumerator,
    vocab_hash: str,
    cache_dir: Path,
) -> Iterator[tuple[int, ...]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{formula}_{vocab_hash}.jsonl.gz"
    if path.exists():
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            meta = json.loads(next(handle))
            if meta.get("formula") != formula or meta.get("vocab_hash") != vocab_hash:
                raise ValueError(f"Candidate cache metadata mismatch: {path}")
            for line in handle:
                yield tuple(json.loads(line))
        return

    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    target = parse_formula(formula)
    try:
        with gzip.open(temporary, "wt", encoding="utf-8") as handle:
            handle.write(json.dumps({"formula": formula, "vocab_hash": vocab_hash}) + "\n")
            for combo in enumerator.enumerate_formula(target):
                handle.write(json.dumps(combo, separators=(",", ":")) + "\n")
                yield combo
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def split_formulas(
    formulas: Sequence[str], seed: int, train_ratio: float, val_ratio: float
) -> dict[str, str]:
    unique = sorted(set(formulas))
    if len(unique) < 3:
        raise ValueError("A train/validation/test split requires at least three distinct formulas.")
    rng = random.Random(seed)
    rng.shuffle(unique)
    n = len(unique)
    n_train = max(1, int(n * train_ratio))
    n_val = max(1, int(n * val_ratio))
    if n_train + n_val >= n:
        n_train, n_val = n - 2, 1
    result = {}
    for i, formula in enumerate(unique):
        result[formula] = (
            "train" if i < n_train else "validation" if i < n_train + n_val else "test"
        )
    return result


def build_frequency_stats(records: Sequence[dict], vocab_size: int) -> FrequencyStats:
    occurrence = np.zeros(vocab_size, dtype=np.int64)
    document = np.zeros(vocab_size, dtype=np.int64)
    pair_document: Counter[tuple[int, int]] = Counter()
    for record in records:
        combo = record["combo"]
        counts = Counter(combo)
        for index, count in counts.items():
            occurrence[index] += count
            document[index] += 1
        unique = sorted(counts)
        for i, j in combinations(unique, 2):
            pair_document[(i, j)] += 1
        for i, count in counts.items():
            if count >= 2:
                pair_document[(i, i)] += 1
    return FrequencyStats(
        molecule_count=len(records),
        occurrence=occurrence.tolist(),
        document_frequency=document.tolist(),
        pair_document_frequency=dict(pair_document),
    )


def pair_key(i: int, j: int) -> tuple[int, int]:
    return (i, j) if i <= j else (j, i)


def candidate_features(
    formula: tuple[int, int, int, int],
    combo: Sequence[int],
    fragments: Sequence[FragmentInfo],
    stats: FrequencyStats,
) -> np.ndarray:
    counts = Counter(combo)
    k = len(combo)
    unique_count = len(counts)
    multiplicities = list(counts.values())
    selected = [fragments[i] for i in combo]
    heavy = np.array([f.heavy_atoms for f in selected], dtype=float)
    rings = np.array([f.rings for f in selected], dtype=float)
    aromatic = np.array([f.aromatic_atoms for f in selected], dtype=float)
    capacity = np.array([f.attach_capacity for f in selected], dtype=float)
    occurrence = np.array([stats.occurrence[i] for i in combo], dtype=float)
    document = np.array([stats.document_frequency[i] for i in combo], dtype=float)

    pair_counts: list[float] = []
    pair_pmi: list[float] = []
    n_docs = max(stats.molecule_count, 1)
    alpha = 1.0
    for a in range(k):
        for b in range(a + 1, k):
            i, j = combo[a], combo[b]
            co = float(stats.pair_document_frequency.get(pair_key(i, j), 0))
            pair_counts.append(co)
            p_i = (stats.document_frequency[i] + alpha) / (n_docs + 2 * alpha)
            p_j = (stats.document_frequency[j] + alpha) / (n_docs + 2 * alpha)
            p_ij = (co + alpha) / (n_docs + 2 * alpha)
            pair_pmi.append(math.log(p_ij / (p_i * p_j)))

    if pair_counts:
        pc = np.asarray(pair_counts)
        pp = np.asarray(pair_pmi)
        pair_values = [
            pc.mean(),
            pc.min(),
            pc.max(),
            pp.mean(),
            pp.min(),
            pp.max(),
            np.mean(pc == 0),
        ]
    else:
        pair_values = [0.0] * 7

    required_degree = 2 * max(k - 1, 0)
    capped_capacity = np.minimum(capacity, max(k - 1, 0)) if k > 1 else capacity
    feasible = connectivity_feasible(combo, fragments)
    values = [
        *map(float, formula),
        float(k),
        float(unique_count),
        float(k - unique_count),
        float(max(multiplicities, default=0)),
        heavy.mean(),
        heavy.min(),
        heavy.max(),
        heavy.std(),
        rings.mean(),
        rings.max(),
        aromatic.mean(),
        capacity.mean(),
        capacity.min(),
        capacity.max(),
        float(required_degree),
        float(capped_capacity.sum() - required_degree),
        float(np.sum(capacity == 0)),
        float(np.sum(capacity == 1)),
        float(feasible),
        float(np.log1p(occurrence).sum()),
        float(np.log1p(occurrence).mean()),
        float(np.log1p(occurrence).min()),
        float(np.log1p(document).sum()),
        float(np.log1p(document).mean()),
        float(np.sum(document <= 5)),
        float(np.sum(document == 0)),
        *map(float, pair_values),
    ]
    result = np.asarray(values, dtype=np.float32)
    if result.size != len(FEATURE_NAMES):
        raise RuntimeError(f"Feature count mismatch: {result.size} != {len(FEATURE_NAMES)}")
    return result


def rule_score(features: np.ndarray) -> np.ndarray:
    idx = {name: i for i, name in enumerate(FEATURE_NAMES)}
    return (
        features[:, idx["mean_log_document_frequency"]]
        + 0.5 * features[:, idx["mean_pair_pmi"]]
        - 2.0 * features[:, idx["unseen_pair_fraction"]]
        - 0.25 * features[:, idx["unseen_fragment_count"]]
        + 0.10 * features[:, idx["connectivity_feasible"]]
        - 0.02 * features[:, idx["fragment_count"]]
    )


def build_rank_matrix(
    formulas: Sequence[str],
    formula_to_true: dict[str, set[tuple[int, ...]]],
    fragments: Sequence[FragmentInfo],
    stats: FrequencyStats,
    enumerator: ExactEnumerator,
    vocab_hash: str,
    cache_dir: Path,
    max_negatives_per_formula: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, list[int], list[str], list[tuple[int, ...]]]:
    x_rows: list[np.ndarray] = []
    labels: list[int] = []
    groups: list[int] = []
    row_formulas: list[str] = []
    row_combos: list[tuple[int, ...]] = []

    ordered_formulas = sorted(formulas, key=lambda value: (sum(parse_formula(value)), value))
    for number, formula in enumerate(ordered_formulas, start=1):
        true_combos = formula_to_true[formula]
        start = len(labels)
        target = parse_formula(formula)
        positives = 0
        negatives = 0

        if max_negatives_per_formula > 0:
            for combo in sorted(true_combos):
                if combo_formula(combo, fragments) != target:
                    raise RuntimeError(f"Reference combination does not match formula: {formula}, {combo}")
                if enumerator.require_connectivity and not connectivity_feasible(combo, fragments):
                    raise RuntimeError(f"Reference combination violates connectivity limits: {formula}, {combo}")
                x_rows.append(candidate_features(target, combo, fragments, stats))
                labels.append(1)
                positives += 1
                row_formulas.append(formula)
                row_combos.append(combo)

            order_seed = int(
                hashlib.sha256(f"{seed}:{formula}".encode("utf-8")).hexdigest()[:16], 16
            )
            for combo in enumerator.enumerate_formula(target, order_seed=order_seed):
                if combo in true_combos:
                    continue
                x_rows.append(candidate_features(target, combo, fragments, stats))
                labels.append(0)
                negatives += 1
                row_formulas.append(formula)
                row_combos.append(combo)
                if negatives >= max_negatives_per_formula:
                    break
        else:
            for combo in cached_candidates(formula, enumerator, vocab_hash, cache_dir):
                x_rows.append(candidate_features(target, combo, fragments, stats))
                label = int(combo in true_combos)
                labels.append(label)
                positives += label
                negatives += int(not label)
                row_formulas.append(formula)
                row_combos.append(combo)
                current_size = len(labels) - start
                if current_size % 100_000 == 0:
                    print(
                        f"[{number}/{len(ordered_formulas)}] {formula}: "
                        f"enumerated={current_size:,} (still running)",
                        flush=True,
                    )
        group_size = len(labels) - start
        if positives != len(true_combos):
            found = {row_combos[i] for i in range(start, len(labels)) if labels[i] == 1}
            missing = sorted(true_combos - found)
            raise RuntimeError(f"Failed to retain {len(missing)} reference combinations for {formula}: {missing[:3]}")
        if negatives == 0:
            del x_rows[start:]
            del labels[start:]
            del row_formulas[start:]
            del row_combos[start:]
            continue
        groups.append(group_size)
        print(
            f"[{number}/{len(ordered_formulas)}] {formula}: "
            f"training_candidates={group_size:,}, positives={positives}, negatives={negatives}",
            flush=True,
        )

    if not x_rows:
        return (
            np.empty((0, len(FEATURE_NAMES)), dtype=np.float32),
            np.empty(0, dtype=np.int8),
            [],
            [],
            [],
        )
    return np.vstack(x_rows), np.asarray(labels, dtype=np.int8), groups, row_formulas, row_combos


def grouped_metrics(
    labels: np.ndarray, scores: np.ndarray, groups: Sequence[int]
) -> dict[str, float]:
    metrics: dict[str, list[float]] = defaultdict(list)
    offset = 0
    for size in groups:
        y = labels[offset : offset + size]
        s = scores[offset : offset + size]
        order = np.argsort(-s, kind="stable")
        positive_total = int(y.sum())
        positive_ranks = np.flatnonzero(y[order] == 1) + 1
        if positive_total == 0:
            offset += size
            continue
        metrics["mrr"].append(1.0 / positive_ranks[0])
        for k in (1, 5, 10, 50, 100, 200):
            found = int(y[order[: min(k, size)]].sum())
            metrics[f"hit@{k}"].append(float(found > 0))
            metrics[f"recall@{k}"].append(found / positive_total)
        offset += size
    return {name: float(np.mean(values)) for name, values in metrics.items()}


def group_slices(groups: Sequence[int]) -> Iterator[slice]:
    offset = 0
    for size in groups:
        yield slice(offset, offset + size)
        offset += size


def calibrate_fallback_threshold(
    labels: np.ndarray,
    model_scores: np.ndarray,
    rules: np.ndarray,
    groups: Sequence[int],
) -> float:
    if not groups:
        return 0.0
    margins = []
    for slc in group_slices(groups):
        scores = np.sort(model_scores[slc])[::-1]
        margins.append(float(scores[0] - scores[1]) if len(scores) > 1 else float("inf"))
    finite = np.asarray([m for m in margins if np.isfinite(m)], dtype=float)
    if finite.size == 0:
        return 0.0
    candidates = np.unique(np.quantile(finite, np.linspace(0, 1, 21)))
    best_threshold, best_key = 0.0, (-1.0, -1.0)
    for threshold in candidates:
        hybrid = model_scores.copy()
        for margin, slc in zip(margins, group_slices(groups)):
            if margin < threshold:
                hybrid[slc] = rules[slc]
        metric = grouped_metrics(labels, hybrid, groups)
        key = (metric.get("recall@50", 0.0), metric.get("mrr", 0.0))
        if key > best_key:
            best_key, best_threshold = key, float(threshold)
    return best_threshold


def save_top_predictions(
    path: Path,
    labels: np.ndarray,
    model_scores: np.ndarray,
    rules: np.ndarray,
    groups: Sequence[int],
    formulas: Sequence[str],
    combos: Sequence[tuple[int, ...]],
    vocab: Sequence[str],
    top_k: int = 200,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["formula", "rank", "label", "model_score", "rule_score", "fragment_ids", "fragments"]
        )
        for slc in group_slices(groups):
            order = np.argsort(-model_scores[slc], kind="stable")[:top_k]
            start = slc.start or 0
            for rank, local in enumerate(order, start=1):
                row = start + int(local)
                combo = combos[row]
                writer.writerow(
                    [
                        formulas[row],
                        rank,
                        int(labels[row]),
                        float(model_scores[row]),
                        float(rules[row]),
                        json.dumps(combo),
                        json.dumps([vocab[i] for i in combo], ensure_ascii=False),
                    ]
                )


def cmd_audit(args: argparse.Namespace) -> None:
    vocab = read_vocab(args.vocab)
    fragments = build_fragment_info(vocab)
    records, formula_to_true, data_notes = load_mapping(args.mapping, vocab, fragments)
    frequency = Counter(index for record in records for index in record["combo"])
    summary = {
        "molecules": len(records),
        "unique_formulas": len(formula_to_true),
        "vocab_size": len(vocab),
        "used_fragments": len(frequency),
        "singleton_fragments": sum(value == 1 for value in frequency.values()),
        "mean_fragments_per_molecule": float(np.mean([len(r["combo"]) for r in records])),
        "max_fragments_per_molecule": max(len(r["combo"]) for r in records),
        "rdkit_version": rdBase.rdkitVersion,
        **data_notes,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def cmd_train(args: argparse.Namespace) -> None:
    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise SystemExit("LightGBM is required. Install it with: pip install lightgbm") from exc

    args.output_dir.mkdir(parents=True, exist_ok=True)
    vocab = read_vocab(args.vocab)
    fragments = build_fragment_info(vocab)
    records, formula_to_true, data_notes = load_mapping(args.mapping, vocab, fragments)
    formula_split = split_formulas(
        list(formula_to_true), args.seed, args.train_ratio, args.validation_ratio
    )
    with (args.output_dir / "formula_split.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["formula", "split", "known_combinations"])
        for formula in sorted(formula_split):
            writer.writerow([formula, formula_split[formula], len(formula_to_true[formula])])

    train_records = [r for r in records if formula_split[r["formula"]] == "train"]
    stats = build_frequency_stats(train_records, len(vocab))
    enumerator = ExactEnumerator(fragments, require_connectivity=args.require_connectivity)
    vhash = vocab_fingerprint(vocab, args.require_connectivity)
    matrices = {}
    for split in ("train", "validation", "test"):
        formulas = [f for f, s in formula_split.items() if s == split]
        print(f"\nBuilding {split}: {len(formulas)} formula groups", flush=True)
        matrices[split] = build_rank_matrix(
            formulas,
            formula_to_true,
            fragments,
            stats,
            enumerator,
            vhash,
            args.cache_dir,
            args.max_negatives_per_formula,
            args.seed,
        )

    x_train, y_train, g_train, _, _ = matrices["train"]
    x_val, y_val, g_val, _, _ = matrices["validation"]
    if not g_train:
        raise RuntimeError("No training group contains both positive and negative candidates.")

    model = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        label_gain=[0, 1],
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        num_leaves=args.num_leaves,
        max_depth=args.max_depth,
        min_child_samples=args.min_child_samples,
        subsample=args.subsample,
        colsample_bytree=args.colsample_bytree,
        reg_alpha=args.reg_alpha,
        reg_lambda=args.reg_lambda,
        random_state=args.seed,
        n_jobs=args.jobs,
        verbosity=-1,
    )
    fit_kwargs = {"X": x_train, "y": y_train, "group": g_train}
    if g_val:
        fit_kwargs.update(
            eval_set=[(x_val, y_val)],
            eval_group=[g_val],
            eval_at=[1, 5, 10, 50],
            callbacks=[lgb.early_stopping(args.early_stopping_rounds, verbose=True)],
        )
    model.fit(**fit_kwargs)

    results = {}
    threshold = 0.0
    for split in ("train", "validation", "test"):
        x, y, groups, formulas, combos = matrices[split]
        if not groups:
            continue
        predicted = model.predict(x, num_iteration=getattr(model, "best_iteration_", None))
        rules = rule_score(x)
        results[f"{split}_model"] = grouped_metrics(y, predicted, groups)
        results[f"{split}_rule"] = grouped_metrics(y, rules, groups)
        if split == "validation":
            threshold = calibrate_fallback_threshold(y, predicted, rules, groups)
        save_top_predictions(
            args.output_dir / f"{split}_top_predictions.csv",
            y,
            predicted,
            rules,
            groups,
            formulas,
            combos,
            vocab,
            args.save_top_k,
        )

    serializable_args = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key != "func"
    }
    bundle = {
        "domain": "EMS",
        "model": model,
        "vocab": vocab,
        "fragments": fragments,
        "frequency_stats": stats,
        "feature_names": FEATURE_NAMES,
        "require_connectivity": args.require_connectivity,
        "vocab_hash": vhash,
        "fallback_margin_threshold": threshold,
        "rdkit_version": rdBase.rdkitVersion,
        "training_args": serializable_args,
        "data_notes": data_notes,
    }
    joblib.dump(bundle, args.output_dir / "fragment_ranker.joblib", compress=3)
    model.booster_.save_model(str(args.output_dir / "fragment_ranker_lightgbm.txt"))
    (args.output_dir / "metrics.json").write_text(
        json.dumps(
            {
                "metrics": results,
                "fallback_margin_threshold": threshold,
                "states_visited": enumerator.states_visited,
                "feature_importance": dict(
                    sorted(
                        zip(FEATURE_NAMES, map(float, model.feature_importances_)),
                        key=lambda item: item[1],
                        reverse=True,
                    )
                ),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"Model saved to: {args.output_dir / 'fragment_ranker.joblib'}")


def push_heap(heap: list, item: tuple[float, tuple[int, ...]], top_k: int) -> None:
    if len(heap) < top_k:
        heapq.heappush(heap, item)
    elif item[0] > heap[0][0]:
        heapq.heapreplace(heap, item)


def cmd_rank(args: argparse.Namespace) -> None:
    bundle = joblib.load(args.model)
    model = bundle["model"]
    vocab: list[str] = bundle["vocab"]
    fragments: list[FragmentInfo] = bundle["fragments"]
    stats: FrequencyStats = bundle["frequency_stats"]
    require_connectivity = bool(bundle["require_connectivity"])
    vhash = bundle["vocab_hash"]
    threshold = float(bundle.get("fallback_margin_threshold", 0.0))
    target = parse_formula(args.formula)
    formula = canonical_formula(target)
    enumerator = ExactEnumerator(fragments, require_connectivity=require_connectivity)

    model_heap: list[tuple[float, tuple[int, ...]]] = []
    rule_heap: list[tuple[float, tuple[int, ...]]] = []
    batch_combos: list[tuple[int, ...]] = []
    batch_features: list[np.ndarray] = []
    total = 0
    started = time.perf_counter()

    def score_batch() -> None:
        nonlocal batch_combos, batch_features
        if not batch_combos:
            return
        x = np.vstack(batch_features)
        model_scores = model.predict(x, num_iteration=getattr(model, "best_iteration_", None))
        rules = rule_score(x)
        for combo, score, rscore in zip(batch_combos, model_scores, rules):
            push_heap(model_heap, (float(score), combo), max(args.top_k, 2))
            push_heap(rule_heap, (float(rscore), combo), args.top_k)
        batch_combos, batch_features = [], []

    for combo in cached_candidates(formula, enumerator, vhash, args.cache_dir):
        total += 1
        batch_combos.append(combo)
        batch_features.append(candidate_features(target, combo, fragments, stats))
        if len(batch_combos) >= args.batch_size:
            score_batch()
    score_batch()
    if not model_heap:
        raise RuntimeError(f"No valid fragment combinations for formula {formula}.")

    ordered_model = sorted(model_heap, reverse=True)
    margin = ordered_model[0][0] - ordered_model[1][0] if len(ordered_model) > 1 else float("inf")
    use_rule = args.force_rule or margin < threshold
    selected = sorted(rule_heap if use_rule else model_heap, reverse=True)[: args.top_k]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["formula", "rank", "score", "ranking_method", "fragment_ids", "fragments"])
        for rank, (score, combo) in enumerate(selected, start=1):
            writer.writerow(
                [
                    formula,
                    rank,
                    score,
                    "rule" if use_rule else "LambdaRank",
                    json.dumps(combo),
                    json.dumps([vocab[i] for i in combo], ensure_ascii=False),
                ]
            )
    print(
        json.dumps(
            {
                "formula": formula,
                "complete_candidate_count": total,
                "ranking_method": "rule" if use_rule else "LambdaRank",
                "model_top_margin": margin,
                "fallback_threshold": threshold,
                "states_visited": enumerator.states_visited,
                "elapsed_seconds": time.perf_counter() - started,
                "output": str(args.output),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def common_input_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--vocab", type=Path, required=True, help="Vocabulary with one fragment SMILES per line.")
    parser.add_argument("--mapping", type=Path, required=True, help="JSON mapping from SMILES to fragment lists.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit = subparsers.add_parser("audit", help="Validate input data and formula conservation.")
    common_input_arguments(audit)
    audit.add_argument("--output", type=Path, default=None)
    audit.set_defaults(func=cmd_audit)

    train = subparsers.add_parser("train", help="Train LambdaRank using all positives and sampled negatives.")
    common_input_arguments(train)
    train.add_argument("--output-dir", type=Path, default=Path("fragment_ranker_model"))
    train.add_argument("--cache-dir", type=Path, default=Path("fragment_candidate_cache"))
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--train-ratio", type=float, default=0.8)
    train.add_argument("--validation-ratio", type=float, default=0.1)
    train.add_argument(
        "--max-negatives-per-formula",
        type=int,
        default=1000,
        help="Maximum negatives per formula; use 0 to train on all candidates.",
    )
    train.add_argument(
        "--require-connectivity", action="store_true", help="Enforce tree connectivity limits during enumeration."
    )
    train.add_argument("--n-estimators", type=int, default=1000)
    train.add_argument("--learning-rate", type=float, default=0.03)
    train.add_argument("--num-leaves", type=int, default=15)
    train.add_argument("--max-depth", type=int, default=5)
    train.add_argument("--min-child-samples", type=int, default=20)
    train.add_argument("--subsample", type=float, default=0.9)
    train.add_argument("--colsample-bytree", type=float, default=0.9)
    train.add_argument("--reg-alpha", type=float, default=0.5)
    train.add_argument("--reg-lambda", type=float, default=1.0)
    train.add_argument("--early-stopping-rounds", type=int, default=80)
    train.add_argument("--jobs", type=int, default=-1)
    train.add_argument("--save-top-k", type=int, default=200)
    train.set_defaults(func=cmd_train)

    rank = subparsers.add_parser("rank", help="Exhaustively enumerate a formula and report the top K.")
    rank.add_argument("--model", type=Path, required=True)
    rank.add_argument("--formula", required=True)
    rank.add_argument("--cache-dir", type=Path, default=Path("fragment_candidate_cache"))
    rank.add_argument("--top-k", type=int, default=200)
    rank.add_argument("--batch-size", type=int, default=8192)
    rank.add_argument("--force-rule", action="store_true")
    rank.add_argument("--output", type=Path, default=Path("ranked_fragment_combinations.csv"))
    rank.set_defaults(func=cmd_rank)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "train":
        if not (0 < args.train_ratio < 1 and 0 < args.validation_ratio < 1):
            parser.error("Training and validation fractions must each be in (0, 1).")
        if args.train_ratio + args.validation_ratio >= 1:
            parser.error("Training and validation fractions must sum to less than 1 to leave a test set.")
        if args.max_negatives_per_formula < 0:
            parser.error("--max-negatives-per-formula cannot be negative.")
    args.func(args)


if __name__ == "__main__":
    main()
