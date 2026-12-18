#!/usr/bin/env python3
"""Rank fragment combinations by formula."""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np

import __main__

from ..generation import fragment_ranker_pipeline as pipeline


class FragmentRankerSelector:
    """Map ranked combinations to VAE indices."""

    def __init__(
        self,
        model_path,
        vae_vocab_smiles,
        cache_dir="fragment_candidate_cache",
        batch_size=8192,
        force_rule=False,
    ):

        for name in ("FragmentInfo", "FrequencyStats"):
            if not hasattr(__main__, name):
                setattr(__main__, name, getattr(pipeline, name))

        self.bundle = joblib.load(model_path)
        if self.bundle.get("domain", "JAK1") != "JAK1":
            raise ValueError("Expected a JAK1 fragment ranker.")
        required = {
            "model",
            "vocab",
            "fragments",
            "frequency_stats",
            "feature_names",
            "require_connectivity",
            "vocab_hash",
        }
        missing = sorted(required - set(self.bundle))
        if missing:
            raise KeyError("Missing ranker fields: %s" % missing)

        self.model = self.bundle["model"]
        self.fragments = self.bundle["fragments"]
        self.stats = self.bundle["frequency_stats"]
        self.cache_dir = Path(cache_dir)
        self.batch_size = int(batch_size)
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.force_rule = bool(force_rule)
        self.threshold = float(self.bundle.get("fallback_margin_threshold", 0.0))

        if list(self.bundle["feature_names"]) != list(pipeline.FEATURE_NAMES):
            raise ValueError("Ranker feature mismatch")
        if "elements" in self.bundle and tuple(self.bundle["elements"]) != pipeline.ELEMENTS:
            raise ValueError(
                "Ranker elements %s differ from %s"
                % (tuple(self.bundle["elements"]), pipeline.ELEMENTS)
            )

        ranker_vocab = list(self.bundle["vocab"])
        vae_vocab = list(vae_vocab_smiles)
        vae_index = {smiles: wid for wid, smiles in enumerate(vae_vocab)}
        if len(vae_index) != len(vae_vocab):
            raise ValueError("Duplicate vocabulary entries")
        if set(ranker_vocab) != set(vae_vocab):
            ranker_only = [s for s in ranker_vocab if s not in vae_index]
            ranker_set = set(ranker_vocab)
            vae_only = [s for s in vae_vocab if s not in ranker_set]
            raise ValueError(
                "Vocabulary mismatch: ranker only=%s, VAE only=%s" % (ranker_only[:5], vae_only[:5])
            )
        self.ranker_to_vae = {wid: vae_index[smiles] for wid, smiles in enumerate(ranker_vocab)}

    def select(self, target_counts, top_k=200):
        """Return fragment counts and ranking metadata."""
        if top_k < 1:
            raise ValueError("top_k must be positive")
        unsupported = sorted(
            element
            for element, count in target_counts.items()
            if count and element not in pipeline.ELEMENTS
        )
        if unsupported:
            raise ValueError(
                "Unsupported elements %s; expected %s" % (unsupported, pipeline.ELEMENTS)
            )
        started = time.perf_counter()
        target = tuple(int(target_counts.get(element, 0)) for element in pipeline.ELEMENTS)
        formula = pipeline.canonical_formula(target)
        enumerator = pipeline.ExactEnumerator(
            self.fragments,
            require_connectivity=bool(self.bundle["require_connectivity"]),
        )

        model_heap = []
        rule_heap = []
        batch_combos = []
        batch_features = []
        candidate_count = 0

        def score_batch():
            nonlocal batch_combos, batch_features
            if not batch_combos:
                return
            features = np.vstack(batch_features)
            model_scores = self.model.predict(
                features,
                num_iteration=getattr(self.model, "best_iteration_", None),
            )
            rule_scores = pipeline.rule_score(features)
            for combo, model_score, rule_value in zip(batch_combos, model_scores, rule_scores):
                pipeline.push_heap(
                    model_heap,
                    (float(model_score), combo),
                    max(top_k, 2),
                )
                pipeline.push_heap(
                    rule_heap,
                    (float(rule_value), combo),
                    top_k,
                )
            batch_combos = []
            batch_features = []

        candidates = pipeline.cached_candidates(
            formula,
            enumerator,
            self.bundle["vocab_hash"],
            self.cache_dir,
        )
        for combo in candidates:
            candidate_count += 1
            batch_combos.append(combo)
            batch_features.append(
                pipeline.candidate_features(
                    target,
                    combo,
                    self.fragments,
                    self.stats,
                )
            )
            if len(batch_combos) >= self.batch_size:
                score_batch()
        score_batch()

        if not model_heap:
            raise RuntimeError("No fragment combination for %s" % formula)

        ordered_model = sorted(model_heap, reverse=True)
        margin = (
            ordered_model[0][0] - ordered_model[1][0] if len(ordered_model) > 1 else float("inf")
        )
        use_rule = self.force_rule or margin < self.threshold
        selected = sorted(
            rule_heap if use_rule else model_heap,
            reverse=True,
        )[:top_k]

        combinations = []
        for _, ranker_combo in selected:
            vae_combo = [self.ranker_to_vae[wid] for wid in ranker_combo]
            combinations.append(dict(Counter(vae_combo)))

        information = {
            "formula": formula,
            "complete_candidate_count": candidate_count,
            "ranking_method": "rule" if use_rule else "LambdaRank",
            "model_top_margin": margin,
            "fallback_threshold": self.threshold,
            "search_nodes": enumerator.states_visited,
            "elapsed_seconds": time.perf_counter() - started,
        }
        return combinations, information
