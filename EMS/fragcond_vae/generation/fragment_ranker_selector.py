#!/usr/bin/env python3
"""Load a trained fragment ranker and return the global top K combinations for a formula."""

from __future__ import annotations

import __main__
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from ..generation import fragment_ranker_pipeline as pipeline
from ..core.vocab import normalize_fragment_smiles


class FragmentRankerSelector:
    """Reuse the ranking procedure in fragment_ranker_pipeline.py."""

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
        if self.bundle.get("domain", "EMS") != "EMS":
            raise ValueError("Expected an EMS fragment ranker.")
        self.model = self.bundle["model"]
        self.fragments = self.bundle["fragments"]
        self.stats = self.bundle["frequency_stats"]
        self.cache_dir = Path(cache_dir)
        self.batch_size = int(batch_size)
        self.force_rule = bool(force_rule)
        self.threshold = float(self.bundle.get("fallback_margin_threshold", 0.0))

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
            raise KeyError("Missing fragment ranker fields: %s" % missing)
        if list(self.bundle["feature_names"]) != list(pipeline.FEATURE_NAMES):
            raise ValueError("Ranker features do not match fragment_ranker_pipeline.py")

        ranker_vocab = list(self.bundle["vocab"])
        vae_vocab = list(vae_vocab_smiles)
        ranker_keys = [normalize_fragment_smiles(smiles) for smiles in ranker_vocab]
        vae_keys = [normalize_fragment_smiles(smiles) for smiles in vae_vocab]
        vae_index = {smiles: wid for wid, smiles in enumerate(vae_keys)}
        if len(vae_index) != len(vae_vocab):
            raise ValueError("Duplicate VAE vocabulary entries prevent unambiguous fragment ID mapping")
        if set(ranker_keys) != set(vae_keys):
            ranker_only = [s for s, key in zip(ranker_vocab, ranker_keys) if key not in vae_index]
            ranker_set = set(ranker_keys)
            vae_only = [s for s, key in zip(vae_vocab, vae_keys) if key not in ranker_set]
            raise ValueError(
                "Ranker and VAE vocabularies must match; ranker only=%s, VAE only=%s"
                % (ranker_only[:5], vae_only[:5])
            )
        self.ranker_to_vae = {wid: vae_index[key] for wid, key in enumerate(ranker_keys)}

    def select(self, target_counts, top_k=200, max_search_nodes=None, use_cache=True):
        """Return (list of frag_batch values, ranking metadata)."""
        if top_k < 1:
            raise ValueError("top_k must be positive")
        target = tuple(int(target_counts.get(element, 0)) for element in pipeline.ELEMENTS)
        formula = pipeline.canonical_formula(target)
        enumerator = pipeline.ExactEnumerator(
            self.fragments,
            require_connectivity=bool(self.bundle["require_connectivity"]),
            max_search_nodes=max_search_nodes,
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

        if use_cache:
            candidates = pipeline.cached_candidates(
                formula,
                enumerator,
                self.bundle["vocab_hash"],
                self.cache_dir,
            )
        else:
            candidates = enumerator.enumerate_formula(target)
        search_truncated = False
        try:
            for combo in candidates:
                candidate_count += 1
                batch_combos.append(combo)
                batch_features.append(
                    pipeline.candidate_features(target, combo, self.fragments, self.stats)
                )
                if len(batch_combos) >= self.batch_size:
                    score_batch()
        except pipeline.SearchLimitReached:
            search_truncated = True
        score_batch()

        if not model_heap and not search_truncated:
            raise RuntimeError("No valid fragment combinations for formula %s" % formula)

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
            "search_truncated": search_truncated,
        }
        return combinations, information
