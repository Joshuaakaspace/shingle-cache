"""Benchmark harness comparing ExactCache vs ShingleCache on a synthetic stream.

The "oracle" hit is defined as the canonical response for the intent that
generated the prompt. A cache decision is correct if the cache returns the
canonical response, wrong if it returns a different response (a cross-intent
collision), and a miss if it returns nothing. We use this to measure both
hit rate and correctness of fuzzy hits.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

from .cache import ExactCache, ShingleCache
from .workload import Template, default_templates, generate_stream


@dataclass
class Result:
    name: str
    queries: int
    hits: int
    misses: int
    exact_hits: int
    fuzzy_hits: int
    correct_hits: int
    wrong_hits: int
    elapsed_seconds: float

    @property
    def hit_rate(self) -> float:
        return self.hits / self.queries if self.queries else 0.0

    @property
    def precision(self) -> float:
        return self.correct_hits / self.hits if self.hits else 0.0


def _canonical_response(intent_id: int) -> str:
    return f"canonical-response-for-intent-{intent_id}"


def run_workload(
    n_queries: int = 1500,
    paraphrase_prob: float = 0.85,
    threshold: float = 0.15,
    seed: int = 1337,
    templates: List[Template] | None = None,
) -> Tuple[Result, Result, Dict[str, int]]:
    """Run both caches on the same stream and return their results.

    The third return value is a dictionary describing the workload (number of
    unique exact prompts, number of intents). It is handy for the README.
    """
    tpls = templates or default_templates()
    stream = generate_stream(
        n_queries=n_queries,
        templates=tpls,
        paraphrase_prob=paraphrase_prob,
        seed=seed,
    )

    unique_prompts = len({p for _, p in stream})
    workload_meta = {
        "n_queries": n_queries,
        "n_intents": len(tpls),
        "n_unique_prompts": unique_prompts,
        "paraphrase_prob": paraphrase_prob,
    }

    exact = ExactCache()
    fuzzy = ShingleCache(threshold=threshold)

    exact_result = _run_single(exact, stream, "exact-match cache")
    fuzzy_result = _run_single(fuzzy, stream, f"shingle cache (threshold={threshold})")

    return exact_result, fuzzy_result, workload_meta


def _run_single(cache, stream, label: str) -> Result:
    correct = 0
    wrong = 0
    misses = 0
    hits = 0
    exact_hits = 0
    fuzzy_hits = 0
    t0 = time.perf_counter()
    for intent_id, prompt in stream:
        if hasattr(cache, "get_with_score"):
            val, _score, kind = cache.get_with_score(prompt)
        else:
            val = cache.get(prompt)
            kind = "exact" if val is not None else "miss"
        if val is None:
            misses += 1
            cache.put(prompt, _canonical_response(intent_id))
        else:
            hits += 1
            if kind == "exact":
                exact_hits += 1
            else:
                fuzzy_hits += 1
            if val == _canonical_response(intent_id):
                correct += 1
            else:
                wrong += 1
    elapsed = time.perf_counter() - t0
    return Result(
        name=label,
        queries=len(stream),
        hits=hits,
        misses=misses,
        exact_hits=exact_hits,
        fuzzy_hits=fuzzy_hits,
        correct_hits=correct,
        wrong_hits=wrong,
        elapsed_seconds=elapsed,
    )
