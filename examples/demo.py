"""Demo: walk a synthetic LLM traffic stream through both caches and print stats.

Run from the project root:

    python -m examples.demo

This script does not call any LLM. The synthetic responses are deterministic
strings keyed by intent so we can measure cache correctness, not just hit rate.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# Allow running directly without installing the package
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shingle_cache.bench import run_workload


def main() -> None:
    exact_res, fuzzy_res, meta = run_workload(
        n_queries=1500,
        paraphrase_prob=0.85,
        threshold=0.15,
    )

    print("Workload")
    print(json.dumps(meta, indent=2))
    print()

    for r in (exact_res, fuzzy_res):
        print(r.name)
        print(
            json.dumps(
                {
                    "queries": r.queries,
                    "hits": r.hits,
                    "exact_hits": r.exact_hits,
                    "fuzzy_hits": r.fuzzy_hits,
                    "misses": r.misses,
                    "correct_hits": r.correct_hits,
                    "wrong_hits": r.wrong_hits,
                    "hit_rate": round(r.hit_rate, 4),
                    "precision_on_hits": round(r.precision, 4),
                    "elapsed_seconds": round(r.elapsed_seconds, 4),
                },
                indent=2,
            )
        )
        print()

    delta_hits = fuzzy_res.hits - exact_res.hits
    print(
        "shingle cache caught",
        delta_hits,
        "additional hits vs exact match (",
        round(100.0 * delta_hits / exact_res.queries, 2),
        "% of traffic).",
    )


if __name__ == "__main__":
    main()
