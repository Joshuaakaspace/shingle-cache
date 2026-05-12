"""Generate docs/before_after.png from a real benchmark run.

The chart shows two panels. Left: hit rate comparison between an exact-match
cache and the shingle cache on the same workload. Right: cumulative hits over
the query stream so the reader can see when the gap opens.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from shingle_cache.cache import ExactCache, ShingleCache
from shingle_cache.workload import default_templates, generate_stream


CANONICAL = "canonical-response-for-intent-{}"


def run_stream(cache, stream):
    """Replay a stream and return cumulative hits per step plus final stats."""
    hits = 0
    correct = 0
    wrong = 0
    cumulative = []
    for intent_id, prompt in stream:
        if hasattr(cache, "get_with_score"):
            val, _score, _kind = cache.get_with_score(prompt)
        else:
            val = cache.get(prompt)
        if val is None:
            cache.put(prompt, CANONICAL.format(intent_id))
        else:
            hits += 1
            if val == CANONICAL.format(intent_id):
                correct += 1
            else:
                wrong += 1
        cumulative.append(hits)
    return cumulative, correct, wrong


def main() -> None:
    n_queries = 1500
    paraphrase_prob = 0.85
    threshold = 0.15

    stream = generate_stream(
        n_queries=n_queries,
        templates=default_templates(),
        paraphrase_prob=paraphrase_prob,
        seed=1337,
    )

    exact_cum, exact_correct, exact_wrong = run_stream(ExactCache(), stream)
    fuzzy_cum, fuzzy_correct, fuzzy_wrong = run_stream(ShingleCache(threshold=threshold), stream)

    exact_hits = exact_cum[-1]
    fuzzy_hits = fuzzy_cum[-1]
    exact_rate = exact_hits / n_queries
    fuzzy_rate = fuzzy_hits / n_queries

    fig, (ax_bar, ax_line) = plt.subplots(1, 2, figsize=(11, 4.6))

    bars = ax_bar.bar(
        ["exact match", "shingle cache"],
        [exact_rate * 100.0, fuzzy_rate * 100.0],
        color=["#888888", "#1f77b4"],
        width=0.55,
    )
    ax_bar.set_ylabel("Hit rate (percent of queries)")
    ax_bar.set_title("Cache hit rate on paraphrased traffic")
    ax_bar.set_ylim(0, max(100.0, fuzzy_rate * 100.0 + 5))
    for bar, val in zip(bars, [exact_rate * 100.0, fuzzy_rate * 100.0]):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 1.0,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=11,
        )

    xs = list(range(1, n_queries + 1))
    ax_line.plot(xs, exact_cum, label="exact match", color="#888888", linewidth=1.6)
    ax_line.plot(xs, fuzzy_cum, label=f"shingle cache (j>={threshold})", color="#1f77b4", linewidth=1.6)
    ax_line.set_xlabel("Query index")
    ax_line.set_ylabel("Cumulative hits")
    ax_line.set_title("Cumulative cache hits over the query stream")
    ax_line.legend(loc="upper left")
    ax_line.grid(alpha=0.3)

    fig.suptitle(
        f"shingle-cache benchmark: {n_queries} queries, paraphrase_prob={paraphrase_prob}",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    out = ROOT / "docs" / "before_after.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)

    summary = {
        "n_queries": n_queries,
        "paraphrase_prob": paraphrase_prob,
        "threshold": threshold,
        "exact_match": {
            "hits": exact_hits,
            "hit_rate": round(exact_rate, 4),
            "correct_hits": exact_correct,
            "wrong_hits": exact_wrong,
        },
        "shingle_cache": {
            "hits": fuzzy_hits,
            "hit_rate": round(fuzzy_rate, 4),
            "correct_hits": fuzzy_correct,
            "wrong_hits": fuzzy_wrong,
        },
        "chart_path": str(out.relative_to(ROOT)).replace("\\", "/"),
    }

    summary_path = ROOT / "docs" / "results.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
