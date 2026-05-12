# shingle-cache

Near-duplicate response cache for LLM-style traffic. Catches paraphrased prompts that an exact-match cache silently misses.

## Problem

An exact-match response cache only saves you money when the same prompt arrives byte for byte. In real LLM traffic, the same intent recurs with light paraphrasing ("summarize the following article" vs "give me a summary of this article") or with a unique payload appended ("...about climate" vs "...about chip design"). An exact-match cache treats these as fresh requests and pays the full inference cost every time.

## What it does

`shingle-cache` is a process-local cache that, on a miss against the exact-match key, falls back to a near-duplicate lookup:

1. Tokenize and normalize the prompt.
2. Compute w-shingles (sliding word n-grams) of width `w`.
3. Build a MinHash signature of length 128.
4. Index the signature into a banded LSH structure (64 bands of 2 rows) for sub-linear candidate retrieval.
5. For each candidate, estimate Jaccard similarity from the signature. The best candidate wins if it clears a configurable threshold.

The two-stage design (exact key first, fuzzy fallback second) means recurring identical prompts cost a single hash lookup, and fuzzy lookups still avoid scanning the whole cache.

## Why it is interesting

Most "semantic cache" projects in the wild reach for embedding models or vector databases. Those work, but they add an inference dependency, a cold-start cost, and a tunable that nobody understands well (cosine similarity on what model in what space). MinHash on w-shingles is the boring, lexical baseline: deterministic, dependency-free, and good enough to catch the kind of paraphrasing that actually shows up in LLM traffic. It also runs on the CPU at a few microseconds per lookup, which makes it usable as an in-line filter in front of a real semantic cache or LLM gateway.

## Architecture

FigJam: https://www.figma.com/board/kY2NHLoDhwoz3yijUqGbDL

The diagram shows the lookup path: normalize, exact-key check, then on a miss the shingles, MinHash, LSH bands, candidate scoring, and threshold gate.

```mermaid
graph LR
  P["prompt"] --> N["normalize"]
  N --> EK["exact key"]
  EK -->|hit| RH["return"]
  EK -->|miss| SH["shingles + MinHash"]
  SH --> LSH["LSH bands"]
  LSH --> SC["score candidates"]
  SC -->|>= threshold| RF["return (fuzzy)"]
  SC -->|otherwise| MS["miss, call LLM, insert"]
```

## Results

![Before vs After](docs/before_after.png)

The benchmark replays 1500 queries drawn from 10 intent templates. Each query is paraphrased with probability 0.85 and carries a unique payload tail with probability 0.6. The metric is cache hit rate. The baseline is a plain exact-match cache that normalizes whitespace and casing.

| cache | hits | hit rate | correct hits | wrong hits | precision |
|---|---|---|---|---|---|
| exact match | 489 / 1500 | 32.6 percent | 489 | 0 | 100 percent |
| shingle cache (threshold 0.15) | 1455 / 1500 | 97.0 percent | 1453 | 2 | 99.86 percent |

Shingle cache picks up an additional 966 hits, which is 64.4 percent of the total traffic. Precision stays at 99.86 percent, meaning only 2 of the 1455 hits returned a response from a different intent. The full numbers, including elapsed time, are written to `docs/results.json` each time you regenerate the chart.

## How to run it

```
git clone https://github.com/Joshuaakaspace/shingle-cache
cd shingle-cache
python -m venv .venv
.\.venv\Scripts\activate     # on Windows
pip install -r requirements.txt

python -m unittest discover -s tests -v
python examples/demo.py
python examples/make_chart.py
```

`examples/demo.py` prints the benchmark stats. `examples/make_chart.py` regenerates `docs/before_after.png` and `docs/results.json` from a fresh run.

Minimal usage from your own code:

```python
from shingle_cache import ShingleCache

cache = ShingleCache(threshold=0.15)
cache.put("summarize the article below about climate alpha beta gamma", "<response>")

hit, score, kind = cache.get_with_score(
    "give me a summary of the article below about climate alpha beta gamma"
)
print(hit, score, kind)   # <response>, ~0.45, "fuzzy"
```

## Example outputs

Trimmed from `python examples/demo.py`:

```
exact-match cache
{
  "queries": 1500,
  "hits": 489,
  "exact_hits": 489,
  "fuzzy_hits": 0,
  "misses": 1011,
  "correct_hits": 489,
  "wrong_hits": 0,
  "hit_rate": 0.326,
  "precision_on_hits": 1.0
}

shingle cache (threshold=0.15)
{
  "queries": 1500,
  "hits": 1455,
  "exact_hits": 53,
  "fuzzy_hits": 1402,
  "misses": 45,
  "correct_hits": 1453,
  "wrong_hits": 2,
  "hit_rate": 0.97,
  "precision_on_hits": 0.9986
}
```

## Tuning

| knob | effect |
|---|---|
| `threshold` | minimum estimated Jaccard for a fuzzy hit. Lower means more recall, more risk of cross-intent collision. |
| `w` | shingle width. 1 is unigram (high recall, low precision), 2 is bigram (the default), 3 is trigram (high precision, low recall on short prompts). |
| `bands`, `rows` | LSH banding. `bands * rows` must equal `num_hashes`. The LSH S-curve inflection sits near `(1/bands)^(1/rows)`. The default of 64 bands of 2 rows puts the inflection near 0.125, matching the default threshold of 0.15. |

If you change `threshold`, also re-pick `bands` and `rows` so candidates around your threshold actually enter the candidate set.

## Files

```
shingle-cache/
  README.md
  BLOG.md
  requirements.txt
  .gitignore
  src/shingle_cache/
    __init__.py
    shingling.py     # shingles, MinHash, Jaccard estimation
    cache.py         # ShingleCache, ExactCache, CacheStats
    workload.py      # synthetic traffic generator
    bench.py         # benchmark harness
  examples/
    demo.py          # run both caches and print stats
    make_chart.py    # regenerate docs/before_after.png
    probe.py         # diagnostic for picking threshold and w
  docs/
    before_after.png
    results.json
  tests/
    test_cache.py
```
