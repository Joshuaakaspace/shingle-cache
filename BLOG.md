---
title: A boring lexical cache that catches 97 percent of paraphrased LLM traffic
subtitle: w-shingles, MinHash, and banded LSH as a stand-in for a semantic cache
tags:
  - python
  - llm
  - caching
  - minhash
  - developer-tools
---

We kept watching the same thing happen in our LLM proxy logs. A user would ask "summarize the article below" at 09:03, the response would get cached. Then at 09:04 a slightly different upstream service would ask "give me a summary of the article below" and we would pay for the whole inference run again, because the prompt did not match byte for byte. The exact-match cache, which was the entire cache, did nothing for paraphrased traffic. So we built a small thing called shingle-cache to fix this, and the numbers are clean enough that the story is worth writing down.

## The problem

Production LLM traffic does not look like the workloads in caching papers. It looks like ten or twenty intent templates ("summarize this", "extract names from this", "translate this to french") wrapped in different surface phrasings, each one carrying a unique payload (a document, a ticket, a code snippet). An exact-match key on the prompt is almost useless. A hashed key on a "normalized" prompt that strips whitespace and casing helps a little but still misses paraphrases. A semantic cache built on top of a sentence embedding model works, but it introduces a second inference path, a cold start, and a similarity threshold that nobody can actually defend ("we picked 0.85 because that looked right").

We wanted something simpler. Specifically, we wanted something that:

1. Has no model dependency and runs on a CPU in microseconds.
2. Catches lexical paraphrases (the cheap, common case).
3. Sits in front of, not instead of, whatever fancier cache comes next.
4. Has hyperparameters you can pick by looking at a histogram.

## What shingle-cache does

The data structure has been around for two decades. We use w-shingles (sliding word n-grams) of the normalized prompt. We compute a MinHash signature of length 128, using a stable universal-hash family seeded deterministically. We split the signature into banded LSH buckets so that lookup is sub-linear in the cache size. On a query, we first check the exact-key hash; on a miss we shingle, MinHash, and bucket the prompt, gather candidates from any matching band, score each candidate by estimated Jaccard, and return the best one if it clears a threshold.

That is the whole thing. The interesting choices are the shingle width, the threshold, and how those two interact with the LSH banding.

```python
from shingle_cache import ShingleCache

cache = ShingleCache(threshold=0.15)  # w=2 bigrams, 64 bands of 2 rows
cache.put("summarize the article below about climate alpha beta gamma", "<response>")
hit, score, kind = cache.get_with_score(
    "give me a summary of the article below about climate alpha beta gamma"
)
# hit is the response, kind is "fuzzy", score is roughly 0.4
```

## Picking the threshold by looking at the data

We wrote a probe script that, for a given workload, computes the distribution of Jaccard similarities between paraphrases of the same intent ("intra") and between prompts of different intents ("inter"). For our synthetic workload, with w=2:

- intra: mean 0.250, min 0.055, max 0.641
- inter: mean 0.014, max 0.094

The gap between the inter max (0.094) and a reasonable lower fraction of intra (around 0.15) is what defines the safety margin. We picked threshold 0.15. We also picked 64 bands of 2 rows because the LSH S-curve inflection sits near `(1/bands)^(1/rows)` which is about 0.125 for that config, slightly below our threshold, so paraphrases around the threshold actually make it into the candidate set.

## The numbers

The benchmark replays 1500 queries from 10 intent templates. Each query is paraphrased with probability 0.85 and carries a unique payload tail with probability 0.6. We compare an exact-match cache (normalized whitespace and casing) with the shingle cache.

- Exact match: 489 hits out of 1500, hit rate 32.6 percent, precision 100 percent.
- Shingle cache: 1455 hits out of 1500, hit rate 97.0 percent, precision 99.86 percent (only 2 of the 1455 hits returned the response from a different intent).

That is an additional 966 hits, or 64.4 percent of traffic, recovered with no model in the loop. The cumulative-hits plot in the repo makes this clear at a glance: the exact-match curve climbs sublinearly because hits depend on full collisions, the shingle curve climbs nearly linearly from the second query onward. The before-and-after chart is in the README at the GitHub repo.

## What surprised us

Two things.

First, precision was much higher than we expected. We thought a Jaccard threshold of 0.15 would produce a steady drip of cross-intent collisions because 0.15 is not high in absolute terms. It turns out that for templated traffic, the inter-intent distribution lives well below 0.1, so the threshold sits comfortably in the gap.

Second, the LSH banding tuning matters more than the threshold tuning. We initially used 32 bands of 4 rows, a common default, which has an S-curve inflection near Jaccard 0.42. With that banding, our intra paraphrases (mean 0.25) almost never entered the candidate set, regardless of where we put the threshold. After we reset bands and rows so the inflection sat near the threshold, recall jumped sharply. We now think of "pick the threshold from your data, then pick the banding to match" as the right order.

## How to try it

```
git clone https://github.com/Joshuaakaspace/shingle-cache
cd shingle-cache
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python -m unittest discover -s tests
python examples/demo.py
python examples/make_chart.py
```

The probe script in `examples/probe.py` is the one to run against your own workload before you change the defaults. Feed it your prompts, look at the intra and inter distributions, and pick the threshold from the histogram instead of from intuition.

## What is next

We want to add an LRU eviction policy so the band index does not grow unbounded under long-running traffic. We are also curious whether a thin embedding pass on top of the shingle cache as a second-stage filter, only invoked when the best Jaccard sits in an ambiguous band, gets us most of the way to a semantic cache at a fraction of the cost. Both are open work and will live in follow-on commits on the same repo.
