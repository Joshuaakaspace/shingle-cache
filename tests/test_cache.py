"""Smoke tests. Run with: python -m unittest discover -s tests
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shingle_cache.cache import ExactCache, ShingleCache
from shingle_cache.shingling import jaccard_estimate, minhash_signature, shingles


class TestShingling(unittest.TestCase):
    def test_basic_shingles(self):
        s = shingles("the quick brown fox jumps", w=3)
        self.assertEqual(
            s,
            ["the quick brown", "quick brown fox", "brown fox jumps"],
        )

    def test_short_text_yields_single_shingle(self):
        self.assertEqual(shingles("hello world", w=5), ["hello world"])

    def test_jaccard_self_similarity_is_one(self):
        s = set(shingles("translate this sentence into french please", w=3))
        sig = minhash_signature(s)
        self.assertEqual(jaccard_estimate(sig, sig), 1.0)

    def test_jaccard_disjoint_is_near_zero(self):
        a = minhash_signature(set(shingles("alpha beta gamma delta epsilon", w=3)))
        b = minhash_signature(set(shingles("rho sigma tau upsilon phi", w=3)))
        self.assertLess(jaccard_estimate(a, b), 0.15)


class TestExactCache(unittest.TestCase):
    def test_exact_hit(self):
        c = ExactCache()
        c.put("hello world", "r")
        self.assertEqual(c.get("hello world"), "r")
        self.assertEqual(c.get("HELLO  world"), "r")  # normalization
        self.assertIsNone(c.get("hello there"))

    def test_stats(self):
        c = ExactCache()
        c.put("a", 1)
        c.get("a")
        c.get("b")
        self.assertEqual(c.stats.exact_hits, 1)
        self.assertEqual(c.stats.misses, 1)


class TestShingleCache(unittest.TestCase):
    def test_paraphrase_hit(self):
        c = ShingleCache(threshold=0.1)
        c.put("summarize the following article in three bullet points about climate", "summary")
        out, score, kind = c.get_with_score(
            "give me three bullet points summarizing this article about climate"
        )
        self.assertEqual(out, "summary")
        self.assertEqual(kind, "fuzzy")
        self.assertGreaterEqual(score, 0.1)

    def test_unrelated_miss(self):
        c = ShingleCache(threshold=0.15)
        c.put("translate this sentence to french the cat sleeps", "r")
        out = c.get("schedule a meeting with the engineering team tomorrow")
        self.assertIsNone(out)

    def test_exact_match_path(self):
        c = ShingleCache()
        c.put("foo bar baz", "r")
        _, _, kind = c.get_with_score("foo bar baz")
        self.assertEqual(kind, "exact")

    def test_invalid_band_config_raises(self):
        with self.assertRaises(ValueError):
            ShingleCache(num_hashes=128, bands=10, rows=4)  # 40 != 128


if __name__ == "__main__":
    unittest.main()
