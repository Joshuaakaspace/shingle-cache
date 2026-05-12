"""ShingleCache: a near-duplicate response cache for LLM-style workloads.

Lookup proceeds in two stages. First, an exact hash of the normalized prompt
is checked. On a miss, the prompt is shingled and a MinHash signature is
computed; banded LSH narrows the candidate set, and the candidate with the
highest estimated Jaccard above the configured threshold wins. If no
candidate clears the threshold the lookup is a miss.

This module avoids any external dependency. The arithmetic is plain Python.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .shingling import jaccard_estimate, minhash_signature, normalize, shingles


@dataclass
class CacheStats:
    queries: int = 0
    exact_hits: int = 0
    fuzzy_hits: int = 0
    misses: int = 0
    inserts: int = 0

    @property
    def hits(self) -> int:
        return self.exact_hits + self.fuzzy_hits

    @property
    def hit_rate(self) -> float:
        return self.hits / self.queries if self.queries else 0.0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "queries": self.queries,
            "exact_hits": self.exact_hits,
            "fuzzy_hits": self.fuzzy_hits,
            "misses": self.misses,
            "inserts": self.inserts,
            "hit_rate": round(self.hit_rate, 4),
        }


@dataclass
class _Entry:
    key: int
    prompt: str
    response: Any
    signature: Tuple[int, ...]


@dataclass
class ShingleCache:
    """Near-duplicate cache parameterized by Jaccard threshold and LSH config.

    Parameters:
        threshold: minimum estimated Jaccard similarity to count as a fuzzy hit.
        num_hashes: MinHash signature length. Must equal bands * rows.
        bands: number of LSH bands. More bands lower the similarity required
            to enter the candidate set (higher recall, lower precision).
        rows: rows per band. Together with bands this controls the S-curve.
        w: shingle width in tokens.
    """

    threshold: float = 0.15
    num_hashes: int = 128
    bands: int = 64
    rows: int = 2
    w: int = 2

    _entries: Dict[int, _Entry] = field(default_factory=dict)
    _by_prompt_hash: Dict[str, int] = field(default_factory=dict)
    _band_index: List[Dict[bytes, List[int]]] = field(default_factory=list)
    _next_key: int = 0
    stats: CacheStats = field(default_factory=CacheStats)

    def __post_init__(self) -> None:
        if self.bands * self.rows != self.num_hashes:
            raise ValueError(
                f"bands * rows ({self.bands} * {self.rows}) must equal num_hashes ({self.num_hashes})"
            )
        if not (0.0 <= self.threshold <= 1.0):
            raise ValueError("threshold must be in [0, 1]")
        self._band_index = [dict() for _ in range(self.bands)]

    def _exact_key(self, prompt: str) -> str:
        tokens = normalize(prompt)
        joined = " ".join(tokens).encode("utf-8")
        return hashlib.blake2b(joined, digest_size=16).hexdigest()

    def _signature(self, prompt: str) -> List[int]:
        sh = shingles(prompt, w=self.w)
        return minhash_signature(set(sh), num_hashes=self.num_hashes)

    def _band_keys(self, sig: List[int]) -> List[bytes]:
        keys: List[bytes] = []
        for b in range(self.bands):
            chunk = sig[b * self.rows : (b + 1) * self.rows]
            keys.append(hashlib.blake2b(repr(chunk).encode("utf-8"), digest_size=12).digest())
        return keys

    def _candidates(self, sig: List[int]) -> List[int]:
        seen: Dict[int, None] = {}
        for b, bk in enumerate(self._band_keys(sig)):
            bucket = self._band_index[b].get(bk)
            if bucket:
                for k in bucket:
                    seen[k] = None
        return list(seen.keys())

    def put(self, prompt: str, response: Any) -> None:
        """Insert a prompt/response pair into the cache."""
        exact_key = self._exact_key(prompt)
        if exact_key in self._by_prompt_hash:
            old_id = self._by_prompt_hash[exact_key]
            self._entries[old_id].response = response
            return
        sig = self._signature(prompt)
        entry_id = self._next_key
        self._next_key += 1
        self._entries[entry_id] = _Entry(
            key=entry_id, prompt=prompt, response=response, signature=tuple(sig)
        )
        self._by_prompt_hash[exact_key] = entry_id
        for b, bk in enumerate(self._band_keys(sig)):
            self._band_index[b].setdefault(bk, []).append(entry_id)
        self.stats.inserts += 1

    def get(self, prompt: str) -> Optional[Any]:
        """Look up a response. Returns None on miss. Stats are updated."""
        self.stats.queries += 1
        exact_key = self._exact_key(prompt)
        eid = self._by_prompt_hash.get(exact_key)
        if eid is not None:
            self.stats.exact_hits += 1
            return self._entries[eid].response
        sig = self._signature(prompt)
        candidates = self._candidates(sig)
        best_score = 0.0
        best_id: Optional[int] = None
        for cid in candidates:
            score = jaccard_estimate(sig, self._entries[cid].signature)
            if score > best_score:
                best_score = score
                best_id = cid
        if best_id is not None and best_score >= self.threshold:
            self.stats.fuzzy_hits += 1
            return self._entries[best_id].response
        self.stats.misses += 1
        return None

    def get_with_score(self, prompt: str) -> Tuple[Optional[Any], float, str]:
        """Variant of get that also returns the estimated Jaccard and hit kind.

        kind is one of "exact", "fuzzy", "miss". For exact hits the score is
        reported as 1.0 since no MinHash estimation is performed.
        """
        self.stats.queries += 1
        exact_key = self._exact_key(prompt)
        eid = self._by_prompt_hash.get(exact_key)
        if eid is not None:
            self.stats.exact_hits += 1
            return self._entries[eid].response, 1.0, "exact"
        sig = self._signature(prompt)
        candidates = self._candidates(sig)
        best_score = 0.0
        best_id: Optional[int] = None
        for cid in candidates:
            score = jaccard_estimate(sig, self._entries[cid].signature)
            if score > best_score:
                best_score = score
                best_id = cid
        if best_id is not None and best_score >= self.threshold:
            self.stats.fuzzy_hits += 1
            return self._entries[best_id].response, best_score, "fuzzy"
        self.stats.misses += 1
        return None, best_score, "miss"

    def __len__(self) -> int:
        return len(self._entries)


class ExactCache:
    """A trivial baseline cache that only matches identical normalized prompts."""

    def __init__(self) -> None:
        self._store: Dict[str, Any] = {}
        self.stats = CacheStats()

    def _key(self, prompt: str) -> str:
        return hashlib.blake2b(" ".join(normalize(prompt)).encode("utf-8"), digest_size=16).hexdigest()

    def put(self, prompt: str, response: Any) -> None:
        k = self._key(prompt)
        if k not in self._store:
            self.stats.inserts += 1
        self._store[k] = response

    def get(self, prompt: str) -> Optional[Any]:
        self.stats.queries += 1
        v = self._store.get(self._key(prompt))
        if v is None:
            self.stats.misses += 1
            return None
        self.stats.exact_hits += 1
        return v

    def __len__(self) -> int:
        return len(self._store)
