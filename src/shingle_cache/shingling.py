"""Shingling, MinHash, and Jaccard estimation primitives.

The MinHash construction here uses universal hashing of the form
h_i(x) = ((a_i * x + b_i) mod p) mod (2**32), seeded deterministically so
the cache produces stable signatures across runs.
"""
from __future__ import annotations

import hashlib
import re
from typing import Iterable, List, Sequence, Tuple

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_MERSENNE = (1 << 61) - 1
_MAX_HASH = (1 << 32) - 1


def normalize(text: str) -> List[str]:
    """Lowercase and tokenize on word characters."""
    return _TOKEN_RE.findall(text.lower())


def shingles(text: str, w: int = 3) -> List[str]:
    """Return w-shingles (sliding word n-grams) of the input text.

    For text shorter than w tokens, a single shingle of the full text is
    returned so very short prompts still produce a signature.
    """
    if w < 1:
        raise ValueError("w must be >= 1")
    tokens = normalize(text)
    if not tokens:
        return []
    if len(tokens) < w:
        return [" ".join(tokens)]
    return [" ".join(tokens[i : i + w]) for i in range(len(tokens) - w + 1)]


def _stable_int(s: str) -> int:
    """Stable 64-bit-ish integer hash of a string, independent of PYTHONHASHSEED."""
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "big")


def _coefficients(num_hashes: int, seed: int = 0xC0FFEE) -> List[Tuple[int, int]]:
    """Deterministic (a, b) pairs for the universal hash family."""
    rng_state = seed & _MERSENNE
    coeffs: List[Tuple[int, int]] = []
    for _ in range(num_hashes):
        rng_state = (rng_state * 6364136223846793005 + 1442695040888963407) & _MERSENNE
        a = (rng_state | 1) % _MERSENNE  # ensure odd, non-zero
        rng_state = (rng_state * 6364136223846793005 + 1442695040888963407) & _MERSENNE
        b = rng_state % _MERSENNE
        coeffs.append((a, b))
    return coeffs


_DEFAULT_NUM_HASHES = 128
_DEFAULT_COEFFS = _coefficients(_DEFAULT_NUM_HASHES)


def minhash_signature(
    shingle_set: Iterable[str],
    num_hashes: int = _DEFAULT_NUM_HASHES,
    coeffs: Sequence[Tuple[int, int]] | None = None,
) -> List[int]:
    """Compute a MinHash signature of length num_hashes for a set of shingles.

    Empty input yields a signature of all _MAX_HASH so it never collides with
    any real signature.
    """
    if coeffs is None:
        if num_hashes == _DEFAULT_NUM_HASHES:
            coeffs = _DEFAULT_COEFFS
        else:
            coeffs = _coefficients(num_hashes)
    sig = [_MAX_HASH] * num_hashes
    seen = False
    for sh in shingle_set:
        seen = True
        h = _stable_int(sh)
        for i, (a, b) in enumerate(coeffs):
            v = ((a * h + b) % _MERSENNE) & _MAX_HASH
            if v < sig[i]:
                sig[i] = v
    if not seen:
        return [_MAX_HASH] * num_hashes
    return sig


def jaccard_estimate(sig_a: Sequence[int], sig_b: Sequence[int]) -> float:
    """Estimate Jaccard similarity from two MinHash signatures of equal length."""
    if len(sig_a) != len(sig_b):
        raise ValueError("signatures must have the same length")
    if not sig_a:
        return 0.0
    eq = sum(1 for x, y in zip(sig_a, sig_b) if x == y)
    return eq / len(sig_a)
