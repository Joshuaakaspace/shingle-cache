"""Probe Jaccard distributions on the workload to pick a sensible threshold."""
from __future__ import annotations

import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shingle_cache.shingling import jaccard_estimate, minhash_signature, shingles
from shingle_cache.workload import default_templates


def jacc(a: str, b: str, w: int) -> float:
    sa = set(shingles(a, w=w))
    sb = set(shingles(b, w=w))
    sig_a = minhash_signature(sa)
    sig_b = minhash_signature(sb)
    return jaccard_estimate(sig_a, sig_b)


for w in (1, 2, 3):
    intra = []
    inter = []
    tpls = default_templates()
    for tpl in tpls:
        phrasings = [tpl.canonical] + tpl.paraphrases
        slot = tpl.slots[0] if tpl.slots else ""
        prompts = [f"{p} {slot}".strip() for p in phrasings]
        for i in range(len(prompts)):
            for j in range(i + 1, len(prompts)):
                intra.append(jacc(prompts[i], prompts[j], w))
    for i in range(len(tpls)):
        for j in range(i + 1, len(tpls)):
            a = f"{tpls[i].canonical} {tpls[i].slots[0]}"
            b = f"{tpls[j].canonical} {tpls[j].slots[0]}"
            inter.append(jacc(a, b, w))
    print(
        f"w={w}: intra n={len(intra)} mean={statistics.mean(intra):.3f} min={min(intra):.3f} max={max(intra):.3f} | "
        f"inter n={len(inter)} mean={statistics.mean(inter):.3f} max={max(inter):.3f}"
    )
