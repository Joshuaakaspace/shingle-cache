"""Synthetic workload generator for the cache benchmark.

The workload models a realistic LLM API traffic pattern. We define a small
set of intent templates. Each template has a canonical phrasing plus several
paraphrases (the same intent expressed differently by a user or upstream
system). At query time we draw a template by its popularity weight, then draw
one of its paraphrases. A small slot value is mixed into the template so the
exact tokens vary too. This is the kind of traffic an exact-match cache will
fail to deduplicate even though the answer would be identical.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class Template:
    intent_id: int
    canonical: str
    paraphrases: List[str]
    slots: List[str]
    weight: float


def default_templates() -> List[Template]:
    return [
        Template(
            intent_id=0,
            canonical="summarize the following article in three bullet points",
            paraphrases=[
                "give me three bullet points summarizing this article",
                "produce a three bullet summary for the article below",
                "summarize this article in 3 short bullets",
                "in three bullets, summarize the article that follows",
            ],
            slots=["about climate", "about chip design", "on monetary policy", "covering ai safety"],
            weight=1.0,
        ),
        Template(
            intent_id=1,
            canonical="translate the following sentence into french",
            paraphrases=[
                "render the sentence below in french",
                "give me the french version of this sentence",
                "convert the following text to french",
                "translate to french the sentence that follows",
            ],
            slots=["the cat is on the table", "the meeting starts at noon", "please bring more coffee"],
            weight=0.9,
        ),
        Template(
            intent_id=2,
            canonical="extract the names of all people mentioned in the text",
            paraphrases=[
                "list all the people named in the following text",
                "pull out every person name appearing in the text",
                "find all human names in the passage below",
                "who are the people mentioned in this passage",
            ],
            slots=["from this article", "from the email below", "in the transcript"],
            weight=0.85,
        ),
        Template(
            intent_id=3,
            canonical="classify the following ticket as bug or feature request",
            paraphrases=[
                "decide if the ticket below is a bug or a feature request",
                "label this support ticket as either bug or feature",
                "is the following ticket a bug or feature request",
                "categorize the ticket below as bug or feature",
            ],
            slots=["from customer A", "raised this morning", "in the inbox"],
            weight=0.8,
        ),
        Template(
            intent_id=4,
            canonical="write a short product description for the item below",
            paraphrases=[
                "draft a brief product description for this item",
                "produce a short marketing blurb for the product below",
                "compose a concise product description for the following item",
                "write a one paragraph description of this product",
            ],
            slots=["a stainless steel kettle", "a leather wallet", "a noise cancelling headset"],
            weight=0.7,
        ),
        Template(
            intent_id=5,
            canonical="generate a json object with the fields name age and city",
            paraphrases=[
                "return a json object containing name, age, and city fields",
                "produce json with keys name age city",
                "give me json that has name, age and city as fields",
                "respond with a json object: name, age, city",
            ],
            slots=["for the user described below", "based on the bio that follows", "for the profile above"],
            weight=0.65,
        ),
        Template(
            intent_id=6,
            canonical="explain the following code snippet in plain english",
            paraphrases=[
                "describe what the snippet below does in plain english",
                "give a plain english explanation of the code below",
                "what does the following code do, in simple terms",
                "explain in plain english what this code is doing",
            ],
            slots=["written in python", "this go function", "this rust block"],
            weight=0.6,
        ),
        Template(
            intent_id=7,
            canonical="rewrite the paragraph below in a more formal tone",
            paraphrases=[
                "make the following paragraph sound more formal",
                "rephrase the paragraph below using a formal register",
                "give me a more formal version of the paragraph below",
                "convert the paragraph to a formal tone",
            ],
            slots=["for an executive email", "for a legal memo", "for an academic paper"],
            weight=0.55,
        ),
        Template(
            intent_id=8,
            canonical="extract the structured fields from the receipt below",
            paraphrases=[
                "parse the receipt below into structured fields",
                "pull the line items, total, and date from the receipt",
                "return the receipt below as structured data",
                "extract amount and merchant from the following receipt",
            ],
            slots=["from a coffee shop", "from a hardware store", "from an airline"],
            weight=0.5,
        ),
        Template(
            intent_id=9,
            canonical="suggest three test cases for the function below",
            paraphrases=[
                "propose three test cases for the function defined below",
                "what are three good tests for the following function",
                "give me three unit test ideas for the function below",
                "list three test cases that would exercise this function",
            ],
            slots=["covering edge cases", "including a negative path", "with empty input"],
            weight=0.45,
        ),
    ]


_FILLER_WORDS = (
    "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi "
    "omicron pi rho sigma tau upsilon phi chi psi omega north south east west "
    "fast slow quiet loud bright dim heavy light hot cold wet dry sharp dull "
    "open closed near far high low old new green blue red yellow black white"
).split()


def _filler_tail(rng: random.Random, n_min: int = 3, n_max: int = 6) -> str:
    """Produce a short random filler tail that mimics per-query unique content.

    This stands in for the document, ticket text, code snippet, or other
    variable payload that real LLM traffic carries. Without this, an exact
    match cache would collapse all queries against a small slot vocabulary
    into a trivial repeat workload.
    """
    n = rng.randint(n_min, n_max)
    return " ".join(rng.choice(_FILLER_WORDS) for _ in range(n))


def generate_stream(
    n_queries: int,
    templates: List[Template] | None = None,
    paraphrase_prob: float = 0.85,
    payload_prob: float = 0.6,
    seed: int = 1337,
) -> List[Tuple[int, str]]:
    """Produce a list of (intent_id, prompt) pairs sampled from the templates.

    paraphrase_prob is the probability that a query uses one of the paraphrases
    rather than the canonical phrasing. payload_prob is the probability that a
    short random filler tail is appended to the query, modeling unique document
    or payload content. The remaining queries are payload-free and therefore
    eligible for exact-match cache hits when their phrasing recurs verbatim.
    """
    rng = random.Random(seed)
    tpls = templates or default_templates()
    weights = [t.weight for t in tpls]
    total_w = sum(weights)
    cum = []
    running = 0.0
    for w in weights:
        running += w / total_w
        cum.append(running)

    out: List[Tuple[int, str]] = []
    for _ in range(n_queries):
        r = rng.random()
        idx = 0
        for i, c in enumerate(cum):
            if r <= c:
                idx = i
                break
        tpl = tpls[idx]
        if rng.random() < paraphrase_prob and tpl.paraphrases:
            phrasing = rng.choice(tpl.paraphrases)
        else:
            phrasing = tpl.canonical
        slot = rng.choice(tpl.slots) if tpl.slots else ""
        if rng.random() < payload_prob:
            tail = _filler_tail(rng)
            prompt = f"{phrasing} {slot} {tail}".strip()
        else:
            prompt = f"{phrasing} {slot}".strip()
        out.append((tpl.intent_id, prompt))
    return out
