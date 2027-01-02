"""Retrieval: passage chunking, BM25 scores vs a brute-force reference, save/load, prompt format."""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import numpy as np

from llm.retrieval import BM25Index, chunk_article, rag_prompt, terms

DOCS = [
    "Paris: Paris is the capital city of France. It is on the river Seine.",
    "Jupiter: Jupiter is the largest planet in the Solar System. It is a gas giant.",
    "Week: A week is a unit of time equal to seven days.",
    "France: France is a country in Western Europe. Its capital is Paris.",
    "Cheetah: The cheetah is the fastest land animal.",
]


def brute_bm25(docs: list[str], query: str, k1: float = 1.2, b: float = 0.75) -> np.ndarray:
    toks = [terms(d) for d in docs]
    n, avg = len(docs), sum(map(len, toks)) / len(docs)
    out = np.zeros(n)
    for t in set(terms(query)):
        df = sum(t in d for d in toks)
        if df == 0:
            continue
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        for i, d in enumerate(toks):
            tf = Counter(d)[t]
            out[i] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avg))
    return out


def test_terms_drop_stopwords_and_punctuation() -> None:
    assert terms("What is the capital of France?") == ["capital", "france"]


def test_bm25_matches_brute_force() -> None:
    idx = BM25Index.build(DOCS)
    for q in ["capital of France", "largest planet", "how many days in a week", "fastest animal on land", "zzz"]:
        np.testing.assert_allclose(idx.scores(q), brute_bm25(DOCS, q), rtol=1e-5, atol=1e-6)


def test_search_ranks_the_answer_first() -> None:
    idx = BM25Index.build(DOCS)
    assert idx.passages[idx.search("What is the largest planet?", 1)[0][0]].startswith("Jupiter")
    assert idx.passages[idx.search("How many days are in a week?", 1)[0][0]].startswith("Week")
    assert idx.search("unrelated zzz words", 3) == []
    top = idx.search("capital France", 2)
    assert {DOCS[i].split(":")[0] for i, _ in top} == {"Paris", "France"}
    assert top[0][1] >= top[1][1]


def test_save_load_roundtrip(tmp_path: Path) -> None:
    idx = BM25Index.build(DOCS)
    idx.save(tmp_path)
    back = BM25Index.load(tmp_path)
    assert back.passages == idx.passages and back.vocab == idx.vocab
    np.testing.assert_allclose(back.scores("capital of France"), idx.scores("capital of France"))


def test_chunk_article() -> None:
    text = "one two three four five\nsix seven\n" + " ".join(f"w{i}" for i in range(12))
    chunks = chunk_article("T", text, max_words=6, max_chunks=3)
    assert chunks[0] == "T: one two three four five"  # next paragraph would not fit -> new chunk
    assert all(c.startswith("T: ") and len(c.split()) - 1 <= 6 for c in chunks)
    assert len(chunks) == 3  # capped
    assert chunk_article("T", "a b c", max_words=6) == ["T: a b c"]
    assert chunk_article("T", "") == []


def test_rag_prompt_format() -> None:
    p = rag_prompt(" Who? ", ["A: x", "B: y"])
    assert p == "Answer the question using the passages.\n\n[1] A: x\n\n[2] B: y\n\nQuestion: Who?"
