"""Retrieval for retrieval-augmented generation (RAG): passages + a from-scratch BM25 index.

A small model cannot reliably *recall* facts (READ/results/gk/), but it can copy an answer
out of a passage it is shown. This module splits a corpus (Simple English Wikipedia) into
titled passages, indexes them with Okapi BM25 and formats the top hits into the chat prompt
the reader model is fine-tuned on (scripts/prepare_rag_sft.py).

BM25 score of passage d for query q:

    sum_{t in q} idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
    idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

All per-(passage, term) weights are precomputed into one sparse CSC matrix, so a query
is a column slice + row sum.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import scipy.sparse as sp

STOPWORDS = frozenset("""
a an the and or but if of at by for with about against between into through during before after above below to
from up down in out on off over under again further then once here there when where why how all any both each few
more most other some such no nor not only own same so than too very s t can will just don should now is are was
were be been being have has had having do does did doing i me my we our you your he him his she her it its they
them their what which who whom this that these those am would could also as
""".split())

_WORD = re.compile(r"[a-z0-9]+")


def terms(text: str) -> list[str]:
    """Lower-cased alphanumeric words minus stop words (BM25 index + query terms)."""
    return [w for w in _WORD.findall(text.lower()) if w not in STOPWORDS]


def chunk_article(title: str, text: str, max_words: int = 120, max_chunks: int = 3) -> list[str]:
    """Split an article into at most ``max_chunks`` passages of about ``max_words`` words.

    Paragraphs are packed greedily; a paragraph longer than ``max_words`` is split at word
    boundaries. Each passage starts with ``"{title}: "`` so the reader knows the topic.
    """
    chunks: list[str] = []
    cur: list[str] = []
    for para in text.split("\n"):
        words = para.split()
        while words:
            room = max_words - len(cur)
            if room <= 0 or (cur and len(words) > room and len(words) <= max_words):
                chunks.append(" ".join(cur))
                cur = []
                if len(chunks) == max_chunks:
                    return [f"{title}: {c}" for c in chunks]
                continue
            cur += words[:room]
            words = words[room:]
    if cur and len(chunks) < max_chunks:
        chunks.append(" ".join(cur))
    return [f"{title}: {c}" for c in chunks]


@dataclass
class BM25Index:
    """Okapi BM25 over a fixed list of passages."""

    passages: list[str]
    vocab: dict[str, int]
    weights: sp.csc_matrix  # (n_passages, n_terms) float32 BM25 term weights

    @classmethod
    def build(cls, passages: Sequence[str], k1: float = 1.2, b: float = 0.75) -> "BM25Index":
        vocab: dict[str, int] = {}
        rows: list[np.ndarray] = []
        cols: list[np.ndarray] = []
        tfs: list[np.ndarray] = []
        lengths = np.zeros(len(passages), dtype=np.float32)
        for i, p in enumerate(passages):
            ts = terms(p)
            lengths[i] = len(ts)
            c = Counter(vocab.setdefault(t, len(vocab)) for t in ts)
            if not c:
                continue
            rows.append(np.full(len(c), i, dtype=np.int32))
            cols.append(np.fromiter(c.keys(), dtype=np.int32, count=len(c)))
            tfs.append(np.fromiter(c.values(), dtype=np.float32, count=len(c)))
        r, c, tf = np.concatenate(rows), np.concatenate(cols), np.concatenate(tfs)
        n = len(passages)
        df = np.bincount(c, minlength=len(vocab)).astype(np.float64)
        idf = np.log1p((n - df + 0.5) / (df + 0.5)).astype(np.float32)
        norm = k1 * (1 - b + b * lengths / max(float(lengths.mean()), 1e-9))
        w = idf[c] * tf * (k1 + 1) / (tf + norm[r])
        mat = sp.csc_matrix((w, (r, c)), shape=(n, len(vocab)), dtype=np.float32)
        return cls(list(passages), vocab, mat)

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every passage for ``query`` (repeated query terms count once)."""
        ids = sorted({self.vocab[t] for t in terms(query) if t in self.vocab})
        if not ids:
            return np.zeros(len(self.passages), dtype=np.float32)
        return np.asarray(self.weights[:, ids].sum(axis=1)).ravel()

    def search(self, query: str, k: int = 3) -> list[tuple[int, float]]:
        """Top-``k`` (passage index, score) pairs, best first; passages with score 0 are skipped."""
        s = self.scores(query)
        k = min(k, len(s))
        top = np.argpartition(-s, k - 1)[:k]
        top = top[np.argsort(-s[top], kind="stable")]
        return [(int(i), float(s[i])) for i in top if s[i] > 0]

    def save(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        sp.save_npz(out / "bm25_weights.npz", self.weights, compressed=False)
        (out / "vocab.json").write_text(json.dumps(self.vocab), encoding="utf-8")
        with open(out / "passages.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for p in self.passages:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, out_dir: str | Path) -> "BM25Index":
        d = Path(out_dir)
        with open(d / "passages.jsonl", encoding="utf-8") as f:
            passages = [json.loads(line) for line in f]
        vocab = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
        return cls(passages, vocab, sp.load_npz(d / "bm25_weights.npz").tocsc())


RAG_INSTRUCTION = "Answer the question using the passages."


def rag_prompt(question: str, passages: Iterable[str]) -> str:
    """User message for the reader: numbered passages, then the question."""
    body = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1))
    return f"{RAG_INSTRUCTION}\n\n{body}\n\nQuestion: {question.strip()}"


def passage_fits(tok, text: str, max_tokens: int) -> str:
    """Truncate ``text`` to at most ``max_tokens`` tokens (word boundary), for long SQuAD contexts."""
    words = text.split()
    while words and len(tok.encode_ordinary(" ".join(words))) > max_tokens:
        words = words[: int(len(words) * 0.9)]
    return " ".join(words)



def rag_user_message(index: BM25Index, question: str, k: int = 3) -> tuple[str, list[str]]:
    """The reader prompt for ``question`` with its top-``k`` passages, and those passages' titles."""
    hits = [index.passages[i] for i, _ in index.search(question, k)]
    return rag_prompt(question, hits), [h.split(":", 1)[0] for h in hits]
