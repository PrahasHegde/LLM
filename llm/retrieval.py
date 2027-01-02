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


def _bm25_matrix(docs: Sequence[list[str]], k1: float = 1.2, b: float = 0.75,
                 vocab: dict[str, int] | None = None) -> tuple[dict[str, int], sp.csc_matrix]:
    """Vocabulary and (n_docs, n_terms) CSC matrix of BM25 term weights for tokenised docs."""
    vocab = {} if vocab is None else vocab
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    tfs: list[np.ndarray] = []
    lengths = np.zeros(len(docs), dtype=np.float32)
    for i, ts in enumerate(docs):
        lengths[i] = len(ts)
        c = Counter(vocab.setdefault(t, len(vocab)) for t in ts)
        if not c:
            continue
        rows.append(np.full(len(c), i, dtype=np.int32))
        cols.append(np.fromiter(c.keys(), dtype=np.int32, count=len(c)))
        tfs.append(np.fromiter(c.values(), dtype=np.float32, count=len(c)))
    if not rows:
        return vocab, sp.csc_matrix((len(docs), len(vocab)), dtype=np.float32)
    r, c, tf = np.concatenate(rows), np.concatenate(cols), np.concatenate(tfs)
    n = len(docs)
    df = np.bincount(c, minlength=len(vocab)).astype(np.float64)
    idf = np.log1p((n - df + 0.5) / (df + 0.5)).astype(np.float32)
    norm = k1 * (1 - b + b * lengths / max(float(lengths.mean()), 1e-9))
    w = idf[c] * tf * (k1 + 1) / (tf + norm[r])
    return vocab, sp.csc_matrix((w, (r, c)), shape=(n, len(vocab)), dtype=np.float32)


def title_of(passage: str) -> str:
    """The article title a passage starts with (``"{title}: ..."``)."""
    return passage.split(": ", 1)[0]


@dataclass
class BM25Index:
    """Okapi BM25 over a fixed list of ``"{title}: {text}"`` passages.

    ``search`` adds two signals on top of the passage BM25 score (tuned on the GK dev split,
    READ/results/gk/): ``title_weight`` x BM25 of the query against the article *title* alone
    (so "capital of Germany" prefers the article "Germany" over "Cham, Germany"), and
    ``lead_bonus`` for an article's first passage, where its key facts usually are.
    """

    passages: list[str]
    vocab: dict[str, int]
    weights: sp.csc_matrix  # (n_passages, n_terms) float32 BM25 term weights
    title_weight: float = 0.0
    lead_bonus: float = 0.0

    def __post_init__(self) -> None:
        titles = [title_of(p) for p in self.passages]
        self.is_lead = np.array([i == 0 or t != titles[i - 1] for i, t in enumerate(titles)], dtype=bool)
        self._titles = titles
        self._title_index: tuple[dict[str, int], sp.csc_matrix] | None = None

    @classmethod
    def build(cls, passages: Sequence[str], k1: float = 1.2, b: float = 0.75, **kw) -> "BM25Index":
        vocab, mat = _bm25_matrix([terms(p) for p in passages], k1, b)
        return cls(list(passages), vocab, mat, **kw)

    def _bm25(self, vocab: dict[str, int], mat: sp.csc_matrix, query: str) -> np.ndarray:
        ids = sorted({vocab[t] for t in terms(query) if t in vocab})
        if not ids:
            return np.zeros(mat.shape[0], dtype=np.float32)
        return np.asarray(mat[:, ids].sum(axis=1)).ravel()

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every passage for ``query`` (repeated query terms count once)."""
        return self._bm25(self.vocab, self.weights, query)

    def title_scores(self, query: str) -> np.ndarray:
        """BM25 of ``query`` against each passage's article title (title index built on first use)."""
        if self._title_index is None:
            self._title_index = _bm25_matrix([terms(t) for t in self._titles])
        return self._bm25(*self._title_index, query)

    def search(self, query: str, k: int = 3) -> list[tuple[int, float]]:
        """Top-``k`` (passage index, score) pairs, best first; passages without a query term are skipped."""
        body = self.scores(query)
        s = body.copy()
        if self.title_weight:
            s += self.title_weight * self.title_scores(query)
        if self.lead_bonus:
            s += self.lead_bonus * (self.is_lead & (s > 0))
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
    def load(cls, out_dir: str | Path, **kw) -> "BM25Index":
        d = Path(out_dir)
        with open(d / "passages.jsonl", encoding="utf-8") as f:
            passages = [json.loads(line) for line in f]
        vocab = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
        return cls(passages, vocab, sp.load_npz(d / "bm25_weights.npz").tocsc(), **kw)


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
    return rag_prompt(question, hits), [title_of(h) for h in hits]
