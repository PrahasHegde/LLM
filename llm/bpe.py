"""Byte-level BPE tokenizer, written from scratch.

This is the *reference* implementation: readable, fully tested, and the source of
truth that the Rust encoder (``fastbpe``) must match token-for-token.

Design
------
* **Pre-tokenization** with the GPT-4 (cl100k) split regex, so merges never cross
  word / number / punctuation boundaries.
* **Byte base vocabulary**: every one of the 256 byte values is a token, so any
  UTF-8 string can be encoded (no ``<unk>``) and decoding is an exact round-trip.
* **Special tokens** (``<|endoftext|>``, chat tokens) get ids after the merges.
  They are only produced by ``encode`` when explicitly allowed, never from
  ordinary text, so a user cannot inject ``<|assistant|>`` by typing it.
* **Training** uses incremental pair counts plus a lazy max-heap: after each merge
  only the words that contain the merged pair are updated, instead of recounting
  the whole corpus (O(merges x corpus) -> roughly O(corpus + touched words)).

The merge table is stored generically as ``(left_id, right_id, new_id)`` with
rank = position in the list, and the 256 byte -> id mapping is explicit. That
lets the same class load OpenAI's GPT-2 vocabulary (whose byte ids are permuted)
for the evaluation-only GPT-2 comparison.
"""

from __future__ import annotations

import heapq
import json
import os
import warnings
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from multiprocessing import Pool
from pathlib import Path

import regex

# GPT-4 / cl100k pre-tokenization pattern. Possessive quantifiers (?+, ++) are
# supported by the `regex` module (and by Rust's fancy-regex).
GPT4_PATTERN = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*"""
    r"""|\s*[\r\n]|\s+(?!\S)|\s+"""
)
# GPT-2 pattern, only used when loading OpenAI's GPT-2 tokenizer for evaluation.
GPT2_PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

EOT = "<|endoftext|>"
USER = "<|user|>"
ASSISTANT = "<|assistant|>"
END = "<|end|>"
DEFAULT_SPECIALS: tuple[str, ...] = (EOT, USER, ASSISTANT, END)

Pair = tuple[int, int]


def _merge_ids(ids: list[int], pair: Pair, new_id: int) -> list[int]:
    """Replace every non-overlapping occurrence of ``pair`` (left to right) by ``new_id``."""
    out: list[int] = []
    i, n = 0, len(ids)
    a, b = pair
    while i < n:
        if i < n - 1 and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def _special_splitter(specials: Iterable[str]) -> regex.Pattern | None:
    specials = sorted(specials, key=len, reverse=True)  # longest first
    if not specials:
        return None
    return regex.compile("(" + "|".join(regex.escape(s) for s in specials) + ")")


def _count_words_chunk(args: tuple[list[str], str, tuple[str, ...]]) -> Counter[str]:
    """Worker: pre-tokenize a batch of documents and count the pieces."""
    texts, pattern, specials = args
    pat = regex.compile(pattern)
    splitter = _special_splitter(specials)
    counts: Counter[str] = Counter()
    for text in texts:
        parts = splitter.split(text) if splitter else [text]
        for part in parts:
            if part in specials:
                continue  # special tokens are never learned as merges
            counts.update(pat.findall(part))
    return counts


def _batched(texts: Iterable[str], size: int) -> Iterator[list[str]]:
    batch: list[str] = []
    for t in texts:
        batch.append(t)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


class Tokenizer:
    """Byte-level BPE tokenizer.

    Attributes:
        pattern: pre-tokenization regex.
        merges: ``(left, right, new_id)`` triples; list index is the merge rank.
        byte_ids: ``byte_ids[b]`` is the token id of the single byte ``b``.
        special_tokens: name -> id.
    """

    def __init__(
        self,
        merges: list[tuple[int, int, int]],
        special_tokens: dict[str, int],
        pattern: str = GPT4_PATTERN,
        byte_ids: list[int] | None = None,
    ) -> None:
        self.pattern = pattern
        self.merges = [tuple(m) for m in merges]
        self.byte_ids = list(byte_ids) if byte_ids is not None else list(range(256))
        if len(self.byte_ids) != 256:
            raise ValueError("byte_ids must have 256 entries")
        self.special_tokens = dict(special_tokens)
        self._pat = regex.compile(pattern)
        self._special_pat = _special_splitter(self.special_tokens)
        # rank lookup used by encode: pair -> (rank, new_id)
        self._ranks: dict[Pair, tuple[int, int]] = {
            (a, b): (r, new) for r, (a, b, new) in enumerate(self.merges)
        }
        # id -> bytes
        self.vocab: dict[int, bytes] = {tid: bytes([b]) for b, tid in enumerate(self.byte_ids)}
        for a, b, new in self.merges:
            self.vocab[new] = self.vocab[a] + self.vocab[b]
        for name, tid in self.special_tokens.items():
            self.vocab[tid] = name.encode("utf-8")
        self.inverse_special = {v: k for k, v in self.special_tokens.items()}
        self._cache: dict[str, list[int]] = {}

    # ------------------------------------------------------------------ props
    @property
    def vocab_size(self) -> int:
        """Number of token ids (max id + 1)."""
        return max(self.vocab) + 1

    @property
    def eot_id(self) -> int:
        return self.special_tokens[EOT]

    # --------------------------------------------------------------- training
    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int,
        special_tokens: Iterable[str] = DEFAULT_SPECIALS,
        pattern: str = GPT4_PATTERN,
        num_workers: int | None = None,
        batch_docs: int = 2000,
        verbose: bool = False,
    ) -> Tokenizer:
        """Learn a BPE vocabulary of ``vocab_size`` ids (bytes + merges + specials).

        Args:
            texts: iterable of documents.
            vocab_size: total vocabulary size including the special tokens.
            special_tokens: special token strings, assigned the last ids.
            pattern: pre-tokenization regex.
            num_workers: processes for pre-tokenization (0 = in-process).
            batch_docs: documents per worker task.
            verbose: print progress every 500 merges.
        """
        specials = tuple(special_tokens)
        n_merges = vocab_size - 256 - len(specials)
        if n_merges < 0:
            raise ValueError("vocab_size too small for 256 bytes + special tokens")
        word_counts = cls._count_words(texts, pattern, specials, num_workers, batch_docs)
        merges = train_merges(word_counts, n_merges, verbose=verbose)
        if len(merges) < n_merges:
            warnings.warn(
                f"corpus ran out of pairs after {len(merges)} merges; "
                f"vocab_size is {256 + len(merges) + len(specials)}, not {vocab_size}",
                stacklevel=2,
            )
        triples = [(a, b, 256 + i) for i, (a, b) in enumerate(merges)]
        first_special = 256 + len(triples)
        special_map = {s: first_special + i for i, s in enumerate(specials)}
        return cls(triples, special_map, pattern)

    @staticmethod
    def _count_words(
        texts: Iterable[str],
        pattern: str,
        specials: tuple[str, ...],
        num_workers: int | None,
        batch_docs: int,
    ) -> Counter[str]:
        if num_workers is None:
            num_workers = max(1, (os.cpu_count() or 2) - 1)
        tasks = ((batch, pattern, specials) for batch in _batched(texts, batch_docs))
        total: Counter[str] = Counter()
        if num_workers <= 1:
            for t in tasks:
                total.update(_count_words_chunk(t))
        else:
            with Pool(num_workers) as pool:
                for c in pool.imap_unordered(_count_words_chunk, tasks, chunksize=1):
                    total.update(c)
        return total

    # --------------------------------------------------------------- encoding
    def _bpe(self, piece: str) -> list[int]:
        """Encode one pre-tokenized piece: repeatedly apply the lowest-rank merge."""
        cached = self._cache.get(piece)
        if cached is not None:
            return cached
        ids = [self.byte_ids[b] for b in piece.encode("utf-8")]
        ranks = self._ranks
        while len(ids) >= 2:
            best_rank, best_new, best_pair = None, -1, (-1, -1)
            for pair in zip(ids, ids[1:]):
                hit = ranks.get(pair)
                if hit is not None and (best_rank is None or hit[0] < best_rank):
                    best_rank, best_new = hit
                    best_pair = pair
            if best_rank is None:
                break
            ids = _merge_ids(ids, best_pair, best_new)
        if len(self._cache) < 500_000:
            self._cache[piece] = ids
        return ids

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode text, treating special-token strings as ordinary text."""
        out: list[int] = []
        for piece in self._pat.findall(text):
            out.extend(self._bpe(piece))
        return out

    def encode(self, text: str, allowed_special: str | set[str] = "none") -> list[int]:
        """Encode text.

        Args:
            text: input string.
            allowed_special: ``"all"``, ``"none"`` or a set of special-token strings
                that are turned into their ids when they appear literally.
        """
        if allowed_special == "none" or self._special_pat is None:
            return self.encode_ordinary(text)
        allowed = set(self.special_tokens) if allowed_special == "all" else set(allowed_special)
        out: list[int] = []
        for part in self._special_pat.split(text):
            if not part:
                continue
            if part in allowed:
                out.append(self.special_tokens[part])
            else:
                out.extend(self.encode_ordinary(part))
        return out

    def decode_bytes(self, ids: Iterable[int]) -> bytes:
        return b"".join(self.vocab[i] for i in ids)

    def decode(self, ids: Iterable[int], errors: str = "replace") -> str:
        """Decode ids to text. A partial UTF-8 sequence becomes U+FFFD with ``errors='replace'``."""
        return self.decode_bytes(ids).decode("utf-8", errors=errors)

    # ------------------------------------------------------------ persistence
    def to_dict(self) -> dict:
        return {
            "type": "byte_level_bpe",
            "version": 1,
            "pattern": self.pattern,
            "byte_ids": self.byte_ids,
            "merges": [list(m) for m in self.merges],
            "special_tokens": self.special_tokens,
        }

    def save(self, path: str | os.PathLike) -> None:
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def from_dict(cls, d: dict) -> Tokenizer:
        if d.get("type") != "byte_level_bpe":
            raise ValueError("not a byte_level_bpe tokenizer file")
        return cls(
            [tuple(m) for m in d["merges"]], d["special_tokens"], d["pattern"], d["byte_ids"]
        )

    @classmethod
    def load(cls, path: str | os.PathLike) -> Tokenizer:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_gpt2_files(cls, vocab_json: str | os.PathLike, merges_txt: str | os.PathLike) -> Tokenizer:
        """Load OpenAI's GPT-2 tokenizer (``vocab.json`` + ``merges.txt``).

        Used only to evaluate the official GPT-2 weights with the same scoring code.
        GPT-2 stores bytes as printable unicode characters; we invert that mapping.
        """
        byte_to_char = _gpt2_bytes_to_unicode()
        enc: dict[str, int] = json.loads(Path(vocab_json).read_text(encoding="utf-8"))
        byte_ids = [enc[byte_to_char[b]] for b in range(256)]
        merges: list[tuple[int, int, int]] = []
        lines = Path(merges_txt).read_text(encoding="utf-8").splitlines()
        for line in lines:
            if not line or line.startswith("#version"):
                continue
            a, b = line.split(" ")
            merges.append((enc[a], enc[b], enc[a + b]))
        return cls(merges, {EOT: enc[EOT]}, GPT2_PATTERN, byte_ids)


def train_merges(word_counts: dict[str, int], n_merges: int, verbose: bool = False) -> list[Pair]:
    """Core BPE training on a ``piece -> count`` table.

    Incremental algorithm:
      * ``pair_counts[p]``: weighted count of pair ``p`` over all words.
      * ``where[p]``: indices of words that (may) contain ``p``; entries can be stale.
      * a max-heap of ``(-count, pair)``; entries go stale when counts drop and are
        fixed lazily on pop. Ties break towards the smallest pair, deterministically.

    Merging ``(a, b) -> z`` only *creates* pairs that contain ``z``; every other
    pair's count can only fall. So a popped entry whose stored count is larger
    than the true count is simply re-pushed with the true count, and new pairs are
    pushed once after each merge.
    """
    words: list[list[int]] = []
    counts: list[int] = []
    for piece, c in word_counts.items():
        b = list(piece.encode("utf-8"))
        if len(b) >= 2:
            words.append(b)
            counts.append(c)

    pair_counts: dict[Pair, int] = defaultdict(int)
    where: dict[Pair, set[int]] = defaultdict(set)
    for wi, w in enumerate(words):
        c = counts[wi]
        for p in zip(w, w[1:]):
            pair_counts[p] += c
            where[p].add(wi)
    heap = [(-c, p) for p, c in pair_counts.items()]
    heapq.heapify(heap)

    merges: list[Pair] = []
    while len(merges) < n_merges and heap:
        neg, p = heapq.heappop(heap)
        cur = pair_counts.get(p, 0)
        if cur <= 0:
            continue
        if -neg != cur:  # stale entry: re-insert with the true count
            heapq.heappush(heap, (-cur, p))
            continue
        new_id = 256 + len(merges)
        merges.append(p)
        touched: set[Pair] = set()
        for wi in where.pop(p, ()):
            w = words[wi]
            nw = _merge_ids(w, p, new_id)
            if len(nw) == len(w):
                continue  # stale index: word no longer contains p
            c = counts[wi]
            for q in zip(w, w[1:]):
                pair_counts[q] -= c
            for q in zip(nw, nw[1:]):
                pair_counts[q] += c
                if new_id in q:
                    where[q].add(wi)
                    touched.add(q)
            words[wi] = nw
        pair_counts.pop(p, None)
        for q in touched:
            if pair_counts[q] > 0:
                heapq.heappush(heap, (-pair_counts[q], q))
        if verbose and len(merges) % 500 == 0:
            print(f"  merge {len(merges)}/{n_merges}: {p} -> {new_id} (count {cur})")
    return merges


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    """GPT-2's reversible byte -> printable-unicode-char mapping."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
    bs += list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))
