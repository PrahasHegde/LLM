"""Tests for the reference byte-level BPE tokenizer."""

from __future__ import annotations

from collections import Counter

import pytest

from llm.bpe import (
    ASSISTANT,
    DEFAULT_SPECIALS,
    EOT,
    GPT4_PATTERN,
    Tokenizer,
    _merge_ids,
    train_merges,
)

CORPUS = [
    "Once upon a time, there was a little girl named Lily. She loved to play outside.",
    "One day, Lily saw a big red ball in the park! \"Can I play?\" she asked.",
    "The quick brown fox jumps over the lazy dog 1234567 times.\n\n",
    "Tabs\tand   spaces   \r\n and newlines\n\n\nare whitespace.",
    "Unicode: hÃ©llo wÃ¶rld, naÃ¯ve cafÃ©, æ—¥æœ¬èªžã®ãƒ†ã‚­ã‚¹ãƒˆ, í•œêµ­ì–´, emoji ðŸ¦„ðŸš€ðŸ‘ðŸ½, Î©â‰ˆÃ§âˆšâˆ«.",
    "Contractions: don't, I'm, we've, they're, she'll, it's, I'd, DON'T.",
] * 20

TRICKY = [
    "",
    " ",
    "\n",
    "   leading and trailing   ",
    "a\r\n\r\nb",
    "ðŸ˜€ðŸ˜€ðŸ˜€ ðŸ³ï¸â€ðŸŒˆ family: ðŸ‘¨â€ðŸ‘©â€ðŸ‘§â€ðŸ‘¦",
    "Combining: e\u0301 a\u0308 and zero-width\u200bjoiner\u200d",
    "Mixed 123456789 numbers 3.14159 -42 1e10",
    "<|endoftext|> looks special but is ordinary here",
    "Î•Î»Î»Î·Î½Î¹ÎºÎ¬, Ñ€ÑƒÑÑÐºÐ¸Ð¹, Ø§Ù„Ø¹Ø±Ø¨ÙŠØ©, ×¢×‘×¨×™×ª, à¤¹à¤¿à¤¨à¥à¤¦à¥€",
    "\x00\x01\x7f control chars",
]


def naive_train(word_counts: dict[str, int], n_merges: int) -> list[tuple[int, int]]:
    """Slow, obviously-correct BPE: recount all pairs after every merge."""
    words = {tuple(w.encode("utf-8")): c for w, c in word_counts.items()}
    merges = []
    for i in range(n_merges):
        pc: Counter = Counter()
        for w, c in words.items():
            for p in zip(w, w[1:]):
                pc[p] += c
        if not pc:
            break
        best = min(pc.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        merges.append(best)
        new = {}
        for w, c in words.items():
            nw = tuple(_merge_ids(list(w), best, 256 + i))
            new[nw] = new.get(nw, 0) + c
        words = new
    return merges


@pytest.fixture(scope="module")
def tok() -> Tokenizer:
    return Tokenizer.train(CORPUS, vocab_size=256 + 200 + len(DEFAULT_SPECIALS), num_workers=0)


def test_merge_ids_non_overlapping():
    assert _merge_ids([1, 1, 1], (1, 1), 9) == [9, 1]
    assert _merge_ids([1, 1, 1, 1], (1, 1), 9) == [9, 9]
    assert _merge_ids([1, 2, 3, 1, 2], (1, 2), 9) == [9, 3, 9]


def test_wikipedia_example():
    # Classic example: "aaabdaaabac" -> first merge is "aa".
    merges = train_merges({"aaabdaaabac": 1}, 3)
    a, b = ord("a"), ord("b")
    assert merges[0] == (a, a)  # "aa" occurs 4 times
    # After merging: Z a b d Z a b a c -> (Z,a) and (a,b) both occur twice;
    # ties break toward the smaller pair, and (97, 98) < (256, 97).
    assert merges[1] == (a, b)
    assert len(merges) == 3


def test_incremental_matches_naive():
    tok = Tokenizer(merges=[], special_tokens={})
    counts: Counter = Counter()
    for t in CORPUS + TRICKY:
        counts.update(tok._pat.findall(t))
    assert train_merges(dict(counts), 200) == naive_train(dict(counts), 200)


def test_vocab_size_and_specials(tok: Tokenizer):
    assert tok.vocab_size == 256 + 200 + len(DEFAULT_SPECIALS)
    ids = sorted(tok.special_tokens.values())
    assert ids == list(range(256 + 200, 256 + 200 + len(DEFAULT_SPECIALS)))
    assert tok.eot_id == tok.special_tokens[EOT]


@pytest.mark.parametrize("text", CORPUS[:6] + TRICKY)
def test_roundtrip(tok: Tokenizer, text: str):
    ids = tok.encode_ordinary(text)
    assert tok.decode(ids) == text
    assert all(0 <= i < tok.vocab_size for i in ids)


def test_compresses(tok: Tokenizer):
    text = " ".join(CORPUS[:6])
    assert len(tok.encode_ordinary(text)) < 0.6 * len(text.encode("utf-8"))


def test_special_tokens_only_when_allowed(tok: Tokenizer):
    text = f"hello{EOT}world{ASSISTANT}"
    plain = tok.encode(text)  # default: specials are ordinary text
    assert tok.special_tokens[EOT] not in plain
    assert tok.decode(plain) == text
    allowed = tok.encode(text, allowed_special="all")
    assert allowed.count(tok.special_tokens[EOT]) == 1
    assert allowed.count(tok.special_tokens[ASSISTANT]) == 1
    assert tok.decode(allowed) == text
    only_eot = tok.encode(text, allowed_special={EOT})
    assert tok.special_tokens[ASSISTANT] not in only_eot
    assert tok.decode(only_eot) == text


def test_specials_not_learned_in_training():
    with pytest.warns(UserWarning, match="ran out of pairs"):
        t = Tokenizer.train([f"{EOT}ab{EOT}ab"] * 50, vocab_size=256 + 50 + 4, num_workers=0)
    for a, b, new in t.merges:
        assert b"<|" not in t.vocab[new]


def test_save_load(tok: Tokenizer, tmp_path):
    p = tmp_path / "tok.json"
    tok.save(p)
    t2 = Tokenizer.load(p)
    assert t2.merges == tok.merges
    assert t2.special_tokens == tok.special_tokens
    assert t2.pattern == GPT4_PATTERN
    for text in TRICKY + CORPUS[:6]:
        assert t2.encode(text, "all") == tok.encode(text, "all")


def test_parallel_training_identical():
    a = Tokenizer.train(CORPUS, 256 + 100 + 4, num_workers=0)
    b = Tokenizer.train(CORPUS, 256 + 100 + 4, num_workers=2, batch_docs=7)
    assert a.merges == b.merges


def test_partial_utf8_decode(tok: Tokenizer):
    ids = tok.encode_ordinary("ðŸ¦„")
    raw = tok.decode_bytes(ids)
    assert raw == "ðŸ¦„".encode()
    # Decoding a prefix of a multi-byte char must not crash.
    assert isinstance(tok.decode([tok.byte_ids[raw[0]]]), str)
