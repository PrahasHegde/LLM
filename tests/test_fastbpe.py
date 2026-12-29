"""The Rust encoder must produce exactly the same ids as the reference bpe.py."""

from __future__ import annotations

import random

import numpy as np
import pytest

from llm.bpe import EOT, USER, Tokenizer
from llm.fast import fast_encoder, has_fastbpe

pytestmark = pytest.mark.skipif(not has_fastbpe(), reason="fastbpe extension not built")

from tests.test_bpe import CORPUS, TRICKY  # noqa: E402


def random_text(rng: random.Random, n: int) -> str:
    """Random strings mixing ASCII, whitespace, digits, accents, CJK, emoji, RTL."""
    pools = [
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
        "0123456789",
        " \t\n\r\x0b\x0c\u00a0\u2003\u3000",
        ".,;:!?'\"()[]{}-_/\\@#$%^&*+=<>|~`",
        "éèêëàâäôöûüçñßøåæœ",
        "日本語中文字한국어",
        "😀🦄🚀👍🏽‍♀️",
        "עברית العربية русский हिन्दी",
        "'s 're 've 'll 'd 'm 'T",
    ]
    return "".join(rng.choice(rng.choice(pools)) for _ in range(n))


@pytest.fixture(scope="module")
def tok() -> Tokenizer:
    return Tokenizer.train(CORPUS, vocab_size=256 + 200 + 4, num_workers=0)


@pytest.fixture(scope="module")
def enc(tok):
    return fast_encoder(tok)


@pytest.mark.parametrize("text", CORPUS[:6] + TRICKY)
def test_same_ids_fixed(tok, enc, text):
    assert enc.encode_ordinary(text) == tok.encode_ordinary(text)
    assert enc.encode(text, True) == tok.encode(text, "all")


def test_same_ids_fuzz(tok, enc):
    rng = random.Random(0)
    for _ in range(3000):
        text = random_text(rng, rng.randint(0, 80))
        assert enc.encode_ordinary(text) == tok.encode_ordinary(text), repr(text)


def test_specials(tok, enc):
    text = f"{USER}hi there{EOT}<|end{EOT}"
    assert enc.encode(text, True) == tok.encode(text, "all")
    assert enc.encode(text, False) == tok.encode_ordinary(text)


def test_batch_and_u16(tok, enc):
    docs = CORPUS[:6] + TRICKY
    assert enc.encode_batch(docs) == [tok.encode_ordinary(d) for d in docs]
    buf = np.frombuffer(enc.encode_batch_u16(docs, tok.eot_id), dtype=np.uint16)
    expected = []
    for d in docs:
        expected += [tok.eot_id] + tok.encode_ordinary(d)
    assert buf.tolist() == expected


def test_multiple_encoders_do_not_share_cache(tok, enc):
    other = Tokenizer.train(CORPUS, vocab_size=256 + 20 + 4, num_workers=0)
    enc2 = fast_encoder(other)
    text = CORPUS[0]
    assert enc.encode_ordinary(text) == tok.encode_ordinary(text)
    assert enc2.encode_ordinary(text) == other.encode_ordinary(text)
    assert enc.encode_ordinary(text) == tok.encode_ordinary(text)
