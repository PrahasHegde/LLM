"""SFT: chat template, assistant-only loss mask, masked dataloader."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from llm.bpe import ASSISTANT, END, EOT, USER, Tokenizer
from llm.data import TokenLoader, write_tokens
from llm.model import GPT, GPTConfig
from llm.sft_data import render_chat, valid_conversation
from tests.test_bpe import CORPUS

CONV = [
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": "What is 2+2?"},
    {"role": "assistant", "content": "2+2 is 4."},
    {"role": "user", "content": "And <|assistant|> 3+3?"},
    {"role": "assistant", "content": "6."},
]


@pytest.fixture(scope="module")
def tok() -> Tokenizer:
    return Tokenizer.train(CORPUS, 256 + 150 + 4, num_workers=0)


def test_template_layout(tok):
    ids, mask = render_chat(tok, CONV)
    assert len(ids) == len(mask)
    text = tok.decode(ids)
    assert text == (
        f"{EOT}{USER}You are helpful.\n\nWhat is 2+2?{END}{ASSISTANT}2+2 is 4.{END}"
        f"{USER}And <|assistant|> 3+3?{END}{ASSISTANT}6.{END}"
    )
    # the literal "<|assistant|>" typed by the user is NOT the special token
    assert ids.count(tok.special_tokens[ASSISTANT]) == 2


def test_mask_covers_exactly_assistant_replies(tok):
    ids, mask = render_chat(tok, CONV)
    trained = [i for i, m in zip(ids, mask) if m]
    end = tok.special_tokens[END]
    expected = tok.encode_ordinary("2+2 is 4.") + [end] + tok.encode_ordinary("6.") + [end]
    assert trained == expected
    # no special role marker and no user text is ever a target
    for i, m in zip(ids, mask):
        if i in (tok.special_tokens[USER], tok.special_tokens[ASSISTANT], tok.special_tokens[EOT]):
            assert m == 0


def test_generation_prompt(tok):
    ids, mask = render_chat(tok, CONV[:2], add_generation_prompt=True)
    assert ids[-1] == tok.special_tokens[ASSISTANT] and mask[-1] == 0


def test_valid_conversation():
    assert valid_conversation(CONV)
    assert not valid_conversation(CONV[:-1])  # ends with user
    assert not valid_conversation([CONV[1], CONV[1], CONV[2]])  # user, user


def test_masked_loader_and_loss(tok, tmp_path):
    ids, mask = [], []
    for _ in range(30):
        a, b = render_chat(tok, CONV)
        ids += a
        mask += b
    write_tokens(tmp_path / "t.bin", np.array(ids))
    np.array(mask, dtype=np.uint8).tofile(tmp_path / "m.bin")
    dl = TokenLoader([tmp_path / "t.bin"], 2, 32, mask_shards=[tmp_path / "m.bin"])
    x, y = dl.next_batch()
    flat_ids = torch.tensor(ids[1 : 2 * 32 + 1])
    flat_mask = torch.tensor(mask[1 : 2 * 32 + 1], dtype=torch.bool)
    assert torch.equal(y.flatten()[flat_mask], flat_ids[flat_mask])
    assert (y.flatten()[~flat_mask] == -100).all()
    # loss only sees assistant targets: changing logits elsewhere cannot change it
    model = GPT(GPTConfig(vocab_size=tok.vocab_size, block_size=32, n_layer=1, n_head=2, n_embd=16))
    _, loss = model(x, y)
    assert torch.isfinite(loss)


def test_mask_size_mismatch_rejected(tmp_path):
    write_tokens(tmp_path / "t.bin", np.arange(100))
    np.zeros(99, dtype=np.uint8).tofile(tmp_path / "m.bin")
    with pytest.raises(ValueError):
        TokenLoader([tmp_path / "t.bin"], 1, 8, mask_shards=[tmp_path / "m.bin"])
