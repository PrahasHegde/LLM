"""DPO: pair encoding scores only the final reply, the loss matches the formula, training moves rewards."""

import math

import numpy as np
import pytest
import torch

from llm.bpe import END, Tokenizer
from llm.dpo import PairData, dpo_loss, encode_pair, save_pairs, sequence_logps
from llm.model import GPT, GPTConfig


CORPUS = "What is the capital of France? Paris is the capital. I like cheese. Lyon. Rome is nice and warm. " * 20


@pytest.fixture(scope="module")
def tok() -> Tokenizer:
    return Tokenizer.train(CORPUS, 256 + 60 + 4, num_workers=0)


def convs(reply_a="Paris is the capital.", reply_b="I like cheese."):
    prompt = [{"role": "user", "content": "What is the capital of France?"}]
    return prompt + [{"role": "assistant", "content": reply_a}], prompt + [{"role": "assistant", "content": reply_b}]


def test_encode_pair_masks_exactly_the_reply(tok):
    c, r = convs()
    c_ids, c_m, r_ids, r_m = encode_pair(tok, c, r, 1024)
    for ids, m, text in ((c_ids, c_m, "Paris is the capital."), (r_ids, r_m, "I like cheese.")):
        scored = [t for t, k in zip(ids, m) if k]
        assert tok.decode(scored[:-1]) == text and scored[-1] == tok.special_tokens[END]
    n = len(r_ids)
    assert encode_pair(tok, c, r, n - 1) is None  # too long
    assert encode_pair(tok, c, [{"role": "user", "content": "other"}, r[1]], 1024) is None  # different prompts


def test_pair_data_round_trip_and_targets(tok, tmp_path):
    pairs = [encode_pair(tok, *convs(), 1024), encode_pair(tok, *convs("Lyon.", "Rome is nice and warm."), 1024)]
    save_pairs(tmp_path / "p.npz", pairs)
    d = PairData(tmp_path / "p.npz")
    assert len(d) == 2
    x, y = d.batch([0, 1], pad_id=0)
    assert x.shape[0] == 4  # chosen 0, chosen 1, rejected 0, rejected 1
    for row, (ids, m) in zip(range(4), [(pairs[0][0], pairs[0][1]), (pairs[1][0], pairs[1][1]),
                                        (pairs[0][2], pairs[0][3]), (pairs[1][2], pairs[1][3])]):
        want = [t if k else -100 for t, k in zip(ids[1:], m[1:])]
        assert y[row, : len(want)].tolist() == want and (y[row, len(want):] == -100).all()
        assert x[row, : len(ids) - 1].tolist() == ids[:-1]


def test_dpo_loss_formula():
    pi_c, pi_r = torch.tensor([-10.0, -5.0]), torch.tensor([-12.0, -4.0])
    ref_c, ref_r = torch.tensor([-11.0, -5.0]), torch.tensor([-11.0, -5.0])
    loss, m = dpo_loss(pi_c, pi_r, ref_c, ref_r, beta=0.5)
    margins = [0.5 * (1 - (-1)), 0.5 * (0 - 1)]
    want = sum(-math.log(1 / (1 + math.exp(-z))) for z in margins) / 2
    assert float(loss) == pytest.approx(want, rel=1e-6)
    assert m["reward_acc"] == 0.5
    # at initialisation (policy == reference) the loss is log 2
    assert float(dpo_loss(ref_c, ref_r, ref_c, ref_r, 0.1)[0]) == pytest.approx(math.log(2))


def test_dpo_steps_raise_held_in_reward_accuracy(tok, tmp_path):
    torch.manual_seed(0)
    pairs = [encode_pair(tok, *convs(f"Paris. {i}", f"Cheese {i} cheese."), 1024) for i in range(8)]
    save_pairs(tmp_path / "p.npz", pairs)
    d = PairData(tmp_path / "p.npz")
    model = GPT(GPTConfig(vocab_size=tok.vocab_size, block_size=128, n_layer=2, n_head=2, n_embd=64))
    x, y = d.batch(range(8), pad_id=0)
    with torch.no_grad():
        ref = sequence_logps(model.eval(), x, y)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(20):
        lp = sequence_logps(model, x, y)
        loss, _ = dpo_loss(lp[:8], lp[8:], ref[:8], ref[8:], beta=0.1)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        lp = sequence_logps(model, x, y)
    loss, m = dpo_loss(lp[:8], lp[8:], ref[:8], ref[8:], beta=0.1)
    assert m["reward_acc"] == 1.0 and float(loss) < math.log(2) - 0.1
    assert np.isfinite(float(loss))
