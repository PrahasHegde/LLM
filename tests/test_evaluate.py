"""Evaluation: HellaSwag scoring, windowed NLL, val text recovery, bits/byte, checkpoint loading."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from llm.bpe import Tokenizer
from llm.evaluate import (
    LoadedModel, comparison_table, complete, docs_to_stream, hellaswag_eval, hellaswag_rows, lm_metrics,
    load_checkpoint, score_endings, stream_nll, val_text_docs,
)
from llm.model import GPT, GPTConfig
from llm.trainer import TrainConfig, train

TEXTS = [
    "The cat sat on the mat. It was a sunny day and the cat was happy.",
    "A dog ran in the park. The dog liked to chase the ball all day long.",
    "Tom had a red car. He drove it to the shop to buy some bread and milk.",
    "Lily saw a bird in the tree. The bird sang a song and Lily smiled.",
] * 20


@pytest.fixture(scope="module")
def tok() -> Tokenizer:
    return Tokenizer.train(TEXTS, 300, num_workers=1)


@pytest.fixture()
def tiny_model(tok: Tokenizer) -> GPT:
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=tok.vocab_size, block_size=32, n_layer=1, n_head=2, n_embd=32)).eval()


def write_split(d: Path, tok: Tokenizer, name: str, docs: list[str]) -> None:
    ids: list[int] = []
    for doc in docs:
        ids += [tok.eot_id] + tok.encode_ordinary(doc)
    np.asarray(ids, dtype=np.uint16).tofile(d / f"{name}.bin")


# ---------------------------------------------------------------------------- HellaSwag
def test_score_endings_sum_vs_mean() -> None:
    V = 5
    rows = torch.tensor([[0, 1, 2, 3], [0, 1, 4, 0]])  # row 1 has a shorter ending (len 3, padded)
    logits = torch.zeros(2, 4, V)
    logits[0, 1, 2] = logits[0, 2, 3] = 2.0  # row 0: both ending tokens likely
    logits[1, 1, 4] = 5.0  # row 1: its single ending token very likely
    summed, mean = score_endings(logits, rows, starts=[2, 2], lengths=[4, 3])
    lp = F.log_softmax(logits, -1)
    exp0 = -(lp[0, 1, 2] + lp[0, 2, 3])
    exp1 = -lp[1, 1, 4]
    torch.testing.assert_close(summed, torch.stack([exp0, exp1]))
    torch.testing.assert_close(mean, torch.stack([exp0 / 2, exp1]))


def test_hellaswag_rows_and_truncation(tok: Tokenizer) -> None:
    ex = {"ctx": "The cat sat on the", "endings": ["mat.", "dog ran", "red car", "bird sang"], "label": 0}
    rows, starts = hellaswag_rows(tok, ex, max_len=64)
    ctx = [tok.eot_id] + tok.encode_ordinary(ex["ctx"])
    for r, s, e in zip(rows, starts, ex["endings"]):
        assert r[:s] == ctx and r[s:] == tok.encode_ordinary(" " + e)
    short, s2 = hellaswag_rows(tok, ex, max_len=6)
    for r, s, e in zip(short, s2, ex["endings"]):
        assert len(r) <= 6 and r[s:] == tok.encode_ordinary(" " + e)  # ending always kept whole


def test_hellaswag_eval_counts_and_rank_split(tok: Tokenizer, tiny_model: GPT) -> None:
    exs = [{"ctx": TEXTS[i % 4][:20], "endings": [t[20:40] for t in TEXTS[:4]], "label": i % 4} for i in range(10)]
    full = hellaswag_eval(tiny_model, tok, exs, batch_examples=3)
    assert full["n"] == 10 and 0 <= full["hellaswag_acc_norm"] <= 1
    parts = [hellaswag_eval(tiny_model, tok, exs, batch_examples=2, rank=r, world=3) for r in range(3)]
    assert sum(p["n"] for p in parts) == 10
    assert sum(p["correct_norm"] for p in parts) == full["correct_norm"]  # batching/padding-invariant
    assert sum(p["correct"] for p in parts) == full["correct"]


# --------------------------------------------------------------------------- LM metrics
@pytest.mark.parametrize("n", [33, 64, 65, 100])
def test_stream_nll_covers_every_target_once(tiny_model: GPT, n: int) -> None:
    g = torch.Generator().manual_seed(n)
    toks = torch.randint(0, tiny_model.cfg.vocab_size, (n,), generator=g).numpy()
    total, count = stream_nll(tiny_model, toks, batch_size=2)
    assert count == n - 1
    ref, T = 0.0, tiny_model.cfg.block_size
    t = torch.from_numpy(toks).long()
    for s in range(0, n - 1, T):
        L = min(T, n - 1 - s)
        logits, _ = tiny_model(t[None, s : s + L])
        ref += float(F.cross_entropy(logits[0], t[s + 1 : s + L + 1], reduction="sum"))
    assert total == pytest.approx(ref, rel=1e-5)


def test_val_text_docs_round_trip(tok: Tokenizer, tmp_path: Path) -> None:
    docs = TEXTS[:6]
    write_split(tmp_path, tok, "val", docs)
    assert val_text_docs(tmp_path, tok) == docs
    n_first_two = 2 + len(tok.encode_ordinary(docs[0])) + len(tok.encode_ordinary(docs[1]))
    assert val_text_docs(tmp_path, tok, max_tokens=n_first_two + 3) == docs[:2]  # partial 3rd doc dropped


def test_lm_metrics_bits_per_byte(tok: Tokenizer, tiny_model: GPT) -> None:
    lm = LoadedModel("tiny", tiny_model, tok, {})
    docs = TEXTS[:5]
    m = lm_metrics(lm, docs, batch_size=4)
    stream, n_bytes = docs_to_stream(tok, docs)
    assert n_bytes == sum(len(d.encode()) for d in docs) and m["val_tokens"] == len(stream) - 1
    assert m["bits_per_byte"] == pytest.approx(m["val_loss"] * m["val_tokens"] / math.log(2) / n_bytes)
    assert m["val_ppl"] == pytest.approx(math.exp(m["val_loss"]))


def test_comparison_table_escapes() -> None:
    md = comparison_table("prompt", ["a|b"], {"m1": ["x\ny"], "m2": ["z"]})
    assert md.splitlines()[0] == "| prompt | m1 | m2 |"
    assert md.splitlines()[2] == "| a\\|b | x<br>y | z |"


# ----------------------------------------------------------- integration with trainer
def test_checkpoint_load_and_hellaswag_hook(tok: Tokenizer, tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    write_split(data, tok, "train", TEXTS * 5)
    write_split(data, tok, "val", TEXTS[:8])
    tok.save(data / "tokenizer.json")
    (data / "meta.json").write_text(json.dumps({"vocab_size": tok.vocab_size}))
    hs = tmp_path / "hs.jsonl"
    hs.write_text("\n".join(json.dumps({"ctx": t[:15], "endings": [u[15:30] for u in TEXTS[:4]], "label": 1})
                            for t in TEXTS[:6]))
    out = tmp_path / "run"
    cfg = TrainConfig(data_dir=str(data), out_dir=str(out), device="cpu", n_layer=1, n_head=2, n_embd=32,
                      block_size=32, micro_batch_size=4, total_batch_tokens=128, max_steps=6, warmup_steps=2,
                      eval_interval=3, eval_iters=1, log_interval=1, sample_tokens=0,
                      hellaswag_every_tokens=384, hellaswag_file=str(hs))
    train(cfg)
    assert (out / "tokenizer.json").exists()
    rows = list(csv.DictReader(open(out / "log.csv")))
    hs_rows = [r for r in rows if r["hellaswag"] != "nan"]
    assert [int(r["step"]) for r in hs_rows] == [3, 6]  # every 384 tokens = 3 steps; last step included

    lm = load_checkpoint(str(out / "best.pt"))
    assert lm.info["step"] in (3, 6) and lm.tok.vocab_size == tok.vocab_size
    assert isinstance(complete(lm, "The cat", max_new_tokens=5), str)
