"""GK benchmark: splits, decontamination, scoring, probe."""

from __future__ import annotations

import torch

import llm.gk_bench as gk
from llm.bpe import Tokenizer
from llm.model import GPT, GPTConfig


def test_splits_are_well_formed_and_disjoint() -> None:
    assert len(gk.DEV) == len(gk.TEST) == 40
    qs = [it.question for it in gk.DEV + gk.TEST]
    assert len(set(qs)) == len(qs)
    for it in gk.DEV + gk.TEST:
        assert it.accepted and all(a == a.lower() for a in it.accepted)
        assert len(it.distractors) == 3 and it.correct not in it.distractors
        assert gk.is_correct(it.correct, it), it.question  # the reference answer itself passes


def test_decontamination() -> None:
    assert gk.is_contaminated("what is the capital city of france", gk.DEV)
    assert gk.is_contaminated("Who painted the Mona Lisa painting?", gk.DEV)
    assert not gk.is_contaminated("Who sang the national anthem at the super bowl?", gk.DEV + gk.TEST)
    assert not gk.is_contaminated("what is the?", gk.DEV)  # only stop words -> never matches


def test_is_correct_case_insensitive() -> None:
    it = gk.DEV[0]  # Paris
    assert gk.is_correct("The capital of France is PARIS.", it)
    assert not gk.is_correct("The capital of France is Lyon.", it)


def test_probe_picks_highest_scoring(monkeypatch) -> None:
    items = gk.DEV[:4]
    # correct answer wins for the first 3 items, a distractor wins for the last one
    def fake(model, tok, prefix, cont, device):
        it = next(i for i in items if i.prefix == prefix)
        if it is items[3]:
            return 0.0 if cont == it.distractors[0] else -5.0
        return 0.0 if cont == it.correct else -5.0
    monkeypatch.setattr(gk, "_continuation_logprob", fake)
    assert gk.probe_accuracy(None, None, items) == 0.75


def test_continuation_logprob_matches_manual() -> None:
    tok = Tokenizer.train(["The capital of France is Paris. The cat sat."] * 10, 280, num_workers=1)
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=tok.vocab_size, block_size=32, n_layer=1, n_head=2, n_embd=32)).eval()
    got = gk._continuation_logprob(model, tok, "The capital of France is", "Paris", "cpu")
    p, c = tok.encode_ordinary("The capital of France is"), tok.encode_ordinary(" Paris")
    with torch.no_grad():
        logits, _ = model(torch.tensor([p + c]))
    lp = torch.log_softmax(logits[0].float(), -1)
    want = sum(lp[len(p) - 1 + i, t].item() for i, t in enumerate(c))
    assert abs(got - want) < 1e-5
