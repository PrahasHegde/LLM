"""Tools: streaming decode, chat history fitting, KV-cache benchmark, ablation summary, plots, app."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import torch

from llm.bpe import Tokenizer
from llm.evaluate import LoadedModel
from llm.inference import chat_ids, completion_ids, fit_chat_history, has_chat_tokens, stream_text
from llm.model import GPT, GPTConfig

TEXTS = ["Le café était très bon. Un thé? Non, un café! 日本語のテキスト。 Emoji: 🙂🙂"] * 30


@pytest.fixture(scope="module")
def tok() -> Tokenizer:
    return Tokenizer.train(TEXTS, 290, num_workers=1)


@pytest.fixture(scope="module")
def lm(tok: Tokenizer) -> LoadedModel:
    torch.manual_seed(0)
    m = GPT(GPTConfig(vocab_size=tok.vocab_size, block_size=48, n_layer=1, n_head=2, n_embd=32)).eval()
    return LoadedModel("tiny", m, tok, {})


def test_stream_text_equals_full_decode(lm: LoadedModel) -> None:
    """Pieces may split multi-byte UTF-8 characters; joined they must equal one decode of all ids."""
    ids = completion_ids(lm.tok, "Le café")
    streamed = "".join(stream_text(lm.model, lm.tok, ids, 30, set(), temperature=1.0, top_k=None, seed=3))
    g = torch.Generator().manual_seed(3)
    out = lm.model.generate(torch.tensor([ids]), 30, temperature=1.0, generator=g)
    assert streamed == lm.tok.decode(out[0, len(ids):].tolist())


def test_stream_text_stops_and_cache_matches(lm: LoadedModel) -> None:
    ids = completion_ids(lm.tok, "Un")
    a = "".join(stream_text(lm.model, lm.tok, ids, 40, set(), temperature=0, use_cache=True))
    b = "".join(stream_text(lm.model, lm.tok, ids, 40, set(), temperature=0, use_cache=False))
    assert a == b
    first = int(lm.model(torch.tensor([ids]), last_only=True)[0][0, -1].argmax())
    assert "".join(stream_text(lm.model, lm.tok, ids, 40, {first}, temperature=0)) == ""


def test_fit_chat_history_drops_oldest_pairs(tok: Tokenizer) -> None:
    assert has_chat_tokens(tok)
    msgs = [{"role": "system", "content": "sys"}]
    for i in range(6):
        msgs += [{"role": "user", "content": f"question {i} " * 3}, {"role": "assistant", "content": "answer " * 5}]
    msgs.append({"role": "user", "content": "last question"})
    full = len(chat_ids(tok, msgs))
    fitted = fit_chat_history(tok, msgs, max_len=full // 2, reserve=10)
    assert fitted[0]["role"] == "system" and fitted[-1]["content"] == "last question"
    assert fitted[1]["role"] == "user" and len(chat_ids(tok, fitted)) <= full // 2 - 10
    assert fit_chat_history(tok, msgs, max_len=10_000, reserve=10) == msgs


def test_kv_cache_benchmark(lm: LoadedModel) -> None:
    from scripts.sample import benchmark

    table = benchmark(lm, "Le", [8, 20], torch.device("cpu"))
    rows = table.splitlines()[2:]
    assert len(rows) == 2 and all(r.rstrip().endswith("| yes |") for r in rows)


def _fake_run(d: Path, final_val: float, model: dict) -> None:
    d.mkdir(parents=True)
    cols = ["step", "tokens", "loss", "lr", "grad_norm", "dt_ms", "tok_per_s", "mfu", "peak_mem_gb",
            "elapsed_h", "est_cost_usd", "val_loss", "hellaswag"]
    nan = "nan"
    with open(d / "log.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for s in range(1, 21):
            w.writerow([s, s * 1000, 5 - s * 0.1, 1e-3, 1.0, 10, 1000.0, 0.1, 1.0, s / 100, 0, nan, nan])
            if s % 10 == 0:
                w.writerow([s, s * 1000] + [nan] * 7 + [s / 100, 0, final_val + (20 - s) * 0.1, 0.25 + s / 200])
    (d / "config.json").write_text(json.dumps({"model": model}))


def test_ablation_summary(tmp_path: Path) -> None:
    from scripts.ablate import summarize

    m = GPTConfig(vocab_size=64, block_size=16, n_layer=1, n_head=2, n_embd=16).to_dict()
    for v, losses in {"baseline": (3.0, 3.2), "gqa": (3.5, 3.5)}.items():
        for seed, loss in zip((1, 2), losses):
            _fake_run(tmp_path / f"{v}_s{seed}", loss, m)
    md = tmp_path / "ablation.md"
    s = summarize(tmp_path, ["baseline", "gqa"], [1, 2], md)
    assert s["baseline"]["val_loss_mean"] == pytest.approx(3.1)
    assert s["baseline"]["val_loss_std"] == pytest.approx(0.1414, abs=1e-4)
    assert s["gqa"]["val_loss_std"] == 0.0 and s["gqa"]["step"] == 20
    assert "+0.4000" in md.read_text()  # delta vs baseline


def test_plots_render(tmp_path: Path) -> None:
    from scripts.plot_logs import main

    m = GPTConfig(vocab_size=64, block_size=16, n_layer=1, n_head=2, n_embd=16).to_dict()
    sweep = tmp_path / "sweep"
    for v in ("baseline", "gelu_mlp"):
        for seed in (1, 2):
            _fake_run(sweep / f"{v}_s{seed}", 3.0 + seed * 0.01, m)
    run = sweep / "baseline_s1"
    base = tmp_path / "gpt2.json"
    base.write_text(json.dumps([{"model": "gpt2", "hellaswag_acc_norm": 0.297}]))
    for kind, args in (("loss", [run]), ("compare", [run, sweep / "gelu_mlp_s1"]), ("ablation", [sweep]),
                       ("hellaswag", [run])):
        out = tmp_path / f"{kind}.png"
        main([kind, *map(str, args), "--out", str(out), "--baseline", str(base)])
        assert out.stat().st_size > 10_000


def test_app_builds_and_streams(lm: LoadedModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import app

    monkeypatch.setenv("BASE_MODEL", "fake")
    monkeypatch.setenv("CHAT_MODEL", "fake")
    monkeypatch.setattr(app, "get_model", lambda spec: lm)
    monkeypatch.setattr(app, "get_index", lambda: None)  # no retrieval: answer from memory
    assert app.build() is not None
    outs = list(app.complete_fn("Le café", 10, 0.0, 0, 1.0))
    assert outs and outs[-1].startswith("Le café")
    hist = [{"role": "user", "content": "Un thé?"}, {"role": "assistant", "content": [{"type": "text", "text": "Non"}]}]
    assert isinstance(list(app.chat_fn("Un café!", hist, 10, 0.0))[-1], str)


def test_app_chat_with_retrieval(lm: LoadedModel, monkeypatch: pytest.MonkeyPatch) -> None:
    import app
    from llm.retrieval import BM25Index

    idx = BM25Index.build(["Café: Le café est une boisson.", "Thé: Le thé est une boisson chaude."])
    monkeypatch.setenv("CHAT_MODEL", "fake")
    monkeypatch.setattr(app, "get_model", lambda spec: lm)
    monkeypatch.setattr(app, "get_index", lambda: idx)
    hist = [{"role": "user", "content": "Un thé?"}, {"role": "assistant", "content": "Non" + app.SOURCES + "Thé"}]
    out = list(app.chat_fn("Un café?", hist, 5, 0.0, "", True))[-1]
    assert out.endswith(app.SOURCES + "Café")  # only the passage that matches the question
    assert app.SOURCES not in list(app.chat_fn("Un café?", [], 5, 0.0, "", False))[-1]
