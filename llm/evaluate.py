"""Evaluation: validation loss / perplexity / bits-per-byte, HellaSwag, fixed-prompt samples, chat.

The same code scores our checkpoints and OpenAI's GPT-2 124M (its HF weights are
loaded into our own :class:`~llm.model.GPT`, its vocabulary into our own
:class:`~llm.bpe.Tokenizer`), so the comparison is like for like.

Comparing models with different tokenizers: per-token loss is not comparable
(a bigger vocabulary means fewer, harder tokens). **Bits per byte** is: total
negative log-likelihood of the same text, in bits, divided by its UTF-8 length.
The validation text is recovered exactly by decoding our val tokens (BPE
round-trips), then re-encoded with each model's own tokenizer.

HellaSwag (completion style): context + each of 4 endings; the prediction is the
ending with the lowest loss. ``acc`` uses the summed loss of the ending tokens,
``acc_norm`` the mean per token (length-normalized; the number usually reported
for small models). Each row starts with ``<|endoftext|>`` because both our
models and GPT-2 saw it as the document separator in training.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from llm.bpe import END, Tokenizer
from llm.data import list_shards
from llm.model import GPT, GPTConfig

GPT2_REPO = "openai-community/gpt2"
HELLASWAG_REPO = "Rowan/hellaswag"
HELLASWAG_FILE = "data/validation-00000-of-00001.parquet"


# ----------------------------------------------------------------------------- loading
@dataclass
class LoadedModel:
    name: str
    model: GPT
    tok: Tokenizer
    info: dict


def load_gpt2(device: str | torch.device = "cpu") -> LoadedModel:
    """OpenAI GPT-2 124M: HF weights + vocab, into our own model and tokenizer classes."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    sd = load_file(hf_hub_download(GPT2_REPO, "model.safetensors"))
    model = GPT.from_gpt2_state_dict(sd).to(device).eval()
    tok = Tokenizer.from_gpt2_files(hf_hub_download(GPT2_REPO, "vocab.json"),
                                    hf_hub_download(GPT2_REPO, "merges.txt"))
    return LoadedModel("gpt2-124m (OpenAI)", model, tok, {"source": GPT2_REPO, "tokens_seen": None})


def load_checkpoint(spec: str, device: str | torch.device = "cpu", tokenizer: str | None = None) -> LoadedModel:
    """Our checkpoint: a local ``.pt`` or ``hf:<user>/<repo>/<file>.pt``.

    The tokenizer is ``tokenizer`` if given, else ``tokenizer.json`` next to the
    checkpoint (the trainer copies it there), else the run's ``data_dir``.
    """
    from llm.trainer import resolve_checkpoint_path

    path = resolve_checkpoint_path(spec)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ck["model_config"])
    cfg.dropout = 0.0
    model = GPT(cfg)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    if tokenizer is None:
        if spec.startswith("hf:"):
            from huggingface_hub import hf_hub_download

            user, repo, _ = spec[3:].split("/", 2)
            tokenizer = hf_hub_download(f"{user}/{repo}", "tokenizer.json")
        elif (path.parent / "tokenizer.json").exists():
            tokenizer = str(path.parent / "tokenizer.json")
        elif ck.get("train_config"):
            tokenizer = str(Path(ck["train_config"]["data_dir"]) / "tokenizer.json")
        else:
            raise FileNotFoundError(f"no tokenizer.json next to {path}; pass --tokenizer")
    info = {"source": spec, "step": ck.get("step"), "tokens_seen": ck.get("tokens_seen"),
            "params": model.num_params()}
    name = spec if spec.startswith("hf:") else f"{path.parent.name}/{path.name}"
    return LoadedModel(name, model, Tokenizer.load(tokenizer), info)


def load_model(spec: str, device: str | torch.device = "cpu", tokenizer: str | None = None) -> LoadedModel:
    """``gpt2`` for the OpenAI baseline, otherwise one of our checkpoints."""
    return load_gpt2(device) if spec == "gpt2" else load_checkpoint(spec, device, tokenizer)


def autocast_for(device: torch.device) -> Any:
    if device.type == "cuda":
        dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.autocast("cuda", dtype=dt)
    import contextlib

    return contextlib.nullcontext()


# ----------------------------------------------------------------------- encoding help
def batch_encoder(tok: Tokenizer):
    """``f(list[str]) -> list[list[int]]``: the Rust encoder if available and identical, else Python."""
    try:
        from llm.fast import fast_encoder

        enc = fast_encoder(tok)
        probe = "Hello world!  It's 2026:\n\tnumbers 12345, café, 日本語 ...  "
        if enc.encode_ordinary(probe) == tok.encode_ordinary(probe):
            return lambda docs: [list(x) for x in enc.encode_batch(docs)]
    except Exception:
        pass
    return lambda docs: [tok.encode_ordinary(d) for d in docs]


def val_text_docs(data_dir: str | Path, tok: Tokenizer, split: str = "val", max_tokens: int = 0) -> list[str]:
    """Recover the raw validation documents from token shards (exact BPE round trip).

    With ``max_tokens`` only the first that many tokens are used; a document cut
    off by that limit is dropped so every model sees whole documents.
    """
    parts, have = [], 0
    for shard in list_shards(data_dir, split):
        arr = np.fromfile(shard, dtype=np.uint16)
        parts.append(arr)
        have += len(arr)
        if max_tokens > 0 and have >= max_tokens:
            break
    toks = np.concatenate(parts)
    truncated = max_tokens > 0 and len(toks) > max_tokens
    toks = toks[: max_tokens] if truncated else toks
    cuts = np.flatnonzero(toks == tok.eot_id).tolist()
    ends = cuts[1:] + ([] if truncated else [len(toks)])
    return [tok.decode(toks[a + 1 : b].tolist()) for a, b in zip(cuts, ends) if b > a + 1]


# --------------------------------------------------------------------------- LM metrics
def docs_to_stream(tok: Tokenizer, docs: Sequence[str]) -> tuple[np.ndarray, int]:
    """``<|endoftext|>`` + tokens for every doc, concatenated; also the total UTF-8 bytes of the text."""
    enc = batch_encoder(tok)
    ids: list[int] = []
    for d, t in zip(docs, enc(list(docs))):
        ids.append(tok.eot_id)
        ids.extend(t)
    return np.asarray(ids, dtype=np.int64), sum(len(d.encode("utf-8")) for d in docs)


@torch.no_grad()
def stream_nll(model: GPT, tokens: np.ndarray, batch_size: int = 8, device: str | torch.device = "cpu",
               seq_len: int | None = None) -> tuple[float, int]:
    """Summed next-token NLL (nats) over a token stream, in non-overlapping windows.

    Every token after the first is a target exactly once (the trailing partial
    window is included). Returns ``(sum_nll, n_targets)``.
    """
    device = torch.device(device)
    T = seq_len or model.cfg.block_size
    t = torch.from_numpy(np.ascontiguousarray(tokens, dtype=np.int64))
    n_full = (len(t) - 1) // T
    windows = [[s * T for s in range(i, min(i + batch_size, n_full))] for i in range(0, n_full, batch_size)]
    tail = (len(t) - 1) - n_full * T
    total, count = 0.0, 0
    for starts, L in [(w, T) for w in windows] + ([([n_full * T], tail)] if tail else []):
        x = torch.stack([t[s : s + L] for s in starts]).to(device)
        y = torch.stack([t[s + 1 : s + L + 1] for s in starts]).to(device)
        with autocast_for(device):
            logits, _ = model(x)
        total += float(F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="sum"))
        count += y.numel()
    return total, count


def lm_metrics(lm: LoadedModel, docs: Sequence[str], device: str | torch.device = "cpu",
               batch_size: int = 8) -> dict[str, float]:
    """Loss/perplexity per token of this model's tokenizer, plus tokenizer-independent bits/byte."""
    stream, n_bytes = docs_to_stream(lm.tok, docs)
    nll, n = stream_nll(lm.model, stream, batch_size, device)
    loss = nll / n
    return {"val_loss": loss, "val_ppl": math.exp(loss), "bits_per_byte": nll / math.log(2) / n_bytes,
            "val_tokens": n, "val_bytes": n_bytes, "docs": len(docs)}


# ---------------------------------------------------------------------------- HellaSwag
def load_hellaswag(path: str | Path | None = None, limit: int = 0) -> list[dict]:
    """HellaSwag validation set (10,042 examples; ``ctx``, ``endings``, ``label``).

    Default source: the ``Rowan/hellaswag`` validation parquet on the HF Hub (the
    original GitHub jsonl URL is gone). ``path`` may point to a local .jsonl instead.
    """
    if path:
        rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download

        f = hf_hub_download(HELLASWAG_REPO, HELLASWAG_FILE, repo_type="dataset")
        rows = pq.read_table(f, columns=["ctx", "endings", "label"]).to_pylist()
    return rows[:limit] if limit > 0 else rows


def hellaswag_rows(tok: Tokenizer, ex: dict, max_len: int) -> tuple[list[list[int]], list[int]]:
    """Token rows (one per ending) and the index where each ending starts."""
    ctx = [tok.eot_id] + tok.encode_ordinary(ex["ctx"])
    rows, starts = [], []
    for ending in ex["endings"]:
        end = tok.encode_ordinary(" " + ending)
        row = ctx + end
        cut = max(0, len(row) - max_len)  # keep the ending; drop the oldest context tokens
        rows.append(row[cut:])
        starts.append(len(ctx) - cut)
    return rows, starts


def score_endings(logits: torch.Tensor, rows: torch.Tensor, starts: Sequence[int],
                  lengths: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Summed and mean NLL of each row's ending tokens. ``logits`` (R, L, V), ``rows`` (R, L)."""
    # Row by row: a full fp32 copy of (R, L, V) logits is ~1 GB for GPT-2's 50k vocab.
    nll = torch.stack([F.cross_entropy(logits[r, :-1].float(), rows[r, 1:], reduction="none")
                       for r in range(rows.size(0))])  # (R, L-1)
    pos = torch.arange(rows.size(1) - 1, device=rows.device)[None, :] + 1  # position of each target
    s = torch.tensor(starts, device=rows.device)[:, None]
    e = torch.tensor(lengths, device=rows.device)[:, None]
    mask = (pos >= s) & (pos < e)
    summed = (nll * mask).sum(1)
    return summed, summed / mask.sum(1).clamp(min=1)


@torch.no_grad()
def hellaswag_eval(model: GPT, tok: Tokenizer, examples: Sequence[dict], device: str | torch.device = "cpu",
                   batch_examples: int = 8, rank: int = 0, world: int = 1,
                   max_batch_tokens: int = 4096) -> dict[str, float]:
    """Accuracy on ``examples[rank::world]``. Returns counts so DDP ranks can be summed.

    Batches hold up to ``batch_examples`` examples and at most ``max_batch_tokens``
    padded tokens (rows x longest row), so long contexts can't exhaust GPU memory.
    """
    device = torch.device(device)
    was_training = model.training
    model.eval()
    mine = list(examples)[rank::world]
    correct = correct_norm = 0
    encoded = [(*hellaswag_rows(tok, ex, model.cfg.block_size), int(ex["label"])) for ex in mine]
    batches: list[list[tuple]] = [[]]
    for item in encoded:
        cur = batches[-1]
        longest = max([len(r) for it in cur for r in it[0]] + [len(r) for r in item[0]])
        if cur and (len(cur) >= batch_examples or 4 * (len(cur) + 1) * longest > max_batch_tokens):
            batches.append([item])
        else:
            cur.append(item)
    for batch in batches:
        if not batch:
            continue
        all_rows, all_starts, labels = [], [], []
        for rows_, starts_, label in batch:
            all_rows += rows_
            all_starts += starts_
            labels.append(label)
        lengths = [len(r) for r in all_rows]
        L = max(lengths)
        x = torch.zeros(len(all_rows), L, dtype=torch.long)
        for j, r in enumerate(all_rows):
            x[j, : len(r)] = torch.tensor(r)
        x = x.to(device)
        with autocast_for(device):
            logits, _ = model(x)
        summed, mean = score_endings(logits, x, all_starts, lengths)
        summed, mean = summed.view(-1, 4).cpu(), mean.view(-1, 4).cpu()
        lab = torch.tensor(labels)
        correct += int((summed.argmin(1) == lab).sum())
        correct_norm += int((mean.argmin(1) == lab).sum())
    model.train(was_training)
    n = len(mine)
    return {"hellaswag_acc": correct / max(1, n), "hellaswag_acc_norm": correct_norm / max(1, n),
            "correct": correct, "correct_norm": correct_norm, "n": n}


# ------------------------------------------------------------------- samples and chat
def _md(text: str) -> str:
    """One markdown table cell: escape pipes, keep line breaks visible."""
    return text.replace("|", "\\|").replace("\r", "").replace("\n", "<br>").strip()


@torch.no_grad()
def complete(lm: LoadedModel, prompt: str, max_new_tokens: int = 80, temperature: float = 0.8,
             top_k: int | None = 50, seed: int = 0, device: str | torch.device = "cpu") -> str:
    device = torch.device(device)
    ids = [lm.tok.eot_id] + lm.tok.encode_ordinary(prompt)
    g = torch.Generator(device=device).manual_seed(seed)
    out: list[int] = []
    with autocast_for(device):
        for t in lm.model.stream(torch.tensor([ids], device=device), max_new_tokens, temperature=temperature,
                                 top_k=top_k, stop_ids={lm.tok.eot_id}, generator=g):
            if int(t) == lm.tok.eot_id:
                break
            out.append(int(t))
    return lm.tok.decode(out)


@torch.no_grad()
def chat_reply(lm: LoadedModel, user: str, max_new_tokens: int = 150, temperature: float = 0.7,
               top_k: int | None = 50, seed: int = 0, device: str | torch.device = "cpu") -> str:
    """One assistant turn with the SFT chat template; stops at ``<|end|>``."""
    from llm.sft_data import render_chat

    device = torch.device(device)
    ids, _ = render_chat(lm.tok, [{"role": "user", "content": user}], add_generation_prompt=True)
    stop = {lm.tok.special_tokens[END], lm.tok.eot_id}
    g = torch.Generator(device=device).manual_seed(seed)
    out: list[int] = []
    with autocast_for(device):
        for t in lm.model.stream(torch.tensor([ids], device=device), max_new_tokens, temperature=temperature,
                                 top_k=top_k, stop_ids=stop, generator=g):
            if int(t) in stop:
                break
            out.append(int(t))
    return lm.tok.decode(out)


def comparison_table(header: str, prompts: Sequence[str], columns: dict[str, Sequence[str]]) -> str:
    """Markdown table: one row per prompt, one column per model."""
    names = list(columns)
    lines = [f"| {header} | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for i, p in enumerate(prompts):
        lines.append(f"| {_md(p)} | " + " | ".join(_md(columns[n][i]) for n in names) + " |")
    return "\n".join(lines)
