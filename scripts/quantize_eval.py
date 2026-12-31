"""Measure post-training quantization of the Tier 2 model: size, quality and CPU speed.

Variants: fp32 (reference); our weight-only int8 (per channel) and int4 (groups of 64 and 128)
from ``llm/quantize.py``; PyTorch's dynamic int8 (``torch.ao``: int8 weights *and* activations,
fbgemm int8 kernels) as the speed reference.

Quality (CPU, fixed data): val loss and bits/byte on the first ``--val_tokens`` of the FineWeb-Edu
val split, top-1 agreement with fp32 on the same tokens, HellaSwag acc_norm on the first
``--hellaswag_limit`` examples. Speed (CPU, batch 1): prompt prefill tokens/s and greedy decode
tokens/s with the KV cache. Results are cached per variant and task in ``--out_dir``.

    python scripts/quantize_eval.py --tasks quality
    python scripts/quantize_eval.py --tasks speed          # on an idle machine
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from llm.evaluate import docs_to_stream, hellaswag_eval, load_checkpoint, load_hellaswag, val_text_docs
from llm.inference import completion_ids
from llm.quantize import quantize_model, state_bytes

VARIANTS = {
    "fp32": "reference",
    "int8": "ours: int8 weights, one scale per output channel",
    "int4_g128": "ours: int4 weights, one scale per 128 weights",
    "int4_g64": "ours: int4 weights, one scale per 64 weights",
    "torch_dynamic_int8": "torch.ao dynamic quantization: int8 weights + activations (fbgemm kernels)",
    "torch_dynamic_int8_mixed": "same, but the MLP down-projections (mlp.c_proj) stay fp32",
}


def build(model: nn.Module, variant: str) -> nn.Module:
    if variant == "fp32":
        return model
    if variant == "int8":
        return quantize_model(model, 8)
    if variant.startswith("int4_g"):
        return quantize_model(model, 4, int(variant.removeprefix("int4_g")))
    if variant == "torch_dynamic_int8":
        return torch.ao.quantization.quantize_dynamic(copy.deepcopy(model), {nn.Linear}, dtype=torch.qint8)
    if variant == "torch_dynamic_int8_mixed":
        from torch.ao.quantization import default_dynamic_qconfig

        keep_fp32 = {n for n, _ in model.named_modules() if n.endswith("mlp.c_proj")}
        spec = {n: default_dynamic_qconfig for n, mod in model.named_modules()
                if isinstance(mod, nn.Linear) and n not in keep_fp32}
        return torch.ao.quantization.quantize_dynamic(copy.deepcopy(model), spec, dtype=torch.qint8)
    raise ValueError(variant)


@torch.no_grad()
def stream_eval(model: nn.Module, tokens: np.ndarray, T: int, batch: int = 8) -> tuple[float, int, np.ndarray]:
    """Summed NLL, target count and argmax predictions over non-overlapping windows."""
    t = torch.from_numpy(tokens.astype(np.int64))
    n = (len(t) - 1) // T
    nll, preds = 0.0, []
    for i in range(0, n, batch):
        starts = range(i * T, min(i + batch, n) * T, T)
        x = torch.stack([t[s : s + T] for s in starts])
        y = torch.stack([t[s + 1 : s + T + 1] for s in starts])
        logits, _ = model(x)
        nll += float(F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="sum"))
        preds.append(logits.argmax(-1).view(-1).numpy())
    return nll, n * T, np.concatenate(preds)


@torch.no_grad()
def activation_outliers(model: nn.Module, tokens: np.ndarray, T: int) -> dict[str, dict[str, float]]:
    """Per layer type and layer: max |activation| / median |activation| at each Linear's input (one window)."""
    stats: dict[str, dict[str, float]] = {}
    hooks = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and ".h." in name:
            def f(_m, inp, _o, name=name):
                a = inp[0].detach().abs().flatten().float()
                stats[name] = {"max": float(a.max()), "median": float(a.median())}
            hooks.append(mod.register_forward_hook(f))
    model(torch.from_numpy(tokens[:T].astype(np.int64))[None])
    for h in hooks:
        h.remove()
    return stats


def layer_sensitivity(model: nn.Module, tokens: np.ndarray, T: int, ref_loss: float) -> dict[str, float]:
    """Loss increase when only one Linear type (all layers) gets torch dynamic int8."""
    from torch.ao.quantization import default_dynamic_qconfig

    out = {}
    for kind in ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"):
        spec = {n: default_dynamic_qconfig for n, _ in model.named_modules() if n.endswith(kind)}
        m = torch.ao.quantization.quantize_dynamic(copy.deepcopy(model), spec, dtype=torch.qint8)
        nll, n, _ = stream_eval(m, tokens, T)
        out[kind] = nll / n - ref_loss
    return out


@torch.no_grad()
def speed(model: nn.Module, prompt_ids: list[int], new_tokens: int, prefill_len: int) -> dict[str, float]:
    """Prefill tokens/s of one ``prefill_len`` forward and greedy decode tokens/s with the KV cache."""
    x = torch.tensor([(prompt_ids * prefill_len)[:prefill_len]])
    model(x)  # warm-up
    t0 = time.perf_counter()
    for _ in range(3):
        model(x)
    prefill = 3 * prefill_len / (time.perf_counter() - t0)
    idx = torch.tensor([prompt_ids])
    list(model.stream(idx, 8, temperature=0, use_cache=True))  # warm-up
    t0 = time.perf_counter()
    n = sum(1 for _ in model.stream(idx, new_tokens, temperature=0, use_cache=True))
    return {"prefill_tok_s": prefill, "decode_tok_s": n / (time.perf_counter() - t0)}


def report(res: dict, args: argparse.Namespace) -> str:
    ref = res.get("fp32", {})
    L = ["# Post-training quantization of the Tier 2 model (110M)", "",
         f"Model `{args.model}`. Quality on CPU: the first {args.val_tokens:,} tokens of the FineWeb-Edu val split "
         f"(whole documents) and the first {args.hellaswag_limit:,} HellaSwag examples. Speed on CPU (Ryzen 7 6800H, "
         f"{args.threads} threads), batch 1: one {args.prefill_len}-token prefill and {args.new_tokens} greedy "
         "tokens with the KV cache. Size = `torch.save(state_dict)` bytes (tied embedding stored once).", "",
         "| variant | what | size (MB) | vs fp32 | val loss | delta loss | bits/byte | top-1 = fp32 | HellaSwag | "
         "prefill tok/s | decode tok/s |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for v, what in VARIANTS.items():
        r = res.get(v)
        if not r:
            continue
        q, s = r.get("quality", {}), r.get("speed", {})
        f = lambda key, fmt: format(q[key], fmt) if key in q else "-"  # noqa: E731
        dl = f"{q['val_loss'] - ref['quality']['val_loss']:+.4f}" if q and "quality" in ref and v != "fp32" else "-"
        sz = f"{r['bytes'] / 1e6:.0f}" if "bytes" in r else "-"
        ratio = f"{ref['bytes'] / r['bytes']:.2f}x smaller" if "bytes" in r and "bytes" in ref and v != "fp32" else "-"
        L.append(f"| {v} | {what} | {sz} | {ratio} | {f('val_loss', '.4f')} | {dl} | {f('bits_per_byte', '.4f')} | "
                 f"{f('top1_agree', '.2%')} | {f('hellaswag_acc_norm', '.4f')} | "
                 f"{s['prefill_tok_s']:,.0f} | {s['decode_tok_s']:,.1f} |" if s else
                 f"| {v} | {what} | {sz} | {ratio} | {f('val_loss', '.4f')} | {dl} | {f('bits_per_byte', '.4f')} | "
                 f"{f('top1_agree', '.2%')} | {f('hellaswag_acc_norm', '.4f')} | - | - |")
    if "outliers" in res:
        o, sens = res["outliers"]["stats"], res["outliers"]["sensitivity"]
        L += ["", "## Why activation quantization fails: outliers", "",
              "Loss increase when only one layer type (all 12 layers) gets torch dynamic int8 "
              f"(same {res['outliers']['val_tokens']:,} val tokens):", "",
              "| layer type | delta loss |", "|---|---|"]
        L += [f"| {k} | {v:+.4f} |" for k, v in sens.items()]
        L += ["", "max |x| / median |x| of each layer's input on one 1024-token window:", "",
              "| layer | attn.c_attn | attn.c_proj | mlp.c_fc | mlp.c_proj |", "|---|---|---|---|---|"]
        layers = sorted({int(k.split(".h.")[1].split(".")[0]) for k in o})
        for i in layers:
            cells = []
            for kind in ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"):
                st = o.get(f"transformer.h.{i}.{kind}")
                cells.append(f"{st['max'] / st['median']:,.0f}" if st else "-")
            L.append(f"| {i} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="hf:prahasH10/gpt2-124m-fineweb/best.pt")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--tasks", default="quality,outliers,speed")
    ap.add_argument("--val_tokens", type=int, default=250_000)
    ap.add_argument("--hellaswag_limit", type=int, default=1000)
    ap.add_argument("--new_tokens", type=int, default=200)
    ap.add_argument("--prefill_len", type=int, default=512)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out_dir", type=Path, default=Path("READ/results/quantization"))
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache = args.out_dir / "results.json"
    res: dict = json.loads(cache.read_text()) if cache.exists() else {}
    lm = load_checkpoint(args.model, "cpu")
    tasks = args.tasks.split(",")
    tokens = ref_preds = n_bytes = None
    if "quality" in tasks:
        tokens, n_bytes = docs_to_stream(lm.tok, val_text_docs("data/fineweb", lm.tok, max_tokens=args.val_tokens))
        hs = load_hellaswag(limit=args.hellaswag_limit)
    variants = args.variants.split(",")
    if "quality" in tasks and "fp32" not in variants:
        variants = ["fp32"] + variants  # agreement needs the fp32 predictions
    if "outliers" in tasks:
        if tokens is None:
            tokens, n_bytes = docs_to_stream(lm.tok, val_text_docs("data/fineweb", lm.tok, max_tokens=args.val_tokens))
        T = lm.model.cfg.block_size
        sub = tokens[: 100 * T + 1]  # sensitivity on ~100k tokens: 4 extra quantized passes
        nll, n, _ = stream_eval(lm.model, sub, T)
        res["outliers"] = {"stats": activation_outliers(lm.model, tokens, T), "val_tokens": n,
                           "sensitivity": layer_sensitivity(lm.model, sub, T, nll / n)}
        print("sensitivity:", res["outliers"]["sensitivity"], flush=True)
        cache.write_text(json.dumps(res, indent=2))
        tasks = [t for t in tasks if t != "outliers"]
    for v in (variants if {"quality", "speed"} & set(tasks) else []):
        m = build(lm.model, v)
        r = res.setdefault(v, {})
        r["bytes"] = state_bytes(m)
        if "quality" in tasks:
            t0 = time.time()
            nll, n, preds = stream_eval(m, tokens, lm.model.cfg.block_size)
            if v == "fp32":
                ref_preds = preds
            hsr = hellaswag_eval(m, lm.tok, hs, "cpu")
            r["quality"] = {"val_loss": nll / n, "bits_per_byte": nll / math.log(2) / n_bytes, "val_tokens": n,
                            "top1_agree": float((preds == ref_preds).mean()),
                            "hellaswag_acc_norm": hsr["hellaswag_acc_norm"], "hellaswag_n": hsr["n"]}
            print(f"{v}: {r['quality']}  ({time.time() - t0:.0f} s)", flush=True)
        if "speed" in tasks:
            r["speed"] = speed(m, completion_ids(lm.tok, "The water cycle describes how"), args.new_tokens,
                               args.prefill_len)
            print(f"{v}: {r['speed']}", flush=True)
        cache.write_text(json.dumps(res, indent=2))
    (args.out_dir / "report.md").write_text(report(res, args), encoding="utf-8")
    print(report(res, args))


if __name__ == "__main__":
    main()
