"""Evaluate checkpoints (and OpenAI GPT-2 124M) with identical code.

Tasks (``--tasks``, comma separated):
    val        full validation loss / perplexity, plus bits per byte (comparable across tokenizers)
    hellaswag  completion-style HellaSwag on the 10,042 validation examples
    samples    fixed prompts -> completions, one column per model
    chat       ~30 fixed chat prompts with the SFT template (base vs SFT side by side)

Writes ``<out_dir>/results.json`` and ``<out_dir>/report.md``.

Examples:
    python scripts/evaluate.py --model checkpoints/laptop_small/best.pt --data_dir data/tinystories \
        --tasks val,samples --prompts tinystories --out_dir READ/results/tier1
    python scripts/evaluate.py --model gpt2 --model hf:<user>/gpt2-124m-fineweb/best.pt \
        --data_dir data/fineweb --tasks val,hellaswag,samples --prompts web --out_dir READ/results/tier2
    python scripts/evaluate.py --model hf:<user>/gpt2-124m-fineweb/best.pt --model checkpoints/sft/best.pt \
        --tasks chat --out_dir READ/results/tier3
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from llm.bpe import ASSISTANT, END, USER, Tokenizer
from llm.eval_prompts import CHAT_PROMPTS, TINYSTORIES_PROMPTS, WEB_PROMPTS
from llm.evaluate import (
    chat_reply, comparison_table, complete, hellaswag_eval, lm_metrics, load_hellaswag, load_model,
    val_text_docs,
)

PROMPT_SETS = {"tinystories": TINYSTORIES_PROMPTS, "web": WEB_PROMPTS}


def _fmt(v: object, spec: str = ".4f") -> str:
    return "-" if v is None else format(v, spec) if isinstance(v, float) else str(v)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, help="gpt2 | path.pt | hf:user/repo/file.pt")
    ap.add_argument("--tokenizer", help="tokenizer.json for our checkpoints (default: next to the checkpoint)")
    ap.add_argument("--tasks", default="val,hellaswag,samples")
    ap.add_argument("--data_dir", default="data/tinystories", help="val shards + the tokenizer that made them")
    ap.add_argument("--split", default="val")
    ap.add_argument("--val_tokens", type=int, default=0, help="0 = the whole split")
    ap.add_argument("--hellaswag_limit", type=int, default=0, help="0 = all 10,042")
    ap.add_argument("--prompts", default="tinystories", help="tinystories | web | a .txt file (one per line)")
    ap.add_argument("--max_new_tokens", type=int, default=80)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out_dir", type=Path, default=Path("READ/results/eval"))
    args = ap.parse_args(argv)

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    docs = None
    if "val" in tasks:
        data_tok = Tokenizer.load(Path(args.data_dir) / "tokenizer.json")
        docs = val_text_docs(args.data_dir, data_tok, args.split, args.val_tokens)
        print(f"val text: {len(docs):,} docs, {sum(len(d.encode()) for d in docs) / 1e6:.1f} MB")
    hs = load_hellaswag(limit=args.hellaswag_limit) if "hellaswag" in tasks else None
    if "samples" in tasks:
        p = args.prompts
        prompts = PROMPT_SETS[p] if p in PROMPT_SETS else [
            line for line in Path(p).read_text(encoding="utf-8").splitlines() if line.strip()]

    results: list[dict] = []
    samples: dict[str, list[str]] = {}
    chats: dict[str, list[str]] = {}
    for spec in args.model:
        lm = load_model(spec, device, args.tokenizer)
        r: dict = {"model": lm.name, **lm.info, "params": lm.model.num_params()}
        print(f"\n== {lm.name}: {r['params'] / 1e6:.2f}M params")
        if docs is not None:
            t0 = time.time()
            r.update(lm_metrics(lm, docs, device, args.batch_size))
            print(f"val loss {r['val_loss']:.4f} | ppl {r['val_ppl']:.2f} | {r['bits_per_byte']:.4f} bits/byte "
                  f"| {r['val_tokens']:,} tokens | {time.time() - t0:.0f}s")
        if hs is not None:
            t0 = time.time()
            h = hellaswag_eval(lm.model, lm.tok, hs, device, batch_examples=args.batch_size)
            r.update(hellaswag_acc=h["hellaswag_acc"], hellaswag_acc_norm=h["hellaswag_acc_norm"], hellaswag_n=h["n"])
            print(f"HellaSwag acc_norm {h['hellaswag_acc_norm']:.4f} | acc {h['hellaswag_acc']:.4f} "
                  f"| n={h['n']} | {time.time() - t0:.0f}s")
        if "samples" in tasks:
            samples[lm.name] = [complete(lm, p, args.max_new_tokens, device=device) for p in prompts]
        if "chat" in tasks:
            if {USER, ASSISTANT, END} <= set(lm.tok.special_tokens):
                chats[lm.name] = [chat_reply(lm, p, device=device) for p in CHAT_PROMPTS]
            else:  # e.g. OpenAI GPT-2: no chat special tokens in its vocabulary
                chats[lm.name] = ["n/a (no chat tokens)"] * len(CHAT_PROMPTS)
        results.append(r)
        del lm
        if device.type == "cuda":
            torch.cuda.empty_cache()

    args.out_dir.mkdir(parents=True, exist_ok=True)  # again: a long run must not lose results if the dir moved
    (args.out_dir / "results.json").write_text(json.dumps(results, indent=2))
    md = ["# Evaluation report", "",
          f"Generated by `scripts/evaluate.py` on {time.strftime('%Y-%m-%d')}; tasks: {', '.join(tasks)}.", ""]
    md += ["| model | params | tokens seen | val loss | ppl | bits/byte | HellaSwag acc_norm | HellaSwag acc |",
           "|---|---|---|---|---|---|---|---|"]
    for r in results:
        seen = r.get("tokens_seen")
        md.append(f"| {r['model']} | {r['params'] / 1e6:.1f}M | {_fmt(seen and f'{seen / 1e9:.2f}B')} | "
                  f"{_fmt(r.get('val_loss'))} | {_fmt(r.get('val_ppl'), '.2f')} | {_fmt(r.get('bits_per_byte'))} | "
                  f"{_fmt(r.get('hellaswag_acc_norm'))} | {_fmt(r.get('hellaswag_acc'))} |")
    md += ["", "Val loss / perplexity are per token of each model's own tokenizer, so only bits/byte compares "
           "models with different vocabularies. All models are scored on the same validation text."]
    if samples:
        md += ["", "## Samples (temperature 0.8, top-k 50, seed 0)", "", comparison_table("prompt", prompts, samples)]
    if chats:
        md += ["", "## Chat (temperature 0.7, top-k 50, seed 0)", "", comparison_table("user", CHAT_PROMPTS, chats)]
    (args.out_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nwrote {args.out_dir / 'report.md'} and results.json")


if __name__ == "__main__":
    main()
