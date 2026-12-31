"""Compare the SFT and DPO chat models on the same prompts with automatic behaviour metrics.

Prompts: the 30 chat prompts of the Tier 3 evaluation (llm/eval_prompts.py) plus ``--n_heldout``
UltraFeedback test prompts that DPO never trained on (skipping the pairs used for its held-out
metrics). Both models sample with the same seed per prompt (temperature 0.7, top-k 50).

Metrics per model: mean reply length in tokens, share of replies that end on their own (emit
``<|end|>`` before ``--max_new_tokens``), share of replies stuck in a loop (some 4-token sequence
occurs 3+ times), mean distinct-4-gram ratio, and how often a reply contains "revised version"
(a habit of the SFT model). It also writes the prompts with both replies in random order, labelled
A/B, for a blind side-by-side comparison; the key goes to ``checkpoints/dpo/blind_key.json`` (kept apart until judging is done).

    python scripts/eval_dpo.py --dpo checkpoints/dpo/best.pt
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download

from llm.eval_prompts import CHAT_PROMPTS
from llm.evaluate import load_checkpoint
from llm.inference import chat_ids, chat_stop_ids


def generate(lm, prompt: str, max_new: int, seed: int) -> tuple[list[int], bool]:
    """Reply token ids and whether the model stopped on its own."""
    ids = chat_ids(lm.tok, [{"role": "user", "content": prompt}])
    stops = chat_stop_ids(lm.tok)
    out: list[int] = []
    dev = next(lm.model.parameters()).device
    x = torch.tensor([ids], device=dev)
    gen = torch.Generator(device=dev).manual_seed(seed)
    for t in lm.model.stream(x, max_new, temperature=0.7, top_k=50, generator=gen):
        t = int(t)
        if t in stops:
            return out, True
        out.append(t)
    return out, False


def loop_stats(ids: list[int], n: int = 4) -> tuple[bool, float]:
    """(some n-gram occurs 3+ times, distinct n-grams / n-grams)."""
    grams = [tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)]
    if not grams:
        return False, 1.0
    c = Counter(grams)
    return max(c.values()) >= 3, len(c) / len(grams)


def heldout_prompts(n: int, skip: int, max_chars: int = 600) -> list[str]:
    path = hf_hub_download("HuggingFaceH4/ultrafeedback_binarized", "data/test_prefs-00000-of-00001.parquet",
                           repo_type="dataset")
    prompts = pq.read_table(path, columns=["prompt"]).column("prompt").to_pylist()[skip:]
    return [p for p in prompts if len(p) <= max_chars][:n]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sft", default="hf:prahasH10/gpt2-124m-chat/best.pt")
    ap.add_argument("--dpo", default="checkpoints/dpo/best.pt")
    ap.add_argument("--n_heldout", type=int, default=100)
    ap.add_argument("--skip", type=int, default=1000, help="test rows used for DPO's held-out metrics")
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out_dir", type=Path, default=Path("READ/results/dpo"))
    args = ap.parse_args(argv)
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sets = {"tier3_chat": list(CHAT_PROMPTS), "ultrafeedback_heldout": heldout_prompts(args.n_heldout, args.skip)}
    models = {"sft": args.sft, "dpo": args.dpo}
    replies: dict[str, dict[str, list[dict]]] = {}
    for name, spec in models.items():
        lm = load_checkpoint(spec, device)
        replies[name] = {}
        for sname, prompts in sets.items():
            rows = []
            for i, p in enumerate(prompts):
                ids, ended = generate(lm, p, args.max_new_tokens, seed=i)
                text = lm.tok.decode(ids)
                looping, distinct = loop_stats(ids)
                rows.append({"prompt": p, "reply": text, "tokens": len(ids), "ended": ended, "looping": looping,
                             "distinct4": distinct, "revised": "revised version" in text.lower()})
            replies[name][sname] = rows
            print(f"{name} / {sname}: done", flush=True)
        del lm
    summary = {name: {sname: {
        "n": len(rows),
        "mean_tokens": sum(r["tokens"] for r in rows) / len(rows),
        "ended": sum(r["ended"] for r in rows) / len(rows),
        "looping": sum(r["looping"] for r in rows) / len(rows),
        "distinct4": sum(r["distinct4"] for r in rows) / len(rows),
        "revised": sum(r["revised"] for r in rows) / len(rows)} for sname, rows in by_set.items()}
        for name, by_set in replies.items()}
    (args.out_dir / "replies.json").write_text(json.dumps(replies, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out_dir / "behaviour.json").write_text(json.dumps(summary, indent=2))
    # blind side-by-side file
    rng = random.Random(0)
    key, lines = [], ["# Blind side-by-side: two chat models, same prompt and seed", "",
                      "Order is random per prompt; the key was kept apart until the judging was done.", ""]
    k = 0
    for sname in sets:
        for i in range(len(sets[sname])):
            pair = [("sft", replies["sft"][sname][i]["reply"]), ("dpo", replies["dpo"][sname][i]["reply"])]
            rng.shuffle(pair)
            k += 1
            key.append({"id": k, "set": sname, "A": pair[0][0], "B": pair[1][0]})
            lines += [f"## {k}. ({sname})", "", "**User:** " + sets[sname][i].replace("\n", " "), "",
                      "**A:** " + pair[0][1].replace("\n", " "), "", "**B:** " + pair[1][1].replace("\n", " "), ""]
    (args.out_dir / "blind_pairs.md").write_text("\n".join(lines), encoding="utf-8")
    Path("checkpoints/dpo").mkdir(parents=True, exist_ok=True)
    Path("checkpoints/dpo/blind_key.json").write_text(json.dumps(key, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
