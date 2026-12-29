"""Generate text from a checkpoint (or OpenAI GPT-2), or benchmark the KV cache.

Examples:
    python scripts/sample.py --model checkpoints/laptop_small/best.pt --prompt "Once upon a time"
    python scripts/sample.py --model gpt2 --prompt "The meaning of life is" --num_samples 3 --top_p 0.9
    python scripts/sample.py --model checkpoints/laptop_small/best.pt --benchmark

--benchmark generates the same tokens greedily with and without the KV cache,
checks they are identical, and prints tokens/s for several generation lengths.
Without a cache every step re-runs the whole sequence (O(T^2) attention work per
step); with it each step processes one token against cached keys/values (O(T)).
"""

from __future__ import annotations

import argparse
import sys
import time

import torch

from llm.evaluate import load_model
from llm.inference import completion_ids, stream_text


def benchmark(lm, prompt: str, lengths: list[int], device: torch.device) -> str:
    """Markdown table of greedy decoding speed with vs without the KV cache.

    Runs in fp32: under bf16 the cached and recomputed attention round differently,
    so greedy outputs can legitimately diverge after hundreds of tokens; fp32 makes
    "identical" a test of the cache logic itself.
    """
    model, tok = lm.model, lm.tok
    ids = completion_ids(tok, prompt)
    rows = ["| new tokens | no cache (tok/s) | KV cache (tok/s) | speed-up | identical |", "|---|---|---|---|---|"]
    for n in lengths:
        n = min(n, model.cfg.block_size - len(ids))
        outs, rates = [], []
        for use_cache in (False, True):
            list(stream_text(model, tok, ids, 8, set(), temperature=0, use_cache=use_cache, amp=False))  # warm-up
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = "".join(stream_text(model, tok, ids, n, set(), temperature=0, use_cache=use_cache, amp=False))
            if device.type == "cuda":
                torch.cuda.synchronize()
            rates.append(n / (time.perf_counter() - t0))
            outs.append(out)
        rows.append(f"| {n} | {rates[0]:,.0f} | {rates[1]:,.0f} | {rates[1] / rates[0]:.1f}x | "
                    f"{'yes' if outs[0] == outs[1] else 'NO'} |")
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="gpt2 | path.pt | hf:user/repo/file.pt")
    ap.add_argument("--tokenizer")
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--num_samples", type=int, default=1)
    ap.add_argument("--max_new_tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8, help="0 = greedy")
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--top_p", type=float)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_cache", action="store_true", help="disable the KV cache")
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--bench_lengths", default="64,128,256,448")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    lm = load_model(args.model, device, args.tokenizer)
    print(f"{lm.name}: {lm.model.num_params() / 1e6:.2f}M params on {device}", file=sys.stderr)

    if args.benchmark:
        print(benchmark(lm, args.prompt, [int(x) for x in args.bench_lengths.split(",")], device))
        return
    for i in range(args.num_samples):
        if args.num_samples > 1:
            print(f"--- sample {i + 1}")
        print(args.prompt, end="", flush=True)
        for piece in stream_text(lm.model, lm.tok, completion_ids(lm.tok, args.prompt), args.max_new_tokens,
                                 {lm.tok.eot_id}, args.temperature, args.top_k or None, args.top_p,
                                 seed=args.seed + i, use_cache=not args.no_cache):
            print(piece, end="", flush=True)
        print()


if __name__ == "__main__":
    main()
