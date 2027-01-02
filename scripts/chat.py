"""Multi-turn chat in the terminal with an SFT checkpoint.

Example:
    python scripts/chat.py --model checkpoints/sft/best.pt
    python scripts/chat.py --model hf:<user>/<repo>/best.pt --system "You are a concise assistant."
    python scripts/chat.py --model checkpoints/sft_rag/last.pt --rag_index data/wiki_index   # look facts up

Commands: /reset clears the conversation, /quit exits. When the conversation no
longer fits in the context window the oldest turns are dropped.
"""

from __future__ import annotations

import argparse

import torch

from llm.evaluate import load_model
from llm.inference import chat_ids, chat_stop_ids, fit_chat_history, has_chat_tokens, stream_text
from llm.retrieval import BM25Index, rag_user_message


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer")
    ap.add_argument("--system", default="", help="optional system message")
    ap.add_argument("--max_new_tokens", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--rag_index", help="BM25 index dir: prepend the top passages to each question (RAG)")
    ap.add_argument("--k", type=int, default=3, help="passages per question with --rag_index")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    lm = load_model(args.model, device, args.tokenizer)
    if not has_chat_tokens(lm.tok):
        raise SystemExit(f"{lm.name} has no chat special tokens; use an SFT checkpoint")
    index = BM25Index.load(args.rag_index) if args.rag_index else None
    print(f"{lm.name} ({lm.model.num_params() / 1e6:.1f}M params)"
          f"{', retrieval on' if index else ''}. /reset to clear, /quit to exit.\n")

    base: list[dict[str, str]] = [{"role": "system", "content": args.system}] if args.system else []
    messages = list(base)
    while True:
        try:
            user = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user == "/quit":
            break
        if user == "/reset":
            messages = list(base)
            print("(conversation cleared)\n")
            continue
        titles: list[str] = []
        prompt = user
        if index is not None:
            prompt, titles = rag_user_message(index, user, args.k)
        # the passages go into this turn's prompt only; history keeps the plain question
        turn = fit_chat_history(lm.tok, messages + [{"role": "user", "content": prompt}],
                                lm.model.cfg.block_size, args.max_new_tokens)
        print("bot> ", end="", flush=True)
        reply = []
        for piece in stream_text(lm.model, lm.tok, chat_ids(lm.tok, turn), args.max_new_tokens,
                                 chat_stop_ids(lm.tok), args.temperature, args.top_k or None, args.top_p):
            print(piece, end="", flush=True)
            reply.append(piece)
        print(f"\n   [sources: {', '.join(dict.fromkeys(titles))}]\n" if titles else "\n")
        messages = turn[:-1] + [{"role": "user", "content": user}, {"role": "assistant", "content": "".join(reply)}]


if __name__ == "__main__":
    main()
