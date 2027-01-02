"""Reader skill of a RAG model: SQuAD validation questions with the gold passage + BM25 distractors.

Isolates the reader from the retriever: the passage with the answer is always in the prompt,
so accuracy here is the ceiling for end-to-end RAG answers (scripts/eval_gk.py --rag_index).
Score: the greedy reply contains any SQuAD reference answer (case-insensitive).

Example:
    python scripts/eval_reader.py --model checkpoints/sft_rag/last.pt --n 300
"""

from __future__ import annotations

import argparse
import json
import random

import torch
from prepare_rag_sft import reader_example  # sibling script (scripts/ is on sys.path)

from llm.evaluate import load_model
from llm.inference import chat_ids, chat_stop_ids, stream_text
from llm.retrieval import BM25Index


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--index", default="data/wiki_index")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--distractors", type=int, default=2)
    ap.add_argument("--max_passage_tokens", type=int, default=160)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    from datasets import load_dataset

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    index = BM25Index.load(args.index)
    lm = load_model(args.model, device)
    lm.model.eval()
    rows = load_dataset("rajpurkar/squad", split="validation").to_list()
    random.Random(args.seed).shuffle(rows)
    rng = random.Random(0)
    hits = n = 0
    for r in rows:
        if n == args.n:
            break
        ex = reader_example(rng, index, lm.tok, r["question"], f"{r['title'].replace('_', ' ')}: {r['context']}",
                            r["answers"]["text"][0], args.distractors, args.max_passage_tokens)
        if ex is None:
            continue
        reply = "".join(stream_text(lm.model, lm.tok, chat_ids(lm.tok, ex["messages"][:1]), 30,
                                    chat_stop_ids(lm.tok), 0.0, None, 1.0)).lower()
        hits += any(a.lower() in reply for a in r["answers"]["text"])
        n += 1
    print(json.dumps({"model": args.model, "n": n, "distractors": args.distractors, "reader_acc": hits / n}))


if __name__ == "__main__":
    main()
