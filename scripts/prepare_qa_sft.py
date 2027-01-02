"""Build a short-answer QA SFT mix: factual QA pairs + replayed chat conversations.

The Tier 3 chat model answers in long smoltalk-style replies and often never states
the fact (see READ/results/gk/). This mix teaches direct answers to factual questions,
while replayed smol-smoltalk conversations keep the general chat behaviour.

QA sources (train splits only): google-research-datasets/nq_open, Stanford/web_questions,
allenai/sciq. Any question close to a GK benchmark question (dev or test, content-word
Jaccard >= 0.5) is dropped. The answer is rendered as a short sentence ("Paris.").

Example:
    python scripts/prepare_qa_sft.py --tokenizer data/sft/tokenizer.json --out data/sft_qa
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

from llm.bpe import Tokenizer
from llm.gk_bench import DEV, TEST, is_contaminated
from prepare_sft import build  # sibling script (scripts/ is on sys.path when run)


def clean_question(q: str) -> str:
    """Capitalise the first letter and end with a question mark."""
    q = " ".join(q.strip().split())
    if not q:
        return q
    q = q[0].upper() + q[1:]
    return q if q.endswith("?") else q.rstrip(".") + "?"


def clean_answer(a: str) -> str:
    """Short answer as a sentence: capitalised first letter, final period."""
    a = " ".join(a.strip().split())
    if not a:
        return a
    a = a[0].upper() + a[1:]
    return a if a[-1] in ".!?" else a + "."


def qa_pairs() -> dict[str, list[tuple[str, str]]]:
    """(question, answer) pairs per source, first listed answer only."""
    from datasets import load_dataset

    out: dict[str, list[tuple[str, str]]] = {}
    nq = load_dataset("google-research-datasets/nq_open", split="train").to_list()
    out["nq_open"] = [(r["question"], r["answer"][0]) for r in nq if r["answer"]]
    wq = load_dataset("Stanford/web_questions", split="train").to_list()
    out["web_questions"] = [(r["question"], r["answers"][0]) for r in wq if r["answers"]]
    sq = load_dataset("allenai/sciq", split="train").to_list()
    out["sciq"] = [(r["question"], r["correct_answer"]) for r in sq]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/sft_qa"))
    ap.add_argument("--chat_dataset", default="HuggingFaceTB/smol-smoltalk")
    ap.add_argument("--n_chat", type=int, default=3000, help="replayed chat conversations (train)")
    ap.add_argument("--n_val_qa", type=int, default=1000)
    ap.add_argument("--n_val_chat", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    bench = DEV + TEST

    qa: list[dict] = []
    stats: dict[str, dict[str, int]] = {}
    for src, pairs in qa_pairs().items():
        kept = dropped = 0
        for q, a in pairs:
            q, a = clean_question(q), clean_answer(a)
            if not q or not a or len(a) > 200:
                continue
            if is_contaminated(q, bench):
                dropped += 1
                continue
            qa.append({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]})
            kept += 1
        stats[src] = {"kept": kept, "dropped_benchmark_overlap": dropped}
    rng.shuffle(qa)
    qa_val, qa_train = qa[: args.n_val_qa], qa[args.n_val_qa:]

    # Chat replay: same shuffle + carve as scripts/prepare_sft.py, so chat val stays held out.
    from datasets import load_dataset

    chat = load_dataset(args.chat_dataset, split="train")
    idx = list(range(len(chat)))
    random.Random(args.seed).shuffle(idx)
    chat_val = chat.select(idx[: args.n_val_chat]).to_list()
    chat_train = chat.select(idx[1000: 1000 + args.n_chat]).to_list()

    train_rows = qa_train + chat_train
    val_rows = qa_val + chat_val
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    tok = Tokenizer.load(args.tokenizer)
    meta = {"sources": stats, "chat_dataset": args.chat_dataset, "n_chat": args.n_chat, "seed": args.seed,
            "vocab_size": tok.vocab_size, "qa_train": len(qa_train), "qa_val": len(qa_val)}
    meta["train"] = build(tok, train_rows, args.out, "train")
    meta["val"] = build(tok, val_rows, args.out, "val")
    shutil.copy(args.tokenizer, args.out / "tokenizer.json")
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
