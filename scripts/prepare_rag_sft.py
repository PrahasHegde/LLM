"""Build reader SFT data for retrieval-augmented QA: (passages + question) -> short answer.

Each QA example shows 2-3 passages in random order: the gold passage that contains the answer
(SQuAD context or SciQ support) and 1-2 top BM25 hits from the Simple Wikipedia index for
the question, the same kind of text the model sees at inference (llm/retrieval.py). A few
replayed smol-smoltalk conversations keep the general chat behaviour; keep them few, because
the loss is averaged per trained token and a chat reply has ~100x the tokens of a short
answer (v1 of this mix: 3,000 chats = 93% of the trained tokens, reader barely learned). Questions close to a GK
benchmark question (dev or test) are dropped.

Example:
    python scripts/prepare_rag_sft.py --tokenizer data/sft/tokenizer.json --index data/wiki_index \
        --out data/sft_rag
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

from prepare_qa_sft import clean_answer, clean_question  # sibling scripts (scripts/ is on sys.path)
from prepare_sft import build

from llm.bpe import Tokenizer
from llm.gk_bench import DEV, TEST, is_contaminated
from llm.retrieval import BM25Index, passage_fits, rag_prompt


def reader_example(rng: random.Random, index: BM25Index, tok: Tokenizer, question: str, gold: str,
                   answer: str, n_distractors: int, max_passage_tokens: int) -> dict | None:
    """One reader conversation with ``n_distractors`` BM25 distractors, or None if truncation cut the
    answer out of the gold passage."""
    gold = passage_fits(tok, gold, max_passage_tokens)
    if answer.lower() not in gold.lower():
        return None
    hits = [index.passages[i] for i, _ in index.search(question, n_distractors + 2)]
    others = [passage_fits(tok, p, max_passage_tokens) for p in hits if p[:60] != gold[:60]][:n_distractors]
    passages = others + [gold]
    rng.shuffle(passages)
    return {"messages": [{"role": "user", "content": rag_prompt(clean_question(question), passages)},
                         {"role": "assistant", "content": clean_answer(answer)}]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--index", type=Path, default=Path("data/wiki_index"))
    ap.add_argument("--out", type=Path, default=Path("data/sft_rag"))
    ap.add_argument("--n_squad", type=int, default=50_000)
    ap.add_argument("--n_sciq", type=int, default=11_000)
    ap.add_argument("--n_chat", type=int, default=300)
    ap.add_argument("--n_val_squad", type=int, default=500)
    ap.add_argument("--n_val_chat", type=int, default=300)
    ap.add_argument("--min_distractors", type=int, default=1)
    ap.add_argument("--max_distractors", type=int, default=2)
    ap.add_argument("--max_passage_tokens", type=int, default=160)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()
    from datasets import load_dataset

    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    tok = Tokenizer.load(args.tokenizer)
    index = BM25Index.load(args.index)
    bench = DEV + TEST
    stats: dict[str, dict[str, int]] = {}

    def make(rows: list[tuple[str, str, str]], n: int, name: str) -> list[dict]:
        out, dropped, cut = [], 0, 0
        for q, gold, a in rows:
            if len(out) == n:
                break
            if is_contaminated(q, bench):
                dropped += 1
                continue
            n_d = rng.randint(args.min_distractors, args.max_distractors)
            ex = reader_example(rng, index, tok, q, gold, a, n_d, args.max_passage_tokens)
            if ex is None:
                cut += 1
                continue
            out.append(ex)
        stats[name] = {"kept": len(out), "dropped_benchmark_overlap": dropped, "dropped_answer_truncated": cut,
                       "answer_tokens": sum(len(tok.encode_ordinary(e["messages"][1]["content"])) + 1 for e in out)}
        return out

    def squad_rows(split: str) -> list[tuple[str, str, str]]:
        rows = [(r["question"], f"{r['title'].replace('_', ' ')}: {r['context']}", r["answers"]["text"][0])
                for r in load_dataset("rajpurkar/squad", split=split).to_list()]
        rng.shuffle(rows)
        return rows

    sciq = [(r["question"], r["support"], r["correct_answer"])
            for r in load_dataset("allenai/sciq", split="train").to_list() if r["support"].strip()]
    rng.shuffle(sciq)
    train_rows = make(squad_rows("train"), args.n_squad, "squad_train") + make(sciq, args.n_sciq, "sciq_train")
    val_rows = make(squad_rows("validation"), args.n_val_squad, "squad_val")

    # Chat replay: same shuffle + carve as scripts/prepare_sft.py, so chat val stays held out.
    chat = load_dataset("HuggingFaceTB/smol-smoltalk", split="train")
    idx = list(range(len(chat)))
    random.Random(args.seed).shuffle(idx)
    val_rows += chat.select(idx[: args.n_val_chat]).to_list()
    train_rows += chat.select(idx[1000: 1000 + args.n_chat]).to_list()
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    meta = {"sources": stats, "n_chat": args.n_chat, "distractors": [args.min_distractors, args.max_distractors],
            "max_passage_tokens": args.max_passage_tokens, "index": str(args.index), "seed": args.seed,
            "vocab_size": tok.vocab_size}
    meta["train"] = build(tok, train_rows, args.out, "train")
    meta["val"] = build(tok, val_rows, args.out, "val")
    shutil.copy(args.tokenizer, args.out / "tokenizer.json")
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8", newline="\n")
    example = next(r for r in train_rows if r["messages"][0]["content"].startswith("Answer the question"))
    (args.out / "example.json").write_text(json.dumps(example, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
