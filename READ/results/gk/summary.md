# Simple general knowledge: can the chat model answer easy factual questions?

Laptop only (RTX 3050 Ti 4 GB), $0. Full per-question replies: [report.md](report.md) (`scripts/eval_gk.py`).

## Benchmark

`llm/gk_bench.py`: 80 hand-written easy questions ("What is the capital of France?", "How many legs does a
spider have?") in two splits of 40. **dev** was used for every decision. **test** was written before any
fine-tuning in this study and used only for the final scores. One question is 0.025, so differences under about
0.05 are noise.

- **gen**: the greedy chat reply (max 40 tokens) contains an accepted answer.
- **probe**: the correct completion of a plain statement ("The capital of France is" + " Paris") has the highest
  log-probability of 4 options (chance 0.25). It checks whether the fact is in the weights at all, whatever the
  answer format.

## Results

| model | dev gen | test gen | dev probe | test probe |
|---|---|---|---|---|
| base (Tier 2, `gpt2-124m-fineweb`) | 0.000 (not a chat model) | 0.000 | **0.650** | **0.550** |
| chat (Tier 3, `gpt2-124m-chat`), published | 0.275 | 0.200 | 0.550 | 0.500 |
| + short-answer QA fine-tune (`sft_qa`) | 0.150 | 0.175 | 0.550 | 0.500 |
| + RAG reader v2 (`sft_rag`), top-3 Simple Wikipedia passages | **0.325** | **0.250** | 0.600 | 0.400 |

Also measured on dev, outside the report script: the base model prompted with 4 example Q&As in full sentences
("Question: ... Answer: The capital of Australia is Canberra.") scored 0.350 (test 0.225).

## What was tried, and what it showed

1. **Diagnosis.** The base model "knows" 55-65% of these facts in the 4-way probe, but the chat model states only
   20-28%. Its SFT data (smol-smoltalk) taught long, tutor-style replies ("To find the number of days in a week,
   we need to divide..."), so the fact often never appears. It answers correctly mainly when it starts by
   restating the question ("The capital of Japan is Tokyo"), which turns the question into a completion.

2. **Short-answer QA fine-tune: worse (0.275 to 0.150 dev).** `scripts/prepare_qa_sft.py`: 102k question/answer
   pairs (Natural Questions open, WebQuestions, SciQ; 249 benchmark-like questions removed) plus 3,000 replayed
   chats, 60 steps (1M tokens). The replies became one word ("Four.", "The Sun.") and lost the restating lead-in
   that had made the model right. The format was the symptom, not the cause.

3. **Retrieval-augmented generation (RAG).** `llm/retrieval.py`, from scratch: 241,787 Simple English Wikipedia
   articles split into 358,863 titled passages (at most 120 words, first 3 per article) and indexed with Okapi BM25
   as a sparse matrix. The build takes 24 s and 285 MB; a query takes 2-3 ms. The chat model was then fine-tuned as
   a *reader*: passages + question in, short answer out (`scripts/prepare_rag_sft.py`; SQuAD and SciQ, each with
   its gold passage plus BM25 distractors in random order).

   | stage | measure | value |
   |---|---|---|
   | retriever | answer in the top 1 / 3 / 5 passages (dev) | 0.650 / 0.825 / 0.875 |
   | retriever | answer in the top 1 / 3 / 5 passages (test) | 0.650 / 0.725 / 0.750 |
   | reader v1 | SQuAD val, gold + 2 distractors (`scripts/eval_reader.py`, n=300) | 0.210 |
   | reader v2 | same | 0.383 |
   | reader v2 | gold passage only / gold + 1 distractor | 0.420 / 0.407 |

   - **v1 bug: the data mix drowned the skill.** The loss is averaged per trained token. A short answer is about 6
     tokens and a chat reply several hundred, so 3,000 replayed chats were 93% of the trained tokens. v2 cut replay
     to 300 chats and used 59k reader examples, making answers 66% of the signal. Reader skill nearly doubled.
   - **The reader is the bottleneck.** On dev the answer string was in the retrieved passages for 33 of 40
     questions, but v2 extracted it for only 13. It often copies a plausible name from a distractor ("Atlantic
     Ocean", "Peregrine falcon", "Tupí"). With only the gold passage it still reaches just 0.42 on SQuAD.
   - **Ranking is the second limit.** "Capital of Germany" retrieves *Cham, Germany*, and "largest planet" never
     retrieves *Jupiter*. Adding a title-match score and a lead-passage bonus (`BM25Index.title_weight`,
     `lead_bonus`; off by default) and trying k = 1, 2, 3 or 5 passages all landed between 0.325 and 0.375 on dev:
     noise.
   - **Cost to chat quality.** The v2 fine-tune raised the chat validation loss from 1.78 to 1.98 (300 replayed
     chats). Given a gain of +0.05 on dev and test, about 2 questions, **the demo keeps the Tier 3 chat model**.
     Its "Look it up" option is off by default, because that model was never trained on passages.

## Conclusion

At 110M parameters and 2.5B pretraining tokens, the model stores facts weakly: it can often pick the right answer
among four, but it cannot reliably produce it. Neither answer format nor retrieval closes that gap. Format tuning
hurt, and retrieval found the answer for most questions but the model read it out for only about a third. A
plain search baseline does better than the model: the top passage alone contains the answer for 65% of questions.

What would likely help (not run): a reader trained much longer on all of SQuAD; an extractive span head instead
of free generation; a learned (dense) retriever; or, most of all, a larger model.

## Reproduce

```bash
python scripts/build_wiki_index.py --out data/wiki_index                      # 24 s
python scripts/prepare_qa_sft.py  --tokenizer data/sft/tokenizer.json --out data/sft_qa
python scripts/prepare_rag_sft.py --tokenizer data/sft/tokenizer.json --index data/wiki_index --out data/sft_rag
python scripts/train.py --preset sft --init_from hf:prahasH10/gpt2-124m-chat/best.pt --data_dir data/sft_rag \
    --out_dir checkpoints/sft_rag --micro_batch_size 2 --total_batch_tokens 32768 --max_steps 600 \
    --warmup_steps 30 --lr 1e-4                                                # 0.85 h on a 4 GB GPU
python scripts/eval_reader.py --model checkpoints/sft_rag/last.pt --n 300
python scripts/eval_gk.py --models hf:prahasH10/gpt2-124m-fineweb/best.pt hf:prahasH10/gpt2-124m-chat/best.pt \
    checkpoints/sft_qa/last.pt checkpoints/sft_rag/last.pt --rag_models checkpoints/sft_rag/last.pt \
    --rag_index data/wiki_index --k 3 --split all --probe --out READ/results/gk/report.md
python scripts/chat.py --model checkpoints/sft_rag/last.pt --rag_index data/wiki_index     # try it
```

The short-answer run used `--max_steps 60 --total_batch_tokens 16384 --lr 1e-4` on the CPU (0.85 h at about 300
tokens/s, because the GPU was unavailable to that session). The `best.pt` of both fine-tunes is the step-0
checkpoint, because validation is dominated by chat tokens. Evaluate `last.pt`.
