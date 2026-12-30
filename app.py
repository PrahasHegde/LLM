"""Gradio demo: a base-model completion tab and a chat tab (runs on a free CPU HF Space).

Models come from environment variables (local paths or ``hf:<user>/<repo>/<file>.pt``):
    BASE_MODEL   pretrained checkpoint for text completion
    CHAT_MODEL   SFT checkpoint for chat (the tab explains itself if unset)

Local run:
    BASE_MODEL=checkpoints/laptop_small/best.pt python app.py
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from functools import lru_cache

import gradio as gr
import torch

from llm.evaluate import LoadedModel, load_model
from llm.inference import (
    chat_ids, chat_stop_ids, completion_ids, fit_chat_history, has_chat_tokens, stream_text,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() and os.environ.get("APP_DEVICE") != "cpu" else "cpu")
torch.set_num_threads(max(1, os.cpu_count() or 1))


# Prompts in the style of the training data, checked on the real models (fluent output; facts are often wrong).
BASE_PROMPTS = [
    "Photosynthesis is the process by which",
    "The French Revolution began in",
    "The water cycle describes how",
    "Regular exercise is good for your health because",
    "The first computers were",
    "Volcanoes form when",
]
CHAT_PROMPTS = [
    "What is the capital of France?",
    "Give me three tips for better sleep.",
    "What is the water cycle?",
    "Suggest a name for a pet goldfish.",
]


@lru_cache(maxsize=2)
def get_model(spec: str) -> LoadedModel:
    return load_model(spec, DEVICE)


def complete_fn(prompt: str, max_new_tokens: int, temperature: float, top_k: int, top_p: float) -> Iterator[str]:
    spec = os.environ.get("BASE_MODEL")
    if not spec:
        yield "BASE_MODEL is not set."
        return
    lm = get_model(spec)
    text = prompt
    for piece in stream_text(lm.model, lm.tok, completion_ids(lm.tok, prompt), int(max_new_tokens),
                             {lm.tok.eot_id}, temperature, int(top_k) or None, top_p):
        text += piece
        yield text


def chat_fn(message: str, history: list[dict], max_new_tokens: int, temperature: float) -> Iterator[str]:
    spec = os.environ.get("CHAT_MODEL")
    if not spec:
        yield "The chat model (CHAT_MODEL) is not configured yet."
        return
    lm = get_model(spec)
    if not has_chat_tokens(lm.tok):
        yield "CHAT_MODEL has no chat tokens; it must be an SFT checkpoint."
        return
    msgs = [{"role": m["role"], "content": _text(m["content"])} for m in history if m["role"] in ("user", "assistant")]
    msgs.append({"role": "user", "content": message})
    msgs = fit_chat_history(lm.tok, msgs, lm.model.cfg.block_size, int(max_new_tokens))
    reply = ""
    for piece in stream_text(lm.model, lm.tok, chat_ids(lm.tok, msgs), int(max_new_tokens), chat_stop_ids(lm.tok),
                             temperature, 50, 0.9):
        reply += piece
        yield reply


def _text(content: object) -> str:
    """Gradio may hand back message content as a string or a list of parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content)


def build() -> gr.Blocks:
    with gr.Blocks(title="LLM from scratch") as demo:
        gr.Markdown("# GPT built from scratch\nTokenizer, model, training and fine-tuning written from scratch "
                    "in PyTorch. Small models: expect fluent-looking text, not facts.")
        with gr.Tab("Base model"):
            # The base model was pretrained on FineWeb-Edu (educational web pages): it continues the start of an
            # explanatory sentence best. It does not follow instructions; use the Chat tab for questions.
            prompt = gr.Textbox(label="Prompt", value=BASE_PROMPTS[0], lines=3,
                                info="Start a sentence, as in an encyclopedia or textbook; the model continues it.")
            gr.Examples([[p] for p in BASE_PROMPTS], inputs=prompt, label="Example prompts")
            with gr.Row():
                n = gr.Slider(16, 400, value=150, step=1, label="max new tokens")
                temp = gr.Slider(0.0, 1.5, value=0.8, step=0.05, label="temperature (0 = greedy)")
                top_k = gr.Slider(0, 200, value=50, step=1, label="top-k (0 = off)")
                top_p = gr.Slider(0.1, 1.0, value=1.0, step=0.05, label="top-p")
            out = gr.Textbox(label="Completion", lines=10)
            gr.Button("Generate", variant="primary").click(complete_fn, [prompt, n, temp, top_k, top_p], out)
        with gr.Tab("Chat"):
            gr.ChatInterface(
                chat_fn,
                additional_inputs=[gr.Slider(16, 400, value=200, step=1, label="max new tokens"),
                                   gr.Slider(0.0, 1.5, value=0.7, step=0.05, label="temperature")],
                examples=[[q] for q in CHAT_PROMPTS],
            )
    return demo


if __name__ == "__main__":
    build().queue().launch()
