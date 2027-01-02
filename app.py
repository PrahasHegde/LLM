"""Gradio demo: chat with the SFT model, continue text with the base model, and read how both were built.

Models come from environment variables (local paths or ``hf:<user>/<repo>/<file>.pt``):
    BASE_MODEL   pretrained checkpoint for text completion
    CHAT_MODEL   SFT checkpoint for chat (each tab explains itself if its model is unset)
    RAG_INDEX    BM25 passage index for "Look it up" (default data/wiki_index; build it with
                 scripts/build_wiki_index.py). Without it the chat answers from memory only.
    RAG_DEFAULT  "1" ticks "Look it up" by default (only for a CHAT_MODEL fine-tuned on passages,
                 scripts/prepare_rag_sft.py; the Tier 3 chat model was not).

Local run (PowerShell):
    $env:BASE_MODEL = "hf:prahasH10/gpt2-124m-fineweb/best.pt"
    $env:CHAT_MODEL = "hf:prahasH10/gpt2-124m-chat/best.pt"
    python app.py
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
from llm.retrieval import BM25Index, rag_user_message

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
# Best setting in a 6-question test (README): a short-answer system prompt at temperature 0.3 made replies short
# and direct (1/6 correct vs 0/6 with no system prompt at 0.7). It changes style, not knowledge.
DEFAULT_SYSTEM = "You are a helpful, accurate assistant. Answer in one or two short sentences."
DEFAULT_CHAT_TEMPERATURE = 0.3


RAG_K = 3  # passages per question (recall@3 of the answer on the GK benchmark: READ/results/gk/)
SOURCES = "\n\nSources (Simple English Wikipedia): "


@lru_cache(maxsize=2)
def get_model(spec: str) -> LoadedModel:
    return load_model(spec, DEVICE)


@lru_cache(maxsize=1)
def get_index() -> BM25Index | None:
    path = os.environ.get("RAG_INDEX", "data/wiki_index")
    return BM25Index.load(path) if os.path.isdir(path) else None


def complete_fn(prompt: str, max_new_tokens: int, temperature: float, top_k: int, top_p: float) -> Iterator[str]:
    """Stream the base model's continuation of ``prompt`` (the prompt is included in the output)."""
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


def chat_fn(message: str, history: list[dict], max_new_tokens: int, temperature: float,
            system: str = "", look_up: bool = True) -> Iterator[str]:
    """Stream the chat model's reply to ``message``, given the conversation so far and an optional system prompt.

    With ``look_up`` the top passages for ``message`` are retrieved and put in front of the question
    (retrieval-augmented generation); the reply ends with the titles of those passages.
    """
    spec = os.environ.get("CHAT_MODEL")
    if not spec:
        yield "The chat model (CHAT_MODEL) is not configured yet."
        return
    lm = get_model(spec)
    if not has_chat_tokens(lm.tok):
        yield "CHAT_MODEL has no chat tokens; it must be an SFT checkpoint."
        return
    msgs = [{"role": "system", "content": system.strip()}] if system and system.strip() else []
    msgs += [{"role": m["role"], "content": _text(m["content"]).split(SOURCES)[0]}
             for m in history if m["role"] in ("user", "assistant")]
    index = get_index() if look_up else None
    titles: list[str] = []
    user = message
    if index is not None:
        user, titles = rag_user_message(index, message, RAG_K)
    msgs.append({"role": "user", "content": user})
    msgs = fit_chat_history(lm.tok, msgs, lm.model.cfg.block_size, int(max_new_tokens))
    reply = ""
    for piece in stream_text(lm.model, lm.tok, chat_ids(lm.tok, msgs), int(max_new_tokens), chat_stop_ids(lm.tok),
                             temperature, 50, 0.9):
        reply += piece
        yield reply
    if titles:
        yield reply + SOURCES + ", ".join(dict.fromkeys(titles))


def _text(content: object) -> str:
    """Gradio may hand back message content as a string or a list of parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content)


# ----------------------------------------------------------------------------------------------- look and feel
THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.indigo,
    secondary_hue=gr.themes.colors.violet,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
    radius_size=gr.themes.sizes.radius_lg,
).set(
    body_background_fill="#f6f7fb",
    body_background_fill_dark="#0b0d17",
    block_background_fill="#ffffff",
    block_background_fill_dark="#131628",
    block_border_width="1px",
    block_shadow="0 1px 2px rgba(16, 24, 40, 0.04), 0 4px 16px rgba(16, 24, 40, 0.04)",
    button_primary_background_fill="linear-gradient(90deg, #4f46e5, #7c3aed)",
    button_primary_background_fill_hover="linear-gradient(90deg, #4338ca, #6d28d9)",
    button_primary_text_color="#ffffff",
)

CSS = """
.gradio-container { max-width: 1120px !important; margin: 0 auto !important; }
#hero {
  background: radial-gradient(1200px 400px at 0% 0%, #6366f1 0%, transparent 60%),
              radial-gradient(900px 400px at 100% 0%, #8b5cf6 0%, transparent 55%),
              linear-gradient(135deg, #111327 0%, #1e1b4b 100%);
  border-radius: 20px; padding: 34px 36px 28px; color: #fff; margin-bottom: 8px;
}
#hero .eyebrow { text-transform: uppercase; letter-spacing: .14em; font-size: 12px; color: #c7d2fe; font-weight: 600; }
#hero h1 { font-size: 34px; line-height: 1.15; margin: 8px 0 10px; font-weight: 750; color: #fff; }
#hero p { color: #dbe1ff; font-size: 15.5px; max-width: 760px; margin: 0; }
#hero code { background: rgba(255,255,255,.14); color: #fff; padding: 1px 6px; border-radius: 6px; }
#hero .stats { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 22px; }
#hero .stat { background: rgba(255,255,255,.08); border: 1px solid rgba(255,255,255,.16);
  border-radius: 999px; padding: 7px 14px; font-size: 13px; color: #eef1ff; backdrop-filter: blur(6px); }
#hero .stat b { color: #fff; font-weight: 700; margin-right: 4px; }
.note, .note p { font-size: 13px !important; color: #64748b !important; margin: 4px 2px 0; }
.dark .note, .dark .note p { color: #94a3b8 !important; }
#footer { text-align: center; font-size: 13px; color: #64748b; padding: 18px 0 6px; }
#footer a { color: #6366f1; text-decoration: none; margin: 0 8px; }
.about table { font-size: 14px; }
"""

HERO = """
<div id="hero">
  <div class="eyebrow">Built from scratch &middot; PyTorch</div>
  <h1>A GPT trained from zero, for $6.41</h1>
  <p>Our own tokenizer, transformer, training loop and fine-tuning, with no <code>transformers</code> library.
     Pretrained on 2.5B tokens of educational web text, then fine-tuned to chat.</p>
  <div class="stats">
    <span class="stat"><b>110M</b>parameters</span>
    <span class="stat"><b>2.5B</b>training tokens</span>
    <span class="stat"><b>3.3 h</b>on one A100</span>
    <span class="stat"><b>within 0.6%</b>of GPT-2 on bits/byte</span>
    <span class="stat"><b>$6.41</b>total cloud cost</span>
  </div>
</div>
"""

ABOUT = """
### How it was built
1. **Tokenizer:** byte-level BPE (32,768 tokens), trained on FineWeb-Edu. A Rust encoder matches the Python
   reference token for token and runs 23.7x faster.
2. **Model:** a 12-layer, 768-wide decoder-only transformer with RoPE, RMSNorm, SwiGLU and tied embeddings
   (110.1M parameters).
3. **Pretraining:** 2.5B tokens of FineWeb-Edu on one A100 80 GB in 3.27 h, at 54% MFU, for $5.62.
4. **Chat fine-tuning:** 50k conversations (smol-smoltalk), loss on assistant replies only. 6 minutes, $0.16.

### Results (same evaluation code for both models)

| model | params | bits/byte (FineWeb-Edu val) | HellaSwag |
|---|---|---|---|
| OpenAI GPT-2 124M | 124.4M | 1.0311 | 0.297 |
| **this model** | 110.1M | 1.0369 | 0.278 |

### What to expect
The chat model has learned the *format* of an assistant, not reliable *knowledge*. In a 6-question test of simple
facts it answered 1 correctly. Treat its answers as a demonstration of what 110M parameters can do, not as
information.

Models: [gpt2-124m-fineweb](https://huggingface.co/prahasH10/gpt2-124m-fineweb) ·
[gpt2-124m-chat](https://huggingface.co/prahasH10/gpt2-124m-chat)
"""

FOOTER = """
<div id="footer">
  <a href="https://huggingface.co/prahasH10/gpt2-124m-fineweb" target="_blank">Base model</a> ·
  <a href="https://huggingface.co/prahasH10/gpt2-124m-chat" target="_blank">Chat model</a>
</div>
"""

CHAT_PLACEHOLDER = (
    "<div style='text-align:center; opacity:.75'><h3 style='margin-bottom:4px'>Ask a question</h3>"
    "<p>A 110M-parameter model, fine-tuned to chat. Fluent, fast and often wrong.</p></div>"
)


def build() -> gr.Blocks:
    """The demo layout: hero header, Chat / Text completion / About tabs, footer."""
    with gr.Blocks(title="GPT from scratch") as demo:
        gr.HTML(HERO)
        with gr.Tabs():
            with gr.Tab("Chat"):
                gr.ChatInterface(
                    chat_fn,
                    chatbot=gr.Chatbot(height=460, show_label=False, placeholder=CHAT_PLACEHOLDER, render=False),
                    textbox=gr.Textbox(placeholder="Message the model...", show_label=False, scale=7, render=False),
                    additional_inputs=[
                        gr.Slider(16, 400, value=120, step=1, label="Max new tokens", render=False),
                        gr.Slider(0.0, 1.5, value=DEFAULT_CHAT_TEMPERATURE, step=0.05, label="Temperature", render=False),
                        gr.Textbox(value=DEFAULT_SYSTEM, label="System prompt", lines=2, render=False),
                        gr.Checkbox(value=os.environ.get("RAG_DEFAULT") == "1",
                                    label="Look it up in Simple English Wikipedia (needs a RAG-trained CHAT_MODEL)",
                                    render=False),
                    ],
                    additional_inputs_accordion=gr.Accordion("Generation settings", open=False, render=False),
                    examples=[[q] for q in CHAT_PROMPTS],
                )
                gr.Markdown("Short, direct answers come from the system prompt at a low temperature. It changes "
                            "the style, not what the model knows.", elem_classes="note")
            with gr.Tab("Text completion"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5):
                        prompt = gr.Textbox(label="Start of a sentence", value=BASE_PROMPTS[0], lines=4,
                                            info="Write the way an encyclopedia or textbook would; the base "
                                                 "model continues it.")
                        with gr.Row():
                            go = gr.Button("Continue", variant="primary", scale=3)
                            clear = gr.Button("Clear", variant="secondary", scale=1)
                        gr.Examples([[p] for p in BASE_PROMPTS], inputs=prompt, label="Try one")
                        with gr.Accordion("Sampling settings", open=False):
                            n = gr.Slider(16, 400, value=150, step=1, label="Max new tokens")
                            temp = gr.Slider(0.0, 1.5, value=0.8, step=0.05, label="Temperature (0 = greedy)")
                            top_k = gr.Slider(0, 200, value=50, step=1, label="Top-k (0 = off)")
                            top_p = gr.Slider(0.1, 1.0, value=1.0, step=0.05, label="Top-p")
                    with gr.Column(scale=6):
                        out = gr.Textbox(label="Continuation", lines=16, interactive=False)
                go.click(complete_fn, [prompt, n, temp, top_k, top_p], out)
                prompt.submit(complete_fn, [prompt, n, temp, top_k, top_p], out)
                clear.click(lambda: ("", ""), None, [prompt, out])
                gr.Markdown("The base model was never taught to follow instructions: it continues text. Ask "
                            "questions in the Chat tab.", elem_classes="note")
            with gr.Tab("About"):
                gr.Markdown(ABOUT, elem_classes="about")
        gr.HTML(FOOTER)
    return demo


if __name__ == "__main__":
    build().queue().launch(theme=THEME, css=CSS)
