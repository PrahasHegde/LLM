"""Streaming text generation shared by sample.py, chat.py, app.py and evaluate.py."""

from __future__ import annotations

import codecs
import contextlib
from collections.abc import Iterator, Sequence
from typing import Any

import torch

from llm.bpe import END, Tokenizer
from llm.model import GPT

Message = dict[str, str]


def autocast_for(device: torch.device) -> Any:
    """bf16 (or fp16) autocast on CUDA, no-op on CPU."""
    if device.type == "cuda":
        dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.autocast("cuda", dtype=dt)
    return contextlib.nullcontext()


@torch.no_grad()
def stream_text(model: GPT, tok: Tokenizer, prompt_ids: Sequence[int], max_new_tokens: int,
                stop_ids: set[int], temperature: float = 0.8, top_k: int | None = 50,
                top_p: float | None = None, seed: int | None = None, use_cache: bool = True,
                amp: bool = True) -> Iterator[str]:
    """Yield decoded text pieces as tokens are sampled; stops at any of ``stop_ids``.

    A token can end in the middle of a multi-byte UTF-8 character, so bytes go
    through an incremental decoder and only complete characters are yielded.
    ``amp=False`` runs in fp32 even on CUDA (bit-exact comparisons).
    """
    device = next(model.parameters()).device
    g = torch.Generator(device=device).manual_seed(seed) if seed is not None else None
    dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
    x = torch.tensor([list(prompt_ids)], device=device)
    with autocast_for(device) if amp else contextlib.nullcontext():
        for t in model.stream(x, max_new_tokens, temperature=temperature, top_k=top_k, top_p=top_p,
                              use_cache=use_cache, stop_ids=stop_ids, generator=g):
            i = int(t)
            if i in stop_ids:
                break
            piece = dec.decode(tok.decode_bytes([i]))
            if piece:
                yield piece
    tail = dec.decode(b"", final=True)
    if tail:
        yield tail


def completion_ids(tok: Tokenizer, prompt: str) -> list[int]:
    """A completion prompt starts a fresh document, as in training."""
    return [tok.eot_id] + tok.encode_ordinary(prompt)


def chat_ids(tok: Tokenizer, messages: Sequence[Message]) -> list[int]:
    """The SFT chat template up to and including ``<|assistant|>`` (generation prompt)."""
    from llm.sft_data import render_chat

    ids, _ = render_chat(tok, list(messages), add_generation_prompt=True)
    return ids


def chat_stop_ids(tok: Tokenizer) -> set[int]:
    return {tok.special_tokens[END], tok.eot_id}


def has_chat_tokens(tok: Tokenizer) -> bool:
    from llm.bpe import ASSISTANT, USER

    return {USER, ASSISTANT, END} <= set(tok.special_tokens)


def fit_chat_history(tok: Tokenizer, messages: list[Message], max_len: int, reserve: int) -> list[Message]:
    """Drop the oldest user/assistant pairs until the prompt leaves ``reserve`` tokens to generate."""
    msgs = list(messages)
    system = [msgs.pop(0)] if msgs and msgs[0]["role"] == "system" else []
    while len(msgs) > 1 and len(chat_ids(tok, system + msgs)) > max_len - reserve:
        msgs = msgs[2:]
    return system + msgs
