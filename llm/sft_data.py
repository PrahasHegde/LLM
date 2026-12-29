"""Chat template and assistant-only loss mask for supervised fine-tuning (SFT).

Template (one conversation)::

    <|endoftext|><|user|>{user}<|end|><|assistant|>{assistant}<|end|><|user|>...

Loss mask: a token is a *training target* only if it belongs to an assistant
reply, including the reply's closing ``<|end|>`` (so the model learns when to
stop). The role markers and every user/system token are context only. At
inference the prompt ends with ``<|assistant|>`` and generation stops at
``<|end|>``.

A system message, if present, is prepended to the first user turn.
"""

from __future__ import annotations

from llm.bpe import ASSISTANT, END, EOT, USER, Tokenizer

Message = dict[str, str]  # {"role": "user"|"assistant"|"system", "content": str}


def render_chat(
    tok: Tokenizer, messages: list[Message], add_generation_prompt: bool = False
) -> tuple[list[int], list[int]]:
    """Token ids and a 0/1 mask (1 = train on this token) for a conversation.

    Args:
        tok: tokenizer with the chat special tokens.
        messages: chat turns; roles must alternate user/assistant after an optional system turn.
        add_generation_prompt: append ``<|assistant|>`` so the model continues as the assistant.
    """
    sp = tok.special_tokens
    ids: list[int] = [sp[EOT]]
    mask: list[int] = [0]
    system = ""
    turns = list(messages)
    if turns and turns[0]["role"] == "system":
        system = turns.pop(0)["content"].strip()
    for i, m in enumerate(turns):
        role, text = m["role"], m["content"].strip()
        if role == "user":
            if system and i == 0:
                text = f"{system}\n\n{text}"
            body = [sp[USER]] + tok.encode_ordinary(text) + [sp[END]]
            ids += body
            mask += [0] * len(body)
        elif role == "assistant":
            ids.append(sp[ASSISTANT])
            mask.append(0)
            body = tok.encode_ordinary(text) + [sp[END]]
            ids += body
            mask += [1] * len(body)
        else:
            raise ValueError(f"unexpected role {role!r} at turn {i}")
    if add_generation_prompt:
        ids.append(sp[ASSISTANT])
        mask.append(0)
    return ids, mask


def valid_conversation(messages: list[Message]) -> bool:
    """Alternating user/assistant turns (optional leading system), ending with the assistant."""
    turns = messages[1:] if messages and messages[0]["role"] == "system" else messages
    if len(turns) < 2 or turns[-1]["role"] != "assistant":
        return False
    return all(m["role"] == ("user" if i % 2 == 0 else "assistant") for i, m in enumerate(turns))
