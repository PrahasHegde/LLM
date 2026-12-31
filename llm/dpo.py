"""Direct Preference Optimization (DPO, Rafailov et al. 2023) on top of the SFT model.

For a prompt x with a preferred reply y_w and a rejected reply y_l, DPO minimises

    -log sigmoid( beta * [ (log pi(y_w|x) - log ref(y_w|x)) - (log pi(y_l|x) - log ref(y_l|x)) ] )

where pi is the model being trained and ref the frozen SFT model. ``beta * (log pi - log ref)`` is the
"implicit reward"; the loss pushes the reward of y_w above that of y_l without a reward model or RL.

The reference log-probs do not change during training, so they are computed once up front
(:func:`sequence_logps` over the whole dataset) and the reference model is never kept in memory.

Pairs use the SFT chat template (``llm.sft_data.render_chat``); only the final assistant reply's tokens
(and its ``<|end|>``) are scored, exactly the tokens SFT trained on.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from llm.bpe import Tokenizer
from llm.sft_data import render_chat

Message = dict[str, str]


def encode_pair(tok: Tokenizer, chosen: list[Message], rejected: list[Message],
                max_len: int) -> tuple[list[int], list[int], list[int], list[int]] | None:
    """Token ids + reply masks of both conversations, or None if either is longer than ``max_len``
    or they do not share the prompt."""
    if chosen[:-1] != rejected[:-1] or chosen[-1]["role"] != "assistant" or rejected[-1]["role"] != "assistant":
        return None
    if not chosen[-1]["content"].strip() or not rejected[-1]["content"].strip() or chosen[-1] == rejected[-1]:
        return None
    out = []
    for conv in (chosen, rejected):
        ids, mask = render_chat(tok, conv)
        if len(ids) > max_len:
            return None
        n_prompt = len(render_chat(tok, conv[:-1], add_generation_prompt=True)[0])
        mask = [0] * n_prompt + mask[n_prompt:]  # score the final reply only
        out += [ids, mask]
    return out[0], out[1], out[2], out[3]


def save_pairs(path: Path, pairs: Sequence[tuple[list[int], list[int], list[int], list[int]]]) -> None:
    """Flat uint16 tokens + uint8 masks + offsets (sequence 2i = chosen, 2i+1 = rejected)."""
    seqs = [(ids, m) for c_ids, c_m, r_ids, r_m in pairs for ids, m in ((c_ids, c_m), (r_ids, r_m))]
    offsets = np.cumsum([0] + [len(s[0]) for s in seqs]).astype(np.int64)
    np.savez(path, tokens=np.concatenate([np.asarray(s[0], np.uint16) for s in seqs]),
             masks=np.concatenate([np.asarray(s[1], np.uint8) for s in seqs]), offsets=offsets)


class PairData:
    """Preference pairs saved by :func:`save_pairs`."""

    def __init__(self, path: str | Path) -> None:
        z = np.load(path)
        self.tokens, self.masks, self.offsets = z["tokens"], z["masks"], z["offsets"]

    def __len__(self) -> int:
        return (len(self.offsets) - 1) // 2

    def seq(self, j: int) -> tuple[np.ndarray, np.ndarray]:
        a, b = self.offsets[j], self.offsets[j + 1]
        return self.tokens[a:b], self.masks[a:b]

    def batch(self, pair_idx: Sequence[int], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Inputs and targets for the given pairs, ordered [chosen..., rejected...]; targets are -100
        outside the scored reply and on padding."""
        seqs = [self.seq(2 * i) for i in pair_idx] + [self.seq(2 * i + 1) for i in pair_idx]
        T = max(len(s[0]) for s in seqs) - 1
        x = torch.full((len(seqs), T), pad_id, dtype=torch.long)
        y = torch.full((len(seqs), T), -100, dtype=torch.long)
        for k, (ids, m) in enumerate(seqs):
            ids_t = torch.from_numpy(ids.astype(np.int64))
            n = len(ids) - 1
            x[k, :n] = ids_t[:-1]
            tgt = ids_t[1:].clone()
            tgt[torch.from_numpy(m[1:] == 0)] = -100
            y[k, :n] = tgt
        return x, y


def sequence_logps(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Summed log-probability of the target tokens of each row (rows with no target give 0)."""
    logits, _ = model(x)
    nll = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100,
                          reduction="none").view(y.shape)
    return -nll.sum(dim=1)


def dpo_loss(pi_c: torch.Tensor, pi_r: torch.Tensor, ref_c: torch.Tensor, ref_r: torch.Tensor,
             beta: float) -> tuple[torch.Tensor, dict[str, float]]:
    """Mean DPO loss over pairs, plus reward accuracy / margin and the implicit rewards."""
    rc, rr = beta * (pi_c - ref_c), beta * (pi_r - ref_r)
    margin = rc - rr
    loss = -F.logsigmoid(margin).mean()
    return loss, {"loss": float(loss), "reward_acc": float((margin > 0).float().mean()),
                  "margin": float(margin.mean()), "reward_chosen": float(rc.mean()),
                  "reward_rejected": float(rr.mean())}
