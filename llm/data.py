"""Token-shard dataloader with exact resume and DDP support.

Data on disk is a list of flat ``uint16`` token files ("shards"); a single
``train.bin`` is simply one shard. The loader walks the shards sequentially:
every global step consumes ``world_size * batch_size * seq_len`` tokens and rank
``r`` reads the ``r``-th slice, so ranks never overlap and the token stream is
identical no matter how many GPUs run it.

Its whole state is three integers ``(epoch, shard, pos)``; saving them in the
checkpoint and restoring them reproduces the exact same next batch, which is
what makes a resumed (or spot-preempted) run bit-for-bit equivalent in data.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch


def list_shards(pattern_dir: str | os.PathLike, split: str) -> list[Path]:
    """Sorted shard files for ``split`` in a directory: ``{split}.bin`` or ``{split}_*.bin``."""
    d = Path(pattern_dir)
    single = d / f"{split}.bin"
    if single.exists():
        return [single]
    shards = sorted(d.glob(f"{split}_*.bin"))
    if not shards:
        raise FileNotFoundError(f"no {split}.bin or {split}_*.bin in {d}")
    return shards


class TokenLoader:
    """Sequential (B, T) batches of next-token-prediction pairs ``(x, y)``.

    Args:
        shards: token files (uint16 unless ``dtype`` says otherwise).
        batch_size: micro-batch size per rank.
        seq_len: tokens per sequence.
        rank, world_size: DDP coordinates.
        device: where batches are moved (pinned + non_blocking for CUDA).
        mask_shards: optional uint8 files parallel to ``shards`` (SFT). Targets
            whose mask is 0 become ``-100`` so the loss ignores them.
    """

    def __init__(
        self,
        shards: Sequence[str | os.PathLike],
        batch_size: int,
        seq_len: int,
        rank: int = 0,
        world_size: int = 1,
        device: str | torch.device = "cpu",
        dtype: type = np.uint16,
        mask_shards: Sequence[str | os.PathLike] | None = None,
    ) -> None:
        self.shards = [Path(s) for s in shards]
        self.mask_shards = [Path(s) for s in mask_shards] if mask_shards else None
        if self.mask_shards is not None:
            if len(self.mask_shards) != len(self.shards):
                raise ValueError("need one mask file per token shard")
            for s, m in zip(self.shards, self.mask_shards):
                if os.path.getsize(m) != os.path.getsize(s) // np.dtype(dtype).itemsize:
                    raise ValueError(f"mask {m} does not match {s}")
        self._mask_mm: np.memmap | None = None
        self.B, self.T = batch_size, seq_len
        self.rank, self.world = rank, world_size
        self.device = torch.device(device)
        self.dtype = dtype
        self.step_tokens = self.world * self.B * self.T
        self._lens = [os.path.getsize(s) // np.dtype(dtype).itemsize for s in self.shards]
        if max(self._lens) < self.step_tokens + 1:
            raise ValueError("every shard is smaller than one global batch")
        self.epoch, self.shard, self.pos = 0, 0, 0
        self._mm: np.memmap | None = None
        self._mm_idx = -1
        self._skip_short_shards()

    # ---------------------------------------------------------------- state
    def state_dict(self) -> dict[str, int]:
        return {"epoch": self.epoch, "shard": self.shard, "pos": self.pos}

    def load_state_dict(self, state: dict[str, int]) -> None:
        self.epoch, self.shard, self.pos = int(state["epoch"]), int(state["shard"]), int(state["pos"])

    # --------------------------------------------------------------- reading
    def _skip_short_shards(self) -> None:
        while self.pos + self.step_tokens + 1 > self._lens[self.shard]:
            self.shard += 1
            self.pos = 0
            if self.shard == len(self.shards):
                self.shard = 0
                self.epoch += 1

    def _tokens(self) -> np.memmap:
        if self._mm_idx != self.shard:
            self._mm = np.memmap(self.shards[self.shard], dtype=self.dtype, mode="r")
            if self.mask_shards is not None:
                self._mask_mm = np.memmap(self.mask_shards[self.shard], dtype=np.uint8, mode="r")
            self._mm_idx = self.shard
        assert self._mm is not None
        return self._mm

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the next ``(x, y)`` (int64, shape (B, T)) and advance the state."""
        self._skip_short_shards()
        start = self.pos + self.rank * self.B * self.T
        buf = np.asarray(self._tokens()[start : start + self.B * self.T + 1], dtype=np.int64)
        t = torch.from_numpy(buf)
        x = t[:-1].view(self.B, self.T)
        y = t[1:].clone().view(self.B, self.T)
        if self._mask_mm is not None:
            m = np.asarray(self._mask_mm[start + 1 : start + self.B * self.T + 1], dtype=bool)
            y.view(-1)[~torch.from_numpy(m)] = -100
        self.pos += self.step_tokens
        if self.device.type == "cuda":
            x = x.pin_memory().to(self.device, non_blocking=True)
            y = y.pin_memory().to(self.device, non_blocking=True)
        return x, y

    @property
    def total_tokens(self) -> int:
        return sum(self._lens)


def write_tokens(path: str | os.PathLike, tokens: np.ndarray) -> None:
    """Write a flat uint16 token file atomically (tmp file + rename)."""
    tokens = np.asarray(tokens)
    if tokens.size and int(tokens.max()) > np.iinfo(np.uint16).max:
        raise ValueError("token id does not fit in uint16")
    tmp = Path(str(path) + ".tmp")
    tokens.astype(np.uint16).tofile(tmp)
    os.replace(tmp, path)
