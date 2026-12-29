"""Dataloader: exact resume, DDP disjointness, shard boundaries."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from llm.data import TokenLoader, list_shards, write_tokens


@pytest.fixture
def shards(tmp_path):
    rng = np.random.default_rng(0)
    paths = []
    for i, n in enumerate([1000, 37, 1500]):  # middle shard shorter than one batch
        p = tmp_path / f"train_{i:03d}.bin"
        write_tokens(p, rng.integers(0, 5000, n))
        paths.append(p)
    return tmp_path, paths


def test_list_shards(shards):
    d, paths = shards
    assert list_shards(d, "train") == paths
    with pytest.raises(FileNotFoundError):
        list_shards(d, "val")


def test_targets_are_shifted_inputs(shards):
    _, paths = shards
    dl = TokenLoader(paths, 2, 16)
    x, y = dl.next_batch()
    raw = np.fromfile(paths[0], dtype=np.uint16).astype(np.int64)
    assert torch.equal(x.flatten(), torch.from_numpy(raw[:32]))
    assert torch.equal(y.flatten(), torch.from_numpy(raw[1:33]))


def test_resume_returns_same_batches(shards):
    _, paths = shards
    a = TokenLoader(paths, 4, 32)
    for _ in range(9):
        a.next_batch()
    state = a.state_dict()
    expected = [a.next_batch() for _ in range(40)]  # crosses shards and wraps epochs
    b = TokenLoader(paths, 4, 32)
    b.load_state_dict(state)
    for ex, ey in expected:
        x, y = b.next_batch()
        assert torch.equal(x, ex) and torch.equal(y, ey)
    assert a.state_dict() == b.state_dict()
    assert a.epoch >= 1


def test_ddp_ranks_disjoint_and_cover_single_rank_stream(shards):
    _, paths = shards
    single = TokenLoader(paths, 4, 16)  # B*T = 64 per step
    r0 = TokenLoader(paths, 2, 16, rank=0, world_size=2)
    r1 = TokenLoader(paths, 2, 16, rank=1, world_size=2)
    for _ in range(5):
        xs, _ = single.next_batch()
        x0, _ = r0.next_batch()
        x1, _ = r1.next_batch()
        assert torch.equal(torch.cat([x0, x1]).flatten(), xs.flatten())


def test_write_tokens_rejects_overflow(tmp_path):
    with pytest.raises(ValueError):
        write_tokens(tmp_path / "x.bin", np.array([70000]))
