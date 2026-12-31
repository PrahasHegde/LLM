"""Post-training weight quantization, written from scratch: int8 per channel, int4 per group.

Symmetric absmax quantization: each group of ``group_size`` weights along the input dimension of
one output row (the whole row when ``group_size == 0``) shares one scale ``absmax / qmax``, and
``q = round(w / scale)`` is stored as int8 (``qmax = 127``) or as two 4-bit values per byte
(``qmax = 7``). Weights are dequantized on the fly in ``forward`` (weight-only quantization):
this cuts memory and disk size, not compute; fast int8 matmuls need dedicated kernels.

The tied embedding is quantized once: rows of the ``vocab x d`` matrix are both the lm_head's
output channels and the embedding's lookup rows, so :class:`QuantEmbedding` reads the
lm_head's int8 buffers.
"""

from __future__ import annotations

import copy
import io

import torch
import torch.nn as nn
import torch.nn.functional as F

from llm.model import GPT


def quantize_tensor(w: torch.Tensor, bits: int = 8, group_size: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """``(q, scale)`` with ``q`` int8 of ``w``'s shape and ``scale`` of shape ``(out, in // group)``."""
    if bits not in (4, 8):
        raise ValueError("bits must be 4 or 8")
    out_f, in_f = w.shape
    g = group_size or in_f
    if in_f % g:
        raise ValueError(f"in_features {in_f} not divisible by group_size {g}")
    qmax = 2 ** (bits - 1) - 1
    wg = w.detach().float().reshape(out_f, in_f // g, g)
    scale = (wg.abs().amax(dim=-1) / qmax).clamp(min=1e-12)
    q = torch.round(wg / scale[..., None]).clamp(-qmax, qmax).to(torch.int8)
    return q.reshape(out_f, in_f), scale


def dequantize(q: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Inverse of :func:`quantize_tensor` (rows of ``q`` may be any subset matching ``scale``'s rows)."""
    rows, in_f = q.shape
    g = in_f // scale.shape[-1]
    return (q.reshape(rows, -1, g).to(dtype) * scale[..., None].to(dtype)).reshape(rows, in_f)


def pack_int4(q: torch.Tensor) -> torch.Tensor:
    """Two signed 4-bit values (-8..7) per uint8 byte along the last dim (which must be even)."""
    u = (q.to(torch.int16) & 0xF).to(torch.uint8)
    return u[..., 0::2] | (u[..., 1::2] << 4)


def unpack_int4(p: torch.Tensor) -> torch.Tensor:
    lo = (p & 0xF).to(torch.int8)
    hi = (p >> 4).to(torch.int8)
    lo = torch.where(lo > 7, lo - 16, lo)
    hi = torch.where(hi > 7, hi - 16, hi)
    return torch.stack([lo, hi], dim=-1).reshape(*p.shape[:-1], p.shape[-1] * 2)


class QuantLinear(nn.Module):
    """A frozen ``nn.Linear`` whose weight is stored as int8 or packed int4 plus per-group scales."""

    def __init__(self, linear: nn.Linear, bits: int = 8, group_size: int = 0) -> None:
        super().__init__()
        q, scale = quantize_tensor(linear.weight, bits, group_size)
        self.bits, self.in_features, self.out_features = bits, linear.in_features, linear.out_features
        self.register_buffer("qweight", pack_int4(q) if bits == 4 else q)
        self.register_buffer("scale", scale.to(torch.float16))
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().clone())

    def int_rows(self, idx: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Integer weight rows (all, or ``idx``) and their scales."""
        qw, sc = (self.qweight, self.scale) if idx is None else (self.qweight[idx], self.scale[idx])
        return (unpack_int4(qw) if self.bits == 4 else qw), sc

    def weight(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return dequantize(*self.int_rows(), dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
        b = None if self.bias is None else self.bias.to(dt)
        return F.linear(x.to(dt), self.weight(dt), b)

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, bits={self.bits}, groups={self.scale.shape[-1]}"


class QuantEmbedding(nn.Module):
    """Embedding lookup that dequantizes only the rows it gathers, from a tied :class:`QuantLinear`."""

    def __init__(self, head: QuantLinear) -> None:
        super().__init__()
        self.head = [head]  # a list, so the shared buffers are not registered (and saved) twice

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        flat = idx.reshape(-1)
        q, sc = self.head[0].int_rows(flat)
        return dequantize(q, sc).reshape(*idx.shape, -1)


def quantize_model(model: GPT, bits: int = 8, group_size: int = 0) -> GPT:
    """A quantized copy of ``model`` for inference: every Linear (lm_head included) becomes a
    :class:`QuantLinear`; a tied embedding reads the lm_head's quantized rows. Norms stay fp32."""
    m = copy.deepcopy(model).eval()
    tied = m.lm_head.weight is m.transformer.wte.weight
    for module in list(m.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear):
                setattr(module, name, QuantLinear(child, bits, group_size))
    if tied:
        m.transformer["wte"] = QuantEmbedding(m.lm_head)  # type: ignore[arg-type]
    return m


def state_bytes(model: nn.Module) -> int:
    """Size of ``torch.save(model.state_dict())``, i.e. what a checkpoint of these weights takes on disk."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes
