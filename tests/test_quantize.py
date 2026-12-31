"""From-scratch weight quantization: exact round trips, bounded error, real size savings."""

import torch
import torch.nn as nn

from llm.model import GPT, GPTConfig
from llm.quantize import (
    QuantLinear, dequantize, pack_int4, quantize_model, quantize_tensor, state_bytes, unpack_int4,
)


def small_gpt(**kw) -> GPT:
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=256, block_size=64, n_layer=2, n_head=4, n_embd=128, **kw)).eval()


def test_int4_pack_round_trip():
    q = torch.arange(-8, 8, dtype=torch.int8).repeat(3, 2)
    p = pack_int4(q)
    assert p.dtype == torch.uint8 and p.shape == (3, 16)
    assert torch.equal(unpack_int4(p), q)


def test_quantization_error_is_at_most_half_a_step():
    torch.manual_seed(0)
    w = torch.randn(64, 128)
    for bits, g in ((8, 0), (4, 32)):
        q, scale = quantize_tensor(w, bits, g)
        assert q.dtype == torch.int8 and int(q.abs().max()) <= 2 ** (bits - 1) - 1
        step = scale.repeat_interleave(w.shape[1] // scale.shape[1], dim=1)
        assert ((dequantize(q, scale) - w).abs() <= step / 2 + 1e-6).all()


def test_quant_linear_matches_linear():
    torch.manual_seed(0)
    lin = nn.Linear(128, 64)
    x = torch.randn(5, 128)
    ref = lin(x)
    err8 = (QuantLinear(lin, 8)(x) - ref).abs().max()
    err4 = (QuantLinear(lin, 4, 32)(x) - ref).abs().max()
    assert err8 < 0.01 * ref.abs().max() and err8 < err4 < 0.15 * ref.abs().max()


def test_quantized_model_close_to_fp32_and_smaller():
    m = small_gpt()
    x = torch.randint(0, 256, (2, 32))
    y = torch.randint(0, 256, (2, 32))
    _, loss = m(x, y)
    q8, q4 = quantize_model(m, 8), quantize_model(m, 4, 32)
    _, l8 = q8(x, y)
    _, l4 = q4(x, y)
    assert abs(float(l8) - float(loss)) < 0.01 and abs(float(l4) - float(loss)) < 0.1
    b32, b8, b4 = state_bytes(m), state_bytes(q8), state_bytes(q4)
    assert b8 < 0.35 * b32 and b4 < 0.65 * b8
    # the tied embedding is stored once
    assert not any(k.startswith("transformer.wte") for k in q8.state_dict())
    assert isinstance(m.lm_head, nn.Linear)  # the original model is untouched


def test_quantized_model_generates_with_kv_cache():
    q = quantize_model(small_gpt(), 8)
    idx = torch.randint(0, 256, (1, 5))
    a = q.generate(idx, 10, temperature=0, use_cache=True)
    b = q.generate(idx, 10, temperature=0, use_cache=False)
    assert torch.equal(a, b) and a.shape == (1, 15)
