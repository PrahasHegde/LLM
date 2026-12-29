"""Bridge between the reference tokenizer and the Rust ``fastbpe`` encoder."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from llm.bpe import Tokenizer


def fast_encoder(tok: Tokenizer):
    """Build a ``fastbpe.Encoder`` with exactly the same merges as ``tok``.

    Raises ImportError with build instructions if the extension is not installed.
    """
    try:
        import fastbpe
    except ImportError as e:  # pragma: no cover - depends on local build
        raise ImportError(
            "fastbpe is not built. Run: pip install maturin && "
            "maturin develop --release -m fastbpe/Cargo.toml"
        ) from e
    return fastbpe.Encoder(
        [tuple(m) for m in tok.merges], tok.byte_ids, tok.pattern, tok.special_tokens
    )


def has_fastbpe() -> bool:
    try:
        import fastbpe  # noqa: F401
    except ImportError:
        return False
    return True
