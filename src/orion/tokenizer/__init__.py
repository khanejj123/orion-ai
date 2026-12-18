"""Tokenizers: byte-level baseline and trained byte-level BPE (digit-split)."""

from orion.tokenizer.byte_tokenizer import ByteTokenizer

__all__ = ["ByteTokenizer"]

try:  # optional dependency: `tokenizers`
    from orion.tokenizer.bpe import BPETokenizer  # noqa: F401

    __all__.append("BPETokenizer")
except ImportError:  # pragma: no cover
    pass
