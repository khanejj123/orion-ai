"""Byte-level tokenizer used for V0.1 smoke tests (BPE arrives in V0.2)."""

from __future__ import annotations


class ByteTokenizer:
    """Maps UTF-8 bytes to ids ``0..255`` plus 4 special tokens.

    Lossless for any string, no training required, vocab size 260. It is a
    deliberate baseline: sequences are ~3-4x longer than with BPE.
    """

    PAD, BOS, EOS, UNK = 256, 257, 258, 259
    SPECIALS = {"<pad>": PAD, "<bos>": BOS, "<eos>": EOS, "<unk>": UNK}

    @property
    def vocab_size(self) -> int:
        return 260

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = list(text.encode("utf-8"))
        if add_bos:
            ids = [self.BOS, *ids]
        if add_eos:
            ids = [*ids, self.EOS]
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        data = bytes(i for i in ids if i < 256)
        if not skip_special:
            # Special tokens are rendered textually only when explicitly requested.
            inv = {v: k for k, v in self.SPECIALS.items()}
            out: list[str] = []
            buf: list[int] = []
            for i in ids:
                if i < 256:
                    buf.append(i)
                else:
                    out.append(bytes(buf).decode("utf-8", errors="replace"))
                    buf = []
                    out.append(inv.get(i, "<unk>"))
            out.append(bytes(buf).decode("utf-8", errors="replace"))
            return "".join(out)
        return data.decode("utf-8", errors="replace")
