"""Byte-level BPE tokenizer trained with Hugging Face ``tokenizers`` (Rust, fast).

Design choices:
* Byte-level alphabet: lossless for any UTF-8 input, no ``<unk>``.
* Digits are split individually before BPE (as in Llama / PaLM): numbers are tokenised
  consistently (``"1234" -> 1 2 3 4``), which measurably helps arithmetic.
* Fitted on the training split only (never validation / test text).
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]


class BPETokenizer:
    def __init__(self, tok: Tokenizer) -> None:
        self.tok = tok
        ids = {name: tok.token_to_id(name) for name in ("<pad>", "<bos>", "<eos>")}
        if any(v is None for v in ids.values()):
            raise ValueError("tokenizer is missing ORION special tokens")
        self.pad_id: int = int(ids["<pad>"])  # type: ignore[arg-type]
        self.bos_id: int = int(ids["<bos>"])  # type: ignore[arg-type]
        self.eos_id: int = int(ids["<eos>"])  # type: ignore[arg-type]

    @property
    def vocab_size(self) -> int:
        return int(self.tok.get_vocab_size())

    @classmethod
    def train(
        cls, texts: Iterable[str], vocab_size: int = 32768, min_frequency: int = 2, split_digits: bool = True
    ) -> BPETokenizer:
        tok = Tokenizer(models.BPE())
        pre: list[pre_tokenizers.PreTokenizer] = [
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
        ]
        if split_digits:
            pre.insert(0, pre_tokenizers.Digits(individual_digits=True))
        tok.pre_tokenizer = pre_tokenizers.Sequence(pre)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        tok.train_from_iterator(texts, trainer=trainer)
        return cls(tok)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids: list[int] = self.tok.encode(text).ids
        return ([self.bos_id] if add_bos else []) + ids + ([self.eos_id] if add_eos else [])

    def encode_batch(self, texts: list[str], add_eos: bool = True) -> list[list[int]]:
        return [e.ids + ([self.eos_id] if add_eos else []) for e in self.tok.encode_batch(texts)]

    def decode(self, ids: list[int]) -> str:
        return str(self.tok.decode(ids, skip_special_tokens=True))

    def save(self, path: str | Path) -> None:
        self.tok.save(str(path))

    @classmethod
    def load(cls, path: str | Path) -> BPETokenizer:
        return cls(Tokenizer.from_file(str(path)))
