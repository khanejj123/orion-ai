"""OpenAI Harmony chat format for GPT-OSS, as rendered by the Tinker Cookbook.

This is a dependency-free re-implementation of ``tinker_cookbook.renderers.GptOssRenderer`` with
``use_system_prompt=True`` (``get_renderer('gpt_oss_low_reasoning', tok)`` in the ORION GPT-OSS
notebooks), restricted to text conversations without tools. It reproduces the cookbook token for
token: each message is encoded as two chunks (header, then body) with ``add_special_tokens=False``,
and the generation suffix is ``<|start|>assistant``. Served prompts therefore match the prompts the
SFT and GRPO checkpoints were trained on.

Wire format::

    <|start|>system<|message|>{system prompt}<|end|>
    <|start|>developer<|message|># Instructions\\n\\n{user system message}\\n\\n<|end|>   (optional)
    <|start|>user<|message|>{content}<|end|>
    <|start|>assistant                                                              (generation)

The model answers ``<|channel|>analysis<|message|>...<|end|><|start|>assistant<|channel|>final
<|message|>...<|return|>``; sampling stops on ``<|return|>`` or ``<|call|>``.
"""

from __future__ import annotations

import re
import time
from typing import Any, Protocol

SYSTEM_PROMPT = (
    "You are ChatGPT, a large language model trained by OpenAI.\n"
    "Knowledge cutoff: 2024-06\n"
    "Current date: {current_date}\n\n"
    "Reasoning: {reasoning_effort}\n\n"
    "# Valid channels: analysis, commentary, final. Channel must be included for every message."
)
EFFORTS = ("low", "medium", "high")
FINAL = "<|channel|>final<|message|>"
ANALYSIS = "<|channel|>analysis<|message|>"
_END = re.compile(r"<\|return\|>|<\|end\|>|<\|call\|>")

# The training prompt of the ORION GPT-OSS notebooks (PROMPT_TEMPLATE), used by the math templates.
ORION_MATH_TEMPLATE = (
    "Solve the following math problem. Reason step by step, then give the final answer in the form "
    "\\boxed{{answer}}.\n\n{problem}"
)


class HFTokenizer(Protocol):
    def encode(self, text: str, add_special_tokens: bool = ...) -> list[int]: ...

    def decode(self, ids: list[int], skip_special_tokens: bool = ...) -> str: ...


class HarmonyRenderer:
    def __init__(
        self, tokenizer: Any, reasoning_effort: str = "low", current_date: str | None = None
    ) -> None:
        if reasoning_effort not in EFFORTS:
            raise ValueError(f"GPT-OSS reasoning effort must be one of {EFFORTS}")
        self.tok = tokenizer
        self.reasoning_effort = reasoning_effort
        self.current_date = current_date

    def _enc(self, s: str) -> list[int]:
        return list(self.tok.encode(s, add_special_tokens=False))

    def _single(self, special: str) -> int:
        ids = self._enc(special)
        if len(ids) != 1:
            raise ValueError(f"{special} is not a single token for this tokenizer: not a GPT-OSS tokenizer")
        return ids[0]

    def system_message(self) -> str:
        return SYSTEM_PROMPT.format(
            current_date=self.current_date or time.strftime("%Y-%m-%d"),
            reasoning_effort=self.reasoning_effort,
        )

    def prompt_tokens(self, messages: list[dict[str, str]]) -> list[int]:
        msgs: list[tuple[str, str]] = [("_system", self.system_message())]
        msgs += [(m.get("role", "user"), str(m.get("content", ""))) for m in messages]
        out: list[int] = []
        for i, (role, content) in enumerate(msgs):
            is_last = i == len(msgs) - 1
            if role == "_system":
                header, body = "<|start|>system", f"<|message|>{content}<|end|>"
            elif role == "system":  # user-provided system prompts become developer instructions
                header, body = "<|start|>developer", f"<|message|># Instructions\n\n{content}\n\n<|end|>"
            elif role == "assistant":
                header = "<|start|>assistant"
                body = f"{FINAL}{content}" + ("<|return|>" if is_last else "<|end|>")
            else:
                header, body = f"<|start|>{role}", f"<|message|>{content}<|end|>"
            out += self._enc(header)
            out += self._enc(body)
        out += self._enc("<|start|>assistant")
        return out

    def stop_tokens(self) -> list[int]:
        return [self._single("<|return|>"), self._single("<|call|>")]

    def parse(self, tokens: list[int]) -> tuple[str, str | None, bool]:
        """(final answer text, analysis text, well_formed). Same rule as the notebooks'
        ``response_text``: the text after the last final-channel marker; '' when there is none."""
        raw = self.tok.decode(list(tokens), skip_special_tokens=False)
        analysis = None
        a = raw.find(ANALYSIS)
        if a >= 0:
            analysis = _END.split(raw[a + len(ANALYSIS) :])[0]
        k = raw.rfind(FINAL)
        if k < 0:
            return "", analysis, False
        return _END.split(raw[k + len(FINAL) :])[0], analysis, True
