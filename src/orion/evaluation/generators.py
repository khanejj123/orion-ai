"""Generator back-ends for the evaluation runner (local ORION, Hugging Face, vLLM)."""

from __future__ import annotations

from typing import Any

import torch

from orion.evaluation.runner import Generation


def _truncate(text: str, stop: list[str]) -> str:
    cut = min((text.find(s) for s in stop if s in text), default=-1)
    return text[:cut] if cut >= 0 else text


class OrionGenerator:
    """Local ORION model + any tokenizer with ``encode``/``decode``; KV-cached decoding."""

    def __init__(self, model: Any, tokenizer: Any, name: str = "orion", eos_id: int | None = None) -> None:
        self.model, self.tok, self.name = model, tokenizer, name
        self.eos_id = eos_id

    @torch.no_grad()
    def generate(
        self, prompts: list[str], max_new_tokens: int, temperature: float, n: int, stop: list[str]
    ) -> list[list[Generation]]:
        from orion.inference.generate import generate as gen

        device = next(self.model.parameters()).device
        out = []
        for p in prompts:
            ids = torch.tensor([self.tok.encode(p, add_bos=True)] * n, device=device)
            budget = min(max_new_tokens, self.model.cfg.max_seq_len - ids.size(1))
            seqs = gen(self.model, ids, budget, temperature=temperature, eos_id=self.eos_id)
            samples = []
            for s in seqs[:, ids.size(1) :].tolist():
                if self.eos_id is not None and self.eos_id in s:
                    s = s[: s.index(self.eos_id)]
                samples.append(Generation(_truncate(self.tok.decode(s), stop), len(s)))
            out.append(samples)
        return out


class HFGenerator:
    """Hugging Face ``transformers`` causal LM with chat template (batched, left padding)."""

    def __init__(
        self,
        model_name_or_path: str,
        name: str | None = None,
        dtype: str = "auto",
        chat: bool = True,
        system_prompt: str | None = None,
        **model_kwargs: Any,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model_name_or_path, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, dtype=dtype, device_map="auto", **model_kwargs
        )
        self.model.eval()  # type: ignore[no-untyped-call]
        self.name = name or model_name_or_path
        self.chat = chat
        self.system_prompt = system_prompt

    def _format(self, p: str) -> str:
        if not self.chat:
            return p
        msgs = ([{"role": "system", "content": self.system_prompt}] if self.system_prompt else []) + [
            {"role": "user", "content": p}
        ]
        return str(self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    @torch.no_grad()
    def generate(
        self, prompts: list[str], max_new_tokens: int, temperature: float, n: int, stop: list[str]
    ) -> list[list[Generation]]:
        enc = self.tok([self._format(p) for p in prompts], return_tensors="pt", padding=True).to(
            self.model.device
        )
        kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "num_return_sequences": n,
            "pad_token_id": self.tok.pad_token_id,
        }
        kwargs.update(
            {"do_sample": True, "temperature": temperature, "top_p": 1.0}
            if temperature > 0
            else {"do_sample": False}
        )
        seqs = self.model.generate(**enc, **kwargs)[:, enc["input_ids"].shape[1] :]
        out: list[list[Generation]] = []
        for i in range(len(prompts)):
            group = []
            for s in seqs[i * n : (i + 1) * n]:
                toks = [t for t in s.tolist() if t != self.tok.pad_token_id]
                group.append(
                    Generation(
                        _truncate(str(self.tok.decode(toks, skip_special_tokens=True)), stop), len(toks)
                    )
                )
            out.append(group)
        return out


class VLLMGenerator:
    """vLLM offline engine (fast batched sampling). Requires ``pip install vllm`` and a GPU."""

    def __init__(self, model: str, name: str | None = None, chat: bool = True, **engine_kwargs: Any) -> None:
        from vllm import LLM

        self.llm = LLM(model=model, **engine_kwargs)
        self.name = name or model
        self.chat = chat

    def generate(
        self, prompts: list[str], max_new_tokens: int, temperature: float, n: int, stop: list[str]
    ) -> list[list[Generation]]:
        from vllm import SamplingParams

        sp = SamplingParams(n=n, temperature=temperature, max_tokens=max_new_tokens, stop=stop or None)
        if self.chat:
            outs = self.llm.chat([[{"role": "user", "content": p}] for p in prompts], sp)
        else:
            outs = self.llm.generate(prompts, sp)
        return [[Generation(o.text, len(o.token_ids)) for o in r.outputs] for r in outs]
