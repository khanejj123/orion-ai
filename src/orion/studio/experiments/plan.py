"""Offline planning of comparative Tinker experiments: validation, protocol-parity check, cost upper
bounds and the notebook overrides to apply. Makes no network call and launches nothing.

Upper bounds follow the toolkit v2.1 formulas (every response reaches ``max_tokens``; x retry x safety
factors) so they can be compared with the notebooks' own "Cost estimate" cells.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml

CATALOG_DEFAULT = Path(__file__).resolve().parents[4] / "configs" / "studio" / "tinker_catalog.yaml"
PROTOCOL_KEYS = (
    "rft_n",
    "rft_k",
    "sft_max_steps",
    "sft_batch",
    "rank",
    "grpo_steps",
    "prompts_per_step",
    "group",
    "oversample",
    "max_refill",
    "min_math_level",
    "max_tokens",
    "temperature",
    "beta_kl",
)
# notebook 05 variable names for each protocol key (CFG / GRPO dicts)
NB05_NAMES = {
    "rft_n": ("CFG", "rft_n"),
    "rft_k": ("CFG", "rft_k"),
    "sft_max_steps": ("CFG", "max_steps"),
    "sft_batch": ("CFG", "batch"),
    "rank": ("CFG", "rank"),
    "grpo_steps": ("GRPO", "steps"),
    "prompts_per_step": ("GRPO", "prompts_per_step"),
    "group": ("GRPO", "group"),
    "oversample": ("GRPO", "oversample"),
    "max_refill": ("GRPO", "max_refill"),
    "min_math_level": ("GRPO", "min_math_level"),
    "max_tokens": ("GRPO", "max_tokens"),
    "temperature": ("GRPO", "temperature"),
    "beta_kl": ("GRPO", "beta_kl"),
}


def load_spec(path: str | Path) -> dict[str, Any]:
    spec = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for k in ("id", "title", "arms", "reference_arm", "cost_assumptions"):
        if k not in spec:
            raise ValueError(f"missing key {k!r}")
    ids = [a["id"] for a in spec["arms"]]
    if spec["reference_arm"] not in ids:
        raise ValueError("reference_arm is not one of the arms")
    for a in spec["arms"]:
        missing = [k for k in PROTOCOL_KEYS if k not in a.get("protocol", {})]
        if missing:
            raise ValueError(f"arm {a['id']}: protocol misses {missing}")
    return spec


def apply_observed_matching(spec: dict[str, Any], runs: list[Any]) -> dict[str, Any]:
    """For each ``match_observed`` key, read the number of steps the reference run actually logged
    (max ``step`` of its series, from run_state.json) and use it for every enabled non-reference arm.
    Without the run file nothing changes (the planned value stays, flagged as 'not observed yet')."""
    obs: dict[str, Any] = {}
    for key, run_id in (spec.get("match_observed") or {}).items():
        run = next((r for r in runs if r.id == run_id), None)
        steps = [
            s for ser in (run.series if run else []) if not ser.name.startswith("dev.") for s in ser.steps
        ]
        if not steps:
            obs[key] = {"run": run_id, "observed": None, "status": "not observed yet: planned value kept"}
            continue
        n = int(max(steps))
        obs[key] = {
            "run": run_id,
            "observed": n,
            "run_status": run.status if run else None,
            "status": "applied to candidate arms",
        }
        for arm in spec["arms"]:
            if arm["id"] != spec["reference_arm"] and arm.get("enabled", True):
                arm["protocol"][key] = n
        ref = next(a for a in spec["arms"] if a["id"] == spec["reference_arm"])
        ref["protocol"][key] = n
    spec["_observed_matching"] = obs
    return spec


def _usd(prices: dict[str, float], prefill: float = 0, sample: float = 0, train: float = 0) -> float:
    return (prefill * prices["prefill"] + sample * prices["sample"] + train * prices["train"]) / 1e6


def arm_token_bounds(p: dict[str, Any], a: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Worst-case tokens per phase for one arm (same structure as notebook 05's estimate cell)."""
    P, L = a["mean_prompt_tokens"], p["max_tokens"]
    bench, dev = a["benchmark_items"], a["dev_items"]
    ph: dict[str, dict[str, float]] = {}
    ph["benchmarks (base, post-SFT, post-GRPO)"] = {"prefill": 3 * bench * P, "sample": 3 * bench * L}
    ph["difficulty screen"] = {
        "prefill": a["screen_n"] * a["screen_k"] * P,
        "sample": a["screen_n"] * a["screen_k"] * L,
    }
    ph["RFT generation"] = {"prefill": p["rft_n"] * p["rft_k"] * P, "sample": p["rft_n"] * p["rft_k"] * L}
    n_val = (p["sft_max_steps"] // a["eval_every"] + 1) * a["val_n"]
    ph["SFT train + val"] = {"train": (p["sft_max_steps"] * p["sft_batch"] + n_val) * (P + L)}
    n_roll = math.ceil(p["prompts_per_step"] * p["oversample"]) * (1 + p["max_refill"]) * p["group"]
    n_tr = p["prompts_per_step"] * p["group"]
    kl_prefill = n_tr * (P + L) if p["beta_kl"] > 0 else 0
    s = p["grpo_steps"]
    n_dev = s // a["dev_every"] + 1
    ph["GRPO (worst case)"] = {
        "prefill": s * (n_roll * P + kl_prefill) + n_dev * dev * P,
        "sample": s * n_roll * L + n_dev * dev * L,
        "train": s * n_tr * (P + L),
    }
    return ph


def plan_experiment(spec: dict[str, Any], catalog_path: str | Path | None = None) -> dict[str, Any]:
    catalog = yaml.safe_load(Path(catalog_path or CATALOG_DEFAULT).read_text(encoding="utf-8"))
    prices = {k: v["prices"] for k, v in catalog["base_models"].items()}
    a = spec["cost_assumptions"]
    factor = a["retry_factor"] * a["safety_factor"]
    ref = next(x for x in spec["arms"] if x["id"] == spec["reference_arm"])
    out_arms = []
    for arm in spec["arms"]:
        if arm["price_key"] not in prices:
            raise ValueError(f"arm {arm['id']}: unknown price_key {arm['price_key']!r}")
        phases = arm_token_bounds(arm["protocol"], a)
        tot = {k: sum(ph.get(k, 0) for ph in phases.values()) for k in ("prefill", "sample", "train")}
        entry: dict[str, Any] = {
            "id": arm["id"],
            "role": arm["role"],
            "enabled": arm.get("enabled", True),
            "tinker_id": catalog["base_models"][arm["price_key"]]["tinker_id"],
            "executor": arm.get("executor"),
            "tokens_upper_bound": {k: int(v) for k, v in tot.items()},
            "usd_upper_bound": round(_usd(prices[arm["price_key"]], **tot) * factor, 4),
            "phases_usd_upper_bound": {
                n: round(_usd(prices[arm["price_key"]], **ph) * factor, 4) for n, ph in phases.items()
            },
            "already_funded": bool(arm.get("already_funded")),
        }
        if fb := arm.get("paid_fallback_price_key"):
            entry["usd_upper_bound_if_paid_id"] = round(_usd(prices[fb], **tot) * factor, 4)
        diffs = {
            k: {"reference": ref["protocol"][k], "arm": arm["protocol"][k]}
            for k in PROTOCOL_KEYS
            if ref["protocol"][k] != arm["protocol"][k]
        }
        entry["protocol_differences_vs_reference"] = diffs
        if nd := arm.get("notebook_defaults"):
            ov: dict[str, dict[str, Any]] = {}
            for k, v in arm["protocol"].items():
                if k in nd and nd[k] != v:
                    dct, name = NB05_NAMES[k]
                    ov.setdefault(dct, {})[name] = v
            entry["notebook_overrides"] = ov
            entry["notebook_cell"] = "\n".join(f"{d}.update({v!r})" for d, v in ov.items())
        out_arms.append(entry)
    additional = sum(x["usd_upper_bound"] for x in out_arms if x["enabled"] and not x["already_funded"])
    return {
        "arms": out_arms,
        "observed_matching": spec.get("_observed_matching", {}),
        "additional_usd_upper_bound": round(additional, 4),
        "prices_retrieved": catalog.get("prices_retrieved"),
        "matched": all(not x["protocol_differences_vs_reference"] for x in out_arms if x["enabled"]),
        "launch": "manual only: paste notebook_cell into notebook 05 after its CFG/GRPO cell, "
        "then set APPROVE['alt']=True",
    }
