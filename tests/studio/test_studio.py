from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from orion.studio.arch.nb01 import NB01Config, OrionNB01, count_params, infer_config
from orion.studio.registry.build import build_registry, load_config

from .conftest import REPO, make_scratch_dir, make_tinker_root


# ------------------------------------------------------------------ architecture
def test_param_count_matches_reported_model() -> None:
    c = NB01Config()
    assert count_params(c) == 12_587_904
    assert sum(p.numel() for p in OrionNB01(c).parameters()) == 12_587_904


def test_architecture_identical_to_notebook_code() -> None:
    sys.path.insert(0, str(REPO / "benchmarks"))
    import original_nb01 as o

    torch.manual_seed(0)
    ref = o.Orion(o.Config())
    ours = OrionNB01(NB01Config())
    ours.load_state_dict(ref.state_dict(), strict=True)
    x = torch.randint(8192, (2, 40))
    assert torch.allclose(ours(x)[0], ref(x)[0], atol=1e-6)


def test_infer_config_from_shapes() -> None:
    c = NB01Config(vocab=100, dim=64, layers=3, heads=4, kv_heads=2, hidden=96, context=16)
    assert infer_config(OrionNB01(c).state_dict(), heads=4, context=16) == c


# ------------------------------------------------------------------ registry
def test_empty_artifacts_give_pending_and_no_measured_values(studio_repo: Path) -> None:
    snap = build_registry(load_config(studio_repo / "configs/studio/studio.yaml"))
    scratch = snap.model("orion-scratch-12m")
    assert scratch is not None and scratch.status == "pending" and scratch.backend is None
    assert all(m.provenance != "file" for mm in snap.models for m in mm.metrics)
    # every trained model is pending; only base models (Tinker / Hugging Face Hub) are available
    assert {m.status for m in snap.models if "base" not in m.id and "base" not in m.tags} == {"pending"}
    assert not snap.evals and not snap.costs
    assert all(r.status == "pending" and not r.series for r in snap.runs)
    # user claims are present but labelled and unverified
    claims = [m for m in scratch.metrics if m.provenance == "user_reported"]
    assert {c.name for c in claims} == {"parameters", "tokens_seen", "test_perplexity"}
    assert all(c.verification == "unverified" for c in claims)
    assert (studio_repo / "artifacts/registry.json").exists()


def test_scratch_ingestion_and_claim_verification(studio_repo: Path) -> None:
    folder = studio_repo / "artifacts/scratch/orion_scratch"
    make_scratch_dir(folder)
    snap = build_registry(load_config(studio_repo / "configs/studio/studio.yaml"))
    m = snap.model("orion-scratch-12m")
    assert m is not None and m.status == "available" and m.backend == "scratch_torch"
    ppl = m.metric("test_perplexity", "file")
    assert ppl is not None and ppl.source is not None and len(ppl.source.sha256) == 64
    # the synthetic run does not match the reported 12.6M numbers -> every claim flagged as a mismatch
    assert {c.verification for c in m.metrics if c.provenance == "user_reported"} == {"mismatch"}
    assert any("differs" in i.message for i in snap.issues)
    run = snap.run("orion-scratch-12m/pretrain")
    assert run is not None and run.status == "completed"
    names = {s.name for s in run.series}
    assert {"train_loss", "val_loss", "grad_norm"} <= names
    val = next(s for s in run.series if s.name == "val_loss")
    assert len(val.steps) == 5  # only eval steps carry val_loss: nothing interpolated


def test_claim_confirmed_when_file_agrees(studio_repo: Path) -> None:
    folder = studio_repo / "artifacts/scratch/orion_scratch"
    make_scratch_dir(folder)
    rep = json.loads((folder / "metrics.json").read_text())
    claims = {
        "claims": [
            {
                "model": "orion-scratch-12m",
                "metrics": {
                    "test_perplexity": {"value": round(rep["test_perplexity"], 2)},
                    "tokens_seen": rep["tokens_seen"],
                },
            }
        ]
    }
    (studio_repo / "configs/studio/claims.yaml").write_text(yaml.safe_dump(claims))
    snap = build_registry(load_config(studio_repo / "configs/studio/studio.yaml"))
    m = snap.model("orion-scratch-12m")
    assert m is not None
    assert {c.verification for c in m.metrics if c.provenance == "user_reported"} == {"confirmed"}


def test_history_without_metrics_is_in_progress(studio_repo: Path) -> None:
    make_scratch_dir(studio_repo / "artifacts/scratch/orion_scratch", with_weights=False, with_metrics=False)
    snap = build_registry(load_config(studio_repo / "configs/studio/studio.yaml"))
    m = snap.model("orion-scratch-12m")
    assert m is not None and m.status == "missing_artifacts"
    assert snap.run("orion-scratch-12m/pretrain").status == "in_progress"  # type: ignore[union-attr]


def test_tinker_ingestion(studio_repo: Path) -> None:
    make_tinker_root(studio_repo / "artifacts/tinker/ORION_TINKER")
    snap = build_registry(load_config(studio_repo / "configs/studio/studio.yaml"))
    sft = snap.model("gptoss-120b-sft")
    assert sft is not None and sft.status == "available" and sft.backend == "tinker"
    assert sft.serving["model_path"] == "tinker://test-run/sampler_weights/sft"
    assert sft.metric("accuracy.gsm8k") is not None
    pilot = snap.model("gptoss-120b-pilot")
    assert pilot is not None and pilot.status == "expired"  # saved 2020 with a 7-day TTL
    assert snap.model("gptoss-120b-grpo").status == "pending"  # type: ignore[union-attr]
    run = snap.run("03_gptoss_sft/sft")
    assert run is not None and run.model_id == "gptoss-120b-sft" and run.status == "completed"
    assert [s.name for s in run.series if s.name == "val_nll"] == ["val_nll"]
    ev = next(e for e in snap.evals if e.id == "03_gptoss_sft/sft_gsm8k")
    assert ev.model_id == "gptoss-120b-sft" and ev.n == 10 and ev.correct == 3
    assert ev.ci95 is not None and ev.ci95[0] < 0.3 < ev.ci95[1]
    assert snap.costs[0].stage == "sft" and snap.costs[0].budget_usd == 6.0


def test_corrupt_file_is_reported_not_guessed(studio_repo: Path) -> None:
    root = studio_repo / "artifacts/tinker/ORION_TINKER"
    make_tinker_root(root)
    (root / "ledger" / "grpo.json").write_text("{not json")
    snap = build_registry(load_config(studio_repo / "configs/studio/studio.yaml"))
    assert any(i.level == "error" and "grpo.json" in i.source for i in snap.issues)
    assert [c.stage for c in snap.costs] == ["sft"]


# ------------------------------------------------------------------ experiment plan
def test_experiment_plan(studio_repo: Path) -> None:
    snap = build_registry(load_config(studio_repo / "configs/studio/studio.yaml"))
    (e,) = snap.experiments
    arms = {a["id"]: a for a in e.plan["arms"]}
    ink = arms["inkling-2-mini"]
    assert ink["tinker_id"].endswith(":free") and ink["usd_upper_bound"] == 0.0
    assert ink["usd_upper_bound_if_paid_id"] > 1.2  # matched protocol would not fit the paid 'alt' budget
    assert ink["notebook_overrides"]["GRPO"] == {"steps": 40, "group": 16, "min_math_level": 4}
    assert e.plan["matched"] is True and e.plan["additional_usd_upper_bound"] == 0.0
    assert e.plan["observed_matching"]["grpo_steps"]["observed"] is None


def test_experiment_matches_observed_grpo_steps(studio_repo: Path) -> None:
    root = studio_repo / "artifacts/tinker/ORION_TINKER"
    make_tinker_root(root)
    (root / "04_gptoss_grpo").mkdir()
    (root / "04_gptoss_grpo/run_state.json").write_text(
        json.dumps(
            {
                "stages": {"grpo": {"done": True}},
                "history": {"grpo": [{"step": s, "reward_mean": 0.1, "updated": True} for s in range(1, 23)]},
            }
        )
    )
    snap = build_registry(load_config(studio_repo / "configs/studio/studio.yaml"))
    plan = snap.experiments[0].plan
    assert plan["observed_matching"]["grpo_steps"]["observed"] == 22
    ink = next(a for a in plan["arms"] if a["id"] == "inkling-2-mini")
    assert ink["notebook_overrides"]["GRPO"]["steps"] == 22


# ------------------------------------------------------------------ API
@pytest.fixture
def client(studio_repo: Path, monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    from fastapi.testclient import TestClient

    from orion.studio.api.app import create_app

    monkeypatch.delenv("ORION_ALLOW_PAID_RUN", raising=False)
    monkeypatch.delenv("ORION_STUDIO_TOKEN", raising=False)
    make_scratch_dir(studio_repo / "artifacts/scratch/orion_scratch")
    make_tinker_root(studio_repo / "artifacts/tinker/ORION_TINKER")
    return TestClient(create_app(load_config(studio_repo / "configs/studio/studio.yaml")))


def test_api_read_endpoints(client) -> None:  # type: ignore[no-untyped-def]
    assert client.get("/api/health").json()["status"] == "ok"
    ids = [m["id"] for m in client.get("/api/models").json()]
    assert "orion-scratch-12m" in ids and "inkling-2-mini-grpo" in ids
    assert client.get("/api/runs/orion-scratch-12m/pretrain").status_code == 200
    assert client.get("/api/models/nope").status_code == 404
    assert client.get("/studio").status_code == 200
    assert client.get("/static/studio.js").status_code == 200


def test_api_generate_local_model(client) -> None:  # type: ignore[no-untyped-def]
    body = {"model": "orion-scratch-12m", "prompt": "the cat", "max_new_tokens": 8, "temperature": 0.0}
    r1 = client.post("/api/generate", json=body).json()
    r2 = client.post("/api/generate", json=body).json()
    assert r1["completions"][0]["text"] == r2["completions"][0]["text"]  # greedy is deterministic
    assert r1["completions"][0]["tokens"] <= 8 and r1["backend"] == "scratch_torch"
    s = client.post(
        "/api/score", json={"model": "orion-scratch-12m", "text": "the cat sat on the mat"}
    ).json()
    assert s["perplexity"] > 1.0
    chat = client.post(
        "/v1/chat/completions",
        json={
            "model": "orion-scratch-12m",
            "messages": [{"role": "user", "content": "a dog"}],
            "max_tokens": 4,
        },
    )
    assert chat.status_code == 200 and chat.json()["object"] == "chat.completion"


def test_api_refuses_pending_and_unapproved_paid_models(client) -> None:  # type: ignore[no-untyped-def]
    r = client.post("/api/generate", json={"model": "gptoss-120b-grpo", "prompt": "hi"})
    assert r.status_code == 409  # pending: not servable
    r = client.post("/api/generate", json={"model": "gptoss-120b-sft", "prompt": "hi"})
    assert r.status_code == 403 and "ORION_ALLOW_PAID_RUN" in r.json()["detail"]


def test_api_token(client, monkeypatch: pytest.MonkeyPatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("ORION_STUDIO_TOKEN", "s3cret")
    body = {"model": "orion-scratch-12m", "prompt": "the", "max_new_tokens": 2}
    assert client.post("/api/generate", json=body).status_code == 401
    assert (
        client.post("/api/generate", json=body, headers={"Authorization": "Bearer s3cret"}).status_code == 200
    )


# ------------------------------------------------------------------ Tinker backend with a fake SDK client
class _FakeSampling:
    def __init__(self, toks: list[int]) -> None:
        self.toks = toks
        self.calls = 0

    def sample(self, prompt, num_samples, sampling_params):  # type: ignore[no-untyped-def]
        self.calls += 1
        seqs = [SimpleNamespace(tokens=self.toks, stop_reason="stop") for _ in range(num_samples)]
        return SimpleNamespace(result=lambda: SimpleNamespace(sequences=seqs))


def test_tinker_backend_budget_and_parsing(studio_repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from orion.studio.backends import BudgetExhausted, GenerationRequest
    from orion.studio.service import StudioService

    from .fakes import FakeHarmonyTokenizer

    make_tinker_root(studio_repo / "artifacts/tinker/ORION_TINKER")
    monkeypatch.setenv("ORION_ALLOW_PAID_RUN", "1")
    monkeypatch.setenv("TINKER_API_KEY", "test-not-a-real-key")
    tok = FakeHarmonyTokenizer()
    answer = tok.encode(
        "<|channel|>analysis<|message|>6 times 7<|end|>"
        "<|start|>assistant<|channel|>final<|message|>42<|return|>"
    )
    fake = _FakeSampling(list(answer))
    fake.get_tokenizer = lambda: tok  # type: ignore[attr-defined]
    created: list[dict[str, str]] = []

    def factory():  # type: ignore[no-untyped-def]
        def csc(**kw):  # type: ignore[no-untyped-def]
            created.append(kw)
            return fake

        return SimpleNamespace(create_sampling_client=csc)

    svc = StudioService(
        load_config(studio_repo / "configs/studio/studio.yaml"), overrides={"tinker_service_factory": factory}
    )
    out = svc.generate(
        "gptoss-120b-sft", GenerationRequest(prompt="6*7?", max_new_tokens=64, temperature=0.0)
    )
    assert created == [{"model_path": "tinker://test-run/sampler_weights/sft"}]
    assert out.completions[0].text.strip() == "42" and out.completions[0].reasoning == "6 times 7"
    assert out.cost_usd_upper_bound > 0
    ledger = svc.settings["tinker_ledger"]
    assert ledger.calls == 1 and ledger.committed_usd > 0
    ledger.budget_usd = ledger.committed_usd  # exhaust
    with pytest.raises(BudgetExhausted):
        svc.generate("gptoss-120b-sft", GenerationRequest(prompt="again", max_new_tokens=64))
    assert fake.calls == 1  # refused before any call
