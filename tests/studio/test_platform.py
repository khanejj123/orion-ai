"""Artifact import, export ingestion, Harmony rendering, streaming API, CORS, reasoning, frontend server.

ALL DATA HERE IS SYNTHETIC, written into pytest's tmp_path. Nothing is read from or written to the
real artifacts/ folder, and no network or paid call is made.
"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pytest

from orion.studio.importer import ImportError_, detect_kind, import_archive, list_imports
from orion.studio.registry.build import build_registry, load_config

from .conftest import make_scratch_dir
from .fakes import FakeHarmonyTokenizer

CFG = "configs/studio/studio.yaml"


# ------------------------------------------------------------------ synthetic archives
def make_tinker_export(folder: Path, *, with_sft: bool = True) -> None:
    (folder / "eval").mkdir(parents=True)
    (folder / "data").mkdir()
    (folder / "figures").mkdir()
    summ = {
        "accuracy": 0.5,
        "ci95": [0.2, 0.8],
        "mean_tokens": 100.0,
        "n": 10,
        "no_box_rate": 0.0,
        "tag": "pilot_base_gsm8k",
        "truncation_rate": 0.0,
    }
    stages: dict = {
        "pilot_baseline": {
            "gsm8k": summ,
            "math500": {**summ, "tag": "pilot_base_math500num", "accuracy": 0.4},
        },
        "difficulty": {"pass_rates": {"a": 0.25, "b": 0.75}, "verified_samples": []},
        "pilot": {"done": True, "finished": "2020-01-01 00:00:00"},
    }
    ckpts = {"pilot-smoke-state": "tinker://run-1:train:0/weights/pilot-smoke-state"}
    hist: dict = {"evals": [summ]}
    if with_sft:
        stages["sft"] = {
            "done": True,
            "sampler": "tinker://run-1:train:0/sampler_weights/sft-final-sampler",
            "final_state": "tinker://run-1:train:0/weights/sft-final-state",
            "steps": 3,
            "post_eval": {"gsm8k": {**summ, "tag": "sft_gsm8k", "accuracy": 0.6}},
        }
        ckpts["sft-final-sampler"] = stages["sft"]["sampler"]
        ckpts["sft-final-state"] = stages["sft"]["final_state"]
        hist["sft"] = [{"step": i, "train_nll": 1.0 / i, "lr": 1e-4} for i in range(1, 4)]
        stages["grpo"] = {"done": False}
        hist["grpo"] = [{"step": 1, "reward_mean": 0.3}, {"step": 2, "reward_mean": 0.4}]
        hist["alerts"] = [{"step": 2, "alerts": ["kl_spike"]}]
    (folder / "run_state.json").write_text(
        json.dumps({"model": "openai/gpt-oss-120b", "stages": stages, "checkpoints": ckpts, "history": hist}),
        encoding="utf-8",
    )
    zero = {
        "committed_usd": 0.0,
        "tokens": {"prefill": 0, "sample": 0, "train": 0},
        "calls": 0,
        "failed_calls": 0,
    }
    (folder / "cost_ledger_shared.json").write_text(
        json.dumps(
            {
                "models": ["openai/gpt-oss-120b"],
                "stages": {"pilot": {**zero, "committed_usd": 0.25, "calls": 2}, "sft": zero},
            }
        ),
        encoding="utf-8",
    )
    (folder / "RESULTS.md").write_text(
        "# results \u00b7 test\n\n- pilot: $0.250 / $2.00\n- sft: $0.000 / $6.00\n", encoding="utf-8"
    )
    (folder / "data" / "manifest.json").write_text(
        json.dumps(
            {
                "pools": {"sft": 5, "rl": 6, "eval_gsm8k": 10},
                "contamination_removed": {"gsm8k_train": {"13gram_eval_overlap": 2}},
                "seed": 1,
                "sha256": {"sft": "abc"},
            }
        ),
        encoding="utf-8",
    )
    rows = [
        {
            "id": f"q{i}",
            "source": "gsm8k",
            "level": 0,
            "sample": 0,
            "gold": "1",
            "pred": "1",
            "correct": int(i < 5),
            "tokens": 50,
            "stop_reason": "stop",
            "truncated": 0,
            "no_box": 0,
            "hedge": 0,
        }
        for i in range(10)
    ]
    (folder / "eval" / "pilot_base_gsm8k.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows), encoding="utf-8"
    )
    if with_sft:
        (folder / "eval" / "sft_gsm8k.jsonl").write_text(
            "\n".join(json.dumps({**r, "correct": int(i < 6)}) for i, r in enumerate(rows)), encoding="utf-8"
        )
    (folder / "figures" / "fig1.png").write_bytes(b"\x89PNG\r\n\x1a\n")


def zip_dir(folder: Path, out: Path, wrap: str | None = None) -> Path:
    with zipfile.ZipFile(out, "w") as z:
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                arc = p.relative_to(folder).as_posix()
                z.write(p, f"{wrap}/{arc}" if wrap else arc)
    return out


def make_qlora_dir(folder: Path) -> None:
    import torch
    from safetensors.torch import save_file

    ad = folder / "adapter"
    ad.mkdir(parents=True)
    (ad / "adapter_config.json").write_text(
        json.dumps(
            {
                "base_model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct",
                "r": 16,
                "lora_alpha": 32,
                "lora_dropout": 0.05,
                "target_modules": ["q_proj"],
                "peft_type": "LORA",
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {"a.lora_A.weight": torch.zeros(16, 8), "a.lora_B.weight": torch.zeros(8, 16)},
        str(ad / "adapter_model.safetensors"),
    )
    base = {"n": 4, "accuracy": 0.25, "seconds": 1.0}
    adapted = {"n": 4, "accuracy": 0.5, "seconds": 1.0}
    (folder / "comparison.json").write_text(
        json.dumps(
            {
                "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
                "train_rows": 8,
                "validation_rows": 2,
                "baseline": base,
                "adapted": adapted,
                "accuracy_delta": 0.25,
            }
        ),
        encoding="utf-8",
    )
    preds = [
        {"question": "q", "generated": "#### 1", "gold": "1", "pred": "1", "correct": i < 2} for i in range(4)
    ]
    (folder / "adapted_predictions.json").write_text(json.dumps(preds), encoding="utf-8")
    (folder / "training_history.json").write_text(
        json.dumps([{"loss": 1.0, "step": 1, "epoch": 0.1}, {"eval_loss": 0.9, "step": 1}]), encoding="utf-8"
    )
    (folder / "split_sizes.json").write_text(
        json.dumps({"train": 8, "validation": 2, "test": 4}), encoding="utf-8"
    )


# ------------------------------------------------------------------ importer safety
def test_importer_rejects_unsafe_and_unknown_archives(tmp_path: Path) -> None:
    for bad in ("../evil.txt", "/abs/evil.txt", "C:/evil.txt"):
        z = tmp_path / "bad.zip"
        with zipfile.ZipFile(z, "w") as f:
            f.writestr("run_state.json", "{}")
            f.writestr(bad, "x")
        with pytest.raises(ImportError_):
            import_archive(z, tmp_path / "imports")
    z = tmp_path / "unknown.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("notes.txt", "hello")
    with pytest.raises(ImportError_, match="unrecognised"):
        import_archive(z, tmp_path / "imports")
    (tmp_path / "notzip.zip").write_text("nope")
    with pytest.raises(ImportError_, match="not a ZIP"):
        import_archive(tmp_path / "notzip.zip", tmp_path / "imports")
    assert not list_imports(tmp_path / "imports")  # nothing was kept
    assert not [p for p in (tmp_path / "imports").iterdir()]


def test_detect_kind() -> None:
    assert detect_kind(["run_state.json", "cost_ledger_shared.json"]) == "tinker_export"
    assert detect_kind(["registry/03.json", "03_gptoss_sft/run_state.json"]) == "tinker_toolkit"
    assert detect_kind(["adapter/adapter_config.json", "comparison.json"]) == "qlora_nb02"
    assert detect_kind(["metrics.json", "tokenizer.json", "best.pt"]) == "scratch_nb01"
    assert detect_kind(["random.bin"]) is None


# ------------------------------------------------------------------ tinker export
def test_tinker_export_import_and_ingestion(studio_repo: Path, tmp_path: Path) -> None:
    src = tmp_path / "export"
    make_tinker_export(src)
    z = zip_dir(src, tmp_path / "orion-test_export.zip")
    out = import_archive(z, studio_repo / "artifacts/imports")
    assert out.kind == "tinker_export" and out.manifest["validation"]["ok"]
    assert out.manifest["detected"]["sft_sampler"] is True
    again = import_archive(z, studio_repo / "artifacts/imports")
    assert again.already_imported and again.slug == out.slug  # same sha256: not imported twice

    snap = build_registry(load_config(studio_repo / CFG))
    base, pilot, sft, grpo = (snap.model(f"gptoss-120b-{s}") for s in ("base", "pilot", "sft", "grpo"))
    assert base and base.status == "available" and base.backend == "tinker"
    assert {m.name for m in base.metrics} >= {"accuracy.gsm8k", "accuracy.math500"}
    assert pilot and pilot.status in ("state_only", "expired") and pilot.backend is None  # state ckpt only
    assert pilot.status == "expired"  # saved 2020 with a 7-day TTL
    assert sft and sft.status == "available" and sft.serving["model_path"].endswith("sft-final-sampler")
    assert sft.metric("accuracy.gsm8k") is not None
    assert grpo and grpo.status == "pending"
    run = snap.run(f"{out.slug}/grpo")
    assert run and run.status == "in_progress" and run.events and run.events[0]["alerts"] == ["kl_spike"]
    ev = {e.id: e for e in snap.evals}
    assert ev[f"{out.slug}/pilot_base_gsm8k"].model_id == "gptoss-120b-base"
    assert (
        ev[f"{out.slug}/sft_gsm8k"].model_id == "gptoss-120b-sft" and ev[f"{out.slug}/sft_gsm8k"].correct == 6
    )
    costs = {c.stage: c for c in snap.costs}
    assert costs["pilot"].committed_usd == 0.25 and costs["pilot"].budget_usd == 2.0
    pools = {d.name: d for d in snap.datasets}
    assert pools["sft"].size == 5 and pools["rl"].used_by == ["gptoss-120b-grpo"]
    assert snap.imports and snap.imports[0].figures == ["figures/fig1.png"]
    assert snap.imports[0].documents == ["RESULTS.md"]


def test_scratch_zip_import_fills_declared_model(studio_repo: Path, tmp_path: Path) -> None:
    src = tmp_path / "orion_scratch"
    make_scratch_dir(src)
    z = zip_dir(
        src, tmp_path / "orion_scratch.zip", wrap="orion_scratch"
    )  # wrapped in a folder, as Kaggle does
    out = import_archive(z, studio_repo / "artifacts/imports")
    assert out.kind == "scratch_nb01" and out.manifest["validation"]["ok"], out.manifest["validation"]
    snap = build_registry(load_config(studio_repo / CFG))
    m = snap.model("orion-scratch-12m")
    assert m is not None and m.status == "available" and m.backend == "scratch_torch"
    assert [x.id for x in snap.models].count("orion-scratch-12m") == 1  # merged, not duplicated
    # synthetic numbers differ from the reported 12.6M run: claims are flagged, never silently confirmed
    assert {c.verification for c in m.metrics if c.provenance == "user_reported"} == {"mismatch"}


def test_qlora_import_and_ingestion(studio_repo: Path, tmp_path: Path) -> None:
    src = tmp_path / "orion_qlora"
    make_qlora_dir(src)
    out = import_archive(zip_dir(src, tmp_path / "orion_qlora.zip"), studio_repo / "artifacts/imports")
    assert out.kind == "qlora_nb02" and out.manifest["validation"]["ok"], out.manifest["validation"]
    assert out.manifest["detected"]["adapter_weights"]["parameters"] == 256
    snap = build_registry(load_config(studio_repo / CFG))
    m = snap.model("orion-qlora-gsm8k")
    assert m is not None and m.status == "available" and m.backend == "hf_local"
    assert m.serving["adapter"].endswith("adapter") and m.parent == "qwen2.5-0.5b-instruct"
    assert m.metric("accuracy.gsm8k.adapted").value == 0.5
    e = next(e for e in snap.evals if e.model_id == "orion-qlora-gsm8k")
    assert (e.n, e.correct) == (4, 2)
    run = snap.run("orion-qlora-gsm8k/sft")
    assert run and run.status == "completed" and {s.name for s in run.series} >= {"loss", "eval_loss"}


def test_corrupt_checkpoint_in_archive_is_reported(studio_repo: Path, tmp_path: Path) -> None:
    src = tmp_path / "orion_scratch"
    make_scratch_dir(src)
    (src / "best.pt").write_bytes(b"not a checkpoint")
    out = import_archive(zip_dir(src, tmp_path / "s.zip"), studio_repo / "artifacts/imports")
    assert not out.manifest["validation"]["ok"]
    snap = build_registry(load_config(studio_repo / CFG))
    assert any(i.level == "error" and "best.pt" in i.message for i in snap.issues)


# ------------------------------------------------------------------ Harmony renderer
def test_harmony_prompt_matches_cookbook_layout() -> None:
    from orion.studio.backends.harmony import HarmonyRenderer

    tok = FakeHarmonyTokenizer()
    r = HarmonyRenderer(tok, "low", current_date="2026-12-13")
    text = tok.decode(
        r.prompt_tokens([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "2+2?"}])
    )
    assert text == (
        "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\n"
        "Knowledge cutoff: 2024-06\nCurrent date: 2026-12-13\n\nReasoning: low\n\n"
        "# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>"
        "<|start|>developer<|message|># Instructions\n\nBe brief.\n\n<|end|>"
        "<|start|>user<|message|>2+2?<|end|><|start|>assistant"
    )
    assert r.stop_tokens() == tok.encode("<|return|>") + tok.encode("<|call|>")
    final, analysis, ok = r.parse(
        tok.encode(
            "<|channel|>analysis<|message|>think<|end|><|start|>assistant<|channel|>final<|message|>4<|return|>"
        )
    )
    assert (final, analysis, ok) == ("4", "think", True)
    assert r.parse(tok.encode("<|channel|>analysis<|message|>cut off"))[0:3:2] == ("", False)
    with pytest.raises(ValueError):
        HarmonyRenderer(tok, "extreme")


# ------------------------------------------------------------------ API
@pytest.fixture
def client(studio_repo: Path, monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    from fastapi.testclient import TestClient

    from orion.studio.api.app import create_app

    monkeypatch.delenv("ORION_ALLOW_PAID_RUN", raising=False)
    monkeypatch.delenv("ORION_STUDIO_TOKEN", raising=False)
    monkeypatch.delenv("ORION_CORS_ORIGINS", raising=False)
    make_scratch_dir(studio_repo / "artifacts/scratch/orion_scratch")
    return TestClient(create_app(load_config(studio_repo / CFG)))


def _events(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def test_stream_matches_non_streaming_greedy(client) -> None:  # type: ignore[no-untyped-def]
    body = {"model": "orion-scratch-12m", "prompt": "the cat", "max_new_tokens": 8, "temperature": 0.0}
    r = client.post("/api/generate/stream", json=body)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    evs = _events(r.text)
    assert evs[0][0] == "start" and evs[-1][0] == "done"
    text = "".join(d["text"] for t, d in evs if t == "delta")
    done = evs[-1][1]
    assert done["tokens"] <= 8 and done["latency_s"] > 0 and done["stop_reason"] in ("eos", "length")
    plain = client.post("/api/generate", json=body).json()
    assert plain["completions"][0]["text"] == text
    stats = client.get("/api/system").json()["inference_stats"]["orion-scratch-12m"]
    assert stats["requests"] == 2 and stats["last_latency_s"] > 0


def test_stream_errors_are_events(client) -> None:  # type: ignore[no-untyped-def]
    evs = _events(client.post("/api/generate/stream", json={"model": "gptoss-120b-sft", "prompt": "hi"}).text)
    assert evs == [("error", {"type": "error", "status": 409, "detail": evs[0][1]["detail"]})]
    assert client.post("/api/generate/stream", json={"model": "nope", "prompt": "x"}).status_code == 404
    assert client.post("/api/generate/stream", json={"model": "orion-scratch-12m"}).status_code == 422


def test_cors_allows_dashboard_origin_only(client) -> None:  # type: ignore[no-untyped-def]
    pre = {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"}
    ok = client.options("/api/generate", headers={"Origin": "http://localhost:3000", **pre})
    assert ok.status_code == 200 and ok.headers["access-control-allow-origin"] == "http://localhost:3000"
    bad = client.options("/api/generate", headers={"Origin": "https://evil.example", **pre})
    assert "access-control-allow-origin" not in bad.headers


def test_read_endpoints_and_config(client) -> None:  # type: ignore[no-untyped-def]
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["servable_models"] >= 2
    sysinfo = client.get("/api/system").json()
    assert "torch" in sysinfo and sysinfo["env"]["TINKER_API_KEY_present"] in (True, False)
    assert "test-not-a-real-key" not in json.dumps(sysinfo)
    assert isinstance(client.get("/api/datasets").json(), list)
    assert "ORION_API_BASE" in client.get("/config.js").text
    assert client.get("/static/studio-lib.js").status_code == 200
    assert client.get("/api/reasoning/templates").json().keys() >= {"orion_math", "gsm8k_qlora", "raw"}


def test_imports_api(client, studio_repo: Path, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    src = tmp_path / "export"
    make_tinker_export(src, with_sft=False)
    z = zip_dir(src, tmp_path / "exp.zip")
    r = client.post("/api/imports/path", json={"path": str(z)})
    assert r.status_code == 200 and r.json()["kind"] == "tinker_export"
    assert client.get("/api/imports").json()[0]["slug"] == "exp"
    assert client.get("/api/files/exp/figures/fig1.png").status_code == 200
    assert client.get("/api/files/exp/run_state.json").status_code == 404  # only listed files are served
    docs = {d["id"] for d in client.get("/api/research/documents").json()}
    assert "imports/exp/RESULTS.md" in docs
    assert "\u00b7" in client.get("/api/research/documents/imports/exp/RESULTS.md").text  # UTF-8 kept
    assert client.get("/api/research/documents/..%2F..%2Fsecret").status_code == 404
    up = client.post("/api/imports/upload", files={"file": ("exp.zip", z.read_bytes(), "application/zip")})
    assert up.status_code == 400  # missing X-Orion-Studio header (CSRF guard)
    up = client.post(
        "/api/imports/upload",
        files={"file": ("exp.zip", z.read_bytes(), "application/zip")},
        headers={"X-Orion-Studio": "1"},
    )
    assert up.status_code == 200 and up.json()["already_imported"] is True
    bad = client.post("/api/imports/path", json={"path": str(tmp_path / "missing.zip")})
    assert bad.status_code == 422


def test_reasoning_solve_local_model(client) -> None:  # type: ignore[no-untyped-def]
    r = client.post(
        "/api/reasoning/solve",
        json={
            "model": "orion-scratch-12m",
            "problem": "the cat",
            "template": "raw",
            "strategy": "self_consistency",
            "k": 3,
            "max_new_tokens": 4,
            "seed": 1,
            "gold": "7",
        },
    )
    assert r.status_code == 200, r.text
    d = r.json()
    assert len(d["samples"]) == 3 and d["strategy"] == "self_consistency@3"
    assert all(s["correct"] in (True, False, None) for s in d["samples"])


def test_reasoning_math_helpers() -> None:
    from orion.studio.reasoning import TEMPLATES, _equivalent, build_request

    assert TEMPLATES["orion_math"]["extract"]("so \\boxed{\\frac{1}{2}}") == "\\frac{1}{2}"
    assert TEMPLATES["gsm8k_qlora"]["extract"]("work\n#### 72") == "72"
    assert _equivalent("72", "72") is True and _equivalent(None, "1") is False
    req = build_request(
        "orion_math",
        "1+1?",
        strategy="greedy",
        k=5,
        temperature=0.7,
        max_new_tokens=10,
        seed=None,
        reasoning_effort=None,
    )
    assert req.num_samples == 1 and req.temperature == 0.0 and "\\boxed{answer}" in req.messages[0]["content"]


# ------------------------------------------------------------------ frontend server
def test_frontend_server_serves_dashboard_only() -> None:
    from http.server import ThreadingHTTPServer

    from orion.studio.frontend_server import make_handler

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler("http://127.0.0.1:8000"))
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        assert b"ORION AI Research Studio" in urllib.request.urlopen(base + "/").read()
        assert b'"http://127.0.0.1:8000"' in urllib.request.urlopen(base + "/config.js").read()
        assert urllib.request.urlopen(base + "/static/studio.js").status == 200
        for bad in ("/static/../../../pyproject.toml", "/static/nope.js", "/etc/passwd"):
            with pytest.raises(urllib.error.HTTPError):
                urllib.request.urlopen(base + bad)
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_shipped_config_loads() -> None:
    from .conftest import REPO

    cfg = load_config(REPO / CFG)
    assert cfg.imports_dir is not None and cfg.imports_dir.name == "imports"
    assert {s["type"] for s in cfg.sources} >= {"scratch_nb01", "tinker_toolkit", "qlora_nb02", "hf_model"}
