"""ORION Studio HTTP API (FastAPI) + static dashboard.

Read endpoints expose the registry snapshot (models, runs, evaluations, costs, datasets, imports,
experiments) and the host status. Write / compute endpoints (generate, stream, score, reasoning,
chat completions, refresh, imports) require ``Authorization: Bearer <token>`` when
``ORION_STUDIO_TOKEN`` is set in the server environment (mandatory as soon as the server is not bound
to localhost). Tinker-backed generation is additionally gated (see backends/tinker_remote.py).

CORS: the dashboard can also be served on its own port (``orion-studio frontend``, default 3000); the
allowed origins come from ``server.cors_origins`` or ``ORION_CORS_ORIGINS`` (comma separated).
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import tempfile
import time
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from orion.studio import STUDIO_VERSION
from orion.studio.backends import BackendError, GenerationRequest
from orion.studio.backends.scratch import ScratchTorchBackend
from orion.studio.importer import ImportError_, import_archive
from orion.studio.registry.build import StudioConfig
from orion.studio.service import StudioService

STATIC = Path(__file__).resolve().parent.parent / "dashboard" / "static"
SERVABLE_EXT = {".png", ".jpg", ".jpeg", ".svg", ".pdf", ".md", ".json", ".csv", ".txt"}
DOC_EXT = {".md", ".json", ".csv", ".txt", ".yaml"}


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class GenerateBody(BaseModel):
    model: str
    prompt: str | None = None
    messages: list[Message] | None = None
    max_new_tokens: int = Field(128, ge=1, le=8192)
    temperature: float = Field(0.8, ge=0.0, le=2.0)
    top_k: int | None = Field(None, ge=1)
    top_p: float | None = Field(None, gt=0.0, le=1.0)
    seed: int | None = None
    num_samples: int = Field(1, ge=1, le=8)
    reasoning_effort: str | float | None = None
    raw: bool = False

    def to_request(self) -> GenerationRequest:
        req = GenerationRequest(
            prompt=self.prompt,
            messages=[m.model_dump() for m in self.messages] if self.messages else None,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
            seed=self.seed,
            num_samples=self.num_samples,
            reasoning_effort=self.reasoning_effort,
            raw=self.raw,
        )
        if not req.prompt and not req.messages:
            raise HTTPException(422, "give a prompt or messages")
        return req


class ScoreBody(BaseModel):
    model: str
    text: str = Field(..., min_length=1, max_length=200_000)


class ChatBody(BaseModel):  # OpenAI-compatible subset
    model: str
    messages: list[Message]
    max_tokens: int = Field(256, ge=1, le=8192)
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    top_p: float | None = Field(None, gt=0.0, le=1.0)
    n: int = Field(1, ge=1, le=8)
    seed: int | None = None


class ReasonBody(BaseModel):
    model: str
    problem: str = Field(..., min_length=1, max_length=20_000)
    template: Literal["orion_math", "gsm8k_qlora", "raw"] | None = None
    strategy: Literal["greedy", "self_consistency"] = "greedy"
    k: int = Field(5, ge=2, le=16)
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    max_new_tokens: int = Field(512, ge=1, le=4096)
    seed: int | None = None
    reasoning_effort: str | None = None
    gold: str | None = Field(None, max_length=500)


class ImportPathBody(BaseModel):
    path: str = Field(..., min_length=1, max_length=1000)
    name: str | None = Field(None, max_length=80)
    force: bool = False


def _require_token(authorization: str | None = Header(default=None)) -> None:
    expected = os.environ.get("ORION_STUDIO_TOKEN")
    if not expected:
        return
    given = (authorization or "").removeprefix("Bearer ").strip()
    if not secrets.compare_digest(given, expected):
        raise HTTPException(401, "invalid or missing bearer token")


def _require_studio_header(x_orion_studio: str | None = Header(default=None)) -> None:
    """Multipart uploads are 'simple' CORS requests: a custom header forces a preflight, so another
    site open in the browser cannot post files to the local Studio."""
    if x_orion_studio != "1":
        raise HTTPException(400, "missing X-Orion-Studio header")


def _http(e: Exception) -> HTTPException:
    if isinstance(e, HTTPException):
        return e
    if isinstance(e, KeyError):
        return HTTPException(404, f"unknown model {e.args[0]!r}")
    if isinstance(e, BackendError):
        return HTTPException(e.status_code, str(e))
    if isinstance(e, ValueError):
        return HTTPException(422, str(e))
    return HTTPException(500, f"{type(e).__name__}: {e}")


def _cors_origins(cfg: StudioConfig) -> list[str]:
    env = os.environ.get("ORION_CORS_ORIGINS")
    if env:
        return [o.strip() for o in env.split(",") if o.strip()]
    return list(cfg.server.get("cors_origins", ["http://localhost:3000", "http://127.0.0.1:3000"]))


def _sse(ev: dict[str, Any]) -> str:
    return f"event: {ev.get('type', 'message')}\ndata: {json.dumps(ev, default=str)}\n\n"


def create_app(cfg: StudioConfig, service: StudioService | None = None) -> FastAPI:
    svc = service or StudioService(cfg)
    app = FastAPI(
        title="ORION Research Studio",
        version=STUDIO_VERSION,
        description="Model registry, artifact import, inference and research dashboard for ORION AI. "
        "Every metric comes from a result file (with sha256) or is labelled otherwise.",
    )
    app.state.service = svc
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins(cfg),
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Orion-Studio"],
        max_age=600,
    )
    imports_dir = cfg.imports_dir or (cfg.root / "artifacts" / "imports")
    max_import = int(float(cfg.inference.get("import_max_gb", 40)) * 2**30)

    # ------------------------------------------------------------ read-only registry
    @app.get("/api/health")
    def health() -> dict[str, Any]:
        s = svc.snapshot
        return {
            "status": "ok",
            "version": STUDIO_VERSION,
            "registry_built_at": s.built_at,
            "models": len(s.models),
            "servable_models": sum(1 for m in s.models if m.backend),
            "runs": len(s.runs),
            "evals": len(s.evals),
            "imports": len(s.imports),
            "issues": {lv: sum(1 for i in s.issues if i.level == lv) for lv in ("error", "warning", "info")},
            **svc.status(),
        }

    @app.get("/api/registry")
    def registry() -> dict[str, Any]:
        return svc.snapshot.to_dict()

    @app.get("/api/models")
    def models() -> list[dict[str, Any]]:
        return [asdict(m) for m in svc.snapshot.models]

    @app.get("/api/models/{model_id}")
    def model(model_id: str) -> dict[str, Any]:
        rec = svc.snapshot.model(model_id)
        if rec is None:
            raise HTTPException(404, f"unknown model {model_id!r}")
        return {**asdict(rec), "evals": [asdict(e) for e in svc.snapshot.evals if e.model_id == model_id]}

    @app.get("/api/runs")
    def runs() -> list[dict[str, Any]]:
        return [
            {
                "id": r.id,
                "model_id": r.model_id,
                "kind": r.kind,
                "status": r.status,
                "title": r.title,
                "series": [s.name for s in r.series],
                "n_points": sum(len(s.steps) for s in r.series),
            }
            for r in svc.snapshot.runs
        ]

    @app.get("/api/runs/{run_id:path}")
    def run(run_id: str) -> dict[str, Any]:
        r = svc.snapshot.run(run_id)
        if r is None:
            raise HTTPException(404, f"unknown run {run_id!r}")
        return asdict(r)

    @app.get("/api/evals")
    def evals() -> list[dict[str, Any]]:
        return [asdict(e) for e in svc.snapshot.evals]

    @app.get("/api/costs")
    def costs() -> dict[str, Any]:
        c = svc.snapshot.costs
        return {
            "stages": [asdict(x) for x in c],
            "total_committed_usd": round(sum(x.committed_usd for x in c), 4),
            "studio_inference": svc.status()["tinker_inference"],
        }

    @app.get("/api/datasets")
    def datasets() -> list[dict[str, Any]]:
        return [asdict(d) for d in svc.snapshot.datasets]

    @app.get("/api/experiments")
    def experiments() -> list[dict[str, Any]]:
        return [asdict(e) for e in svc.snapshot.experiments]

    @app.get("/api/issues")
    def issues() -> list[dict[str, Any]]:
        return [asdict(i) for i in svc.snapshot.issues]

    @app.get("/api/system")
    def system() -> dict[str, Any]:
        return svc.system()

    # ------------------------------------------------------------ research documents and files
    def _documents() -> dict[str, Path]:
        root = cfg.root
        docs: dict[str, Path] = {}
        for p in [root / "PROJECT_STATE.md", root / "ROADMAP.md", root / "README.md"]:
            if p.exists():
                docs[p.name] = p
        for folder in (root / "docs", root / "docs" / "results"):
            if folder.is_dir():
                for p in sorted(folder.iterdir()):
                    if p.is_file() and p.suffix in DOC_EXT:
                        docs[p.relative_to(root).as_posix()] = p
        for rec in svc.snapshot.imports:
            for d in rec.documents:
                docs[f"imports/{rec.slug}/{d}"] = Path(rec.path) / d
        return docs

    @app.get("/api/research/documents")
    def documents() -> list[dict[str, Any]]:
        out = []
        for doc_id, p in _documents().items():
            st = p.stat()
            out.append(
                {
                    "id": doc_id,
                    "title": p.stem.replace("_", " "),
                    "kind": p.suffix.lstrip("."),
                    "size_bytes": st.st_size,
                    "modified": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(st.st_mtime)),
                    "group": "import"
                    if doc_id.startswith("imports/")
                    else ("result" if "/results/" in doc_id else "doc"),
                }
            )
        return out

    @app.get("/api/research/documents/{doc_id:path}")
    def document(doc_id: str) -> PlainTextResponse:
        p = _documents().get(doc_id)  # only listed documents can be read
        if p is None:
            raise HTTPException(404, "unknown document")
        if p.stat().st_size > 2 * 2**20:
            raise HTTPException(413, "document larger than 2 MiB")
        return PlainTextResponse(p.read_text(encoding="utf-8", errors="replace"))

    @app.get("/api/files/{slug}/{path:path}")
    def import_file(slug: str, path: str) -> FileResponse:
        rec = next((r for r in svc.snapshot.imports if r.slug == slug), None)
        if rec is None or (path not in rec.figures and path not in rec.documents):
            raise HTTPException(404, "file not exposed by this import")
        p = Path(rec.path) / path
        if p.suffix.lower() not in SERVABLE_EXT or not p.is_file():
            raise HTTPException(404, "file not available")
        return FileResponse(p)

    @app.get("/api/artifact-figure/{model_id}", include_in_schema=False)
    def figure(model_id: str) -> FileResponse:
        rec = svc.snapshot.model(model_id)
        fig = next((a for a in (rec.artifacts if rec else []) if a.kind == "figure"), None)
        if fig is None:
            raise HTTPException(404, "no figure")
        return FileResponse(fig.location)

    # ------------------------------------------------------------ imports
    @app.get("/api/imports")
    def list_imports() -> list[dict[str, Any]]:
        return [asdict(r) for r in svc.snapshot.imports]

    def _after_import(outcome: Any) -> dict[str, Any]:
        snap = svc.refresh()
        return {
            "slug": outcome.slug,
            "kind": outcome.kind,
            "already_imported": outcome.already_imported,
            "validation": outcome.manifest.get("validation"),
            "detected": outcome.manifest.get("detected"),
            "files": len(outcome.manifest.get("files", [])),
            "registry_built_at": snap.built_at,
        }

    @app.post("/api/imports/path", dependencies=[Depends(_require_token)])
    def import_from_path(body: ImportPathBody) -> dict[str, Any]:
        try:
            outcome = import_archive(
                body.path, imports_dir, name=body.name, force=body.force, max_total_bytes=max_import
            )
        except ImportError_ as e:
            raise HTTPException(422, str(e)) from e
        return _after_import(outcome)

    @app.post("/api/imports/upload", dependencies=[Depends(_require_token), Depends(_require_studio_header)])
    def import_upload(file: UploadFile = File(...), force: bool = False) -> dict[str, Any]:  # noqa: B008
        name = Path(file.filename or "upload.zip").name
        if not name.lower().endswith(".zip"):
            raise HTTPException(422, "only .zip archives can be imported")
        imports_dir.mkdir(parents=True, exist_ok=True)
        tmpdir = Path(tempfile.mkdtemp(prefix=".upload-", dir=imports_dir))
        dest = tmpdir / name
        try:
            size = 0
            with dest.open("wb") as out:
                while block := file.file.read(1 << 20):
                    size += len(block)
                    if size > max_import:
                        raise HTTPException(413, "archive larger than inference.import_max_gb")
                    out.write(block)
            try:
                outcome = import_archive(
                    dest, imports_dir, name=Path(name).stem, force=force, max_total_bytes=max_import
                )
            except ImportError_ as e:
                raise HTTPException(422, str(e)) from e
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
        return _after_import(outcome)

    # ------------------------------------------------------------ actions
    @app.post("/api/registry/refresh", dependencies=[Depends(_require_token)])
    def refresh() -> dict[str, Any]:
        s = svc.refresh()
        return {"built_at": s.built_at, "models": len(s.models), "issues": len(s.issues)}

    @app.post("/api/generate", dependencies=[Depends(_require_token)])
    def generate(body: GenerateBody) -> dict[str, Any]:
        req = body.to_request()
        try:
            return asdict(svc.generate(body.model, req))
        except Exception as e:
            raise _http(e) from e

    @app.post("/api/generate/stream", dependencies=[Depends(_require_token)])
    def generate_stream(body: GenerateBody) -> StreamingResponse:
        """Server-sent events: ``start``, ``delta`` (text pieces), ``done`` (tokens, stop reason,
        latency, time to first token, tokens/s) or ``error`` ({status, detail})."""
        req = body.to_request()
        rec = svc.snapshot.model(body.model)
        if rec is None:
            raise HTTPException(404, f"unknown model {body.model!r}")

        def events() -> Iterator[str]:
            try:
                for ev in svc.stream(body.model, req):
                    yield _sse(ev)
            except Exception as e:
                h = _http(e)
                yield _sse({"type": "error", "status": h.status_code, "detail": h.detail})

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/generate/estimate", dependencies=[Depends(_require_token)])
    def estimate(body: GenerateBody) -> dict[str, Any]:
        """Prompt size and worst-case cost of a request, computed locally (no billed call)."""
        try:
            return svc.estimate(body.model, body.to_request())
        except Exception as e:
            raise _http(e) from e

    @app.post("/api/reasoning/solve", dependencies=[Depends(_require_token)])
    def reasoning_solve(body: ReasonBody) -> dict[str, Any]:
        from orion.studio.reasoning import solve

        try:
            return solve(svc, body.model, body.model_dump())
        except Exception as e:
            raise _http(e) from e

    @app.get("/api/reasoning/templates")
    def reasoning_templates() -> dict[str, str]:
        from orion.studio.reasoning import TEMPLATES

        return {k: v["label"] for k, v in TEMPLATES.items()}

    @app.post("/api/score", dependencies=[Depends(_require_token)])
    def score(body: ScoreBody) -> dict[str, Any]:
        try:
            be = svc.backend(body.model)
        except Exception as e:
            raise _http(e) from e
        if not isinstance(be, ScratchTorchBackend):
            raise HTTPException(400, "scoring is available for the local from-scratch model only")
        try:
            return {"model": body.model, **be.score(body.text)}
        except Exception as e:
            raise _http(e) from e

    @app.post("/api/models/{model_id}/unload", dependencies=[Depends(_require_token)])
    def unload(model_id: str) -> dict[str, Any]:
        return {"model": model_id, "unloaded": svc.unload(model_id)}

    @app.post("/v1/chat/completions", dependencies=[Depends(_require_token)])
    def chat(body: ChatBody) -> dict[str, Any]:
        req = GenerationRequest(
            messages=[m.model_dump() for m in body.messages],
            max_new_tokens=body.max_tokens,
            temperature=body.temperature,
            top_p=body.top_p,
            num_samples=body.n,
            seed=body.seed,
        )
        try:
            out = svc.generate(body.model, req)
        except Exception as e:
            raise _http(e) from e
        return {
            "id": f"chatcmpl-{secrets.token_hex(8)}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body.model,
            "choices": [
                {
                    "index": i,
                    "message": {"role": "assistant", "content": c.text},
                    "finish_reason": "stop" if c.stop_reason in ("eos", "stop") else "length",
                }
                for i, c in enumerate(out.completions)
            ],
            "usage": {
                "prompt_tokens": out.prompt_tokens,
                "completion_tokens": sum(c.tokens for c in out.completions),
                "total_tokens": out.prompt_tokens + sum(c.tokens for c in out.completions),
            },
        }

    @app.get("/api/models/{model_id}/backend")
    def backend_info(model_id: str) -> dict[str, Any]:
        try:
            return svc.backend(model_id).info()
        except Exception as e:
            raise _http(e) from e

    # ------------------------------------------------------------ dashboard
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse("/studio")

    @app.get("/studio", include_in_schema=False)
    def studio() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/config.js", include_in_schema=False)
    def config_js() -> Response:
        # served by the API itself: same origin, so the dashboard calls relative URLs
        return Response(
            "window.ORION_API_BASE = window.ORION_API_BASE || '';\n", media_type="application/javascript"
        )

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> Response:
        return Response(status_code=204)

    return app
