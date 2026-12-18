"""``orion-studio`` command line.

  orion-studio ingest      [--config ...]   rebuild artifacts/registry.json from result files
  orion-studio import      <archive.zip> [--name N] [--force]   validate + import an exported archive
  orion-studio imports     [--config ...]   list imported archives and their validation
  orion-studio serve       [--config ...]   start the API + dashboard (http://127.0.0.1:8000/studio)
  orion-studio frontend    [--port 3000] [--api URL]   serve the dashboard on its own port
  orion-studio plan        [--config ...]   print the comparative-experiment plans (offline, no cost)
  orion-studio preflight   [--config ...]   FREE Tinker metadata checks (served models, checkpoints)
  orion-studio tinker-ttl  <tinker://path> --days N   extend a checkpoint's TTL (metadata call)

``preflight`` and ``tinker-ttl`` need TINKER_API_KEY in the environment. They never sample or train.
Set the key without writing it anywhere (PowerShell: ``$env:TINKER_API_KEY = Read-Host -MaskInput``;
bash: ``read -s TINKER_API_KEY && export TINKER_API_KEY``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

DEFAULT_CONFIG = "configs/studio/studio.yaml"


def _cfg(path: str):  # type: ignore[no-untyped-def]
    from orion.studio.registry.build import load_config

    return load_config(path)


def cmd_ingest(a: argparse.Namespace) -> int:
    from orion.studio.registry.build import build_registry

    cfg = _cfg(a.config)
    s = build_registry(cfg)
    print(f"registry built {s.built_at} -> {cfg.snapshot_out}")
    for m in s.models:
        ms = {
            x.name: (x.value, x.provenance, x.verification)
            for x in m.metrics
            if x.name in ("parameters", "parameters_in_weights", "tokens_seen", "test_perplexity")
        }
        print(
            f"  {m.id:24s} {m.status:18s} backend={m.backend or '-':14s} "
            f"metrics={len(m.metrics):3d} {ms if ms else ''}"
        )
    for r in s.runs:
        print(f"  run {r.id:36s} {r.status:12s} series={len(r.series)}")
    print(f"  evals={len(s.evals)} cost_files={len(s.costs)} experiments={len(s.experiments)}")
    for i in s.issues:
        print(f"  [{i.level}] {i.source}: {i.message}")
    return 1 if any(i.level == "error" for i in s.issues) else 0


def cmd_import(a: argparse.Namespace) -> int:
    from orion.studio.importer import ImportError_, import_archive
    from orion.studio.registry.build import build_registry

    cfg = _cfg(a.config)
    imports_dir = cfg.imports_dir or (cfg.root / "artifacts" / "imports")
    try:
        out = import_archive(
            a.archive,
            imports_dir,
            name=a.name,
            force=a.force,
            max_total_bytes=int(float(cfg.inference.get("import_max_gb", 40)) * 2**30),
        )
    except ImportError_ as e:
        print(f"REJECTED: {e}", file=sys.stderr)
        return 2
    v = out.manifest.get("validation", {})
    state = "already imported (same sha256)" if out.already_imported else "imported"
    print(f"{state}: {out.slug}  kind={out.kind}  files={len(out.manifest.get('files', []))}  -> {out.path}")
    print("detected:", json.dumps(out.manifest.get("detected", {}), indent=2, default=str))
    for w in v.get("warnings", []):
        print(f"  [warning] {w}")
    for e in v.get("errors", []):
        print(f"  [error] {e}")
    s = build_registry(cfg)
    print(
        f"registry rebuilt {s.built_at}: {len(s.models)} models, "
        f"{len(s.evals)} evals, {len(s.costs)} cost files"
    )
    return 0 if v.get("ok", False) else 1


def cmd_imports(a: argparse.Namespace) -> int:
    from orion.studio.importer import list_imports

    cfg = _cfg(a.config)
    rows = list_imports(cfg.imports_dir or (cfg.root / "artifacts" / "imports"))
    if not rows:
        print("no imported archive")
    for folder, man in rows:
        v = man.get("validation", {})
        print(
            f"{folder.name:40s} {man.get('kind', '?'):15s} {man.get('imported_at')}  "
            f"files={len(man.get('files', []))}  ok={v.get('ok')}  errors={len(v.get('errors', []))}  "
            f"archive={man.get('archive', {}).get('name')} "
            f"sha256={str(man.get('archive', {}).get('sha256'))[:12]}"
        )
    return 0


def cmd_frontend(a: argparse.Namespace) -> int:
    from orion.studio.frontend_server import serve_frontend

    cfg = _cfg(a.config)
    port = int(a.port or cfg.server.get("frontend_port", 3000))
    api = a.api or f"http://127.0.0.1:{cfg.server.get('port', 8000)}"
    serve_frontend(a.host or "127.0.0.1", port, api)
    return 0


def cmd_serve(a: argparse.Namespace) -> int:
    import uvicorn

    from orion.studio.api.app import create_app

    cfg = _cfg(a.config)
    host = a.host or cfg.server.get("host", "127.0.0.1")
    port = int(a.port or cfg.server.get("port", 8000))
    if host not in ("127.0.0.1", "localhost") and not os.environ.get("ORION_STUDIO_TOKEN"):
        print("Refusing to bind a non-local address without ORION_STUDIO_TOKEN set.", file=sys.stderr)
        return 2
    uvicorn.run(create_app(cfg), host=host, port=port)
    return 0


def cmd_plan(a: argparse.Namespace) -> int:
    from orion.studio.registry.build import build_registry

    s = build_registry(_cfg(a.config), write=False)
    for e in s.experiments:
        print(f"== {e.id} [{e.status}]\n{e.title}")
        print(json.dumps(e.plan, indent=2))
    return 0


def _require_key() -> None:
    if not os.environ.get("TINKER_API_KEY"):
        print(
            "TINKER_API_KEY is not set. Export it in this shell "
            "(e.g. `read -s TINKER_API_KEY; export TINKER_API_KEY`).",
            file=sys.stderr,
        )
        raise SystemExit(2)


def cmd_preflight(a: argparse.Namespace) -> int:
    """Free metadata calls only (capabilities, checkpoint info). No sampling, no training."""
    _require_key()
    import tinker

    from orion.studio.registry.build import build_registry

    s = build_registry(_cfg(a.config), write=False)
    caps = tinker.ServiceClient().get_server_capabilities()
    served = {m.model_name: m for m in caps.supported_models}
    print("Served base models used by the Studio:")
    for base in sorted({m.base_model for m in s.models if m.base_model}):
        cap = served.get(base)
        print(f"  {base:56s} {'served' if cap else 'NOT LISTED'}")
    rest = tinker.ServiceClient().create_rest_client()
    print("Registered checkpoints:")
    for m in s.models:
        for art in m.artifacts:
            if art.location.startswith("tinker://"):
                try:
                    info = rest.get_weights_info_by_tinker_path(art.location).result()
                    print(f"  {m.id:24s} OK   {art.location}  {info}")
                except Exception as e:
                    print(f"  {m.id:24s} FAIL {art.location}  ({type(e).__name__}: {str(e)[:120]})")
    return 0


def cmd_ttl(a: argparse.Namespace) -> int:
    _require_key()
    import tinker

    rest = tinker.ServiceClient().create_rest_client()
    rest.set_checkpoint_ttl_from_tinker_path(a.path, int(a.days * 86400)).result()
    print(f"TTL of {a.path} set to {a.days} days from now")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="orion-studio", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (
        ("ingest", cmd_ingest),
        ("serve", cmd_serve),
        ("plan", cmd_plan),
        ("preflight", cmd_preflight),
        ("import", cmd_import),
        ("imports", cmd_imports),
        ("frontend", cmd_frontend),
    ):
        sp = sub.add_parser(name)
        sp.add_argument("--config", default=DEFAULT_CONFIG)
        sp.set_defaults(fn=fn)
        if name in ("serve", "frontend"):
            sp.add_argument("--host")
            sp.add_argument("--port", type=int)
        if name == "frontend":
            sp.add_argument("--api", help="API base URL (default http://127.0.0.1:<server.port>)")
        if name == "import":
            sp.add_argument("archive", help="path of the exported .zip archive")
            sp.add_argument("--name", help="folder name under artifacts/imports (default: archive name)")
            sp.add_argument("--force", action="store_true", help="import again even if already imported")
    t = sub.add_parser("tinker-ttl")
    t.add_argument("path")
    t.add_argument("--days", type=float, required=True)
    t.set_defaults(fn=cmd_ttl)
    a = p.parse_args(argv)
    if hasattr(a, "config") and not Path(a.config).exists():
        print(
            f"config not found: {a.config} (run from the repository root or pass --config)", file=sys.stderr
        )
        return 2
    return int(a.fn(a))


if __name__ == "__main__":
    raise SystemExit(main())
