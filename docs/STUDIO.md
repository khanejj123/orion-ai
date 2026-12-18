# ORION Research Studio

Model registry, inference API and training dashboard for ORION AI (`src/orion/studio`).

**Rule:** the Studio never produces a metric. Every value shown is one of:

| Badge | Meaning |
|---|---|
| `fichier` / `file` | read from a result file written by a real run; carries the file path, size, mtime and **sha256** |
| `calculé` / `computed` | derived analytically from a configuration (e.g. a parameter count) |
| `déclaré` / `user_reported` | stated by a person (`configs/studio/claims.yaml`); automatically checked against result files: `unverified` → `confirmed` or `mismatch` |

When a file is missing, the record is `pending` and has no value. Corrupt files are reported in the
ingestion log, never repaired or guessed.

## Architecture

```
result files (Kaggle, Drive/ORION_TINKER, V2 trainer)          configs/studio/*.yaml
        │                                                              │
        ▼                                                              ▼
registry/ingest/  (plug-ins, @register("<type>"))  ──►  registry/build.py  ──►  artifacts/registry.json
  scratch_nb01     ORION_01 output folder                (claims, experiments,      (snapshot, rebuilt
  tinker_toolkit   notebooks 03-08 registry/ledger/       pure function of files)     on every refresh)
                   run_state/eval files                          │
  jsonl_metrics    V2 trainer metrics.jsonl                      ▼
                                                        service.py (StudioService)
backends/  (plug-ins, @register_backend)  ◄──────────────────────┤
  scratch_torch   local PyTorch, ORION_01 architecture           ▼
  tinker          Tinker sampling, gated + budgeted       api/app.py (FastAPI)  ──►  dashboard/static (vanilla JS)
experiments/plan.py  offline cost bounds + protocol parity + notebook overrides
arch/nb01.py         the exact notebook-01 Transformer (interleaved RoPE), 12,587,904 params by default
```

Extending: a new result format = one ingestor function; a new Tinker model = one catalog entry in
`configs/studio/tinker_catalog.yaml`; a new serving engine (vLLM, HF) = one backend factory.

## Using it

```bash
pip install -e ".[studio]"
# 1. copy the real outputs (see artifacts/README.md)
#    Kaggle  /kaggle/working/orion_scratch  -> artifacts/scratch/orion_scratch/
#    Drive   MyDrive/ORION_TINKER            -> artifacts/tinker/ORION_TINKER/   (a symlink works)
orion-studio ingest          # builds artifacts/registry.json, prints statuses, claim verification, issues
orion-studio serve           # http://127.0.0.1:8000/studio  (API docs: /docs)
orion-studio plan            # comparative experiment plan (offline)
```

### API

| Method | Path | |
|---|---|---|
| GET | `/api/health`, `/api/registry`, `/api/models[/{id}]`, `/api/runs[/{id}]`, `/api/evals`, `/api/costs`, `/api/experiments`, `/api/issues` | read the snapshot |
| POST | `/api/registry/refresh` | re-read the files |
| POST | `/api/generate` | `{model, prompt \| messages, max_new_tokens, temperature, top_k, top_p, seed, num_samples, reasoning_effort}` |
| POST | `/api/score` | perplexity of a text under a local model |
| POST | `/v1/chat/completions` | OpenAI-compatible subset |

Security: binds to 127.0.0.1 by default; set `ORION_STUDIO_TOKEN` to require `Authorization: Bearer …`
on POST endpoints (mandatory to bind another address).

### Tinker inference (billed)

Refused unless the **server** environment has `ORION_ALLOW_PAID_RUN=1` and `TINKER_API_KEY`
(`read -s TINKER_API_KEY; export TINKER_API_KEY` — never in a file). Each request reserves a worst-case
cost (all samples reach `max_tokens`, ×1.15 ×1.25) against `inference.tinker_session_budget_usd`
(default $1). Prompts are rendered with the official `tml-renderers` (Harmony / tml_v0), exactly as in
training; only the final channel is returned as text, the reasoning separately.

`orion-studio preflight` (free metadata calls) checks that base models are served and that registered
checkpoints still exist. **The GPT-OSS pilot checkpoint was saved with a 7-day TTL** (notebook 03); the
registry shows its expiry date. Extend it if needed: `orion-studio tinker-ttl tinker://… --days 30`.

## The from-scratch model

`arch/nb01.py` is the notebook-01 model, verified equal (same state_dict, identical logits) to the
verbatim copy in `benchmarks/original_nb01.py`. Its default config gives exactly **12,587,904**
parameters (3,145,728 embedding + 6 × 1,573,632 blocks + 384 final norm), matching the reported count.
The reported 528,048,128 tokens = 64,459 steps × 8,192 tokens/step (batch 8 × accum 4 × ctx 256). These
two consistency checks are arithmetic only; the claims stay `unverified` until `metrics.json` is ingested.

Caveat kept from notebook 01: its test set is deduplicated and its tokenizer is custom, so its perplexity
is **not comparable** with published WikiText-103 numbers.

## Comparative experiment (prepared, not launched)

`configs/studio/experiments/cmp_inkling2mini_vs_gptoss120b.yaml`: same RFT-SFT → GRPO recipe on
Inkling-2-Mini (looped MoE) and GPT-OSS-120B (deep MoE), same splits (`pools.json`), same evaluation
items (notebook 07). Availability re-checked on Tinker's official pricing page on 2026-12-13.

* Executor: notebook 05, with the cell printed by `orion-studio plan` pasted after its CFG/GRPO cell
  (aligns `rft_n`, GRPO `steps`, `group`, `min_math_level` with notebooks 03/04).
* GRPO steps are matched to the steps GPT-OSS **actually** completed once `04_gptoss_grpo/run_state.json`
  is ingested (GPT-OSS can stop early on its $12 budget).
* Cost upper bound on the free tier: $0. On the paid id the matched plan would be ≈ $45.81 (upper bound),
  far above the $1.20 `alt` budget: keep the free-tier id.
