# SOCRATES

SOCRATES is a cost-aware, human-in-the-loop review system for locating root-cause steps in recorded GUI-agent trajectories. It combines MTransition root-position probability estimation, reviewer-specific CatBoost inspection-cost prediction, and optimal interval dynamic programming. During interactive localization, reviewers inspect selected checkpoints and answer `before`, `at`, `after`, or `uncertain`.

This repository contains the complete SOCRATES implementation, verbatim model prompts, interactive web review interface, statistical analysis suite, and automated tests.

## Quickstart

Requires Python 3.10+ and Node.js / npm (Python 3.12 and Node.js 22 LTS recommended).

Create and activate a virtual environment from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the Python package and build the frontend:

```bash
python -m pip install -e .
cd web
npm ci
npm run build
cd ..
```

Point `--media-dir` to a local screenshot directory and start the review service:

```bash
socrates-serve --runtime-dir ./runtime --media-dir ./media --web-dir ./web/dist
```

The server listens on `127.0.0.1:8001` and stores local session state in `runtime/reviews.sqlite3`.

Pages:
- `/monitor?view=run` — Interactive root localization (RQ1: single-arm SOCRATES and counterbalanced crossover)
- `/monitor?view=random` — Timed step inspection (RQ2–RQ4: training and held-out timing folds)
- `/docs` — Interactive OpenAPI documentation

## Review workflows

### Import trajectories

Import normalized trajectory JSON via `POST /api/trajectories` (or raw framework traces via `POST /api/trajectory-records`).

```json
{
  "task_id": "example-task",
  "instruction": "Inspect the recorded action.",
  "steps": [
    {
      "action": {"type": "tap", "tap_position_normalized": {"x": 0.5, "y": 0.5}},
      "pre_screenshot": "example.png"
    }
  ]
}
```

Screenshot paths resolve inside `--media-dir` and support PNG, JPEG, and WebP. Step indices are zero-based. Supply `post_screenshot` when available; absent post-action screenshots are marked unavailable in the UI.

### Configure a study

Import the 100-trajectory pool, then open **Study setup and export** to supply six reviewer IDs, the stratified A25/B25/H50 allocation (seed 17), and final MTransition probability vectors. Interactive studies on H50 also take A25-trained reviewer cost predictions, with a fixed eight-check budget and five-trajectory blocks. Selecting a **Comparison arm** (e.g., probability-first) with matched `H_a`/`H_b` halves enables counterbalanced crossover studies directly in the UI.

Tasks open with an untimed preview before inspection timing begins. Sessions can be paused, resumed, and exported with full event and browsing logs.

### Standalone review API

`POST /api/reviews` creates an individual review session from `trajectory_id`, `reviewer_id`, per-step `pmf`, and positive `costs`, with configurable query and time budgets and selectable scheduling policy (`dp`, `probability`, `midpoint`, or `scan`). Model-backed inference can be enabled with `--model-path`, `--code-registry`, and `--cost-path`.

## Models & CLI tools

Install optional dependencies for cost estimation and local vision-language inference:

```bash
python -m pip install -e ".[cost]"
python -m pip install -e ".[prior]"
```

| Command | Purpose |
| --- | --- |
| `socrates-registry` | Build a deterministic single-token action-code registry from a local tokenizer. |
| `socrates-prior` | Run MTransition root-position probability inference (`Direct`, `MConfidence`, `MTransition`). |
| `socrates-agent` | Run the autonomous-investigation baseline across evidence regimes and tool budgets. |
| `socrates-fit` | Train the reviewer-aware CatBoost inspection-cost model (`fixed` or task-grouped `grouped_cv`). |
| `socrates-coldstart` | Run leave-one-reviewer-out and leave-one-application-out cost evaluation. |
| `socrates-evaluate` | Compute RQ1–RQ4 metrics, ablations, crossover contrasts, and summary tables. |
| `socrates-reproduce` | Generate a local provenance manifest binding code, prompts, and caller-supplied inputs. |

### Prior inference (`socrates-prior`)

`socrates-prior` loads a local unmodified vision-language model directory (default identifier `Qwen/Qwen3-VL-8B-Instruct`; override via `--backend` JSON declaring `model_name` and optional `processor_options`/`context_limit`). It accepts a single episode (`--trajectory`) or an episode map (`--episodes`) and applies identical entropy-uniform smoothing across `Direct`, `MConfidence`, and `MTransition`.

```bash
socrates-prior --episodes /path/to/episodes.json --media-dir /path/to/media \
  --model-path /path/to/local-vlm --code-registry /path/to/registry.json \
  --output results/prior.json
```

### Autonomous-investigation baseline (`socrates-agent`)

`socrates-agent` evaluates an autonomous investigator on the same recorded evidence using read-only tools (`INSPECT`, `COMPARE`, `FIND`) and `FINISH`, reading out its terminal belief through the same action-code softmax and entropy-uniform smoothing.

```bash
socrates-agent --episodes /path/to/episodes.json --media-dir /path/to/media \
  --model-path /path/to/local-vlm --code-registry /path/to/registry.json \
  --output results/agent.json
```

By default, it sweeps two evidence regimes (`full` and `indexed`) across tool budgets `4`, `8`, `16`, `32`, and `matched` (`7 + 3T` calls for a `T`-step trajectory). Narrow the grid with repeated `--evidence` and `--tool-budget` flags.

## Evaluation (`socrates-evaluate`)

Compute RQ1–RQ4 summary metrics, paired and crossover statistical contrasts (two-way cluster bootstrap CIs, exact reviewer-level Wilcoxon signed-rank tests, Holm step-down adjustments, Cliff's delta, and rank-biserial correlation), ablations, and computational overhead tables:

```bash
# RQ1: Interactive human study & controlled crossover
socrates-evaluate --interactive /path/to/interactive-export.json \
  --annotations /path/to/annotations.json --backgrounds /path/to/backgrounds.json \
  --output results/rq1

# RQ2–RQ4: Prior & cost prediction, policy comparison, ablations, noise & agentic baselines
socrates-evaluate --input /path/to/offline-input.json \
  --predictions /path/to/cost-predictions.json --agentic results/agent.json \
  --output results/rq234

# Cold-start cost generalization
socrates-coldstart --samples /path/to/timings.json \
  --training-task task-1 --training-task task-2 \
  --group reviewer --output results/cold-start-reviewer.json
```

Each evaluation writes `report.json` and `summary-tables.md`.

## Data and artifact availability

To protect participant privacy and respect third-party licensing terms, this repository **does not include or distribute**:
- Raw GUI-agent trajectories or recorded screen captures,
- Model weight files or private checkpoint configurations,
- Fitted cost-model weight binaries (`.cbm`), or
- Participant timing logs, review transcripts, or private study manifests.

All source code, prompt templates, protocol validators, interactive web review components, evaluation scripts, and automated tests are included in full. `scripts/check_repository.py` enforces this boundary across both the working tree and Git history.

## Development and tests

Run `npm run dev` inside `web/` for frontend development against a local backend on port `8001` (override with `VITE_API_TARGET`).

Run the full verification suite from the repository root:

```bash
python -m pip install -e ".[test,cost]"
python scripts/check_repository.py --history
python -m pytest -q
cd web
npm run check
npm run build
npx playwright install chromium
npm test
```

Playwright browser tests spin up an isolated local backend using temporary synthetic fixtures. Set `SOCRATES_TEST_PYTHON` to choose a specific Python interpreter.

## Repository layout

```text
socrates/           Python implementation and CLI entry points
  core/             Trajectory contracts, adapters, annotation schema, and utilities
  modules/          MTransition prior, agentic baseline, CatBoost cost model, and interval DP
  runtime/          Ordered-review state machine, budgets, timing, and study protocol
  analysis/         RQ1–RQ4 metrics, statistical inference, cold-start, and reporting
  web/              FastAPI review service, study session ledger, and static UI hosting
web/                React / TypeScript review interface and Playwright E2E test suite
tests/              Unit, contract, statistical, and API integration tests
scripts/            Repository publication boundary verifier
.github/            CI workflow and issue/PR templates
pyproject.toml      Package metadata, dependencies, and console scripts
LICENSE             Apache-2.0 license
```

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md). Source code is licensed under [Apache-2.0](LICENSE).
