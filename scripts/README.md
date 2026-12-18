# Automation, Telemetry, and Verification Scripts

This directory and the repository root contain scripts for Quadlet stack orchestration, database backups, release upgrades, OpenRouter Pareto allowlist syncing, Langfuse/Raven efficiency scoring, and verification.

---

## 1. Stack Orchestration, Upgrades & Backups

### `start-stack.sh` (Root Directory)
Unified startup and credential extraction script for the systemd Quadlet-managed Podman stack.
- **Usage**:
  - `./start-stack.sh` (Restart the generated environment-specific pod service)
  - `./start-stack.sh --replace` (Stop + clean ports + render/install Quadlets + daemon-reload + recreate stack)
  - `./start-stack.sh --pull` (Pull GHCR release image and redeploy)
  - `./start-stack.sh --full-rebuild` (Same as `--replace` + rebuild the triage router image; dev only)
  - `./start-stack.sh --stop` (Stop pod and clean ports; dev-router-pod stays down by default)
- Quadlet templates live in `quadlets/`; rendered owner-only units use environment-specific namespaces (`llm-routing-dev` / `llm-routing-prod`). In `/dev/` worktrees, `.env.dev` is auto-detected (or pass `DEV_ENV_FILE=.env.dev`).
- Before rendering, the script writes the merged `.env` + optional `.env.dev` overlay to `${DATA_ROOT}/effective.env` (`0600`) using an explicit `APPLICATION_ENV` allowlist.
- `LITELLM_SALT_KEY` and `LITELLM_MIGRATE_FROM_MASTER_KEY` reach LiteLLM strictly as Podman secrets via `scripts/litellm_secrets.py`. Contract and two-boot migration: [docs/litellm-salt-key.md](../docs/litellm-salt-key.md).

### `scripts/litellm_secrets.py`
Called by `start-stack.sh` to validate (`apply`) and prune (`prune`) the LiteLLM salt-key Podman secrets before any teardown or deploy. Never prints secret values. Tests: `tests/test_litellm_secrets.py`, `tests/test_salt_key_wiring.py`.

### `scripts/upgrade-prod.sh`
Release-driven prod upgrade: `scripts/upgrade-prod.sh [--dry-run] [<tag>]` clones the release tag, syncs runtime files into `~/prod/LLM-Routing` without touching `.env`, `data/`, or `backups/`, and redeploys with `start-stack.sh --pull`. Tests: `tests/test_upgrade_prod_host_units.py`.

### `scripts/backup.sh`
Automated PostgreSQL (`postgres` + `langfuse`) and config backup (`umask 077`, `0600` files, 14-day retention) run before every stack deployment. Tests: `tests/test_backup_script.py`.

### `scripts/package_release.sh`
Builds the minimal `llm-routing-deploy.tar.gz` release bundle attached to GitHub releases by `.github/workflows/docker-publish.yml`.

### `scripts/dev-setup.sh`
Creates a local Python 3.15 `uv` virtual environment (`.venv`) matching `.github/workflows/test.yml` (pass `--with-playwright` to install Chromium).

---

## 2. Telemetry, Guardrails & Evaluation Scripts

### `scripts/efficiency_scorecard.py`
Queries the Langfuse v2 observations API (`LANGFUSE_READ_*` Viewer credentials via `scripts/langfuse_read_auth.py`) over a configurable window (`--hours`, `--session`, `--json`) to report per-model/session cache-hit rate, uncached prompt tokens, reasoning tokens, and exact OpenRouter billed cost (folding `openrouter_billed_cost_usd` trace scores). Tests: `tests/test_efficiency_scorecard.py`.

### `scripts/sync_openrouter_pareto_allowlist.py`
Driven daily by `openrouter-pareto-sync.timer` (`06:30`): queries Artificial Analysis V2 benchmarks and OpenRouter spend/guardrails, keeps `OPENROUTER_AUTO_ALLOWED_MODELS` aligned with top Pareto picks, and sends spend/frontier alerts. Tests: `tests/test_sync_openrouter_pareto_allowlist.py`.

### `scripts/score_trajectories_raven.py`
Driven daily by `raven-trajectory-score.timer` (`07:00`): scores Langfuse sessions and native Hindsight internal `call_type=llm` traces with `langchain/raven-1:free` (with `429/5xx` `Retry-After` backoff and `:free` pacing), writes 5 rubrics to Langfuse, and emails a daily digest with Google AI Ultra quota and Hindsight stats. Tests: `tests/test_score_trajectories_raven.py`.

### `scripts/eval_switchyard_decisions.py`
Evaluates Switchyard decision backends (`openrouter_decisions` vs local `:8086` `/v1/systemone`) against golden prompts or Langfuse traces. Tests: `tests/test_eval_switchyard_decisions.py`.

### `scripts/langfuse_read_auth.py`
Shared auth helper for host-side Langfuse trace readers (`LANGFUSE_READ_PUBLIC_KEY` / `LANGFUSE_READ_SECRET_KEY`, falling back to `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY`). Tests: `tests/test_langfuse_read_auth.py`.

### `scripts/chat_helpers.py`
Shared defensive chat completion response parser (`parse_chat_response`) used by `scripts/verification/`. Tests: `tests/test_chat_helpers.py`.

---

## 3. Verification Scripts (`scripts/verification/`)

- **`verify_breaker.py`**: Sanity check for `router/circuit_breaker.py` exponential cooldown transitions (run in CI).
- **`verify_canonical_endpoints.py`**: Live-stack E2E smoke test for prod or dev (`--dev`), validating canonical endpoints, Switchyard routes, LAN-only guards, and Langfuse ingestion visibility.
- **`mock_rate_limit_server.py`**: Local `127.0.0.1:9999` mock server returning `429 Rate Limit Exceeded` for cooldown testing.
- **`verification_helpers.py`**: Shared HTTP/response helpers for verification scripts.

---

## 4. Test Suite

All unit, contract, and Playwright tests live under `tests/`, `router/tests/`, and `litellm/tests/` and are configured via `[tool.pytest.ini_options]` in `pyproject.toml`. CI enforces `ruff`, `mypy`, `verify_breaker.py`, and `--cov-branch --cov-fail-under=100`.
