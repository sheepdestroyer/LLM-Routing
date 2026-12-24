# LLM-Routing — Agent Guidelines & Rules

Host-wide rules live in `~/AGENTS.md` (`E1`–`LOG6`, sudoless user `boy`). This file states `LLM-Routing`-specific conventions only.

## Canonical Architecture & Operations References

Consult these local canonical references before architectural changes to the FastAPI triage router, NVIDIA NeMo Switchyard (`route/*`, `/v1/decisions`, Option 7A `route/lan-auto`), LiteLLM proxy, PostgreSQL dynamic model sync (`router/model_sync.py`), `local-llm*` pooling (`x570-llm` + `gx10-llm`), Langfuse v4 OTEL observability, Pareto guardrails, Raven trajectory scoring, or the Control Center `/dashboard` (`router/dashboard_telemetry.py`):
- `~/doc/manuals/LLM-Routing.md` — full gateway architecture, Quadlet/secret deployment, Switchyard policies, Sticky QFN, and observability specification
- `~/doc/manuals/llm-stack-evaluation.md` — empirical evaluation handoff, promotion gates, AA v5.1 Pareto methodology, and spillover sweep results
- `~/wiki/entities/llm-routing.md` — living operational summary and current production state

## Git, Testing & CI Gate

- **Rebase over merge**: Rebase topic branches onto `origin/master` (`git rebase origin/master`). Preserve moved paths and placeholder credentials in `pod.yaml` / `start-stack.sh` during conflicts.
- **Python & CI parity**: CI (`.github/workflows/test.yml`) targets **Python 3.15** (`uv`) with `ruff check .`, `ruff format --check .`, `mypy`, `pytest -n auto --dist loadfile --cov-branch --cov-fail-under=100` (`COVERAGE_CORE=sysmon`), and `scripts/verification/verify_breaker.py`.
- **Pre-push & merge**: Run lint, format, mypy, and targeted 100%-covered tests locally (`E12`/`E13`), open a PR, and merge via `merge-guard merge <pr> --wait --required test`. Never push directly to `master`.

## Deployment & Dev/Prod Parity

- **Single manifest of record**: `pod.yaml` and `quadlets/*.container` templates define all container images and Quadlets (updated via Dependabot/Renovate). Never edit `~/prod/LLM-Routing/` sources directly (`E7`).
- **Production upgrades (gitless release deploy)**: Pull validated GHCR releases (`ghcr.io/sheepdestroyer/llm-routing:<TAG>`) using `~/prod/LLM-Routing/upgrade-prod.sh` (preview with `--dry-run`; `start-stack.sh` runs `./scripts/backup.sh` automatically with 14-day retention). Never `rm -rf ~/prod/LLM-Routing` — preserve `data/` and `backups/`.
- **On-demand dev stack (`dev-router-pod`)**: Disabled and down by default (Quadlets omit `WantedBy=default.target`; HAProxy uses it as `check backup`). Start for qualification with `DEV_ENV_FILE=.env.dev ./start-stack.sh` (or `--pull` / `--replace`; `--full-rebuild` in dev only) and stop afterward with `DEV_ENV_FILE=.env.dev ./start-stack.sh --stop`.
- **Systemd & credentials**: Manage `llm-routing-{prod,dev}-*.service` directly with `timeout 60 systemctl --user --no-pager ...` (`T1`/`T2`). All host-network services bind `127.0.0.1`/`::1` only (`DNS=none` + `/etc/resolv.conf:ro`). Database password and `LITELLM_SALT_KEY` are injected as Podman secrets by `start-stack.sh` (use LiteLLM's two-boot migration to rotate the salt).
- **Database restore**:
  ```bash
  podman exec -i prod-router-pod-postgres-db pg_restore -U postgres -d postgres --clean --if-exists < backups/postgres_db_<TS>.dump
  podman exec -i prod-router-pod-postgres-db pg_restore -U postgres -d langfuse --clean --if-exists < backups/langfuse_db_<TS>.dump
  ```
- **Retired components (do not reintroduce)**: `agy-*` proxy routes / `host_agy_daemon.py` (`v0.1.106`), `ollama-*` (`v0.1.108`), `agent-*-core` / `llm-routing-auto-free` / `openrouter-pareto-code` (`v0.1.117`).

## GitHub CLI

Prefer `gh` CLI (with `GITHUB_TOKEN="$GITHUB_MCP_PAT"`). If GraphQL queries lack scopes, fall back to `gh api` REST endpoints.
