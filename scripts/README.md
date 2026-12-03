# Automation, Testing, and Verification Scripts

This directory and the repository root contain various scripts used for stack orchestration, database backups, routing verification, classifier training/benchmarking, and system integration testing.

---

## 1. Stack Orchestration & Backups

### `start-stack.sh` (Root Directory)
Unified startup and credential extraction script for the systemd Quadlet-managed Podman stack.
- **Usage**:
  - `./start-stack.sh` (Restart the generated environment-specific pod service)
  - `./start-stack.sh --replace` (Stop + clean ports + render/install Quadlets + daemon-reload + recreate stack)
  - `./start-stack.sh --full-rebuild` (Same as `--replace` + rebuild the triage router image; required for code changes in `router/`)
- Quadlet templates live in `quadlets/`; rendered owner-only units use environment-specific namespaces: dev under `~/.config/containers/systemd/llm-routing-dev/` and prod under `~/.config/containers/systemd/llm-routing-prod/`. Dev uses `llm-routing-dev-pod.service`; prod uses `llm-routing-prod-pod.service`. Use the matching `systemctl --user status <namespace>-pod.service --no-pager` and `journalctl --user -u <namespace>-router.service --no-pager` for lifecycle diagnostics.
- Before rendering, the script writes the merged `.env` plus optional `.env.dev` overlay to `${DATA_ROOT}/effective.env` (mode `600`). Router and LiteLLM mount this generated file as `/config/.env`; the source `.env` remains unchanged.
- `LITELLM_SALT_KEY` (LiteLLM's at-rest encryption key) and, for one migration boot, `LITELLM_MIGRATE_FROM_MASTER_KEY` are not in `effective.env`: `scripts/litellm_secrets.py` writes them from `.env` into the Podman secrets `<namespace>-litellm-salt-key` / `<namespace>-litellm-migrate-from` (value on stdin) before anything changes, and the LiteLLM unit passes them with `Secret=`. A new database gets a generated salt key. Contract, refusal rules and the two-boot key change: [docs/litellm-salt-key.md](../docs/litellm-salt-key.md).

### `scripts/litellm_secrets.py`
Called by `start-stack.sh` only: `apply` (before the pre-deploy backup and the teardown) refuses a salt-key state that would leave LiteLLM unable to read what it stored, then writes the secret of the variable that is set; `prune` (after rendering) removes the migrate-from secret once its variable is unset. It prints names, never a value. Tests: `tests/test_litellm_secrets.py` (unit, and the real CLI through both migration boots against stub `podman`/`systemctl`/`journalctl`), `tests/test_salt_key_wiring.py` (template, renderer, call order, salt key of a new database).

### `scripts/upgrade-prod.sh`
Release-driven prod upgrade: `scripts/upgrade-prod.sh [--dry-run] [<tag>]` clones the release tag, syncs the runtime files into `~/prod/LLM-Routing` and redeploys with `start-stack.sh --pull`.
- Optional host units listed in `HOST_UNITS` (currently empty since `agy-daemon.service` was retired in `v0.1.106`) are restarted only when their synced script or unit file changes, with SHA-256 digests tracked in `~/prod/LLM-Routing/.host-units.sha256` advancing only after the unit settles active. Details: [README §5.4](../README.md#4-upgrading-production-scriptsupgrade-prodsh).
- Tests: `tests/test_upgrade_prod_host_units.py` runs the script in a temporary `PROD_DIR` against recording stubs (git, systemctl, mktemp, the release's `start-stack.sh`) and verifies retired `agy-daemon.service` stays absent.

### `scripts/backup.sh`
Automated database backup script that runs before every stack deployment. Uses `pg_isready` to safely wait for database connections and manages timestamped backups under `backups/`.
- Owner-only whatever the caller's umask: the config tarball holds `.env` and the dumps hold the LiteLLM and Langfuse databases. The script runs under `umask 077`, sets `backups/` to `0700` and every `*.dump` / `*.tar.gz` it writes (or finds there from older runs) to `0600`.
- Tests: `tests/test_backup_script.py` runs the script under `umask 022` in a temporary tree against a stub `podman`.

---

## 2. Routing & Cooldown Verification Scripts

These scripts are located in `scripts/verification/` and are used to assert that the router-side Ollama cooldowns and prompt-classification gating function correctly:

### `scripts/verification/verify_ollama_routing.py`
Sends sample prompts of varying complexity to `llm-routing-auto-ollama` and `llm-routing-ollama` to verify correct gating and routing.

> [!NOTE]
> Routing `agent-reasoning-core` to the Pro tier (`ollama-deepseek-v4-pro`) is an intentional design choice rather than routing it to the Flash tier. This ensures that reasoning-tier queries receive the highest accuracy and reasoning capabilities available in the Pro model group.

- **Expected Routing (`llm-routing-auto-ollama`)**:
  - Simple $\rightarrow$ `agent-simple-core`
  - Complex $\rightarrow$ `ollama-deepseek-v4-flash`
  - Reasoning $\rightarrow$ `ollama-deepseek-v4-pro` (Intentional design choice)
- **Expected Routing (`llm-routing-ollama`)**:
  - Simple/Complex $\rightarrow$ `ollama-deepseek-v4-flash`
  - Reasoning/Advanced $\rightarrow$ `ollama-deepseek-v4-pro` (Intentional design choice)

### `scripts/verification/verify_ollama_cooldown.py`
Simulates fallback cascades to verify that failed Ollama requests activate the router-side cooldown (configured by the OLLAMA_COOLDOWN_SECONDS environment variable) and correctly bypass LiteLLM to prevent crash loops.

### `scripts/verification/verify_direct_ollama_cooldown.py`
Asserts that direct requests to `llm-routing-ollama` immediately trigger the cooldown response without hammering downstream endpoints.

### `scripts/efficiency_scorecard.py`
Queries the Langfuse v2 observations API (`LANGFUSE_READ_*` Viewer credentials via `scripts/langfuse_read_auth.py`) over a configurable window (`--hours`, `--session`, `--json`) to report per-model/session cache-hit rate, uncached prompt tokens, total cost, and latency. Tests: `tests/test_efficiency_scorecard.py`.

### `scripts/verification/verify_canonical_endpoints.py`
Live-stack E2E smoke test for prod or dev (`--dev`), validating canonical routing endpoints, Switchyard routes, LAN-only guards, and Langfuse ingestion visibility.

### `scripts/verification/mock_rate_limit_server.py`
A simple HTTP server that returns `429 Rate Limit Exceeded` to simulate rate limits when testing cooldowns.
- **Usage**: `python3 scripts/verification/mock_rate_limit_server.py` (Runs on `127.0.0.1:9999`)

---

## 3. Classifier & Dataset Maintenance (`scripts/`)

These tools are used to benchmark the prompt classifier and extract datasets from Langfuse traces:

- **`benchmark_classifier.py`**: Benchmarks latency and precision metrics of the Ryzen PRO APU-offloaded classifier.
- **`chat_helpers.py`**: Shared defensive chat completion response parser (`parse_chat_response`) used by classifier scripts, verification scripts, and canonical endpoint checks. Safely extracts content and reasoning_content with full isinstance guards.
- **`classify_direct.py`**: Takes a string prompt argument and prints the classification decision directly.
- **`extract_prompts.py` / `extract_complex.py` / `extract_gapfill.py`**: Mines prompt datasets from Langfuse PG/ClickHouse database traces for fine-tuning.
- **`langfuse_read_auth.py`**: The Langfuse pair of the tools that read traces (the three extract scripts and `verification/verify_canonical_endpoints.py`): `LANGFUSE_READ_PUBLIC_KEY` / `LANGFUSE_READ_SECRET_KEY` from `.env` when both are set, else `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY`. The stack's own prod key is write-only (Langfuse 403 `traces:read`), so these tools need the read pair there; it is never copied into `effective.env`. Tests: `tests/test_langfuse_read_auth.py`.
- **`reclassify_all.py`**: Re-evaluates prompt classifications against updated models.
- **`retry_errors.py`**: Retries failed queries.

---

## 4. Integration & Contract Test Suite

The test suite lives under `tests/` and `router/tests/`. Key suites include:

### Circuit Breaker & Cooldown Tests
- **`tests/test_circuit_breaker.py`**: Unit/integration tests for the exponential cooldown breaker (`router/circuit_breaker.py`).
- **`scripts/verification/verify_breaker.py`**: Sanity verification check for the circuit breaker.

### Classifier, Switchyard & Sticky QFN Tests
- **`tests/test_classifier_accuracy.py`**: Accuracy evaluation suite covering 25 system prompts.
- **`router/tests/test_switchyard_engine.py`**: Unit tests for Switchyard `v0.4.0` routes (`route/stage-coding`, `route/plan-execute`, `route/auto`, `route/free-overflow`), `POST /v1/decisions`, and fail-closed `X-Lan-Only` / `metadata.lan_only` enforcement.
- **`tests/test_sticky_qfn.py`**: Validates Sticky QFN Valkey session pinning, overflow to `gx10-llm`, failover cooldowns, and `/v1/responses` coverage.
- **`tests/test_agy_fallback_policy.py`**: Enforces zero cloud fallback on `local-llm*` / `x570-llm*` / `gx10-llm*`, absence of retired `agy*` routes, and absence of static `x570-llm` inside `agent-*-core` cascades.
- **`router/tests/test_routing_behavior.py`**: Validates classifier truncation, Switchyard headers, and routing fallback behavior.
- **`scripts/verification/verify_reasoning_tiers.py`**: Sends prompts across all 5 triage tiers and validates routing to the expected model.

### Performance & Monitoring Tests
- **`tests/test_stream_latency.py`**: Measures Time-To-First-Token (TTFT) and token generation speed.
- **`tests/test_efficiency_scorecard.py`**: Unit tests for the Langfuse v2 observations efficiency scorecard CLI.

### Quota Observation Utilities
- **`scripts/test_quota_reset.sh`**: Simulates/triggers quota reset conditions.
- **`scripts/watch_quota.sh`**: Watch/polling script for observing quota status.
