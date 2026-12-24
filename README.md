# Unified LLM Triage & Observability Gateway Stack

This repository contains the production-grade, rootless local deployment configurations, automated scripts, and comprehensive telemetry systems for the **LLM-Routing Gateway** on Fedora 44 (`v0.1.128`, commit `66ccd67`, `1,067` tests @ `100%` branch coverage).

The gateway exposes a unified OpenAI-compatible endpoint (`/v1/chat/completions`, `/v1/responses`, `/v1/decisions`, `/v1/models`, `/v1/memory`, `/v1/audio`) combining **NVIDIA NeMo Switchyard `v0.5.0`** 3-tier policy routing (`google/gemini-decision-2` ZDR via OpenRouter Decisions with automatic local `h2o-lightning-4b` fallback, `tool_semantics.new` read-only MCP noise suppression, monotonic tier-rank ratchet, `route/plan-execute` one-shot step-down latch, toggleable Option 2B cache-aware guard — live prod `SWITCHYARD_CACHE_AWARE_MAX_PENALTY=5.0`, code default `0.0` — and Option 7A `X-Lan-Only` privacy isolation via `route/lan-auto`), **Sticky QFN** LAN slot pinning (`x570-llm` + `gx10-llm`, `1M` / `1,048,576` context, `LOCAL_LLM_PRIMARY_MAX_SLOTS=4` spillover across `8+8=16` physical slots with dynamic `effective_max_slots(host)`), Valkey response & session-pin caching, sandboxed non-confidential free cloud overflow (`free-cloud-auto` via FreeLLMAPI), resilient cloud-to-local OpenRouter fallbacks, a live **Control Center** `/dashboard`, and full OpenTelemetry / Langfuse SDK `v5.3.0` observability with exact OpenRouter cost backfill and daily Raven-1 trajectory scoring.

---

## OpenRouter metadata refresh

Stable client aliases can change their underlying model without a LiteLLM fork. The router reconciles OpenRouter database deployment metadata at startup and through periodic or authenticated manual scans, preserving deliberate overrides. See [OpenRouter model metadata refresh](docs/openrouter-model-metadata.md) for ownership, pricing, refresh bounds, admin commands and stock-LiteLLM limitations.

## LiteLLM salt key

LiteLLM encrypts what it stores in its database with `LITELLM_SALT_KEY` (from `.env`), which reaches the LiteLLM container only as the Podman secret `<namespace>-litellm-salt-key`. `start-stack.sh` refuses, before touching the running stack, any state that would leave LiteLLM unable to read its stored values, and changes the key only through LiteLLM's two-boot migration. See [LiteLLM salt key](docs/litellm-salt-key.md).

---

## 1. System Architecture

The gateway runs as a rootless Podman pod (`prod-router-pod`, with an on-demand `dev-router-pod` counterpart) using **Host Networking** (`hostNetwork: true`, all listeners explicitly bound to `127.0.0.1`/`::1`, `DNS=none` + `/etc/resolv.conf:ro`) behind rootless HAProxy (`https://llm-routing.vendeuvre.lan` on LAN; API-only `https://llm.pavese.fr/v1/*` on WAN). This avoids bridge overhead for intra-pod calls and matches native loopback/LAN backends: `x570-llm` stock `llama.cpp` (`:8087`, `1M` / `1,048,576` ctx, dual-GPU `tensor-split=43,57` + GPU-0 `G3` `1M` `q4_0/q4_0` fallback), GX10 `Basalt v0.10.0` (`:8080`, `1M` ctx), standalone CPU-only Quadlet `production-llama-embed` (`:8083`, `embeddinggemma-2` Q8_0, `0 MiB` VRAM), `llama-routing-classifier` (`:8086`, CPU `h2o-lightning-4b`), `parakeet-server --no-gpu -t 12` (`:8084`, `0 MiB` VRAM), `production-freellmapi` (`:3015`), and `Hindsight` (`:8888`).

> **Retirement notes**: `agy-*` HTTP proxy routes & `host_agy_daemon.py` (`v0.1.106`), `ollama-*` & `openrouter-gpt-5.6-luna*` (`v0.1.108`), legacy `agent-*-core` / `llm-routing-auto-free` / `openrouter-pareto-code` / `openrouter-deepseek-flash-latest` (`v0.1.117`), and the legacy GPU `llama-router` (`:8083`, `Qwen3.8-27B` — replaced by standalone CPU-only Quadlet `production-llama-embed`) were retired; deprecated LiteLLM aliases are auto-pruned via `DEPRECATED_MODEL_NAMES`.

### High-Level Topology

```mermaid
graph TD
    Client["Agent / Client (Hermes, Pi, Home Assistant, DIVORCE-IA, sec-digest)"] -->|":5000 (HTTPS via HAProxy)"| Router["FastAPI Triage Router (router/main.py)"]

    subgraph RouterLayer ["FastAPI Router Context (:5000)"]
        Router -->|"route/* (Switchyard v0.5.0)"| Switchyard["SwitchyardEngine (router/switchyard_engine.py)"]
        Switchyard -->|"X-Lan-Only / metadata.lan_only"| LanGuard["Option 7A route/lan-auto (local-llm-x570 -> local-llm-gx10; lan_privacy_guard error fallback)"]
        Switchyard -->|"route/auto & POST /v1/decisions"| Decider["OpenRouter Decisions ZDR (google/gemini-decision-2) + :8086 h2o-lightning-4b fallback"]
        Router -->|"local-llm* / local-llm-hass"| StickyQFN["StickyQfnRouter (router/sticky_qfn.py, spillover <=4)"]
        Router -->|"/dashboard & /api/dashboard-stats"| Dashboard["Control Center Telemetry (router/dashboard_telemetry.py)"]
    end

    Router -->|"Master Key Proxy"| LiteLLM["LiteLLM Gateway (:4000)"]
    StickyQFN -->|"Valkey Pin Keys, Spillover & Cutoff"| Valkey[("Valkey Cache (:6379)")]

    subgraph LiteLLMContext ["LiteLLM Gateway & Backends"]
        LiteLLM -->|"Exact Response Cache"| Valkey
        LiteLLM -->|"local-embed (:8083)"| Embed["production-llama-embed (:8083) CPU embeddinggemma-2 Q8_0 (0 MiB VRAM)"]
        LiteLLM -->|"local-stt (:8084/v1)"| STT["parakeet-server --no-gpu -t 12 (:8084) parakeet-tdt (0 MiB VRAM)"]
        LiteLLM -->|"LAN-Only Pool / HASS (Zero Cloud Leak)"| X570["x570-llm (:8087) llama-server Muse Glimmer 1.5 (8 slots, 1M ctx, dual-GPU 43/57 + G3 1M q4_0/q4_0)"]
        LiteLLM -->|"LAN-Only Pool / VL"| GX10["gx10-llm (192.168.0.31:8080) Basalt v0.10.0 Mistral 5 Nano (8-slot kv-pool, 1M ctx)"]
        LiteLLM -->|"Non-Confidential Free Overflow"| FreeLLM["free-cloud-auto (:3015) FreeLLMAPI Quadlet -> local-llm"]
        LiteLLM -->|"Allowlisted Paid Cloud (fallback -> local-llm)"| OpenRouter["OpenRouter API (openrouter-auto-code -> openrouter-auto -> local-llm; openrouter-muse-ember -> local-llm)"]
    end

    subgraph Observability ["Observability Backend (Langfuse v4 + OTEL)"]
        Router -->|"Langfuse SDK v5.3.0 + /api/v1/generation backfill"| Langfuse["Langfuse Web/Worker (:3001 / :3030)"]
        LiteLLM -->|"langfuse_otel callback (W3C traceparent)"| Langfuse
        Langfuse -->|"Metadata"| Postgres[("PostgreSQL + pgvector (:5432)")]
        Langfuse -->|"Traces"| ClickHouse[("ClickHouse (:8123 / :9000)")]
        Langfuse -->|"Events"| Minio[("MinIO S3 (:9002 / :9001)")]
        Langfuse -->|"Queues"| ValkeyLF[("Valkey-LF (:6380)")]
    end

    style Client fill:#ececff,stroke:#9393c9,stroke-width:2px
    style Router fill:#f9f9f9,stroke:#333,stroke-width:2px
    style Switchyard fill:#e0f2fe,stroke:#0284c7,stroke-width:2px
    style LanGuard fill:#dcfce7,stroke:#15803d,stroke-width:2px
    style StickyQFN fill:#fef3c7,stroke:#d97706,stroke-width:2px
    style Dashboard fill:#ede9fe,stroke:#7c3aed,stroke-width:2px
    style LiteLLM fill:#f2f9f2,stroke:#85c285,stroke-width:2px
    style X570 fill:#dcfce7,stroke:#15803d,stroke-width:2px
    style GX10 fill:#dcfce7,stroke:#15803d,stroke-width:2px
    style FreeLLM fill:#fff7ed,stroke:#ea580c,stroke-width:2px
    style Langfuse fill:#fbf2fa,stroke:#d5a6bd,stroke-width:2px
```

> **Version Pin**: LiteLLM Gateway (`1.114.0`), ClickHouse (`26.11.19.9-distroless`), PostgreSQL (`pgvector:1.0.0-pg18`), Valkey (`9.2.2`), Langfuse (`4.101.0` in `pod.yaml`; live prod `v0.1.128` runs `4.100.0`), and MinIO image tags are explicitly pinned in `pod.yaml` and rendered into Quadlets by `start-stack.sh`.

---

## 1b. Container Health Checks & Auto-Restart

All 9 core containers are configured with health checks in the Quadlet templates under [`quadlets/`](https://github.com/sheepdestroyer/LLM-Routing/tree/main/quadlets). [`pod.yaml`](https://github.com/sheepdestroyer/LLM-Routing/blob/main/pod.yaml) is kept in lockstep as the image-tag manifest of record. Quadlet `HealthOnFailure=kill` together with systemd `Restart=always` (plus `StartLimitIntervalSec=0` and `RestartSec=5s` on `langfuse-web` to wait cleanly for PostgreSQL boot/recovery, and `RunInit=true` on stateful engines) enables reliable automatic recovery.

| Container | Liveness Probe | Readiness Probe |
|:---|---:|---:|
| **valkey-cache** | `valkey-cli -p <port> ping` every 10s | Same, every 5s |
| **litellm-gateway** | Python `urllib` GET `/health/liveness` (port 4000, 3s timeout) every 15s | Python `urllib` GET `/health/readiness` (port 4000) every 10s |
| **llm-triage-router** | Python `urllib` GET `/metrics` (port 5000, 3s timeout) every 15s | Same, every 10s |
| **postgres-db** | `pg_isready -q -h 127.0.0.1 -U postgres -p <port>` every 20s | Same, every 20s |
| **clickhouse-db** | `clickhouse-client --host 127.0.0.1 --port <tcp> --user clickhouse --password <pw> --query "SELECT 1"` every 15s | Same, every 10s |
| **valkey-lf** | `valkey-cli -p <port> -a <auth> ping` every 10s | Same, every 5s |
| **langfuse-web** | `wget` GET `/api/public/health` (port 3001) every 15s | Same, every 10s |
| **langfuse-worker** | `wget` GET `/api/health` (port 3030) every 15s | — |
| **minio-s3** | `curl -sf http://127.0.0.1:<port>/minio/health/live` every 15s | `/minio/health/ready` every 10s |

---

## 2. Request Lifecycle & Telemetry Flow

```mermaid
sequenceDiagram
    autonumber
    actor Client as "Agent / Client"
    participant Router as "Triage Router (:5000)"
    participant Switchyard as "Switchyard v0.5.0 / StickyQFN"
    participant Decider as "OpenRouter Decisions ZDR / :8086 Fallback"
    participant Proxy as "LiteLLM (:4000)"
    participant LAN as "x570-llm (:8087, 1M) / gx10-llm (:8080, 1M)"
    participant Cloud as "OpenRouter / FreeLLMAPI"

    Client->>Router: POST /v1/chat/completions or /v1/responses
    Router->>Router: Auth virtual key + ACL + key alias + session_id (x-session-id / metadata.session_id)

    alt Model = route/* (or omitted on /v1/chat/completions -> route/auto)
        Router->>Switchyard: decide(route, body, headers, session_id)
        alt X-Lan-Only: true or metadata.lan_only
            Switchyard-->>Router: Option 7A route/lan-auto -> local-llm-x570 / local-llm-gx10 (lan_stage_router | lan_session_ratchet; X-Switchyard-Lan-Only: true; lan_privacy_guard only on error fallback)
        else route/auto (composite, cutoff=0.75 dynamic via Valkey)
            Switchyard->>Decider: OpenRouter Decisions (google/gemini-decision-2 ZDR, 2s timeout) -> :8086 /v1/systemone fallback
            Decider-->>Switchyard: choice + calibrated capable probability
            Switchyard-->>Router: local-llm or openrouter-auto (ratchet-locked per session; Option 2B cache guard; X-Switchyard-*)
        else route/plan-execute (3-tier pool + tool_semantics.new + one-shot step-down latch)
            Switchyard-->>Router: openrouter-auto-code -> plan_execute_step_down / plan_execute_latch / plan_execute_re_escalate
        else route/stage-coding | route/free-overflow
            Switchyard-->>Router: stage_router target (local-llm / openrouter-auto / openrouter-auto-code / free-cloud-auto; ratchet-locked on escalation)
        end
    else Direct model (local-llm*, x570-llm*, gx10-llm*, free-cloud-auto, openrouter-*)
        Note over Router: Skip Switchyard, route directly
    end

    alt Target = local-llm* or local-llm-hass
        Router->>Switchyard: StickyQfnRouter reserve_chat_route (spillover <=4, dynamic effective_max_slots) / select_hass_route
        Router->>Proxy: POST with x570-llm or gx10-llm (X-LLM-Backend header)
        Proxy->>LAN: Execute strictly on LAN (zero cloud fallback)
        LAN-->>Proxy: Completion + prompt_tokens_details.cached_tokens
    else Cloud target (openrouter-*, free-cloud-auto)
        Router->>Proxy: POST with allowlisted cloud model + usage.include=true
        Proxy->>Cloud: Execute (openrouter-auto-code -> openrouter-auto -> local-llm; openrouter-auto/muse-ember & free-cloud-auto -> local-llm)
        Cloud-->>Proxy: Completion + OpenRouter gen-... ID
    end

    Proxy-->>Router: Response (OTEL span linked via W3C traceparent)
    Router-->>Client: Response + X-Session-ID + X-Switchyard-* / X-LLM-Backend
    Router--)Cloud: Async GET /api/v1/generation?id=gen-... (5s/10s/15s/20s retry) -> Langfuse cost score + Control Center activity backfill
```

### Routing Modes (`24` Router Models / `20` LiteLLM Deployments)

| Model | Behavior | Context Length |
|-------|----------|----------------|
| `local-llm` | **Pooled LAN chat (strictly LAN-only)**: `StickyQfnRouter` pins sessions to `x570-llm` (`:8087`, `8` physical slots) up to **`LOCAL_LLM_PRIMARY_MAX_SLOTS=4`** spillover (empirically promoted via 25-cell sweep; runtime-tunable via `GET/POST /api/dashboard/local-pool/spillover`) — or `gx10-llm` when virtual-key `metadata.local_llm_primary == "gx10"` — overflowing concurrent requests to the peer host (`LOCAL_LLM_GX10_MAX_SLOTS=8`, `8+8=16` physical slots) with dynamic `effective_max_slots(host) = min(configured, live_slots)`. Zero cloud fallback. | 1,048,576 (`1M` in / `262,144` max out) |
| `local-llm-x570` | **Pooled LAN chat — x570 primary (strictly LAN-only)**: prefers `x570-llm` (`8` physical slots, spillover threshold `4`, Muse Glimmer 1.5 `temp=1.0, top_p=0.95, top_k=64`) first, overflowing/failing over only to `gx10-llm`. Zero cloud fallback. | 1,048,576 (`1M` in / `262,144` max out) |
| `local-llm-gx10` | **Pooled LAN chat — GX10 primary (strictly LAN-only)**: prefers `gx10-llm` (`8` slots, Mistral 5 Nano `temp=1.0, top_p=1.0, min_p=0.005, top_k=0`) first, overflowing/failing over only to `x570-llm`. Zero cloud fallback. | 1,048,576 (`1M` in / `262,144` max out) |
| `local-llm-vl` | **Pooled LAN vision/OCR (strictly LAN-only)**: `gx10-llm` primary (`reasoning_effort: low`, 500 s timeout, 0 timeout retries) -> `x570-llm-vl` fallback only (`reasoning_effort: low`). | 1,048,576 (`1M` in / `262,144` max out) |
| `local-llm-hass` | **Pooled LAN Home Assistant Assist (strictly LAN-only)**: `x570-llm-hass` primary -> `gx10-llm-hass` failover (`reasoning_effort: low`). Works on `/v1/responses` and `/v1/chat/completions`. | 1,048,576 (`1M` in / `262,144` max out) |
| `x570-llm` / `-vl` / `-hass` | **Direct single-host x570 `llama-server` (`:8087`, Muse Glimmer 1.5, dual-GPU `tensor-split=43,57` + GPU-0 `G3` `1M` `q4_0/q4_0` fallback)**, no cross-host fallback. | 1,048,576 (`1M` in / `262,144` max out) |
| `gx10-llm` / `-vl` / `-hass` | **Direct single-host GX10 `Basalt v0.10.0` (`192.168.0.31:8080`, Mistral 5 Nano)**, no cross-host fallback. | 1,048,576 (`1M` in / `262,144` max out) |
| `route/auto` | **Switchyard `composite` + 3-tier pool (`[0.00, 0.70, 1.00]`, omitted-model default on `/v1/chat/completions`)**: evaluates Turn 0 via `DECISION_BACKEND=openrouter_decisions` (`google/gemini-decision-2` ZDR, `2.0 s` timeout, automatic `:8086` local fallback, `fail_open=true`) against dynamic cutoff `SWITCHYARD_AUTO_BASE_THRESHOLD=0.75` (tunable via `/dashboard` slider & `/api/dashboard/switchyard` / `/admin/switchyard-config`) feeding `local-llm` (Tier 0) or `openrouter-auto` (Tier 1, `meta/muse-ember-1.1`), with Stage tool-signal escalation to `openrouter-auto-code` (Tier 2, `openai/gpt-6.2-sol`), `tool_semantics.new` read-only MCP noise suppression, Valkey-backed **monotonic tier-rank ratchet** (`session_ratchet`, 1h sliding TTL), toggleable **Option 2B cache-aware guard** (live prod `SWITCHYARD_CACHE_AWARE_MAX_PENALTY=5.0`, code default `0.0`), and Option 7A AAII-gap gate (`X570_LLM_AAII_SCORE=31.0`, `GX10_LLM_AAII_SCORE=33.0`, `SWITCHYARD_LOCAL_TIER_MIN_AAII_GAP=5.0`, `four_tier_active=False`). `X-Lan-Only: true` invokes Option 7A `route/lan-auto`. | 1,048,576 (`1M` in / `262,144` max out) |
| `route/stage-coding` | **Switchyard `stage_router` + 3-tier pool (`[0.00, 0.70, 1.00]`, efficient-first)**: starts on `local-llm` (Tier 0), keeps read-only `tool_semantics.new` MCP calls local, escalates to `openrouter-auto` (Tier 1) on exploration/soft errors and `openrouter-auto-code` (Tier 2) on hard overrides, latched via monotonic session ratchet. `X-Lan-Only: true` invokes Option 7A `route/lan-auto`. | 1,048,576 (`1M` in / `262,144` max out) |
| `route/plan-execute` | **Switchyard `stage_router` + 3-tier pool (`[0.00, 0.70, 1.00]`, capable-first) + `tool_semantics.new` + one-shot step-down latch**: starts on `openrouter-auto-code` (Tier 2), steps down once to `openrouter-auto`/`local-llm` on clean execution (`plan_execute_step_down`), latches there (`plan_execute_latch`), and re-escalates only on hard overrides/failures (`plan_execute_re_escalate`) — ready for post-Ultra January. `X-Lan-Only: true` invokes Option 7A `route/lan-auto`. | 1,048,576 (`1M` in / `262,144` max out) |
| `route/free-overflow` | **Switchyard `stage_router` (non-confidential overflow)**: `local-llm` primary -> `free-cloud-auto` (FreeLLMAPI). `X-Lan-Only: true` invokes Option 7A `route/lan-auto`. | 1,048,576 (`1M` in / `262,144` max out) |
| `free-cloud-auto` | **Direct FreeLLMAPI non-confidential overflow** (`http://127.0.0.1:3015/v1`), falls back strictly to `local-llm` (never paid OpenRouter). | 131,072 |
| `openrouter-auto` / `openrouter-auto-code` | **Allowlisted OpenRouter auto routers with resilient cloud→local fallback**: `openrouter-auto` (`route/auto` Tier 1 target) dynamically pins `OPENROUTER_AUTO_ALLOWED_MODELS[0]` (`meta/muse-ember-1.1`, `cost_tier=low`, fallback `-> local-llm`); `openrouter-auto-code` (`route/stage-coding` / `route/plan-execute` Tier 2 target) exposes the full `OPENROUTER_AUTO_ALLOWED_MODELS` Pareto frontier (`meta/muse-ember-1.1,openai/gpt-6.2-sol`, fallback `-> openrouter-auto -> local-llm`), synced daily against live Artificial Analysis V2 scores under workspace spend guardrail. | 2M |
| `openrouter-gpt-6.2-sol` / `openrouter-muse-ember` / `litellm-divorce-ia` | **Direct OpenRouter cloud models** (`openrouter-muse-ember` falls back `-> local-llm`) with async `/api/v1/generation` exact cost & served-model telemetry backfill. | up to 2M |
| `local-classifier` / `local-embed` / `local-stt` | **Local CPU utility endpoints (`0 MiB` VRAM)**: CPU `h2o-lightning-4b` native `/v1/systemone` classifier (`:8086`), standalone CPU-only Quadlet `production-llama-embed` (`embeddinggemma-2` Q8_0, `:8083`, `0 MiB` VRAM), `parakeet-server --no-gpu -t 12` (`parakeet-tdt` STT, `:8084/v1`, `0 MiB` VRAM). | 8K–32K |

---

## 3. Directory Layout

```
/path/to/LLM-Routing/
├── .env                         # Runtime secrets & host URLs (chmod 600, git-ignored)
├── .env.dev                     # Dev overlay (dev-router-pod, +10 ports, llm-routing-dev namespace)
├── quadlets/                    # Systemd Quadlet templates (rendered by start-stack.sh)
├── pod.yaml                     # Image-tag manifest of record (updated by Dependabot)
├── start-stack.sh               # Unified Quadlet render, backup, health-check & deploy script
├── litellm/
│   ├── config.yaml              # LiteLLM fallback chains, LAN-only groups, Valkey cache & langfuse_otel
│   └── entrypoint.py            # LiteLLM startup wrapper
├── router/
│   ├── Dockerfile               # Python 3.15-slim FastAPI image (incl. nemo-switchyard>=0.5.0,<0.6)
│   ├── config.yaml              # Router backend targets & defaults
│   ├── main.py                  # FastAPI Gateway, /v1/decisions, StickyQFN, Langfuse v5, Control Center
│   ├── dashboard_telemetry.py   # Live Control Center collectors (Switchyard, pool, DB usage, spend, quota, 11-service probes)
│   ├── switchyard_engine.py     # NVIDIA NeMo Switchyard v0.5.0 3-tier pool, plan-execute latch, Option 7A LAN, ratchet & Option 2B cache guard
│   ├── sticky_qfn.py            # Sticky x570/GX10 slot router (spillover <=4, dynamic effective_max_slots) for chat & /v1/responses
│   ├── model_sync.py            # Postgres model sync & deprecated alias pruning (DEPRECATED_MODEL_NAMES)
│   ├── model_metadata.py        # OpenRouter metadata reconciliation
│   ├── circuit_breaker.py       # Exponential cooldown breaker
│   ├── memory_mcp.py            # MCP bridge server for /v1/memory
│   ├── templates/               # Control Center dashboard.html + 5 live partials
│   └── tests/                   # Router unit & headless Playwright dashboard tests (100% branch cov)
├── scripts/
│   ├── backup.sh                # PostgreSQL + config backup with pg_isready retry (14-day retention)
│   ├── efficiency_scorecard.py  # Langfuse v2 observations efficiency/cache/cost/reasoning scorecard CLI
│   ├── eval_switchyard_decisions.py     # Offline/live Switchyard decision backend evaluator
│   ├── sync_openrouter_pareto_allowlist.py # Daily Artificial Analysis V2 Pareto allowlist & spend guardrail sync
│   ├── score_trajectories_raven.py      # Daily Raven-1 Langfuse + Hindsight trace scorer & digest emailer
│   ├── langfuse_read_auth.py    # Viewer-key auth helper for host-side trace tools
│   ├── litellm_secrets.py       # Podman secret lifecycle for LITELLM_SALT_KEY
│   ├── upgrade-prod.sh          # Release-driven prod sync & redeploy
│   └── verification/            # Live-stack E2E & circuit-breaker verification scripts
└── tests/                       # Contract, Quadlet, fallback-policy, & Playwright E2E test suite
```

---

## 4. Multi-Tier Gateway Configurations

### A. Custom Triage Router (`router/main.py`)
Exposes the entry endpoint (`http://127.0.0.1:5000/v1`, HTTPS `https://llm-routing.vendeuvre.lan/v1`) and handles:
- **Switchyard `v0.5.0` Policy Engine (`router/switchyard_engine.py`)**: Drives `route/auto`, `route/stage-coding`, `route/plan-execute`, and `route/free-overflow`, plus authenticated `POST /v1/decisions`. All three multi-tier routes (`route/auto`, `route/stage-coding`, `route/plan-execute`) share the 3-tier pool (`["efficient", "auto_capable", "capable"]`, `positions = [0.00, 0.70, 1.00]`) and `tool_semantics.new` for read-only MCP/investigation tools.
  - `route/auto` defaults to `SWITCHYARD_AUTO_BASE_THRESHOLD=0.75` and code default `SWITCHYARD_CACHE_AWARE_MAX_PENALTY=0.0` (live prod runs **`SWITCHYARD_CACHE_AWARE_MAX_PENALTY=5.0`**; both tunable live via `GET/POST /api/dashboard/switchyard` and `/admin/switchyard-config`, persisted in Valkey). An env-driven **Option 7A AAII-gap gate** (`X570_LLM_AAII_SCORE=31.0`, `GX10_LLM_AAII_SCORE=33.0`, `SWITCHYARD_LOCAL_TIER_MIN_AAII_GAP=5.0`) keeps `four_tier_active=False` while the local host scores stay within 5 AAII points (activating a 4th local tier automatically if a future local swap opens a >=5-point gap).
  - `route/plan-execute` adds a **one-shot step-down latch** (ready for post-Ultra January): starts at Tier 2 (`openrouter-auto-code`), steps down once on clean execution (`plan_execute_step_down`), latches at the lower tier (`plan_execute_latch`), and re-escalates only on hard failures/overrides (`plan_execute_re_escalate`).
  - A **monotonic tier-rank session ratchet** (`router:switchyard_ratchet:*`, `SWITCHYARD_RATCHET_TTL_SECONDS=3600`) prevents downgrades on `route/auto` / `route/stage-coding`, allows Stage upgrades from Tier 1 -> Tier 2 (gated by the Option 2B cache-aware guard on soft escalations via `router:switchyard_usage:*`, bypassed on hard overrides), and short-circuits once at max tier.
- **Option 7A Fail-Closed LAN Privacy Isolation (`route/lan-auto`)**: Any `route/*` call carrying `X-Lan-Only: true` (or `1`/`yes`) or `metadata.lan_only: true` bypasses all cloud deciders and cloud targets and executes internal 2-tier LAN routing via `route/lan-auto` (`local-llm-x570 → local-llm-gx10` with per-session LAN ratchet, returning `X-Switchyard-Algorithm: lan_stage_router` or `lan_session_ratchet` and `X-Switchyard-Lan-Only: true`; `lan_privacy_guard` is reserved strictly as the fail-closed error fallback).
- **Sticky QFN Router (`router/sticky_qfn.py`)**: Active on both `/v1/chat/completions` and `/v1/responses`. Pins `local-llm` sessions to `x570-llm` by default (overridable via `metadata.local_llm_primary: "gx10"` or explicit `local-llm-x570` / `local-llm-gx10` pools) via Valkey (`qfn:pin:{pool}:{tenant}:{session}`). Live production uses **`LOCAL_LLM_PRIMARY_MAX_SLOTS=4`** spillover (empirically promoted via 25-cell sweep; runtime-tunable via `GET/POST /api/dashboard/local-pool/spillover`, persisted in Valkey `router:local_pool_primary_max_slots`) and `LOCAL_LLM_GX10_MAX_SLOTS=8` (`8+8=16` physical slots), clamped dynamically by `effective_max_slots(host) = min(configured, live_slots)` so RomM GPU leases or single-GPU fallbacks automatically spill to the peer host, with `60 s` transient-failure cooldown.
- **Context Pre-Screen (`ROUTER_CONTEXT_LIMITS`)**: Enforces `1,048,576` (`1M` input / `262,144` max output) across all 11 local deployments, rejects prompts exceeding downstream context limits with HTTP 400, and clamps `/v1/models` advertised limits accordingly.
- **Async OpenRouter Billing Backfill**: Injects `extra_body.usage = {"include": True}`, captures `gen-...` IDs, and asynchronously queries `GET https://openrouter.ai/api/v1/generation?id=<gen_id>` (`5s/10s/15s/20s` 404 retry + `lf.flush()`) to log exact `openrouter_billed_cost_usd` scores (`or-cost-<gen_id>`) and real `openrouter_served_model` to both Langfuse and the Control Center activity table.

### B. LiteLLM Proxy Gateway (`litellm/config.yaml`)
- **`drop_params: true`**, **`store_model_in_db: true`**, and **`callbacks: [langfuse_otel]`** (`LITELLM_OTEL_LANGFUSE_SPAN_SCOPE=llm_only`, W3C `traceparent` propagation).
- **Strict LAN Isolation & Resilient Cloud→Local Fallbacks**:
  - `local-llm*` (`local-llm`, `local-llm-x570`, `local-llm-gx10`, `local-llm-vl`, `local-llm-hass`) and direct per-host models (`x570-llm*`, `gx10-llm*`) have **zero cloud fallback** (`tests/test_agy_fallback_policy.py` enforces this in CI).
  - `free-cloud-auto` (`FreeLLMAPI` `:3015`) falls back strictly to `local-llm` — never paid OpenRouter.
  - Paid OpenRouter deployments are constrained to `OPENROUTER_AUTO_ALLOWED_MODELS` (`meta/muse-ember-1.1,openai/gpt-6.2-sol`) under workspace guardrail `aba2716e-6d2d-5fc2-abce-a21a21872106` and fail over cleanly to local LAN inference on cloud outage, rate-limit, or budget exhaustion: `openrouter-auto` → `local-llm`, `openrouter-muse-ember` → `local-llm`, and `openrouter-auto-code` → `openrouter-auto` → `local-llm`.

```mermaid
graph TD
    classDef lan fill:#15803d,stroke:#14532d,stroke-width:2px,color:#fff
    classDef free fill:#4F46E5,stroke:#312E81,stroke-width:2px,color:#fff
    classDef cloud fill:#059669,stroke:#064E3B,stroke-width:2px,color:#fff

    subgraph LANOnly ["Strictly LAN-Only Chains (Zero Cloud Path)"]
        LL["local-llm"]:::lan -->|"Sticky overflow (<=4) / failover"| GX["gx10-llm"]:::lan
        LX["local-llm-x570"]:::lan -->|"x570 primary (spillover <=4 of 8 slots) -> gx10 overflow"| GX
        LG["local-llm-gx10"]:::lan -->|"gx10 primary (8 slots) -> x570 overflow"| X["x570-llm"]:::lan
        LV["local-llm-vl"]:::lan -->|"gx10 primary (reasoning_effort: low, 0 timeout retries)"| XV["x570-llm-vl"]:::lan
        LH["local-llm-hass"]:::lan -->|"x570 primary (reasoning_effort: low)"| GH["gx10-llm-hass"]:::lan
    end

    subgraph OverflowAndCloud ["Non-Confidential Overflow & Resilient Cloud->Local Fallbacks"]
        FC["free-cloud-auto (FreeLLMAPI :3015)"]:::free -->|"Free-only fallback"| LL
        OAC["openrouter-auto-code (Pareto Tier 2 frontier)"]:::cloud -->|"Fallback #1"| OA["openrouter-auto (Pareto Tier 1 low-cost)"]:::cloud
        OA -->|"Outage / rate-limit / cap fallback"| LL
        OME["openrouter-muse-ember (Meta Muse Ember 1.1)"]:::cloud -->|"Outage / rate-limit / cap fallback"| LL
    end
```

### C. Valkey Caching & State
- `valkey-cache` (`:6379` prod / `:6389` dev) stores:
  - LiteLLM exact response cache (`ttl: 3600`)
  - Sticky QFN session pins (`qfn:pin:*`) and runtime spillover threshold override (`router:local_pool_primary_max_slots`)
  - Dynamic Switchyard controls: cutoff (`router:switchyard_auto_base_threshold`) and Option 2B cache-aware penalty (`router:switchyard_cache_aware_max_penalty`)
  - Switchyard session state: monotonic / LAN / plan-execute ratchets (`router:switchyard_ratchet:*`) and Option 2B session token-usage baselines (`router:switchyard_usage:*`)
  - Router telemetry, cooldowns, and persistent per-host dispatch origin counters (`router:stats` → `local_pool_usage` per `x570`/`gx10` across `direct`, `pooled`, `overflow`, `failover`, `hass`)
- Standalone CPU-only Quadlet `production-llama-embed` (`local-embed` -> `embeddinggemma-2` Q8_0 on `:8083`, `0 MiB` VRAM) serves gateway clients, DIVORCE-IA RAG, and Hindsight memory (`:8888`) at zero API cost and zero GPU footprint.

---

## 5. Setup & Deployment Instructions

### Production Deployment User
All services run rootless under dedicated non-privileged user `boy` (`/mnt/DATA/boy`, systemd lingering enabled, rootless Podman, SELinux `enforcing`).

### 1. Launching the Stack
```bash
./start-stack.sh                 # Restart existing Quadlet stack
./start-stack.sh --replace       # Re-render Quadlets, daemon-reload, recreate pod
./start-stack.sh --pull          # Pull GHCR release image and redeploy
./start-stack.sh --full-rebuild  # Rebuild router image locally and redeploy (dev only)
./start-stack.sh --stop          # Backup + stop pod and clean ports (used for dev-router-pod)

# Inspect environment-specific generated systemd units
systemctl --user status llm-routing-prod-pod.service --no-pager
systemctl --user status llm-routing-dev-pod.service --no-pager
journalctl --user -u llm-routing-prod-router.service -n 100 --no-pager
```

### 2. Verify Container Status
Check that all **9 application containers** + 1 pod infra container (`10` total) in `prod-router-pod` are up and healthy:
```bash
podman ps --pod --filter pod=prod-router-pod
```
Containers: `valkey-cache`, `litellm-gateway`, `llm-triage-router`, `postgres-db`, `clickhouse-db`, `valkey-lf`, `langfuse-web`, `langfuse-worker`, `minio-s3`, plus `prod-router-pod-infra`.

### 3. Logging Configuration
Set `LOG_LEVEL=info` (or `warning`/`debug`) in `.env` and run `./start-stack.sh --replace`.

### 4. Upgrading Production (`scripts/upgrade-prod.sh`)
Prod runs tagged GitHub releases, never the dev clone:
```bash
~/prod/LLM-Routing/upgrade-prod.sh v0.1.128
```
This clones the release tag, syncs `pod.yaml`, `start-stack.sh`, `quadlets/`, `litellm/`, `router/`, and `scripts/` without touching `.env`, `data/`, or `backups/`, takes a pre-deploy database backup, pulls `ghcr.io/sheepdestroyer/llm-routing:<tag>`, and verifies stack health.

---

## 6. Verification & Testing

```bash
# Test Switchyard Option 7A route/lan-auto (expect X-Switchyard-Lan-Only: true and
# X-Switchyard-Algorithm: lan_stage_router or lan_session_ratchet; lan_privacy_guard only on error fallback)
curl -s -D - http://127.0.0.1:5000/v1/chat/completions \
  -H "Authorization: Bearer ${ROUTER_API_KEY}" \
  -H "Content-Type: application/json" \
  -H "X-Lan-Only: true" \
  -d '{"model":"route/stage-coding","messages":[{"role":"user","content":"Reply OK"}],"max_tokens":16}'

# Test OpenAI-Decisions endpoint
curl -s http://127.0.0.1:5000/v1/decisions \
  -H "Authorization: Bearer ${ROUTER_API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"questions":{"route":{"instructions":"Pick capable or efficient","kind":{"type":"choice","data":{"options":[{"id":"capable"},{"id":"efficient"}]}}}},"input":[{"role":"user","content":[{"type":"text","text":"Reply ok"}]}]}'

# Full canonical verification (prod or dev)
python3 scripts/verification/verify_canonical_endpoints.py
python3 scripts/verification/verify_canonical_endpoints.py --dev

# Langfuse efficiency scorecard (with OpenRouter cost score folding & reasoning tokens)
python3 scripts/efficiency_scorecard.py --env-file ~/prod/LLM-Routing/.env --hours 24
```

---

## 7. Control Center Dashboard & Prometheus Metrics

- **Control Center Dashboard**: `http://127.0.0.1:5000/dashboard` (`https://llm-routing.vendeuvre.lan/dashboard`, LAN only; polled via `/api/dashboard-stats`):
  - **Gateway Overview & Switchyard Telemetry**: Total calls, avg decision/proxy latencies, local route share `%`, per-route local/cloud/`X-Lan-Only` splits with muted `opt-in` badges on `route/plan-execute` and `route/free-overflow`, `four_tier_active` AAII-gap capability status (`X570_LLM_AAII_SCORE=31.0`, `GX10_LLM_AAII_SCORE=33.0`, `SWITCHYARD_LOCAL_TIER_MIN_AAII_GAP=5.0` → `false`), and recent decision verdicts (`capable_score` vs cutoff).
  - **Live Escalation Cutoff & Option 2B Cache-Guard Controls**: Interactive controls for `route/auto` cutoff (`0.05`–`0.99`, default `0.75`) and Option 2B `SWITCHYARD_CACHE_AWARE_MAX_PENALTY` (live prod `5.0`, code default `0.0`) backed by authenticated `GET/POST /api/dashboard/switchyard` and `/admin/switchyard-config` (Valkey-persisted, transient admin token never stored).
  - **Local LLM Pool, DB Usage & Sticky Spillover**: Live `x570-llm` (`:8087`, fixed `/slots?model=x570-llm` probing) and `gx10-llm` (`Basalt v0.10.0` `192.168.0.31:8080`, `/slots` with live `tok_s`) cards showing model names, `1M ctx` / KV cache badges, true loaded state (`Online` / `Unloaded (GPU Lease)` / `Offline`), effective vs configured slot utilization (`effective_max_slots(host)`), per-backend **24h / 7d PostgreSQL `LiteLLM_SpendLogs` usage** (calls, error rate, tokens, KV cache hit `%`, avg latency), **Valkey persistent dispatch origin counters** (`direct`, `pooled`, `overflow`, `failover`, `hass`), active pins, cooldowns, and runtime spillover threshold tuning (`GET/POST /api/dashboard/local-pool/spillover`, prod `4`).
  - **Grouped System Health Map**: Live status probes across all 11 components (Core Gateway, Local Inference Pool, Overflow & Memory).
  - **Cost, Quota & Pareto Guardrail**: Cached OpenRouter daily/7d/monthly spend vs active monthly cap (**`$20`** Dec 2026 / **`$10/mo`** starting Jan 1, 2027), active `OPENROUTER_AUTO_ALLOWED_MODELS` pills, and Google AI Ultra quota `%` / 24h delta / reset time via read-only `:ro,z` mount of `~/.local/state/google-ultra-quota/quota.jsonl`.
  - **Recent Routed Activity & Admin Actions**: Responsive activity table (client alias, `requested → served` model, `LAN` flag, latency, tokens, exact billed cost updated asynchronously), authenticated **Refresh model metadata** trigger, and quick links to all 6 active LAN consoles.
- **Visualizer UI**: `http://127.0.0.1:5000/visualizer` (preserved for Kuma monitor `#5`; authenticated annotations via `POST /dashboard/save-annotations`).
- **Prometheus Metrics**: `http://127.0.0.1:5000/metrics` (`triage_requests_total`, `simple_requests_total`..`advanced_requests_total`, `cache_hits_total`, `avg_triage_latency_ms`, `avg_proxy_latency_ms`, `prompt_tokens_total`, `completion_tokens_total`, `qfn_inflight_requests`, `qfn_route_total`, `circuit_breaker_*`).

---

## 8. Observability via Langfuse, Automation & Service Directory

- **Telemetry & Session Linking**: Router uses `langfuse>=5.3.0,<6` (`v5.3.0`); LiteLLM uses `callbacks: [langfuse_otel]` with `LANGFUSE_OTEL_HOST`. Sessions link via `x-session-id` (Hermes) and `body.metadata.session_id` / `trace_user_id` (Pi `langfuse-session.js`), synthesizing `sess-<alias>-<sha256[:12]>` only when absent.
- **Automated Daily Operations** (host systemd timers):
  - `openrouter-pareto-sync.timer` (`06:30`): runs `scripts/sync_openrouter_pareto_allowlist.py` to keep `OPENROUTER_AUTO_ALLOWED_MODELS` aligned with Artificial Analysis V2 Pareto frontier & monitor spend cap.
  - `raven-trajectory-score.timer` (`07:00`): runs `scripts/score_trajectories_raven.py` (`langchain/raven-1:free`, with `429/5xx` backoff) to score Langfuse sessions + native Hindsight `call_type=llm` traces and email a daily digest with Google AI Ultra quota (`google-ultra-quota-log.timer` hourly).
- **Least-privilege read auth**: Ingestion keys live in `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY`; host-side trace tools use read-only Viewer credentials (`LANGFUSE_READ_PUBLIC_KEY` / `LANGFUSE_READ_SECRET_KEY`, excluded from `effective.env`).
- **Storage**: PostgreSQL (metadata), ClickHouse (OLAP traces/observations), MinIO S3 (`:9002` API / `:9001` Console, event payloads), Valkey-LF (`:6380`, BullMQ job queues).

| Web Portal / Service | Local URL | Canonical LAN URL | Core Operational Purpose |
| :--- | :--- | :--- | :--- |
| **LLM-Routing Gateway & Control Center** | `http://127.0.0.1:5000/dashboard` | `https://llm-routing.vendeuvre.lan` | Switchyard, Sticky QFN, `/v1/decisions`, Control Center, `/metrics` |
| **LiteLLM Admin Console** | `http://127.0.0.1:4000/ui` | `https://litellm.vendeuvre.lan/ui/` | Fallback chains, DB model registry, virtual keys |
| **Langfuse Monitoring UI** | `http://127.0.0.1:3001` | `https://langfuse.vendeuvre.lan` | Nested OTEL traces, billed cost scores, Raven trajectory scores |
| **Hermes Agent Webapp** | `http://127.0.0.1:9119` | `https://hermes.vendeuvre.lan` | Primary agentic client (`route/auto` cron & delegation) |
| **Hindsight Memory Control Plane** | `http://127.0.0.1:8888/health` / `:9999` | `https://hindsight.vendeuvre.lan` | Self-hosted Hermes memory engine (GX10 SSH tunnel) |
| **FreeLLMAPI Overflow Proxy** | `http://127.0.0.1:3015` | `https://freellmapi.vendeuvre.lan` | Non-confidential free cloud overflow (`free-cloud-auto`) |
| **x570 LLM (`llama-server`)** | `http://127.0.0.1:8087/health` | `https://x570-llm.vendeuvre.lan` | Primary x570 GPU `Muse Glimmer 1.5 UD-Q4_K_XL` (`x570-llm`, `8` slots, `1M` ctx, dual-GPU `tensor-split=43,57` + GPU-0 `G3` `1M` `q4_0/q4_0` fallback) |
| **GX10 LLM (`Basalt v0.10.0`)** | `http://192.168.0.31:8080/health` | `https://gx10-llm.vendeuvre.lan` | GX10 GB10 `Basalt v0.10.0` `Mistral 5 Nano 95B-A7B MXFP4` (`gx10-llm`, `8`-slot `kv-pool`, `1M` ctx) |
| **Llama-Classifier (CPU)** | `http://127.0.0.1:8086/health` | `https://llama-classifier.vendeuvre.lan` | CPU `h2o-lightning-4b` `/v1/systemone` fallback decider (`local-classifier`) |
| **Llama-Embed (CPU Quadlet)** | `http://127.0.0.1:8083/health` | `https://llama.x570.vendeuvre.lan` | Standalone CPU-only Quadlet `production-llama-embed` (`embeddinggemma-2` Q8_0, `local-embed`, `0 MiB` VRAM) |
| **Parakeet / Whisper STT (CPU)** | `http://127.0.0.1:8084/health` | `https://whisper.x570.vendeuvre.lan` | Local CPU `parakeet-server --no-gpu -t 12` (`parakeet-tdt`, `local-stt`, `0 MiB` VRAM) |
| **MinIO S3 Console / ClickHouse HTTP** | `http://127.0.0.1:9001` / `:8123` | *Internal* | Langfuse S3 event storage & ClickHouse OLAP |

---

## 9. Integrations & Companion Endpoints

- **Home Assistant (`/v1/responses` & `/responses`)**: Uses `local-llm-hass` (x570 primary + GX10 failover, `reasoning_effort: low`) and `local-stt` (`parakeet-server --no-gpu -t 12`, `:8084/v1`, `0 MiB` VRAM). `StickyQfnRouter` covers both `/v1/chat/completions` and `/v1/responses`.
- **Memory & Audio Proxies**: Authenticated `/v1/memory/*` (with stdio MCP bridge `router/memory_mcp.py`) and `/v1/audio/*` (with path-traversal sanitization).
- **Environment-isolated Quadlet deployment**: Dev (`~/.config/containers/systemd/llm-routing-dev/`, `llm-routing-dev-pod.service`) and prod (`~/.config/containers/systemd/llm-routing-prod/`, `llm-routing-prod-pod.service`) never share units, ports, or `DATA_ROOT`. Merged `effective.env` copies only `APPLICATION_ENV` keys (excluding `LITELLM_SALT_KEY` Podman secrets and host-only `LANGFUSE_READ_*`).

---

## 10. Canonical Documentation & Operations References

- **Gateway Manual**: `~/doc/manuals/LLM-Routing.md` (`x570-boy-infra`)
- **Evaluation Handoff**: `~/doc/manuals/llm-stack-evaluation.md` (`x570-boy-infra`)
- **Living Wiki Entity**: `~/wiki/entities/llm-routing.md` (`x570-boy-wiki`)
