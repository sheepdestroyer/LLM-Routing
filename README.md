# Unified LLM Triage & Observability Gateway Stack

This repository contains the production-grade, rootless local deployment configurations, automated scripts, and comprehensive telemetry systems for the **LLM Triage & Fallback Gateway** on Fedora 44.

The gateway exposes a unified OpenAI-compatible endpoint (`/v1/chat/completions`, `/v1/responses`, `/v1/decisions`, `/v1/models`, `/v1/memory`, `/v1/audio`) combining **NVIDIA NeMo Switchyard `v0.4.0`** policy routing, **Sticky QFN** LAN slot pinning (`x570-llm` + `gx10-llm`), legacy 5-tier complexity classification via a dedicated CPU `local-classifier` (`Qwen3.5-4B`), semantic caching via Valkey + local embeddings (`local-embed`), sandboxed non-confidential free cloud overflow (`free-cloud-auto` via FreeLLMAPI), and full OpenTelemetry / Langfuse SDK `v5.3.0` observability.

---

## OpenRouter metadata refresh

Stable client aliases can change their underlying model without a LiteLLM fork. The router reconciles OpenRouter database deployment metadata at startup and through periodic or authenticated manual scans, preserving deliberate overrides. See [OpenRouter model metadata refresh](docs/openrouter-model-metadata.md) for ownership, pricing, refresh bounds, admin commands and stock-LiteLLM limitations.

## LiteLLM salt key

LiteLLM encrypts what it stores in its database with `LITELLM_SALT_KEY` (from `.env`), which reaches the LiteLLM container only as the Podman secret `<namespace>-litellm-salt-key`. `start-stack.sh` refuses, before touching the running stack, any state that would leave LiteLLM unable to read its stored values, and changes the key only through LiteLLM's two-boot migration. See [LiteLLM salt key](docs/litellm-salt-key.md).

## 1. System Architecture

The gateway runs as a rootless Podman pod (`prod-router-pod`, with an on-demand `dev-router-pod` counterpart) using **Host Networking** (`hostNetwork: true`) behind rootless HAProxy (`https://llm-routing.vendeuvre.lan`). This avoids bridge overhead for intra-pod calls and matches native loopback backends (`strata-x570`, `llama-router`, `llama-routing-classifier`, `production-freellmapi`).

> **Retirement note (`v0.1.106`, `2026-12-03`)**: All `agy` HTTP proxy routes (`agy-*`, `llm-routing-agy*`, `llm-routing-auto-agy*`), `router/agy_proxy.py`, `scripts/host_agy_daemon.py`, and host `agy-daemon.service` (`:5005`) were retired and removed. Bounded Antigravity CLI planning runs externally via `agent-run run agy-plan` (`x570-boy-infra`).

### High-Level Topology

```mermaid
graph TD
    Client["Agent / Client\n(Hermes, Pi, Home Assistant, DIVORCE-IA, sec-digest)"] -->|":5000 (HTTPS via HAProxy)"| Router["FastAPI Triage Router\n(router/main.py)"]

    subgraph RouterLayer ["FastAPI Router Context (:5000)"]
        Router -->|"route/* (Switchyard v0.4.0)"| Switchyard["SwitchyardEngine\n(router/switchyard_engine.py)"]
        Switchyard -->|"X-Lan-Only / metadata.lan_only"| LanGuard["Fail-Closed LAN Privacy Guard\n(forces local-llm)"]
        Switchyard -->|"route/auto & POST /v1/decisions"| Classifier["local-classifier (:8086 CPU)\nQwen3.5-4B-GGUF UD-Q4_K_XL"]
        Router -->|"llm-routing-auto-* / -ollama"| Classifier
        Router -->|"local-llm / local-llm-hass"| StickyQFN["StickyQfnRouter\n(router/sticky_qfn.py)"]
    end

    Router -->|"Master Key Proxy"| LiteLLM["LiteLLM Gateway (:4000)"]
    StickyQFN -->|"Valkey Pin Keys"| Valkey[("Valkey Cache (:6379)")]

    subgraph LiteLLMContext ["LiteLLM Gateway & Backends"]
        LiteLLM -->|"Semantic / Exact Cache"| Valkey
        LiteLLM -->|"local-embed (:8083)"| Embed["llama-router CPU Embeddings\nnomic-embed-text-v1.5"]
        LiteLLM -->|"LAN-Only Pool (Zero Cloud Leak)"| X570["x570-llm (:8087)\nstrata-x570 Qwen3.8-Flash-Next (1 slot)"]
        LiteLLM -->|"LAN-Only Pool / VL / HASS"| GX10["gx10-llm (192.168.0.31:8080)\nBasalt Qwen3.8-Flash-Next (4-slot kv-pool)"]
        LiteLLM -->|"Non-Confidential Overflow"| FreeLLM["free-cloud-auto (:3015)\nFreeLLMAPI Quadlet"]
        LiteLLM -->|"Paid Cloud Tiers"| OpenRouter["OpenRouter API\n(openrouter-pareto-code, openrouter-auto-code, openrouter-auto, agent-*-core)"]
    end

    subgraph Observability ["Observability Backend (Langfuse + OTEL)"]
        Router -->|"Langfuse SDK v5.3.0"| Langfuse["Langfuse Web/Worker (:3001 / :3030)"]
        LiteLLM -->|"langfuse_otel callback"| Langfuse
        Langfuse -->|Metadata| Postgres[("PostgreSQL + pgvector (:5432)")]
        Langfuse -->|Traces| ClickHouse[("ClickHouse (:8123 / :9000)")]
        Langfuse -->|Events| Minio[("MinIO S3 (:9002 / :9001)")]
        Langfuse -->|Queues| ValkeyLF[("Valkey-LF (:6380)")]
    end

    style Client fill:#ececff,stroke:#9393c9,stroke-width:2px
    style Router fill:#f9f9f9,stroke:#333,stroke-width:2px
    style Switchyard fill:#e0f2fe,stroke:#0284c7,stroke-width:2px
    style LanGuard fill:#dcfce7,stroke:#15803d,stroke-width:2px
    style StickyQFN fill:#fef3c7,stroke:#d97706,stroke-width:2px
    style LiteLLM fill:#f2f9f2,stroke:#85c285,stroke-width:2px
    style X570 fill:#dcfce7,stroke:#15803d,stroke-width:2px
    style GX10 fill:#dcfce7,stroke:#15803d,stroke-width:2px
    style FreeLLM fill:#fff7ed,stroke:#ea580c,stroke-width:2px
    style Langfuse fill:#fbf2fa,stroke:#d5a6bd,stroke-width:2px
```

> **Version Pin**: LiteLLM Gateway, ClickHouse, PostgreSQL, Valkey, Langfuse, and MinIO image tags are explicitly pinned in `pod.yaml` and rendered into Quadlets by `start-stack.sh`.

---

## 1b. Container Health Checks & Auto-Restart

All core containers are configured with health checks in the Quadlet templates under [`quadlets/`](https://github.com/sheepdestroyer/LLM-Routing/tree/main/quadlets). The legacy [`pod.yaml`](https://github.com/sheepdestroyer/LLM-Routing/blob/main/pod.yaml) is retained as the image-tag manifest of record. Quadlet `HealthOnFailure=kill` together with systemd `Restart=always` enables automatic recovery from unhealthy containers.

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
    participant Switchyard as "Switchyard v0.4.0 / StickyQFN"
    participant Classifier as "local-classifier (:8086 CPU)"
    participant Proxy as "LiteLLM (:4000)"
    participant LAN as "x570-llm (:8087) / gx10-llm (:8080)"
    participant Cloud as "OpenRouter / Ollama / FreeLLMAPI"

    Client->>Router: POST /v1/chat/completions or /v1/responses
    Router->>Router: Auth virtual key + resolve key aliases + session_id

    alt Model = route/* (Switchyard v0.4.0)
        Router->>Switchyard: decide(route, body, headers, session_id)
        alt X-Lan-Only: true or metadata.lan_only
            Switchyard-->>Router: local-llm (algorithm=lan_privacy_guard)
        else route/auto (composite)
            Switchyard->>Classifier: evaluate_decisions (logprobs, top_logprobs=5)
            Router->>Classifier: POST /v1/systemone (h2o-lightning-4b)
            Classifier-->>Switchyard: choice + calibrated probabilities
            Switchyard-->>Router: local-llm or openrouter-pareto-code (X-Switchyard-*)
        else route/stage-coding | route/plan-execute | route/free-overflow
            Switchyard-->>Router: stage_router target (local-llm / openrouter-pareto-code / free-cloud-auto)
        end
    else Model = llm-routing-auto-free
        Router->>Classifier: 5-tier complexity triage (/v1/systemone, cached in memory)
        Classifier-->>Router: agent-*-core
    else Direct model (local-llm*, x570-llm*, gx10-llm*, free-cloud-auto, openrouter-*)
        Note over Router: Skip classifier, route directly
    end

    alt Target = local-llm or local-llm-hass
        Router->>Switchyard: StickyQfnRouter reserve_chat_route / select_hass_route
        Router->>Proxy: POST with x570-llm or gx10-llm (X-LLM-Backend header)
        Proxy->>LAN: Execute strictly on LAN (zero cloud fallback)
        LAN-->>Proxy: Completion + prompt_tokens_details.cached_tokens
    else Cloud target (openrouter-*, free-cloud-auto, agent-*-core)
        Router->>Proxy: POST with selected cloud model
        Proxy->>Cloud: Execute with LiteLLM fallback chain
        Cloud-->>Proxy: Completion
    end

    Proxy-->>Router: Response (OTEL trace sent to Langfuse)
    Router-->>Client: Response + X-Session-ID + X-Switchyard-* / X-LLM-Backend
```

### Routing Modes

| Model | Behavior | Context Length |
|-------|----------|----------------|
| `local-llm` | **Pooled LAN chat (strictly LAN-only)**: `StickyQfnRouter` pins single-slot sessions to `x570-llm` (`:8087`) by default (or `gx10-llm` when virtual-key `metadata.local_llm_primary == "gx10"`) and overflows concurrent requests to the peer host. Zero cloud fallback. | 262,144 |
| `local-llm-x570` | **Pooled LAN chat — x570 primary (strictly LAN-only)**: always prefers `x570-llm` (`1` slot) first, overflowing/failing over only to `gx10-llm`. Zero cloud fallback. | 262,144 |
| `local-llm-gx10` | **Pooled LAN chat — GX10 primary (strictly LAN-only)**: always prefers `gx10-llm` (`4` slots) first, overflowing/failing over only to `x570-llm`. Zero cloud fallback. | 262,144 |
| `local-llm-vl` | **Pooled LAN vision/OCR (strictly LAN-only)**: `gx10-llm` primary (500 s timeout, 0 timeout retries) -> `x570-llm-vl` fallback only. | 262,144 |
| `local-llm-hass` | **Pooled LAN Home Assistant Assist (strictly LAN-only)**: `gx10-llm-hass` primary -> `x570-llm-hass` failover (`enable_thinking: false`). Works on `/v1/responses` and `/v1/chat/completions`. | 262,144 |
| `x570-llm` / `-vl` / `-hass` | **Direct single-host x570 Strata (`:8087`)**, no cross-host fallback. | 262,144 |
| `gx10-llm` / `-vl` / `-hass` | **Direct single-host GX10 Basalt (`192.168.0.31:8080`)**, no cross-host fallback. | 262,144 |
| `route/stage-coding` | **Switchyard `stage_router` (efficient-first)**: starts on `local-llm`, escalates to `openrouter-pareto-code` (`min_coding_score >= 0.66`) on stall/wrong-signal. Respects `X-Lan-Only: true`. | 262,144 |
| `route/plan-execute` | **Switchyard `stage_router` (capable-first)**: starts on `openrouter-pareto-code` (`min_coding_score >= 0.66`), shifts execution to `local-llm`. Respects `X-Lan-Only: true`. | 262,144 |
| `route/auto` | **Switchyard `composite`**: calls in-process OpenAI-Decisions evaluator (`/v1/systemone` on `local-classifier`, `fail_open=true`) feeding stage router (`local-llm` / `openrouter-pareto-code`). Respects `X-Lan-Only: true`. | 262,144 |
| `route/free-overflow` | **Switchyard `stage_router` (non-confidential overflow)**: `local-llm` primary -> `free-cloud-auto` (FreeLLMAPI). Respects `X-Lan-Only: true`. | 262,144 |
| `free-cloud-auto` | **Direct FreeLLMAPI non-confidential overflow** (`http://127.0.0.1:3015/v1`), fallback `openrouter-auto` only. Never reachable from `local-llm*`. | 131,072 |
| `llm-routing-auto-free` | **Legacy 5-tier classifier** (`local-classifier` via `/v1/systemone`) -> OpenRouter free tier (`agent-*-core`). | 262,144 |
| `openrouter-pareto-code` / `openrouter-auto-code` / `openrouter-auto` | **Direct OpenRouter cloud tiers** (Pareto Code dynamically injects `min_coding_score` above `LOCAL_LLM_CODING_SCORE` + sticky `session_id`). | 2M |
| `local-classifier` / `local-embed` / `local-stt` | **Local utility endpoints**: CPU `h2o-lightning-4b` `/v1/systemone` classifier (`:8086`, 8K), CPU embeddings (`:8083`, 8K), CUDA Whisper STT (`:8084`, 32K). | 8K–32K |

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
│   ├── config.yaml              # LiteLLM fallback chains, LAN-only groups, caching & langfuse_otel
│   └── entrypoint.py            # LiteLLM startup wrapper
├── router/
│   ├── Dockerfile               # Python 3.15-slim FastAPI image (incl. nemo-switchyard==0.4.0)
│   ├── config.yaml              # 5-tier classifier prompt + backend targets
│   ├── main.py                  # FastAPI Gateway, /v1/decisions, StickyQFN, Langfuse v5, Dashboard
│   ├── switchyard_engine.py     # NVIDIA NeMo Switchyard v0.4.0 policy engine & LAN privacy guard
│   ├── sticky_qfn.py            # Sticky x570/GX10 slot router for /v1/chat/completions & /v1/responses
│   ├── model_sync.py            # Postgres model sync & deprecated alias pruning (incl. retired agy*)
│   ├── model_metadata.py        # OpenRouter metadata reconciliation
│   ├── circuit_breaker.py       # Exponential cooldown breaker
│   ├── memory_mcp.py            # MCP bridge server for /v1/memory
│   └── tests/                   # Router unit & Playwright dashboard tests
├── scripts/
│   ├── backup.sh                # PostgreSQL + config backup with pg_isready retry
│   ├── efficiency_scorecard.py  # Langfuse v2 observations efficiency/cache/cost scorecard CLI
│   ├── langfuse_read_auth.py    # Viewer-key auth helper for host-side trace tools
│   ├── litellm_secrets.py       # Podman secret lifecycle for LITELLM_SALT_KEY
│   ├── upgrade-prod.sh          # Release-driven prod sync & redeploy
│   └── verification/            # Live-stack E2E verification scripts
└── tests/                       # Contract, Quadlet, fallback-policy, & sticky QFN test suite
```

---

## 4. Multi-Tier Gateway Configurations

### A. Custom Triage Router (`router/main.py`)
Exposes the entry endpoint (`http://localhost:5000/v1`, HTTPS `https://llm-routing.vendeuvre.lan/v1`) and handles:
- **Switchyard `v0.4.0` Policy Engine (`router/switchyard_engine.py`)**: Drives `route/stage-coding`, `route/plan-execute`, `route/auto`, and `route/free-overflow`, plus authenticated `POST /v1/decisions` evaluated via `local-classifier` (`logprobs=True, top_logprobs=5`).
- **Fail-Closed LAN Privacy Guard**: Any `route/*` call carrying `X-Lan-Only: true` (or `1`/`yes`) or `metadata.lan_only: true` bypasses Switchyard and cloud targets immediately and executes on `local-llm` (`X-Switchyard-Algorithm: lan_privacy_guard`).
- **Sticky QFN Router (`router/sticky_qfn.py`)**: Active on both `/v1/chat/completions` and `/v1/responses`. Pins single-slot `local-llm` sessions to `x570-llm` by default (overridable via `metadata.local_llm_primary: "gx10"` or explicit `local-llm-x570` / `local-llm-gx10` pools) via Valkey (`qfn:pin:{pool}:{tenant}:{session}`) and overflows concurrent sessions to the peer host (`LOCAL_LLM_PRIMARY_MAX_SLOTS=1`, `LOCAL_LLM_GX10_MAX_SLOTS=4`), with `60 s` transient-failure cooldown.
- **Context Pre-Screen (`ROUTER_CONTEXT_LIMITS`)**: Rejects prompts exceeding downstream context limits with HTTP 400 and clamps `/v1/models` advertised limits accordingly.

### B. LiteLLM Proxy Gateway (`litellm/config.yaml`)
- **`drop_params: true`** and **`callbacks: [langfuse_otel]`** (via `LANGFUSE_OTEL_HOST`).
- **Local Embedding Model (`local-embed`)**: Zero-cost local `nomic-embed-text-v1.5-Q4_K_M` on `llama-router` (`:8083`), backing PostgreSQL `pgvector` semantic cache (`litellm_semantic_cache`).
- **Strict LAN Isolation vs Cloud Fallback Chains**:
  - `local-llm*` (`local-llm`, `local-llm-x570`, `local-llm-gx10`, `local-llm-vl`, `local-llm-hass`) and direct per-host models (`x570-llm*`, `gx10-llm*`) have **zero cloud fallback** (`tests/test_agy_fallback_policy.py` enforces this in CI).
  - `agent-*-core` tiers have **no static `x570-llm` deployment** (protecting x570's single slot from fallback cache thrashing) and cascade strictly across OpenRouter free tiers (`agent-simple-core` -> ... -> `agent-advanced-core`) into `openrouter-auto`.
  - `free-cloud-auto` (`FreeLLMAPI` `:3015`) falls back only to `openrouter-auto`.

```mermaid
graph TD
    classDef lan fill:#15803d,stroke:#14532d,stroke-width:2px,color:#fff
    classDef free fill:#4F46E5,stroke:#312E81,stroke-width:2px,color:#fff
    classDef cloud fill:#059669,stroke:#064E3B,stroke-width:2px,color:#fff
    classDef auto fill:#4B5563,stroke:#1F2937,stroke-width:2px,color:#fff

    subgraph LANOnly ["Strictly LAN-Only Chains (Zero Cloud Path)"]
        LL[local-llm]:::lan -->|"Sticky overflow / failover"| GX[gx10-llm]:::lan
        LX[local-llm-x570]:::lan -->|"x570 primary -> gx10 overflow"| GX
        LG[local-llm-gx10]:::lan -->|"gx10 primary (4 slots) -> x570 overflow"| X[x570-llm]:::lan
        LV[local-llm-vl]:::lan -->|"0 timeout retries"| XV[x570-llm-vl]:::lan
        LH[local-llm-hass]:::lan -->|"Thinking off"| XH[x570-llm-hass]:::lan
    end

    subgraph CloudCascade ["Non-Confidential Cloud Fallback Chains"]
        S[agent-simple-core]:::free --> M[agent-medium-core]:::free
        M --> C[agent-complex-core]:::free
        C --> R[agent-reasoning-core]:::free
        R --> A[agent-advanced-core]:::free
        A --> OA[openrouter-auto]:::auto
        FC["free-cloud-auto\nFreeLLMAPI :3015"]:::free --> OA
        PC["openrouter-pareto-code\n(Pareto Coding >= 0.66)"]:::cloud
        AC["openrouter-auto-code"]:::cloud
    end
```

### C. Valkey Caching & Semantic Cache
- `valkey-cache` (`:6379` prod / `:6389` dev) stores LiteLLM response caches, Sticky QFN session pins, and router stats/cooldowns.
- PostgreSQL `pgvector` (`litellm_semantic_cache`) uses `local-embed` (`nomic-embed-text-v1.5-Q4_K_M`, 768-d CLS pooling) at zero API cost.

---

## 5. Setup & Deployment Instructions

### Production Deployment User
All services run rootless under dedicated non-privileged user `boy` (`/mnt/DATA/boy`, systemd lingering enabled, rootless Podman).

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
~/prod/LLM-Routing/upgrade-prod.sh v0.1.107
```
This clones the release tag, syncs `pod.yaml`, `start-stack.sh`, `quadlets/`, `litellm/`, `router/`, and `scripts/` without touching `.env`, `data/`, or `backups/`, takes a pre-deploy database backup, pulls `ghcr.io/sheepdestroyer/llm-routing:<tag>`, and verifies stack health.

---

## 6. Verification & Testing

```bash
# Test Switchyard route with fail-closed LAN privacy guard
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

# Langfuse efficiency scorecard
python3 scripts/efficiency_scorecard.py --env-file ~/prod/LLM-Routing/.env --hours 24
```

---

## 7. Dashboard & Prometheus Metrics

- **Control Dashboard**: `http://localhost:5000/dashboard` (`https://llm-routing.vendeuvre.lan/dashboard`)
- **Visualizer UI**: `http://localhost:5000/visualizer` (authenticated annotations via `POST /dashboard/save-annotations`)
- **Prometheus Metrics**: `http://localhost:5000/metrics` (`triage_requests_total`, tier counters, `cache_hits_total`, `avg_triage_latency_ms`, `avg_proxy_latency_ms`, `prompt_tokens_total`, `completion_tokens_total`, `qfn_inflight_requests`, `qfn_route_total`, `ollama_cooldown_*`, `circuit_breaker_*`).

---

## 8. Observability via Langfuse & Service Directory

- **Telemetry**: Router uses `langfuse>=5.3.0,<6` (`v5.3.0`); LiteLLM uses `callbacks: [langfuse_otel]` with `LANGFUSE_OTEL_HOST`.
- **Least-privilege read auth**: Ingestion keys live in `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY`; host-side trace tools (`scripts/efficiency_scorecard.py`, `scripts/verification/verify_canonical_endpoints.py`) use read-only Viewer credentials (`LANGFUSE_READ_PUBLIC_KEY` / `LANGFUSE_READ_SECRET_KEY`, excluded from `effective.env`).
- **Storage**: PostgreSQL (metadata), ClickHouse (OLAP traces/observations), MinIO S3 (`:9002` API / `:9001` Console, event payloads), Valkey-LF (`:6380`, BullMQ job queues).

| Web Portal / Service | Local URL | Canonical LAN URL | Core Operational Purpose |
| :--- | :--- | :--- | :--- |
| **LLM-Routing Gateway & Dashboard** | `http://127.0.0.1:5000/dashboard` | `https://llm-routing.vendeuvre.lan` | Switchyard, Sticky QFN, `/v1/decisions`, triage stats, visualizer |
| **LiteLLM Admin Console** | `http://127.0.0.1:4000/ui` | `https://litellm.vendeuvre.lan/ui/` | Fallback chains, model hub, virtual keys |
| **Langfuse Monitoring UI** | `http://127.0.0.1:3001` | `https://langfuse.vendeuvre.lan` | Nested traces, observations, token/cache/cost analytics |
| **FreeLLMAPI Overflow Proxy** | `http://127.0.0.1:3015` | `https://freellmapi.vendeuvre.lan` | Non-confidential free cloud overflow (`free-cloud-auto`) |
| **x570 LLM (`strata-x570`)** | `http://127.0.0.1:8087/health` | `https://x570-llm.vendeuvre.lan` | Primary x570 GPU `Qwen3.8-Flash-Next` (`x570-llm`, 1 slot) |
| **GX10 LLM (`basalt`)** | `http://192.168.0.31:8080/health` | `https://gx10-llm.vendeuvre.lan` | GX10 GB10 `Qwen3.8-Flash-Next` (`gx10-llm`, 4-slot `kv-pool`) |
| **Llama-Classifier (CPU)** | `http://127.0.0.1:8086/health` | `https://llama-classifier.vendeuvre.lan` | CPU `h2o-lightning-4b` `/v1/systemone` classifier (`local-classifier`) |
| **Llama-Router (Embeddings / Standby)** | `http://127.0.0.1:8083/health` | `https://llama.vendeuvre.lan` | CPU `local-embed` + on-demand GPU `Qwen3.8-27B` |
| **MinIO S3 Console / ClickHouse HTTP** | `http://127.0.0.1:9001` / `:8123` | *Internal* | Langfuse S3 event storage & ClickHouse OLAP |

---

## 9. Integrations & Companion Endpoints

- **Home Assistant (`/v1/responses` & `/responses`)**: Use `local-llm-hass` (GX10 primary + x570 failover, thinking off) and `local-stt` (CUDA Whisper `:8084`). `StickyQfnRouter` covers both `/v1/chat/completions` and `/v1/responses`.
- **Memory & Audio Proxies**: Authenticated `/v1/memory/*` (with stdio MCP bridge `router/memory_mcp.py`) and `/v1/audio/*` (with path-traversal sanitization).
- **Dynamic Pareto Coding Threshold**: `openrouter-pareto-code` computes `min_coding_score` above `LOCAL_LLM_CODING_SCORE` (`0.271` -> `0.66` high band), injects `extra_body.plugins` + sticky `session_id`, and returns `X-Pareto-Min-Coding-Score`.
- **Environment-isolated Quadlet deployment**: Dev (`~/.config/containers/systemd/llm-routing-dev/`, `llm-routing-dev-pod.service`) and prod (`~/.config/containers/systemd/llm-routing-prod/`, `llm-routing-prod-pod.service`) never share units, ports, or `DATA_ROOT`. Merged `effective.env` copies only `APPLICATION_ENV` keys (excluding `LITELLM_SALT_KEY` Podman secrets and host-only `LANGFUSE_READ_*`).

---

## 10. NotebookLM Companion Knowledge Base

- **Notebook Name:** `LLM-Routing-KB`
- **Notebook ID:** `llm-triage-gateway`
- **URL:** [LLM-Routing-KB](https://notebooklm.google.com/notebook/826cbd87-7969-4b0e-a38e-5517b5ab7d28)
