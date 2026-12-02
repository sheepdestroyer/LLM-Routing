# Unified LLM Triage & Observability Gateway Stack

This repository contains the production-grade, rootless local deployment configurations, automated scripts, and comprehensive telemetry systems for the **LLM Triage & Fallback Gateway** on Fedora 44.

The gateway exposes a unified OpenAI-compatible endpoint that dynamically assesses prompt complexity, routes requests to optimal models, manages automatic cascading fallbacks, caches responses semantically via Valkey (using a local zero-cost embedding model — `nomic-embed-text-v1.5-Q4_K_M` on llama-server — instead of paid OpenRouter embeddings), and tracks full agentic nested executions in a self-hosted Langfuse dashboard.

---

## OpenRouter metadata refresh

Stable client aliases can change their underlying model without a LiteLLM fork. The router reconciles OpenRouter database deployment metadata at startup and through periodic or authenticated manual scans, preserving deliberate overrides. See [OpenRouter model metadata refresh](docs/openrouter-model-metadata.md) for ownership, pricing, refresh bounds, admin commands and stock-LiteLLM limitations.

## LiteLLM salt key

LiteLLM encrypts what it stores in its database with `LITELLM_SALT_KEY` (from `.env`), which reaches the LiteLLM container only as the Podman secret `<namespace>-litellm-salt-key`. `start-stack.sh` refuses, before touching the running stack, any state that would leave LiteLLM unable to read its stored values, and changes the key only through LiteLLM's two-boot migration. See [LiteLLM salt key](docs/litellm-salt-key.md).

## 1. System Architecture

The gateway runs as a rootless Podman pod (`prod-router-pod`) utilizing **Host Networking** (`hostNetwork: true`). This design eliminates complex container network bridges, allowing microservices to communicate with extremely low latency and bind directly to localhost ports, matching the behavior of your native services (such as your local GPU-accelerated `llama-server`).

### High-Level Topology

```mermaid
graph TD
    Client["goose-cli Client"] -->|Port 5000| Router["FastAPI Triage Router"]

    subgraph FastAPIRouter ["FastAPI Router Pod Context"]
        Router -->|1. Complexity Triage| LlamaServer["Local Classifier\n(Port 8086 - local-classifier)"]
        Router -->|"2. agy Proxy (Gemini/Claude)"| AgyProxy["agy Proxy Module\n(agy_proxy.py)"]

        AgyProxy -->|Tier 1| AgyGemini["agy --print\n(Gemini 3.5 Flash)"]
        AgyProxy -->|Tier 2| AgyOpus["agy w/ override\n(Claude Opus 4.6)"]
    end

    AgyGemini -.->|Keyring Auth| Google["Cloud Code Assist API\n(daily-cloudcode-pa.googleapis.com)"]
    AgyOpus -.->|Keyring Auth| Google

    Router -->|3. Fallback Route| RouteSelector{"Premium Exhausted?"}
    RouteSelector -->|Yes| LiteLLM["LiteLLM Gateway\n(Port 4000)"]
    AgyProxy -->|Quota Exhausted| RouteSelector

    subgraph LiteLLMGateway ["LiteLLM Gateway Context"]
        LiteLLM -->|Semantic Cache| Valkey[("Valkey Cache\n(Port 6379)")]
        LiteLLM -->|Telemetry Callbacks| Langfuse["Langfuse v3\n(Port 3001)"]
    end

    subgraph BackendRoutingCascade ["LiteLLM Backend Cascade"]
        LiteLLM -->|Tier 1 - Free Models| OpenRouter["OpenRouter Dynamic\n(latency-based routing)"]
        LiteLLM -->|Tier 2 - Paid Ollama| OllamaTier["ollama_chat Provider\n(deepseek-v4-pro)"]
        OpenRouter -.->|API Call| OpenRouterAPI["api.openrouter.ai"]
        OllamaTier -.->|API Call| OllamaAPI["api.ollama.com"]
        LiteLLM -.->|"Local LAN Safety Net"| QwenLocal["Local LLM Pool\n(x570-llm :8087 / gx10-llm :8080)"]
    end

    subgraph Observability ["Observability Backend (Langfuse v3)"]
        Langfuse -->|Metadata| Postgres[("PostgreSQL\n(Port 5432)")]
        Langfuse -->|Traces| ClickHouse[("ClickHouse\n(Port 8123/9000)")]
        Langfuse -->|Events| Minio[("Minio S3\n(Port 9002)")]
        Langfuse -->|Job Queues| ValkeyLF[("Valkey-LF\n(Port 6380)")]
    end

    style Client fill:#ececff,stroke:#9393c9,stroke-width:2px;
    style Router fill:#f9f9f9,stroke:#333,stroke-width:2px;
    style AgyGemini fill:#d9ebff,stroke:#4a90e2,stroke-width:2px;
    style AgyOpus fill:#d9ebff,stroke:#4a90e2,stroke-width:2px;
    style LiteLLM fill:#f2f9f2,stroke:#85c285,stroke-width:2px;
    style OllamaTier fill:#ffe0cc,stroke:#e09650,stroke-width:2px;
    style Valkey fill:#fff0f0,stroke:#e06666,stroke-width:2px;
    style Langfuse fill:#fbf2fa,stroke:#d5a6bd,stroke-width:2px;
    style Postgres fill:#fbf2fa,stroke:#d5a6bd,stroke-width:2px;
    style ClickHouse fill:#f0f0e0,stroke:#c9c985,stroke-width:2px;
    style Minio fill:#e0f0e0,stroke:#85c285,stroke-width:2px;
    style ValkeyLF fill:#ffe0e0,stroke:#e08585,stroke-width:2px;
    style QwenLocal fill:#f0f0f0,stroke:#999,stroke-width:1px;
```

> **Version Pin**: LiteLLM Gateway runs a pinned `ghcr.io/berriai/litellm` image tag. See §4B for pinning policy.

---

## 1b. Container Health Checks & Auto-Restart

All core containers are configured with health checks in the Quadlet templates under [`quadlets/`](https://github.com/sheepdestroyer/LLM-Routing/tree/main/quadlets). The legacy [`pod.yaml`](https://github.com/sheepdestroyer/LLM-Routing/blob/main/pod.yaml) is retained as a compatibility template. Quadlet `HealthOnFailure=kill` together with systemd `Restart=always` enables automatic recovery from unhealthy containers.

| Container | Liveness Probe | Readiness Probe |
|:---|---:|---:|
| **valkey-cache** | `valkey-cli -p <port> ping` every 10s | Same, every 5s |
| **litellm-gateway** | Python `urllib` GET `/health/liveness` (port 4000, 3s timeout) every 15s | Python `urllib` GET `/health/readiness` (port 4000) every 10s |
| **llm-triage-router** | Python `urllib` GET `/metrics` (port 5000, 3s timeout) every 15s | Same, every 10s |
| **postgres-db** | `pg_isready -U postgres -p <port>` every 10s | Same, every 5s |
| **clickhouse-db** | `clickhouse-client --user clickhouse --password <generated> --query "SELECT 1"` every 15s | `clickhouse-client --user clickhouse --password <generated> --query "SELECT 1"` every 10s |
| **valkey-lf** | `valkey-cli -p <port> -a <auth> ping` every 10s | Same, every 5s |
| **langfuse-web** | `wget` GET `/api/public/health` (port 3001) every 15s | Same, every 10s |
| **langfuse-worker** | `wget` GET `/api/health` (port 3030) every 15s | — |
| **minio-s3** | `httpGet` `/minio/health/live` (port 9002) every 15s | `httpGet` `/minio/health/ready` (port 9002) every 10s |

The pod-level `restartPolicy: Always` combined with these probes means Podman will restart any container that fails its health check or exits unexpectedly, enabling true self-healing for the entire stack.

---

## 2. Request Lifecycle & Telemetry Flow

The following sequence diagram outlines the end-to-end synchronous flow of an LLM completion request sent by an agent through the gateway stack:

```mermaid
sequenceDiagram
    autonumber
    actor Client as "goose-cli Client"
    participant Router as "Triage Router (Port 5000)"
    participant Llama as "Llama Classifier (Port 8086)"
    participant Agy as "agy CLI (keyring auth)"
    participant Proxy as "LiteLLM (Port 4000)"
    participant Cache as "Valkey (Port 6379)"
    participant Provider as "OpenRouter / Ollama"

    Client->>Router: POST /v1/chat/completions (model: llm-routing-*)
    Router->>Router: Check model name → decide route

    alt Model = llm-routing-auto-free / auto-agy / auto-ollama / auto-agy-ollama
        Router->>Llama: POST /v1/chat/completions (Complexity triage via local-classifier)
        Llama-->>Router: JSON Response (5-tier: simple / medium / complex / reasoning / advanced)
    else Model = direct tier (agent-*-core / llm-routing-agy / llm-routing-ollama)
        Note over Router: Skip classifier, use model as tier
    end

    alt Route = agy (llm-routing-agy, or auto-agy+advanced, or auto-agy-ollama+advanced/reasoning)
        Note over Router: agy gated: only if direct model OR classified as advanced/reasoning
        Note over Router: Try agy proxy (handles auth via system keyring)
        Router->>Agy: subprocess: agy --print "prompt"

        alt Tier 1 Succeeds (quota available)
            Agy-->>Router: Gemini 3.5 Flash response (stdout)
            Router-->>Client: Return chat completion
        else Tier 1: quota exhausted
            Router->>Agy: retry: --conversation <id> --print "prompt" (w/ Opus override)
            alt Tier 2 Succeeds
                Agy-->>Router: Claude Opus 4.6 response (stdout)
                Router-->>Client: Return chat completion
            else Tier 2 also exhausted
                alt Model = auto-agy-ollama (chain to Ollama)
                    Note over Router: agy exhausted → chain to Ollama
                    Router->>Proxy: POST /v1/chat/completions (model=ollama-deepseek-v4-pro)
                    Proxy->>Provider: Call api.ollama.com (ollama_chat provider)
                else Other agy models
                    Note over Router: Fall through to LiteLLM
                    Router->>Proxy: POST /v1/chat/completions (model=agent-advanced-core)
                end
            end
        end

    else Route = ollama (llm-routing-ollama, auto-ollama, auto-agy-ollama chain)
        Note over Router: Proxy to LiteLLM as ollama-deepseek-v4-pro / -flash
        Router->>Proxy: POST /v1/chat/completions (model=ollama-deepseek-v4-pro)
        Proxy->>Provider: Call api.ollama.com (ollama_chat provider)
        alt Ollama Succeeds
            Provider-->>Proxy: deepseek-v4-pro response
            Proxy-->>Router: Return response
            Router-->>Client: Return response
        else Ollama fails (rate-limited / unavailable)
            Provider-->>Proxy: Error / HTTP 429
            Proxy-->>Router: Error Response
            Note over Router: Activate 5-min router-side Ollama cooldown
            alt Model = auto-ollama / auto-agy-ollama (triage-gated)
                Note over Router: Catch error → Fall back to free tier
                Router->>Proxy: POST /v1/chat/completions (model=original_target_model)
                Proxy->>Provider: Call OpenRouter (free tier cascade)
                Provider-->>Proxy: Response
                Proxy-->>Router: Response
                Router-->>Client: Return response
            else Model = llm-routing-ollama (direct / fallback chain)
                Note over Router: Return 429 (cooldown active)
                Router-->>Proxy: HTTP 429 (Ollama cooled down)
                Note over Proxy: Skip llm-routing-ollama → cascade to openrouter-auto
                Proxy->>Provider: Call OpenRouter (openrouter-auto)
                Provider-->>Proxy: Response
                Proxy-->>Router: Response
                Router-->>Client: Return response
            end
        end

    else Route = LiteLLM (all other models)
        Note over Router: Proxy directly to LiteLLM
        Router->>Proxy: POST /v1/chat/completions (Master Key Auth)
    end

    Note over Proxy,Provider: LiteLLM fallback cascade (free tiers)
    Proxy->>Cache: Query semantic cache
    alt Cache Hit
        Cache-->>Proxy: Return cached response
        Proxy-->>Router: Return response
        Router-->>Client: Return response
    else Cache Miss
        Proxy->>Provider: Forward down fallback cascade
        Provider-->>Proxy: Return completion
        Proxy->>Cache: Set cache key
        Proxy-->>Router: Return response
        Router-->>Client: Return response
    end
```

### Routing Modes

The gateway supports multiple routing modes controlled by the `model` field:

| Model | Behavior |
|-------|----------|
| `llm-routing-auto-free` | **Full classifier pipeline** → routes to best free tier. Recommended default. |
| `llm-routing-auto-agy` | **Classifier + agy (gated)**: runs classifier, tries agy only if classified as advanced/reasoning. |
| `llm-routing-auto-ollama` | **Classifier + Ollama (gated)**: runs classifier, reasoning & advanced → `ollama-deepseek-v4-pro`, complex → `ollama-deepseek-v4-flash`, below (medium/simple) → bypasses Ollama to LiteLLM free tiers. |
| `llm-routing-auto-agy-ollama` | **Classifier → agy → ollama (gated)**: runs classifier, chains agy then Ollama only if advanced/reasoning/complex. |
| `llm-routing-agy` | **Direct agy**: skips classifier, agy proxy (Gemini/Claude) → LiteLLM fallback. |
| `llm-routing-ollama` | **Gated Ollama**: runs classifier, reasoning & advanced → `ollama-deepseek-v4-pro`, complex & below → `ollama-deepseek-v4-flash`. |
| `agent-simple-core` / `agent-medium-core` / `agent-complex-core` / `agent-reasoning-core` / `agent-advanced-core` | **Direct routing**: bypasses classifier, goes straight to LiteLLM with that tier name. |
| Anything else | Returns HTTP 400 with the list of available models |

---

## 3. Directory Layout

All configurations, automation scripts, and databases are self-contained within this repository directory:

```
/path/to/LLM-Routing/
├── .env                 # Environment file for API keys, passwords, and generated secrets (ignored by git)
├── .gitignore           # Git ignore policy protecting secrets & database files
├── README.md            # In-depth system and operational guide
├── quadlets/            # Quadlet templates for the systemd-managed stack
├── pod.yaml             # Legacy Podman Kubernetes compatibility template
├── start-stack.sh       # Unified startup and credential extraction script
├── pytest.ini           # Pytest configuration (test discovery, asyncio mode)
├── litellm/
│   ├── config.yaml      # LiteLLM fallback chains, caching definitions & telemetry keys
│   └── entrypoint.py    # LiteLLM startup wrapper (reads .env + antigravity-oauth-token)
├── router/
│   ├── Dockerfile       # Container construction rules for the FastAPI server
│   ├── config.yaml      # 5-tier classifier prompt + backend connection targets
│   ├── main.py          # FastAPI Reverse-Proxy + Glassmorphic Control Dashboard
│   ├── agy_proxy.py     # 3-tier agy fallback with session continuation
│   ├── circuit_breaker.py # Exponential cooldown breaker for agy proxy
│   ├── memory_mcp.py    # MCP bridge server for Goose memory integration
│   └── tests/           # Unit tests for router components
├── scripts/
│   ├── backup.sh        # Database backup with pg_isready retry logic
│   ├── benchmark_classifier.py # Classifier accuracy & latency benchmarks
│   ├── benchmark_tokens.py     # Token-count ground-truth comparisons
│   ├── upgrade-prod.sh  # Release-driven prod sync & redeploy
│   └── verification/    # Live-stack E2E verification scripts
├── tests/               # Project-wide unit & integration tests
├── data/                # Reference datasets for benchmarks & tests
├── backups/             # Timestamped PostgreSQL dumps + config snapshots
├── valkey-data/         # [Git Ignored] Persistent memory volumes for Valkey Cache
├── postgres-data/       # [Git Ignored] Persistent tables for PostgreSQL
├── clickhouse-data/     # [Git Ignored] Persistent traces for Langfuse v3
├── redis-lf-data/       # [Git Ignored] Persistent job queues for Langfuse v3
└── minio-data/          # [Git Ignored] S3-compatible event storage for Langfuse v3
```

---

## 4. Multi-Tier Gateway Configurations

### A. Custom Triage Router (`router/main.py`)
Exposes the entry endpoint (`http://localhost:5000/v1`) and evaluates prompt complexity via the fast local routing model.
- **Thinking Support**: Parses both `content` and `reasoning_content` API response fields to gracefully support local models configured with speculative decoding/thinking blocks.
- **Reverse Proxy**: Preserves streaming payloads, header validation, and response signatures, passing incoming requests directly to the secondary LiteLLM proxy port.

**Backend targets dispatched by the router** (all resolve through LiteLLM on port 4000):

| Model | Classifier | Premium backend | Fallback | Context Length |
|:---|---:|:---|:---|:---|
| `llm-routing-auto-free` | ✅ | — | LiteLLM with classified tier | 262K |
| `llm-routing-auto-agy` | ✅ | agy (gated: reasoning → gemini-3.8-flash, advanced → gemini-3.8-flash → claude-opus-4.6) | LiteLLM with classified tier | 262K |
| `llm-routing-auto-ollama` | ✅ | Ollama (gated: reasoning & advanced → ollama-deepseek-v4-pro, complex → ollama-deepseek-v4-flash, below → bypass) | LiteLLM with classified tier | 512K |
| `llm-routing-auto-agy-ollama` | ✅ | agy → Ollama (gated: reasoning/advanced/complex) | LiteLLM with classified tier | 512K |
| `llm-routing-agy` | ❌ | agy (Gemini/Claude) — unconditional | LiteLLM agent-advanced-core | 1M |
| `llm-routing-ollama` | ✅ | Ollama (gated: reasoning & advanced → ollama-deepseek-v4-pro, complex & below → ollama-deepseek-v4-flash) | LiteLLM openrouter-auto | 512K |
| `local-llm` | ❌ | Pooled LAN LLM (`x570-llm` sticky 1-slot primary + `gx10-llm` concurrent overflow) | LAN-only (`x570-llm` ↔ `gx10-llm`) | 262K (262,144 tok) |
| `local-llm-vl` | ❌ | Pooled LAN Vision/OCR (`gx10-llm` primary, 500 s timeout) | LiteLLM `x570-llm-vl` only (never cloud) | 262K |
| `local-llm-hass` | ❌ | Pooled LAN Home Assistant Assist (`gx10-llm-hass` primary, thinking off) | LAN-only (`x570-llm-hass`) | 262K |
| `x570-llm` / `x570-llm-vl` / `x570-llm-hass` | ❌ | Direct x570 Strata (`:8087`, no cross-host fallback) | None (direct single-host) | 262K |
| `gx10-llm` / `gx10-llm-vl` / `gx10-llm-hass` | ❌ | Direct GX10 Basalt (`192.168.0.31:8080`, no cross-host fallback) | None (direct single-host) | 262K |
| `local-classifier` | ❌ | Local CPU llama.cpp classifier (`:8086`) | Direct local classifier | 8K (8,192 tok) |
| `local-embed` | ❌ | Local CPU embeddings (`:8083`) | Direct local embeddings | 8K |
| `local-stt` | ❌ | Local CUDA speech-to-text (`:8084`) | Direct local STT | 32K |
| `openrouter-gpt-5.6-luna` (aliases: `openrouter-gpt-5.6-luna-max`, `gpt-5.6-luna`) | ❌ | OpenRouter (`openai/gpt-5.6-luna`, max reasoning) | Direct OpenRouter | 1.05M |
| `ollama/GPT-5.6 Luna (max)` (aliases: `ollama-gpt-5.6-luna-max`, `ollama/gpt-5.6-luna`, `ollama-gpt-5.6-luna`) | ❌ | Ollama (`gpt-5.6-luna`, max reasoning) | Direct Ollama | 1.05M |
| `agent-advanced-core` | ❌ | — | LiteLLM `x570-llm` → `gx10-llm` → `ollama-deepseek-v4-pro` → `openrouter-auto` | 262K |
| `agent-reasoning-core` | ❌ | — | LiteLLM fallback chain | 262K |
| `agent-complex-core` | ❌ | — | LiteLLM fallback chain | 262K |
| `agent-medium-core` | ❌ | — | LiteLLM fallback chain | 262K |
| `agent-simple-core` | ❌ | — | LiteLLM fallback chain | 32K (32,768 tok) |

The context lengths of the `agent-*-core` tiers are the router's own limits (`ROUTER_CONTEXT_LIMITS` in `router/main.py`): the completion pre-screen rejects a longer prompt with HTTP 400, and `/v1/models` never advertises more (v0.1.94). Each tier mixes the `config.yaml` bootstrap deployment (local Qwen, 262,144) with free OpenRouter models (65,536 to 1,000,000), and LiteLLM lists a group's widest *configured* limit, which said 1,048,576 while the roster sync wrote catalog limits and 262,144 since `strata-x570` cutover.

> [!TIP]
> Model capabilities, token limits, and costs are visible in LiteLLM's Model Hub Table at `http://localhost:4000/ui/?page=model-hub-table` (or port 4000 on the gateway host).

### B. LiteLLM Proxy Gateway (`litellm/config.yaml`)
- **Version Pinning**: The LiteLLM gateway, ClickHouse, and Valkey Cache image tags are explicitly pinned in `pod.yaml` — never use `:latest`. Check available tags with `skopeo list-tags` or registry hubs before upgrading.
Orchestrates routing fallback chains, Redis caching, and telemetry callbacks:
- **`drop_params: true`**: Automatically strips unsupported arguments when transitioning to models that don't support them.
- **Request Timeouts (`300s`)**: Provides ample padding to prevent connection aborts during dynamic RAM swapping operations on the local GPU `llama-server`.
- **Local Embedding Model (`local-nomic-embed`)**: A zero-cost embedding model (`nomic-embed-text-v1.5-Q4_K_M`, ~137MB GGUF) running on llama-server. Configured in `litellm/config.yaml` with `api_base` set via `LLAMA_CLASSIFIER_URL` env var (resolved at deploy time from `.env`). Used by `vector_store_settings` for semantic cache similarity search, replacing paid OpenRouter embeddings.
- **`vector_store_settings`**: PostgreSQL-backed vector store for semantic caching, configured in `litellm/config.yaml`:
  - `store_type: "postgres"` — pgvector extension on the local PostgreSQL instance
  - `embedding_model: "local-embed"` — uses the local embedding model (no API costs)
  - `collection_name: "litellm_semantic_cache"` — stores embeddings for similarity-based cache lookups
- **Shared agy daemon isolation**: only the `llm-routing-prod` deployment namespace manages `agy-daemon.service`. Dev deployments probe the existing daemon without rewriting its unit or restarting it. Start/restore that shared host dependency separately when required.
- **Gemini delegation fallbacks**: `agy-gemini` → `local-llm` (`x570-llm` → `gx10-llm`). This chain is local-only after Gemini: no Opus, free-tier groups, Ollama, or OpenRouter fallback. `agy-opus` falls back through `agy-gemini` → `local-llm`, with no return edge from Gemini to Opus. SSE variants and other model chains remain unchanged.
- **Vision route (`local-llm-vl`)**: GX10 Basalt first (`request_timeout` 500 s, leaving the thinking-on `x570-llm-vl` fallback time inside a 600 s client budget; one retry on a connection error or 5xx, none on a timeout; 60 s deployment cooldown), then only `x570-llm-vl`, which has no fallback of its own. `local-llm-vl`, `x570-llm-vl`, and `gx10-llm-vl` all share the zero-timeout-retry policy (`tests/test_vision_retry_policy.py`). Case-document page images never leave the LAN. `tests/test_agy_fallback_policy.py` asserts the fallback closure, that every deployment in it is local, and that no default, generic `*`, context-window or content-policy fallback exists.
- **Cascading Fallback Chains** (configured in `litellm_settings.fallbacks`):
  Each tier escalates through increasingly capable free models, then the local LAN safety net (`x570-llm` → `gx10-llm`), then the paid/remote Ollama tier, and finally falls back to `openrouter-auto` (LiteLLM's internal fallback to OpenRouter `/auto`).

  ```mermaid
  graph TD
      %% Define styles
      classDef simple fill:#4F46E5,stroke:#312E81,stroke-width:2px,color:#fff;
      classDef medium fill:#7C3AED,stroke:#4C1D95,stroke-width:2px,color:#fff;
      classDef complex fill:#DB2777,stroke:#831843,stroke-width:2px,color:#fff;
      classDef reasoning fill:#EA580C,stroke:#7C2D12,stroke-width:2px,color:#fff;
      classDef advanced fill:#E11D48,stroke:#881337,stroke-width:2px,color:#fff;
      classDef premium fill:#059669,stroke:#064E3B,stroke-width:2px,color:#fff;
      classDef auto fill:#4B5563,stroke:#1F2937,stroke-width:2px,color:#fff;

      subgraph Simple["agent-simple-core Fallback Tree"]
          S[agent-simple-core]:::simple --> SM[agent-medium-core]:::medium
          SM --> SC[agent-complex-core]:::complex
          SC --> SR[agent-reasoning-core]:::reasoning
          SR --> SA[agent-advanced-core]:::advanced
          SA --> SL[x570-llm]:::local
          SL --> SO1[llm-routing-ollama]:::premium
          SO1 --> SAU[openrouter-auto]:::auto
      end

      subgraph Medium["agent-medium-core Fallback Tree"]
          M[agent-medium-core]:::medium --> MC[agent-complex-core]:::complex
          MC --> MR[agent-reasoning-core]:::reasoning
          MR --> MA[agent-advanced-core]:::advanced
          MA --> ML[x570-llm]:::local
          ML --> MO1[llm-routing-ollama]:::premium
          MO1 --> MAU[openrouter-auto]:::auto
      end

      subgraph Complex["agent-complex-core Fallback Tree"]
          C[agent-complex-core]:::complex --> CR[agent-reasoning-core]:::reasoning
          CR --> CA[agent-advanced-core]:::advanced
          CA --> CL[x570-llm]:::local
          CL --> CO1[llm-routing-ollama]:::premium
          CO1 --> CAU[openrouter-auto]:::auto
      end

      subgraph Reasoning["agent-reasoning-core Fallback Tree"]
          R[agent-reasoning-core]:::reasoning --> RA[agent-advanced-core]:::advanced
          RA --> RL[x570-llm]:::local
          RL --> RO1[llm-routing-ollama]:::premium
          RO1 --> RAU[openrouter-auto]:::auto
      end

      subgraph Advanced["agent-advanced-core Fallback Tree"]
          A[agent-advanced-core]:::advanced --> AL[x570-llm]:::local
          AL --> AO1[llm-routing-ollama]:::premium
          AO1 --> AAU[openrouter-auto]:::auto
      end
  ```

  - **`agent-simple-core`**: medium-core → complex-core → reasoning-core → advanced-core → `x570-llm` → `gx10-llm` → `ollama-deepseek-v4-pro` → `openrouter-auto`
  - **`agent-medium-core`**: complex-core → reasoning-core → advanced-core → `x570-llm` → `gx10-llm` → `ollama-deepseek-v4-pro` → `openrouter-auto`
  - **`agent-complex-core`**: reasoning-core → advanced-core → `x570-llm` → `gx10-llm` → `ollama-deepseek-v4-pro` → `openrouter-auto`
  - **`agent-reasoning-core`**: advanced-core → `x570-llm` → `gx10-llm` → `ollama-deepseek-v4-pro` → `openrouter-auto`
  - **`agent-advanced-core`**: `x570-llm` → `gx10-llm` → `ollama-deepseek-v4-pro` → `openrouter-auto`
  - **`llm-routing-ollama`** (classifier-gated proxy): `reasoning & advanced` → `ollama-deepseek-v4-pro`, `complex & below` → `ollama-deepseek-v4-flash`. Note: Ollama cooldowns are managed by the triage router internally (5-minute window on failure); during cooldown the router returns 429 immediately so LiteLLM skips to `openrouter-auto`.
  All tiers ultimately land on OpenRouter auto/free model pools or the local Speculative MoE when enabled.
*Note: Premium routing is controlled by the model name, not by the tier. `llm-routing-agy` and `llm-routing-auto-agy` trigger the agy proxy (Google/Claude via Cloud Code Assist) — but auto models only trigger agy if the classifier returns `agent-advanced-core`. `llm-routing-ollama` and `llm-routing-auto-ollama` route through Ollama.com (deepseek-v4-pro via LiteLLM's ollama_chat provider) — same gating for auto models. `llm-routing-auto-agy-ollama` chains both: agy first, then Ollama if agy is exhausted, both gated on advanced classification. The `agent-advanced-core` tier itself is a plain LiteLLM tier with no premium trigger. See §2 for the full routing table.*

### C. Valkey Caching (`redis_settings` in LiteLLM)
Connects directly to the high-performance local `valkey-cache` on port `6379`. LiteLLM transparently writes prompt-response mappings to the cache, resulting in **zero-latency completions** for exact repeat prompt structures.

### D. Semantic Cache (`vector_store_settings` in LiteLLM)
The stack also supports **semantic** (vector-similarity) caching via `vector_store_settings` in `litellm/config.yaml`:
- **Embedding Model**: Zero-cost local `nomic-embed-text-v1.5-Q4_K_M` (~137MB GGUF) running on llama-server, loaded as `local-nomic-embed` in LiteLLM. Produces 768-dimension vectors with CLS pooling.
- **Vector Store**: PostgreSQL with pgvector extension stores embeddings in the `litellm_semantic_cache` collection.
- **Cost**: Completely free — no OpenRouter API calls for embedding generation.
- **Configuration**: The nomic-embed model profile in `models.ini` (e.g., `/path/to/models.ini`) includes `embedding = true`, `pooling = cls`, and `embd-normalize = 2` for proper vector similarity search. llama-server runs with `--models-max 3` to keep the classifier (0.8B), MoE (35B), and embedding model loaded simultaneously.

---

## 5. Setup & Deployment Instructions

### Production Deployment User
For secure production deployments, the gateway services are configured to run under a dedicated, non-privileged (no sudo) service account:
- **User**: `boy`
- **Home Directory**: `/mnt/DATA/boy`
- **Security Profile**: Completely without sudo privileges (no administrative or `wheel` group privileges) to minimize container breakout risks.
- **Service Persistence**: Systemd user lingering is enabled (`loginctl enable-linger boy`) to allow the rootless services to start at boot and run persistently without active user sessions.
- **Access**: Configured for direct SSH administration via authorized public keys in `/mnt/DATA/boy/.ssh/authorized_keys`. An SSH host configuration has been added to `~/.ssh/config` so you can connect simply via `ssh boy` (and a shell shortcut alias `boy` has been added to `~/.bashrc` to quickly access the host shell).
- **Rootless Podman**: Fully configured with container subuids/subgids and a user-level Docker-compatible API socket (`podman.socket` listening at `/run/user/1002/podman/podman.sock`).

### Prerequisites
1. **Llama-Server Active**: Verify that your local user-level GPU-accelerated server is active:
   ```bash
   systemctl --user status llama-server.service
   ```
2. **Antigravity CLI (agy) installed and authenticated**: The router delegates complex tasks to the
   antigravity CLI (`agy`), which stores and refreshes OAuth tokens automatically.
   Make sure you've launched antigravity and logged in at least once:
   ```bash
   agy --print "Hello"   # Should return a response
   ```
   The binary at `~/.local/bin/agy` is mounted into the router container via hostPath.
   
   > **Note**: `agy` authenticates and silently refreshes OAuth credentials stored in
   > `~/.gemini/antigravity-cli/antigravity-oauth-token`. To verify active auth status, run:
   > ```bash
   > curl -s http://127.0.0.1:5005/health | jq .auth
   > ```

### 1. Launching the Stack
Run the startup script from the root of the repository:
```bash
./start-stack.sh              # Restart the systemd-managed Quadlet stack
./start-stack.sh --replace    # Render Quadlets, daemon-reload, and recreate the stack
                              #   (picks up ports, probes, env vars, and containers)
./start-stack.sh --full-rebuild  # Same as --replace plus rebuild the router image

# Inspect the generated systemd units and their logs
systemctl --user status llm-routing-prod-pod.service --no-pager  # or llm-routing-dev-pod.service
systemctl --user list-units 'llm-routing-*' --no-pager  # filter for dev/prod namespaces
journalctl --user -u llm-routing-prod-router.service -n 100 --no-pager  # or llm-routing-dev-router.service
```
*Note: If running for the first time, the script will prompt you for your `OpenRouter API Key`, securely saving it inside `.env` with restrictive permissions (`chmod 600`). The script also automatically generates and persists secure random secrets (`LITELLM_MASTER_KEY`, `POSTGRES_PASSWORD`, `NEXTAUTH_SECRET`, `SALT`, `ENCRYPTION_KEY`, and `ROUTER_API_KEY`) to this file on startup if they are missing, and `LITELLM_SALT_KEY` for a new, empty database ([LiteLLM salt key](docs/litellm-salt-key.md)).*

### 2. Verify Container Status
Check that all **9 application containers** in `prod-router-pod` are up and running (the tenth pod infra container is Podman-managed):
```bash
podman pod ps
podman ps --pod --filter pod=prod-router-pod
```
Your output should display:
* `valkey-cache` (Redis-compatible cache)
* `litellm-gateway` (LiteLLM proxy on :4000)
* `llm-triage-router` (FastAPI entry point on :5000)
* `postgres-db` (PostgreSQL + pgvector on :5432)
* `clickhouse-db` (ClickHouse for Langfuse v3 traces)
* `valkey-lf` (Valkey for Langfuse v3 BullMQ on :6380)
* `langfuse-web` (Langfuse v3 web UI on :3001)
* `langfuse-worker` (Langfuse v3 background job processor)
* `minio-s3` (S3-compatible storage for Langfuse v3 events on :9001/:9002)

### 3. Host agy Daemon (Systemd Service)

The router delegates complex/simple tasks to the `agy` CLI via a persistent HTTP daemon on **port 5005**.
This daemon runs as a **systemd user service** with security hardening:

```bash
# Check status
systemctl --user status agy-daemon.service --no-pager

# View live logs
journalctl --user -fu agy-daemon.service --no-pager

# Health: "health" is "ok" only after a successful live login check (agy models)
curl -s http://127.0.0.1:5005/health
```

Isolation and limits (`scripts/host_agy_daemon.py`):

- **Private HOME** `~/.local/state/agy-daemon/home`: `mcp_config.json` with no MCP servers, a PreToolUse hook
  (`host_agy_daemon.py --tool-guard`), `settings.json` (`toolPermission: always-proceed`, `useG1Credits` copied from the
  host login), and a copy of the host login. No host MCP servers, hooks, plugins or skills. Conversations persist there,
  so `--conversation` keeps working.
- **Private workspace per spawn** under `~/.local/state/agy-daemon/runs/`, removed after the run; an allowlisted
  environment (PATH, locale, identity, CA paths, `AGY_CLI_DISABLE_AUTO_UPDATE=1`).
- **Native tools** (`AGY_DAEMON_NATIVE_TOOLS`, default `sse`): only the `*-sse` / autonomous models may execute agy's
  native tools. Every other request runs with the hook in deny mode; plain completions and `/run` also use the
  tool-less workspace agent `llm-routing-plain` (`excludeDefaultComponents: true`, `tools: []`). With client tools,
  native tool calls are still intercepted and returned as OpenAI `tool_calls`, but never executed on the host.
  `none` denies native tools everywhere (breaks autonomous `*-sse` behaviour), `all` restores the legacy behaviour.
- **Exact tool arguments (Path A)**: agy's stream-json tool summary (`tool_info.parameters`) is for display only. It
  cuts every string to 512 characters plus "…" and drops keys (a `write_file` event carries only `Path`). The
  `--tool-guard` hook receives the exact tool input. For spawns that intercept tool calls it writes each call
  (`toolCall.args`, `stepIdx`) to the run's `tmp/tool-calls/` (`AGY_DAEMON_TOOL_RECORDS`) and always denies it, even
  with `AGY_DAEMON_NATIVE_TOOLS=all`. The intercepted `tool_calls` carry only those recorded arguments: the daemon
  waits up to 5 s for the record with the event's `step_index` and tool name. Without one (or with records that
  disagree) it never falls back to the summary. It fails closed with HTTP 502 (streaming: an SSE error chunk, no
  `[DONE]`), so LiteLLM falls back. It logs a warning (journal priority 4) with the tool name and, when the summary
  shows a cut string (513+ characters ending in "…", searched recursively), the key, never the value.
- **Concurrency cap** `AGY_DAEMON_MAX_CONCURRENT` (default 3) for every agy spawn; a request waits up to
  `AGY_DAEMON_QUEUE_TIMEOUT` seconds (default 120), then gets HTTP 503 (`Retry-After: 5`) so LiteLLM falls back.
- **Login refresh** serialized with `agy-run` through `~/.cache/agy-run.lock`: when the daemon copy and the host login
  both expire before the run timeout plus 5 min, agy itself refreshes the host login in a scratch HOME
  (`agy models` on a copy whose expiry is forced into the past: one token refresh and one model-list call, no model
  turn) and the result is written back atomically.
- **Live check** every `AGY_DAEMON_LIVE_CHECK_SEC` seconds (default 600, `0` disables): `agy models` in the daemon HOME.
  `/health` reports `login.state` (`verified`, `stale`, `failed`, `unverified`) separately from the token files
  (`auth`, `daemon_auth`, `refresh_token_present`).
- **systemd sandbox** (installed by `start-stack.sh` in the prod namespace): `StateDirectory=agy-daemon`,
  `WorkingDirectory=%S/agy-daemon`, `NoNewPrivileges=yes`, `PrivateTmp=yes`, `ProtectSystem=strict` with
  `ReadWritePaths=-%h/.gemini/antigravity-cli -%h/.cache`: autonomous native tools cannot write outside the state
  directory and these paths.
- **Cutover note**: conversations created before this version live in the host HOME; their IDs do not resolve in the
  daemon HOME, so an in-flight router session starts a new agy conversation once.

Dev qualification of a candidate daemon: run it on another port (for example with `systemd-run --user` and
`AGY_PORT=5016 AGY_DAEMON_STATE_DIR=~/.local/state/agy-daemon-dev`) and start the dev stack with
`AGY_DAEMON_URL=http://127.0.0.1:5016 ./start-dev.sh`; `AGY_DAEMON_URL` is passed to the router container.

### 3b. Logging Configuration

The triage router supports configurable log levels via the `LOG_LEVEL` environment variable:

| Value | Effect |
|-------|--------|
| `WARNING` (default) | Only warnings and errors — silent operation |
| `INFO` | Shows classification decisions, cache hits, proxy routing |
| `DEBUG` | Full detail including circuit breaker transitions, agy proxy attempts |

Set it in `.env`:
```bash
echo 'LOG_LEVEL=info' >> .env
```

Then redeploy (no rebuild needed):
```bash
./start-stack.sh --replace
```

The router container in `pod.yaml` defaults to `info` for operational visibility.
Uvicorn's log level follows the same env var via `${LOG_LEVEL:-warning}` in the pod args.

**Security hardening** of `agy-daemon.service` (installed by `start-stack.sh` in the `llm-routing-prod` namespace; `scripts/agy-daemon.service` is the reference copy, with `ExecStart` on `~/prod/LLM-Routing`):

| Setting | Value | Purpose |
|---|---|---|
| `StateDirectory` / `StateDirectoryMode` | `agy-daemon` / `0700` | Creates `~/.local/state/agy-daemon` (daemon HOME and run workspaces), always writable |
| `WorkingDirectory` | `%S/agy-daemon` | The daemon never runs in `$HOME` |
| `NoNewPrivileges` | `yes` | No privilege escalation via setuid/setgid |
| `PrivateTmp` | `yes` | Private `/tmp` and `/var/tmp` |
| `ProtectSystem` | `strict` | Whole file system read-only except the paths below (user units get `PrivateUsers=self` implicitly) |
| `ReadWritePaths` | `-%h/.gemini/antigravity-cli -%h/.cache` | Host login write-back after a refresh, and the `agy-run` lock |

Unit file location: `~/.config/systemd/user/agy-daemon.service`

### 4. Upgrading Production (`scripts/upgrade-prod.sh`)

Prod runs a release, never the dev clone. `scripts/upgrade-prod.sh <tag>` (default: the latest release; `--dry-run`
lists what would change) clones the tag, syncs the runtime files into `~/prod/LLM-Routing` (`.env`, `data/` and
`backups/` are never touched) and redeploys with `start-stack.sh --pull`.

Host units are restarted when their files change. `agy-daemon.service` runs `scripts/host_agy_daemon.py` on the host,
outside the pod, and keeps the code it started with (`HOST_UNITS` in the script lists the units and their files):

- Right after the sync, a unit whose script or unit file differs from the content it last started with is restarted
  (`♻️  Restarting agy-daemon.service (changed: scripts/host_agy_daemon.py)`), then checked: still active with the same
  PID 3 s later. The daemon therefore never runs old code next to new files, and it is up before the pod comes back.
- After `start-stack.sh`, a unit file it regenerated gets `systemctl --user daemon-reload` (when systemd reports
  `NeedDaemonReload=yes`) and a restart. The restart is skipped only when `start-stack.sh` restarted the unit after
  the new definition was loaded. This pass also runs when the redeploy failed, and it decides the exit status.
- The digests are kept in `~/prod/LLM-Routing/.host-units.sha256`. They advance only once a unit runs the new content
  (active and settled, or stopped), so the next run completes an upgrade that stopped or failed before that, and a
  second run of the same release restarts nothing. Without a recorded digest (first run, lost state), a unit that
  became active before its file was last written, for example after a release deployed by an older script, counts as
  changed and is restarted.
- The restart step never starts a stopped unit. `start-stack.sh` still starts `agy-daemon.service` when it is not
  running, as before, and that start loads the new files.
- The root copy `~/prod/LLM-Routing/upgrade-prod.sh`, when present, is refreshed from the release.

Releases before v0.1.91 do not restart host units: after deploying one (a rollback, for example), run
`systemctl --user restart agy-daemon.service`.

---

## 6. Verification & Testing

To test the zero-shot router classification and complete gateway execution, run this command from your host terminal:

```bash
curl -s http://127.0.0.1:5000/v1/chat/completions \
  -H "Authorization: Bearer ${ROUTER_API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llm-routing-auto-free",
    "messages": [
      {"role": "user", "content": "Write a quick hello world in Python."}
    ]
  }'
```

Check the triage classification and model cascades by viewing the router container's standard output logs:
```bash
podman logs prod-router-pod-llm-triage-router
```

---

## 7. Integrated Glassmorphic Status Dashboard

Navigate your web browser to:
👉 **`http://localhost:5000/dashboard`**

The triage router hosts a beautiful, single-pane-of-glass **Glassmorphic Status Control Panel** styled with modern vanilla CSS featuring:
* **System Status Healthchecks**: Live connection status checks via TCP sockets (Valkey, Postgres), HTTP pings (LiteLLM, Llama-server), and non-blocking asynchronous checks for Gemini OAuth token validation status.
* **Real-time Routing Metrics**: Active classification splits (simple vs complex), request logs, and processing latencies.
* **Direct Application Portals**: One-click navigation links to target web utilities (LiteLLM administration console, Langfuse telemetry console, Llama-Server playground).

### Prometheus /metrics Endpoint

The triage router also exposes a **Prometheus-format metrics endpoint** at:

👉 **`http://localhost:5000/metrics`**

This endpoint outputs plain-text metrics (`Content-Type: text/plain; version=0.0.4`) for ingestion by Prometheus, Grafana, or any Prometheus-compatible monitoring stack. Exported metrics include:

| Metric | Type | Description |
| :--- | :---: | :--- |
| `triage_requests_total` | gauge | Total number of requests processed |
| `simple_requests_total` | gauge | Number of simple requests |
| `medium_requests_total` | gauge | Number of medium requests |
| `complex_requests_total` | gauge | Number of complex requests |
| `reasoning_requests_total` | gauge | Number of reasoning requests |
| `advanced_requests_total` | gauge | Number of advanced requests |
| `cache_hits_total` | gauge | Triage cache hit count |
| `avg_triage_latency_ms` | gauge | Average triage classification latency |
| `avg_proxy_latency_ms` | gauge | Average proxy/inference latency |
| `prompt_tokens_total` | counter | Total prompt tokens processed |
| `completion_tokens_total` | counter | Total completion tokens generated |
| `circuit_breaker_google_tier` | gauge | Google breaker cooldown tier (0=open, 3=max) |
| `circuit_breaker_vendor_tier` | gauge | Vendor breaker cooldown tier (0=open, 3=max) |
| `circuit_breaker_agy_allowed` | gauge | Whether agy proxy requests are currently allowed (0/1) |
| `circuit_breaker_total_trips` | counter | Total trips across both breakers |
| `ollama_cooldown_active` | gauge | Whether Ollama is in router-side cooldown (1=active, 0=inactive) |
| `ollama_cooldown_remaining_seconds` | gauge | Seconds remaining in Ollama cooldown |

Verify the endpoint:
```bash
curl -s http://localhost:5000/metrics
```

---

## 8. Deep Observability & Tracing via Langfuse

Open the tracing console in your browser:
👉 **`http://localhost:3001`**

Self-hosted Langfuse acts as your agentic telemetry server. The LiteLLM Gateway is instrumented to automatically pipe detailed trace structures to Langfuse with no changes to client code:
* **Traced Credentials**: Automatic telemetry bootstrapping is pre-configured in `pod.yaml` with pre-defined keys:
  * Public Key: `pk-lf-gateway-token`
  * Secret Key: `sk-lf-gateway-token`
  * Host Address: `http://127.0.0.1:3001`
* **Features**: View hierarchical execution graphs, latency profiles, exact inputs/outputs, cost estimations, and performance benchmarks for simple vs complex prompt splits over time.
* **Reading traces**: LiteLLM and the router only write, so prod's `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` is an Ingestion key that Langfuse refuses for reads (403 `traces:read`). The host-side tools that read traces (`scripts/extract_prompts.py`, `extract_complex.py`, `extract_gapfill.py`, `scripts/verification/verify_canonical_endpoints.py`) use `LANGFUSE_READ_PUBLIC_KEY` / `LANGFUSE_READ_SECRET_KEY` from `.env` when both are set (a Viewer key), else the main pair (`scripts/langfuse_read_auth.py`). The read pair is never copied into `effective.env`, so no container holds it.

### Web Console & Dashboard Directory

For convenient access, the unified stack binds all dashboard controls, status checkers, and tracing endpoints to your host's local loopback interface:

| Web Portal / Service | URL Address | Bound Port | Core Operational Purpose |
| :--- | :--- | :---: | :--- |
| **System Control Dashboard** | [http://localhost:5000/dashboard](http://localhost:5000/dashboard) | `5000` | Real-time health-checks, triage stats, cache hits, and navigation shortcuts. |
| **Langfuse Monitoring UI** | [http://localhost:3001](http://localhost:3001) | `3001` | Nested spans, detailed trace logs, latency tracking, and cost analysis. |
| **LiteLLM Admin Console** | [http://localhost:4000/ui](http://localhost:4000/ui) | `4000` | Gateway fallback configurations, models inventory, and active proxy stats. |
| **Llama-Router GPU UI** | [http://localhost:8083](http://localhost:8083) | `8083` | On-demand llama.cpp GPU UI + live CPU `local-embed` embeddings endpoint. |
| **x570 LLM API (`strata-x570`)** | [http://localhost:8087/health](http://localhost:8087/health) | `8087` | Primary x570 GPU Strata endpoint (`https://x570-llm.vendeuvre.lan`, served model `x570-llm`). |
| **GX10 LLM API (`basalt`)** | [http://192.168.0.31:8080/health](http://192.168.0.31:8080/health) | `8080` | GX10 Basalt endpoint (`https://gx10-llm.vendeuvre.lan`, served model `gx10-llm`). |
| **Llama-Classifier API** | [http://localhost:8086/health](http://localhost:8086/health) | `8086` | Dedicated local CPU classifier endpoint (`local-classifier`). |
| **Minio S3 Console** | [http://localhost:9001](http://localhost:9001) | `9001` | S3-compatible object storage browser (Langfuse v3 event upload target). |
| **ClickHouse HTTP** | [http://localhost:8123](http://localhost:8123) | `8123` | ClickHouse HTTP interface (Langfuse v3 trace/observation storage). |
| **Host agy Daemon** | [http://127.0.0.1:5005/run](http://127.0.0.1:5005/run) | `5005` | Host-side PTY execution bridge for `agy` CLI proxy routes. Runs as a systemd user service (`agy-daemon.service`) with security hardening. |

---

## 8b. Minio S3 — Langfuse v3 Event Storage

Langfuse 3.x requires an **S3-compatible object store** for event upload persistence. The stack includes a self-hosted **Minio** server running as the 10th container in the pod.

### Why Minio?

| Component | Storage Role |
|-----------|-------------|
| **PostgreSQL** | Metadata — users, projects, API keys, model prices |
| **ClickHouse** | Traces & observations — high-volume OLAP analytics |
| **Minio S3** | Event payloads — raw LLM request/response bodies |
| **Valkey-LF** | Job queues — BullMQ for background processing |

Without Minio, Langfuse v3 **will not start** — it validates S3 connectivity at boot via the `LANGFUSE_S3_EVENT_UPLOAD_*` environment variables.

### Configuration

> [!WARNING]
> Minio credentials are auto-generated by `start-stack.sh` and injected via `.env` placeholders. You **must not** hardcode credentials in `pod.yaml`.

| Env Var | Value |
|----------|-------|
| `LANGFUSE_S3_EVENT_UPLOAD_BUCKET` | `langfuse-events` |
| `LANGFUSE_S3_EVENT_UPLOAD_ENDPOINT` | `http://127.0.0.1:9002` |
| `LANGFUSE_S3_EVENT_UPLOAD_ACCESS_KEY_ID` | `<generated>` (from `MINIO_USER_PLACEHOLDER`) |
| `LANGFUSE_S3_EVENT_UPLOAD_SECRET_ACCESS_KEY` | `<generated>` (from `MINIO_PASSWORD_PLACEHOLDER`) |
| `S3_FORCE_PATH_STYLE` | `true` |

Minio runs on ports **9001** (web console) and **9002** (S3 API). Default credentials (`minioadmin` / `minioadmin`) are only meant for local/dev setups. The image tag is pinned in `pod.yaml` and upgraded periodically.

### Health Check

MinIO's health is monitored using its native structured endpoints `/minio/health/live` (liveness) and `/minio/health/ready` (readiness) on port 9002:

> [!IMPORTANT]
> When deploying to staging or production, ensure that custom auto-generated credentials from `start-stack.sh` are configured (rather than any default credentials), and ensure the deployment's probes and S3 configurations are updated to reference these values.

```yaml
livenessProbe:
  httpGet:
    path: /minio/health/live
    port: 9002
readinessProbe:
  httpGet:
    path: /minio/health/ready
    port: 9002
```

---

## 9a. agy Proxy Integration (Session-Aware 3-Tier Fallback)

The router includes an **agy proxy** layer that delegates premium tasks to the antigravity CLI
(`agy --print`). This provides access to Gemini 3.5 Flash and Claude models using your Google
AI Pro subscription via the Cloud Code Assist API.

### Triage Triggers

The agy proxy is invoked for two routing modes (see §2 for full table):

- **`llm-routing-agy`** — direct: skips classifier, goes straight to agy
- **`llm-routing-auto-agy`** — auto: classifier runs, agy triggered only if classified as `agent-advanced-core`

All other models (`agent-simple-core`, `agent-medium-core`, `agent-complex-core`,
`agent-reasoning-core`, `agent-advanced-core`, `llm-routing-auto-free`, etc.) bypass agy and route
directly to LiteLLM.

This design preserves the limited daily Cloud Code Assist quota (see below) for the most demanding
reasoning tasks that benefit from Gemini/Claude, while all other development tasks go through the
cost-free OpenRouter fallback chain.

Routing flow (via `llm-routing-agy` and `llm-routing-auto-agy`):
```
llm-routing-agy         → agy proxy (Gemini/Claude) → fallback LiteLLM
llm-routing-auto-agy    → classifier → if advanced: agy proxy → fallback LiteLLM
                          if other tier: LiteLLM directly
```

### Authentication: Antigravity OAuth Token

`agy` stores and silently refreshes active OAuth session credentials in
`~/.gemini/antigravity-cli/antigravity-oauth-token`.

The router and LiteLLM load credentials directly from this file (mounted inside the container
at `/config/gemini_auth/antigravity-cli/antigravity-oauth-token`).

Authentication flow (from `cli.log`):
1. `Print mode: checking token / performing silent refresh`
2. `OAuth: authenticated successfully as user@gmail.com`

The router container mounts `~/.gemini` to `/root/.gemini` (and `/config/gemini_auth`) and the `agy` binary from
`~/.local/bin/agy` to `/usr/local/bin/agy` via hostPath.

### Quota Architecture: Single Shared Daily Bucket

All models accessed through `agy --print` share a **single daily quota** on the Cloud Code Assist
API endpoint (`daily-cloudcode-pa.googleapis.com/v1internal:loadCodeAssist`). When this quota is
exhausted, all model tiers fail until the daily reset.

```
Cloud Code Assist API ← Shared daily quota ← agy --print (any model)
```

The model override env var (`CASCADE_DEFAULT_MODEL_OVERRIDE`) allows switching between Gemini and
Claude backends, but they all draw from the same Cloud Code Assist quota bucket.

### Session Continuation via `--conversation`

The proxy maintains conversation continuity across tier switches and subsequent requests:

1. **First call**: `agy --print "prompt"` → creates conversation, stores ID in cache
2. **Tier switch**: `agy --conversation <id> --print "prompt"` (with model override)
   → continues same conversation with different model
3. **Subsequent calls**: `agy --conversation <id> --print "next prompt"` → preserves context

A session ID is derived from a hash of the message history fingerprint, ensuring requests from
the same goose conversation reuse the same agy conversation.

### Architecture: 2-Tier Fallback Chain

```
Tier 1: agy --print (Default)                → Gemini 3.5 Flash (Cloud Code Assist quota)
        ↓ (quota exhausted / fail)
Tier 2: CASCADE_DEFAULT_MODEL_OVERRIDE=      
        claude-opus-4-6@default               → Claude Opus 4.6 (Premium Anthropic Tier)
        ↓ (all agy tiers exhausted)
Tier 3: LiteLLM Gateway Fallback Chain        → OpenRouter Dynamic Free / Kimi K2.6 → Local speculative MoE Qwen
```

### Quota Detection

`agy` returns `exit code 0` with **empty stdout and empty stderr** when the daily quota is
exhausted. The error is written to the `cli.log` file, not to stderr. Proxy detection:
1. Checks `returncode == 0` and `stdout == ""` and `stderr == ""`
2. Optionally verifies `cli.log` for `RESOURCE_EXHAUSTED`/`code 429` markers
3. Falls through to LiteLLM tier

### Deployment

Additional mounts required in `pod.yaml`:
```yaml
- name: agy-bin              # hostPath: ~/.local/bin
  mountPath: /usr/local/bin/agy
  subPath: agy
- name: gemini-secrets       # hostPath: ~/.gemini (same as OAuth mount)
  mountPath: /root/.gemini   # agy expects config at ~/.gemini
```

### Model Identifiers (found in agy binary)

| Model | Env Var Value | Backend |
|-------|---------------|---------|
| Gemini 3.5 Flash | - | Cloud Code Assist (default) |\n| Claude Opus 4.6 | - | Vendor (Anthropic) premium tier |\n| Claude Sonnet 4.6 | - | Vendor (Anthropic) mid tier |\n| GPT-OSS 120B | - | Vendor (OpenAI) low tier |

### Verification

```bash
# Test Gemini tier
agy --print "Hello"

# Test Claude model override
CASCADE_DEFAULT_MODEL_OVERRIDE=claude-opus-4-6@default agy --print "Hello"

# Test session continuation
agy --print "First message"                    # creates conversation
# agy stores conversation ID in cache/last_conversations.json
agy --conversation <id> --print "Follow-up"    # continues same session

# Run the full tier test suite
python3 tests/test_agy_tiers.py
```

### 9b. Streaming & Concurrency Optimizations

To support production agentic environments (such as `goose-cli` or similar tools) that require low-latency streaming and high concurrent throughput, the following components were introduced:

#### 1. Real-Time NDJSON Streaming Bridge for `agy` Response
To support low-latency streaming for agent clients (such as `goose-cli`, `hermes`, etc.) while completely bypassing Linux kernel CLI argument length limits (`MAX_ARG_STRLEN` = 128 KB), `host_agy_daemon.py` executes `agy --input-format stream-json --output-format stream-json`.
* Prompts are streamed directly via standard input (`stdin`) as NDJSON user turn messages (`{"event": "user", "message": {"content": prompt}}`), supporting full million-token context windows.
* Output events are emitted progressively over `stdout` line by line as NDJSON `step_update` chunks (`text_delta`).
* The host daemon directly transforms these chunks into OpenAI Server-Sent Events (SSE) `chat.completion.chunk` events and delivers exact token counts (`input_tokens`, `output_tokens`) from the `result` event. Tool calling is emulated cleanly with schema injection and negative execution constraints.

#### 2. Parallel Classification Slots (Lock-Free)
To maximize throughput under concurrent queries, `llama-server` is configured with parallel processing slots (`--parallel` in `models.ini`, optimal value: To Determine).
* The sequential `classification_lock` in `router/main.py` has been removed.
* Triage queries are processed concurrently by the fast local routing model.
* Fast local memory caching is retained to bypass inference for exact repeat prompts.

#### 3. Custom Memory Endpoint Proxy & MCP Server
To allow Goose (and other agents) to store, list, and delete persistent preference/factual memories, we implemented a custom memory stack:
* **Triage Router Memory Proxy**: Exposes a catch-all route `@app.api_route("/v1/memory{path:path}", methods=["GET", "POST", "DELETE", "PUT", "PATCH"])` in `router/main.py` that intercepts memory calls, enforces client authentication, and proxies them to the LiteLLM gateway (port 4000) using the securely-loaded `LITELLM_MASTER_KEY` authorization.
* **Memory MCP Bridge Server**: Created a custom stdio MCP server in [memory_mcp.py](https://github.com/sheepdestroyer/LLM-Routing/blob/main/router/memory_mcp.py) that exposes the `rememberMemory`, `retrieveMemories`, and `removeSpecificMemory` tools. The script proxies these commands directly to `http://localhost:5000/v1/memory`.
* **Goose Integration**: The built-in memory extension is disabled in `~/.config/goose/config.yaml` and replaced with the `litellm-memory` custom command-line extension running our bridge server.

#### 4. Custom Audio Endpoint Proxy
To support speech-to-text (STT) and text-to-speech (TTS) pipelines across agent clients, the router proxies audio endpoints:
* **Triage Router Audio Proxy**: Exposes `@app.api_route("/v1/audio{path:path}", methods=["GET", "POST", "DELETE", "PUT", "PATCH"])` and `@app.api_route("/audio{path:path}")` in `router/main.py`, requiring Bearer token client authentication, applying iterative path traversal sanitization, and forwarding audio payloads to upstream inference backends (such as `whisper-server` or LiteLLM).

#### 5. Dataset Visualizer & Human Annotation Auth
For dataset inspection and classification model fine-tuning:
* **Visualizer UI**: Served at `/visualizer` (`router/static/visualizer.html`), allowing human reviewers to review prompts, inspect classifier predictions, and assign gold-standard tier labels with semantic, accessible buttons.
* **Authenticated Annotation Saving**: `@app.post("/dashboard/save-annotations")` requires client authentication (`_authenticate_client_request`). The visualizer frontend extracts authentication tokens safely from `localStorage` or URL query parameters with decoupled `try...catch` blocks resilient to sandboxed `<iframe>` environments, asserting HTTP status codes to prevent silent save failures.

## 9c. Ollama Proxy Integration (via LiteLLM ollama_chat)

The router supports paid Ollama.com models through LiteLLM's native `ollama_chat` provider.
LiteLLM calls `https://api.ollama.com/api/chat` with Bearer authentication using the
`OLLAMA_API_KEY` environment variable.

### Available Models

| Model | Ollama tag | Purpose |
|-------|-----------|---------|
| `ollama-deepseek-v4-pro` | `deepseek-v4-pro` | Primary paid tier — 1.6T parameter reasoning & advanced model |
| `ollama-deepseek-v4-flash` | `deepseek-v4-flash` | Lightweight paid tier — fast complex & below model |

Additional Ollama.com models can be added to `litellm/config.yaml` using the same
`ollama_chat/` prefix pattern.

### Fallback and Cooldown Behavior

To prevent cascading fallback loops where a rate-limited Ollama backend repeatedly receives requests from different tiers, the **Triage Router manages Ollama cooldowns internally** rather than relying on LiteLLM's deployment cooldown mechanism (which is unreliable for single-deployment model groups in Community Edition).

The cooldown mechanism works as follows:

1. **Failure Detection**: When calls to `ollama-deepseek-v4-pro` or `ollama-deepseek-v4-flash` fail (due to rate limiting, 429/502/503 errors, or connection issues), the failure is caught by the Triage Router.
2. **Router-Side Cooldown Activation**: The Triage Router activates an internal **5-minute cooldown** (configurable via `OLLAMA_COOLDOWN_SECONDS` env var). During this window, subsequent requests targeting the Ollama backend are immediately short-circuited (either rejected or redirected) to prevent downstream Ollama backend calls.
3. **Direct / Fallback Requests (`llm-routing-ollama`)**:
   - During cooldown, the Triage Router returns an HTTP `429` immediately.
   - LiteLLM receives this 429, skips `llm-routing-ollama` in the fallback chain, and cascades directly to `openrouter-auto`.
4. **Auto-Routing Requests (`llm-routing-auto-ollama` or `llm-routing-auto-agy-ollama`)**:
   - During cooldown, the Triage Router silently falls back to the original classified free tier model (e.g., `agent-advanced-core`), querying LiteLLM for a free model.

### Routing Modes

| Model | Behavior |
|-------|----------|
| `llm-routing-ollama` | **Gated direct**: runs classifier, routes reasoning & advanced → `ollama-deepseek-v4-pro`, complex & below → `ollama-deepseek-v4-flash` |
| `llm-routing-auto-ollama` | **Gated auto**: runs classifier, reasoning & advanced → `ollama-deepseek-v4-pro`, complex → `ollama-deepseek-v4-flash`, below → bypasses Ollama to LiteLLM free tiers |
| `llm-routing-auto-agy-ollama` | **Gated chained**: runs classifier, tries agy first (advanced/reasoning only) then chains to Ollama if agy is exhausted; for complex tasks, it goes straight to Ollama (flash) |

For auto-routing modes, the Triage Router handles failures by silently falling back to the classified free tier cascade. For direct requests to `llm-routing-ollama`, the router returns `429` immediately during cooldown, allowing LiteLLM to skip this model group and cascade to `openrouter-auto`. The cooldown status is visible via the `/metrics` endpoint (`ollama_cooldown_active` and `ollama_cooldown_remaining_seconds` gauges).

## 9d. Live Stack Tier Testing & Verification

The repository includes an automated integration script to test the 5-tier intent routing pipeline on the live gateway stack:
* **Location**: [verify_reasoning_tiers.py](https://github.com/sheepdestroyer/LLM-Routing/blob/main/scripts/verification/verify_reasoning_tiers.py)

This script acts as an end-to-end routing smoke test by sending five sequential chat completion requests (from simple to advanced prompt complexities) to the gateway's `llm-routing-auto-free` auto-triage route, verifying that:
1. The gateway successfully routes the prompt to the expected LiteLLM model group or provider.

## 9e. Home Assistant Integration & Responses API Support

LLM-Routing provides full compatibility with Home Assistant's `openai_conversation` official integration, supporting both legacy Chat Completions (`/v1/chat/completions`) and the OpenAI Responses API (`/v1/responses` and `/responses`).

### Configuration in Home Assistant
* **Base URL**: `https://llm-routing.vendeuvre.lan/v1` (or direct `https://litellm.vendeuvre.lan/v1`) (Production) or `https://llm-routing.dev.vendeuvre.lan/v1` (Dev)
* **API Key**: Any valid LiteLLM key or master key
* **Supported Models for Home Assistant**:
  * `local-llm-hass` (Recommended: pooled LAN Assist model with thinking disabled — GX10 primary + x570 failover)
  * `local-llm` (Pooled LAN chat model — sticky x570 primary + GX10 overflow)
  * `local-stt` (Local CUDA speech-to-text)
  * `llm-routing-auto-free` (Automatic complexity classification across free tiers)

### Responses API & Tools Compatibility
* **Endpoints**: Exposed on both `POST /v1/responses` and `POST /responses`.
* **Home Location Lookup**: `client.responses.create` calls issued during HA configuration using `local-llm-hass` succeed without `Invalid model name` errors.
* **Assist Tools / Function Calling**: Fully supported. Home Assistant tool definitions (`HassTurnOn`, `HassTurnOff`, custom intent schemas) are correctly formatted and returned as `function_call` output items.
* **Code Interpreter**: Supported; request/response events pass through to compatible backends without schema rejection.
* **Web Search**: Passed through gracefully to backends supporting web search; local models return informative responses if search capability is not enabled on the underlying model.
2. The responses are returned successfully with acceptable latency.

### How to Run

Ensure the container stack is deployed and healthy:
```bash
./start-stack.sh
```

Execute the verification script:
```bash
./scripts/verification/verify_reasoning_tiers.py
```

### Canonical Endpoint Verification

A comprehensive endpoint health check that validates all services across both prod and dev environments:

```bash
# Prod (default)
python scripts/verification/verify_canonical_endpoints.py

# Dev
python scripts/verification/verify_canonical_endpoints.py --dev
```

Tests cover:

| Section | Endpoints |
|---------|-----------|
| Router API | `/v1/models`, `/metrics`, `/dashboard`, `/api/dashboard-stats`, `/visualizer`, `/dashboard/save-annotations`, `/v1/memory/*`, `/v1/audio/*` |
| LiteLLM | Local `/health/liveness`, `/health/readiness`, `/v1/models`; canonical `https://litellm.<host>/ui/` |
| Langfuse | Local `/api/public/health`, `/`; canonical `https://langfuse.<host>/` |
| llama.cpp | Canonical `https://llama.<host>/health` |
| Infrastructure | MinIO `/minio/health/live`, ClickHouse `/ping` |
| E2E chat | 3 completions through triage router |
| LiteLLM direct | 1 completion directly to LiteLLM |
| Canonical URLs | 7 GET + 1 POST through public HTTPS (graceful DNS skip) |

Requires `PUBLIC_BASE_URL` in `.env` for canonical URL tests (defaults to `https://llm-routing.vendeuvre.lan`). The router derives clean service URLs from its host: `https://litellm.<host>/ui/`, `https://langfuse.<host>/`, and `https://llama.<host>/health`. Dev `.env.dev` overlays the base `.env` during `--dev` verification (defaulting to `PUBLIC_BASE_URL="https://llm-routing.dev.vendeuvre.lan"`). The dev local-model safety net uses host-networked local listeners: `LLAMA_CLASSIFIER_URL=http://127.0.0.1:8086/v1`, `LLAMA_SERVER_URL=http://127.0.0.1:8083`, `X570_LLM_URL=http://127.0.0.1:8087`, and `GX10_LLM_URL=http://192.168.0.31:8080`; it must not depend on TLS-terminated dev or production hostnames.

## Environment-isolated Quadlet deployment

Dev and production use distinct Quadlet namespaces because generated systemd
unit names are global within the user manager. Dev renders units under
`~/.config/containers/systemd/llm-routing-dev/` and uses
`llm-routing-dev-pod.service`; production uses
`~/.config/containers/systemd/llm-routing-prod/` and
`llm-routing-prod-pod.service`. Their pod/container names, ports, data roots,
and rendered configuration remain separate. Unless overridden explicitly,
`DATA_ROOT` is `${WORKDIR}/data`; because dev and production run from separate
`~/dev/` and `~/prod/` worktrees, their persistent data and rendered configs are
also physically separate.

The deployment script writes the fully merged environment (base `.env` followed
by the optional `.env.dev` overlay) to `${DATA_ROOT}/effective.env`. The router
and LiteLLM containers source this generated file, so dev-only URLs, ports, and
other overrides reach the containers without modifying the production `.env`.
The generated file is owner-only and is never committed.

## 10. Performance Benchmarks

Through our local benchmarks, the following performance characteristics have been achieved:

| Triage Evaluation Layer | Latency Footprint | Hardware Offload | Efficiency Ratio |
| :--- | :---: | :---: | :---: |\n| **Cold-Run Triage** (First query) | To Determine | Dynamic HF Download | Includes GGUF fetch & initialization |
| **Warm-Run Triage** (Local inference) | To Determine | To Determine | To Determine |
| **Triage Cache Hit** (Repeat query) | **0.0 ms** | RAM In-Memory TTL | Infinite speedup, zero backend requests |
| **Valkey Gateway Cache Hit** | **< 10 ms** | Valkey RAM Cache | Zero provider cost, immediate response |

## 11. NotebookLM Companion Knowledge Base

This project is supported by a dedicated NotebookLM companion notebook:
* **Notebook Name:** `LLM-Routing-KB`
* **Notebook ID:** llm-triage-gateway
* **URL:** [LLM-Routing-KB](https://notebooklm.google.com/notebook/826cbd87-7969-4b0e-a38e-5517b5ab7d28)

This notebook contains a comprehensive semantic index of the system architecture, LiteLLM cascades, Langfuse telemetry pipelines, local model configurations, and integration guides. Agents and developers can query this notebook via the `notebooklm` MCP tools (e.g., using `notebook_ask` with `notebook_id: "llm-triage-gateway"`) to retrieve structured knowledge, check pitfalls, or get implementation examples for this gateway stack.
