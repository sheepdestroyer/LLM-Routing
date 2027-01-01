#!/bin/bash
set -euo pipefail

# Usage:
#   ./start-stack.sh              → Restart existing pod (fast, preserves logs)
#   ./start-stack.sh --replace    → Graceful stop + clean ports + redeploy pod
#                                    (for pod.yaml changes: ports, probes, env vars)
#   ./start-stack.sh --full-rebuild → Same as --replace + rebuild router image
#                                      (for router/Dockerfile changes)

# Set working directory
WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$WORKDIR"

show_help() {
    echo "Usage:"
    echo "  ./start-stack.sh                   → Restart existing pod (fast, preserves logs)"
    echo "  ./start-stack.sh --replace         → Stop, clean up zombie ports, and recreate/redeploy pod"
    echo "  ./start-stack.sh --pull            → Pull triage router image from GHCR (auto-detecting .release_version tag or :latest) and redeploy pod"
    echo "  ./start-stack.sh --full-rebuild    → Rebuild custom router image locally and recreate/redeploy pod"
    echo "  ./start-stack.sh --stop | --down   → Stop pod, tear down containers, and clean up ports"
    echo "  ./start-stack.sh --help | -h       → Show this help message and exit"
}

escape_env_val() {
    local val="$1"
    val="${val//\\/\\\\}"
    val="${val//\"/\\\"}"
    val="${val//\$/\\\$}"
    val="${val//\`/\\\`}"
    printf '%s\n' "$val"
}


if [ $# -gt 1 ]; then
    echo "❌ Error: Too many arguments supplied (expected at most 1, got $#)"
    show_help
    exit 1
fi

PULL_MODE=false
FULL_REBUILD=false
REPLACE_MODE=false
STOP_MODE=false
if [ "${1:-}" = "--pull" ]; then
    PULL_MODE=true
elif [ "${1:-}" = "--full-rebuild" ]; then
    FULL_REBUILD=true
elif [ "${1:-}" = "--replace" ]; then
    REPLACE_MODE=true
elif [ "${1:-}" = "--stop" ] || [ "${1:-}" = "--down" ]; then
    STOP_MODE=true
elif [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then
    show_help
    exit 0
elif [ -n "${1:-}" ]; then
    echo "❌ Error: Unknown argument '${1}'"
    show_help
    exit 1
fi



ENV_FILE="${WORKDIR}/.env"

# Ensure the env file exists and has secure permissions (owner read/write only)
touch "$ENV_FILE"
chmod 600 "$ENV_FILE"

# 1. Load or prompt for OpenRouter API Key
if [ -f "$ENV_FILE" ]; then
    set -a
    source "$ENV_FILE"
    set +a
fi

# Load optional dev-environment overlay (set DEV_ENV_FILE before calling this script)
# ENV_OVERLAY_FILE records which overlay was applied, so output can name where a value lives.
ENV_OVERLAY_FILE=""
if [ -n "${DEV_ENV_FILE:-}" ] && [ -f "$DEV_ENV_FILE" ]; then
    ENV_OVERLAY_FILE="$DEV_ENV_FILE"
    set -a
    source "$DEV_ENV_FILE"
    set +a
elif [[ "$WORKDIR" =~ /dev/ ]] && [ -f "${WORKDIR}/.env.dev" ]; then
    echo "ℹ️  Development worktree detected (${WORKDIR}); automatically applying .env.dev overlay."
    ENV_OVERLAY_FILE="${WORKDIR}/.env.dev"
    set -a
    source "${WORKDIR}/.env.dev"
    set +a
fi

# Quadlet namespace is environment-specific. This prevents dev and prod from
# sharing rendered files or generated systemd unit names.
QUADLET_NAMESPACE="${QUADLET_NAMESPACE:-llm-routing-prod}"
if [[ ! "$QUADLET_NAMESPACE" =~ ^[a-z0-9][a-z0-9-]*$ ]]; then
    echo "❌ Error: QUADLET_NAMESPACE must contain only lowercase letters, digits, and hyphens" >&2
    exit 1
fi
export QUADLET_NAMESPACE
QUADLET_DIR="${HOME}/.config/containers/systemd/${QUADLET_NAMESPACE}"

# Port assignments — read from env (set by .env or .env.dev) with prod defaults
POD_NAME="${POD_NAME:-prod-router-pod}"
ROUTER_PORT="${ROUTER_PORT:-5000}"
LITELLM_PORT="${LITELLM_PORT:-4000}"
LANGFUSE_WEB_PORT="${LANGFUSE_WEB_PORT:-3001}"
LANGFUSE_WORKER_PORT="${LANGFUSE_WORKER_PORT:-3030}"
POSTGRES_PORT="${POSTGRES_PORT:-5432}"
VALKEY_CACHE_PORT="${VALKEY_CACHE_PORT:-6379}"
VALKEY_LF_PORT="${VALKEY_LF_PORT:-6380}"
CLICKHOUSE_HTTP_PORT="${CLICKHOUSE_HTTP_PORT:-8123}"
CLICKHOUSE_TCP_PORT="${CLICKHOUSE_TCP_PORT:-9000}"
CLICKHOUSE_INTERSERVER_PORT="${CLICKHOUSE_INTERSERVER_PORT:-9009}"
MINIO_S3_PORT="${MINIO_S3_PORT:-9002}"
MINIO_CONSOLE_PORT="${MINIO_CONSOLE_PORT:-9001}"
if [ -z "${ROUTER_IMAGE:-}" ]; then
    if [ -f "${WORKDIR}/.release_version" ]; then
        rel_ver="$(cat "${WORKDIR}/.release_version" | tr -d ' \n\r')"
        ROUTER_IMAGE="ghcr.io/sheepdestroyer/llm-routing:${rel_ver}"
    elif command -v git >/dev/null 2>&1 && git -C "${WORKDIR}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
        rel_ver="$(git -C "${WORKDIR}" describe --tags --abbrev=0 2>/dev/null || echo "")"
        if [ -n "$rel_ver" ]; then
            ROUTER_IMAGE="ghcr.io/sheepdestroyer/llm-routing:${rel_ver}"
        else
            echo "❌ Error: Could not determine release version tag (no .release_version file or git tags found in ${WORKDIR})" >&2
            exit 1
        fi
    else
        echo "❌ Error: Could not determine release version tag (no .release_version file or git worktree found in ${WORKDIR})" >&2
        exit 1
    fi
fi
DATA_ROOT="${DATA_ROOT:-${WORKDIR}/data}"

# Guard against environment contamination
if [ "$QUADLET_NAMESPACE" = "llm-routing-prod" ] && [[ "$DATA_ROOT" =~ /dev/ ]]; then
    echo "❌ Error: Production namespace (llm-routing-prod) cannot use a development data directory ($DATA_ROOT)." >&2
    echo "   Production must be deployed from ~/prod/LLM-Routing." >&2
    exit 1
fi

if [ "$QUADLET_NAMESPACE" = "llm-routing-dev" ] && [[ "$DATA_ROOT" =~ /prod/ ]]; then
    echo "❌ Error: Development namespace (llm-routing-dev) cannot use a production data directory ($DATA_ROOT)." >&2
    exit 1
fi

if [[ "$WORKDIR" =~ /dev/ ]] && [ "$QUADLET_NAMESPACE" = "llm-routing-prod" ] && [ "${ALLOW_PROD_IN_DEV:-false}" != "true" ]; then
    echo "❌ Error: Refusing to start production stack ($POD_NAME / $QUADLET_NAMESPACE) from dev worktree ($WORKDIR)." >&2
    echo "   Use DEV_ENV_FILE=.env.dev or deploy from ~/prod/LLM-Routing." >&2
    exit 1
fi

export POD_NAME ROUTER_PORT LITELLM_PORT LANGFUSE_WEB_PORT LANGFUSE_WORKER_PORT POSTGRES_PORT VALKEY_CACHE_PORT VALKEY_LF_PORT CLICKHOUSE_HTTP_PORT CLICKHOUSE_TCP_PORT CLICKHOUSE_INTERSERVER_PORT MINIO_S3_PORT MINIO_CONSOLE_PORT ROUTER_IMAGE DATA_ROOT LLAMA_CLASSIFIER_URL LLAMA_SERVER_URL X570_LLM_URL X570_LLM_REPLICA_URLS X570_LLM_MAX_INPUT_TOKENS GX10_LLM_URL LOCAL_STRATA_URL STRATA_SERVER_URL

# Ensure local volume directories exist on the host for Podman mounts
mkdir -p "${DATA_ROOT}/valkey-data" "${DATA_ROOT}/postgres-data" "${DATA_ROOT}/langfuse-data" "${DATA_ROOT}/clickhouse-data" "${DATA_ROOT}/redis-lf-data" "${DATA_ROOT}/minio-data" "${DATA_ROOT}/datasets" "${HOME}/.local/state/google-ultra-quota"
chmod 777 "${DATA_ROOT}/clickhouse-data" 2>/dev/null || true


# Define and export the routing domain
ROUTING_DOMAIN="${ROUTING_DOMAIN:-vendeuvre.lan}"
export ROUTING_DOMAIN

# Derive public/local base URLs from env/config with sensible defaults, removing trailing slash
PUBLIC_BASE_URL="${PUBLIC_BASE_URL:-${BASE_URL:-${BASEURL:-https://llm-routing.${ROUTING_DOMAIN}}}}"
if [[ ! "$PUBLIC_BASE_URL" =~ ^https?:// ]]; then
    PUBLIC_BASE_URL="https://${PUBLIC_BASE_URL}"
fi
PUBLIC_BASE_URL="${PUBLIC_BASE_URL%/}"
LOCAL_BASE_URL="${LOCAL_BASE_URL:-http://localhost:${ROUTER_PORT}}"
LOCAL_BASE_URL="${LOCAL_BASE_URL%/}"
export PUBLIC_BASE_URL LOCAL_BASE_URL

# Containers source this generated file, not the production .env bind mount.
# This preserves the .env + optional .env.dev overlay inside each container.
EFFECTIVE_ENV_FILE="${DATA_ROOT}/effective.env"
export EFFECTIVE_ENV_FILE

# Ensure openssl is installed if we need to generate passwords/keys
if [ -z "${POSTGRES_PASSWORD:-}" ] || [ -z "${NEXTAUTH_SECRET:-}" ] || [ -z "${SALT:-}" ] || [ -z "${ENCRYPTION_KEY:-}" ] || [ -z "${LITELLM_MASTER_KEY:-}" ] || [ -z "${ROUTER_API_KEY:-}" ] || [ -z "${MINIO_ROOT_USER:-}" ] || [ -z "${MINIO_ROOT_PASSWORD:-}" ] || [ -z "${LANGFUSE_INIT_USER_PASSWORD:-}" ] || [ -z "${REDIS_AUTH:-}" ] || [ -z "${CLICKHOUSE_PASSWORD:-}" ] || [ -z "${LANGFUSE_PUBLIC_KEY:-}" ] || [ -z "${LANGFUSE_SECRET_KEY:-}" ]; then
    if ! command -v openssl &>/dev/null; then
        echo "❌ Error: 'openssl' is required to generate secure random keys but was not found in PATH."
        exit 1
    fi
fi

if [ -z "${OPENROUTER_API_KEY:-}" ]; then
    if [ -t 0 ]; then
        echo "🔑 OpenRouter API Key not found."
        while [ -z "${OPENROUTER_API_KEY:-}" ]; do
            echo -n "Please enter your OpenRouter API Key (input will be hidden): "
            if ! read -rs OPENROUTER_API_KEY; then
                echo -e "\n❌ Error: Failed to read OpenRouter API Key (EOF reached). Aborting." >&2
                exit 1
            fi
            echo ""
            if [ -z "${OPENROUTER_API_KEY:-}" ]; then
                echo "❌ Error: API key cannot be empty. Please try again."
            fi
        done
        escaped_key=$(escape_env_val "$OPENROUTER_API_KEY")
        echo "OPENROUTER_API_KEY=\"$escaped_key\"" >> "$ENV_FILE"
        chmod 600 "$ENV_FILE"
        echo "✓ API key saved securely to $ENV_FILE"
    else
        echo "❌ Error: OPENROUTER_API_KEY is not set in your environment or in $ENV_FILE"
        echo "Please run this script interactively first, or create the file manually:"
        echo "  echo 'OPENROUTER_API_KEY=your_key_here' > $ENV_FILE"
        echo "  chmod 600 $ENV_FILE"
        exit 1
    fi
fi

if [ -z "${POSTGRES_PASSWORD:-}" ]; then
    echo "🔐 Generating secure POSTGRES_PASSWORD..."
    POSTGRES_PASSWORD=$(openssl rand -hex 16)
    echo "POSTGRES_PASSWORD=\"$POSTGRES_PASSWORD\"" >> "$ENV_FILE"
    chmod 600 "$ENV_FILE"
fi

# Ensure the env file exists and has secure permissions (owner read/write only)
touch "$ENV_FILE"
chmod 600 "$ENV_FILE"

gen_hex() {
    local val
    val=$(openssl rand -hex "$1" 2>/dev/null)
    local status=$?
    local expected_len=$(( $1 * 2 ))
    if [ "$status" -ne 0 ] || [ "${#val}" -ne "$expected_len" ]; then
        echo "❌ Error: Failed to generate secure random hex value of byte length $1 (openssl rand exit $status, length ${#val})." >&2
        return 1
    fi
    printf '%s' "$val"
}

gen_base64() {
    local val
    val=$(openssl rand -base64 "$1" 2>/dev/null)
    local status=$?
    if [ "$status" -ne 0 ] || [ -z "$val" ]; then
        echo "❌ Error: Failed to generate secure random base64 value of byte length $1 (openssl rand exit $status)." >&2
        return 1
    fi
    printf '%s' "$val"
}

generate_uuid() {
    local val
    val=$(gen_hex 16) || return 1
    echo "${val:0:8}-${val:8:4}-${val:12:4}-${val:16:4}-${val:20:12}"
}

if [ -z "${NEXTAUTH_SECRET:-}" ]; then
    NEXTAUTH_SECRET="$(gen_base64 32)" || exit 1
    echo "NEXTAUTH_SECRET=\"$NEXTAUTH_SECRET\"" >> "$ENV_FILE"
    echo "✓ Generated new NEXTAUTH_SECRET and saved to $ENV_FILE"
fi

if [ -z "${SALT:-}" ]; then
    SALT="$(gen_hex 32)" || exit 1
    echo "SALT=\"$SALT\"" >> "$ENV_FILE"
    echo "✓ Generated new SALT and saved to $ENV_FILE"
fi

if [ -z "${ENCRYPTION_KEY:-}" ]; then
    ENCRYPTION_KEY="$(gen_hex 32)" || exit 1
    echo "ENCRYPTION_KEY=\"$ENCRYPTION_KEY\"" >> "$ENV_FILE"
    echo "✓ Generated new ENCRYPTION_KEY and saved to $ENV_FILE"
fi

if [ -z "${LITELLM_MASTER_KEY:-}" ]; then
    rand_key="$(gen_hex 16)" || exit 1
    LITELLM_MASTER_KEY="sk-litellm-$rand_key"
    echo "LITELLM_MASTER_KEY=\"$LITELLM_MASTER_KEY\"" >> "$ENV_FILE"
    echo "✓ Generated new LiteLLM master key and saved to $ENV_FILE"
fi

if [ -z "${LITELLM_MASTER_KEY:-}" ]; then
    echo "❌ Error: LITELLM_MASTER_KEY is not set and could not be generated."
    exit 1
fi

if [ -z "${LANGFUSE_INIT_USER_PASSWORD:-}" ]; then
    LANGFUSE_INIT_USER_PASSWORD="$(gen_hex 16)" || exit 1
    echo "LANGFUSE_INIT_USER_PASSWORD=\"$LANGFUSE_INIT_USER_PASSWORD\"" >> "$ENV_FILE"
    echo "✓ Generated new LANGFUSE_INIT_USER_PASSWORD and saved to $ENV_FILE"
fi

if [ -z "${REDIS_AUTH:-}" ]; then
    REDIS_AUTH="$(gen_hex 16)" || exit 1
    echo "REDIS_AUTH=\"$REDIS_AUTH\"" >> "$ENV_FILE"
    echo "✓ Generated new REDIS_AUTH and saved to $ENV_FILE"
fi

if [ -z "${CLICKHOUSE_PASSWORD:-}" ]; then
    CLICKHOUSE_PASSWORD="$(gen_hex 16)" || exit 1
    echo "CLICKHOUSE_PASSWORD=\"$CLICKHOUSE_PASSWORD\"" >> "$ENV_FILE"
    echo "✓ Generated new CLICKHOUSE_PASSWORD and saved to $ENV_FILE"
fi

if [ -z "${ROUTER_API_KEY:-}" ]; then
    ROUTER_API_KEY="$(gen_hex 32)" || exit 1
    echo "ROUTER_API_KEY=\"$ROUTER_API_KEY\"" >> "$ENV_FILE"
    echo "✓ Generated new ROUTER_API_KEY and saved to $ENV_FILE"
fi

if [ -z "${MINIO_ROOT_USER:-}" ]; then
    rand_user="$(gen_hex 4)" || exit 1
    MINIO_ROOT_USER="minio-$rand_user"
    echo "MINIO_ROOT_USER=\"$MINIO_ROOT_USER\"" >> "$ENV_FILE"
    echo "✓ Generated new MINIO_ROOT_USER and saved to $ENV_FILE"
fi

if [ -z "${MINIO_ROOT_PASSWORD:-}" ]; then
    MINIO_ROOT_PASSWORD="$(gen_hex 16)" || exit 1
    echo "MINIO_ROOT_PASSWORD=\"$MINIO_ROOT_PASSWORD\"" >> "$ENV_FILE"
    echo "✓ Generated new MINIO_ROOT_PASSWORD and saved to $ENV_FILE"
fi

if [ -z "${LANGFUSE_PUBLIC_KEY:-}" ]; then
    if ! uuid=$(generate_uuid) || [ -z "$uuid" ]; then
        echo "❌ Error: Failed to generate LANGFUSE_PUBLIC_KEY." >&2
        exit 1
    fi
    LANGFUSE_PUBLIC_KEY="pk-lf-$uuid"
    echo "LANGFUSE_PUBLIC_KEY=\"$LANGFUSE_PUBLIC_KEY\"" >> "$ENV_FILE"
    chmod 600 "$ENV_FILE"
    echo "✓ Generated new LANGFUSE_PUBLIC_KEY and saved to $ENV_FILE"
fi

if [ -z "${LANGFUSE_SECRET_KEY:-}" ]; then
    if ! uuid=$(generate_uuid) || [ -z "$uuid" ]; then
        echo "❌ Error: Failed to generate LANGFUSE_SECRET_KEY." >&2
        exit 1
    fi
    LANGFUSE_SECRET_KEY="sk-lf-$uuid"
    echo "LANGFUSE_SECRET_KEY=\"$LANGFUSE_SECRET_KEY\"" >> "$ENV_FILE"
    chmod 600 "$ENV_FILE"
    echo "✓ Generated new LANGFUSE_SECRET_KEY and saved to $ENV_FILE"
fi

if [ -z "${OLLAMA_API_KEY:-}" ]; then
    if [ -t 0 ]; then
        echo "🔑 OLLAMA_API_KEY not found."
        while [ -z "${OLLAMA_API_KEY:-}" ]; do
            echo -n "Please enter your Ollama API Key (input will be hidden): "
            if ! read -rs OLLAMA_API_KEY; then
                echo -e "\n❌ Error: Failed to read Ollama API Key (EOF reached). Aborting." >&2
                exit 1
            fi
            echo ""
            if [ -z "${OLLAMA_API_KEY:-}" ]; then
                echo "❌ Error: API key cannot be empty. Please try again."
            fi
        done
        escaped_key=$(escape_env_val "$OLLAMA_API_KEY")
        echo "OLLAMA_API_KEY=\"$escaped_key\"" >> "$ENV_FILE"
        chmod 600 "$ENV_FILE"
        echo "✓ Ollama API key saved securely to $ENV_FILE"
    else
        echo "❌ Error: OLLAMA_API_KEY is not set in your environment or in $ENV_FILE."
        echo "Please run this script interactively first, or create the file manually:"
        echo "  echo 'OLLAMA_API_KEY=your_key_here' >> $ENV_FILE"
        echo "  chmod 600 $ENV_FILE"
        exit 1
    fi
fi

if [ -z "${CLASSIFIER_INPUT_MAX_CHARS:-}" ]; then
    CLASSIFIER_INPUT_MAX_CHARS="300"
    echo "CLASSIFIER_INPUT_MAX_CHARS=\"$CLASSIFIER_INPUT_MAX_CHARS\"" >> "$ENV_FILE"
    echo "✓ Set default CLASSIFIER_INPUT_MAX_CHARS=300 and saved to $ENV_FILE"
fi

# ── LiteLLM at-rest encryption key (LITELLM_SALT_KEY) ──
# LiteLLM encrypts what it stores in its database with LITELLM_SALT_KEY, or with the master key when
# no salt key is set, and a salt key cannot be changed in place. Both it and, for the one boot that
# re-encrypts the stored values from an older key, LITELLM_MIGRATE_FROM_MASTER_KEY reach LiteLLM only
# as Podman secrets (never effective.env, which the router reads too): scripts/litellm_secrets.py.
# A stack that has never stored anything gets a salt key from the start, so its master key can be
# rotated freely. Never on an existing database: values stored under the master key would become
# unreadable (litellm_secrets.py warns instead).
postgres_data_is_new() {
    local entries
    if [ ! -d "$1" ] || [ ! -r "$1" ] || [ ! -x "$1" ]; then
        return 1
    fi
    entries="$(ls -A "$1")" || return 1
    [ -z "$entries" ]
}

ensure_litellm_salt_key() {
    if [ -z "${LITELLM_SALT_KEY:-}" ] && [ -z "${LITELLM_MIGRATE_FROM_MASTER_KEY:-}" ] \
        && postgres_data_is_new "${DATA_ROOT}/postgres-data" \
        && ! podman secret exists "${QUADLET_NAMESPACE}-litellm-salt-key" >/dev/null 2>&1; then
        LITELLM_SALT_KEY="$(gen_hex 32)" || return 1
        echo "LITELLM_SALT_KEY=\"$LITELLM_SALT_KEY\"" >> "$ENV_FILE"
        echo "✓ Generated new LITELLM_SALT_KEY (new database) and saved to $ENV_FILE"
    fi
    export LITELLM_SALT_KEY LITELLM_MIGRATE_FROM_MASTER_KEY
}

ensure_litellm_salt_key || exit 1

# Before anything changes: refuse a salt-key state that would leave LiteLLM unable to read what it
# stored, then (re)create the secret from .env, value on stdin. --stop only stops the stack.
if ! $STOP_MODE; then
    if ! python3 "${WORKDIR}/scripts/litellm_secrets.py" apply --namespace "$QUADLET_NAMESPACE" \
        --quadlet-dir "$QUADLET_DIR" --env-file "$ENV_FILE"; then
        echo "❌ Error: LiteLLM salt-key check failed; the running stack was not changed" >&2
        exit 1
    fi
fi

# Persist only the application environment for bind-mounted container consumers.
# Quote values as shell syntax so URLs, credentials, and special characters
# survive the second `source` performed by the router/LiteLLM entrypoints.
python3 - "$EFFECTIVE_ENV_FILE" <<'PY'
import os
import shlex
import sys

# Explicit allowlist: never copy unrelated host credentials into containers. Left out on purpose:
# LITELLM_SALT_KEY and LITELLM_MIGRATE_FROM_MASTER_KEY (Podman secrets of the LiteLLM container only)
# and LANGFUSE_READ_PUBLIC_KEY / LANGFUSE_READ_SECRET_KEY (read by host-side trace tools only).
APPLICATION_ENV = {
    "CLASSIFIER_INPUT_MAX_CHARS", "CLASSIFIER_PROTOCOL", "CLICKHOUSE_HTTP_PORT", "CLICKHOUSE_PASSWORD",
    "CLICKHOUSE_TCP_PORT", "DATA_ROOT", "DECISION_BACKEND", "ENVIRONMENT", "GX10_HASS_REASONING_BUDGET_TOKENS",
    "GX10_VL_REASONING_BUDGET_TOKENS", "LANGFUSE_EXPORT_AGGREGATE_KPIS", "LANGFUSE_INIT_USER_PASSWORD",
    "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_TRACING_ENVIRONMENT", "LANGFUSE_WEB_PORT",
    "LANGFUSE_WORKER_PORT", "LLAMA_CLASSIFIER_URL", "LLAMA_SERVER_URL",
    "GX10_LLM_URL", "X570_LLM_MAX_INPUT_TOKENS", "X570_LLM_REPLICA_URLS", "X570_LLM_URL",
    "LOCAL_LLM_ACTIVE_PIN_WINDOW_SECONDS", "LOCAL_LLM_CODING_SCORE", "LOCAL_LLM_COOLDOWN_SECONDS", "LOCAL_LLM_GX10_MAX_SLOTS", "LOCAL_LLM_HASS_PRIMARY", "LOCAL_LLM_PRIMARY_MAX_SLOTS",
    "LOCAL_LLM_STICKY_ROUTING", "LOCAL_LLM_STICKY_TTL_SECONDS",
    "LOCAL_QWEN_COOLDOWN_SECONDS", "LOCAL_QWEN_HASS_PRIMARY", "LOCAL_QWEN_PRIMARY_MAX_SLOTS",
    "LOCAL_QWEN_STICKY_ROUTING", "LOCAL_QWEN_STICKY_TTL_SECONDS",
    "LOCAL_STRATA_URL", "STRATA_SERVER_URL",
    "LITELLM_MASTER_KEY", "LITELLM_PORT", "MINIO_CONSOLE_PORT", "MINIO_ROOT_PASSWORD",
    "MINIO_ROOT_USER", "MINIO_S3_PORT", "NEXTAUTH_SECRET", "NEXTAUTH_URL",
    "OLLAMA_API_KEY", "OPENROUTER_API_KEY", "OPENROUTER_AUTO_ALLOWED_MODELS", "OPENROUTER_DECISION_MODEL", "OPENROUTER_DECISION_TIMEOUT_S",
    "OPENROUTER_DECISION_ZDR", "OPENROUTER_MONTHLY_BUDGET_USD", "PARETO_MIN_CODING_SCORE", "FREELLMAPI_API_KEY", "FREELLMAPI_URL", "GOOGLE_ULTRA_QUOTA_LOG", "HINDSIGHT_URL", "POD_NAME", "POSTGRES_PASSWORD",
    "POSTGRES_PORT", "PROXY_BASE_URL", "PUBLIC_BASE_URL", "QUADLET_NAMESPACE",
    "REDIS_AUTH", "ROUTER_API_KEY", "ROUTER_IMAGE", "ROUTER_PORT", "ROUTING_DOMAIN",
    "SALT", "ENCRYPTION_KEY", "SWITCHYARD_AUTO_BASE_THRESHOLD", "SWITCHYARD_CAPABLE_TARGET", "UI_PASSWORD", "UI_USERNAME", "VALKEY_CACHE_PORT",
    "VALKEY_LF_PORT", "WHISPER_SERVER_URL",
}

target = sys.argv[1]
with open(target, "w", encoding="utf-8") as handle:
    for key in sorted(APPLICATION_ENV):
        if key in os.environ:
            handle.write(f"{key}={shlex.quote(os.environ[key])}\n")
os.chmod(target, 0o600)
PY

# DYNAMIC_LITELLM_MASTER_KEY_PLACEHOLDER in router config is resolved at runtime from env

# Arguments parsed at top of script

# ── Cleanup zombie host-network ports ──
# Podman with host networking can leave stuck LISTEN sockets after SIGKILL.
# This covers ALL ports used by the pod + cross-profile orphans from other
# Hermes profiles (e.g., llm-routing-openrouter) whose container storage
# can leave surviving processes holding ports indefinitely.
cleanup_zombie_ports() {
    local ALL_PORTS="$ROUTER_PORT $LITELLM_PORT $LANGFUSE_WEB_PORT $LANGFUSE_WORKER_PORT $POSTGRES_PORT $VALKEY_CACHE_PORT $VALKEY_LF_PORT $CLICKHOUSE_HTTP_PORT $CLICKHOUSE_TCP_PORT $CLICKHOUSE_INTERSERVER_PORT $MINIO_S3_PORT $MINIO_CONSOLE_PORT"
    
    echo "🧹 Cleaning up zombie port bindings..."
    
    # Pass 1: fuser kill for processes still alive (works on same-profile zombies)
    for port in $ALL_PORTS; do
        local pid=$(fuser "${port}/tcp" 2>/dev/null)
        if [ -n "$pid" ]; then
            echo "   Killing PID $pid on port $port"
            kill -9 "$pid" 2>/dev/null || true
        fi
    done
    
    # Pass 2: ss-based detection for orphaned sockets with no PID (kernel zombies)
    # and cross-profile orphans that fuser may miss
    sleep 2
    local stuck_ports=""
    for port in $ALL_PORTS; do
        if ss -tlnpH 2>/dev/null | grep -q ":${port} "; then
            stuck_ports="$stuck_ports $port"
        fi
    done
    
    if [ -z "$stuck_ports" ]; then
        echo "   ✓ All ports clean after Pass 1"
        return 0
    fi
    
    echo "   ⚠️  Ports still bound after fuser: $stuck_ports"
    echo "   🔍 Checking for cross-profile orphans..."
    
    # Pass 3: find ANY process listening on our ports, kill by PID via ss
    for port in $ALL_PORTS; do
        while IFS= read -r line; do
            local pid=$(echo "$line" | grep -oP 'pid=\K\d+')
            if [ -n "$pid" ]; then
                local proc_name=$(ps -p "$pid" -o comm= 2>/dev/null || echo "unknown")
                echo "   Killing cross-profile orphan: $proc_name (PID $pid) on port $port"
                kill -9 "$pid" 2>/dev/null || true
            fi
        done < <(ss -tlnpH 2>/dev/null | grep ":${port} " | grep -oP 'pid=\d+')
    done
    
    # Pass 4: wait up to 60s for kernel to release orphaned sockets
    local waited=0
    while [ "$waited" -lt 60 ]; do
        local still_stuck=0
        for port in $ALL_PORTS; do
            if ss -tlnpH 2>/dev/null | grep -q ":${port} "; then
                still_stuck=$((still_stuck + 1))
            fi
        done
        if [ "$still_stuck" -eq 0 ]; then
            echo "   ✓ All ports released after ${waited}s"
            return 0
        fi
        sleep 5
        waited=$((waited + 5))
    done
    
    local final=$(ss -tlnpH 2>/dev/null | grep -cE ":(${ALL_PORTS// /|})") || true
    echo "   ⚠️  Warning: ${final:-0} zombie port(s) survived 60s cleanup wait"
}

# ── MinIO bucket auto-creation ──
# Ensures required S3 buckets exist before Langfuse attempts uploads.
# Buckets are persisted via hostPath volume (minio-data/) across restarts.
setup_minio_buckets() {
    local MAX_WAIT=60
    local waited=0

    echo ""
    echo "📦 Ensuring MinIO buckets exist..."

    # Wait for MinIO S3 API to be ready
    while [ "$waited" -lt "$MAX_WAIT" ]; do
        if curl -sf --max-time 3 http://127.0.0.1:${MINIO_S3_PORT}/minio/health/live >/dev/null 2>&1; then
            echo "   ✓ MinIO S3 API ready after ${waited}s"
            break
        fi
        sleep 3
        waited=$((waited + 3))
    done
    if [ "$waited" -ge "$MAX_WAIT" ]; then
        echo "   ⚠️  MinIO not ready after ${MAX_WAIT}s — skipping bucket creation"
        return 1
    fi

    # Ensure mc alias points to the correct MinIO S3 API port
    # The default 'local' alias in the MinIO image points to :9000 which is ClickHouse,
    # not MinIO. We must override it.
    if ! podman exec "${POD_NAME}-minio-s3" mc alias set local "http://127.0.0.1:${MINIO_S3_PORT}" "$MINIO_ROOT_USER" "$MINIO_ROOT_PASSWORD"; then
        echo "❌ Error: Failed to set MinIO alias 'local' on http://127.0.0.1:${MINIO_S3_PORT}" >&2
        exit 1
    fi

    # Create required buckets (idempotent)
    local BUCKETS=("langfuse-events" "proj-triage-gateway-id")
    for bucket in "${BUCKETS[@]}"; do
        if podman exec "${POD_NAME}-minio-s3" mc ls "local/${bucket}" >/dev/null 2>&1; then
            echo "   ✓ Bucket '${bucket}' exists"
        else
            echo "   + Creating bucket '${bucket}'..."
            podman exec "${POD_NAME}-minio-s3" mc mb "local/${bucket}" 2>/dev/null || {
                echo "   ⚠️  Failed to create bucket '${bucket}'"
            }
        fi
    done
}

# ── PostgreSQL password check (loopback is scram-sha-256, see generate_postgres_hba) ──
# Every client logs in over TCP with POSTGRES_PASSWORD from .env (DATABASE_URL). Check that
# it authenticates; if not (role password drifted from .env, or an md5 hash, which cannot
# answer a SCRAM exchange), re-set it over the peer socket. Like psql's \password, the
# SCRAM-SHA-256 verifier is computed here (postgres_scram_verifier) and only the verifier
# is sent: the plaintext never reaches the server, so no log level can record it. The
# password/verifier travel only in the environment (podman exec -e NAME copies the
# caller's value) and on stdin, never in argv or output; the session SETs also keep the
# verifier out of statement, duration, sampled and error-statement logs.
# The verifier skips SASLprep, i.e. it matches what clients send for ASCII passwords
# (start-stack.sh generates hex ones).
postgres_scram_verifier() {
    PG_PLAIN_PASSWORD="$1" python3 -c '
import base64, hashlib, hmac, os
pw = os.environ["PG_PLAIN_PASSWORD"].encode()
salt, iterations = os.urandom(16), 4096
salted = hashlib.pbkdf2_hmac("sha256", pw, salt, iterations)
client_key = hmac.new(salted, b"Client Key", hashlib.sha256).digest()
server_key = hmac.new(salted, b"Server Key", hashlib.sha256).digest()
b64 = lambda b: base64.b64encode(b).decode()
print(f"SCRAM-SHA-256${iterations}:{b64(salt)}${b64(hashlib.sha256(client_key).digest())}:{b64(server_key)}")
'
}

ensure_postgres_password() {
    local ctr="${POD_NAME}-postgres-db"
    if PGPASSWORD="$POSTGRES_PASSWORD" podman exec -e PGPASSWORD "$ctr" \
        psql -h 127.0.0.1 -U postgres -p "${POSTGRES_PORT}" -d postgres -tAq -c "SELECT 1" >/dev/null 2>&1; then
        echo "   ✓ PostgreSQL password login (scram-sha-256) OK"
        return 0
    fi
    echo "   ⚠️  PostgreSQL password login failed; re-setting the postgres role password from .env (SCRAM)" >&2
    local verifier
    if verifier="$(postgres_scram_verifier "$POSTGRES_PASSWORD")" && [[ "$verifier" == SCRAM-SHA-256\$* ]] \
        && PG_NEW_VERIFIER="$verifier" podman exec -i -e PG_NEW_VERIFIER -u postgres "$ctr" \
        psql -v ON_ERROR_STOP=1 -q -U postgres -p "${POSTGRES_PORT}" -d postgres >/dev/null << 'SQL'
SET log_statement = 'none';
SET log_min_duration_statement = -1;
SET log_min_duration_sample = -1;
SET log_transaction_sample_rate = 0;
SET log_min_error_statement = 'panic';
\getenv pg_new_verifier PG_NEW_VERIFIER
ALTER ROLE postgres PASSWORD :'pg_new_verifier';
SQL
    then
        echo "   ✓ postgres role password re-set from .env"
        return 0
    fi
    echo "   ❌ Failed to re-set the postgres role password; clients cannot log in" >&2
    return 1
}

# ── PostgreSQL collation version check (e.g. Debian bookworm->trixie glibc bumps) ──
# Detects databases whose recorded datcollversion differs from the container OS's
# current collation version, rebuilds their indexes (online for active DBs), and
# refreshes the recorded version. If REINDEX fails, ON_ERROR_STOP aborts before
# REFRESH COLLATION VERSION so index corruption is never silently masked.
ensure_postgres_collation_version() {
    local ctr="${POD_NAME}-postgres-db"
    local mismatches
    if ! mismatches="$(podman exec -u postgres "$ctr" \
        psql -tAq -F $'\t' -v ON_ERROR_STOP=1 -U postgres -p "${POSTGRES_PORT}" -d postgres \
        -c "SELECT datname, datcollversion, pg_database_collation_actual_version(oid) FROM pg_database WHERE datallowconn AND datcollversion IS NOT NULL AND datcollversion IS DISTINCT FROM pg_database_collation_actual_version(oid) ORDER BY CASE WHEN datname = 'template1' THEN 0 ELSE 1 END, datname;")"; then
        echo "   ❌ Failed to query PostgreSQL collation versions" >&2
        return 1
    fi
    if [ -z "$mismatches" ]; then
        echo "   ✓ PostgreSQL collation versions up to date"
        return 0
    fi

    local db old_ver actual_ver
    while IFS=$'\t' read -r db old_ver actual_ver; do
        [ -n "$db" ] || continue
        echo "   🔄 PostgreSQL collation mismatch on '${db}' (${old_ver} -> ${actual_ver}); reindexing and refreshing..."
        if [ "$db" = "template1" ]; then
            if ! podman exec -u postgres -i "$ctr" \
                psql -v ON_ERROR_STOP=1 -q -v db="$db" -U postgres -p "${POSTGRES_PORT}" -d "$db" >/dev/null << 'SQL'
REINDEX DATABASE :"db";
ALTER DATABASE :"db" REFRESH COLLATION VERSION;
SQL
            then
                echo "   ❌ Failed to reindex/refresh collation for database '${db}'" >&2
                return 1
            fi
        else
            if ! podman exec -u postgres -i "$ctr" \
                psql -v ON_ERROR_STOP=1 -q -v db="$db" -U postgres -p "${POSTGRES_PORT}" -d "$db" >/dev/null << 'SQL'
REINDEX DATABASE CONCURRENTLY :"db";
REINDEX SYSTEM :"db";
ALTER DATABASE :"db" REFRESH COLLATION VERSION;
SQL
            then
                echo "   ❌ Failed to reindex/refresh collation for database '${db}'" >&2
                return 1
            fi
        fi
        echo "   ✓ Refreshed collation version on '${db}' (${old_ver} -> ${actual_ver})"
    done <<< "$mismatches"
    return 0
}

# ── Post-deploy health verification ──
# Waits for critical services to become healthy and verifies the
# full routing pipeline works through the entry point.
verify_stack_health() {
    local MAX_WAIT=180
    local waited=0
    
    echo ""
    echo "🩺 Verifying stack health (up to ${MAX_WAIT}s)..."
    
    # Wait for postgres first — everything depends on it
    while [ "$waited" -lt "$MAX_WAIT" ]; do
        if podman exec "${POD_NAME}-postgres-db" pg_isready -q -h 127.0.0.1 -U postgres -p "${POSTGRES_PORT}" 2>/dev/null; then
            echo "   ✓ PostgreSQL ready after ${waited}s"
            # ALTER SYSTEM cannot run inside a transaction block, and psql -c "a; b"
            # wraps both statements in ONE implicit transaction — so each statement
            # needs its own -c. Failure is surfaced as a warning instead of being
            # swallowed; the Quadlet Exec= flags already set log_checkpoints=off, but
            # ALTER SYSTEM keeps the tuning durable in postgresql.auto.conf.
            # listen_addresses is enforced by the Exec= -c flag (loopback only, AGENTS.md E3);
            # mirroring it in postgresql.auto.conf keeps the image's postgresql.conf
            # listen_addresses='*' from making every reload log "cannot be changed without
            # restarting the server" / "configuration file contains errors".
            # Unix socket as the postgres OS user: pg_hba.conf allows only "local all postgres peer".
            if ! podman exec -u postgres "${POD_NAME}-postgres-db" psql -U postgres -p "${POSTGRES_PORT}" -d postgres \
                -c "ALTER SYSTEM SET log_checkpoints = 'off'" \
                -c "ALTER SYSTEM SET listen_addresses = '127.0.0.1,::1'" \
                -c "SELECT pg_reload_conf()" >/dev/null; then
                echo "   ⚠️  Failed to apply log_checkpoints=off / listen_addresses via ALTER SYSTEM (Exec= flags still cover them)" >&2
            fi
            # Clients log in with the .env password over scram-sha-256 loopback.
            if ! ensure_postgres_password; then
                return 1
            fi
            # Rebuild indexes and refresh collation versions after OS/glibc upgrades.
            if ! ensure_postgres_collation_version; then
                return 1
            fi
            # Reload ClickHouse configuration so logger level overrides take effect immediately
            if podman container exists "${POD_NAME}-clickhouse-db" 2>/dev/null; then
                podman exec "${POD_NAME}-clickhouse-db" clickhouse-client --host 127.0.0.1 --port "${CLICKHOUSE_TCP_PORT}" --user clickhouse --password "${CLICKHOUSE_PASSWORD}" --query "SYSTEM RELOAD CONFIG" >/dev/null 2>&1 || true
            fi
            break
        fi
        sleep 5
        waited=$((waited + 5))
    done
    if [ "$waited" -ge "$MAX_WAIT" ]; then
        echo "   ⚠️  PostgreSQL not ready after ${MAX_WAIT}s"
        return 1
    fi
    
    # Wait for LiteLLM (Prisma migrate can take 2-3 min on fresh DB)
    local litellm_ready=false
    waited=0
    while [ "$waited" -lt "$MAX_WAIT" ]; do
        if curl -sf --max-time 3 http://127.0.0.1:${LITELLM_PORT}/health/readiness >/dev/null 2>&1; then
            echo "   ✓ LiteLLM ready after ${waited}s"
            litellm_ready=true
            break
        fi
        sleep 5
        waited=$((waited + 5))
    done
    if ! $litellm_ready; then
        echo "   ⚠️  LiteLLM not ready after ${MAX_WAIT}s — continuing anyway"
    fi
    
    # Wait for triage router + verify full pipeline
    waited=0
    while [ "$waited" -lt 120 ]; do
        local resp=$(curl -s --max-time 10 http://127.0.0.1:${ROUTER_PORT}/v1/chat/completions \
            -H "Authorization: Bearer ${ROUTER_API_KEY:-${LITELLM_MASTER_KEY:-gateway-pass}}" \
            -H 'Content-Type: application/json' \
            -d '{"model":"local-llm","messages":[{"role":"user","content":"Hi"}],"max_tokens":5}' 2>/dev/null)
        if echo "$resp" | grep -q '"choices"'; then
            echo "   ✓ Triage router pipeline verified after ${waited}s"
            return 0
        fi
        sleep 5
        waited=$((waited + 5))
    done
    
    echo "   ⚠️  Triage router pipeline not responding after 120s — dashboard may still work"
    return 1
}
# ── Stack ownership and teardown ──
# Keep the generated Quadlet unit name in one place: it is used for ownership
# detection, lifecycle operations, and user-facing diagnostics.
LLM_ROUTING_POD_UNIT="${QUADLET_NAMESPACE}-pod.service"
LEGACY_LLM_ROUTING_POD_UNIT="llm-routing-pod.service"
# Quadlet-managed pods carry PODMAN_SYSTEMD_UNIT on their infra container.
# Consult that metadata rather than inferring ownership from active state: a
# stopped or failed generated unit is still Quadlet-owned and must be reconciled
# through systemd before a replacement pod is created.
stack_ownership() {
    local infra_unit

    # A generic legacy unit is shared by old deployments. Only treat it as
    # owned when its generated ExecStartPre command creates this stack's pod;
    # a PodName= source line alone does not prove which pod the unit owns.
    legacy_unit_owns_pod() {
        local unit="$1"
        local pod_name_pattern
        pod_name_pattern=$(printf '%s' "$POD_NAME" | sed 's/[][\\.^$*+?(){}|]/\\&/g')
        systemctl --user cat "$unit" --no-pager 2>/dev/null \
            | grep -E 'podman[[:space:]]+pod[[:space:]]+create' \
            | grep -Eq -- "--name[=[:space:]]${pod_name_pattern}([[:space:]]|$)"
    }

    if podman pod exists "${POD_NAME}" 2>/dev/null; then
        infra_unit=$(podman pod inspect "${POD_NAME}" --format '{{.InfraContainerID}}' 2>/dev/null | xargs -r podman inspect --format '{{ index .Config.Labels "PODMAN_SYSTEMD_UNIT" }}' 2>/dev/null || true)
        if [[ "$infra_unit" == "$LLM_ROUTING_POD_UNIT" ]]; then
            printf 'quadlet:%s\n' "$infra_unit"
        elif [[ "$infra_unit" == "$LEGACY_LLM_ROUTING_POD_UNIT" ]] && legacy_unit_owns_pod "$LEGACY_LLM_ROUTING_POD_UNIT"; then
            printf 'quadlet:%s\n' "$infra_unit"
        elif [[ "$infra_unit" == "$LEGACY_LLM_ROUTING_POD_UNIT" ]]; then
            printf 'conflict:%s\n' "$infra_unit"
        else
            printf 'legacy\n'
        fi
    elif systemctl --user show "$LLM_ROUTING_POD_UNIT" -p LoadState --value 2>/dev/null | grep -qxv 'not-found'; then
        printf 'quadlet:%s\n' "$LLM_ROUTING_POD_UNIT"
    elif systemctl --user show "$LEGACY_LLM_ROUTING_POD_UNIT" -p LoadState --value 2>/dev/null | grep -qxv 'not-found' \
        && legacy_unit_owns_pod "$LEGACY_LLM_ROUTING_POD_UNIT"; then
        printf 'quadlet:%s\n' "$LEGACY_LLM_ROUTING_POD_UNIT"
    else
        printf 'absent\n'
    fi
}

require_user_systemd() {
    if ! systemctl --user show-environment >/dev/null 2>&1; then
        echo "❌ Error: the Quadlet deployment requires a reachable systemd --user manager." >&2
        echo "   Log in through a user session or restore the user D-Bus before deploying." >&2
        return 1
    fi
}

# Graceful stop (SIGTERM with 30s timeout) lets ClickHouse/Postgres flush,
# then force-remove if needed. Avoids data corruption from SIGKILL.
safe_pod_teardown() {
    local ownership
    ownership=$(stack_ownership)
    if [[ "$ownership" == quadlet:* ]]; then
        local owner_unit="${ownership#quadlet:}"
        echo "🛑 Reconciling Quadlet-owned stack (unit may be active, inactive, or failed)..."
        systemctl --user stop "$owner_unit" 2>/dev/null || true
        systemctl --user reset-failed "$owner_unit" "${QUADLET_NAMESPACE}-*.service" 2>/dev/null || true
        podman pod rm -f "${POD_NAME}" 2>/dev/null || true
        cleanup_zombie_ports
        echo "✓ Quadlet stack stopped, state reconciled, ports cleaned"
        return
    fi
    if [[ "$ownership" == "legacy" ]]; then
        echo "🛑 Gracefully stopping pod (SIGTERM, 30s timeout)..."
        podman pod stop -t 30 "${POD_NAME}" 2>/dev/null || true
        # podman pod exists returns 0 for stopped pods too — check running state
        if podman pod inspect "${POD_NAME}" --format '{{.State}}' 2>/dev/null | grep -q 'Running'; then
            echo "⚠️  Graceful stop timed out — force-removing..."
            podman pod rm -f "${POD_NAME}" 2>/dev/null || true
        else
            # Already stopped, just remove
            podman pod rm "${POD_NAME}" 2>/dev/null || true
        fi
        cleanup_zombie_ports
        echo "✓ Pod torn down, ports cleaned"
    fi
}

# Derive service URLs once so legacy pod rendering and Quadlet rendering cannot drift.
derive_external_service_urls() {
    local values
    values=$(python3 -c '
import os, re
from urllib.parse import urlparse
public = (os.environ.get("PUBLIC_BASE_URL") or "").rstrip("/")
routing_domain = os.environ.get("ROUTING_DOMAIN") or "vendeuvre.lan"
parsed = urlparse(public if "://" in public else f"https://{public}")
scheme = parsed.scheme if parsed.scheme in {"http", "https"} else "https"
host = parsed.hostname or (parsed.netloc.split(":")[0] if parsed.netloc else "") or routing_domain
host_base = re.sub(r"^(?:dashboard|llm-routing|llm)\.", "", host)
host_base = re.sub(r"^(?:litellm|langfuse|llama|llama-classifier)\.", "", host_base)
print(os.environ.get("PROXY_BASE_URL") or f"{scheme}://litellm.{host_base}")
print(os.environ.get("NEXTAUTH_URL") or f"{scheme}://langfuse.{host_base}")
print(os.environ.get("LLAMA_SERVER_URL") or f"{scheme}://llama.{host_base}")
print(os.environ.get("LLAMA_CLASSIFIER_URL") or f"{scheme}://llama-classifier.{host_base}/v1")
') || return 1
    PROXY_BASE_URL_DERIVED=$(echo "$values" | sed -n '1p')
    NEXTAUTH_URL_DERIVED=$(echo "$values" | sed -n '2p')
    LLAMA_SERVER_URL_DERIVED=$(echo "$values" | sed -n '3p')
    LLAMA_CLASSIFIER_URL_DERIVED=$(echo "$values" | sed -n '4p')
    export PROXY_BASE_URL_DERIVED NEXTAUTH_URL_DERIVED LLAMA_SERVER_URL_DERIVED LLAMA_CLASSIFIER_URL_DERIVED
}

# ── Credential locations for user-facing output ──
# Deploy output is kept in terminals, CI and upgrade logs and agent transcripts, so it names
# where a credential lives (variable and file), never its value. The overlay wins, as in
# the source order above; a variable in neither file came from the calling environment.
env_var_source() {
    local var="$1" file found=""
    for file in "$ENV_FILE" "${ENV_OVERLAY_FILE:-}"; do
        if [ -n "$file" ] && [ -f "$file" ] && grep -Eq "^[[:space:]]*(export[[:space:]]+)?${var}=" "$file"; then
            found="$file"
        fi
    done
    printf '%s\n' "${found:-the calling environment}"
}

print_success_banner() {
    local headline="$1" ui_user ui_password
    # LiteLLM Admin UI login: UI_USERNAME (default admin) / UI_PASSWORD, or the master key
    # when UI_PASSWORD is unset (LiteLLM docs, proxy/ui).
    if [ -n "${UI_USERNAME:-}" ]; then
        ui_user="UI_USERNAME in $(env_var_source UI_USERNAME)"
    else
        ui_user="admin (UI_USERNAME unset)"
    fi
    if [ -n "${UI_PASSWORD:-}" ]; then
        ui_password="UI_PASSWORD in $(env_var_source UI_PASSWORD)"
    else
        ui_password="LITELLM_MASTER_KEY in $(env_var_source LITELLM_MASTER_KEY) (UI_PASSWORD unset)"
    fi
    echo "========================================================================="
    echo "🎉 SUCCESS: ${headline}"
    echo "📍 Entry endpoint  : ${PUBLIC_BASE_URL}/v1"
    echo "   (local)          : ${LOCAL_BASE_URL}/v1"
    echo "⚙️  Dashboard URL  : ${PUBLIC_BASE_URL}/dashboard"
    echo "🔑 Gateway API key : a LiteLLM virtual key, or ROUTER_API_KEY in $(env_var_source ROUTER_API_KEY)"
    echo "🔐 LiteLLM Admin UI: ${PROXY_BASE_URL_DERIVED}/ui/"
    echo "   Username: ${ui_user}"
    echo "   Password: ${ui_password}"
    echo "========================================================================="
}

# Pre-deploy database backup (runs before any pod modification)
# Skip if pod doesn't exist (e.g., after manual cleanup)
if podman pod exists "${POD_NAME}" 2>/dev/null; then
    echo "💾 Taking pre-deploy database backup..."
    bash scripts/backup.sh && echo "✓ Pre-deploy backup saved" || echo "⚠️ Pre-deploy backup skipped"
fi

# ── ClickHouse port override XML & user profile settings ──
# Writes minimal config.d and users.d XML overrides so ClickHouse listens on the
# configured ports, sets loggers to warning level, and parses bare integer DateTime64 ticks for Langfuse.
# Loopback only (AGENTS.md E3): the official image ships config.d/docker_related_config.xml with
# <listen_host>::</listen_host> + <listen_host>0.0.0.0</listen_host>, and the pod runs with
# Network=host, so without this override ClickHouse binds *:<http|tcp|9004|9005|interserver> on every
# host interface. config.d files merge alphabetically (docker_related_config.xml, then
# port-override.xml) and same-name elements are merged in order, so these two entries replace both
# wildcard entries. The MySQL (9004) and PostgreSQL (9005) wire-protocol listeners of the default
# config.xml are unused by Langfuse and are not per-environment ports (prod and dev would collide on
# the shared host network), so they are removed.
generate_clickhouse_config() {
    local config_dir="${DATA_ROOT}/clickhouse-config"
    mkdir -p "$config_dir"
    cat > "${config_dir}/port-override.xml" << EOF
<clickhouse>
    <listen_host>127.0.0.1</listen_host>
    <listen_host>::1</listen_host>
    <mysql_port remove="1"/>
    <postgresql_port remove="1"/>
    <http_port>${CLICKHOUSE_HTTP_PORT}</http_port>
    <tcp_port>${CLICKHOUSE_TCP_PORT}</tcp_port>
    <interserver_http_port>${CLICKHOUSE_INTERSERVER_PORT}</interserver_http_port>
    <logger>
        <level>warning</level>
        <console>1</console>
    </logger>
    <text_log>
        <level>warning</level>
    </text_log>
</clickhouse>
EOF
    cat > "${config_dir}/settings-override.xml" << EOF
<clickhouse>
    <profiles>
        <default>
            <input_format_read_datetime_number_as_raw_value>1</input_format_read_datetime_number_as_raw_value>
        </default>
    </profiles>
</clickhouse>
EOF
    echo "✓ ClickHouse config written to ${config_dir}/port-override.xml and settings-override.xml"
}

# ── PostgreSQL client authentication (pg_hba.conf) ──
# The pod shares the host network, so 127.0.0.1/::1 is reachable by every local process on
# the host. initdb left the image default in the data dir ("host ... 127.0.0.1/32 trust",
# "::1/128 trust", "local ... trust"), i.e. no password for anyone on the host. initdb never
# rewrites an existing cluster, so instead of editing $PGDATA/pg_hba.conf we generate this
# file and point the server at it with `-c hba_file=` (Quadlet Exec= / pod.yaml args): it
# applies to existing and fresh clusters alike, and a rollback to a release without the flag
# falls back to the untouched data-dir file.
#   host  (TCP loopback, all clients: LiteLLM, Langfuse, router) -> scram-sha-256
#   local (unix socket, only reachable inside the container's mount namespace) -> peer for
#         the postgres OS user only: the image entrypoint's initdb scripts and the in-container
#         admin calls (`podman exec -u postgres`: ALTER SYSTEM, pg_dump, password re-sync)
#         need no password, and the re-sync must work even when the TCP password does not.
# Anything not listed (replication, other roles over the socket) is rejected.
generate_postgres_hba() {
    local config_dir="${DATA_ROOT}/postgres-config"
    mkdir -p "$config_dir"
    cat > "${config_dir}/pg_hba.conf" << 'EOF'
# Generated by LLM-Routing start-stack.sh (generate_postgres_hba) - do not edit.
# Loaded via: postgres -c hba_file=/etc/postgresql/pg_hba.conf
# TYPE  DATABASE        USER            ADDRESS                 METHOD
local   all             postgres                                peer
host    all             all             127.0.0.1/32            scram-sha-256
host    all             all             ::1/128                 scram-sha-256
EOF
    chmod 644 "${config_dir}/pg_hba.conf"
    echo "✓ PostgreSQL pg_hba.conf written to ${config_dir}/pg_hba.conf"
}

# ── LiteLLM rendered config ──
# Generates a rendered config.yaml (with port substitutions) into DATA_ROOT/litellm-rendered/
# so prod and dev each get their own copy with the correct port values.
render_litellm_config() {
    local rendered_dir="${DATA_ROOT}/litellm-rendered"
    mkdir -p "$rendered_dir"
    derive_external_service_urls

    local server_url="${LLAMA_SERVER_URL_DERIVED:-$LLAMA_SERVER_URL}"
    server_url="${server_url%/}"
    [[ "$server_url" != */v1 ]] && server_url="${server_url}/v1"

    local classifier_url="${LLAMA_CLASSIFIER_URL_DERIVED:-$LLAMA_CLASSIFIER_URL}"
    classifier_url="${classifier_url%/}"
    [[ "$classifier_url" != */v1 ]] && classifier_url="${classifier_url}/v1"

    local gx10_llm_url="${GX10_LLM_URL:-${STRATA_SERVER_URL:-http://192.168.0.31:8080}}"
    gx10_llm_url="${gx10_llm_url%/}"
    [[ "$gx10_llm_url" != */v1 ]] && gx10_llm_url="${gx10_llm_url}/v1"

    local x570_llm_url="${X570_LLM_URL:-${LOCAL_STRATA_URL:-http://127.0.0.1:8087}}"
    x570_llm_url="${x570_llm_url%/}"
    [[ "$x570_llm_url" != */v1 ]] && x570_llm_url="${x570_llm_url}/v1"

    local freellmapi_url="${FREELLMAPI_URL:-http://127.0.0.1:3015/v1}"
    freellmapi_url="${freellmapi_url%/}"
    [[ "$freellmapi_url" != */v1 ]] && freellmapi_url="${freellmapi_url}/v1"

    sed -e "s/VALKEY_CACHE_PORT_PLACEHOLDER/${VALKEY_CACHE_PORT}/g" \
        -e "s/ROUTER_PORT_PLACEHOLDER/${ROUTER_PORT}/g" \
        -e "s|LLAMA_SERVER_URL_PLACEHOLDER|${server_url}|g" \
        -e "s|LLAMA_CLASSIFIER_URL_PLACEHOLDER|${classifier_url}|g" \
        -e "s|GX10_LLM_URL_PLACEHOLDER|${gx10_llm_url}|g" \
        -e "s|X570_LLM_URL_PLACEHOLDER|${x570_llm_url}|g" \
        -e "s|FREELLMAPI_URL_PLACEHOLDER|${freellmapi_url}|g" \
        "${WORKDIR}/litellm/config.yaml" > "${rendered_dir}/config.yaml"
    # Apply optional GX10 Basalt reasoning_budget_tokens and x570 max_input_tokens
    # overrides from .env onto static YAML deployments (LiteLLM serves YAML models as
    # db_model=False, which ModelRegistrySync skips). Non-positive or invalid values
    # keep config.yaml defaults.
    python3 - "${rendered_dir}/config.yaml" <<'PY'
import os, re, sys

def _pos_int(var: str) -> int | None:
    raw = os.environ.get(var, "").strip()
    if not raw:
        return None
    try:
        val = int(raw)
    except ValueError:
        return None
    return val if val > 0 else None

budget_overrides: dict[str, int] = {}
vl = _pos_int("GX10_VL_REASONING_BUDGET_TOKENS")
if vl is not None:
    budget_overrides["gx10-llm-vl"] = vl
    budget_overrides["local-llm-vl"] = vl
hass = _pos_int("GX10_HASS_REASONING_BUDGET_TOKENS")
if hass is not None:
    budget_overrides["gx10-llm-hass"] = hass

x570_max_input = _pos_int("X570_LLM_MAX_INPUT_TOKENS")
x570_max_input_models = {"x570-llm", "x570-llm-hass", "x570-llm-vl", "local-llm-x570"}

if budget_overrides or x570_max_input is not None:
    path = sys.argv[1]
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    parts = re.split(r"(?m)(?=^- litellm_params:)", text)
    out = []
    for part in parts:
        m = re.search(r"(?m)^  model_name:\s*(\S+)\s*$", part)
        if m:
            model_name = m.group(1)
            if model_name in budget_overrides:
                budget = budget_overrides[model_name]
                part = re.sub(
                    r"(?m)^(\s*reasoning_budget_tokens:\s*)\d+(\s*)$",
                    rf"\g<1>{budget}\2",
                    part,
                    count=1,
                )
            if x570_max_input is not None and model_name in x570_max_input_models:
                part = re.sub(
                    r"(?m)^(\s*max_input_tokens:\s*)\d+(\s*)$",
                    rf"\g<1>{x570_max_input}\2",
                    part,
                    count=1,
                )
        out.append(part)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("".join(out))
PY
    # Validate no unresolved placeholders remain
    if grep -E -q 'VALKEY_CACHE_PORT_PLACEHOLDER|ROUTER_PORT_PLACEHOLDER|LLAMA_SERVER_URL_PLACEHOLDER|LLAMA_CLASSIFIER_URL_PLACEHOLDER|GX10_LLM_URL_PLACEHOLDER|X570_LLM_URL_PLACEHOLDER|FREELLMAPI_URL_PLACEHOLDER' "${rendered_dir}/config.yaml"; then
        echo "❌ Error: Unresolved placeholders remain in ${rendered_dir}/config.yaml" >&2
        exit 1
    fi
    chmod 644 "${rendered_dir}/config.yaml"
    # Copy entrypoint.py unchanged
    cp "${WORKDIR}/litellm/entrypoint.py" "${rendered_dir}/entrypoint.py"
    chmod 644 "${rendered_dir}/entrypoint.py"
    echo "✓ LiteLLM config rendered to ${rendered_dir}/config.yaml"
}

# ── Router rendered config ──
# Generates a rendered config.yaml (with port substitutions) into DATA_ROOT/router-rendered/
# so prod and dev each get their own copy with the correct LiteLLM port.
render_router_config() {
    local rendered_dir="${DATA_ROOT}/router-rendered"
    mkdir -p "$rendered_dir"
    sed -e "s/LITELLM_PORT_PLACEHOLDER/${LITELLM_PORT}/g" \
        "${WORKDIR}/router/config.yaml" > "${rendered_dir}/config.yaml"
    # Validate no unresolved placeholders remain
    if grep -q 'LITELLM_PORT_PLACEHOLDER' "${rendered_dir}/config.yaml"; then
        echo "❌ Error: Unresolved placeholders remain in ${rendered_dir}/config.yaml" >&2
        exit 1
    fi
    chmod 644 "${rendered_dir}/config.yaml"
    echo "✓ Router config rendered to ${rendered_dir}/config.yaml"
}

# Legacy pod.yaml rendering was removed: all deployment paths render Quadlets.

# ── Quadlet rendering + installation ──
# Renders quadlets/*.pod + quadlets/*.container templates (same _PLACEHOLDER
# convention as pod.yaml) into the environment-specific
# ~/.config/containers/systemd/${QUADLET_NAMESPACE}/ directory and
# lets systemd's podman-user-generator turn them into real units.
# Quadlet values are bare scalars (not YAML) so plain string replacement is used.
render_quadlets() {
    export WORKDIR HOME LITELLM_MASTER_KEY UI_USERNAME UI_PASSWORD
    export POSTGRES_PASSWORD NEXTAUTH_SECRET SALT ENCRYPTION_KEY
    export LANGFUSE_INIT_USER_PASSWORD MINIO_ROOT_USER MINIO_ROOT_PASSWORD
    export OLLAMA_API_KEY OPENROUTER_API_KEY LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY LANGFUSE_TRACING_ENVIRONMENT
    export FREELLMAPI_URL FREELLMAPI_API_KEY
    export CLASSIFIER_INPUT_MAX_CHARS REDIS_AUTH CLICKHOUSE_PASSWORD
    export LITELLM_SALT_KEY LITELLM_MIGRATE_FROM_MASTER_KEY
    export PUBLIC_BASE_URL ROUTING_DOMAIN POD_NAME DATA_ROOT
    export LLAMA_CLASSIFIER_URL LLAMA_SERVER_URL X570_LLM_URL GX10_LLM_URL LOCAL_STRATA_URL STRATA_SERVER_URL
    export ROUTER_IMAGE ROUTER_PORT LITELLM_PORT LANGFUSE_WEB_PORT
    export LANGFUSE_WORKER_PORT POSTGRES_PORT VALKEY_CACHE_PORT VALKEY_LF_PORT
    export CLICKHOUSE_HTTP_PORT CLICKHOUSE_TCP_PORT CLICKHOUSE_INTERSERVER_PORT
    export MINIO_S3_PORT MINIO_CONSOLE_PORT
    local src_dir="${WORKDIR}/quadlets"
    if ! derive_external_service_urls; then
        echo "❌ Error: failed to derive external service URLs for Quadlet rendering" >&2
        return 1
    fi
    mkdir -p "$QUADLET_DIR"
    chmod 700 "$QUADLET_DIR"
    # POSTGRES_PASSWORD reaches the postgres container as a Podman secret
    # (Quadlet Secret=...,type=env), not a plaintext Environment= line. --replace
    # re-syncs it with .env on every render; the value is piped, never echoed.
    local pg_secret="${QUADLET_NAMESPACE}-postgres-password"
    if ! printf '%s' "$POSTGRES_PASSWORD" | podman secret create --replace "$pg_secret" - >/dev/null; then
        echo "❌ Error: failed to create Podman secret ${pg_secret}" >&2
        return 1
    fi
    python3 - "$src_dir" "$QUADLET_DIR" <<'PY'
import os, sys, urllib.parse, re, glob, shutil, tempfile
uid = os.getuid()
src_dir, out_dir = sys.argv[1], sys.argv[2]
namespace = os.environ["QUADLET_NAMESPACE"]
identifier_suffixes = (
    "pod", "clickhouse", "langfuse", "litellm", "minio", "postgres", "router", "valkey"
)
identifier_prefix = re.compile(r"\bllm-routing-(?=(?:" + "|".join(identifier_suffixes) + r"))")

encoded_pg = urllib.parse.quote(os.environ['POSTGRES_PASSWORD'], safe="")
# Derived by derive_external_service_urls(), shared with render_pod_yaml.
proxy_base_url = os.environ.get("PROXY_BASE_URL_DERIVED") or os.environ.get("PROXY_BASE_URL", "https://litellm.vendeuvre.lan")
nextauth_url = os.environ.get("NEXTAUTH_URL_DERIVED") or os.environ.get("NEXTAUTH_URL", "https://langfuse.vendeuvre.lan")
llama_server_url = os.environ.get("LLAMA_SERVER_URL_DERIVED") or os.environ.get("LLAMA_SERVER_URL", "https://llama.vendeuvre.lan")
llama_classifier_url = os.environ.get("LLAMA_CLASSIFIER_URL_DERIVED") or os.environ.get("LLAMA_CLASSIFIER_URL", "https://llama-classifier.vendeuvre.lan/v1")
gx10_llm_url = os.environ.get("GX10_LLM_URL") or os.environ.get("STRATA_SERVER_URL") or "http://192.168.0.31:8080"
x570_llm_url = os.environ.get("X570_LLM_URL") or os.environ.get("LOCAL_STRATA_URL") or "http://127.0.0.1:8087"
langfuse_tracing_env = (
    os.environ.get("LANGFUSE_TRACING_ENVIRONMENT")
    or ("development" if namespace != "llm-routing-prod" else "production")
)

repl = {
    "WORKDIR_PLACEHOLDER": os.environ["WORKDIR"],
    "HOME_PLACEHOLDER": os.environ["HOME"],
    "RUN_USER_PLACEHOLDER": f"/run/user/{uid}",
    "LITELLM_MASTER_KEY_PLACEHOLDER": os.environ["LITELLM_MASTER_KEY"],
    "LITELLM_UI_USERNAME_PLACEHOLDER": os.environ.get("UI_USERNAME") or "admin",
    "LITELLM_UI_PASSWORD_PLACEHOLDER": os.environ.get("UI_PASSWORD") or os.environ.get("LITELLM_MASTER_KEY") or "admin",
    "POSTGRES_PASSWORD_RAW_PLACEHOLDER": os.environ["POSTGRES_PASSWORD"],
    "POSTGRES_PASSWORD_ENCODED_PLACEHOLDER": encoded_pg,
    "POSTGRES_PASSWORD_SECRET_PLACEHOLDER": f"{namespace}-postgres-password",
    "NEXTAUTH_SECRET_PLACEHOLDER": os.environ["NEXTAUTH_SECRET"],
    "NEXTAUTH_URL_PLACEHOLDER": nextauth_url,
    "SALT_PLACEHOLDER": os.environ["SALT"],
    "ENCRYPTION_KEY_PLACEHOLDER": os.environ["ENCRYPTION_KEY"],
    "OLLAMA_API_KEY_PLACEHOLDER": os.environ["OLLAMA_API_KEY"],
    "OPENROUTER_API_KEY_PLACEHOLDER": os.environ["OPENROUTER_API_KEY"],
    "FREELLMAPI_API_KEY_PLACEHOLDER": os.environ.get("FREELLMAPI_API_KEY") or "unused",
    "LANGFUSE_PUBLIC_KEY_PLACEHOLDER": os.environ["LANGFUSE_PUBLIC_KEY"],
    "LANGFUSE_SECRET_KEY_PLACEHOLDER": os.environ["LANGFUSE_SECRET_KEY"],
    "LANGFUSE_TRACING_ENVIRONMENT_PLACEHOLDER": langfuse_tracing_env,
    "MINIO_USER_PLACEHOLDER": os.environ["MINIO_ROOT_USER"],
    "MINIO_PASSWORD_PLACEHOLDER": os.environ["MINIO_ROOT_PASSWORD"],
    "LANGFUSE_INIT_USER_PASSWORD_PLACEHOLDER": os.environ["LANGFUSE_INIT_USER_PASSWORD"],
    "REDIS_AUTH_PLACEHOLDER": os.environ["REDIS_AUTH"],
    "CLICKHOUSE_PASSWORD_PLACEHOLDER": os.environ["CLICKHOUSE_PASSWORD"],
    "PROXY_BASE_URL_PLACEHOLDER": proxy_base_url,
    "SERVER_ROOT_PATH_PLACEHOLDER": os.environ.get("SERVER_ROOT_PATH", ""),
    "PUBLIC_BASE_URL_PLACEHOLDER": os.environ["PUBLIC_BASE_URL"].rstrip("/"),
    "ROUTING_DOMAIN_PLACEHOLDER": os.environ["ROUTING_DOMAIN"],
    "LLAMA_CLASSIFIER_URL_PLACEHOLDER": llama_classifier_url,
    "LLAMA_SERVER_URL_PLACEHOLDER": llama_server_url,
    "GX10_LLM_URL_PLACEHOLDER": gx10_llm_url,
    "X570_LLM_URL_PLACEHOLDER": x570_llm_url,
    "POD_NAME_PLACEHOLDER": os.environ["POD_NAME"],
    "DATA_ROOT_PLACEHOLDER": os.environ["DATA_ROOT"],
    "EFFECTIVE_ENV_FILE_PLACEHOLDER": os.environ["EFFECTIVE_ENV_FILE"],
    "ROUTER_IMAGE_PLACEHOLDER": os.environ["ROUTER_IMAGE"],
    "ROUTER_PORT_PLACEHOLDER": os.environ["ROUTER_PORT"],
    "LITELLM_PORT_PLACEHOLDER": os.environ["LITELLM_PORT"],
    "LANGFUSE_WEB_PORT_PLACEHOLDER": os.environ["LANGFUSE_WEB_PORT"],
    "LANGFUSE_WORKER_PORT_PLACEHOLDER": os.environ["LANGFUSE_WORKER_PORT"],
    "POSTGRES_PORT_PLACEHOLDER": os.environ["POSTGRES_PORT"],
    "VALKEY_CACHE_PORT_PLACEHOLDER": os.environ["VALKEY_CACHE_PORT"],
    "VALKEY_LF_PORT_PLACEHOLDER": os.environ["VALKEY_LF_PORT"],
    "CLICKHOUSE_HTTP_PORT_PLACEHOLDER": os.environ["CLICKHOUSE_HTTP_PORT"],
    "CLICKHOUSE_TCP_PORT_PLACEHOLDER": os.environ["CLICKHOUSE_TCP_PORT"],
    "MINIO_S3_PORT_PLACEHOLDER": os.environ["MINIO_S3_PORT"],
    "MINIO_CONSOLE_PORT_PLACEHOLDER": os.environ["MINIO_CONSOLE_PORT"],
}

def extract_manifest_images():
    imgs = {}
    workdir = os.environ["WORKDIR"]
    manifest = os.path.join(workdir, "pod.yaml")
    if not os.path.exists(manifest):
        sys.stderr.write(f"Error: Required manifest file (pod.yaml) not found in WORKDIR ({workdir})\n")
        sys.exit(1)
    with open(manifest, "r", encoding="utf-8") as f:
        for line in f:
            m = re.search(r"image:\s*([^\s]+)", line)
            if m:
                val = m.group(1).strip("'\"")
                if "ROUTER_IMAGE_PLACEHOLDER" in val:
                    continue
                if "litellm" in val and "LITELLM_IMAGE_PLACEHOLDER" not in imgs:
                    imgs["LITELLM_IMAGE_PLACEHOLDER"] = val
                elif "langfuse-worker" in val and "LANGFUSE_WORKER_IMAGE_PLACEHOLDER" not in imgs:
                    imgs["LANGFUSE_WORKER_IMAGE_PLACEHOLDER"] = val
                elif "langfuse" in val and "LANGFUSE_WEB_IMAGE_PLACEHOLDER" not in imgs:
                    imgs["LANGFUSE_WEB_IMAGE_PLACEHOLDER"] = val
                elif "clickhouse" in val and "CLICKHOUSE_IMAGE_PLACEHOLDER" not in imgs:
                    imgs["CLICKHOUSE_IMAGE_PLACEHOLDER"] = val
                elif "valkey" in val and "VALKEY_IMAGE_PLACEHOLDER" not in imgs:
                    imgs["VALKEY_IMAGE_PLACEHOLDER"] = val
                elif "pgvector" in val and "POSTGRES_IMAGE_PLACEHOLDER" not in imgs:
                    imgs["POSTGRES_IMAGE_PLACEHOLDER"] = val
                elif "minio" in val and "MINIO_IMAGE_PLACEHOLDER" not in imgs:
                    imgs["MINIO_IMAGE_PLACEHOLDER"] = val
    return imgs

repl.update(extract_manifest_images())

# Optional Podman secrets of the LiteLLM unit (scripts/litellm_secrets.py writes them from .env before
# the render): a Secret= line is rendered only while its variable is set, and is dropped otherwise.
optional_secrets = {
    "LITELLM_SALT_KEY_SECRET_PLACEHOLDER": ("LITELLM_SALT_KEY", f"{namespace}-litellm-salt-key"),
    "LITELLM_MIGRATE_FROM_SECRET_PLACEHOLDER": ("LITELLM_MIGRATE_FROM_MASTER_KEY", f"{namespace}-litellm-migrate-from"),
}
for placeholder, (variable, secret_name) in optional_secrets.items():
    if os.environ.get(variable):
        repl[placeholder] = secret_name


templates = sorted(glob.glob(os.path.join(src_dir, "*.pod")) + glob.glob(os.path.join(src_dir, "*.container")))
if not templates:
    sys.stderr.write(f"Error: no quadlet templates found in {src_dir}\n")
    sys.exit(1)

staging_dir = tempfile.mkdtemp(prefix=".llm-routing-render-", dir=os.path.dirname(out_dir))
try:
    for tpl in templates:
        with open(tpl, "r", encoding="utf-8") as f:
            text = f.read()
        for placeholder in optional_secrets:
            if placeholder not in repl:
                text = re.sub(r"(?m)^Secret=" + placeholder + r",.*(?:\n|\Z)", "", text)
        for ph, val in repl.items():
            text = text.replace(ph, str(val))
        # Quadlet generated unit names are global in the user systemd manager.
        # Namespace both filenames and internal dependencies to isolate dev/prod.
        # Namespace Quadlet identifier lines and values only. This preserves
        # arbitrary image names, URLs, and credentials containing llm-routing.
        def namespace_identifier(match):
            field, value = match.group(1), match.group(2)
            if field in {"Pod", "After", "Wants", "BindsTo", "Requires", "PartOf", "WantedBy"}:
                if field == "WantedBy" and namespace != "llm-routing-prod" and "default.target" in value:
                    # Dev stack is down by default and on-demand only:
                    # strip default.target so systemd does not enable it on boot
                    value = re.sub(r"\bdefault\.target\b", "", value).strip()
                    if not value:
                        return ""
                value = identifier_prefix.sub(namespace + "-", value)
                value = value.replace("llm-routing.pod", namespace + ".pod")
                value = value.replace("llm-routing-pod.service", namespace + "-pod.service")
            return f"{field}={value}"
        text = re.sub(r"(?m)^(Pod|After|Wants|BindsTo|Requires|PartOf|WantedBy)=(.*)$", namespace_identifier, text)
        if namespace != "llm-routing-prod":
            text = re.sub(r"(?m)^\s*\[Install\]\s*\n(?:\s*\n)*\Z", "", text)
        unresolved = sorted(set(re.findall(r"\b[A-Z0-9_]+_PLACEHOLDER\b", text)))
        if unresolved:
            sys.stderr.write(f"Error: Unresolved placeholders in {os.path.basename(tpl)}: {', '.join(unresolved)}\n")
            sys.exit(1)
        # Quadlet Environment= values use systemd's command-line parser. Quote each
        # complete KEY=value assignment after substitution so spaces, quotes, and
        # backslashes in configurable values remain one environment value.
        def quote_environment(match):
            value = match.group(1).replace("\\", "\\\\").replace('"', '\\"')
            return f'Environment="{value}"'
        text = re.sub(r"(?m)^Environment=(.*)$", quote_environment, text)
        rendered_name = os.path.basename(tpl).replace("llm-routing", namespace)
        staged_path = os.path.join(staging_dir, rendered_name)
        with open(staged_path, "w", encoding="utf-8") as f:
            f.write(text)
        # Rendered units include credentials; systemd user generator can read owner-only files.
        os.chmod(staged_path, 0o600)

    # All templates are now valid. Replace individual files atomically, then
    # remove stale units; a failed render above leaves the prior unit set intact.
    rendered_names = {os.path.basename(tpl).replace("llm-routing", namespace) for tpl in templates}
    for name in rendered_names:
        os.replace(os.path.join(staging_dir, name), os.path.join(out_dir, name))
    for stale in glob.glob(os.path.join(out_dir, "*.pod")) + glob.glob(os.path.join(out_dir, "*.container")):
        if os.path.basename(stale) not in rendered_names:
            os.unlink(stale)
    parent_dir = os.path.dirname(out_dir)
    for legacy in glob.glob(os.path.join(parent_dir, f"{namespace}*")):
        if os.path.isfile(legacy):
            os.unlink(legacy)
    for name in sorted(rendered_names):
        print(f"  ✓ {name}")
finally:
    shutil.rmtree(staging_dir, ignore_errors=True)
PY
    echo "✓ Quadlets rendered to ${QUADLET_DIR}"
    # The migrate-from secret holds the retired key: gone once LITELLM_MIGRATE_FROM_MASTER_KEY is unset.
    if ! python3 "${WORKDIR}/scripts/litellm_secrets.py" prune --namespace "$QUADLET_NAMESPACE" \
        --quadlet-dir "$QUADLET_DIR" --env-file "$ENV_FILE"; then
        echo "⚠️  Could not remove the Podman secret ${QUADLET_NAMESPACE}-litellm-migrate-from; remove it by hand" >&2
    fi
}

# Install quadlets and (re)generate systemd units; start or restart the stack.
deploy_quadlets() {
    require_user_systemd || exit 1
    echo "📋 Rendering quadlet units..."
    render_quadlets
    if ! systemctl --user daemon-reload; then
        echo "❌ Error: systemctl --user daemon-reload failed (no systemd user session?)" >&2
        exit 1
    fi
    echo "✓ systemd units regenerated"
    if systemctl --user is-active --quiet "$LLM_ROUTING_POD_UNIT"; then
        echo "🔄 Restarting ${LLM_ROUTING_POD_UNIT}..."
        if ! systemctl --user restart "$LLM_ROUTING_POD_UNIT"; then
            echo "❌ Error: failed to restart ${LLM_ROUTING_POD_UNIT}" >&2
            echo "   Hint: run 'systemctl --user status ${LLM_ROUTING_POD_UNIT} --no-pager' to inspect the failure" >&2
            exit 1
        fi
    else
        echo "🚀 Starting ${LLM_ROUTING_POD_UNIT}..."
        if ! systemctl --user start "$LLM_ROUTING_POD_UNIT"; then
            echo "❌ Error: failed to start ${LLM_ROUTING_POD_UNIT}" >&2
            echo "   Hint: run 'systemctl --user status ${LLM_ROUTING_POD_UNIT} --no-pager' to inspect the failure" >&2
            exit 1
        fi
    fi
}

deploy_fresh_pod() {
    generate_clickhouse_config
    generate_postgres_hba
    render_litellm_config
    render_router_config
    deploy_quadlets
    setup_minio_buckets
    verify_stack_health
}

STACK_OWNERSHIP=$(stack_ownership)
if [[ "$STACK_OWNERSHIP" == conflict:* ]]; then
    conflict_unit="${STACK_OWNERSHIP#conflict:}"
    echo "❌ Error: pod ${POD_NAME} is attached to an unrelated legacy unit ${conflict_unit}; refusing to stop, replace, or deploy it." >&2
    echo "   Inspect with: systemctl --user cat ${conflict_unit} --no-pager" >&2
    exit 1
fi
if $STOP_MODE; then
    echo "🛑 Stopping ${POD_NAME}..."
    safe_pod_teardown
    if [ -d "$QUADLET_DIR" ]; then
        echo "📋 Re-rendering quadlet units (ensuring on-demand/disabled state)..."
        derive_external_service_urls || true
        render_quadlets
        systemctl --user daemon-reload 2>/dev/null || true
    fi
    echo "========================================================================="
    echo "✓ SUCCESS: ${POD_NAME} stopped and ports cleaned."
    echo "========================================================================="
    exit 0
fi
if [[ "$STACK_OWNERSHIP" != "absent" ]]; then
    if $FULL_REBUILD; then
        echo "🔨 Building custom local triage router image..."
        podman build -t "${ROUTER_IMAGE}" -f router/Dockerfile router
        safe_pod_teardown
        echo "🚀 Deploying fresh triage pod..."
        deploy_fresh_pod
    elif $PULL_MODE; then
        echo "🚚 Pulling latest triage router image from GHCR..."
        podman pull "${ROUTER_IMAGE}"
        safe_pod_teardown
        echo "🚀 Deploying fresh triage pod with pulled image..."
        deploy_fresh_pod
    elif $REPLACE_MODE; then
        safe_pod_teardown
        echo "🚀 Deploying replacement pod from YAML..."
        deploy_fresh_pod
    else
        if [[ "$STACK_OWNERSHIP" == quadlet:* ]]; then
            require_user_systemd || exit 1
            owner_unit="${STACK_OWNERSHIP#quadlet:}"
            echo "🔄 Restarting Quadlet-owned stack via systemd..."
            if ! systemctl --user restart "$owner_unit"; then
                echo "❌ Error: failed to restart ${owner_unit}" >&2
                echo "   Hint: run 'systemctl --user status ${owner_unit} --no-pager' to inspect the failure" >&2
                exit 1
            fi
        else
            echo "🔄 Restarting legacy ${POD_NAME} (use --replace or --pull to migrate)..."
            if ! podman pod restart "${POD_NAME}"; then
                echo "❌ Error: failed to restart legacy pod ${POD_NAME}" >&2
                exit 1
            fi
        fi
        setup_minio_buckets
        verify_stack_health

        derive_external_service_urls
        echo ""
        print_success_banner "LLM Triage Gateway restarted!"
        exit 0
    fi
else
    # First deploy — no pod exists, clean ports just in case
    cleanup_zombie_ports
    if $FULL_REBUILD; then
        echo "🔨 Building custom local triage router image..."
        podman build -t "${ROUTER_IMAGE}" -f router/Dockerfile router
    elif [[ "$ROUTER_IMAGE" == localhost/* ]]; then
        if ! podman image exists "${ROUTER_IMAGE}"; then
            echo "🔨 Local image not found. Building custom local triage router image..."
            podman build -t "${ROUTER_IMAGE}" -f router/Dockerfile router
        fi
    else
        echo "🚚 Pulling latest triage router image from GHCR..."
        podman pull "${ROUTER_IMAGE}"
    fi

    echo "🚀 No existing pod found. Deploying fresh triage pod..."
    deploy_fresh_pod
fi


derive_external_service_urls
print_success_banner "LLM Triage Gateway successfully deployed!"
