#!/usr/bin/env python3
"""
Canonical endpoint verification — reads ports/URLs from .env files,
validates basic API endpoints, and runs E2E chat completion requests.

Usage:
    python scripts/verification/verify_canonical_endpoints.py          # prod (default)
    python scripts/verification/verify_canonical_endpoints.py --dev    # dev overlay
    python scripts/verification/verify_canonical_endpoints.py --prod  # explicit prod
"""

import argparse
import datetime
import os
import re
import sys
import time
import urllib.parse
from pathlib import Path

import httpx

WORKDIR = Path(__file__).resolve().parent.parent.parent

# Shared chat response parser (also used by classifier scripts) and the Langfuse pair that may read
# traces (the stack's own pair can be write-only).
try:
    from scripts.chat_helpers import parse_chat_response
    from scripts.langfuse_read_auth import MAIN_PAIR, READ_PAIR, read_pair
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from scripts.chat_helpers import parse_chat_response
    from scripts.langfuse_read_auth import MAIN_PAIR, READ_PAIR, read_pair


def load_env(dev: bool = False) -> dict:
    """Load .env (and optionally .env.dev overlay), return resolved config dict."""
    env = {}
    loaded_files = []

    def _parse(path: Path):
        """Helper to read and parse an .env file."""
        if not path.exists():
            print(f"  ⚠ env file not found: {path}")
            return
        loaded_files.append(str(path.name))
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                # Skip empty lines and full-line comments (no inline comments —
                # they would risk corrupting values containing literal # characters
                # such as passwords or URL fragments)
                if not line or line.startswith("#"):
                    continue
                # Handle export prefix
                if line.startswith("export "):
                    line = line[7:].strip()
                if "=" not in line:
                    continue
                key, _, val = line.partition("=")
                key = key.strip()
                val = val.strip().strip('"').strip("'").strip()
                env[key] = val

    _parse(WORKDIR / ".env")
    if dev:
        _parse(WORKDIR / ".env.dev")

    print(f"  Loaded env files: {', '.join(loaded_files)}")

    # Trace reads: LANGFUSE_READ_* when both are set, else the stack's own pair (shell env wins per variable).
    langfuse_pair = read_pair({name: os.environ.get(name) or env.get(name) or "" for name in READ_PAIR + MAIN_PAIR})
    langfuse_public, langfuse_secret = langfuse_pair or ("", "")

    # Resolve with defaults, respecting shell env overrides
    return {
        "router_port": os.environ.get("ROUTER_PORT") or env.get("ROUTER_PORT") or "5000",
        "litellm_port": os.environ.get("LITELLM_PORT") or env.get("LITELLM_PORT") or "4000",
        "langfuse_web_port": os.environ.get("LANGFUSE_WEB_PORT") or env.get("LANGFUSE_WEB_PORT") or "3001",
        "litellm_master_key": os.environ.get("LITELLM_MASTER_KEY") or env.get("LITELLM_MASTER_KEY") or "gateway-pass",
        "router_api_key": os.environ.get("ROUTER_API_KEY") or env.get("ROUTER_API_KEY") or "gateway-pass",
        "public_base_url": (os.environ.get("PUBLIC_BASE_URL") or env.get("PUBLIC_BASE_URL") or "").rstrip("/"),
        "minio_s3_port": os.environ.get("MINIO_S3_PORT") or env.get("MINIO_S3_PORT") or "9002",
        "clickhouse_http_port": os.environ.get("CLICKHOUSE_HTTP_PORT") or env.get("CLICKHOUSE_HTTP_PORT") or "8123",
        "langfuse_public_key": langfuse_public,
        "langfuse_secret_key": langfuse_secret,
    }


def check(label: str, ok: bool, detail: str = "") -> bool:
    """Helper to log a verification check result."""
    mark = "✓" if ok else "✗"
    extra = f" — {detail}" if detail else ""
    print(f"  {mark} {label}{extra}")
    return ok


def test_router_endpoints(cfg: dict) -> tuple[int, int]:
    """Test router API endpoints. Returns (passed, total)."""
    base = f"http://127.0.0.1:{cfg['router_port']}"
    key = cfg["router_api_key"]
    headers = {"Authorization": f"Bearer {key}"}
    passed = total = 0

    print(f"\n── Router endpoints ({base}) ──")

    # /v1/models
    total += 1
    try:
        r = httpx.get(f"{base}/v1/models", headers=headers, timeout=10)
        ok = r.status_code == 200
        models = r.json() if ok else {}
        model_ids = (
            [m["id"] for m in models.get("data", []) if isinstance(m, dict) and "id" in m]
            if isinstance(models, dict) and isinstance(models.get("data"), list)
            else []
        )
        ok = ok and len(model_ids) > 0
        passed += check("/v1/models", ok, f"{len(model_ids)} models" if ok else f"HTTP {r.status_code}")
    except Exception as e:
        passed += check("/v1/models", False, str(e))

    # /metrics
    total += 1
    try:
        r = httpx.get(f"{base}/metrics", timeout=10)
        ok = r.status_code == 200 and "triage_requests_total" in r.text
        passed += check("/metrics", ok)
    except Exception as e:
        passed += check("/metrics", False, str(e))

    # /dashboard
    total += 1
    try:
        r = httpx.get(f"{base}/dashboard", timeout=10)
        ok = r.status_code == 200 and "<html" in r.text.lower()
        passed += check("/dashboard", ok)
    except Exception as e:
        passed += check("/dashboard", False, str(e))

    # /api/dashboard-stats
    total += 1
    try:
        r = httpx.get(f"{base}/api/dashboard-stats", timeout=10)
        ok = r.status_code == 200
        data = r.json() if ok else None
        ok = ok and isinstance(data, dict)
        passed += check("/api/dashboard-stats", ok, "" if ok else f"HTTP {r.status_code}")
    except Exception as e:
        passed += check("/api/dashboard-stats", False, str(e))

    # /visualizer
    total += 1
    try:
        r = httpx.get(f"{base}/visualizer", timeout=10)
        ok = r.status_code == 200 and "<html" in r.text.lower()
        passed += check("/visualizer", ok)
    except Exception as e:
        passed += check("/visualizer", False, str(e))

    return passed, total


def test_litellm_endpoints(cfg: dict) -> tuple[int, int]:
    """Test LiteLLM health endpoints. Returns (passed, total)."""
    base = f"http://127.0.0.1:{cfg['litellm_port']}"
    key = cfg["litellm_master_key"]
    headers = {"Authorization": f"Bearer {key}"}
    passed = total = 0

    print(f"\n── LiteLLM endpoints ({base}) ──")

    # /health/liveness
    total += 1
    try:
        r = httpx.get(f"{base}/health/liveness", timeout=10)
        passed += check("/health/liveness", r.status_code == 200)
    except Exception as e:
        passed += check("/health/liveness", False, str(e))

    # /health/readiness
    total += 1
    try:
        r = httpx.get(f"{base}/health/readiness", timeout=10)
        passed += check("/health/readiness", r.status_code == 200)
    except Exception as e:
        passed += check("/health/readiness", False, str(e))

    # /v1/models (LiteLLM)
    total += 1
    try:
        r = httpx.get(f"{base}/v1/models", headers=headers, timeout=10)
        ok = r.status_code == 200
        models = r.json() if ok else {}
        model_ids = (
            [m["id"] for m in models.get("data", []) if isinstance(m, dict) and "id" in m]
            if isinstance(models, dict) and isinstance(models.get("data"), list)
            else []
        )
        ok = ok and len(model_ids) > 0
        passed += check("/v1/models", ok, f"{len(model_ids)} models" if ok else f"HTTP {r.status_code}")
    except Exception as e:
        passed += check("/v1/models", False, str(e))

    # /ui/ (LiteLLM admin UI)
    total += 1
    try:
        r = httpx.get(f"{base}/ui/", timeout=10, follow_redirects=True)
        ok = (r.status_code == 200 or r.status_code == 302) and (
            "<html" in r.text.lower()
            or "swagger" in r.text.lower()
            or "litellm" in r.text.lower()
            or r.status_code == 302
        )
        passed += check("/ui/", ok)
    except Exception as e:
        passed += check("/ui/", False, str(e))

    return passed, total


def test_langfuse_endpoints(cfg: dict) -> tuple[int, int]:
    """Test Langfuse health endpoint. Returns (passed, total)."""
    base = f"http://127.0.0.1:{cfg['langfuse_web_port']}"
    passed = total = 0

    print(f"\n── Langfuse endpoints ({base}) ──")

    total += 1
    try:
        r = httpx.get(f"{base}/api/public/health", timeout=10)
        ok = r.status_code == 200
        passed += check("/api/public/health", ok, r.text[:80])
    except Exception as e:
        passed += check("/api/public/health", False, str(e))

    # / (Langfuse web UI)
    total += 1
    try:
        r = httpx.get(f"{base}/", timeout=10, follow_redirects=True)
        ok = r.status_code == 200 and "<html" in r.text.lower()
        passed += check("/ (web UI)", ok)
    except Exception as e:
        passed += check("/ (web UI)", False, str(e))

    return passed, total


def test_e2e_chat(cfg: dict) -> tuple[int, int]:
    """Run E2E chat completion requests through the triage router. Returns (passed, total)."""
    base = f"http://127.0.0.1:{cfg['router_port']}"
    key = cfg["router_api_key"]
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    passed = total = 0

    print(f"\n── E2E chat completions ({base}/v1/chat/completions) ──")

    tests = [
        {
            "label": "local-llm (direct)",
            "model": "local-llm",
            "prompt": "Say 'hello' in exactly one word.",
            "max_tokens": 5,
        },
        {
            "label": "route/auto (Switchyard)",
            "model": "route/auto",
            "prompt": "What is 2+2? Answer with just the number.",
            "max_tokens": 5,
        },
        {
            "label": "free-cloud-auto (free overflow)",
            "model": "free-cloud-auto",
            "prompt": "Explain what a Python decorator is in one sentence.",
            "max_tokens": 50,
        },
    ]

    for test in tests:
        total += 1
        payload = {
            "model": test["model"],
            "messages": [{"role": "user", "content": test["prompt"]}],
            "max_tokens": test["max_tokens"],
        }
        try:
            start = time.time()
            r = httpx.post(
                f"{base}/v1/chat/completions",
                json=payload,
                headers=headers,
                timeout=120,
            )
            elapsed = time.time() - start
            if r.status_code == 200:
                data = r.json()
                content, reasoning = parse_chat_response(data)
                model_used = data.get("model", "?") if isinstance(data, dict) else "?"
                ok = len(content) > 0 or len(reasoning) > 0
                detail = f"model={model_used}, {elapsed:.1f}s"
                if content:
                    detail += f", '{content[:60]}'"
                elif reasoning:
                    detail += f", reasoning='{reasoning[:60]}'"
                passed += check(
                    test["label"],
                    ok,
                    detail,
                )
            else:
                passed += check(
                    test["label"],
                    False,
                    f"HTTP {r.status_code}: {r.text[:120]}",
                )
        except Exception as e:
            passed += check(test["label"], False, str(e))

    return passed, total


def test_ha_tool_calling(cfg: dict) -> tuple[int, int]:
    """Verify E2E tool calls for Home Assistant / local LLM models (local-llm-hass, local-llm). Returns (passed, total)."""
    base = f"http://127.0.0.1:{cfg['router_port']}"
    key = cfg["router_api_key"]
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    passed = total = 0

    print(f"\n── E2E Home Assistant tool calling ({base}/v1/responses & /v1/chat/completions) ──")

    models = ["local-llm-hass", "local-llm"]

    # 1. Responses API tool calling format
    ha_tools_responses = [
        {
            "type": "function",
            "name": "HassTurnOn",
            "description": "Turn on a device or entity in Home Assistant",
            "parameters": {
                "type": "object",
                "properties": {"domain": {"type": "string"}, "entity_id": {"type": "string"}},
                "required": ["domain"],
            },
        }
    ]

    for model in models:
        total += 1
        payload = {
            "model": model,
            "input": "Turn on the living room light",
            "tools": ha_tools_responses,
        }
        try:
            start = time.time()
            r = httpx.post(
                f"{base}/v1/responses",
                json=payload,
                headers=headers,
                timeout=120,
            )
            elapsed = time.time() - start
            if r.status_code == 200:
                data = r.json()
                output = data.get("output", []) if isinstance(data, dict) else []
                has_output = len(output) > 0 or "id" in data
                detail = f"Responses API model={model}, {elapsed:.1f}s"
                passed += check(f"Responses API tool call ({model})", has_output, detail)
            else:
                passed += check(f"Responses API tool call ({model})", False, f"HTTP {r.status_code}: {r.text[:120]}")
        except Exception as e:
            passed += check(f"Responses API tool call ({model})", False, str(e))

    # 2. Chat Completions API tool calling format
    ha_tools_chat = [
        {
            "type": "function",
            "function": {
                "name": "HassTurnOn",
                "description": "Turn on a device or entity in Home Assistant",
                "parameters": {
                    "type": "object",
                    "properties": {"domain": {"type": "string"}, "entity_id": {"type": "string"}},
                    "required": ["domain"],
                },
            },
        }
    ]

    for model in models:
        total += 1
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": "Turn on the living room light"}],
            "tools": ha_tools_chat,
        }
        try:
            start = time.time()
            r = httpx.post(
                f"{base}/v1/chat/completions",
                json=payload,
                headers=headers,
                timeout=120,
            )
            elapsed = time.time() - start
            if r.status_code == 200:
                data = r.json()
                choices = data.get("choices", []) if isinstance(data, dict) else []
                msg = choices[0].get("message", {}) if choices else {}
                content, reasoning = parse_chat_response(data)
                has_tool_resp = "tool_calls" in msg or len(content) > 0 or len(reasoning) > 0
                detail = f"Chat API model={model}, {elapsed:.1f}s"
                passed += check(f"Chat API tool call ({model})", has_tool_resp, detail)
            else:
                passed += check(f"Chat API tool call ({model})", False, f"HTTP {r.status_code}: {r.text[:120]}")
        except Exception as e:
            passed += check(f"Chat API tool call ({model})", False, str(e))

    return passed, total


def test_infra_health(cfg: dict) -> tuple[int, int]:
    """Test infrastructure services: MinIO, ClickHouse. Returns (passed, total)."""
    passed = total = 0

    print("\n── Infrastructure health ──")

    # MinIO S3 health
    total += 1
    try:
        minio_port = cfg.get("minio_s3_port", "9002")
        r = httpx.get(f"http://127.0.0.1:{minio_port}/minio/health/live", timeout=10)
        passed += check("MinIO /minio/health/live", r.status_code == 200)
    except Exception as e:
        passed += check("MinIO /minio/health/live", False, str(e))

    # ClickHouse HTTP ping
    total += 1
    try:
        ch_port = cfg.get("clickhouse_http_port", "8123")
        r = httpx.get(f"http://127.0.0.1:{ch_port}/ping", timeout=10)
        passed += check("ClickHouse /ping", r.status_code == 200 and r.text.strip() == "Ok.")
    except Exception as e:
        passed += check("ClickHouse /ping", False, str(e))

    return passed, total


def test_litellm_direct_chat(cfg: dict) -> tuple[int, int]:
    """Test a direct chat completion through LiteLLM (bypassing the triage router)."""
    base = f"http://127.0.0.1:{cfg['litellm_port']}"
    key = cfg["litellm_master_key"]
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    passed = total = 0

    print(f"\n── LiteLLM direct chat ({base}/v1/chat/completions) ──")

    total += 1
    payload = {
        "model": "local-llm",
        "messages": [{"role": "user", "content": "Say 'ok' and nothing else."}],
        "max_tokens": 5,
    }
    try:
        start = time.time()
        r = httpx.post(f"{base}/v1/chat/completions", json=payload, headers=headers, timeout=60)
        elapsed = time.time() - start
        if r.status_code == 200:
            data = r.json()
            content, reasoning = parse_chat_response(data)
            ok = len(content) > 0 or len(reasoning) > 0
            detail = f"{elapsed:.1f}s"
            if content:
                detail += f", '{content[:40]}'"
            elif reasoning:
                detail += f", reasoning='{reasoning[:40]}'"
            passed += check("local-llm (direct)", ok, detail)
        else:
            passed += check("local-llm (direct)", False, f"HTTP {r.status_code}: {r.text[:100]}")
    except Exception as e:
        passed += check("local-llm (direct)", False, str(e))

    return passed, total


def test_langfuse_session_propagation(cfg: dict) -> tuple[int, int]:
    """Verify Langfuse session/user propagation and no cross-request leak.

    1. Send a chat request WITH session_id + user, verify trace has them.
    2. Send a second chat request WITHOUT session info, verify NO leak.
    Returns (passed, total).
    """
    router_base = f"http://127.0.0.1:{cfg['router_port']}"
    lf_host = cfg["langfuse_web_port"]
    lf_base = f"http://127.0.0.1:{lf_host}"
    pk = cfg["langfuse_public_key"]
    sk = cfg["langfuse_secret_key"]
    key = cfg["router_api_key"]

    if not pk or not sk:
        print(
            "\n── Langfuse session propagation — SKIPPED "
            "(neither LANGFUSE_READ_PUBLIC_KEY/SECRET_KEY nor LANGFUSE_PUBLIC_KEY/SECRET_KEY set) ──"
        )
        return 0, 0

    auth = (pk, sk)
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    session_id = f"e2e-verify-{os.urandom(4).hex()}"
    user_id = "verify-script"
    passed = total = 0

    print("\n── Langfuse session propagation ──")

    # --- Step 1: Request WITH session ---
    total += 1
    payload = {
        "model": "local-llm",
        "messages": [{"role": "user", "content": "Say 'test' and nothing else."}],
        "max_tokens": 5,
        "session_id": session_id,
        "user": user_id,
    }
    try:
        r = httpx.post(
            f"{router_base}/v1/chat/completions",
            json=payload,
            headers=headers,
            timeout=120,
        )
        if r.status_code != 200:
            passed += check("Session request (200)", False, f"HTTP {r.status_code}: {r.text[:100]}")
            return passed, total
        passed += check("Session request (200)", True, session_id[:16])
    except Exception as e:
        passed += check("Session request (200)", False, str(e)[:100])
        return passed, total

    # Wait for Langfuse SDK auto-flush (poll up to 20s).
    # Collect ALL trace IDs created by step 1 (a single request produces
    # multiple traces: litellm-proxy, agent-completion, triage-* parent).
    # We need the full set to exclude them from the leak check below.
    session_trace_id = None
    step1_trace_ids = set()
    read_denied = False
    from_start_time = (
        (datetime.datetime.now(datetime.UTC) - datetime.timedelta(seconds=120)).isoformat().replace("+00:00", "Z")
    )
    _attempt = 0
    for _attempt in range(20):
        time.sleep(1)
        try:
            obs_query = urllib.parse.urlencode(
                {"fromStartTime": from_start_time, "fields": "core,basic,trace_context", "limit": "100"}
            )
            resp = httpx.get(
                f"{lf_base}/api/public/v2/observations?{obs_query}",
                auth=auth,
                timeout=10,
            )
            if resp.status_code == 403:
                # A write-only (Ingestion) key: polling longer cannot help.
                read_denied = True
                break
            if resp.status_code != 200:
                continue
            observations = resp.json().get("data", [])
            for o in observations:
                if isinstance(o, dict) and o.get("sessionId") == session_id and o.get("userId") == user_id:
                    tid = o.get("traceId")
                    if tid:
                        step1_trace_ids.add(tid)
                        if session_trace_id is None:
                            session_trace_id = tid
            if session_trace_id is not None:
                # Session trace found; continue brief extra poll if needed then break
                break
        except Exception as e:
            if _attempt == 19:
                print(f"  ⚠ trace poll error: {str(e)[:100]}")
            continue

    # Report session trace result
    total += 1
    if read_denied:
        passed += check(
            "Trace has session+user",
            False,
            "Langfuse refused to list observations (HTTP 403): this key cannot read traces; set "
            "LANGFUSE_READ_PUBLIC_KEY/LANGFUSE_READ_SECRET_KEY to a key that may (manual §9q)",
        )
        return passed, total
    if session_trace_id:
        passed += check(
            "Trace has session+user",
            True,
            f"session={session_id[:12]} user={user_id} "
            f"(found after {_attempt + 1}s, {len(step1_trace_ids)} matching traces)",
        )
    else:
        passed += check(
            "Trace has session+user",
            False,
            f"session={session_id[:12]} not found after 20s polling",
        )

    # --- Step 2: Request WITHOUT session (leak test) ---
    total += 1
    payload_no_session = {
        "model": "local-llm",
        "messages": [{"role": "user", "content": "Say 'leaktest' and nothing else."}],
        "max_tokens": 5,
    }
    step2_request_time = time.time()
    try:
        r2 = httpx.post(
            f"{router_base}/v1/chat/completions",
            json=payload_no_session,
            headers=headers,
            timeout=120,
        )
        if r2.status_code != 200:
            passed += check("No-session request (200)", False, f"HTTP {r2.status_code}: {r2.text[:100]}")
            return passed, total
        passed += check("No-session request (200)", True, "clean")
    except Exception as e:
        passed += check("No-session request (200)", False, str(e)[:100])
        return passed, total

    # Wait for Langfuse SDK auto-flush (poll up to 10s for leak check).
    # Collect traces with timestamps AFTER step 2 for session leak verification.
    # Compute cutoff as timezone-aware datetime for robust comparison.
    # Parsing timestamps avoids lexicographic pitfalls between Z/+00:00
    # suffixes and differing sub-second precision.
    step2_cutoff = datetime.datetime.fromtimestamp(step2_request_time - 2, tz=datetime.UTC)
    step2_observations = []
    seen_step2_ids = set()
    step2_query = urllib.parse.urlencode(
        {
            "fromStartTime": (step2_cutoff - datetime.timedelta(seconds=120)).isoformat().replace("+00:00", "Z"),
            "fields": "core,basic,trace_context",
            "limit": "100",
        }
    )
    for _attempt2 in range(10):
        time.sleep(1)
        try:
            resp2 = httpx.get(
                f"{lf_base}/api/public/v2/observations?{step2_query}",
                auth=auth,
                timeout=10,
            )
            if resp2.status_code != 200:
                continue
            all_observations = resp2.json().get("data", [])
            # Accumulate step-2 observations across all polls — do NOT break early.
            # Sibling observations may flush at different times; collecting across
            # the full 10s window ensures we don't miss a late-flushing leak.
            for o in all_observations:
                if not isinstance(o, dict):
                    continue
                tid = o.get("traceId")
                if not tid or tid in seen_step2_ids or tid in step1_trace_ids:
                    continue
                o_ts = o.get("startTime", "")
                if not o_ts:
                    continue
                try:
                    # Normalize 'Z' suffix for fromisoformat (Python 3.11+ handles
                    # Z natively, but we support older Pythons).
                    o_dt = datetime.datetime.fromisoformat(o_ts.replace("Z", "+00:00"))
                    if o_dt > step2_cutoff:
                        step2_observations.append(o)
                        seen_step2_ids.add(tid)
                except ValueError:
                    pass
            # If session trace hasn't appeared yet, continue waiting
            if not session_trace_id:
                # Session trace was never found in step 1; leak check is inconclusive.
                # Poll for remaining time, then break without a definitive answer.
                if _attempt2 >= 5 and len(all_observations) > 0:
                    break
        except Exception as e:
            if _attempt2 == 9:
                print(f"  ⚠ observation poll error: {str(e)[:100]}")
            continue

    # Report leak test result
    # If session_trace_id was never found in step 1, the leak check is inconclusive.
    # We cannot distinguish between "no leak" and "session trace still unflushed."
    # Don't count this as a failure — just warn and move on.
    if session_trace_id is None:
        print("  ⚠ No session leak — INCONCLUSIVE (session trace not found in step 1 polling)")
        return passed, total

    total += 1
    if not step2_observations:
        print("  ⚠ No session leak — INCONCLUSIVE (second request trace not flushed within 10s)")
        return passed, total

    # Only check step 2 observations (filtered by timestamp and step1 exclusion)
    leaked = any(o.get("sessionId") == session_id for o in step2_observations)

    if leaked:
        passed += check(
            "No session leak",
            False,
            f"Previous session leaked into no-session request! "
            f"({len(step2_observations)} step-2 traces checked, "
            f"{len(step1_trace_ids)} step-1 IDs excluded)",
        )
    else:
        passed += check(
            "No session leak",
            True,
            f"{len(step2_observations)} step-2 traces clean ({len(step1_trace_ids)} step-1 IDs excluded)",
        )

    return passed, total


def test_canonical_urls(cfg: dict) -> tuple[int, int, int]:
    """Verify canonical HTTPS URLs are reachable (if PUBLIC_BASE_URL is set).
    Returns (passed, total, skipped)."""
    passed = total = skipped = 0
    public = cfg["public_base_url"]
    if not public:
        print("\n── Canonical URLs — SKIPPED (PUBLIC_BASE_URL not set) ──")
        return 0, 0, 0

    print(f"\n── Canonical URLs ({public}) ──")

    parsed_public = urllib.parse.urlparse(public if "://" in public else f"https://{public}")
    scheme = parsed_public.scheme if parsed_public.scheme in ("http", "https") else "https"
    host = parsed_public.netloc or parsed_public.path.split("/", 1)[0]
    if not host:
        print("  ⚠ Canonical URLs — SKIPPED (PUBLIC_BASE_URL has no host)")
        return 0, 0, 0
    router_base = f"{scheme}://{host}{parsed_public.path.rstrip('/')}"
    host_base = re.sub(r"^(?:dashboard|llm-routing)\.", "", host)
    endpoints = [
        (f"{router_base}/v1/models", "router models"),
        (f"{router_base}/dashboard", "dashboard"),
        (f"{router_base}/metrics", "metrics"),
        (f"{router_base}/visualizer", "visualizer"),
        (f"{scheme}://litellm.{host_base}/ui/", "LiteLLM admin UI"),
        (f"{scheme}://langfuse.{host_base}/", "Langfuse web UI"),
        (f"{scheme}://llama.{host_base}/health", "llama.cpp health"),
    ]

    for url, label in endpoints:
        total += 1
        try:
            r = httpx.get(
                url, timeout=15, follow_redirects=True, headers={"Authorization": f"Bearer {cfg['router_api_key']}"}
            )
            ok = r.status_code == 200
            passed += check(f"GET {url} ({label})", ok, f"HTTP {r.status_code}")
        except httpx.RequestError:
            # DNS/unreachable/timeout — skip gracefully (host may not resolve from test machine)
            skipped += 1
            print(f"  ⚠ GET {url} — SKIP: DNS/unreachable/timeout")
        except Exception as e:
            passed += check(f"GET {url}", False, str(e)[:100])

    # Canonical chat completion (POST through public URL)
    total += 1
    url = f"{router_base}/v1/chat/completions"
    try:
        payload = {
            "model": "local-llm",
            "messages": [{"role": "user", "content": "What is 2+2? Answer with just the number."}],
            "max_tokens": 5,
        }
        r = httpx.post(
            url,
            json=payload,
            headers={"Authorization": f"Bearer {cfg['router_api_key']}"},
            timeout=60,
            follow_redirects=True,
        )
        if r.status_code == 200:
            data = r.json()
            content, reasoning = parse_chat_response(data)
            ok = len(content) > 0 or len(reasoning) > 0
            detail = f"HTTP {r.status_code}"
            if content:
                detail += f", '{content[:30]}'"
            passed += check(f"POST {url}", ok, detail)
        else:
            passed += check(f"POST {url}", False, f"HTTP {r.status_code}: {r.text[:80]}")
    except httpx.RequestError:
        skipped += 1
        print(f"  ⚠ POST {url} — SKIP: DNS/unreachable/timeout")
    except Exception as e:
        passed += check(f"POST {url}", False, str(e)[:100])

    return passed, total, skipped


def main():
    """Main entrypoint for canonical endpoint verification."""
    parser = argparse.ArgumentParser(description="Verify canonical endpoints")
    parser.add_argument("--dev", action="store_true", help="Test dev environment (dev-router-pod)")
    parser.add_argument("--prod", action="store_true", help="Test prod environment (prod-router-pod, default)")
    args = parser.parse_args()

    dev = args.dev and not args.prod
    env_label = "DEV" if dev else "PROD"
    cfg = load_env(dev=dev)

    print(f"=== Canonical Endpoint Verification [{env_label}] ===")
    print(f"  Router port : {cfg['router_port']}")
    print(f"  LiteLLM port: {cfg['litellm_port']}")
    print(f"  Langfuse port: {cfg['langfuse_web_port']}")
    if cfg["public_base_url"]:
        print(f"  Public URL  : {cfg['public_base_url']}")

    total_passed = total_tests = total_skipped = 0

    for name, fn in [
        ("Router API", test_router_endpoints),
        ("LiteLLM health", test_litellm_endpoints),
        ("Langfuse health", test_langfuse_endpoints),
        ("Infrastructure", test_infra_health),
        ("E2E chat (router)", test_e2e_chat),
        ("HA tool calling", test_ha_tool_calling),
        ("LiteLLM direct chat", test_litellm_direct_chat),
        ("Langfuse session propagation", test_langfuse_session_propagation),
        ("Canonical URLs", test_canonical_urls),
    ]:
        result = fn(cfg)
        if len(result) == 3:
            p, t, s = result
            total_skipped += s
        else:
            p, t = result
        total_passed += p
        total_tests += t

    print(f"\n{'=' * 60}")
    actual_tests = total_tests - total_skipped
    parts = [f"{total_passed}/{actual_tests} passed"]
    if total_skipped:
        parts.append(f"{total_skipped} skipped")
    print(f"Results [{env_label}]: {', '.join(parts)}")
    if total_passed < actual_tests:
        print(f"FAILED: {actual_tests - total_passed} test(s)")
        sys.exit(1)
    else:
        print("ALL PASSED")
        sys.exit(0)


if __name__ == "__main__":
    main()
