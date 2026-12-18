import re
import pytest
from playwright.async_api import Page, expect


@pytest.mark.anyio
async def test_dashboard_title_and_layout(page: Page, base_url: str):
    """Verify that the revamped Control Center loads with title, structure, and widgets."""
    await page.goto(f"{base_url}/dashboard")

    # Title check
    await expect(page).to_have_title("LLM-Routing — Control Center")

    # Header check
    header = page.locator("header")
    await expect(header.locator(".logo-text")).to_contain_text("LLM-Routing")
    await expect(header.locator(".dashboard-title")).to_contain_text("Control Center")

    # Dead visualizer header link should not be shown on /dashboard
    assert await page.locator("#visualizer-link").count() == 0

    # System Health Map services check
    service_names = await page.locator(".service-name").all_text_contents()
    expected_services = [
        "Triage Router",
        "LiteLLM Proxy",
        "Valkey Cache",
        "Langfuse Traces",
        "x570-llm",
        "gx10-llm",
        "local-embed",
        "local-classifier",
        "local-stt",
        "FreeLLMAPI",
        "Hindsight",
    ]
    for s in expected_services:
        assert any(s in name for name in service_names), f"Missing service {s} in health map"

    # Metric card labels
    metric_labels = await page.locator(".metric-label").all_text_contents()
    assert any("Total API Calls" in label for label in metric_labels)
    assert any("Last Selected Target" in label for label in metric_labels)
    assert any("Avg Decision Time" in label for label in metric_labels)
    assert any("Avg Proxy Time" in label for label in metric_labels)
    assert any("Local Route Share" in label for label in metric_labels)

    # Token usage strip
    await expect(page.locator("#p-tokens")).to_be_visible()
    await expect(page.locator("#c-tokens")).to_be_visible()
    await expect(page.locator("#t-tokens")).to_be_visible()

    # Core telemetry cards
    await expect(page.locator("#switchyard-routes-container")).to_be_visible()
    await expect(page.locator("#local-pool-container")).to_be_visible()
    await expect(page.locator("#recent-activity-container")).to_be_visible()
    await expect(page.locator("#cost-quota-container")).to_be_visible()

    # Footer verification
    footer = page.locator("footer")
    await expect(footer).to_contain_text("LLM-Routing Control Center")


@pytest.mark.anyio
async def test_dashboard_live_polling_dom_updates(page: Page, base_url: str):
    """Test that periodic stats polling dynamically updates DOM metrics and rendered partials."""
    mock_stats = {
        "litellm_status": True,
        "valkey_status": True,
        "llama_server_status": True,
        "langfuse_status": True,
        "total_requests": 8844,
        "last_triage_decision": "openrouter-auto-code",
        "avg_triage_latency_ms": 14.2,
        "avg_proxy_latency_ms": 38.5,
        "p_tokens": 120500,
        "c_tokens": 84200,
        "t_tokens": 204700,
        "switchyard": {"local_pct": 82.5},
        "switchyard_auto_base_threshold": 0.72,
        "switchyard_threshold_source": "valkey",
        "switchyard_routes_html": "<div class='mock-sy'>Switchyard Updated</div>",
        "local_pool_html": "<div class='mock-pool'>Pool Updated</div>",
        "recent_activity_html": "<div class='mock-activity'>Activity Updated</div>",
        "health_map_html": (
            "<span id='litellm-status' class='badge badge-online'>Online</span>"
            "<span id='valkey-status' class='badge badge-online'>Online</span>"
            "<span id='x570-llm-status' class='badge badge-online'>Online</span>"
        ),
        "cost_quota_html": "<div class='mock-cost'>Spend Updated</div>",
    }

    await page.route(
        "**/api/dashboard-stats*",
        lambda route: route.fulfill(status=200, content_type="application/json", json=mock_stats),
    )

    await page.goto(f"{base_url}/dashboard")
    await page.evaluate("refreshStats()")

    await expect(page.locator("#total-requests")).to_have_text("8844")
    await expect(page.locator("#last-triage-decision")).to_have_text("openrouter-auto-code")
    await expect(page.locator("#avg-triage-latency")).to_have_text("14.2 ms")
    await expect(page.locator("#avg-proxy-latency")).to_have_text("38.5 ms")
    await expect(page.locator("#local-share-pct")).to_have_text("82.5%")

    await expect(page.locator("#p-tokens")).to_have_text("120,500")
    await expect(page.locator("#c-tokens")).to_have_text("84,200")
    await expect(page.locator("#t-tokens")).to_have_text("204,700")

    await expect(page.locator("#switchyard-routes-container")).to_contain_text("Switchyard Updated")
    await expect(page.locator("#local-pool-container")).to_contain_text("Pool Updated")
    await expect(page.locator("#recent-activity-container")).to_contain_text("Activity Updated")
    await expect(page.locator("#cost-quota-container")).to_contain_text("Spend Updated")
    await expect(page.locator("#litellm-status")).to_have_class(re.compile(r"badge-online"))
    await expect(page.locator("#x570-llm-status")).to_have_class(re.compile(r"badge-online"))


@pytest.mark.anyio
async def test_dashboard_offline_service_status_badges(page: Page, base_url: str):
    """Test that offline services render badge-offline classes and Offline text."""
    mock_stats = {
        "total_requests": 0,
        "last_triage_decision": "None",
        "avg_triage_latency_ms": 0.0,
        "avg_proxy_latency_ms": 0.0,
        "p_tokens": 0,
        "c_tokens": 0,
        "t_tokens": 0,
        "health_map_html": (
            "<span id='litellm-status' class='badge badge-offline'>Offline</span>"
            "<span id='valkey-status' class='badge badge-offline'>Offline</span>"
            "<span id='x570-llm-status' class='badge badge-offline'>Offline</span>"
            "<span id='langfuse-status' class='badge badge-offline'>Offline</span>"
        ),
    }

    await page.route(
        "**/api/dashboard-stats*",
        lambda route: route.fulfill(status=200, content_type="application/json", json=mock_stats),
    )

    await page.goto(f"{base_url}/dashboard")
    await page.evaluate("refreshStats()")

    for badge_id in ("#litellm-status", "#valkey-status", "#x570-llm-status", "#langfuse-status"):
        await expect(page.locator(badge_id)).to_have_class(re.compile(r"badge-offline"))
        await expect(page.locator(badge_id)).to_contain_text("Offline")


@pytest.mark.anyio
async def test_dashboard_quick_links_accessibility_and_security(page: Page, base_url: str):
    """Verify that external console links have security attributes (target, rel) and accessible descriptions."""
    await page.goto(f"{base_url}/dashboard")

    links = await page.locator(".status-container .btn-group a").all()
    assert len(links) >= 6, "Expected 6 active console quick links"

    for link in links:
        target = await link.get_attribute("target")
        rel = await link.get_attribute("rel")
        aria_describedby = await link.get_attribute("aria-describedby")
        inner_text = await link.inner_text()

        assert target == "_blank", f"Link {inner_text} missing target='_blank'"
        assert "noopener" in (rel or "") and "noreferrer" in (rel or ""), (
            f"Link {inner_text} missing secure rel attribute"
        )
        assert aria_describedby == "new-tab-desc", f"Link {inner_text} missing aria-describedby for accessibility"


@pytest.mark.anyio
async def test_dashboard_responsive_mobile_viewport(page: Page, base_url: str):
    """Verify that the dashboard renders cleanly on narrow mobile viewports."""
    await page.set_viewport_size({"width": 375, "height": 667})
    await page.goto(f"{base_url}/dashboard")

    await expect(page.locator("header")).to_be_visible()
    await expect(page.locator(".metrics-grid")).to_be_visible()
    await expect(page.locator(".table-wrapper")).to_be_visible()
    await expect(page.locator("footer")).to_be_visible()
