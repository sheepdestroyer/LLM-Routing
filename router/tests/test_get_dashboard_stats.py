"""Unit tests for /api/dashboard-stats HTML partial rendering."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import Request


@pytest.mark.asyncio
async def test_get_dashboard_stats():
    from router import main

    mock_request = MagicMock(spec=Request)
    mock_data = {"key": "value"}

    mock_template = MagicMock()
    mock_template.render.return_value = "<div>Mocked HTML</div>"

    with (
        patch("router.main.get_dashboard_data", new_callable=AsyncMock) as mock_get_dashboard_data,
        patch("router.main.templates.get_template") as mock_get_template,
    ):
        mock_get_dashboard_data.return_value = mock_data
        mock_get_template.return_value = mock_template

        result = await main.get_dashboard_stats(mock_request)

        mock_get_dashboard_data.assert_called_once()

        expected_partials = [
            "partials/switchyard_routes.html",
            "partials/local_pool.html",
            "partials/recent_activity.html",
            "partials/health_map.html",
            "partials/cost_quota.html",
        ]
        for partial in expected_partials:
            mock_get_template.assert_any_call(partial)

        assert mock_get_template.call_count == len(expected_partials)
        expected_context = {"request": mock_request, "data": mock_data}
        mock_template.render.assert_called_with(expected_context)

        assert result["key"] == "value"
        assert result["switchyard_routes_html"] == "<div>Mocked HTML</div>"
        assert result["local_pool_html"] == "<div>Mocked HTML</div>"
        assert result["recent_activity_html"] == "<div>Mocked HTML</div>"
        assert result["health_map_html"] == "<div>Mocked HTML</div>"
        assert result["cost_quota_html"] == "<div>Mocked HTML</div>"
        assert "oauth_banner_html" not in result
        assert "goose_html" not in result
