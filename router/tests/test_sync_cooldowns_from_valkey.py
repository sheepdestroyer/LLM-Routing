from unittest.mock import AsyncMock, patch

import pytest

import router.main
from router.main import sync_cooldowns_from_valkey


@pytest.fixture
def mock_globals():
    orig_redis_client = getattr(router.main, "_redis_client", None)
    orig_redis_last_init = getattr(router.main, "_redis_last_init_attempt", 0.0)

    router.main._redis_client = "dummy_client"
    router.main._redis_last_init_attempt = 0.0

    yield

    router.main._redis_client = orig_redis_client
    router.main._redis_last_init_attempt = orig_redis_last_init


@pytest.fixture
def mock_redis():
    return AsyncMock()


@pytest.fixture
def mock_breaker():
    return AsyncMock()


@pytest.mark.asyncio
async def test_sync_no_redis(mock_globals):
    with patch("router.main.get_redis", return_value=None), patch("router.main.get_breaker") as mock_get_breaker:
        await sync_cooldowns_from_valkey()
        mock_get_breaker.assert_not_called()


@pytest.mark.asyncio
async def test_sync_redis_calls_breaker(mock_globals, mock_redis, mock_breaker):
    with (
        patch("router.main.get_redis", return_value=mock_redis),
        patch("router.main.get_breaker", return_value=mock_breaker),
    ):
        await sync_cooldowns_from_valkey()
        mock_breaker.sync_from_valkey.assert_awaited_once_with(mock_redis)


@pytest.mark.asyncio
async def test_sync_redis_exception(mock_globals, mock_redis, mock_breaker):
    mock_breaker.sync_from_valkey.side_effect = Exception("Redis error")

    router.main._redis_client = mock_redis
    router.main._redis_last_init_attempt = 0.0

    with (
        patch("router.main.get_redis", return_value=mock_redis),
        patch("router.main.get_breaker", return_value=mock_breaker),
        patch("router.main.time.monotonic", return_value=123.45),
    ):
        await sync_cooldowns_from_valkey()

        assert router.main._redis_client is None
        assert router.main._redis_last_init_attempt == 123.45
