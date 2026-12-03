from unittest.mock import AsyncMock, patch

import pytest

import router.main as main


@pytest.fixture(autouse=True)
def reset_globals():
    """Reset global variables related to cooldowns and redis."""
    original_client = main._redis_client
    original_last_attempt = main._redis_last_init_attempt

    main._redis_client = None
    main._redis_last_init_attempt = 0.0

    yield

    main._redis_client = original_client
    main._redis_last_init_attempt = original_last_attempt


@pytest.mark.asyncio
@patch("router.main.get_redis")
async def test_save_cooldowns_no_redis(mock_get_redis):
    mock_get_redis.return_value = None
    await main.save_cooldowns_to_valkey()
    mock_get_redis.assert_called_once()


@pytest.mark.asyncio
@patch("router.main.get_redis")
@patch("router.main.get_breaker")
async def test_save_cooldowns_calls_breaker(mock_get_breaker, mock_get_redis):
    mock_redis = AsyncMock()
    mock_get_redis.return_value = mock_redis

    mock_breaker = AsyncMock()
    mock_get_breaker.return_value = mock_breaker

    await main.save_cooldowns_to_valkey()
    mock_breaker.save_to_valkey.assert_awaited_once_with(mock_redis)


@pytest.mark.asyncio
@patch("router.main.get_redis")
@patch("router.main.get_breaker")
@patch("router.main.time.monotonic")
async def test_save_cooldowns_exception(mock_monotonic, mock_get_breaker, mock_get_redis):
    mock_redis = AsyncMock()
    mock_get_redis.return_value = mock_redis

    mock_breaker = AsyncMock()
    mock_breaker.save_to_valkey.side_effect = Exception("Test Error")
    mock_get_breaker.return_value = mock_breaker

    mock_monotonic.return_value = 100.0

    await main.save_cooldowns_to_valkey()

    assert main._redis_client is None
    assert main._redis_last_init_attempt == 100.0


@pytest.mark.asyncio
@patch("router.main.save_cooldowns_to_valkey", new_callable=AsyncMock)
@patch("router.main.sync_cooldowns_from_valkey", new_callable=AsyncMock)
async def test_valkey_cooldown_persistence_wrapper(mock_sync, mock_save):
    persistence = main.ValkeyCooldownPersistence()
    await persistence.sync()
    mock_sync.assert_called_once()
    await persistence.save()
    mock_save.assert_called_once()
