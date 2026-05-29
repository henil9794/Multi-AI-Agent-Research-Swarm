"""Redis connection and research-state caching.

Used to cache in-flight / completed research state by ``session_id`` with a TTL.
State is serialized to JSON; Pydantic models are encoded via ``model_dump``.
All operations degrade gracefully: if Redis is unreachable, the helpers log a
warning and return ``None`` instead of raising, so the pipeline keeps running.
"""

from __future__ import annotations

import json
from typing import Any, Optional

import redis

from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)

_client: Optional[redis.Redis] = None


def get_redis_client() -> redis.Redis:
    """Return a singleton Redis client."""
    global _client
    if _client is None:
        _client = redis.Redis.from_url(settings.redis_url, decode_responses=True)
    return _client


def _json_default(obj: Any) -> Any:
    """Serialize Pydantic models and other non-JSON types best-effort."""
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    return str(obj)


def cache_state(session_id: str, state: dict) -> bool:
    """Cache a research ``state`` dict under ``session_id`` with the configured TTL."""
    try:
        client = get_redis_client()
        payload = json.dumps(state, default=_json_default)
        client.setex(f"session:{session_id}", settings.redis_ttl_seconds, payload)
        return True
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Redis cache_state failed: {e}")
        return False


def get_cached_state(session_id: str) -> Optional[dict]:
    """Return the cached state dict for ``session_id`` or ``None`` if missing."""
    try:
        client = get_redis_client()
        payload = client.get(f"session:{session_id}")
        if payload is None:
            return None
        return json.loads(payload)
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Redis get_cached_state failed: {e}")
        return None
