import json
import os
import hashlib
from typing import Any, Dict, Optional

import redis

_redis_client: Optional[redis.Redis] = None


def get_redis_client() -> redis.Redis:
    """获取全局 Redis 客户端（延迟初始化）。"""
    global _redis_client
    if _redis_client is None:
        url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
        _redis_client = redis.Redis.from_url(url, decode_responses=True)
    return _redis_client


def make_cache_key(prefix: str, payload: Dict[str, Any]) -> str:
    """根据请求内容生成稳定的缓存 key。"""
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    h = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]
    return f"{prefix}:{h}"

