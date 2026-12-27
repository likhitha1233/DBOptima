"""API-key authentication, in-memory rate limiting and security headers.

Authentication fails closed by default. Use API_KEYS (comma separated) or
API_KEY_1..API_KEY_9 to configure keys. DISABLE_AUTH=true is for local
development only. Rate limiting uses client IP; X-Forwarded-For is ignored
unless TRUST_PROXY_HEADERS=true.
"""

import hashlib
import logging
import os
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Optional

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .config import settings

logger = logging.getLogger(__name__)

PUBLIC_PATHS = {
    "/",
    "/health",
    "/ping",
    "/api/v1/health",
    "/api/v1/ping",
    "/docs",
    "/redoc",
    "/openapi.json",
}


@dataclass
class RateLimitConfig:
    requests_per_minute: int = 60
    requests_per_hour: int = 1000
    requests_per_day: int = 10000


class InMemoryRateLimiter:
    """Sliding-window rate limiter held in process memory."""

    def __init__(self, config: RateLimitConfig):
        self.config = config
        self.requests = defaultdict(lambda: defaultdict(deque))
        self.last_cleanup = time.time()

    def is_allowed(self, client_id: str) -> tuple:
        now = time.time()
        client_requests = self.requests[client_id]
        windows = [
            (60, self.config.requests_per_minute, "minute"),
            (3600, self.config.requests_per_hour, "hour"),
            (86400, self.config.requests_per_day, "day"),
        ]
        for window_size, max_requests, window_name in windows:
            window_requests = client_requests[window_size]
            while window_requests and window_requests[0] < now - window_size:
                window_requests.popleft()
            if len(window_requests) >= max_requests:
                return False, {
                    "allowed": False,
                    "limit": max_requests,
                    "remaining": 0,
                    "reset_time": int(window_requests[0] + window_size),
                    "window": window_name,
                }
        for window_size, _, _ in windows:
            self.requests[client_id][window_size].append(now)
        remaining = max(0, self.config.requests_per_minute - len(client_requests[60]))
        return True, {
            "allowed": True,
            "limit": self.config.requests_per_minute,
            "remaining": remaining,
            "reset_time": int(now + 60),
            "window": "minute",
        }

    def reset(self):
        self.requests.clear()


class APIKeyAuthenticator:
    """Hashes API keys from the environment and validates bearer tokens."""

    def __init__(self):
        self.security = HTTPBearer(auto_error=False)
        self.api_keys: Dict[str, Dict[str, Any]] = {}
        self.reload()

    @staticmethod
    def hash_api_key(api_key: str) -> str:
        return hashlib.sha256(api_key.encode()).hexdigest()

    def reload(self) -> None:
        keys: Dict[str, Dict[str, Any]] = {}

        def add(value: str, name: str) -> None:
            if value:
                keys[self.hash_api_key(value)] = {
                    "name": name,
                    "permissions": ["read", "write"],
                    "created_at": datetime.now().isoformat(),
                    "last_used": None,
                }

        for raw in os.getenv("API_KEYS", "").split(","):
            add(raw.strip(), "default")
        for i in range(1, 10):
            add(os.getenv(f"API_KEY_{i}", ""), f"key_{i}")
        self.api_keys = keys
        logger.info("Loaded %d API keys", len(keys))

    def validate_api_key(self, api_key: str) -> Optional[Dict[str, Any]]:
        if not api_key:
            return None
        key_info = self.api_keys.get(self.hash_api_key(api_key))
        if key_info:
            key_info = key_info.copy()
            key_info["last_used"] = datetime.now().isoformat()
            self.api_keys[self.hash_api_key(api_key)] = key_info
            return key_info
        return None

    def get_client_id_from_request(self, request: Request) -> str:
        auth_header = request.headers.get("authorization", "")
        if auth_header.lower().startswith("bearer "):
            key_info = self.validate_api_key(auth_header[7:].strip())
            if key_info:
                return f"api_key:{key_info['name']}"
        client_ip = request.client.host if request.client else "unknown"
        if settings.trust_proxy_headers:
            forwarded_for = request.headers.get("x-forwarded-for")
            if forwarded_for:
                client_ip = forwarded_for.split(",")[0].strip()
        return f"ip:{client_ip}"


api_key_authenticator = APIKeyAuthenticator()
rate_limiter = InMemoryRateLimiter(
    RateLimitConfig(
        requests_per_minute=settings.rate_limit_per_minute,
        requests_per_hour=settings.rate_limit_per_hour,
        requests_per_day=settings.rate_limit_per_day,
    )
)


async def get_api_key(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(
        api_key_authenticator.security
    ),
) -> Dict[str, Any]:
    """Require a valid API key unless the path is public or DISABLE_AUTH=true."""
    if request.url.path in PUBLIC_PATHS:
        return {"authenticated": False, "skip": True}
    if settings.disable_auth:
        logger.warning("Authentication disabled - development mode")
        return {"authenticated": True, "name": "dev_mode", "skip": False}
    if not credentials:
        raise HTTPException(
            status_code=401,
            detail="API key required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    key_info = api_key_authenticator.validate_api_key(credentials.credentials)
    if not key_info:
        raise HTTPException(
            status_code=403,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return {"authenticated": True, **key_info}


async def rate_limit_check(request: Request) -> Dict[str, Any]:
    """Apply the in-memory rate limit per API key or client IP."""
    if request.url.path in PUBLIC_PATHS or settings.disable_rate_limit:
        return {"allowed": True, "skip": True}
    client_id = api_key_authenticator.get_client_id_from_request(request)
    allowed, info = rate_limiter.is_allowed(client_id)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded",
            headers={
                "X-RateLimit-Limit": str(info["limit"]),
                "X-RateLimit-Remaining": "0",
                "X-RateLimit-Reset": str(info["reset_time"]),
                "Retry-After": str(max(1, info["reset_time"] - int(time.time()))),
            },
        )
    return {"allowed": True, **info}


async def security_check(
    request: Request,
    api_key_info: Dict[str, Any] = Depends(get_api_key),
    rate_limit_info: Dict[str, Any] = Depends(rate_limit_check),
) -> Dict[str, Any]:
    """Combined authentication and rate-limit dependency."""
    return {
        "authenticated": api_key_info.get("authenticated", False),
        "rate_limited": rate_limit_info.get("allowed", True),
        "api_key_name": api_key_info.get("name", "anonymous"),
        "client_id": api_key_authenticator.get_client_id_from_request(request),
        "rate_limit_info": rate_limit_info,
    }


async def add_security_headers(request: Request, call_next):
    """Add baseline security headers to every response."""
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response
