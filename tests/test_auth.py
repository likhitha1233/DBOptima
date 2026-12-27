"""Authentication, public routes, proxy header and rate limiter tests."""

import pytest
from starlette.requests import Request

from app.core.config import settings
from app.core.security import (
    RateLimitConfig,
    InMemoryRateLimiter,
    api_key_authenticator,
)

from .conftest import TEST_KEY


def make_request(headers=None):
    raw_headers = [
        (k.lower().encode(), v.encode()) for k, v in (headers or {}).items()
    ]
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/api/v1/metrics",
        "headers": raw_headers,
        "client": ("10.0.0.5", 12345),
        "scheme": "http",
        "query_string": b"",
        "server": ("testserver", 80),
    }
    return Request(scope)


@pytest.mark.parametrize("path", ["/", "/ping", "/health", "/api/v1/ping", "/api/v1/health"])
def test_public_routes_need_no_key(client, path):
    response = client.get(path)
    assert response.status_code == 200


@pytest.mark.parametrize(
    "path",
    [
        "/api/v1/metrics",
        "/api/v1/predictions",
        "/info",
        "/system/status",
        "/api/v1/queries/slow",
    ],
)
def test_protected_routes_return_401_without_key(client, path):
    response = client.get(path)
    assert response.status_code == 401
    assert response.headers.get("www-authenticate") == "Bearer"


def test_wrong_key_returns_403(client):
    response = client.get("/api/v1/metrics", headers={"Authorization": "Bearer wrong-key"})
    assert response.status_code == 403


def test_missing_bearer_scheme_returns_401(client):
    response = client.get("/api/v1/metrics", headers={"Authorization": TEST_KEY})
    assert response.status_code == 401


def test_valid_key_returns_200(client, auth_headers):
    response = client.get("/api/v1/metrics", headers=auth_headers)
    assert response.status_code == 200


def test_security_headers_present(client):
    response = client.get("/health")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["x-request-id"]


def test_disable_auth_env_allows_without_key(client, monkeypatch):
    monkeypatch.setenv("DISABLE_AUTH", "true")
    try:
        response = client.get("/api/v1/metrics")
        assert response.status_code == 200
    finally:
        monkeypatch.delenv("DISABLE_AUTH", raising=False)


def test_trust_proxy_headers_is_false_by_default():
    assert settings.trust_proxy_headers is False


def test_forwarded_for_is_ignored_by_default(monkeypatch):
    monkeypatch.setenv("TRUST_PROXY_HEADERS", "false")
    request = make_request({"x-forwarded-for": "198.51.100.7"})
    assert api_key_authenticator.get_client_id_from_request(request) == "ip:10.0.0.5"


def test_forwarded_for_is_used_only_when_enabled(monkeypatch):
    monkeypatch.setenv("TRUST_PROXY_HEADERS", "true")
    request = make_request({"x-forwarded-for": "198.51.100.7, 10.0.0.5"})
    try:
        assert api_key_authenticator.get_client_id_from_request(request) == "ip:198.51.100.7"
    finally:
        monkeypatch.delenv("TRUST_PROXY_HEADERS", raising=False)


def test_api_keys_are_stored_hashed():
    assert TEST_KEY not in api_key_authenticator.api_keys
    assert api_key_authenticator.hash_api_key(TEST_KEY) in api_key_authenticator.api_keys
    assert api_key_authenticator.validate_api_key(TEST_KEY)["name"] == "default"
    assert api_key_authenticator.validate_api_key("wrong-key") is None


def test_rate_limiter_blocks_after_limit():
    limiter = InMemoryRateLimiter(RateLimitConfig(requests_per_minute=2, requests_per_hour=10, requests_per_day=10))
    assert limiter.is_allowed("client-a")[0] is True
    assert limiter.is_allowed("client-a")[0] is True
    allowed, info = limiter.is_allowed("client-a")
    assert allowed is False
    assert info["limit"] == 2
    limiter.reset()
    assert limiter.is_allowed("client-a")[0] is True
