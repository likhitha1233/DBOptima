"""Configuration tests: one env name per setting, SQLite default, no silent fallback."""

import pytest

from app.core.config import Settings


def make_settings(monkeypatch, **env):
    for key in (
        "DB_TYPE", "DB_HOST", "DB_PORT", "DB_NAME", "DB_USERNAME", "DB_PASSWORD", "CORS_ORIGINS",
        "DISABLE_AUTH", "DISABLE_RATE_LIMIT", "TRUST_PROXY_HEADERS", "CORS_ALLOW_CREDENTIALS",
    ):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return Settings()


def test_defaults_are_sqlite(monkeypatch):
    settings = make_settings(monkeypatch)
    assert settings.db_type == "sqlite"
    assert settings.database_url == "sqlite:///dbms_demo.db"


def test_default_auth_is_fail_closed(monkeypatch):
    settings = make_settings(monkeypatch)
    assert settings.disable_auth is False
    assert settings.disable_rate_limit is False
    assert settings.trust_proxy_headers is False


def test_server_database_without_credentials_raises(monkeypatch):
    settings = make_settings(monkeypatch, DB_TYPE="postgresql")
    with pytest.raises(ValueError):
        _ = settings.database_url


def test_postgresql_url_is_built_with_credentials(monkeypatch):
    settings = make_settings(
        monkeypatch,
        DB_TYPE="postgresql",
        DB_HOST="db.example.test",
        DB_PORT="5433",
        DB_NAME="dboptima",
        DB_USERNAME="user",
        DB_PASSWORD="pass",
    )
    url = settings.database_url
    assert url.startswith("postgresql+psycopg2://")
    assert "db.example.test:5433/dboptima" in url


def test_mysql_url_is_built_with_credentials(monkeypatch):
    settings = make_settings(
        monkeypatch,
        DB_TYPE="mysql",
        DB_HOST="mysql.example.test",
        DB_NAME="dboptima",
        DB_USERNAME="user",
        DB_PASSWORD="pass",
    )
    assert settings.database_url.startswith("mysql+pymysql://")


def test_unknown_database_type_raises(monkeypatch):
    settings = make_settings(monkeypatch, DB_TYPE="oracle")
    with pytest.raises(ValueError):
        _ = settings.database_url


def test_cors_origins_are_explicit(monkeypatch):
    settings = make_settings(monkeypatch)
    assert isinstance(settings.cors_origins, list)
    assert settings.cors_origins
    assert "*" not in settings.cors_origins
    assert settings.cors_allow_credentials is False


def test_cors_origins_env_parsing(monkeypatch):
    settings = make_settings(monkeypatch, CORS_ORIGINS="http://a.test, http://b.test")
    assert settings.cors_origins == ["http://a.test", "http://b.test"]
