"""Environment-based configuration for DBOptima.

Every setting comes from one environment variable (see .env.example).
SQLite is the default database. Server databases need explicit credentials.
"""

import os


class Settings:
    """Typed access to environment variables."""

    @property
    def db_type(self) -> str:
        return os.getenv("DB_TYPE", "sqlite").lower()

    @property
    def db_host(self) -> str:
        return os.getenv("DB_HOST", "localhost")

    @property
    def db_port(self) -> int:
        return int(os.getenv("DB_PORT", "5432"))

    @property
    def db_name(self) -> str:
        return os.getenv("DB_NAME", "dbms_demo.db")

    @property
    def db_user(self) -> str:
        return os.getenv("DB_USERNAME", "")

    @property
    def db_password(self) -> str:
        return os.getenv("DB_PASSWORD", "")

    @property
    def database_url(self) -> str:
        """Build the SQLAlchemy URL. Never falls back to SQLite silently."""
        db_type = self.db_type
        if db_type == "sqlite":
            return f"sqlite:///{self.db_name}"
        if not self.db_user or not self.db_password:
            raise ValueError(
                f"{db_type} needs DB_USERNAME and DB_PASSWORD (no SQLite fallback)"
            )
        if db_type == "postgresql":
            return (
                f"postgresql+psycopg2://{self.db_user}:{self.db_password}"
                f"@{self.db_host}:{self.db_port}/{self.db_name}"
            )
        if db_type == "mysql":
            return (
                f"mysql+pymysql://{self.db_user}:{self.db_password}"
                f"@{self.db_host}:{self.db_port}/{self.db_name}"
            )
        raise ValueError(f"Unsupported DB_TYPE: {db_type}")

    @property
    def api_host(self) -> str:
        return os.getenv("API_HOST", "127.0.0.1")

    @property
    def api_port(self) -> int:
        return int(os.getenv("API_PORT", "8000"))

    @property
    def debug(self) -> bool:
        return os.getenv("API_DEBUG", "false").lower() == "true"

    @property
    def disable_auth(self) -> bool:
        """Development only. Default is fail-closed authentication."""
        return os.getenv("DISABLE_AUTH", "false").lower() == "true"

    @property
    def disable_rate_limit(self) -> bool:
        return os.getenv("DISABLE_RATE_LIMIT", "false").lower() == "true"

    @property
    def trust_proxy_headers(self) -> bool:
        """Trust X-Forwarded-For only when explicitly enabled."""
        return os.getenv("TRUST_PROXY_HEADERS", "false").lower() == "true"

    @property
    def rate_limit_per_minute(self) -> int:
        return int(os.getenv("RATE_LIMIT_PER_MINUTE", "60"))

    @property
    def rate_limit_per_hour(self) -> int:
        return int(os.getenv("RATE_LIMIT_PER_HOUR", "1000"))

    @property
    def rate_limit_per_day(self) -> int:
        return int(os.getenv("RATE_LIMIT_PER_DAY", "10000"))

    @property
    def cors_origins(self) -> list:
        origins = os.getenv("CORS_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501")
        return [origin.strip() for origin in origins.split(",") if origin.strip()]

    @property
    def cors_allow_credentials(self) -> bool:
        return os.getenv("CORS_ALLOW_CREDENTIALS", "false").lower() == "true"

    @property
    def cors_methods(self) -> list:
        methods = os.getenv("CORS_ALLOW_METHODS", "GET,POST,OPTIONS")
        return [method.strip() for method in methods.split(",") if method.strip()]

    @property
    def cors_headers(self) -> list:
        headers = os.getenv(
            "CORS_ALLOW_HEADERS", "Authorization,Content-Type,X-Request-ID"
        )
        return [header.strip() for header in headers.split(",") if header.strip()]

    @property
    def monitoring_interval(self) -> int:
        return int(os.getenv("MONITORING_INTERVAL", "60"))

    @property
    def slow_query_threshold(self) -> float:
        return float(os.getenv("SLOW_QUERY_THRESHOLD", "1.0"))

    @property
    def prediction_horizon(self) -> int:
        return int(os.getenv("PREDICTION_HORIZON", "24"))

    @property
    def dashboard_port(self) -> int:
        return int(os.getenv("DASHBOARD_PORT", "8501"))

    def get_section(self, section_name: str) -> dict:
        """Kept for callers that expect a config section; env vars only."""
        return {}

    def get(self, key: str, default=None):
        env_key = key.upper().replace(".", "_")
        return os.getenv(env_key, default)

    def reload(self):
        """No-op: settings are read from the environment on each access."""


settings = Settings()
