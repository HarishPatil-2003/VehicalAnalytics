"""Application configuration loader for the Vehicle Analytics backend.

Reads environment variables from the project root `.env` file without
hardcoding credentials or secret defaults.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from psycopg.conninfo import make_conninfo
from pydantic import BaseModel, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"

if ENV_FILE.exists():
    load_dotenv(dotenv_path=ENV_FILE, override=False)

_URL_CRED_PATTERN = re.compile(r"(postgresql(?:\+psycopg)?://[^:/@\s]+:)([^@/\s]+)(@)")
_CONNINFO_PWD_PATTERN = re.compile(r"(password=)(\S+)")


def redact_secrets(text: str) -> str:
    """Mask database passwords in URLs, libpq conninfo strings, or error messages."""
    masked = _URL_CRED_PATTERN.sub(r"\1***\3", str(text))
    return _CONNINFO_PWD_PATTERN.sub(r"\1***", masked)


def normalize_psycopg_conninfo(
    *,
    database_url: str = "",
    db_host: str = "127.0.0.1",
    db_port: int = 5432,
    db_name: str = "vehicle_analytics",
    db_user: str = "vehicle_admin",
    db_password: str = "",
    connect_timeout: int = 5,
    application_name: str = "vehicle-analytics",
) -> str:
    """Build a libpq/psycopg connection string from URL override or discrete DB_* fields."""
    explicit = database_url.strip()
    if explicit:
        lowered = explicit.lower()
        if lowered.startswith("sqlite"):
            return ""
        if lowered.startswith("postgresql+psycopg://"):
            return "postgresql://" + explicit[len("postgresql+psycopg://") :]
        return explicit

    if not (db_host and db_name and db_user and db_password):
        return ""

    return make_conninfo(
        host=db_host,
        port=int(db_port),
        dbname=db_name,
        user=db_user,
        password=db_password,
        connect_timeout=max(1, int(connect_timeout)),
        application_name=application_name,
    )


def normalize_sqlalchemy_url(
    *,
    database_url: str = "",
    db_host: str = "127.0.0.1",
    db_port: int = 5432,
    db_name: str = "vehicle_analytics",
    db_user: str = "vehicle_admin",
    db_password: str = "",
) -> str:
    """Resolve a SQLAlchemy-compatible DB URL from explicit URL or discrete DB_* vars."""
    explicit = database_url.strip()
    if explicit:
        if explicit.lower().startswith("postgresql://"):
            return "postgresql+psycopg://" + explicit[len("postgresql://") :]
        return explicit

    if not (db_host and db_name and db_user and db_password):
        return ""

    from sqlalchemy.engine import URL

    return URL.create(
        drivername="postgresql+psycopg",
        username=db_user,
        password=db_password,
        host=db_host,
        port=int(db_port),
        database=db_name,
    ).render_as_string(hide_password=False)


class Settings(BaseModel):
    """Runtime settings loaded from environment variables."""

    app_name: str = "Vehicle Analytics API"
    app_version: str = "0.7.0"
    environment_phase: str = "Phase 7 - Backend REST API & PostgreSQL Integration"
    environment: str = Field(
        default_factory=lambda: os.getenv("ENVIRONMENT", "development").strip().lower()
        or "development"
    )
    log_level: str = Field(
        default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO"
    )
    camera_id: str = Field(
        default_factory=lambda: os.getenv("CAMERA_ID", "camera-001").strip() or "camera-001"
    )

    db_host: str = Field(
        default_factory=lambda: os.getenv("DB_HOST", "127.0.0.1").strip() or "127.0.0.1"
    )
    db_port: int = Field(default_factory=lambda: int(os.getenv("DB_PORT", "5432")))
    db_name: str = Field(
        default_factory=lambda: os.getenv("DB_NAME", "vehicle_analytics").strip()
        or "vehicle_analytics"
    )
    db_user: str = Field(
        default_factory=lambda: os.getenv("DB_USER", "vehicle_admin").strip() or "vehicle_admin"
    )
    db_password: str = Field(
        default_factory=lambda: os.getenv("DB_PASSWORD", ""),
        repr=False,
    )
    database_url: str = Field(
        default_factory=lambda: os.getenv("DATABASE_URL", "").strip(),
        repr=False,
    )

    db_min_connections: int = Field(
        default_factory=lambda: int(os.getenv("DB_MIN_CONNECTIONS", "1"))
    )
    db_max_connections: int = Field(
        default_factory=lambda: int(os.getenv("DB_MAX_CONNECTIONS", "5"))
    )
    db_connect_timeout: int = Field(
        default_factory=lambda: int(os.getenv("DB_CONNECT_TIMEOUT", "5"))
    )
    db_statement_timeout_ms: int = Field(
        default_factory=lambda: int(os.getenv("DB_STATEMENT_TIMEOUT_MS", "5000"))
    )
    db_retry_attempts: int = Field(
        default_factory=lambda: int(os.getenv("DB_RETRY_ATTEMPTS", "3"))
    )
    enable_db_persistence: bool = Field(
        default_factory=lambda: os.getenv("ENABLE_DB_PERSISTENCE", "true").strip().lower()
        not in {"0", "false", "no", "off"}
    )

    api_host: str = Field(default_factory=lambda: os.getenv("API_HOST", "127.0.0.1").strip())
    api_port: int = Field(default_factory=lambda: int(os.getenv("API_PORT", "8000")))
    cors_origins_raw: str = Field(
        default_factory=lambda: os.getenv(
            "CORS_ORIGINS", "http://127.0.0.1:5173,http://localhost:5173"
        )
    )

    rtsp_url: str = Field(
        default_factory=lambda: os.getenv("RTSP_URL", "rtsp://127.0.0.1:8554/traffic").strip()
    )
    openvino_device: str = Field(
        default_factory=lambda: os.getenv("OPENVINO_DEVICE", "CPU").strip()
    )
    model_path: str = Field(
        default_factory=lambda: os.getenv("MODEL_PATH", "models/detection/").strip()
    )

    video_storage_dir: str = Field(
        default_factory=lambda: os.getenv("VIDEO_STORAGE_DIR", "videos/uploads").strip()
        or "videos/uploads"
    )
    builtin_videos_dir: str = Field(
        default_factory=lambda: os.getenv("BUILTIN_VIDEOS_DIR", "videos").strip() or "videos"
    )
    annotated_outputs_dir: str = Field(
        default_factory=lambda: os.getenv("ANNOTATED_OUTPUTS_DIR", "videos/output/lab_runs").strip()
        or "videos/output/lab_runs"
    )
    max_upload_size_mb: int = Field(
        default_factory=lambda: int(os.getenv("MAX_UPLOAD_SIZE_MB", "250"))
    )

    @model_validator(mode="after")
    def _validate_runtime_settings(self) -> Settings:
        if not (1 <= self.db_port <= 65535):
            raise ValueError(f"DB_PORT must be in [1, 65535], got {self.db_port}")
        if not (1 <= self.api_port <= 65535):
            raise ValueError(f"API_PORT must be in [1, 65535], got {self.api_port}")
        if self.db_min_connections < 1:
            raise ValueError(
                f"DB_MIN_CONNECTIONS must be >= 1, got {self.db_min_connections}"
            )
        if self.db_max_connections < self.db_min_connections:
            raise ValueError(
                f"DB_MAX_CONNECTIONS ({self.db_max_connections}) must be >= "
                f"DB_MIN_CONNECTIONS ({self.db_min_connections})"
            )
        if self.db_connect_timeout < 1:
            raise ValueError(
                f"DB_CONNECT_TIMEOUT must be >= 1, got {self.db_connect_timeout}"
            )
        if self.db_statement_timeout_ms < 100:
            raise ValueError(
                f"DB_STATEMENT_TIMEOUT_MS must be >= 100, got {self.db_statement_timeout_ms}"
            )
        if self.db_retry_attempts < 1:
            raise ValueError(
                f"DB_RETRY_ATTEMPTS must be >= 1, got {self.db_retry_attempts}"
            )
        if not self.camera_id:
            raise ValueError("CAMERA_ID must be non-empty")
        if self.max_upload_size_mb < 1:
            raise ValueError(
                f"MAX_UPLOAD_SIZE_MB must be >= 1, got {self.max_upload_size_mb}"
            )
        if self.environment == "production" and "*" in self.cors_origins:
            raise ValueError(
                "Wildcard '*' CORS origin is disallowed when ENVIRONMENT=production."
            )
        return self

    def resolve_project_path(self, raw_path: str) -> Path:
        """Resolve a configured backend directory safely inside or relative to PROJECT_ROOT."""
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            candidate = (PROJECT_ROOT / candidate).resolve()
        return candidate

    @property
    def video_storage_path(self) -> Path:
        """Resolved server-side directory for uploaded test videos."""
        return self.resolve_project_path(self.video_storage_dir)

    @property
    def builtin_videos_path(self) -> Path:
        """Resolved server-side directory containing curated built-in test videos."""
        return self.resolve_project_path(self.builtin_videos_dir)

    @property
    def annotated_outputs_path(self) -> Path:
        """Resolved server-side directory for run-scoped overlays and annotated MP4s."""
        return self.resolve_project_path(self.annotated_outputs_dir)

    @property
    def max_upload_size_bytes(self) -> int:
        """Maximum allowed upload payload size in bytes."""
        return int(self.max_upload_size_mb) * 1024 * 1024

    @property
    def cors_origins(self) -> list[str]:
        """Return parsed list of allowed CORS origin URLs."""
        return [origin.strip() for origin in self.cors_origins_raw.split(",") if origin.strip()]

    @property
    def is_database_configured(self) -> bool:
        """Return True when PostgreSQL/database credentials or DATABASE_URL are configured."""
        return bool(self.database_url) or bool(
            self.db_host and self.db_name and self.db_user and self.db_password
        )

    def resolve_psycopg_conninfo(
        self,
        database_url: str | None = None,
        connect_timeout: int | None = None,
    ) -> str:
        """Return sanitized libpq conninfo string for PostgreSQL (empty when unconfigured or SQLite)."""
        return normalize_psycopg_conninfo(
            database_url=(self.database_url if database_url is None else database_url),
            db_host=self.db_host,
            db_port=self.db_port,
            db_name=self.db_name,
            db_user=self.db_user,
            db_password=self.db_password,
            connect_timeout=(
                self.db_connect_timeout if connect_timeout is None else int(connect_timeout)
            ),
        )

    def resolve_sqlalchemy_url(self, database_url: str | None = None) -> str:
        """Return SQLAlchemy URL string without exposing password defaults."""
        return normalize_sqlalchemy_url(
            database_url=(self.database_url if database_url is None else database_url),
            db_host=self.db_host,
            db_port=self.db_port,
            db_name=self.db_name,
            db_user=self.db_user,
            db_password=self.db_password,
        )

    def safe_summary(self) -> dict[str, Any]:
        """Return non-secret configuration fields suitable for startup diagnostics."""
        return {
            "app_name": self.app_name,
            "app_version": self.app_version,
            "environment": self.environment,
            "camera_id": self.camera_id,
            "db_host": self.db_host,
            "db_port": self.db_port,
            "db_name": self.db_name,
            "db_user": self.db_user,
            "database_configured": self.is_database_configured,
            "db_min_connections": self.db_min_connections,
            "db_max_connections": self.db_max_connections,
            "db_connect_timeout": self.db_connect_timeout,
            "db_statement_timeout_ms": self.db_statement_timeout_ms,
            "api_host": self.api_host,
            "api_port": self.api_port,
            "cors_origins": self.cors_origins,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()


def clear_settings_cache() -> None:
    """Clear cached Settings instance (useful after environment variable updates)."""
    get_settings.cache_clear()
