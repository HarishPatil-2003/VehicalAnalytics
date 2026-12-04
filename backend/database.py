"""PostgreSQL shared connection pool, schema initialization, and health diagnostics."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import psycopg
import psycopg_pool
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker

try:
    from backend.config import Settings, get_settings, redact_secrets
except ImportError:  # Allow running directly from inside backend/
    from config import Settings, get_settings, redact_secrets

LOGGER = logging.getLogger("vehicle_analytics.database")

Base = declarative_base()

_POOL_LOCK = threading.Lock()
_SHARED_POOL: ConnectionPool | None = None
_SHARED_CONNINFO: str | None = None


class DatabaseUnavailableError(RuntimeError):
    """Raised when PostgreSQL is unconfigured, unreachable, or its pool cannot serve connections."""


def _split_sql_statements(sql_text: str) -> list[str]:
    """Strip SQL line comments and split semicolon-terminated DDL/DML statements cleanly."""
    cleaned_lines = []
    for raw_line in sql_text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("--"):
            continue
        cleaned_lines.append(raw_line)
    joined = "\n".join(cleaned_lines)
    return [stmt.strip() for stmt in joined.split(";") if stmt.strip()]


def create_psycopg_pool(
    conninfo: str,
    *,
    min_size: int = 1,
    max_size: int = 5,
    connect_timeout: int = 5,
    statement_timeout_ms: int = 5000,
    name: str = "vehicle-analytics-pool",
) -> ConnectionPool:
    """Create and open a validated `psycopg_pool.ConnectionPool` with dict rows."""
    pool = ConnectionPool(
        conninfo=conninfo,
        min_size=max(1, int(min_size)),
        max_size=max(max(1, int(min_size)), int(max_size)),
        timeout=float(max(1, int(connect_timeout))),
        open=False,
        name=name,
        check=ConnectionPool.check_connection,
        kwargs={
            "row_factory": dict_row,
            "options": f"-c statement_timeout={max(100, int(statement_timeout_ms))}",
        },
    )
    try:
        pool.open(wait=True, timeout=float(max(1, int(connect_timeout))))
        return pool
    except Exception as exc:
        try:
            pool.close(timeout=1.0)
        except Exception:
            pass
        raise DatabaseUnavailableError(
            f"Unable to open PostgreSQL connection pool: {redact_secrets(str(exc))}"
        ) from exc


def init_shared_pool(
    database_url: str | None = None,
    *,
    force_recreate: bool = False,
) -> ConnectionPool | None:
    """Initialize (or return) the single application-wide PostgreSQL ConnectionPool."""
    global _SHARED_POOL, _SHARED_CONNINFO

    settings: Settings = get_settings()
    conninfo = settings.resolve_psycopg_conninfo(database_url=database_url)
    if not conninfo:
        return None

    with _POOL_LOCK:
        if (
            not force_recreate
            and _SHARED_POOL is not None
            and not _SHARED_POOL.closed
            and _SHARED_CONNINFO == conninfo
        ):
            return _SHARED_POOL

        if _SHARED_POOL is not None:
            try:
                _SHARED_POOL.close(timeout=2.0)
            except Exception:
                pass
            _SHARED_POOL = None
            _SHARED_CONNINFO = None

        pool = create_psycopg_pool(
            conninfo=conninfo,
            min_size=settings.db_min_connections,
            max_size=settings.db_max_connections,
            connect_timeout=settings.db_connect_timeout,
            statement_timeout_ms=settings.db_statement_timeout_ms,
        )
        _SHARED_POOL = pool
        _SHARED_CONNINFO = conninfo
        LOGGER.info(
            "PostgreSQL shared pool ready | host=%s port=%s db=%s user=%s min=%d max=%d",
            settings.db_host,
            settings.db_port,
            settings.db_name,
            settings.db_user,
            settings.db_min_connections,
            settings.db_max_connections,
        )
        return _SHARED_POOL


def get_shared_pool(
    database_url: str | None = None,
    *,
    initialize: bool = True,
) -> ConnectionPool | None:
    """Return the shared PostgreSQL ConnectionPool, initializing it once on demand."""
    with _POOL_LOCK:
        if _SHARED_POOL is not None and not _SHARED_POOL.closed:
            if database_url is None:
                return _SHARED_POOL
            expected = get_settings().resolve_psycopg_conninfo(database_url=database_url)
            if expected and expected == _SHARED_CONNINFO:
                return _SHARED_POOL

    if not initialize:
        return None
    return init_shared_pool(database_url=database_url)


def set_shared_pool(pool: ConnectionPool | None) -> None:
    """Set the module-level shared pool explicitly (used by FastAPI lifespan or tests)."""
    global _SHARED_POOL, _SHARED_CONNINFO
    with _POOL_LOCK:
        _SHARED_POOL = pool
        _SHARED_CONNINFO = None if pool is None else _SHARED_CONNINFO


def close_shared_pool(timeout: float = 5.0) -> None:
    """Gracefully close and release the application-wide PostgreSQL connection pool."""
    global _SHARED_POOL, _SHARED_CONNINFO
    with _POOL_LOCK:
        if _SHARED_POOL is not None:
            try:
                _SHARED_POOL.close(timeout=timeout)
                LOGGER.info("PostgreSQL shared connection pool closed.")
            except Exception as exc:  # pragma: no cover
                LOGGER.warning("Error closing PostgreSQL pool: %s", redact_secrets(str(exc)))
            finally:
                _SHARED_POOL = None
                _SHARED_CONNINFO = None


def get_pool_stats(pool: ConnectionPool | None = None) -> dict[str, Any] | None:
    """Return non-sensitive connection pool utilization statistics."""
    target = pool if pool is not None else _SHARED_POOL
    if target is None:
        return None
    try:
        stats = dict(target.get_stats())
        stats["closed"] = bool(target.closed)
        return stats
    except Exception:
        return {"closed": bool(getattr(target, "closed", True))}


@contextmanager
def get_db_connection(
    pool: ConnectionPool | None = None,
    *,
    database_url: str | None = None,
    timeout: float | None = None,
) -> Iterator[psycopg.Connection[dict[str, Any]]]:
    """Acquire a connection cleanly from the shared pool and return it on exit."""
    target_pool = pool if pool is not None else get_shared_pool(database_url=database_url)
    if target_pool is None:
        raise DatabaseUnavailableError(
            "PostgreSQL connection pool is not configured. Check .env credentials."
        )
    try:
        with target_pool.connection(timeout=timeout) as conn:
            yield conn
    except (psycopg.Error, psycopg_pool.PoolTimeout, psycopg_pool.PoolClosed) as exc:
        raise DatabaseUnavailableError(redact_secrets(str(exc))) from exc


def create_db_engine(
    database_url: str | None = None,
    connect_timeout: int | None = None,
) -> Engine | None:
    """Create a SQLAlchemy engine when PostgreSQL credentials or DATABASE_URL are set."""
    settings = get_settings()
    url = settings.resolve_sqlalchemy_url(database_url=database_url)
    if not url:
        return None
    kwargs: dict[str, Any] = {"pool_pre_ping": True, "future": True}
    effective_timeout = (
        connect_timeout if connect_timeout is not None else settings.db_connect_timeout
    )
    if effective_timeout is not None and url.lower().startswith("postgresql"):
        kwargs["connect_args"] = {"connect_timeout": int(effective_timeout)}
    return create_engine(url, **kwargs)


def get_session_factory(
    database_url: str | None = None,
    connect_timeout: int | None = None,
) -> sessionmaker[Session] | None:
    """Return a SQLAlchemy session factory if database configuration is available."""
    engine = create_db_engine(database_url, connect_timeout=connect_timeout)
    if engine is None:
        return None
    return sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)


def init_database_schema(
    engine: Engine | None = None,
    database_url: str | None = None,
) -> bool:
    """Idempotently create all ORM tables if they do not already exist."""
    try:
        import backend.models.analytics  # noqa: F401
    except ImportError:
        import models.analytics  # type: ignore[no-redef]  # noqa: F401

    owns_engine = engine is None
    target_engine = engine if engine is not None else create_db_engine(database_url)
    if target_engine is None:
        return False
    try:
        Base.metadata.create_all(bind=target_engine, checkfirst=True)
        return True
    finally:
        if owns_engine:
            target_engine.dispose()


def apply_sql_schema_file(
    database_url: str | None = None,
    schema_path: Path | None = None,
    pool: ConnectionPool | None = None,
) -> bool:
    """Execute `database/schema.sql` statements idempotently via shared pool or engine."""
    target_sql = (
        schema_path
        if schema_path is not None
        else Path(__file__).resolve().parent.parent / "database" / "schema.sql"
    )
    if not target_sql.is_file():
        raise FileNotFoundError(f"Database schema SQL file not found: {target_sql}")

    statements = _split_sql_statements(target_sql.read_text(encoding="utf-8"))
    settings = get_settings()
    conninfo = settings.resolve_psycopg_conninfo(database_url=database_url)

    if pool is not None or conninfo:
        target_pool = pool if pool is not None else get_shared_pool(database_url=database_url)
        if target_pool is not None:
            with get_db_connection(pool=target_pool) as conn:
                with conn.transaction():
                    with conn.cursor() as cur:
                        for stmt in statements:
                            cur.execute(stmt)
                return True

    engine = create_db_engine(database_url)
    if engine is None:
        return False
    try:
        with engine.begin() as conn:
            for stmt in statements:
                conn.execute(text(stmt))
        return True
    finally:
        engine.dispose()


def check_database_connection(
    database_url: str | None = None,
    pool: ConnectionPool | None = None,
) -> dict[str, Any]:
    """Perform a read-only PostgreSQL connectivity probe returning latency & server metadata."""
    settings = get_settings()
    explicit_url = (database_url or "").strip()
    is_sqlite = explicit_url.lower().startswith("sqlite")

    if pool is None and not is_sqlite:
        if not settings.resolve_psycopg_conninfo(database_url=database_url):
            return {
                "configured": False,
                "connected": False,
                "latency_ms": None,
                "database_name": None,
                "username": None,
                "server_version": None,
                "pool_stats": None,
                "detail": "PostgreSQL credentials or DATABASE_URL are not configured in .env.",
            }

        t0 = time.perf_counter()
        try:
            with get_db_connection(database_url=database_url) as conn:
                row = conn.execute(
                    "SELECT 1 AS ok, current_database() AS database_name, "
                    "current_user AS username, version() AS server_version"
                ).fetchone()
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            row_dict = dict(row or {})
            return {
                "configured": True,
                "connected": True,
                "latency_ms": latency_ms,
                "database_name": row_dict.get("database_name"),
                "username": row_dict.get("username"),
                "server_version": row_dict.get("server_version"),
                "pool_stats": get_pool_stats(),
                "detail": None,
            }
        except Exception as exc:
            return {
                "configured": True,
                "connected": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "database_name": settings.db_name,
                "username": settings.db_user,
                "server_version": None,
                "pool_stats": get_pool_stats(),
                "detail": redact_secrets(str(exc)),
            }

    if pool is not None:
        t0 = time.perf_counter()
        try:
            with get_db_connection(pool=pool) as conn:
                row = conn.execute(
                    "SELECT 1 AS ok, current_database() AS database_name, "
                    "current_user AS username, version() AS server_version"
                ).fetchone()
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            row_dict = dict(row or {})
            return {
                "configured": True,
                "connected": True,
                "latency_ms": latency_ms,
                "database_name": row_dict.get("database_name"),
                "username": row_dict.get("username"),
                "server_version": row_dict.get("server_version"),
                "pool_stats": get_pool_stats(pool),
                "detail": None,
            }
        except Exception as exc:
            return {
                "configured": True,
                "connected": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "database_name": settings.db_name,
                "username": settings.db_user,
                "server_version": None,
                "pool_stats": get_pool_stats(pool),
                "detail": redact_secrets(str(exc)),
            }

    # SQLite unit-test fallback via SQLAlchemy
    engine = create_db_engine(explicit_url)
    assert engine is not None
    t0 = time.perf_counter()
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1")).scalar()
        return {
            "configured": True,
            "connected": True,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "database_name": "sqlite",
            "username": None,
            "server_version": "SQLite test engine",
            "pool_stats": None,
            "detail": None,
        }
    except Exception as exc:  # pragma: no cover
        return {
            "configured": True,
            "connected": False,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "database_name": None,
            "username": None,
            "server_version": None,
            "pool_stats": None,
            "detail": redact_secrets(str(exc)),
        }
    finally:
        engine.dispose()
