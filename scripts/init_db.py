"""Initialize and verify the Vehicle Analytics PostgreSQL database schema."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import get_settings  # noqa: E402
from backend.database import (  # noqa: E402
    apply_sql_schema_file,
    check_database_connection,
    close_shared_pool,
    get_db_connection,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply database/schema.sql to PostgreSQL and verify connectivity."
    )
    parser.add_argument(
        "--db-url",
        default=None,
        help="Optional PostgreSQL URL overriding DB_* / DATABASE_URL from .env",
    )
    parser.add_argument(
        "--schema",
        type=Path,
        default=PROJECT_ROOT / "database" / "schema.sql",
        help="Path to SQL schema file (default: database/schema.sql)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = get_settings()
    db_url = args.db_url

    if db_url is None and not settings.is_database_configured:
        print(
            "ERROR: PostgreSQL configuration missing. Set DB_HOST, DB_PORT, DB_NAME, "
            "DB_USER, and DB_PASSWORD (or DATABASE_URL) in .env, or pass --db-url.",
            file=sys.stderr,
        )
        return 1

    try:
        status = check_database_connection(db_url)
        if not status.get("connected"):
            print(f"ERROR: PostgreSQL connection failed: {status.get('detail')}", file=sys.stderr)
            return 1

        print(
            f"Connected to PostgreSQL: database={status.get('database_name')} "
            f"user={status.get('username')} latency_ms={status.get('latency_ms')}"
        )
        apply_sql_schema_file(database_url=db_url, schema_path=args.schema)
        with get_db_connection(database_url=db_url) as conn:
            runs_row = conn.execute("SELECT COUNT(*) AS cnt FROM pipeline_runs").fetchone()
            events_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM vehicle_crossing_events"
            ).fetchone()
        runs_count = int((runs_row or {}).get("cnt", 0))
        events_count = int((events_row or {}).get("cnt", 0))
        print(
            f"Schema applied cleanly ({args.schema}). "
            f"Current rows: pipeline_runs={runs_count}, vehicle_crossing_events={events_count}"
        )
        return 0
    finally:
        close_shared_pool()


if __name__ == "__main__":
    raise SystemExit(main())
