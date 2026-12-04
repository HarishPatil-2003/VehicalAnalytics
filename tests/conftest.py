"""Pytest configuration registering custom test markers."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")


def pytest_configure(config: pytest.Config) -> None:
    """Register custom markers used by the Vehicle Analytics test suite."""
    config.addinivalue_line(
        "markers",
        "integration: tests requiring a live MediaMTX RTSP server and active video stream",
    )
    config.addinivalue_line(
        "markers",
        "model_integration: tests requiring exported OpenVINO model artifacts and local video files",
    )
    config.addinivalue_line(
        "markers",
        "db_integration: tests requiring a live authenticated PostgreSQL 19.0 database connection",
    )
