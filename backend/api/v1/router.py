"""Router aggregator for `/api/v1` REST endpoints."""

from __future__ import annotations

from fastapi import APIRouter

try:
    from backend.api.v1 import analytics, events, health, jobs, runs, videos
except ImportError:  # Allow running directly from inside backend/
    from api.v1 import analytics, events, health, jobs, runs, videos

api_v1_router = APIRouter(prefix="/api/v1")
api_v1_router.include_router(health.router)
api_v1_router.include_router(analytics.router)
api_v1_router.include_router(events.router)
api_v1_router.include_router(runs.router)
api_v1_router.include_router(videos.router)
api_v1_router.include_router(jobs.router)
