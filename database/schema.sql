-- =============================================================================
-- Vehicle Analytics - Phase 6 & 7 PostgreSQL Schema
-- Stores pipeline execution runs and unique vehicle line-crossing events
-- including stable UUIDs, camera identifiers, SORT track IDs, classification,
-- body-part segmented color, confidence, and crossing direction.
-- =============================================================================

CREATE TABLE IF NOT EXISTS pipeline_runs (
    id BIGSERIAL PRIMARY KEY,
    run_uuid VARCHAR(36) NOT NULL UNIQUE,
    camera_id VARCHAR(64) NOT NULL DEFAULT 'camera-001',
    source_type VARCHAR(16) NOT NULL CHECK (source_type IN ('mp4', 'rtsp')),
    source_uri TEXT NOT NULL,
    model_name VARCHAR(64) NOT NULL,
    segmentation_model VARCHAR(64) NULL,
    color_model VARCHAR(64) NULL,
    device VARCHAR(16) NOT NULL DEFAULT 'CPU',
    line_id VARCHAR(64) NOT NULL,
    line_start_x DOUBLE PRECISION NOT NULL,
    line_start_y DOUBLE PRECISION NOT NULL,
    line_end_x DOUBLE PRECISION NOT NULL,
    line_end_y DOUBLE PRECISION NOT NULL,
    status VARCHAR(24) NOT NULL DEFAULT 'running' CHECK (status IN ('running', 'completed', 'failed')),
    total_frames INTEGER NOT NULL DEFAULT 0,
    confirmed_tracks INTEGER NOT NULL DEFAULT 0,
    total_crossings INTEGER NOT NULL DEFAULT 0,
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    ended_at TIMESTAMPTZ NULL
);

CREATE TABLE IF NOT EXISTS vehicle_crossing_events (
    id BIGSERIAL PRIMARY KEY,
    event_uuid UUID NOT NULL,
    run_id BIGINT NOT NULL REFERENCES pipeline_runs(id) ON DELETE CASCADE,
    camera_id VARCHAR(64) NOT NULL DEFAULT 'camera-001',
    local_event_id INTEGER NOT NULL,
    track_id INTEGER NOT NULL,
    line_id VARCHAR(64) NOT NULL,
    vehicle_class VARCHAR(32) NOT NULL,
    detection_confidence DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    vehicle_color VARCHAR(32) NOT NULL DEFAULT 'Unknown',
    color_confidence DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    color_sample_count INTEGER NOT NULL DEFAULT 0,
    direction VARCHAR(16) NOT NULL CHECK (direction IN ('A_TO_B', 'B_TO_A')),
    crossing_x DOUBLE PRECISION NOT NULL,
    crossing_y DOUBLE PRECISION NOT NULL,
    frame_index INTEGER NULL,
    event_timestamp TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_crossing_event_uuid UNIQUE (event_uuid),
    CONSTRAINT uq_crossing_run_line_track UNIQUE (run_id, line_id, track_id)
);

CREATE TABLE IF NOT EXISTS video_sources (
    id BIGSERIAL PRIMARY KEY,
    video_uuid UUID NOT NULL UNIQUE,
    display_name VARCHAR(160) NOT NULL,
    original_filename VARCHAR(255) NOT NULL,
    stored_filename VARCHAR(255) NOT NULL UNIQUE,
    storage_scope VARCHAR(24) NOT NULL DEFAULT 'uploaded' CHECK (storage_scope IN ('builtin', 'uploaded')),
    container_format VARCHAR(64) NOT NULL DEFAULT 'mp4',
    video_codec VARCHAR(32) NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    duration_seconds DOUBLE PRECISION NOT NULL,
    fps DOUBLE PRECISION NOT NULL,
    total_frames INTEGER NOT NULL,
    file_size_bytes BIGINT NOT NULL,
    sha256 VARCHAR(64) NOT NULL,
    is_eligible BOOLEAN NOT NULL DEFAULT TRUE,
    ineligibility_reason TEXT NULL,
    uploaded_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_video_sources_uploaded_at
    ON video_sources (uploaded_at DESC);

ALTER TABLE pipeline_runs
    ADD COLUMN IF NOT EXISTS camera_id VARCHAR(64) NOT NULL DEFAULT 'camera-001';

ALTER TABLE pipeline_runs
    ADD COLUMN IF NOT EXISTS video_id BIGINT NULL REFERENCES video_sources(id) ON DELETE SET NULL;

ALTER TABLE pipeline_runs
    ADD COLUMN IF NOT EXISTS confidence_threshold DOUBLE PRECISION NULL;

ALTER TABLE pipeline_runs
    ADD COLUMN IF NOT EXISTS iou_threshold DOUBLE PRECISION NULL;

ALTER TABLE pipeline_runs
    ADD COLUMN IF NOT EXISTS sort_max_age INTEGER NULL;

ALTER TABLE pipeline_runs
    ADD COLUMN IF NOT EXISTS sort_min_hits INTEGER NULL;

ALTER TABLE pipeline_runs
    ADD COLUMN IF NOT EXISTS sort_iou_threshold DOUBLE PRECISION NULL;

ALTER TABLE pipeline_runs
    ADD COLUMN IF NOT EXISTS crossing_hysteresis DOUBLE PRECISION NULL;

ALTER TABLE pipeline_runs
    ADD COLUMN IF NOT EXISTS processed_frames INTEGER NOT NULL DEFAULT 0;

ALTER TABLE pipeline_runs
    ADD COLUMN IF NOT EXISTS expected_total_frames INTEGER NULL;

ALTER TABLE pipeline_runs
    ADD COLUMN IF NOT EXISTS processing_fps DOUBLE PRECISION NOT NULL DEFAULT 0.0;

ALTER TABLE pipeline_runs
    ADD COLUMN IF NOT EXISTS elapsed_seconds DOUBLE PRECISION NOT NULL DEFAULT 0.0;

ALTER TABLE pipeline_runs
    ADD COLUMN IF NOT EXISTS annotated_video_filename VARCHAR(255) NULL;

ALTER TABLE pipeline_runs
    ADD COLUMN IF NOT EXISTS error_message TEXT NULL;

ALTER TABLE pipeline_runs
    DROP CONSTRAINT IF EXISTS pipeline_runs_status_check;

ALTER TABLE pipeline_runs
    ADD CONSTRAINT pipeline_runs_status_check CHECK (status IN ('queued', 'running', 'completed', 'failed', 'cancelled'));

ALTER TABLE vehicle_crossing_events
    ADD COLUMN IF NOT EXISTS camera_id VARCHAR(64) NOT NULL DEFAULT 'camera-001';

CREATE INDEX IF NOT EXISTS idx_pipeline_runs_video_id
    ON pipeline_runs (video_id, started_at DESC);

CREATE TABLE IF NOT EXISTS analysis_jobs (
    id BIGSERIAL PRIMARY KEY,
    job_uuid UUID NOT NULL UNIQUE,
    video_id BIGINT NOT NULL REFERENCES video_sources(id) ON DELETE CASCADE,
    run_id BIGINT NULL REFERENCES pipeline_runs(id) ON DELETE SET NULL,
    status VARCHAR(24) NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'running', 'completed', 'failed', 'cancelled')),
    total_frames INTEGER NOT NULL DEFAULT 0,
    processed_frames INTEGER NOT NULL DEFAULT 0,
    current_frame INTEGER NOT NULL DEFAULT 0,
    progress_percent DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    processing_fps DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    elapsed_seconds DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    eta_seconds DOUBLE PRECISION NULL,
    crossing_events_count INTEGER NOT NULL DEFAULT 0,
    cancel_requested BOOLEAN NOT NULL DEFAULT FALSE,
    config_json TEXT NOT NULL,
    results_json TEXT NULL,
    overlay_filename VARCHAR(255) NULL,
    annotated_video_filename VARCHAR(255) NULL,
    error_message TEXT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    started_at TIMESTAMPTZ NULL,
    ended_at TIMESTAMPTZ NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_analysis_jobs_video_created
    ON analysis_jobs (video_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_analysis_jobs_run_id
    ON analysis_jobs (run_id);

CREATE TABLE IF NOT EXISTS ground_truth_annotations (
    id BIGSERIAL PRIMARY KEY,
    annotation_uuid UUID NOT NULL UNIQUE,
    video_id BIGINT NOT NULL REFERENCES video_sources(id) ON DELETE CASCADE,
    name VARCHAR(160) NOT NULL,
    schema_version VARCHAR(32) NOT NULL DEFAULT '1.0',
    has_detections BOOLEAN NOT NULL DEFAULT FALSE,
    has_tracks BOOLEAN NOT NULL DEFAULT FALSE,
    has_colors BOOLEAN NOT NULL DEFAULT FALSE,
    has_crossings BOOLEAN NOT NULL DEFAULT FALSE,
    annotations_json TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_gt_annotations_video_created
    ON ground_truth_annotations (video_id, created_at DESC);

CREATE TABLE IF NOT EXISTS evaluation_reports (
    id BIGSERIAL PRIMARY KEY,
    report_uuid UUID NOT NULL UNIQUE,
    run_id BIGINT NOT NULL REFERENCES pipeline_runs(id) ON DELETE CASCADE,
    video_id BIGINT NOT NULL REFERENCES video_sources(id) ON DELETE CASCADE,
    annotation_id BIGINT NOT NULL REFERENCES ground_truth_annotations(id) ON DELETE CASCADE,
    iou_threshold DOUBLE PRECISION NOT NULL DEFAULT 0.5,
    crossing_frame_tolerance INTEGER NOT NULL DEFAULT 10,
    metrics_json TEXT NOT NULL,
    evaluated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_evaluation_reports_run_eval
    ON evaluation_reports (run_id, evaluated_at DESC);

CREATE INDEX IF NOT EXISTS idx_pipeline_runs_started_at
    ON pipeline_runs (started_at DESC);

CREATE INDEX IF NOT EXISTS idx_pipeline_runs_camera_started_at
    ON pipeline_runs (camera_id, started_at DESC);

CREATE INDEX IF NOT EXISTS idx_crossing_events_timestamp
    ON vehicle_crossing_events (event_timestamp DESC);

CREATE INDEX IF NOT EXISTS idx_crossing_events_camera_timestamp
    ON vehicle_crossing_events (camera_id, event_timestamp DESC);

CREATE INDEX IF NOT EXISTS idx_crossing_events_class_color
    ON vehicle_crossing_events (vehicle_class, vehicle_color);

CREATE INDEX IF NOT EXISTS idx_crossing_events_direction
    ON vehicle_crossing_events (direction);

CREATE INDEX IF NOT EXISTS idx_crossing_events_run_track
    ON vehicle_crossing_events (run_id, track_id);
