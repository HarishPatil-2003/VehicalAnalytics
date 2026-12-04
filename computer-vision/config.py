"""Centralized configuration for OpenVINO detection, SORT tracking, and counting."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Disable OpenVINO telemetry writes to AppData before importing openvino anywhere.
os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_COCO_VEHICLE_CLASSES: dict[int, str] = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck",
}

TARGET_VEHICLE_CLASS_NAMES: dict[str, str] = {
    "car": "Car",
    "motorcycle": "Motorcycle",
    "bus": "Bus",
    "truck": "Truck",
}


def load_cv_env() -> Path | None:
    """Load `.env` from the project root if present without overriding process env."""
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)
        return env_path
    return None


def parse_point_env(raw_value: str, default: tuple[int, int]) -> tuple[int, int]:
    """Parse an `'x,y'` coordinate pair from configuration."""
    text = raw_value.strip()
    if not text:
        return default
    parts = [part.strip() for part in text.split(",")]
    if len(parts) != 2:
        raise ValueError(f"Expected 'x,y' point format, got '{raw_value}'")
    return (int(float(parts[0])), int(float(parts[1])))


def resolve_rtsp_source_url() -> str:
    """Resolve RTSP stream URL consistently with `video-ingestion` settings."""
    load_cv_env()
    explicit = os.getenv("RTSP_URL", "").strip()
    if explicit:
        return explicit
    host = os.getenv("RTSP_HOST", "127.0.0.1").strip() or "127.0.0.1"
    port = os.getenv("RTSP_PORT", "8554").strip() or "8554"
    stream_path = os.getenv("RTSP_PATH", "traffic").strip().lstrip("/") or "traffic"
    return f"rtsp://{host}:{port}/{stream_path}"


def _resolve_xml_path(
    raw_value: str,
    default_filename: str,
) -> Path:
    candidate = Path(raw_value.strip())
    if not candidate.is_absolute():
        candidate = (PROJECT_ROOT / candidate).resolve()

    if candidate.is_file() and candidate.suffix.lower() == ".xml":
        return candidate

    if candidate.is_dir():
        preferred = candidate / default_filename
        if preferred.is_file():
            return preferred
        xml_files = sorted(candidate.glob("*.xml"))
        if xml_files:
            return xml_files[0]

    return candidate / default_filename


def resolve_openvino_model_xml(path_value: str | Path | None = None) -> Path:
    """Resolve the OpenVINO IR `.xml` model file from a file or directory path."""
    raw = (
        str(path_value)
        if path_value is not None
        else os.getenv("OPENVINO_MODEL_DIR", os.getenv("MODEL_PATH", "models/detection/openvino/"))
    )
    return _resolve_xml_path(raw, "yolo26s.xml")


def resolve_segmentation_model_xml(path_value: str | Path | None = None) -> Path:
    """Resolve the OpenVINO body-part segmentation `.xml` model file."""
    raw = (
        str(path_value)
        if path_value is not None
        else os.getenv("SEGMENTATION_MODEL_DIR", "models/segmentation/openvino/")
    )
    return _resolve_xml_path(raw, "carparts_yolo11n_seg.xml")


def resolve_color_model_xml(path_value: str | Path | None = None) -> Path:
    """Resolve the OpenVINO vehicle color classifier `.xml` model file."""
    raw = (
        str(path_value)
        if path_value is not None
        else os.getenv("COLOR_MODEL_DIR", "models/classification/openvino/")
    )
    return _resolve_xml_path(raw, "vehicle_color_classifier.xml")


@dataclass
class DetectionConfig:
    """Configuration container for OpenVINO detection, SORT tracking, and counting."""

    model_name: str = "yolo26s"
    weights_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("MODEL_WEIGHTS_PATH", "D:/vehicle-analytics-cache/weights/yolo26s.pt")
        )
    )
    openvino_model_xml: Path = field(default_factory=resolve_openvino_model_xml)
    device: str = field(default_factory=lambda: os.getenv("OPENVINO_DEVICE", "CPU").strip() or "CPU")
    confidence_threshold: float = field(
        default_factory=lambda: float(os.getenv("CONFIDENCE_THRESHOLD", "0.25"))
    )
    iou_threshold: float = field(
        default_factory=lambda: float(os.getenv("IOU_THRESHOLD", "0.45"))
    )
    input_size: tuple[int, int] = (640, 640)
    target_vehicle_names: dict[str, str] = field(
        default_factory=lambda: dict(TARGET_VEHICLE_CLASS_NAMES)
    )
    fallback_vehicle_classes: dict[int, str] = field(
        default_factory=lambda: dict(DEFAULT_COCO_VEHICLE_CLASSES)
    )
    default_video_input: Path = field(
        default_factory=lambda: (
            PROJECT_ROOT / os.getenv("VIDEO_INPUT", "videos/traffic.mp4")
        ).resolve()
    )
    output_video_path: Path = field(
        default_factory=lambda: (
            PROJECT_ROOT
            / os.getenv("OUTPUT_VIDEO_PATH", "videos/output/traffic_detected.mp4")
        ).resolve()
    )
    tracked_output_video_path: Path = field(
        default_factory=lambda: (
            PROJECT_ROOT
            / os.getenv(
                "TRACKED_OUTPUT_VIDEO_PATH", "videos/output/traffic_tracked_counted.mp4"
            )
        ).resolve()
    )
    rtsp_url: str = field(default_factory=resolve_rtsp_source_url)
    show_display: bool = True
    window_name: str = "Vehicle Analytics - OpenVINO YOLO + SORT"

    # Phase 4: SORT parameters
    sort_max_age: int = field(default_factory=lambda: int(os.getenv("SORT_MAX_AGE", "15")))
    sort_min_hits: int = field(default_factory=lambda: int(os.getenv("SORT_MIN_HITS", "3")))
    sort_iou_threshold: float = field(
        default_factory=lambda: float(os.getenv("SORT_IOU_THRESHOLD", "0.30"))
    )
    trajectory_history_length: int = field(
        default_factory=lambda: int(os.getenv("TRAJECTORY_HISTORY_LENGTH", "30"))
    )

    # Phase 4: Line-crossing parameters
    counting_line_id: str = field(
        default_factory=lambda: os.getenv("COUNTING_LINE_ID", "line-1").strip() or "line-1"
    )
    counting_line_start: tuple[int, int] = field(
        default_factory=lambda: parse_point_env(
            os.getenv("COUNTING_LINE_START", "0,216"), (0, 216)
        )
    )
    counting_line_end: tuple[int, int] = field(
        default_factory=lambda: parse_point_env(
            os.getenv("COUNTING_LINE_END", "768,216"), (768, 216)
        )
    )
    crossing_hysteresis: float = field(
        default_factory=lambda: float(os.getenv("CROSSING_HYSTERESIS", "8.0"))
    )

    # Phase 5: Body-part segmentation & masked color classification
    segmentation_model_xml: Path = field(default_factory=resolve_segmentation_model_xml)
    color_model_xml: Path = field(default_factory=resolve_color_model_xml)
    color_output_video_path: Path = field(
        default_factory=lambda: (
            PROJECT_ROOT
            / os.getenv("COLOR_OUTPUT_VIDEO_PATH", "videos/output/traffic_color_annotated.mp4")
        ).resolve()
    )
    seg_confidence_threshold: float = field(
        default_factory=lambda: float(os.getenv("SEG_CONFIDENCE_THRESHOLD", "0.20"))
    )
    seg_iou_threshold: float = field(
        default_factory=lambda: float(os.getenv("SEG_IOU_THRESHOLD", "0.45"))
    )
    seg_mask_threshold: float = field(
        default_factory=lambda: float(os.getenv("SEG_MASK_THRESHOLD", "0.50"))
    )
    seg_min_body_pixels: int = field(
        default_factory=lambda: int(os.getenv("SEG_MIN_BODY_PIXELS", "250"))
    )
    seg_min_body_area_ratio: float = field(
        default_factory=lambda: float(os.getenv("SEG_MIN_BODY_AREA_RATIO", "0.04"))
    )
    color_confidence_threshold: float = field(
        default_factory=lambda: float(os.getenv("COLOR_CONFIDENCE_THRESHOLD", "0.35"))
    )
    color_ema_alpha: float = field(
        default_factory=lambda: float(os.getenv("COLOR_EMA_ALPHA", "0.40"))
    )
    color_crop_pad_fraction: float = field(
        default_factory=lambda: float(os.getenv("COLOR_CROP_PAD_FRACTION", "0.0"))
    )
    debug_artifacts_dir: Path = field(
        default_factory=lambda: (
            PROJECT_ROOT / os.getenv("COLOR_DEBUG_DIR", "artifacts/phase5_debug")
        ).resolve()
    )

    # Phase 6 & 7: PostgreSQL Event Persistence & Camera Metadata Configuration
    camera_id: str = field(
        default_factory=lambda: os.getenv("CAMERA_ID", "camera-001").strip() or "camera-001"
    )
    db_host: str = field(
        default_factory=lambda: os.getenv("DB_HOST", "127.0.0.1").strip() or "127.0.0.1"
    )
    db_port: int = field(default_factory=lambda: int(os.getenv("DB_PORT", "5432")))
    db_name: str = field(
        default_factory=lambda: os.getenv("DB_NAME", "vehicle_analytics").strip()
        or "vehicle_analytics"
    )
    db_user: str = field(
        default_factory=lambda: os.getenv("DB_USER", "vehicle_admin").strip() or "vehicle_admin"
    )
    db_password: str = field(
        default_factory=lambda: os.getenv("DB_PASSWORD", ""), repr=False
    )
    database_url: str = field(
        default_factory=lambda: os.getenv("DATABASE_URL", "").strip(), repr=False
    )
    enable_db_persistence: bool = field(
        default_factory=lambda: os.getenv("ENABLE_DB_PERSISTENCE", "true").strip().lower()
        not in {"0", "false", "no", "off"}
    )
    db_min_connections: int = field(
        default_factory=lambda: int(os.getenv("DB_MIN_CONNECTIONS", "1"))
    )
    db_max_connections: int = field(
        default_factory=lambda: int(os.getenv("DB_MAX_CONNECTIONS", "5"))
    )
    db_connect_timeout: int = field(
        default_factory=lambda: int(os.getenv("DB_CONNECT_TIMEOUT", "5"))
    )
    db_retry_attempts: int = field(
        default_factory=lambda: int(os.getenv("DB_RETRY_ATTEMPTS", "3"))
    )

    @property
    def is_db_configured(self) -> bool:
        """Return True when DATABASE_URL or full discrete DB_* settings are present."""
        return bool(self.database_url) or bool(
            self.db_host and self.db_name and self.db_user and self.db_password
        )

    def resolve_psycopg_conninfo(self) -> str:
        """Build sanitized PostgreSQL conninfo string reusing backend.config logic."""
        from backend.config import normalize_psycopg_conninfo

        return normalize_psycopg_conninfo(
            database_url=self.database_url,
            db_host=self.db_host,
            db_port=self.db_port,
            db_name=self.db_name,
            db_user=self.db_user,
            db_password=self.db_password,
            connect_timeout=self.db_connect_timeout,
        )

    def __post_init__(self) -> None:
        if not (0.0 < self.confidence_threshold <= 1.0):
            raise ValueError(
                f"confidence_threshold must be in (0.0, 1.0], got {self.confidence_threshold}"
            )
        if not (0.0 < self.iou_threshold <= 1.0):
            raise ValueError(f"iou_threshold must be in (0.0, 1.0], got {self.iou_threshold}")
        if self.input_size[0] <= 0 or self.input_size[1] <= 0:
            raise ValueError(f"input_size must be positive, got {self.input_size}")
        if self.sort_max_age < 0:
            raise ValueError(f"sort_max_age must be >= 0, got {self.sort_max_age}")
        if self.sort_min_hits < 1:
            raise ValueError(f"sort_min_hits must be >= 1, got {self.sort_min_hits}")
        if not (0.0 < self.sort_iou_threshold <= 1.0):
            raise ValueError(
                f"sort_iou_threshold must be in (0.0, 1.0], got {self.sort_iou_threshold}"
            )
        if self.trajectory_history_length < 1:
            raise ValueError(
                f"trajectory_history_length must be >= 1, got {self.trajectory_history_length}"
            )
        if self.counting_line_start == self.counting_line_end:
            raise ValueError("counting_line_start and counting_line_end must differ.")
        if self.crossing_hysteresis < 0.0:
            raise ValueError(
                f"crossing_hysteresis must be >= 0.0, got {self.crossing_hysteresis}"
            )
        if not (0.0 < self.seg_confidence_threshold <= 1.0):
            raise ValueError(
                f"seg_confidence_threshold must be in (0.0, 1.0], got {self.seg_confidence_threshold}"
            )
        if not (0.0 < self.seg_iou_threshold <= 1.0):
            raise ValueError(
                f"seg_iou_threshold must be in (0.0, 1.0], got {self.seg_iou_threshold}"
            )
        if not (0.0 < self.seg_mask_threshold < 1.0):
            raise ValueError(
                f"seg_mask_threshold must be in (0.0, 1.0), got {self.seg_mask_threshold}"
            )
        if self.seg_min_body_pixels < 1:
            raise ValueError(
                f"seg_min_body_pixels must be >= 1, got {self.seg_min_body_pixels}"
            )
        if not (0.0 <= self.seg_min_body_area_ratio <= 1.0):
            raise ValueError(
                f"seg_min_body_area_ratio must be in [0.0, 1.0], got {self.seg_min_body_area_ratio}"
            )
        if not (0.0 <= self.color_confidence_threshold <= 1.0):
            raise ValueError(
                f"color_confidence_threshold must be in [0.0, 1.0], got {self.color_confidence_threshold}"
            )
        if not (0.0 < self.color_ema_alpha <= 1.0):
            raise ValueError(
                f"color_ema_alpha must be in (0.0, 1.0], got {self.color_ema_alpha}"
            )
        if self.db_connect_timeout < 1:
            raise ValueError(f"db_connect_timeout must be >= 1, got {self.db_connect_timeout}")
        if self.db_retry_attempts < 1:
            raise ValueError(f"db_retry_attempts must be >= 1, got {self.db_retry_attempts}")
        if self.db_min_connections < 1:
            raise ValueError(f"db_min_connections must be >= 1, got {self.db_min_connections}")
        if self.db_max_connections < self.db_min_connections:
            raise ValueError(
                f"db_max_connections ({self.db_max_connections}) must be >= "
                f"db_min_connections ({self.db_min_connections})"
            )
        if not self.camera_id.strip():
            raise ValueError("camera_id must be non-empty")


def load_detection_config(
    model_path: str | Path | None = None,
    device: str | None = None,
    confidence_threshold: float | None = None,
    iou_threshold: float | None = None,
    output_video_path: str | Path | None = None,
    tracked_output_video_path: str | Path | None = None,
    color_output_video_path: str | Path | None = None,
    segmentation_model_path: str | Path | None = None,
    color_model_path: str | Path | None = None,
    show_display: bool | None = None,
    sort_max_age: int | None = None,
    sort_min_hits: int | None = None,
    sort_iou_threshold: float | None = None,
    counting_line_id: str | None = None,
    counting_line_start: tuple[int, int] | None = None,
    counting_line_end: tuple[int, int] | None = None,
    crossing_hysteresis: float | None = None,
    database_url: str | None = None,
    enable_db_persistence: bool | None = None,
    camera_id: str | None = None,
) -> DetectionConfig:
    """Create a DetectionConfig from `.env` with optional explicit overrides."""
    load_cv_env()
    config = DetectionConfig()
    if model_path is not None:
        config.openvino_model_xml = resolve_openvino_model_xml(model_path)
    if segmentation_model_path is not None:
        config.segmentation_model_xml = resolve_segmentation_model_xml(segmentation_model_path)
    if color_model_path is not None:
        config.color_model_xml = resolve_color_model_xml(color_model_path)
    if device is not None and device.strip():
        config.device = device.strip().upper()
    if confidence_threshold is not None:
        config.confidence_threshold = confidence_threshold
    if iou_threshold is not None:
        config.iou_threshold = iou_threshold
    if output_video_path is not None:
        out_path = Path(output_video_path)
        if not out_path.is_absolute():
            out_path = (PROJECT_ROOT / out_path).resolve()
        config.output_video_path = out_path
    if tracked_output_video_path is not None:
        t_out = Path(tracked_output_video_path)
        if not t_out.is_absolute():
            t_out = (PROJECT_ROOT / t_out).resolve()
        config.tracked_output_video_path = t_out
    if color_output_video_path is not None:
        c_out = Path(color_output_video_path)
        if not c_out.is_absolute():
            c_out = (PROJECT_ROOT / c_out).resolve()
        config.color_output_video_path = c_out
    if show_display is not None:
        config.show_display = show_display
    if sort_max_age is not None:
        config.sort_max_age = sort_max_age
    if sort_min_hits is not None:
        config.sort_min_hits = sort_min_hits
    if sort_iou_threshold is not None:
        config.sort_iou_threshold = sort_iou_threshold
    if counting_line_id is not None and counting_line_id.strip():
        config.counting_line_id = counting_line_id.strip()
    if counting_line_start is not None:
        config.counting_line_start = counting_line_start
    if counting_line_end is not None:
        config.counting_line_end = counting_line_end
    if crossing_hysteresis is not None:
        config.crossing_hysteresis = crossing_hysteresis
    if database_url is not None:
        config.database_url = database_url.strip()
    if enable_db_persistence is not None:
        config.enable_db_persistence = bool(enable_db_persistence)
    if camera_id is not None and camera_id.strip():
        config.camera_id = camera_id.strip()

    config.__post_init__()
    return config
