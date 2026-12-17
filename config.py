from dataclasses import dataclass
import os
from pathlib import Path
from typing import Union

from dotenv import load_dotenv

load_dotenv()


def _parse_camera_source(raw_value: str) -> Union[int, str]:
    value = raw_value.strip()
    if value.isdigit() or (value.startswith("-") and value[1:].isdigit()):
        return int(value)
    return value


def _parse_bool(raw_value: str, default: bool = True) -> bool:
    value = raw_value.strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    return default


@dataclass(frozen=True)
class Config:
    telegram_bot_token: str
    telegram_chat_id: str
    camera_source: Union[int, str]
    fall_confirm_seconds: float
    alert_cooldown_seconds: float
    pre_fall_seconds: float
    post_fall_seconds: float
    video_fps: int
    send_video_alert: bool
    escalation_seconds: float
    event_log_file: Path
    model_path: str = "yolov8n-pose.pt"
    alerts_dir: Path = Path("alerts")

    conf_threshold: float = 0.45
    keypoint_conf_threshold: float = 0.35

    aspect_ratio_threshold: float = 1.2
    torso_angle_threshold_deg: float = 35.0

    drop_window_seconds: float = 0.8
    drop_min_fraction_of_height: float = 0.22
    drop_min_pixels: float = 35.0

    immobility_disp_fraction: float = 0.04
    immobility_min_pixels: float = 14.0

    video_max_width: int = 960
    reconnect_delay_seconds: float = 2.0


def load_config() -> Config:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    raw_source = os.getenv("CAMERA_SOURCE", "0")
    fall_confirm = float(os.getenv("FALL_CONFIRM_SECONDS", "4"))
    cooldown = float(os.getenv("ALERT_COOLDOWN_SECONDS", "30"))
    pre_fall = float(os.getenv("PRE_FALL_SECONDS", "4"))
    post_fall = float(os.getenv("POST_FALL_SECONDS", "5"))
    video_fps = int(float(os.getenv("VIDEO_FPS", "15")))
    send_video = _parse_bool(os.getenv("SEND_VIDEO_ALERT", "true"), default=True)
    escalation = float(os.getenv("ESCALATION_SECONDS", "30"))
    event_log_raw = os.getenv("EVENT_LOG_FILE", "alerts/events.json").strip() or "alerts/events.json"

    alerts_dir = Path("alerts")
    alerts_dir.mkdir(parents=True, exist_ok=True)
    event_log_path = Path(event_log_raw)
    event_log_path.parent.mkdir(parents=True, exist_ok=True)

    return Config(
        telegram_bot_token=token,
        telegram_chat_id=chat_id,
        camera_source=_parse_camera_source(raw_source),
        fall_confirm_seconds=max(0.5, fall_confirm),
        alert_cooldown_seconds=max(1.0, cooldown),
        pre_fall_seconds=max(1.0, pre_fall),
        post_fall_seconds=max(1.0, post_fall),
        video_fps=max(5, min(30, video_fps)),
        send_video_alert=send_video,
        escalation_seconds=max(5.0, escalation),
        event_log_file=event_log_path,
        alerts_dir=alerts_dir,
    )
