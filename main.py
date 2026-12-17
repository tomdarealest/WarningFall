from collections import deque
from dataclasses import dataclass
from datetime import datetime
import time
from typing import Deque, List, Optional, Union

import cv2
import numpy as np

from config import Config, load_config
from detector import (
    COLOR_CONFIRMED,
    COLOR_NORMAL,
    COLOR_SUSPECTED,
    DetectionSummary,
    FallDetector,
)
from notifier import TelegramNotifier

WINDOW_NAME = "Fall & Immobility Detection"


@dataclass
class ActiveClip:
    track_id: int
    event_time: datetime
    frames: List[np.ndarray]
    end_mono: float
    max_frames: int


def open_camera(source: Union[int, str]) -> Optional[cv2.VideoCapture]:
    cap = cv2.VideoCapture(source)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap
    cap.release()
    return None


def resize_for_video(frame: np.ndarray, max_width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        new_w = int(w * scale)
        new_h = int(h * scale)
    else:
        new_w, new_h = w, h
    new_w -= new_w % 2
    new_h -= new_h % 2
    if new_w == w and new_h == h:
        return frame.copy()
    return cv2.resize(frame, (max(2, new_w), max(2, new_h)))


def draw_hud(
    frame: np.ndarray,
    fps: float,
    device: str,
    summary: DetectionSummary,
    confirm_seconds: float,
    is_recording: bool,
) -> None:
    if summary.overall_status == "CONFIRMED":
        status_color = COLOR_CONFIRMED
    elif summary.overall_status == "SUSPECTED":
        status_color = COLOR_SUSPECTED
    else:
        status_color = COLOR_NORMAL

    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (420, 130), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    rec_tag = " | REC" if is_recording else ""
    cv2.putText(
        frame,
        f"FPS: {fps:.1f} | {device.upper()} | People: {summary.person_count}{rec_tag}",
        (20, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (230, 230, 230),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Status: {summary.overall_status}",
        (20, 66),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        status_color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Immobility: {summary.max_immobility_seconds:.1f}s / {confirm_seconds:.1f}s",
        (20, 96),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (230, 230, 230),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "[Q] Quit  [R] Reset  [T] Test Telegram",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (180, 180, 180),
        1,
        cv2.LINE_AA,
    )


def run(config: Config) -> None:
    detector = FallDetector(config)
    notifier = TelegramNotifier(config)
    notifier.start_polling()
    print(f"[System] Khoi dong model tren thiet bi: {detector.device.upper()}")
    print(f"[System] Nguon camera: {config.camera_source}")

    buffer_len = max(1, int(config.pre_fall_seconds * config.video_fps))
    ring_buffer: Deque[np.ndarray] = deque(maxlen=buffer_len)
    sample_interval = 1.0 / max(1, config.video_fps)
    last_sample_mono = 0.0
    active_clips: List[ActiveClip] = []

    cap: Optional[cv2.VideoCapture] = None
    prev_time = time.perf_counter()
    fps = 0.0
    last_annotated: Optional[np.ndarray] = None

    try:
        while True:
            if cap is None or not cap.isOpened():
                print(f"[Camera] Dang ket noi toi {config.camera_source}...")
                cap = open_camera(config.camera_source)
                if cap is None:
                    time.sleep(config.reconnect_delay_seconds)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                    continue
                print("[Camera] Ket noi thanh cong.")

            ok, frame = cap.read()
            if not ok or frame is None:
                print("[Camera] Mat ket noi luong video. Dang thu ket noi lai...")
                cap.release()
                cap = None
                time.sleep(config.reconnect_delay_seconds)
                continue

            annotated, summary = detector.process_frame(frame)

            now_mono = time.perf_counter()
            dt = max(1e-6, now_mono - prev_time)
            prev_time = now_mono
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)

            if (now_mono - last_sample_mono) >= sample_interval:
                last_sample_mono = now_mono
                video_frame = resize_for_video(annotated, config.video_max_width)
                ring_buffer.append(video_frame)
                for clip in active_clips:
                    clip.frames.append(video_frame)

            for event in summary.fall_events:
                event_time = datetime.now()
                full_path, crop_path = notifier.send_fall_photos(
                    annotated,
                    bbox=event.bbox,
                    track_id=event.track_id,
                    immobility_seconds=event.immobility_seconds,
                    event_time=event_time,
                )
                print(
                    f"[Alert] Phat hien te nga ID #{event.track_id}! "
                    f"Da luu anh: {full_path.name}, {crop_path.name}"
                )

                if config.send_video_alert and len(active_clips) < 3:
                    already_recording = any(
                        c.track_id == event.track_id for c in active_clips
                    )
                    if not already_recording:
                        max_clip_frames = int(
                            (config.pre_fall_seconds + config.post_fall_seconds)
                            * config.video_fps
                        ) + 5
                        active_clips.append(
                            ActiveClip(
                                track_id=event.track_id,
                                event_time=event_time,
                                frames=list(ring_buffer),
                                end_mono=now_mono + config.post_fall_seconds,
                                max_frames=max_clip_frames,
                            )
                        )

            completed: List[ActiveClip] = []
            remaining: List[ActiveClip] = []
            for clip in active_clips:
                if now_mono >= clip.end_mono or len(clip.frames) >= clip.max_frames:
                    completed.append(clip)
                else:
                    remaining.append(clip)
            active_clips = remaining

            for clip in completed:
                video_path = notifier.send_fall_video(
                    frames=clip.frames,
                    track_id=clip.track_id,
                    event_time=clip.event_time,
                    fps=config.video_fps,
                )
                print(f"[Video] Dang xuat va gui clip: {video_path.name}")

            draw_hud(
                annotated,
                fps=fps,
                device=detector.device,
                summary=summary,
                confirm_seconds=config.fall_confirm_seconds,
                is_recording=bool(active_clips),
            )
            last_annotated = annotated
            cv2.imshow(WINDOW_NAME, annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                detector.reset()
                active_clips.clear()
                print("[System] Da reset trang thai canh bao.")
            elif key == ord("t"):
                notifier.send_test_alert(last_annotated)
                print("[System] Dang gui anh/tin nhan test Telegram...")
    finally:
        notifier.stop()
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run(load_config())
