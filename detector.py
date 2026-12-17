from collections import deque
from dataclasses import dataclass, field
import math
import time
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from config import Config

SKELETON_EDGES: Tuple[Tuple[int, int], ...] = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
)

COLOR_NORMAL = (0, 200, 0)
COLOR_NORMAL_DIM = (0, 140, 0)
COLOR_SUSPECTED = (0, 215, 255)
COLOR_CONFIRMED = (0, 0, 255)
COLOR_SKELETON = (255, 200, 100)


@dataclass
class PersonState:
    status: str = "NORMAL"
    y_history: Deque[Tuple[float, float, float]] = field(default_factory=deque)
    last_drop_time: float = 0.0
    suspected_since: float = 0.0
    immobility_since: float = 0.0
    last_alert_time: float = 0.0
    anchor_keypoints: Optional[np.ndarray] = None
    last_seen: float = 0.0


@dataclass
class FallEvent:
    track_id: int
    bbox: Tuple[float, float, float, float]
    immobility_seconds: float


@dataclass
class DetectionSummary:
    overall_status: str
    max_immobility_seconds: float
    person_count: int
    fall_events: List[FallEvent] = field(default_factory=list)


class FallDetector:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = YOLO(config.model_path)
        self.states: Dict[int, PersonState] = {}

    def reset(self) -> None:
        self.states.clear()

    def _get_midpoint(
        self,
        kpts: np.ndarray,
        idx_a: int,
        idx_b: int,
    ) -> Optional[Tuple[float, float]]:
        thresh = self.config.keypoint_conf_threshold
        pts = []
        for idx in (idx_a, idx_b):
            x, y, conf = kpts[idx]
            if conf >= thresh and (x > 0 or y > 0):
                pts.append((float(x), float(y)))
        if not pts:
            return None
        if len(pts) == 1:
            return pts[0]
        return ((pts[0][0] + pts[1][0]) * 0.5, (pts[0][1] + pts[1][1]) * 0.5)

    def _is_horizontal_posture(
        self,
        bbox: Tuple[float, float, float, float],
        kpts: np.ndarray,
    ) -> bool:
        x1, y1, x2, y2 = bbox
        width = max(1.0, x2 - x1)
        height = max(1.0, y2 - y1)
        if (width / height) > self.config.aspect_ratio_threshold:
            return True

        shoulder = self._get_midpoint(kpts, 5, 6)
        hip = self._get_midpoint(kpts, 11, 12)
        if shoulder is not None and hip is not None:
            dx = abs(shoulder[0] - hip[0])
            dy = abs(shoulder[1] - hip[1])
            angle_deg = math.degrees(math.atan2(dy, dx))
            if angle_deg <= self.config.torso_angle_threshold_deg:
                return True
        return False

    def _get_reference_y(self, kpts: np.ndarray) -> Optional[float]:
        hip = self._get_midpoint(kpts, 11, 12)
        if hip is not None:
            return hip[1]
        nose_x, nose_y, nose_conf = kpts[0]
        if nose_conf >= self.config.keypoint_conf_threshold and (nose_x > 0 or nose_y > 0):
            return float(nose_y)
        return None

    def _update_drop_detection(
        self,
        state: PersonState,
        now: float,
        ref_y: Optional[float],
        bbox_height: float,
    ) -> bool:
        if ref_y is None:
            return (now - state.last_drop_time) <= 1.5

        state.y_history.append((now, ref_y, bbox_height))
        cutoff = now - self.config.drop_window_seconds
        while state.y_history and state.y_history[0][0] < cutoff:
            state.y_history.popleft()

        if len(state.y_history) >= 2:
            min_y = min(item[1] for item in state.y_history)
            max_h = max(item[2] for item in state.y_history)
            drop_px = ref_y - min_y
            threshold_px = max(
                self.config.drop_min_pixels,
                max_h * self.config.drop_min_fraction_of_height,
            )
            if drop_px >= threshold_px:
                state.last_drop_time = now

        return (now - state.last_drop_time) <= 1.5

    def _keypoint_displacement(
        self,
        prev_kpts: Optional[np.ndarray],
        curr_kpts: np.ndarray,
    ) -> float:
        if prev_kpts is None:
            return 0.0
        thresh = self.config.keypoint_conf_threshold
        valid = (prev_kpts[:, 2] >= thresh) & (curr_kpts[:, 2] >= thresh)
        if not np.any(valid):
            return 0.0
        diffs = curr_kpts[valid, :2] - prev_kpts[valid, :2]
        dists = np.linalg.norm(diffs, axis=1)
        return float(np.median(dists))

    def _draw_person(
        self,
        frame: np.ndarray,
        track_id: int,
        bbox: Tuple[float, float, float, float],
        kpts: np.ndarray,
        status: str,
        immobility_sec: float,
        any_confirmed: bool,
    ) -> None:
        x1, y1, x2, y2 = (int(v) for v in bbox)
        if status == "CONFIRMED":
            color = COLOR_CONFIRMED
            box_thickness = 3
            skeleton_thickness = 2
            font_scale = 0.65
            label = f"FALL DETECTED - ID #{track_id} ({immobility_sec:.1f}s)"
        elif status == "SUSPECTED":
            color = COLOR_SUSPECTED
            box_thickness = 2
            skeleton_thickness = 2
            font_scale = 0.58
            remain = max(0.0, self.config.fall_confirm_seconds - immobility_sec)
            label = f"ID #{track_id} | SUSPECTED ({remain:.1f}s)"
        else:
            color = COLOR_NORMAL_DIM if any_confirmed else COLOR_NORMAL
            box_thickness = 1 if any_confirmed else 2
            skeleton_thickness = 1 if any_confirmed else 2
            font_scale = 0.5 if any_confirmed else 0.55
            label = f"ID #{track_id} | NORMAL"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, box_thickness)
        cv2.putText(
            frame,
            label,
            (x1, max(22, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            2 if status == "CONFIRMED" else 1,
            cv2.LINE_AA,
        )

        thresh = self.config.keypoint_conf_threshold
        skel_color = (180, 180, 180) if (any_confirmed and status == "NORMAL") else COLOR_SKELETON
        for idx_a, idx_b in SKELETON_EDGES:
            xa, ya, ca = kpts[idx_a]
            xb, yb, cb = kpts[idx_b]
            if ca >= thresh and cb >= thresh and (xa > 0 or ya > 0) and (xb > 0 or yb > 0):
                cv2.line(
                    frame,
                    (int(xa), int(ya)),
                    (int(xb), int(yb)),
                    skel_color,
                    skeleton_thickness,
                    cv2.LINE_AA,
                )

        for x, y, conf in kpts:
            if conf >= thresh and (x > 0 or y > 0):
                cv2.circle(frame, (int(x), int(y)), 3, color, -1, cv2.LINE_AA)

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, DetectionSummary]:
        now = time.time()
        annotated = frame.copy()

        results = self.model.track(
            annotated,
            persist=True,
            tracker="bytetrack.yaml",
            conf=self.config.conf_threshold,
            device=self.device,
            verbose=False,
        )

        overall_status = "NORMAL"
        max_immobility = 0.0
        person_count = 0
        fall_events: List[FallEvent] = []
        render_items: List[Tuple[int, Tuple[float, float, float, float], np.ndarray, str, float]] = []

        if results and results[0].boxes is not None and results[0].keypoints is not None:
            boxes = results[0].boxes
            kpts_all = results[0].keypoints.data.cpu().numpy()
            xyxy_all = boxes.xyxy.cpu().numpy()
            ids = (
                boxes.id.int().cpu().tolist()
                if boxes.id is not None
                else list(range(len(xyxy_all)))
            )

            person_count = len(xyxy_all)
            for idx, track_id in enumerate(ids):
                bbox = tuple(float(v) for v in xyxy_all[idx])
                kpts = kpts_all[idx]
                state = self.states.setdefault(track_id, PersonState())
                state.last_seen = now

                bbox_w = max(1.0, bbox[2] - bbox[0])
                bbox_h = max(1.0, bbox[3] - bbox[1])
                ref_size = max(bbox_w, bbox_h)

                ref_y = self._get_reference_y(kpts)
                recent_drop = self._update_drop_detection(state, now, ref_y, bbox_h)
                horizontal = self._is_horizontal_posture(bbox, kpts)

                if state.status == "NORMAL":
                    if horizontal and recent_drop:
                        state.status = "SUSPECTED"
                        state.suspected_since = now
                        state.immobility_since = now
                        state.anchor_keypoints = kpts.copy()
                elif state.status in ("SUSPECTED", "CONFIRMED"):
                    if not horizontal:
                        state.status = "NORMAL"
                        state.anchor_keypoints = None
                    else:
                        disp = self._keypoint_displacement(state.anchor_keypoints, kpts)
                        move_thresh = max(
                            self.config.immobility_min_pixels,
                            ref_size * self.config.immobility_disp_fraction,
                        )
                        if disp > move_thresh:
                            state.immobility_since = now
                            state.anchor_keypoints = kpts.copy()
                            if state.status == "CONFIRMED":
                                state.status = "SUSPECTED"

                        immobility_sec = now - state.immobility_since
                        if (
                            state.status == "SUSPECTED"
                            and immobility_sec >= self.config.fall_confirm_seconds
                        ):
                            state.status = "CONFIRMED"

                        if state.status == "CONFIRMED":
                            if (now - state.last_alert_time) >= self.config.alert_cooldown_seconds:
                                state.last_alert_time = now
                                fall_events.append(
                                    FallEvent(
                                        track_id=track_id,
                                        bbox=bbox,
                                        immobility_seconds=immobility_sec,
                                    )
                                )

                immobility_sec = (
                    (now - state.immobility_since)
                    if state.status in ("SUSPECTED", "CONFIRMED")
                    else 0.0
                )
                max_immobility = max(max_immobility, immobility_sec)

                if state.status == "CONFIRMED":
                    overall_status = "CONFIRMED"
                elif state.status == "SUSPECTED" and overall_status != "CONFIRMED":
                    overall_status = "SUSPECTED"

                render_items.append((track_id, bbox, kpts, state.status, immobility_sec))

        any_confirmed = overall_status == "CONFIRMED"
        for track_id, bbox, kpts, status, immobility_sec in render_items:
            self._draw_person(
                annotated,
                track_id=track_id,
                bbox=bbox,
                kpts=kpts,
                status=status,
                immobility_sec=immobility_sec,
                any_confirmed=any_confirmed,
            )

        stale_ids = [
            tid for tid, st in self.states.items() if (now - st.last_seen) > 10.0
        ]
        for tid in stale_ids:
            del self.states[tid]

        return annotated, DetectionSummary(
            overall_status=overall_status,
            max_immobility_seconds=max_immobility,
            person_count=person_count,
            fall_events=fall_events,
        )
