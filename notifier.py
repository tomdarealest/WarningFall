from datetime import datetime
import json
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests

from config import Config


def _stamp_timestamp(frame: np.ndarray, timestamp: datetime) -> np.ndarray:
    stamped = frame.copy()
    ts_text = timestamp.strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(
        stamped,
        ts_text,
        (15, max(25, stamped.shape[0] - 15)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return stamped


def _crop_with_margin(
    frame: np.ndarray,
    bbox: Tuple[float, float, float, float],
    margin_ratio: float = 0.3,
) -> np.ndarray:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    pad_x = bw * margin_ratio
    pad_y = bh * margin_ratio

    cx1 = max(0, int(x1 - pad_x))
    cy1 = max(0, int(y1 - pad_y))
    cx2 = min(w, int(x2 + pad_x))
    cy2 = min(h, int(y2 + pad_y))

    if cx2 <= cx1 or cy2 <= cy1:
        return frame.copy()
    return frame[cy1:cy2, cx1:cx2].copy()


def _format_user_name(user: Dict[str, Any]) -> str:
    first = str(user.get("first_name", "")).strip()
    last = str(user.get("last_name", "")).strip()
    full = f"{first} {last}".strip()
    if full:
        return full
    username = str(user.get("username", "")).strip()
    if username:
        return f"@{username}"
    return "Nguoi dung"


class TelegramNotifier:
    def __init__(self, config: Config) -> None:
        self.token = config.telegram_bot_token
        self.chat_id = config.telegram_chat_id
        self.alerts_dir = config.alerts_dir
        self.alerts_dir.mkdir(parents=True, exist_ok=True)
        self.escalation_seconds = config.escalation_seconds
        self.event_log_file = config.event_log_file
        self.event_log_file.parent.mkdir(parents=True, exist_ok=True)

        self._file_lock = threading.Lock()
        self._event_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._events: Dict[str, Dict[str, Any]] = {}
        self._timers: Dict[str, threading.Timer] = {}
        self._polling_thread: Optional[threading.Thread] = None
        self._load_events()

    @property
    def is_configured(self) -> bool:
        return bool(
            self.token
            and self.chat_id
            and self.token != "your_bot_token_here"
            and self.chat_id != "your_chat_id_here"
        )

    def _load_events(self) -> None:
        if not self.event_log_file.exists():
            return
        try:
            raw = self.event_log_file.read_text(encoding="utf-8")
            data = json.loads(raw)
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict) and "event_id" in item:
                        self._events[item["event_id"]] = item
        except (OSError, ValueError):
            pass

    def _save_events_locked(self) -> None:
        payload = list(self._events.values())
        tmp_path = self.event_log_file.with_suffix(".tmp")
        try:
            tmp_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp_path.replace(self.event_log_file)
        except OSError as exc:
            print(f"[EventLog] Loi ghi file {self.event_log_file}: {exc}")

    def start_polling(self) -> None:
        if not self.is_configured:
            return
        if self._polling_thread is not None and self._polling_thread.is_alive():
            return
        self._stop_event.clear()
        self._polling_thread = threading.Thread(
            target=self._poll_loop,
            daemon=True,
        )
        self._polling_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._event_lock:
            timers = list(self._timers.values())
            self._timers.clear()
        for timer in timers:
            timer.cancel()
        if self._polling_thread is not None and self._polling_thread.is_alive():
            self._polling_thread.join(timeout=1.0)

    def _post_photo(
        self,
        image_path: Path,
        caption: str,
        reply_markup: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not self.is_configured:
            print("[Telegram] Chua cau hinh token/chat_id. Chi luu anh cuc bo.")
            return

        url = f"https://api.telegram.org/bot{self.token}/sendPhoto"
        data: Dict[str, Any] = {"chat_id": self.chat_id, "caption": caption}
        if reply_markup is not None:
            data["reply_markup"] = json.dumps(reply_markup)

        try:
            with open(image_path, "rb") as photo_file:
                resp = requests.post(
                    url,
                    data=data,
                    files={"photo": photo_file},
                    timeout=15,
                )
            if not resp.ok:
                print(f"[Telegram] Loi gui anh ({resp.status_code}): {resp.text}")
            else:
                print(f"[Telegram] Da gui anh: {image_path.name}")
        except requests.RequestException as exc:
            print(f"[Telegram] Loi ket noi khi gui anh: {exc}")

    def _post_video(self, video_path: Path, caption: str) -> None:
        if not self.is_configured:
            print("[Telegram] Chua cau hinh token/chat_id. Chi luu video cuc bo.")
            return

        url = f"https://api.telegram.org/bot{self.token}/sendVideo"
        try:
            with open(video_path, "rb") as video_file:
                resp = requests.post(
                    url,
                    data={
                        "chat_id": self.chat_id,
                        "caption": caption,
                        "supports_streaming": "true",
                    },
                    files={"video": video_file},
                    timeout=60,
                )
            if not resp.ok:
                print(f"[Telegram] Loi gui video ({resp.status_code}): {resp.text}")
            else:
                print(f"[Telegram] Da gui video: {video_path.name}")
        except requests.RequestException as exc:
            print(f"[Telegram] Loi ket noi khi gui video: {exc}")

    def _post_message(self, text: str) -> None:
        if not self.is_configured:
            print("[Telegram] Chua cau hinh token/chat_id.")
            return

        url = f"https://api.telegram.org/bot{self.token}/sendMessage"
        try:
            resp = requests.post(
                url,
                data={"chat_id": self.chat_id, "text": text},
                timeout=10,
            )
            if not resp.ok:
                print(f"[Telegram] Loi gui tin nhan ({resp.status_code}): {resp.text}")
        except requests.RequestException as exc:
            print(f"[Telegram] Loi ket noi khi gui tin nhan: {exc}")

    def _answer_callback_query(self, callback_query_id: str, text: str = "") -> None:
        url = f"https://api.telegram.org/bot{self.token}/answerCallbackQuery"
        payload: Dict[str, Any] = {"callback_query_id": callback_query_id}
        if text:
            payload["text"] = text
        try:
            requests.post(url, data=payload, timeout=10)
        except requests.RequestException as exc:
            print(f"[Telegram] Loi answerCallbackQuery: {exc}")

    def _edit_message_caption(
        self,
        chat_id: Any,
        message_id: int,
        caption: str,
    ) -> None:
        url = f"https://api.telegram.org/bot{self.token}/editMessageCaption"
        payload = {
            "chat_id": chat_id,
            "message_id": message_id,
            "caption": caption,
            "reply_markup": json.dumps({"inline_keyboard": []}),
        }
        try:
            resp = requests.post(url, data=payload, timeout=10)
            if not resp.ok:
                print(f"[Telegram] Loi editMessageCaption ({resp.status_code}): {resp.text}")
        except requests.RequestException as exc:
            print(f"[Telegram] Loi ket noi khi editMessageCaption: {exc}")

    def _on_escalation_timeout(self, event_id: str) -> None:
        if self._stop_event.is_set():
            return

        track_id: Optional[int] = None
        with self._event_lock:
            self._timers.pop(event_id, None)
            event = self._events.get(event_id)
            if event is None or event.get("status") != "pending":
                return
            event["status"] = "escalated"
            track_id = event.get("track_id")
            self._save_events_locked()

        if track_id is not None:
            msg = (
                f"[NHẮC LẠI KHẨN CẤP] Sự kiện ID #{track_id} "
                f"chưa có phản hồi sau {int(self.escalation_seconds)}s!"
            )
            print(f"[Escalation] {msg}")
            self._post_message(msg)

    def _handle_callback_query(self, cq: Dict[str, Any]) -> None:
        cq_id = str(cq.get("id", ""))
        data = str(cq.get("data", ""))
        responder_name = _format_user_name(cq.get("from", {}))

        if ":" not in data:
            if cq_id:
                self._answer_callback_query(cq_id)
            return

        action, event_id = data.split(":", 1)
        if action not in ("false_alarm", "confirm_emergency"):
            if cq_id:
                self._answer_callback_query(cq_id)
            return

        if cq_id:
            ack_text = (
                "Đã đánh dấu báo giả / an toàn"
                if action == "false_alarm"
                else "Đã xác nhận khẩn cấp!"
            )
            self._answer_callback_query(cq_id, ack_text)

        now = datetime.now()
        now_full = now.strftime("%Y-%m-%d %H:%M:%S")
        now_short = now.strftime("%H:%M:%S")

        track_id: Optional[int] = None
        event_timestamp = ""
        status_line = ""

        with self._event_lock:
            timer = self._timers.pop(event_id, None)
            if timer is not None:
                timer.cancel()

            event = self._events.get(event_id)
            if event is not None:
                if event.get("status") in ("false_alarm", "confirmed"):
                    return
                event["responded_at"] = now_full
                event["responded_by"] = responder_name
                track_id = event.get("track_id")
                event_timestamp = str(event.get("timestamp", ""))

                if action == "false_alarm":
                    event["status"] = "false_alarm"
                    status_line = (
                        f"Đã đánh dấu: BÁO GIẢ / AN TOÀN bởi {responder_name} lúc {now_short}"
                    )
                else:
                    event["status"] = "confirmed"
                    status_line = (
                        f"Đã xác nhận: KHẨN CẤP bởi {responder_name} lúc {now_short}"
                    )
                self._save_events_locked()

        if not status_line:
            status_line = (
                f"Đã đánh dấu: BÁO GIẢ / AN TOÀN bởi {responder_name} lúc {now_short}"
                if action == "false_alarm"
                else f"Đã xác nhận: KHẨN CẤP bởi {responder_name} lúc {now_short}"
            )

        message = cq.get("message") or {}
        chat_id = (message.get("chat") or {}).get("id")
        message_id = message.get("message_id")
        orig_caption = str(message.get("caption", ""))

        if chat_id is not None and message_id is not None:
            new_caption = f"{orig_caption}\n\n{status_line}".strip()
            self._edit_message_caption(chat_id, int(message_id), new_caption)

        if action == "confirm_emergency":
            urgent_msg = (
                f"[KHẨN CẤP ĐÃ XÁC NHẬN] Người bị ngã ID #{track_id} "
                f"(xảy ra lúc {event_timestamp}). Vui lòng kiểm tra và hỗ trợ ngay!"
            )
            self._post_message(urgent_msg)

    def _poll_loop(self) -> None:
        offset = 0
        url = f"https://api.telegram.org/bot{self.token}/getUpdates"
        allowed = json.dumps(["callback_query"])

        while not self._stop_event.is_set():
            try:
                resp = requests.get(
                    url,
                    params={
                        "offset": offset,
                        "timeout": 20,
                        "allowed_updates": allowed,
                    },
                    timeout=25,
                )
                if not resp.ok:
                    self._stop_event.wait(3.0)
                    continue
                payload = resp.json()
                for update in payload.get("result", []):
                    update_id = update.get("update_id")
                    if isinstance(update_id, int):
                        offset = max(offset, update_id + 1)
                    if "callback_query" in update:
                        self._handle_callback_query(update["callback_query"])
            except (requests.RequestException, ValueError):
                self._stop_event.wait(3.0)

    def send_fall_photos(
        self,
        annotated_frame: np.ndarray,
        bbox: Tuple[float, float, float, float],
        track_id: int,
        immobility_seconds: float,
        event_time: datetime,
    ) -> Tuple[Path, Path]:
        ts_slug = event_time.strftime("%Y%m%d_%H%M%S")
        event_id = f"evt_{ts_slug}_id{track_id}"
        event_time_str = event_time.strftime("%Y-%m-%d %H:%M:%S")

        full_img = _stamp_timestamp(annotated_frame, event_time)
        crop_img = _stamp_timestamp(_crop_with_margin(annotated_frame, bbox), event_time)

        full_path = self.alerts_dir / f"fall_id{track_id}_{ts_slug}.jpg"
        crop_path = self.alerts_dir / f"fall_id{track_id}_{ts_slug}_crop.jpg"

        with self._file_lock:
            cv2.imwrite(str(full_path), full_img)
            cv2.imwrite(str(crop_path), crop_img)

        with self._event_lock:
            self._events[event_id] = {
                "event_id": event_id,
                "track_id": track_id,
                "timestamp": event_time_str,
                "status": "pending",
                "responded_at": None,
                "responded_by": None,
            }
            self._save_events_locked()

            if self.is_configured and not self._stop_event.is_set():
                timer = threading.Timer(
                    self.escalation_seconds,
                    self._on_escalation_timeout,
                    args=(event_id,),
                )
                timer.daemon = True
                timer.start()
                self._timers[event_id] = timer

        full_caption = (
            f"CANH BAO TE NGA - ID #{track_id}\n"
            f"Ma su kien: {event_id}\n"
            f"Thoi gian: {event_time_str}\n"
            f"Nam bat dong: {immobility_seconds:.1f} giay"
        )
        reply_markup = {
            "inline_keyboard": [
                [
                    {"text": "Tôi ổn / Báo giả", "callback_data": f"false_alarm:{event_id}"},
                    {"text": "Xác nhận khẩn cấp", "callback_data": f"confirm_emergency:{event_id}"},
                ]
            ]
        }
        crop_caption = f"Anh can canh nguoi nga - ID #{track_id}"

        def _worker() -> None:
            self._post_photo(full_path, full_caption, reply_markup=reply_markup)
            self._post_photo(crop_path, crop_caption)

        threading.Thread(target=_worker, daemon=True).start()
        return full_path, crop_path

    def _encode_video(
        self,
        frames: List[np.ndarray],
        output_path: Path,
        fps: int,
    ) -> bool:
        if not frames:
            return False

        h, w = frames[0].shape[:2]
        target_w = w - (w % 2)
        target_h = h - (h % 2)
        if target_w <= 0 or target_h <= 0:
            return False

        writer = None
        for codec in ("avc1", "mp4v"):
            fourcc = cv2.VideoWriter_fourcc(*codec)
            candidate = cv2.VideoWriter(str(output_path), fourcc, float(fps), (target_w, target_h))
            if candidate.isOpened():
                writer = candidate
                break
            candidate.release()

        if writer is None:
            print(f"[Video] Khong the mo VideoWriter cho {output_path.name}")
            return False

        try:
            for frame in frames:
                if frame.shape[1] != target_w or frame.shape[0] != target_h:
                    frame = cv2.resize(frame, (target_w, target_h))
                writer.write(frame)
        finally:
            writer.release()

        return output_path.exists() and output_path.stat().st_size > 0

    def send_fall_video(
        self,
        frames: List[np.ndarray],
        track_id: int,
        event_time: datetime,
        fps: int,
    ) -> Path:
        ts_slug = event_time.strftime("%Y%m%d_%H%M%S")
        video_path = self.alerts_dir / f"fall_id{track_id}_{ts_slug}.mp4"
        duration_sec = len(frames) / max(1, fps)

        def _worker() -> None:
            ok = self._encode_video(frames, video_path, fps)
            if not ok:
                return
            caption = (
                f"VIDEO TE NGA - ID #{track_id}\n"
                f"Thoi gian: {event_time.strftime('%Y-%m-%d %H:%M:%S')}\n"
                f"Thoi luong clip: {duration_sec:.1f} giay"
            )
            self._post_video(video_path, caption)

        threading.Thread(target=_worker, daemon=True).start()
        return video_path

    def send_test_alert(self, frame: Optional[np.ndarray] = None) -> None:
        now = datetime.now()
        if frame is not None:
            test_img = _stamp_timestamp(frame, now)
            test_path = self.alerts_dir / f"test_{now.strftime('%Y%m%d_%H%M%S')}.jpg"
            with self._file_lock:
                cv2.imwrite(str(test_path), test_img)
            caption = f"[WarningFall] Anh kiem tra ket noi Telegram luc {now.strftime('%Y-%m-%d %H:%M:%S')}."
            threading.Thread(
                target=self._post_photo,
                args=(test_path, caption),
                daemon=True,
            ).start()
        else:
            text = f"[WarningFall] Tin nhan kiem tra ket noi Telegram luc {now.strftime('%Y-%m-%d %H:%M:%S')}."
            threading.Thread(
                target=self._post_message,
                args=(text,),
                daemon=True,
            ).start()
