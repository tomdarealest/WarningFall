# WarningFall — Hệ thống Phát hiện Té ngã & Nằm bất động Thời gian thực

**WarningFall** là hệ thống thị giác máy tính thời gian thực giúp phát hiện sớm sự cố té ngã và trạng thái nằm bất động (hỗ trợ cảnh báo sớm nguy cơ đột quỵ hoặc tai nạn sinh hoạt cho người cao tuổi, người ở một mình). Hệ thống sử dụng mô hình **YOLOv8n-pose** kết hợp **ByteTrack**, ghi lại video clip trước/sau sự cố bằng **Ring Buffer**, gửi cảnh báo tức thì qua **Telegram Bot** và hỗ trợ xác nhận **Báo giả / Khẩn cấp** trực tiếp qua **Inline Keyboard**.

---

## Tính năng chính

- **Nhận diện tư thế & tối ưu phần cứng**: Sử dụng `yolov8n-pose.pt` (17 keypoints COCO), tự động ưu tiên GPU **CUDA** nếu có và fallback về **CPU**.
- **Theo dõi đa đối tượng (Multi-person Tracking)**: Dùng `model.track(..., persist=True, tracker="bytetrack.yaml")` để cấp `track_id` riêng cho từng người. Lịch sử tụt độ cao, bộ đếm bất động và cooldown cảnh báo được tách biệt theo từng `track_id`.
- **Logic phát hiện té ngã 3 điều kiện (giảm báo giả)**:
  1. *Tỷ lệ khung hình & góc thân người*: `width / height > 1.2` hoặc góc giữa trung điểm vai–hông so với phương ngang `<= 35°`.
  2. *Tốc độ tụt độ cao*: Theo dõi tọa độ Y của hông (fallback về mũi) trong cửa sổ `0.8s` gần nhất để phát hiện cú rơi đột ngột theo phương thẳng đứng.
  3. *Nằm bất động liên tục*: Sau khi rơi vào trạng thái nghi ngờ (`SUSPECTED`), theo dõi độ dịch chuyển keypoints; chỉ xác nhận (`CONFIRMED`) khi người đó ít chuyển động liên tục đủ `FALL_CONFIRM_SECONDS`.
- **Ring Buffer quay clip 8–10 giây**: Dùng `collections.deque` lưu đệm khung hình đã resize (`video_max_width=960`) ở nhịp `VIDEO_FPS`. Khi xác nhận ngã, hệ thống ghép đoạn trước khi ngã (`PRE_FALL_SECONDS`) và tiếp tục thu thập đoạn sau khi ngã (`POST_FALL_SECONDS`) thành file `.mp4` (ưu tiên codec `avc1`, fallback `mp4v`).
- **Cảnh báo Telegram bất đồng bộ (Multi-threading)**:
  - Gửi ngay **ảnh toàn cảnh** (đánh dấu đỏ người ngã) và **ảnh crop cận cảnh** qua `sendPhoto` mà không làm drop FPS camera.
  - Gửi tiếp **video clip `.mp4`** qua `sendVideo` (`supports_streaming=True`) ngay sau khi mã hóa xong ở luồng nền.
- **Vòng lặp xác nhận báo giả (False Alarm Loop) & Escalation**:
  - Ảnh cảnh báo đính kèm **Inline Keyboard** gồm 2 nút: `[Tôi ổn / Báo giả]` và `[Xác nhận khẩn cấp]`.
  - Luồng nền long polling (`getUpdates`, `timeout=20`) lắng nghe phản hồi, tắt vòng xoay tải bằng `answerCallbackQuery`, gỡ nút và cập nhật caption bằng `editMessageCaption`.
  - Cơ chế **Escalation**: Nếu sau `ESCALATION_SECONDS` chưa có phản hồi (`status == "pending"`), hệ thống tự động gửi tin nhắn nhắc lại khẩn cấp.
- **Lưu log sự kiện**: Mọi sự kiện (`pending`, `false_alarm`, `confirmed`, `escalated`) được ghi an toàn với `threading.Lock` vào `alerts/events.json`.
- **Hỗ trợ nguồn camera linh hoạt & tự động reconnect**: Hỗ trợ webcam USB / Iriun Webcam (chỉ số `0`, `1`, ...) hoặc IP Camera (`rtsp://...`, `http://...`) và tự kết nối lại khi mất tín hiệu.

---

## Kiến trúc & Luồng dữ liệu

```mermaid
flowchart LR
    CAM["Camera Stream<br/>(USB / Iriun / RTSP)"] --> MAIN["main.py<br/>Video Loop & Ring Buffer"]
    MAIN --> DET["detector.py<br/>YOLOv8n-pose + ByteTrack"]
    DET -->|"Bình thường / Nghi ngờ"| HUD["OpenCV Debug HUD"]
    DET -->|"Xác nhận ngã + track_id"| NOTIF["notifier.py<br/>Multi-threading"]
    MAIN -->|"Pre + Post Fall Frames"| NOTIF
    NOTIF -->|"sendPhoto - Toàn cảnh, Crop, Inline Keyboard"| TG["Telegram Bot API"]
    NOTIF -->|"sendVideo - Clip .mp4"| TG
    NOTIF -->|"Ghi log an toàn"| LOG["alerts/events.json"]
    NOTIF -->|"Timer hết hạn"| ESC["Escalation Alert"]
    TG -->|"Long Polling getUpdates"| NOTIF
```


---

## Cấu trúc thư mục

```text
WarningFall/
├── alerts/             # Ảnh snapshot, video clip .mp4 và events.json (không đẩy lên Git)
├── config.py           # Đọc biến môi trường từ .env và cấu hình hệ thống
├── detector.py         # Pose estimation, ByteTrack và logic 3 điều kiện phát hiện té ngã
├── main.py             # Vòng lặp camera, Ring Buffer, OpenCV HUD và phím tắt
├── notifier.py         # Gửi ảnh/video, Inline Keyboard polling, Escalation và event log
├── requirements.txt    # Danh sách thư viện Python
├── .env.example        # File cấu hình môi trường mẫu
├── .gitignore          # Loại trừ .env, venv/, alerts/, model weights (*.pt)
└── README.md           # Tài liệu hướng dẫn
```

---

## Hướng dẫn cài đặt và chạy trên Windows

### 1. Tạo và kích hoạt môi trường ảo (`venv`)

Mở PowerShell tại thư mục dự án:

```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
```

> Nếu PowerShell báo lỗi chặn chạy script, cấp quyền cho người dùng hiện tại rồi kích hoạt lại:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

### 2. Cài đặt thư viện

```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

*(Tùy chọn tăng tốc GPU: nếu máy có GPU NVIDIA, hãy cài PyTorch bản hỗ trợ **CUDA** tại [pytorch.org](https://pytorch.org/get-started/locally/) để model chạy trên GPU thay vì CPU.)*

### 3. Lấy Telegram Bot Token & Chat ID

1. Mở Telegram, tìm `@BotFather`, gửi lệnh `/newbot` và làm theo hướng dẫn để nhận `TELEGRAM_BOT_TOKEN`.
2. Tìm `@userinfobot` (hoặc gửi tin nhắn cho bot mới tạo rồi truy cập `https://api.telegram.org/bot<TOKEN>/getUpdates`) để lấy `TELEGRAM_CHAT_ID`.
3. Mở chat với bot vừa tạo và nhấn **Start** để bot có thể gửi tin nhắn cho bạn.

### 4. Kết nối Camera

- **Webcam USB / Iriun Webcam / DJI Osmo Action 4 (Webcam mode)**: Dùng chỉ số số nguyên (`CAMERA_SOURCE=0`, hoặc `1`, `2` nếu máy có nhiều camera). Với **Iriun Webcam**, cài app trên điện thoại và Iriun PC Client trên Windows, sau đó chọn chỉ số camera tương ứng.
- **IP Camera (RTSP / HTTP)**: Điền trực tiếp URL luồng video, ví dụ `CAMERA_SOURCE=rtsp://user:pass@192.168.1.100:554/stream1` hoặc `http://192.168.1.100:8080/video`.

### 5. Tạo file `.env` và chạy chương trình

```powershell
Copy-Item .env.example .env
```

Mở `.env`, điền `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `CAMERA_SOURCE` và các tham số mong muốn, sau đó chạy:

```powershell
python main.py
```

Lần đầu khởi chạy, `ultralytics` sẽ tự động tải trọng số `yolov8n-pose.pt`.

---

## Bảng biến cấu hình (`.env`)

| Biến | Mặc định | Mô tả |
| :--- | :--- | :--- |
| `TELEGRAM_BOT_TOKEN` | *(bắt buộc)* | Token của Telegram Bot lấy từ `@BotFather`. |
| `TELEGRAM_CHAT_ID` | *(bắt buộc)* | ID người dùng hoặc nhóm Telegram nhận cảnh báo. |
| `CAMERA_SOURCE` | `0` | Chỉ số webcam (`0`, `1`...) hoặc URL luồng `rtsp://` / `http://`. |
| `FALL_CONFIRM_SECONDS` | `4` | Số giây nằm bất động liên tục để xác nhận té ngã. |
| `ALERT_COOLDOWN_SECONDS` | `30` | Thời gian chờ giữa 2 lần cảnh báo liên tiếp cho cùng 1 `track_id`. |
| `PRE_FALL_SECONDS` | `4` | Số giây video lưu đệm trong Ring Buffer trước thời điểm xác nhận ngã. |
| `POST_FALL_SECONDS` | `5` | Số giây tiếp tục ghi hình sau thời điểm xác nhận ngã. |
| `VIDEO_FPS` | `15` | FPS mục tiêu khi lưu đệm và xuất clip `.mp4` (giới hạn `5`–`30`). |
| `SEND_VIDEO_ALERT` | `true` | Bật/tắt gửi kèm video clip `.mp4` sau khi gửi ảnh (`true`/`false`). |
| `ESCALATION_SECONDS` | `30` | Thời gian chờ phản hồi nút bấm trước khi gửi nhắc lại khẩn cấp. |
| `EVENT_LOG_FILE` | `alerts/events.json` | Đường dẫn file JSON lưu lịch sử sự kiện và phản hồi người dùng. |

---

## Phím tắt điều khiển (Cửa sổ OpenCV)

| Phím | Chức năng |
| :--- | :--- |
| `q` | Thoát chương trình, giải phóng camera và dừng gọn các luồng polling/timer. |
| `r` | Reset toàn bộ trạng thái theo dõi (`FallDetector`) và hủy các clip đang quay dở. |
| `t` | Gửi ngay 1 ảnh snapshot hiện tại (hoặc tin nhắn) qua Telegram để kiểm tra kết nối. |

---

## Hạn chế hiện tại & Hướng phát triển

- **Hạn chế hiện tại**:
  - Chạy trên CPU sẽ có FPS thấp hơn đáng kể so với GPU CUDA khi khung hình có nhiều người.
  - Góc đặt camera quá thấp (ngang tầm sàn) hoặc bị vật cản che khuất hông/vai có thể làm giảm độ chính xác ước lượng góc nghiêng và keypoints.
  - Khi người ngã bị che khuất hoàn toàn khỏi khung hình trong lúc bất động, ByteTrack có thể gán `track_id` mới khi xuất hiện lại.
- **Hướng phát triển**:
  - Xuất model sang định dạng **ONNX** hoặc **TensorRT** để tăng tốc suy luận trên CPU/Jetson/GPU.
  - Bổ sung giao diện web dashboard nhỏ đọc trực tiếp `alerts/events.json` để thống kê tỷ lệ báo giả và xem lại clip.
  - Hỗ trợ đa luồng nhiều camera (multi-camera) hoặc tích hợp còi báo động cục bộ / gọi API thoại khi trạng thái chuyển sang `escalated`.
