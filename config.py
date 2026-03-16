"""
config.py — Settings, prompts, và paths.
Không tạo gemini_client ở đây nữa — dùng providers/ thay thế.
"""
import os
from pathlib import Path

# Tự động load .env
_env_file = Path(__file__).parent / ".env"
if _env_file.exists():
    for line in _env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

# === Paths ===
BASE_DIR = Path(__file__).parent
DB_PATH = BASE_DIR / "surveillance.db"
CLIPS_DIR = BASE_DIR / "clips"
FRAMES_DIR = BASE_DIR / "frames"

CLIPS_DIR.mkdir(exist_ok=True)
FRAMES_DIR.mkdir(exist_ok=True)

# === Gemini API (default, có thể override từ UI) ===
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = "gemini-2.5-flash"

# === RTSP ===
RTSP_URL = os.environ.get("RTSP_URL", "rtsp://127.0.0.1:8554/cam0")
CAMERA_ID = os.environ.get("CAMERA_ID", "cam0")

# === Event dedup (fix spam) ===
EVENT_DEDUP_SECONDS = 60

# === Pipeline tuning ===
TARGET_FPS = 1
MOTION_THRESHOLD = 5.0
MEMORY_TTL = 30
EVENT_CHECK_INTERVAL = 5
MIN_CAPTIONS = 3
IDLE_TIMEOUT = 10
COOLDOWN_SECONDS = 15

# === Prompts ===
CAPTION_PROMPT = (
    "Bạn là trợ lý camera an ninh. "
    "Mô tả ngắn gọn (1-2 câu) những gì bạn thấy: người, hành động, vật thể. "
    "Chỉ mô tả, không suy đoán."
)

DETECT_PROMPT = """Dưới đây là mô tả liên tiếp từ camera an ninh ({camera_id}):

{captions}

Trích xuất SỰ KIỆN QUAN TRỌNG (nếu có):
- Đánh nhau/xô xát, cháy/khói,  xâm nhập, hành vi khả nghi.

QUY TẮC:
- Chỉ báo khi CHẮC CHẮN thấy trong mô tả. Không suy đoán.
- confidence 0.0-1.0, chỉ >= 0.7 mới đáng báo.
- Không có gì → events rỗng.

JSON: {{"events": [{{"type": "fighting|fire|fall|intrusion|suspicious|other", "confidence": 0.0-1.0, "description": "...", "start_time": "HH:MM:SS", "end_time": "HH:MM:SS"}}]}}"""

QUERY_SQL_PROMPT = """Database SQLite, bảng events:
(id, camera_id, event_type, description, confidence, start_time, end_time, clip_path, created_at)
event_type: fighting|fire|fall|intrusion|suspicious|other

Câu hỏi: "{question}"
Sinh 1 câu SQL SELECT. JSON: {{"sql": "...", "explanation": "..."}}"""

QUERY_SUMMARY_PROMPT = """Câu hỏi: "{question}"
Kết quả DB: {results}
Tóm tắt tự nhiên:"""
