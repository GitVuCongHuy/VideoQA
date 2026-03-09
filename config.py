"""
config.py — Tất cả settings và shared dependencies.
"""
import os
from pathlib import Path
from google import genai

# === Paths ===
BASE_DIR = Path(__file__).parent
DB_PATH = BASE_DIR / "surveillance.db"
CLIPS_DIR = BASE_DIR / "clips"
FRAMES_DIR = BASE_DIR / "frames"

CLIPS_DIR.mkdir(exist_ok=True)
FRAMES_DIR.mkdir(exist_ok=True)

# === Gemini API ===
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "AIzaSyB5GxsuRR3TtkV2hHIo9dumVzIykeAyqkU")
GEMINI_MODEL = "gemini-2.5-flash-lite"
gemini_client = genai.Client(api_key=GEMINI_API_KEY)

# === RTSP ===
RTSP_URL = os.environ.get("RTSP_URL", "rtsp://127.0.0.1:8554/cam2")
CAMERA_ID = "cam2"

# === Pipeline tuning ===
TARGET_FPS = 1            # Frame/giây gửi VLM
MOTION_THRESHOLD = 5.0    # % pixel thay đổi để coi là "có motion"
MEMORY_TTL = 30           # Giây giữ caption trong memory
EVENT_CHECK_INTERVAL = 5  # Giây giữa mỗi lần gọi LLM detect event
MIN_CAPTIONS = 3          # Số caption tối thiểu trước khi gọi LLM
IDLE_TIMEOUT = 10         # Giây không motion → IDLE
COOLDOWN_SECONDS = 15     # Giây cooldown sau ALERT

# === Prompts (sửa tại đây) ===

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

