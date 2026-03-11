"""
config.py — Tất cả settings và shared dependencies.
"""
import os
import sys
from pathlib import Path

# Tự động load .env (không cần cài thêm gì)
_env_file = Path(__file__).parent / ".env"
if _env_file.exists():
    for line in _env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

from google import genai

# === Paths ===
BASE_DIR = Path(__file__).parent
DB_PATH = BASE_DIR / "surveillance.db"
CLIPS_DIR = BASE_DIR / "clips"
FRAMES_DIR = BASE_DIR / "frames"

CLIPS_DIR.mkdir(exist_ok=True)
FRAMES_DIR.mkdir(exist_ok=True)

# === Gemini API ===
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = "gemini-2.5-flash-lite"
if not GEMINI_API_KEY:
    print("[CONFIG] ⚠️  GEMINI_API_KEY chưa set! Dùng: $env:GEMINI_API_KEY='your-key'")
gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

# === RTSP ===
RTSP_URL = os.environ.get("RTSP_URL", "rtsp://127.0.0.1:8554/cam0")
CAMERA_ID = os.environ.get("CAMERA_ID", "cam0")

# === Event dedup (fix spam) ===
EVENT_DEDUP_SECONDS = 60  # Không lặp lại cùng event_type trong N giây


# === Startup Validation ===

def validate_api_key() -> bool:
    """Kiểm tra API key có hoạt động không."""
    if not GEMINI_API_KEY or GEMINI_API_KEY.strip() == "":
        print("[CONFIG] ❌ GEMINI_API_KEY chưa được set!")
        print("         Set bằng: $env:GEMINI_API_KEY='your-key'")
        return False
    try:
        resp = gemini_client.models.generate_content(
            model=GEMINI_MODEL, contents=["test"]
        )
        _ = resp.text
        print(f"[CONFIG] ✅ API Key OK — Model: {GEMINI_MODEL}")
        return True
    except Exception as e:
        err = str(e)
        if "API_KEY_INVALID" in err or "401" in err:
            print(f"[CONFIG] ❌ API Key KHÔNG HỢP LỆ!")
        elif "404" in err or "not found" in err.lower():
            print(f"[CONFIG] ❌ Model '{GEMINI_MODEL}' không tồn tại!")
        elif "429" in err or "quota" in err.lower():
            print(f"[CONFIG] ⚠️  API Key đúng nhưng HẾT QUOTA!")
        else:
            print(f"[CONFIG] ❌ Lỗi API: {err[:100]}")
        return False


def validate_rtsp() -> bool:
    """Kiểm tra RTSP stream có kết nối được không."""
    import cv2
    print(f"[CONFIG] Đang kiểm tra RTSP: {RTSP_URL} ...")
    cap = cv2.VideoCapture(RTSP_URL)
    cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000)
    if cap.isOpened():
        ret, _ = cap.read()
        cap.release()
        if ret:
            print(f"[CONFIG] ✅ RTSP OK — {RTSP_URL}")
            return True
    cap.release()
    print(f"[CONFIG] ❌ Không kết nối được RTSP: {RTSP_URL}")
    print(f"         Kiểm tra:")
    print(f"         1. Docker MediaMTX đã chạy chưa? (docker compose up -d)")
    print(f"         2. URL đúng chưa? (hiện tại: {RTSP_URL})")
    print(f"         3. Thử mở bằng VLC: {RTSP_URL}")
    return False


def validate_all() -> bool:
    """Chạy tất cả checks. Trả về True nếu OK hết."""
    print("\n" + "=" * 50)
    print(" STARTUP CHECKS")
    print("=" * 50)
    api_ok = validate_api_key()
    rtsp_ok = validate_rtsp()
    print("=" * 50)
    if api_ok and rtsp_ok:
        print(" ✅ Tất cả OK — Sẵn sàng giám sát!")
    else:
        if not api_ok:
            print(" ❌ API Key có vấn đề — Pipeline sẽ không caption/detect được.")
        if not rtsp_ok:
            print(" ❌ RTSP chưa sẵn sàng — Pipeline sẽ chờ đến khi có stream.")
    print("=" * 50 + "\n")
    return api_ok and rtsp_ok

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

