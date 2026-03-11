# 🛡️ Surveillance Intelligence

Hệ thống giám sát camera AI — tự động phát hiện sự kiện bất thường (đánh nhau, cháy nổ, xâm nhập...) từ luồng RTSP và hỏi đáp bằng ngôn ngữ tự nhiên.

## ✨ Tính năng chính

- 🎯 **Phát hiện sự kiện real-time** — đánh nhau, cháy, xâm nhập, hành vi khả nghi
- 🤖 **AI Vision + Reasoning** — Gemini VLM mô tả frame, LLM phân tích tìm sự kiện
- 🎬 **Tự động cắt clip** — MP4 H.264 tương thích browser
- 🌐 **Web dashboard** — dark mode, SSE push real-time, thông báo âm thanh
- 💬 **Hỏi đáp tự nhiên** — "Hôm nay có cháy không?" → AI truy vấn DB trả lời
- 📡 **Đổi camera trực tiếp** — nhập RTSP URL trên web, không cần restart

## 🚀 Cài đặt (3 bước)

### Bước 1: Clone và cài dependencies

```bash
git clone https://github.com/VuCongHuy/VideoQA.git
cd VideoQA
pip install -r requirements.txt
```

### Bước 2: Tạo file `.env` chứa API key

Tạo file `.env` trong thư mục gốc project:

```env
GEMINI_API_KEY=your-api-key-here
```

> 💡 Lấy API key **miễn phí** tại [Google AI Studio](https://aistudio.google.com/apikey)

### Bước 3: Chạy

```bash
# Windows PowerShell
$env:PYTHONUTF8="1"; python -m uvicorn app:app --host 0.0.0.0 --port 8000

# Linux/Mac
python -m uvicorn app:app --host 0.0.0.0 --port 8000
```

Mở trình duyệt: **http://localhost:8000** 🎉

## 📹 Chưa có camera? Dùng RTSP giả lập

Nếu chưa có camera thật, dùng Docker + [MediaMTX](https://github.com/bluenviron/mediamtx):

```bash
docker compose up -d
# Stream sẽ có tại: rtsp://127.0.0.1:8554/cam0
```

Hoặc nhập RTSP URL trực tiếp trên giao diện web (mục **📡 Luồng RTSP**).

## 🏗️ Kiến trúc

```
Camera RTSP → Motion Filter → VLM Caption → Memory Buffer → LLM Detect → SQLite + Clip → Web UI (SSE)
```

## 📁 Cấu trúc file

| File | Chức năng |
|---|---|
| `config.py` | Settings + prompts (sửa tại đây) |
| `database.py` | SQLite operations |
| `captioner.py` | VLM caption + memory buffer |
| `detector.py` | LLM event detection + video clip |
| `pipeline.py` | RTSP → state machine orchestration |
| `app.py` | FastAPI web server |
| `templates/index.html` | Dashboard UI |
| `.env` | API key (tạo thủ công, không push lên git) |

## 🔧 Tùy chỉnh

Mở `config.py` để thay đổi:

| Setting | Mô tả | Mặc định |
|---|---|---|
| `GEMINI_MODEL` | Model Gemini | `gemini-2.5-flash-lite` |
| `RTSP_URL` | URL camera RTSP | `rtsp://127.0.0.1:8554/cam0` |
| `TARGET_FPS` | Frame/giây gửi VLM | `1` |
| `MOTION_THRESHOLD` | % pixel motion kích hoạt | `5.0` |
| `EVENT_DEDUP_SECONDS` | Chống spam cùng loại event | `60` |
| `CAPTION_PROMPT` | Prompt VLM mô tả frame | Xem file |
| `DETECT_PROMPT` | Prompt LLM detect event | Xem file |

## 📋 Yêu cầu

- Python 3.10+
- Gemini API key (miễn phí)
- Nguồn RTSP (camera thật hoặc giả lập)

## 📝 License

MIT
