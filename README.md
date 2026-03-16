# 🛡️ Surveillance Intelligence

Hệ thống giám sát camera AI — tự động phát hiện sự kiện bất thường (đánh nhau, cháy nổ, xâm nhập...) từ luồng RTSP và hỏi đáp bằng ngôn ngữ tự nhiên.

## ✨ Tính năng chính

-  **Phát hiện sự kiện real-time** — đánh nhau, cháy, xâm nhập, hành vi khả nghi
-  **AI Vision + Reasoning** — Gemini VLM mô tả frame, LLM phân tích tìm sự kiện
-  **Hỗ trợ Local Model** — Florence-2, Moondream2, Qwen2-VL, MiniCPM-V, PaliGemma (tự động tải)
-  **Start/Stop linh hoạt** — điều khiển pipeline từ giao diện web
-  **Tự động cắt clip** — MP4 H.264 tương thích browser
-  **Web dashboard** — dark mode, SSE push real-time, thông báo âm thanh
-  **Hỏi đáp tự nhiên** — "Hôm nay có cháy không?" → AI truy vấn DB trả lời
-  **Đổi camera trực tiếp** — nhập RTSP URL trên web, không cần restart

## 🚀 Cài đặt (3 bước)

### Bước 1: Clone và cài dependencies

```bash
git clone https://github.com/VuCongHuy/VideoQA.git
cd VideoQA
pip install -r requirements.txt
```

### Bước 2 (tùy chọn): Cấu hình

**Dùng Gemini API:**
Tạo file `.env` chứa API key:
```env
GEMINI_API_KEY=your-api-key-here
```
> 💡 Lấy API key **miễn phí** tại [Google AI Studio](https://aistudio.google.com/apikey)

**Dùng Local Model:**
Cài thêm PyTorch + Transformers:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install transformers accelerate sentencepiece protobuf
# Nếu dùng Qwen2-VL:
pip install qwen-vl-utils
```

### Bước 3: Chạy

```bash
# Windows PowerShell
$env:PYTHONUTF8="1"; python -m uvicorn app:app --host 0.0.0.0 --port 8000

# Linux/Mac
python -m uvicorn app:app --host 0.0.0.0 --port 8000
```

Mở trình duyệt: **http://localhost:8000** → Chọn mode (API/Local) → Bấm **Start** 🎉

## 🏗️ Kiến trúc

```
Camera RTSP → Motion Filter → VLM Caption → Memory Buffer → LLM Detect → SQLite + Clip → Web UI (SSE)
```

### Provider Pattern (SOLID)

```
VLMProvider (ABC)           LLMProvider (ABC)
    ├── GeminiVLM               ├── GeminiLLM
    └── LocalProvider ──────────┘
         (Florence-2, Moondream2, Qwen2-VL, MiniCPM-V, PaliGemma)
```

## 📁 Cấu trúc file

| File/Folder | Chức năng |
|---|---|
| `providers/base.py` | Abstract interfaces (VLMProvider, LLMProvider) |
| `providers/gemini_provider.py` | Gemini API implementation |
| `providers/local_provider.py` | Local model loaders (5 models) |
| `providers/model_manager.py` | Download, cache, GPU detection |
| `config.py` | Settings + prompts |
| `database.py` | SQLite operations |
| `captioner.py` | VLM caption + memory buffer |
| `detector.py` | LLM event detection + keyword fallback + clip |
| `pipeline.py` | RTSP → state machine orchestration |
| `app.py` | FastAPI web server + pipeline control |
| `templates/index.html` | Dashboard UI |

## 🔧 Chế độ hoạt động

### ☁️ Gemini API Mode
- Dùng API key từ Google AI Studio
- Captioning + Event Detection + Query đều qua Gemini
- Nhẹ, không cần GPU

### 💻 Local Model Mode
- Tải model về máy, chạy offline
- Models hỗ trợ:

| Model | Kích thước | VRAM | Hỗ trợ hỏi đáp SQL |
|---|---|---|---|
| Florence-2 | 0.23B | ~1GB | ❌ |
| Moondream2 | 1.8B | ~4GB | ❌ |
| Qwen2-VL 2B | 2B | ~5GB | ✅ |
| MiniCPM-V 2.6 (Int4) | 2.6B | ~4GB | ✅ |
| PaliGemma 3B | 3B | ~6GB | ❌ |

> Models không hỗ trợ text-only sẽ dùng keyword detection cho event detection.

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
- Gemini API key (miễn phí) HOẶC GPU NVIDIA + PyTorch
- Nguồn RTSP (camera thật hoặc giả lập)

## 📝 License

MIT
