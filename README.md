# 🛡️ Surveillance Intelligence

Hệ thống giám sát camera an ninh thông minh tích hợp AI (Vision-Language Models & Large Language Models). 
Hệ thống kết nối trực tiếp với luồng RTSP của camera, tự động phát hiện các sự kiện bất thường (đánh nhau, cháy, ngã, xâm nhập...) và hỗ trợ truy vấn, hỏi đáp video bằng ngôn ngữ tự nhiên.

![Surveillance Intelligence Dashboard](assets/screenshot.png)

## ✨ Tính năng chính

- **📹 Giám sát RTSP Trực Tiếp (Real-time Streaming):** Xem luồng camera trực tiếp ngay trên Dashboard với độ trễ cực thấp (Zero Latency) qua giao thức MJPEG.
- **🚨 Phát hiện sự kiện tự động:** Phân tích khung hình từ camera để nhận diện các sự kiện bất thường (Fighting, Fire, Fall, Intrusion, Suspicious) sử dụng trí tuệ nhân tạo (VLM).
- **🧠 Hỗ trợ Đa Mô Hình (Multi-Model):** Hỗ trợ API Cloud (Google Gemini 2.5) hoặc chạy hoàn toàn nội bộ/Offline bằng các mô hình Local VLM nhẹ nhàng (Florence-2, Moondream2, Qwen2-VL, MiniCPM-V).
- **💾 Lưu trữ Sự kiện & Video:** Tự động cắt các đoạn clip chứa sự kiện bất thường và lưu trữ log vào cơ sở dữ liệu SQLite để xem lại.
- **💬 VQA Hỏi Đáp Tự Nhiên (NL to SQL):** Cho phép người dùng gõ câu hỏi tìm kiếm sự kiện bằng tiếng Việt (VD: *"Có sự kiện cháy nào hôm qua không?"*), AI sẽ tự động tra cứu database và trả lời trích xuất thông tin.

## ⚙️ Cấu trúc dự án

- `app.py`: Máy chủ FastAPI xử lý stream mạng, API và Web Socket.
- `pipeline.py`: Lõi xử lý luồng Video, phân tích Background/Chuyển động và điều phối Workers.
- `database.py`: Quản lý SQLite Database để lưu sự kiện và thực thi truy vấn.
- `providers/`: Chứa các bộ xử lý Model cho cả Cloud (Gemini) và Local HuggingFace.
- `templates/index.html`: Giao diện Dashboard (UI).
- `config.py`: Các thiết lập mặc định và biến môi trường.

## 🚀 Hướng dẫn Cài đặt & Chạy ứng dụng

### 1. Yêu cầu hệ thống
- Python 3.10 trở lên.
- FFmpeg (cần để mở stream RTSP cho OpenCV).

### 2. Cài đặt thư viện

Mở terminal tại thư mục dự án và chạy:
```bash
# Tạo môi trường ảo (khuyến nghị)
python -m venv venv
venv\Scripts\activate   # Trên Windows

# Cài đặt thư viện cần thiết
pip install -r requirements.txt
```

### 3. Cấu hình môi trường (`.env`)
Tạo (hoặc chỉnh sửa) file `.env` ở thư mục gốc để cấu hình tham số:
```env
# Nếu sử dụng API của Google Gemini
GEMINI_API_KEY=YOUR_GEMINI_API_KEY_HERE

# URL nguồn Camera
RTSP_URL=rtsp://127.0.0.1:8554/cam0

# Camera ID (Định danh)
CAMERA_ID=cam0
```
> *Lưu ý:* Nếu không dung API, bạn có thể thiết lập mô hình chạy Local (Florence-2, Moondream...) ngay trên giao diện Web.

### 4. Khởi động hệ thống

Bật server FastAPI thông qua Uvicorn:
```powershell
$env:PYTHONUTF8="1"
python -m uvicorn app:app --host 0.0.0.0 --port 8000
```

### 5. Sử dụng
- Mở trình duyệt và truy cập: [http://localhost:8000](http://localhost:8000)
- Điền đường dẫn RTSP và chọn Mô hình chạy (API hoặc Local).
- Bấm **Start Pipeline** để bắt đầu giám sát và nhận bản tin trực tiếp.
