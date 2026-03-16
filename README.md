# Surveillance Intelligence

Hệ thống giám sát camera an ninh thông minh tích hợp AI (Vision-Language Models & Large Language Models). Kết nối trực tiếp với luồng RTSP, tự động phát hiện sự kiện bất thường và hỗ trợ truy vấn video bằng ngôn ngữ tự nhiên.

![Dashboard](assets/screenshot.png)

## Tính năng chính

- **Giám sát RTSP trực tiếp**: Xem luồng camera real-time trên Dashboard với độ trễ tối thiểu qua giao thức MJPEG.
- **Phát hiện sự kiện**: Phân tích khung hình từ camera để nhận diện các sự kiện bất thường (đánh nhau, cháy, ngã, xâm nhập) bằng AI (VLM).
- **Đa mô hình (Multi-Model)**: Hỗ trợ dùng API Cloud (Google Gemini 2.5) hoặc chạy hoàn toàn nội bộ/offline với các mô hình Local VLM (Florence-2, Moondream2, Qwen2-VL, MiniCPM-V).
- **Lưu trữ sự kiện**: Tự động cắt clip chứa sự kiện bất thường và lưu log vào SQLite.
- **Truy vấn bằng ngôn ngữ tự nhiên (VQA)**: Tìm kiếm sự kiện bằng tiếng Việt (VD: "Có sự kiện cháy nào hôm qua không?").

## Cài đặt và Chạy

**1. Yêu cầu**
- Python 3.10+
- FFmpeg (để đọc luồng RTSP)

**2. Cài đặt thư viện cơ bản**
```bash
pip install -r requirements.txt
```

*(Tùy chọn) Nếu bạn muốn chạy các mô hình AI trực tiếp trên máy (Local Models) thay vì dùng API của Gemini, bạn cần cài đặt thêm thư viện Deep Learning:*
```bash
# 1. Cài đặt PyTorch hỗ trợ GPU (CUDA 12.1)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 2. Cài đặt các thư viện bổ trợ cho AI
pip install transformers accelerate sentencepiece protobuf bitsandbytes>=0.46.1
```

**3. Cấu hình môi trường**
Tạo file `.env` ở thư mục gốc:
```env
GEMINI_API_KEY=your_gemini_api_key
RTSP_URL=rtsp://127.0.0.1:8554/cam0
CAMERA_ID=cam0
```

**4. Khởi động hệ thống**
```bash
python -m uvicorn app:app --host 0.0.0.0 --port 8000
```
Truy cập `http://localhost:8000` trên trình duyệt để bắt đầu sử dụng.
