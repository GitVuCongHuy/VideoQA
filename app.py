"""
app.py — FastAPI web server.
Routes: pipeline control, SSE stream, events API, query API, model API, web UI.
"""
import os
os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
os.environ["FFREPORT"] = ""

import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import json
import asyncio
import threading
import time
from datetime import datetime

import cv2
import numpy as np

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from config import (
    CLIPS_DIR, BASE_DIR, GEMINI_API_KEY, GEMINI_MODEL,
    QUERY_SQL_PROMPT, QUERY_SUMMARY_PROMPT, RTSP_URL, CAMERA_ID,
)
from database import get_events, query_sql, delete_event
from pipeline import SurveillancePipeline
from providers.base import VLMProvider, LLMProvider

app = FastAPI(title="Surveillance Intelligence")
app.mount("/clips", StaticFiles(directory=str(CLIPS_DIR)), name="clips")

# === App State ===
_sse_queues: list[asyncio.Queue] = []
_sse_lock = threading.Lock()
_pipeline: SurveillancePipeline = None
_vlm_provider: VLMProvider = None
_llm_provider: LLMProvider = None
_loop: asyncio.AbstractEventLoop = None
_download_thread: threading.Thread = None


def _push_sse(event_data: dict):
    """Push event thread-safe vào asyncio SSE queues."""
    with _sse_lock:
        for q in _sse_queues:
            if _loop and _loop.is_running():
                _loop.call_soon_threadsafe(q.put_nowait, event_data)


# === SSE Stream ===

@app.get("/api/events/stream")
async def sse_stream():
    queue = asyncio.Queue(maxsize=100)
    with _sse_lock:
        _sse_queues.append(queue)

    async def generate():
        try:
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=30)
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                except asyncio.TimeoutError:
                    yield ": heartbeat\n\n"
        finally:
            with _sse_lock:
                if queue in _sse_queues:
                    _sse_queues.remove(queue)

    return StreamingResponse(generate(), media_type="text/event-stream")


# === Pipeline Control ===

@app.post("/api/pipeline/start")
async def start_pipeline(request: Request):
    """Start pipeline với mode (api/local), model config, RTSP URL."""
    global _pipeline, _vlm_provider, _llm_provider, _download_thread

    body = await request.json()
    mode = body.get("mode", "api")
    rtsp_url = body.get("rtsp_url", "").strip() or RTSP_URL
    camera_id = rtsp_url.rstrip('/').split('/')[-1] or "cam0"

    # Stop pipeline cũ nếu đang chạy
    if _pipeline and _pipeline.running:
        _pipeline.stop()
        import time; time.sleep(1)

    if mode == "api":
        api_key = body.get("api_key", "").strip() or GEMINI_API_KEY
        model_name = body.get("model_name", GEMINI_MODEL)
        if not api_key:
            return JSONResponse(
                {"error": "API key không được trống. Nhập API key hoặc set trong .env"},
                status_code=400,
            )

        from providers.gemini_provider import GeminiVLM, GeminiLLM
        _vlm_provider = GeminiVLM(api_key, model_name)
        _llm_provider = GeminiLLM(api_key, model_name)

        # Validate API key
        if not _llm_provider.validate():
            return JSONResponse(
                {"error": "API key không hợp lệ hoặc model không tồn tại!"},
                status_code=400,
            )

        _start_pipeline_thread(rtsp_url, camera_id)
        return {"status": "started", "mode": "api", "model": model_name, "rtsp_url": rtsp_url}

    elif mode == "local":
        model_key = body.get("model_id", "")
        if not model_key:
            return JSONResponse({"error": "Chưa chọn model"}, status_code=400)

        from providers.model_manager import ModelManager, MODEL_REGISTRY
        if model_key not in MODEL_REGISTRY:
            return JSONResponse({"error": f"Model '{model_key}' không tồn tại"}, status_code=400)

        # Check dependencies
        deps = ModelManager.check_dependencies()
        missing = [k for k, v in deps.items() if not v]
        if missing:
            return JSONResponse(
                {"error": f"Thiếu dependencies: {', '.join(missing)}. Chạy: pip install {' '.join(missing)}"},
                status_code=400,
            )

        # Check if model is downloaded
        if not ModelManager.is_downloaded(model_key):
            # Start download in background, then auto-start pipeline
            _push_sse({"type": "system", "message": f"⏳ Đang tải {MODEL_REGISTRY[model_key]['name']}... (Hệ thống đang quét file nếu tải dở, vui lòng chờ vài phút không tắt trang)"})
            _download_thread = threading.Thread(
                target=_download_and_start,
                args=(model_key, rtsp_url, camera_id),
                daemon=True,
            )
            _download_thread.start()
            return {"status": "downloading", "model_id": model_key}

        # Model already downloaded → load and start
        _push_sse({"type": "system", "message": f"Đang load model {MODEL_REGISTRY[model_key]['name']}..."})
        threading.Thread(
            target=_load_and_start,
            args=(model_key, rtsp_url, camera_id),
            daemon=True,
        ).start()
        return {"status": "loading", "model_id": model_key}

    return JSONResponse({"error": f"Mode '{mode}' không hợp lệ"}, status_code=400)


def _download_and_start(model_key: str, rtsp_url: str, camera_id: str):
    """Background: download model → load → start pipeline."""
    from providers.model_manager import ModelManager

    def on_progress(pct, msg):
        _push_sse({"type": "download_progress", "percent": pct, "message": msg})

    try:
        ModelManager.download_model(model_key, on_progress)
        _push_sse({"type": "download_complete", "model_id": model_key})
        _load_and_start(model_key, rtsp_url, camera_id)
    except Exception as e:
        _push_sse({"type": "system", "message": f"❌ Lỗi tải model: {e}"})


def _load_and_start(model_key: str, rtsp_url: str, camera_id: str):
    """Background: load local model → start pipeline."""
    global _vlm_provider, _llm_provider

    try:
        from providers.local_provider import LocalProvider

        def on_progress(pct, msg):
            _push_sse({"type": "download_progress", "percent": pct, "message": msg})

        provider = LocalProvider(model_key)
        provider.load(progress_callback=on_progress)

        _vlm_provider = provider
        _llm_provider = provider

        _push_sse({"type": "system", "message": f"✅ {provider.get_name()} sẵn sàng!"})
        _start_pipeline_thread(rtsp_url, camera_id)
        _push_sse({"type": "pipeline_started"})
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"[App] Lỗi load model: {e}")
        _push_sse({"type": "system", "message": f"❌ Lỗi load model: {e}"})


def _start_pipeline_thread(rtsp_url: str, camera_id: str):
    """Tạo và start pipeline trong thread mới."""
    global _pipeline
    _pipeline = SurveillancePipeline(
        rtsp_url=rtsp_url,
        camera_id=camera_id,
        vlm_provider=_vlm_provider,
        llm_provider=_llm_provider,
        on_event=_push_sse,
    )
    threading.Thread(target=_pipeline.start, daemon=True).start()
    print(f"[App] Pipeline started → {rtsp_url}")


@app.post("/api/pipeline/stop")
async def stop_pipeline():
    """Stop pipeline."""
    global _pipeline, _vlm_provider, _llm_provider
    if _pipeline:
        _pipeline.stop()

        # Unload local model nếu có
        if hasattr(_vlm_provider, 'unload'):
            _vlm_provider.unload()

        _pipeline = None
        _vlm_provider = None
        _llm_provider = None
        return {"status": "stopped"}
    return {"status": "not_running"}


# === REST API ===

@app.get("/api/events")
async def list_events(limit: int = 50):
    events = get_events(limit)
    for e in events:
        if e.get("clip_path"):
            e["clip_url"] = f"/clips/{os.path.basename(e['clip_path'])}"
    return events


@app.delete("/api/events/{event_id}")
async def remove_event(event_id: int):
    ok = delete_event(event_id)
    if ok:
        return {"ok": True, "deleted": event_id}
    return JSONResponse({"ok": False, "error": "Event not found"}, status_code=404)


@app.post("/api/query")
async def ask(request: Request):
    """Hỏi tự do → LLM sinh SQL → query DB → trả lời."""
    body = await request.json()
    question = body.get("question", "").strip()
    if not question:
        return JSONResponse({"answer": "Vui lòng nhập câu hỏi."}, status_code=400)

    if not _llm_provider:
        return JSONResponse(
            {"answer": "Pipeline chưa chạy. Bấm Start trước khi hỏi đáp."},
            status_code=400,
        )

    sql_prompt = QUERY_SQL_PROMPT.format(question=question)

    try:
        # Step 1: Generate SQL
        sql_response = _llm_provider.generate(sql_prompt, json_mode=True)
        parsed = json.loads(sql_response)
        sql = parsed.get("sql", "")
        if not sql:
            return {"answer": "Không thể tạo truy vấn.", "sql": "", "results": []}

        # Step 2: Query DB
        results = query_sql(sql)

        # Step 3: Summarize
        if results and not any("error" in r for r in results):
            summary_prompt = QUERY_SUMMARY_PROMPT.format(
                question=question,
                results=json.dumps(results, ensure_ascii=False, default=str),
            )
            answer = _llm_provider.generate(summary_prompt)
        elif results and any("error" in r for r in results):
            answer = f"Lỗi: {results[0].get('error')}"
        else:
            answer = "Không tìm thấy sự kiện phù hợp."

        for r in results:
            if isinstance(r, dict) and r.get("clip_path"):
                r["clip_url"] = f"/clips/{os.path.basename(r['clip_path'])}"

        return {"answer": answer, "sql": sql, "results": results}
    except NotImplementedError:
        return JSONResponse(
            {"answer": "Model local hiện tại không hỗ trợ hỏi đáp SQL. Dùng model lớn hơn hoặc chế độ API."},
            status_code=400,
        )
    except Exception as e:
        return JSONResponse({"answer": f"Lỗi: {e}"}, status_code=500)


@app.get("/api/status")
async def status():
    """Trạng thái pipeline hiện tại."""
    result = {
        "state": "STOPPED",
        "memory_size": 0,
        "running": False,
        "rtsp_url": RTSP_URL,
        "mode": None,
        "model_name": None,
    }
    if _pipeline:
        result["state"] = _pipeline.state.value if _pipeline.running else "STOPPED"
        result["memory_size"] = len(_pipeline.memory)
        result["running"] = _pipeline.running
        result["rtsp_url"] = _pipeline.rtsp_url
    if _vlm_provider:
        result["model_name"] = _vlm_provider.get_name()
        result["mode"] = "local" if hasattr(_vlm_provider, 'unload') else "api"
    return result


# === Model API ===

@app.get("/api/models")
async def list_models():
    """Danh sách local models + trạng thái."""
    from providers.model_manager import ModelManager
    return {
        "models": ModelManager.list_models(),
        "gpu": ModelManager.get_gpu_info(),
        "dependencies": ModelManager.check_dependencies(),
    }


# === RTSP Change (while running) ===

@app.post("/api/rtsp")
async def change_rtsp(request: Request):
    """Thay đổi RTSP URL và restart pipeline (giữ nguyên providers)."""
    body = await request.json()
    new_url = body.get("url", "").strip()
    if not new_url:
        return JSONResponse({"error": "URL không được trống"}, status_code=400)

    global _pipeline
    if not _vlm_provider or not _llm_provider:
        return JSONResponse(
            {"error": "Pipeline chưa được start. Bấm Start trước."},
            status_code=400,
        )

    if _pipeline:
        _pipeline.stop()
        import time; time.sleep(1)

    camera_id = new_url.rstrip('/').split('/')[-1] or "cam0"
    _start_pipeline_thread(new_url, camera_id)
    return {"ok": True, "url": new_url, "camera_id": camera_id}


# === MJPEG Live Stream ===

def _mjpeg_generator(rtsp_url: str):
    """Generator: đọc frame từ RTSP → encode JPEG → yield multipart chunks."""
    from pipeline import _suppress_ffmpeg, _restore_stderr
    import cv2
    
    _suppress_ffmpeg()
    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG, [
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
    ])
    _restore_stderr()
    
    if not cap.isOpened():
        # Trả về 1 frame đen nếu không kết nối được
        black = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(black, "Cannot connect to RTSP", (80, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        _, buf = cv2.imencode('.jpg', black)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
        return

    try:
        while True:
            _suppress_ffmpeg()
            ret, frame = cap.read()
            _restore_stderr()
            if not ret:
                time.sleep(0.05)
                continue
            # Resize để tiết kiệm bandwidth
            frame = cv2.resize(frame, (854, 480))
            _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
            # Bỏ time.sleep() để chạy max speed theo nguồn RTSP
    except GeneratorExit:
        pass
    finally:
        cap.release()


@app.get("/api/stream")
async def mjpeg_stream(url: str = ""):
    """MJPEG live stream từ RTSP camera."""
    rtsp_url = url.strip() if url.strip() else (
        _pipeline.rtsp_url if _pipeline else RTSP_URL
    )
    return StreamingResponse(
        _mjpeg_generator(rtsp_url),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


# === Web UI ===

@app.get("/", response_class=HTMLResponse)
async def index():
    return (BASE_DIR / "templates" / "index.html").read_text(encoding="utf-8")


# === Lifecycle ===

@app.on_event("startup")
async def on_startup():
    global _loop
    _loop = asyncio.get_running_loop()
    # Không auto-start pipeline — user bấm Start trên UI
    print("[App] ➜ Mở trình duyệt: http://localhost:8000")
    print("[App] ➜ Chọn mode (API/Local) và bấm Start để bắt đầu.")


@app.on_event("shutdown")
async def on_shutdown():
    if _pipeline:
        _pipeline.stop()
