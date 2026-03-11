"""
app.py — FastAPI web server only.
Routes: SSE stream, events API, query API, web UI.
"""
import os
os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
os.environ["FFREPORT"] = ""  # Suppress FFmpeg report output

import sys
import io
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import json
import asyncio
import threading
from datetime import datetime

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from google.genai import types

from config import gemini_client, GEMINI_MODEL, CLIPS_DIR, BASE_DIR, QUERY_SQL_PROMPT, QUERY_SUMMARY_PROMPT
from database import get_events, query_sql, delete_event
from pipeline import SurveillancePipeline

app = FastAPI(title="Surveillance Intelligence")
app.mount("/clips", StaticFiles(directory=str(CLIPS_DIR)), name="clips")

# $env:PYTHONUTF8="1"; python -m uvicorn app:app --host 0.0.0.0 --port 8000

# === SSE ===
_sse_queues: list[asyncio.Queue] = []
_sse_lock = threading.Lock()
_pipeline: SurveillancePipeline = None
_loop: asyncio.AbstractEventLoop = None  # Lưu event loop để push thread-safe


def _push_sse(event_data: dict):
    """Pipeline callback (từ thread khác) → push event thread-safe vào asyncio."""
    with _sse_lock:
        for q in _sse_queues:
            if _loop and _loop.is_running():
                _loop.call_soon_threadsafe(q.put_nowait, event_data)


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
    """Xóa 1 event theo ID."""
    ok = delete_event(event_id)
    if ok:
        return {"ok": True, "deleted": event_id}
    return JSONResponse({"ok": False, "error": "Event not found"}, status_code=404)


@app.post("/api/query")
async def ask(request: Request):
    """Hỏi tự do → Gemini sinh SQL → query DB → trả lời."""
    body = await request.json()
    question = body.get("question", "").strip()
    if not question:
        return JSONResponse({"answer": "Vui lòng nhập câu hỏi."}, status_code=400)

    sql_prompt = QUERY_SQL_PROMPT.format(question=question)

    try:
        # Step 1: Generate SQL
        r1 = gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[sql_prompt],
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )
        parsed = json.loads(r1.text)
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
            r2 = gemini_client.models.generate_content(
                model=GEMINI_MODEL,
                contents=[summary_prompt],
            )
            answer = r2.text.strip()
        elif results and any("error" in r for r in results):
            answer = f"Lỗi: {results[0].get('error')}"
        else:
            answer = "Không tìm thấy sự kiện phù hợp."

        for r in results:
            if isinstance(r, dict) and r.get("clip_path"):
                r["clip_url"] = f"/clips/{os.path.basename(r['clip_path'])}"

        return {"answer": answer, "sql": sql, "results": results}
    except Exception as e:
        return JSONResponse({"answer": f"Lỗi: {e}"}, status_code=500)


@app.get("/api/status")
async def status():
    import config
    if _pipeline:
        return {
            "state": _pipeline.state.value,
            "memory_size": len(_pipeline.memory),
            "running": _pipeline.running,
            "rtsp_url": config.RTSP_URL,
        }
    return {"state": "NOT_STARTED", "memory_size": 0, "running": False, "rtsp_url": config.RTSP_URL}


@app.get("/", response_class=HTMLResponse)
async def index():
    return (BASE_DIR / "templates" / "index.html").read_text(encoding="utf-8")


@app.post("/api/rtsp")
async def change_rtsp(request: Request):
    """Thay đổi RTSP URL và restart pipeline."""
    import config
    body = await request.json()
    new_url = body.get("url", "").strip()
    if not new_url:
        return JSONResponse({"error": "URL không được trống"}, status_code=400)

    global _pipeline
    # Stop pipeline cũ
    if _pipeline:
        _pipeline.stop()
        import time; time.sleep(1)

    # Cập nhật config
    config.RTSP_URL = new_url
    config.CAMERA_ID = new_url.rstrip('/').split('/')[-1] or "cam0"

    # Start pipeline mới
    _pipeline = SurveillancePipeline(
        rtsp_url=new_url,
        camera_id=config.CAMERA_ID,
        on_event=_push_sse,
    )
    threading.Thread(target=_pipeline.start, daemon=True).start()
    print(f"[App] Pipeline restarted → {new_url}")
    return {"ok": True, "url": new_url, "camera_id": config.CAMERA_ID}


# === Lifecycle ===

@app.on_event("startup")
async def on_startup():
    from config import validate_all
    global _pipeline, _loop
    _loop = asyncio.get_running_loop()

    validate_all()  # Check API key + RTSP trước khi chạy

    _pipeline = SurveillancePipeline(on_event=_push_sse)
    threading.Thread(target=_pipeline.start, daemon=True).start()
    print("[App] Pipeline started.")
    print("[App] ➜ Mở trình duyệt: http://localhost:8000")


@app.on_event("shutdown")
async def on_shutdown():
    if _pipeline:
        _pipeline.stop()
