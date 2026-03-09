"""
detector.py — LLM event detection + video clip creation.
"""
import json
import cv2
import numpy as np

from config import gemini_client, GEMINI_MODEL, CLIPS_DIR, DETECT_PROMPT
from google.genai import types




def detect_events(captions_text: str, camera_id: str = "cam0") -> list[dict]:
    """Gọi LLM phân tích captions, trả về list events (confidence >= 0.7)."""
    if not captions_text.strip():
        return []

    prompt = DETECT_PROMPT.format(camera_id=camera_id, captions=captions_text)

    try:
        resp = gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
            ),
        )
        result = json.loads(resp.text)
        events = result.get("events", [])
        return [e for e in events if e.get("confidence", 0) >= 0.7]
    except Exception as e:
        print(f"[Detector] LLM error: {e}")
        return []


def save_clip(frames: list[tuple[float, np.ndarray]],
              camera_id: str, event_time: str) -> str:
    """Tạo video clip H.264 từ frames. Trả về path."""
    if not frames:
        return ""

    safe_time = event_time.replace(":", "").replace(" ", "_")
    filename = f"{camera_id}_{safe_time}.mp4"
    path = str(CLIPS_DIR / filename)

    try:
        import imageio.v3 as iio
        rgb_frames = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for _, f in frames]
        iio.imwrite(path, rgb_frames, fps=2, codec="libx264", plugin="pyav")
    except Exception as e:
        # Fallback: OpenCV (không chạy trên browser nhưng ít nhất lưu được)
        print(f"[Clip] imageio failed ({e}), falling back to OpenCV")
        h, w = frames[0][1].shape[:2]
        writer = cv2.VideoWriter(
            path, cv2.VideoWriter_fourcc(*'mp4v'), 2.0, (w, h)
        )
        for _, frame in frames:
            writer.write(frame)
        writer.release()

    return path
