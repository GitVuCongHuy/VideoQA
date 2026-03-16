"""
detector.py — Event detection + video clip creation.
Hỗ trợ LLM-based detection (API/local) với keyword fallback.
"""
import json
import re
import cv2
import numpy as np

from config import CLIPS_DIR, DETECT_PROMPT
from providers.base import LLMProvider


# === Keyword detection fallback ===
# Dùng khi LLM không hỗ trợ text-only hoặc JSON parse thất bại

_KEYWORDS = {
    "fighting": [
        "fight", "punch", "kick", "hit", "attack", "violence", "assault", "struggle",
        "đánh", "đấm", "đá", "xô xát", "bạo lực", "ẩu đả", "tấn công",
    ],
    "fire": [
        "fire", "flame", "smoke", "burn", "blaze", "explosion",
        "cháy", "lửa", "khói", "nổ", "bốc cháy",
    ],
    "fall": [
        "fall", "fell", "collapse", "lying on ground", "unconscious", "faint",
        "ngã", "nằm", "ngất", "bất tỉnh", "gục",
    ],
    "intrusion": [
        "intrusion", "trespass", "break in", "unauthorized", "climb over",
        "xâm nhập", "đột nhập", "trèo", "leo rào",
    ],
    "suspicious": [
        "suspicious", "unusual", "strange", "weapon", "knife", "gun", "mask",
        "khả nghi", "đáng ngờ", "lạ", "vũ khí", "dao", "súng", "khẩu trang che mặt",
    ],
}


def _keyword_detect(captions_text: str, camera_id: str) -> list[dict]:
    """Fallback: phát hiện event bằng keyword matching."""
    text_lower = captions_text.lower()
    events = []

    for event_type, keywords in _KEYWORDS.items():
        matched = [kw for kw in keywords if kw in text_lower]
        if matched:
            confidence = min(0.5 + len(matched) * 0.1, 0.9)
            events.append({
                "type": event_type,
                "confidence": confidence,
                "description": f"Keyword detected: {', '.join(matched[:3])}",
                "start_time": "",
                "end_time": "",
            })

    return [e for e in events if e["confidence"] >= 0.7]


def detect_events(captions_text: str, camera_id: str,
                  llm_provider: LLMProvider) -> list[dict]:
    """
    Phát hiện events từ captions.
    Ưu tiên: LLM-based → keyword fallback nếu LLM thất bại.
    """
    if not captions_text.strip():
        return []

    prompt = DETECT_PROMPT.format(camera_id=camera_id, captions=captions_text)

    try:
        response = llm_provider.generate(prompt, json_mode=True)

        # Thử parse JSON
        # Một số model local có thể wrap JSON trong markdown code block
        json_text = response
        json_match = re.search(r'```json?\s*(.*?)\s*```', response, re.DOTALL)
        if json_match:
            json_text = json_match.group(1)

        result = json.loads(json_text)
        events = result.get("events", [])
        filtered = [e for e in events if e.get("confidence", 0) >= 0.7]

        if filtered:
            return filtered

        # Nếu LLM trả về events rỗng, có thể đúng (không có event)
        return []

    except NotImplementedError:
        # Model không hỗ trợ text-only → keyword fallback
        print(f"[Detector] Model không hỗ trợ text-only, dùng keyword detection")
        return _keyword_detect(captions_text, camera_id)
    except (json.JSONDecodeError, KeyError):
        # JSON parse thất bại → keyword fallback
        print(f"[Detector] JSON parse failed, dùng keyword detection")
        return _keyword_detect(captions_text, camera_id)
    except Exception as e:
        print(f"[Detector] LLM error: {e}, dùng keyword detection")
        return _keyword_detect(captions_text, camera_id)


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
        print(f"[Clip] imageio failed ({e}), falling back to OpenCV")
        h, w = frames[0][1].shape[:2]
        writer = cv2.VideoWriter(
            path, cv2.VideoWriter_fourcc(*'mp4v'), 2.0, (w, h)
        )
        for _, frame in frames:
            writer.write(frame)
        writer.release()

    return path
