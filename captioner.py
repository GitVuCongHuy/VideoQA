"""
captioner.py — VLM caption per-frame + rolling memory buffer.
"""
import time
import threading
from dataclasses import dataclass, field
from collections import deque

import cv2
import numpy as np
from PIL import Image

from config import gemini_client, GEMINI_MODEL, MEMORY_TTL, FRAMES_DIR, CAPTION_PROMPT




@dataclass
class CaptionEntry:
    """Một caption + metadata."""
    timestamp: float
    frame_path: str
    caption: str
    frame: np.ndarray = field(repr=False)


class CaptionMemory:
    """
    Buffer rolling lưu caption gần nhất (TTL-based).
    Thread-safe.
    """

    def __init__(self, ttl: int = MEMORY_TTL):
        self._buffer: deque[CaptionEntry] = deque()
        self._lock = threading.Lock()
        self._ttl = ttl
        self._new_count = 0

    def add(self, entry: CaptionEntry):
        with self._lock:
            self._buffer.append(entry)
            self._new_count += 1
            self._cleanup()

    def get_all(self) -> list[CaptionEntry]:
        with self._lock:
            self._cleanup()
            return list(self._buffer)

    def get_text(self) -> str:
        """Format caption thành text cho LLM."""
        entries = self.get_all()
        if not entries:
            return ""
        lines = []
        for e in entries:
            t = time.strftime("%H:%M:%S", time.localtime(e.timestamp))
            lines.append(f"[{t}] {e.caption}")
        return "\n".join(lines)

    def get_frames(self) -> list[tuple[float, np.ndarray]]:
        """Lấy (timestamp, frame) để tạo clip."""
        return [(e.timestamp, e.frame) for e in self.get_all()]

    def get_frame_paths(self) -> list[str]:
        return [e.frame_path for e in self.get_all()]

    @property
    def new_count(self) -> int:
        with self._lock:
            return self._new_count

    def reset_new_count(self):
        with self._lock:
            self._new_count = 0

    def __len__(self):
        with self._lock:
            return len(self._buffer)

    def _cleanup(self):
        cutoff = time.time() - self._ttl
        while self._buffer and self._buffer[0].timestamp < cutoff:
            self._buffer.popleft()


# === VLM Caption Function ===

_frame_counter = 0
_frame_lock = threading.Lock()


def caption_frame(frame: np.ndarray, camera_id: str = "cam0") -> CaptionEntry:
    """Gọi Gemini VLM để caption 1 frame. Trả về CaptionEntry."""
    global _frame_counter

    # Save frame
    with _frame_lock:
        _frame_counter += 1
        count = _frame_counter
    frame_path = str(FRAMES_DIR / f"{camera_id}_{count:06d}.jpg")
    cv2.imwrite(frame_path, frame)

    # VLM call
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)

    try:
        resp = gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[pil_img, CAPTION_PROMPT],
        )
        caption = resp.text.strip()
    except Exception as e:
        caption = f"[VLM Error] {e}"

    return CaptionEntry(
        timestamp=time.time(),
        frame_path=frame_path,
        caption=caption,
        frame=frame.copy(),
    )
