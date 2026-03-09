"""
pipeline.py — RTSP orchestration + state machine.
Kết nối: captioner → detector → database.
"""
import os
os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"  # Suppress h264 decode warnings

import cv2
import time
import threading
import numpy as np
from enum import Enum
from datetime import datetime

from config import (
    RTSP_URL, CAMERA_ID, TARGET_FPS, MOTION_THRESHOLD,
    EVENT_CHECK_INTERVAL, MIN_CAPTIONS, IDLE_TIMEOUT, COOLDOWN_SECONDS,
)
from captioner import CaptionMemory, caption_frame
from detector import detect_events, save_clip
from database import save_event


class State(Enum):
    IDLE = "IDLE"
    ACTIVE = "ACTIVE"
    ALERT = "ALERT"
    COOLDOWN = "COOLDOWN"


class SurveillancePipeline:
    """
    Pipeline chính: RTSP → Motion → Caption → Detect → Save.

    Args:
        on_event: callback(dict) khi phát hiện event — app.py dùng để push SSE.
    """

    def __init__(self, rtsp_url=RTSP_URL, camera_id=CAMERA_ID, on_event=None):
        self.rtsp_url = rtsp_url
        self.camera_id = camera_id
        self.on_event = on_event
        self.memory = CaptionMemory()
        self.state = State.IDLE
        self.running = False

        self._last_motion = 0.0
        self._last_check = 0.0

    # --- Logging ---

    def _log(self, msg: str):
        ts = datetime.now().strftime("%H:%M:%S")
        print(f"[{ts}] [{self.state.value}] {msg}")

    # --- Motion detection ---

    @staticmethod
    def _motion_pct(mask: np.ndarray) -> float:
        return cv2.countNonZero(mask) / (mask.shape[0] * mask.shape[1]) * 100

    # --- Background thread: gọi LLM mỗi N giây ---

    def _event_loop(self):
        while self.running:
            time.sleep(1)
            if self.state not in (State.ACTIVE, State.COOLDOWN):
                continue

            now = time.time()
            if (now - self._last_check < EVENT_CHECK_INTERVAL
                    or self.memory.new_count < MIN_CAPTIONS):
                continue

            self._last_check = now
            self.memory.reset_new_count()

            text = self.memory.get_text()
            if not text:
                continue

            self._log(f"LLM analyzing {self.memory.new_count} new captions...")
            events = detect_events(text, self.camera_id)

            if events:
                self._handle_events(events, text)
            else:
                self._log("No abnormal events detected.")

    def _handle_events(self, events: list, captions_text: str):
        self.state = State.ALERT
        frames = self.memory.get_frames()
        paths = self.memory.get_frame_paths()

        for ev in events:
            self._log(f"EVENT: {ev.get('type')} — {ev.get('description')}")

            clip = save_clip(frames, self.camera_id,
                             ev.get("start_time", datetime.now().strftime("%H%M%S")))
            eid = save_event(ev, self.camera_id, clip, paths, captions_text)

            self._log(f"  Saved: #{eid}, clip: {clip}")

            if self.on_event:
                self.on_event({
                    "id": eid,
                    "camera_id": self.camera_id,
                    "event_type": ev.get("type", "unknown"),
                    "description": ev.get("description", ""),
                    "confidence": ev.get("confidence", 0),
                    "start_time": ev.get("start_time", ""),
                    "end_time": ev.get("end_time", ""),
                    "clip_path": clip,
                    "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                })

        self.state = State.COOLDOWN
        threading.Timer(COOLDOWN_SECONDS, self._end_cooldown).start()

    def _end_cooldown(self):
        if self.state == State.COOLDOWN:
            self.state = State.ACTIVE
            self._log("Cooldown ended, resuming.")

    # --- Main loop ---

    def start(self):
        self.running = True
        threading.Thread(target=self._event_loop, daemon=True).start()

        cap = cv2.VideoCapture(self.rtsp_url)
        if not cap.isOpened():
            self._log(f"Cannot connect to {self.rtsp_url}")
            return

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or fps != fps:  # NaN check
            fps = 25.0
        skip = max(1, int(fps / TARGET_FPS))

        bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=50, detectShadows=False
        )

        self._log(f"Started | {self.rtsp_url} | {TARGET_FPS}fps | threshold={MOTION_THRESHOLD}%")
        count = 0

        while self.running:
            ret, frame = cap.read()
            if not ret:
                self._log("RTSP disconnected, retrying...")
                time.sleep(2)
                cap.release()
                cap = cv2.VideoCapture(self.rtsp_url)
                continue

            count += 1
            if count % skip != 0:
                continue

            small = cv2.resize(frame, (640, 480))
            mask = bg_sub.apply(small)
            _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
            motion = self._motion_pct(mask)
            now = time.time()

            if motion >= MOTION_THRESHOLD:
                self._last_motion = now
                if self.state == State.IDLE:
                    self.state = State.ACTIVE
                    self._log(f"Motion {motion:.1f}% → ACTIVE")

                entry = caption_frame(small, self.camera_id)
                self.memory.add(entry)
                self._log(f"Caption: {entry.caption[:80]}...")
            else:
                if (self.state == State.ACTIVE
                        and now - self._last_motion > IDLE_TIMEOUT):
                    self.state = State.IDLE
                    self._log("No motion → IDLE")

        cap.release()
        self._log("Pipeline stopped.")

    def stop(self):
        self.running = False
