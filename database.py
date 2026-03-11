"""
database.py — SQLite operations only.
"""
import json
import sqlite3
import threading
from config import DB_PATH

_lock = threading.Lock()


def init_db():
    """Tạo bảng events nếu chưa có."""
    with _lock:
        conn = sqlite3.connect(str(DB_PATH))
        conn.execute("""
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                camera_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                description TEXT NOT NULL,
                confidence REAL DEFAULT 0.0,
                start_time TEXT,
                end_time TEXT,
                clip_path TEXT,
                frame_paths TEXT,
                captions TEXT,
                created_at TEXT DEFAULT (datetime('now', 'localtime'))
            )
        """)
        conn.commit()
        conn.close()


def save_event(event: dict, camera_id: str, clip_path: str,
               frame_paths: list, captions_text: str) -> int:
    """Lưu event vào DB, trả về event ID."""
    with _lock:
        conn = sqlite3.connect(str(DB_PATH))
        cur = conn.execute("""
            INSERT INTO events (camera_id, event_type, description, confidence,
                                start_time, end_time, clip_path, frame_paths, captions)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            camera_id,
            event.get("type", "unknown"),
            event.get("description", ""),
            event.get("confidence", 0.0),
            event.get("start_time", ""),
            event.get("end_time", ""),
            clip_path,
            json.dumps(frame_paths),
            captions_text,
        ))
        event_id = cur.lastrowid
        conn.commit()
        conn.close()
    return event_id


def get_events(limit: int = 50) -> list:
    """Lấy events gần nhất."""
    with _lock:
        conn = sqlite3.connect(str(DB_PATH))
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        conn.close()
    return [dict(r) for r in rows]


def query_sql(sql: str) -> list:
    """Chạy SELECT query tùy ý (chỉ SELECT)."""
    if not sql.strip().upper().startswith("SELECT"):
        return [{"error": "Chỉ cho phép SELECT"}]
    with _lock:
        conn = sqlite3.connect(str(DB_PATH))
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(sql).fetchall()
            return [dict(r) for r in rows]
        except Exception as e:
            return [{"error": str(e)}]
        finally:
            conn.close()


def delete_event(event_id: int) -> bool:
    """Xóa 1 event theo ID. Trả về True nếu xóa thành công."""
    with _lock:
        conn = sqlite3.connect(str(DB_PATH))
        cur = conn.execute("DELETE FROM events WHERE id = ?", (event_id,))
        deleted = cur.rowcount > 0
        conn.commit()
        conn.close()
    return deleted


# Auto-init khi import
init_db()
