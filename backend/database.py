import sqlite3
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

BACKEND_DIR = Path(__file__).resolve().parent
DATA_DIR = BACKEND_DIR / "data"
DB_PATH = DATA_DIR / "vista.db"
EVIDENCE_DIR = DATA_DIR / "evidence"
RECORDINGS_DIR = DATA_DIR / "recordings"
MODELS_DIR = BACKEND_DIR / "models"

_db_lock = threading.RLock()

DEFAULT_SETTINGS: Dict[str, str] = {
    "detection_mode": "auto",
    "model_path": "backend/models/helmet_best.pt",
    "confidence_threshold": "0.45",
    "cooldown_seconds": "30",
    "confirm_frames": "2",
    "notifications_enabled": "true",
    "sound_alerts_enabled": "true",
    "helmet_class_names": "helmet,hardhat,with_helmet,with helmet,safety_helmet,helmet detected,helmet_detected",
    "no_helmet_class_names": "no_helmet,no-helmet,without_helmet,without helmet,no_hardhat,no helmet,no helmet detected,no_helmet_detected,head",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def get_connection() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_database() -> None:
    """Create SQLite tables, default settings, and initial browser camera entry if empty."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    with _db_lock:
        conn = get_connection()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS cameras (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    source_uri TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    status TEXT NOT NULL DEFAULT 'disconnected',
                    last_error TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS detection_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    camera_id TEXT NOT NULL,
                    camera_name TEXT NOT NULL,
                    persons_count INTEGER NOT NULL,
                    helmet_count INTEGER NOT NULL,
                    no_helmet_count INTEGER NOT NULL,
                    avg_confidence REAL NOT NULL,
                    recorded_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS violations (
                    id TEXT PRIMARY KEY,
                    camera_id TEXT NOT NULL,
                    camera_name TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    track_id TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    screenshot_file TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'unreviewed',
                    detected_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS notifications (
                    id TEXT PRIMARY KEY,
                    violation_id TEXT,
                    camera_name TEXT NOT NULL,
                    title TEXT NOT NULL,
                    message TEXT NOT NULL,
                    severity TEXT NOT NULL DEFAULT 'critical',
                    is_read INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS recordings (
                    id TEXT PRIMARY KEY,
                    camera_id TEXT NOT NULL,
                    camera_name TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    duration_seconds INTEGER NOT NULL,
                    persons_detected INTEGER NOT NULL DEFAULT 0,
                    helmets_detected INTEGER NOT NULL DEFAULT 0,
                    violations_count INTEGER NOT NULL DEFAULT 0,
                    video_file TEXT NOT NULL,
                    recorded_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_events_recorded_at ON detection_events(recorded_at);
                CREATE INDEX IF NOT EXISTS idx_violations_detected_at ON violations(detected_at);
                CREATE INDEX IF NOT EXISTS idx_notifications_created_at ON notifications(created_at);
                CREATE INDEX IF NOT EXISTS idx_recordings_recorded_at ON recordings(recorded_at);
                """
            )

            for key, val in DEFAULT_SETTINGS.items():
                conn.execute(
                    "INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)",
                    (key, val),
                )

            cam_count = conn.execute("SELECT COUNT(*) FROM cameras").fetchone()[0]
            if cam_count == 0:
                now = utc_now_iso()
                conn.execute(
                    """
                    INSERT INTO cameras (id, name, source_type, source_uri, zone, is_active, status, last_error, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "cam_browser_default",
                        "Primary Webcam",
                        "browser_webcam",
                        "default",
                        "Local Workstation",
                        1,
                        "disconnected",
                        "",
                        now,
                        now,
                    ),
                )
            else:
                # Reset transient runtime connection states cleanly on server startup
                conn.execute("UPDATE cameras SET status = 'disconnected', last_error = ''")

            conn.commit()
        finally:
            conn.close()



# ---- Settings Helpers ----

def get_all_settings() -> Dict[str, Any]:
    with _db_lock:
        conn = get_connection()
        try:
            try:
                rows = conn.execute("SELECT key, value FROM settings").fetchall()
                raw = {r["key"]: r["value"] for r in rows}
            except sqlite3.OperationalError:
                raw = {}
            for k, v in DEFAULT_SETTINGS.items():
                raw.setdefault(k, v)
            return {
                "detection_mode": raw["detection_mode"],
                "model_path": raw["model_path"],
                "confidence_threshold": float(raw["confidence_threshold"]),
                "cooldown_seconds": int(float(raw["cooldown_seconds"])),
                "confirm_frames": int(float(raw["confirm_frames"])),
                "notifications_enabled": raw["notifications_enabled"].lower() == "true",
                "sound_alerts_enabled": raw["sound_alerts_enabled"].lower() == "true",
                "helmet_class_names": raw["helmet_class_names"],
                "no_helmet_class_names": raw["no_helmet_class_names"],
            }
        finally:
            conn.close()



def update_settings(updates: Dict[str, Any]) -> Dict[str, Any]:
    with _db_lock:
        conn = get_connection()
        try:
            for key, val in updates.items():
                if key not in DEFAULT_SETTINGS:
                    continue
                if isinstance(val, bool):
                    str_val = "true" if val else "false"
                else:
                    str_val = str(val)
                conn.execute(
                    "INSERT INTO settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (key, str_val),
                )
            conn.commit()
        finally:
            conn.close()

    return get_all_settings()


# ---- Camera Helpers ----

def list_cameras() -> List[Dict[str, Any]]:
    with _db_lock:
        conn = get_connection()
        try:
            rows = conn.execute("SELECT * FROM cameras ORDER BY created_at ASC").fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()



def get_camera(camera_id: str) -> Optional[Dict[str, Any]]:
    with _db_lock:
        conn = get_connection()
        try:
            row = conn.execute("SELECT * FROM cameras WHERE id = ?", (camera_id,)).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()



def create_camera(name: str, source_type: str, source_uri: str, zone: str) -> Dict[str, Any]:
    cam_id = f"cam_{uuid.uuid4().hex[:10]}"
    now = utc_now_iso()
    with _db_lock:
        conn = get_connection()
        try:
            conn.execute(
                """
                INSERT INTO cameras (id, name, source_type, source_uri, zone, is_active, status, last_error, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, 1, 'disconnected', '', ?, ?)
                """,
                (cam_id, name.strip(), source_type, source_uri.strip(), zone.strip(), now, now),
            )
            conn.commit()
        finally:
            conn.close()

    return get_camera(cam_id)  # type: ignore[return-value]


def update_camera(camera_id: str, fields: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    allowed = {"name", "source_type", "source_uri", "zone", "is_active", "status", "last_error"}
    filtered = {k: v for k, v in fields.items() if k in allowed and v is not None}
    if not filtered:
        return get_camera(camera_id)
    filtered["updated_at"] = utc_now_iso()

    assignments = ", ".join(f"{k} = ?" for k in filtered.keys())
    values = list(filtered.values()) + [camera_id]

    with _db_lock:
        conn = get_connection()
        try:
            conn.execute(f"UPDATE cameras SET {assignments} WHERE id = ?", values)
            conn.commit()
        finally:
            conn.close()

    return get_camera(camera_id)


def delete_camera(camera_id: str) -> bool:
    with _db_lock:
        conn = get_connection()
        try:
            cur = conn.execute("DELETE FROM cameras WHERE id = ?", (camera_id,))
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()



# ---- Detection Events & Violations ----

def record_detection_event(
    camera_id: str,
    camera_name: str,
    persons_count: int,
    helmet_count: int,
    no_helmet_count: int,
    avg_confidence: float,
) -> None:
    if persons_count <= 0:
        return
    with _db_lock:
        conn = get_connection()
        try:
            conn.execute(
                """
                INSERT INTO detection_events (camera_id, camera_name, persons_count, helmet_count, no_helmet_count, avg_confidence, recorded_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (camera_id, camera_name, persons_count, helmet_count, no_helmet_count, avg_confidence, utc_now_iso()),
            )
            conn.commit()
        finally:
            conn.close()



def create_violation_record(
    camera_id: str,
    camera_name: str,
    zone: str,
    track_id: str,
    confidence: float,
    screenshot_file: str,
) -> Dict[str, Any]:
    vio_id = f"vio_{uuid.uuid4().hex[:12]}"
    now = utc_now_iso()
    with _db_lock:
        conn = get_connection()
        try:
            conn.execute(
                """
                INSERT INTO violations (id, camera_id, camera_name, zone, track_id, confidence, screenshot_file, status, detected_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'unreviewed', ?)
                """,
                (vio_id, camera_id, camera_name, zone, track_id, confidence, screenshot_file, now),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM violations WHERE id = ?", (vio_id,)).fetchone()
            return dict(row)
        finally:
            conn.close()



def list_violations(
    search: str = "",
    camera_id: str = "",
    status: str = "",
    date_from: str = "",
    date_to: str = "",
    limit: int = 100,
) -> List[Dict[str, Any]]:
    clauses: List[str] = []
    params: List[Any] = []

    if search.strip():
        like = f"%{search.strip()}%"
        clauses.append("(id LIKE ? OR camera_name LIKE ? OR zone LIKE ? OR track_id LIKE ?)")
        params.extend([like, like, like, like])
    if camera_id.strip():
        clauses.append("camera_id = ?")
        params.append(camera_id.strip())
    if status.strip():
        clauses.append("status = ?")
        params.append(status.strip())
    if date_from.strip():
        clauses.append("detected_at >= ?")
        params.append(date_from.strip())
    if date_to.strip():
        clauses.append("detected_at <= ?")
        params.append(f"{date_to.strip()}T23:59:59Z")

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(max(1, min(limit, 500)))

    with _db_lock:
        conn = get_connection()
        try:
            rows = conn.execute(
                f"SELECT * FROM violations {where_sql} ORDER BY detected_at DESC LIMIT ?",
                params,
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()



def get_violation(violation_id: str) -> Optional[Dict[str, Any]]:
    with _db_lock:
        conn = get_connection()
        try:
            row = conn.execute("SELECT * FROM violations WHERE id = ?", (violation_id,)).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()



def update_violation_status(violation_id: str, new_status: str) -> Optional[Dict[str, Any]]:
    with _db_lock:
        conn = get_connection()
        try:
            conn.execute(
                "UPDATE violations SET status = ? WHERE id = ?",
                (new_status, violation_id),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM violations WHERE id = ?", (violation_id,)).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()



def delete_violation(violation_id: str) -> Optional[str]:
    with _db_lock:
        conn = get_connection()
        try:
            row = conn.execute(
                "SELECT screenshot_file FROM violations WHERE id = ?",
                (violation_id,),
            ).fetchone()
            if not row:
                return None
            filename = row["screenshot_file"]
            conn.execute("DELETE FROM violations WHERE id = ?", (violation_id,))
            conn.execute("DELETE FROM notifications WHERE violation_id = ?", (violation_id,))
            conn.commit()
            return filename
        finally:
            conn.close()



# ---- Notifications ----

def create_notification(
    violation_id: Optional[str],
    camera_name: str,
    title: str,
    message: str,
    severity: str = "critical",
) -> Dict[str, Any]:
    ntf_id = f"ntf_{uuid.uuid4().hex[:12]}"
    now = utc_now_iso()
    with _db_lock:
        conn = get_connection()
        try:
            conn.execute(
                """
                INSERT INTO notifications (id, violation_id, camera_name, title, message, severity, is_read, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (ntf_id, violation_id, camera_name, title, message, severity, now),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM notifications WHERE id = ?", (ntf_id,)).fetchone()
            return dict(row)
        finally:
            conn.close()



def list_notifications(limit: int = 100) -> Dict[str, Any]:
    with _db_lock:
        conn = get_connection()
        try:
            rows = conn.execute(
                "SELECT * FROM notifications ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            unread = conn.execute("SELECT COUNT(*) FROM notifications WHERE is_read = 0").fetchone()[0]
            return {
                "items": [dict(r) for r in rows],
                "unread_count": int(unread),
            }
        finally:
            conn.close()



def mark_notification_read(ntf_id: str) -> None:
    with _db_lock:
        conn = get_connection()
        try:
            conn.execute("UPDATE notifications SET is_read = 1 WHERE id = ?", (ntf_id,))
            conn.commit()
        finally:
            conn.close()



def mark_all_notifications_read() -> None:
    with _db_lock:
        conn = get_connection()
        try:
            conn.execute("UPDATE notifications SET is_read = 1 WHERE is_read = 0")
            conn.commit()
        finally:
            conn.close()



def delete_notification(ntf_id: str) -> bool:
    with _db_lock:
        conn = get_connection()
        try:
            cur = conn.execute("DELETE FROM notifications WHERE id = ?", (ntf_id,))
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()



# ---- Overview & Analytics Aggregations ----

def get_overview_stats() -> Dict[str, Any]:
    with _db_lock:
        conn = get_connection()
        try:
            totals = conn.execute(
                """
                SELECT
                    COALESCE(SUM(persons_count), 0) AS total_persons,
                    COALESCE(SUM(helmet_count), 0) AS helmet_detected,
                    COALESCE(SUM(no_helmet_count), 0) AS no_helmet_detected
                FROM detection_events
                """
            ).fetchone()
            total_persons = int(totals["total_persons"])
            helmet_detected = int(totals["helmet_detected"])
            no_helmet_detected = int(totals["no_helmet_detected"])

            total_violations = int(conn.execute("SELECT COUNT(*) FROM violations").fetchone()[0])
            active_cameras = int(
                conn.execute("SELECT COUNT(*) FROM cameras WHERE status = 'connected'").fetchone()[0]
            )
            unread_notifications = int(
                conn.execute("SELECT COUNT(*) FROM notifications WHERE is_read = 0").fetchone()[0]
            )
            compliance_pct = (
                round((helmet_detected / total_persons) * 100.0, 1) if total_persons > 0 else 0.0
            )

            recent_rows = conn.execute(
                "SELECT * FROM violations ORDER BY detected_at DESC LIMIT 6"
            ).fetchall()

            return {
                "total_persons_detected": total_persons,
                "helmet_detected": helmet_detected,
                "no_helmet_detected": no_helmet_detected,
                "total_violations": total_violations,
                "active_cameras": active_cameras,
                "safety_compliance_percentage": compliance_pct,
                "unread_notifications": unread_notifications,
                "recent_violations": [dict(r) for r in recent_rows],
            }
        finally:
            conn.close()



def get_analytics_summary(period: str = "daily") -> Dict[str, Any]:
    """Compute real SQLite detection statistics grouped by daily, weekly, or monthly buckets."""
    now = datetime.now(timezone.utc)
    if period == "monthly":
        since = (now - timedelta(days=365)).isoformat().replace("+00:00", "Z")
        bucket_expr = "substr(recorded_at, 1, 7)"  # YYYY-MM
        vio_bucket_expr = "substr(detected_at, 1, 7)"
    elif period == "weekly":
        since = (now - timedelta(days=84)).isoformat().replace("+00:00", "Z")
        bucket_expr = "strftime('%Y-W%W', recorded_at)"
        vio_bucket_expr = "strftime('%Y-W%W', detected_at)"
    else:
        period = "daily"
        since = (now - timedelta(days=14)).isoformat().replace("+00:00", "Z")
        bucket_expr = "substr(recorded_at, 1, 10)"  # YYYY-MM-DD
        vio_bucket_expr = "substr(detected_at, 1, 10)"

    with _db_lock:
        conn = get_connection()
        try:
            agg = conn.execute(
                """
                SELECT
                    COALESCE(SUM(persons_count), 0) AS total_persons,
                    COALESCE(SUM(helmet_count), 0) AS helmet_detected,
                    COALESCE(SUM(no_helmet_count), 0) AS no_helmet_detected
                FROM detection_events
                WHERE recorded_at >= ?
                """,
                (since,),
            ).fetchone()
            total_persons = int(agg["total_persons"])
            helmet_detected = int(agg["helmet_detected"])
            no_helmet_detected = int(agg["no_helmet_detected"])
            total_violations = int(
                conn.execute(
                    "SELECT COUNT(*) FROM violations WHERE detected_at >= ?",
                    (since,),
                ).fetchone()[0]
            )
            compliance_pct = (
                round((helmet_detected / total_persons) * 100.0, 1) if total_persons > 0 else 0.0
            )

            series_rows = conn.execute(
                f"""
                SELECT
                    {bucket_expr} AS bucket,
                    COALESCE(SUM(persons_count), 0) AS persons,
                    COALESCE(SUM(helmet_count), 0) AS helmets,
                    COALESCE(SUM(no_helmet_count), 0) AS no_helmets
                FROM detection_events
                WHERE recorded_at >= ?
                GROUP BY bucket
                ORDER BY bucket ASC
                """,
                (since,),
            ).fetchall()

            vio_bucket_rows = conn.execute(
                f"""
                SELECT {vio_bucket_expr} AS bucket, COUNT(*) AS violations
                FROM violations
                WHERE detected_at >= ?
                GROUP BY bucket
                """,
                (since,),
            ).fetchall()
            vio_map = {r["bucket"]: int(r["violations"]) for r in vio_bucket_rows}

            series = []
            seen_buckets = set()
            for r in series_rows:
                b = r["bucket"]
                seen_buckets.add(b)
                p = int(r["persons"])
                h = int(r["helmets"])
                series.append(
                    {
                        "label": b,
                        "persons": p,
                        "helmets": h,
                        "no_helmets": int(r["no_helmets"]),
                        "violations": vio_map.get(b, 0),
                        "compliance_pct": round((h / p) * 100.0, 1) if p > 0 else 0.0,
                    }
                )
            for b, vcount in sorted(vio_map.items()):
                if b not in seen_buckets:
                    series.append(
                        {
                            "label": b,
                            "persons": vcount,
                            "helmets": 0,
                            "no_helmets": vcount,
                            "violations": vcount,
                            "compliance_pct": 0.0,
                        }
                    )
            series.sort(key=lambda item: item["label"])

            camera_rows = conn.execute(
                """
                SELECT
                    camera_name,
                    COUNT(*) AS violations,
                    AVG(confidence) AS avg_confidence
                FROM violations
                WHERE detected_at >= ?
                GROUP BY camera_name
                ORDER BY violations DESC
                """,
                (since,),
            ).fetchall()

            violation_rows = conn.execute(
                "SELECT * FROM violations WHERE detected_at >= ? ORDER BY detected_at DESC LIMIT 200",
                (since,),
            ).fetchall()

            return {
                "period": period,
                "since": since,
                "totals": {
                    "total_persons_detected": total_persons,
                    "helmet_detected": helmet_detected,
                    "no_helmet_detected": no_helmet_detected,
                    "total_violations": total_violations,
                    "safety_compliance_percentage": compliance_pct,
                },
                "series": series,
                "by_camera": [
                    {
                        "camera_name": r["camera_name"],
                        "violations": int(r["violations"]),
                        "avg_confidence": round(float(r["avg_confidence"]) * 100.0, 1),
                    }
                    for r in camera_rows
                ],
                "violations": [dict(r) for r in violation_rows],
            }
        finally:
            conn.close()



# ---- Recordings Helpers ----

def create_recording_record(
    camera_id: str,
    camera_name: str,
    zone: str,
    duration_seconds: int,
    persons_detected: int,
    helmets_detected: int,
    violations_count: int,
    video_file: str,
) -> Dict[str, Any]:
    rec_id = f"rec_{uuid.uuid4().hex[:12]}"
    now = utc_now_iso()
    with _db_lock:
        conn = get_connection()
        try:
            conn.execute(
                """
                INSERT INTO recordings (
                    id, camera_id, camera_name, zone, duration_seconds,
                    persons_detected, helmets_detected, violations_count, video_file, recorded_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec_id,
                    camera_id,
                    camera_name,
                    zone,
                    int(duration_seconds),
                    int(persons_detected),
                    int(helmets_detected),
                    int(violations_count),
                    video_file,
                    now,
                ),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM recordings WHERE id = ?", (rec_id,)).fetchone()
            return dict(row)
        finally:
            conn.close()


def list_recordings(limit: int = 50) -> List[Dict[str, Any]]:
    with _db_lock:
        conn = get_connection()
        try:
            rows = conn.execute(
                "SELECT * FROM recordings ORDER BY recorded_at DESC LIMIT ?",
                (max(1, min(limit, 200)),),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()


def get_recording(recording_id: str) -> Optional[Dict[str, Any]]:
    with _db_lock:
        conn = get_connection()
        try:
            row = conn.execute("SELECT * FROM recordings WHERE id = ?", (recording_id,)).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()


def delete_recording(recording_id: str) -> Optional[str]:
    with _db_lock:
        conn = get_connection()
        try:
            row = conn.execute(
                "SELECT video_file FROM recordings WHERE id = ?",
                (recording_id,),
            ).fetchone()
            if not row:
                return None
            filename = row["video_file"]
            conn.execute("DELETE FROM recordings WHERE id = ?", (recording_id,))
            conn.commit()
            return filename
        finally:
            conn.close()
