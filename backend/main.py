import asyncio
import base64
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import (
    Cookie,
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

from .auth import (
    REMEMBER_SESSION_SECONDS,
    SESSION_COOKIE_NAME,
    create_session_token,
    extract_token,
    generate_user_id,
    get_current_user,
    hash_secret,
    needs_rehash,
    normalize_security_answer,
    revoke_session_token,
    to_public_user,
    utc_now_iso,
    verify_secret,
    verify_session_token,
)
from .cameras import camera_manager
from . import database
from .database import (
    create_camera,
    create_recording_record,
    delete_camera,
    delete_notification,
    delete_recording,
    delete_violation,
    get_all_settings,
    get_analytics_summary,
    get_camera,
    get_overview_stats,
    get_recording,
    get_violation,
    init_database,
    list_cameras,
    list_notifications,
    list_recordings,
    list_violations,
    mark_all_notifications_read,
    mark_notification_read,
    update_camera,
    update_settings,
    update_violation_status,
)
from .models import (
    AuthResponse,
    CameraCreateRequest,
    CameraUpdateRequest,
    FrameDetectionRequest,
    LoginRequest,
    SettingsUpdateRequest,
    SignupRequest,
    UserPublic,
    ViolationUpdateRequest,
)
from .reports import generate_csv_report, generate_pdf_report
from .storage import (
    ensure_data_dir,
    find_user_by_email,
    find_user_by_id,
    insert_user,
    update_user_hashes,
)
from .vision import detection_engine


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_data_dir()
    init_database()
    detection_engine.reload_model()
    yield
    camera_manager.stop_all()


app = FastAPI(
    title="VISTA Local Auth & AI Helmet Detection API",
    description="Local authentication, camera management, real-time YOLO helmet detection, and analytics API.",
    version="2.0.0",
    lifespan=lifespan,
)

_extra_origins = [
    origin.strip()
    for origin in os.environ.get("VISTA_FRONTEND_ORIGINS", "").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "https://roshan1030r.github.io",
        "https://vista-a8mqfq16b-vista-d0fd.vercel.app",
        *_extra_origins,
    ],
    allow_origin_regex=r"^https://vista(?:-[a-z0-9-]+)?-vista-d0fd\.vercel\.app$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _attach_session_cookie(response: Response, token: str, remember_me: bool) -> None:
    cookie_secure = os.environ.get("VISTA_COOKIE_SECURE", "false").lower() == "true"
    cookie_samesite = os.environ.get("VISTA_COOKIE_SAMESITE", "none" if cookie_secure else "lax")
    cookie_kwargs = {
        "key": SESSION_COOKIE_NAME,
        "value": token,
        "httponly": True,
        "samesite": cookie_samesite,
        "secure": cookie_secure,
        "path": "/",
    }
    if remember_me:
        cookie_kwargs["max_age"] = REMEMBER_SESSION_SECONDS
    response.set_cookie(**cookie_kwargs)


def _decode_b64_image(image_base64: str) -> Optional[np.ndarray]:
    raw_b64 = image_base64.split(",", 1)[-1] if "," in image_base64 else image_base64
    try:
        buf = base64.b64decode(raw_b64, validate=True)
        arr = np.frombuffer(buf, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return frame
    except Exception:
        return None


# ---- Health & Authentication Endpoints (Preserved) ----

@app.get("/api/health")
def health_check():
    return {"status": "ok", "service": "vista-helmet-detection"}


@app.post("/api/auth/signup", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
def signup(payload: SignupRequest, response: Response):
    if payload.password != payload.confirm_password:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Password and confirm password do not match.",
        )

    if find_user_by_email(payload.email):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this Gmail address already exists. Please log in instead.",
        )

    new_user = {
        "id": generate_user_id(),
        "full_name": payload.full_name,
        "email": payload.email,
        "password_hash": hash_secret(payload.password),
        "security_question": payload.security_question,
        "security_answer_hash": hash_secret(normalize_security_answer(payload.security_answer)),
        "created_at": utc_now_iso(),
    }

    try:
        created_user = insert_user(new_user)
    except ValueError as exc:
        if str(exc) == "DUPLICATE_EMAIL":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An account with this Gmail address already exists. Please log in instead.",
            ) from exc
        raise

    token = create_session_token(created_user["id"], remember_me=False)
    _attach_session_cookie(response, token, remember_me=False)

    return AuthResponse(
        message="Account created successfully.",
        user=to_public_user(created_user),
    )


@app.post("/api/auth/login", response_model=AuthResponse)
def login(payload: LoginRequest, response: Response):
    user_record = find_user_by_email(payload.email)
    if not user_record or not verify_secret(user_record.get("password_hash", ""), payload.password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Gmail address or password. Please check your credentials and try again.",
        )

    if needs_rehash(user_record["password_hash"]):
        update_user_hashes(user_record["id"], password_hash=hash_secret(payload.password))

    token = create_session_token(user_record["id"], remember_me=payload.remember_me)
    _attach_session_cookie(response, token, remember_me=payload.remember_me)

    return AuthResponse(
        message="Authentication successful.",
        user=to_public_user(user_record),
    )


@app.post("/api/auth/logout")
def logout(
    response: Response,
    vista_session: Optional[str] = Cookie(default=None, alias=SESSION_COOKIE_NAME),
    authorization: Optional[str] = Header(default=None),
):
    token = extract_token(vista_session=vista_session, authorization=authorization)
    revoke_session_token(token)
    cookie_secure = os.environ.get("VISTA_COOKIE_SECURE", "false").lower() == "true"
    cookie_samesite = os.environ.get("VISTA_COOKIE_SAMESITE", "none" if cookie_secure else "lax")
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        path="/",
        samesite=cookie_samesite,
        secure=cookie_secure,
    )
    return {"message": "Logged out successfully."}


@app.get("/api/auth/me")
def get_me(current_user: UserPublic = Depends(get_current_user)):
    return {"user": current_user}


@app.get("/api/dashboard/session")
def dashboard_session(current_user: UserPublic = Depends(get_current_user)):
    return {"authenticated": True, "user": current_user}


# ---- Dashboard Overview ----

@app.get("/api/dashboard/overview")
def dashboard_overview(_user: UserPublic = Depends(get_current_user)):
    stats = get_overview_stats()
    stats["model_status"] = detection_engine.get_model_status()
    return stats


# ---- YOLO Helmet Model & Frame Inference ----

@app.get("/api/detection/model-status")
def model_status(_user: UserPublic = Depends(get_current_user)):
    return detection_engine.get_model_status()


@app.post("/api/detection/model/reload")
def reload_model(_user: UserPublic = Depends(get_current_user)):
    return detection_engine.reload_model()


@app.post("/api/detection/model/upload")
async def upload_model_weights(
    file: UploadFile = File(...),
    _user: UserPublic = Depends(get_current_user),
):
    safe_name = Path(file.filename or "").name
    if not safe_name.lower().endswith(".pt"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PyTorch/Ultralytics '.pt' weight files are supported.",
        )

    database.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target_path = database.MODELS_DIR / safe_name
    max_bytes = 300 * 1024 * 1024
    written = 0

    try:
        with target_path.open("wb") as out_file:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail="Model file exceeds 300 MB upload limit.",
                    )
                out_file.write(chunk)
    except HTTPException:
        if target_path.exists():
            target_path.unlink()
        raise
    except Exception as exc:
        if target_path.exists():
            target_path.unlink()
        raise HTTPException(status_code=500, detail=f"Failed to save model file: {exc}") from exc

    rel_path = f"backend/models/{safe_name}"
    update_settings({"model_path": rel_path})
    status_info = detection_engine.reload_model()
    return {"uploaded_file": rel_path, "model_status": status_info}


@app.post("/api/detection/frame")
def detect_single_frame(
    payload: FrameDetectionRequest,
    _user: UserPublic = Depends(get_current_user),
):
    frame = _decode_b64_image(payload.image_base64)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid or unreadable image frame.")
    return detection_engine.process_frame(
        frame,
        camera_id=payload.camera_id,
        camera_name=payload.camera_name,
        zone=payload.zone,
    )


@app.websocket("/api/ws/detect")
async def websocket_detect(websocket: WebSocket):
    token = websocket.cookies.get(SESSION_COOKIE_NAME)
    claims = verify_session_token(token or "")
    if not claims or not claims.get("sub") or not find_user_by_id(claims["sub"]):
        await websocket.close(code=1008)
        return

    await websocket.accept()
    loop = asyncio.get_running_loop()
    try:
        while True:
            raw_msg = await websocket.receive_text()
            data = json.loads(raw_msg)
            camera_id = str(data.get("camera_id") or "cam_browser_default")
            camera_name = str(data.get("camera_name") or "Primary Webcam")
            zone = str(data.get("zone") or "Local Workstation")
            image_b64 = str(data.get("image_base64") or "")

            frame = _decode_b64_image(image_b64)
            if frame is None:
                await websocket.send_json({"error": "Invalid image frame"})
                continue

            result = await loop.run_in_executor(
                None,
                detection_engine.process_frame,
                frame,
                camera_id,
                camera_name,
                zone,
            )
            await websocket.send_json(result)
    except WebSocketDisconnect:
        return
    except Exception as exc:
        logging.exception("WebSocket detection loop error: %s", exc)
        try:
            await websocket.close(code=1011)
        except Exception:
            pass


# ---- Camera Management & Backend Streams ----

@app.get("/api/cameras")
def get_cameras(_user: UserPublic = Depends(get_current_user)):
    return {"cameras": list_cameras()}


@app.post("/api/cameras", status_code=status.HTTP_201_CREATED)
def add_camera(payload: CameraCreateRequest, _user: UserPublic = Depends(get_current_user)):
    cam = create_camera(
        name=payload.name,
        source_type=payload.source_type,
        source_uri=payload.source_uri,
        zone=payload.zone,
    )
    return {"camera": cam}


@app.put("/api/cameras/{camera_id}")
def edit_camera(
    camera_id: str,
    payload: CameraUpdateRequest,
    _user: UserPublic = Depends(get_current_user),
):
    existing = get_camera(camera_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Camera not found.")
    updated = update_camera(camera_id, payload.model_dump())
    return {"camera": updated}


@app.delete("/api/cameras/{camera_id}")
def remove_camera(camera_id: str, _user: UserPublic = Depends(get_current_user)):
    camera_manager.disconnect_camera(camera_id)
    if not delete_camera(camera_id):
        raise HTTPException(status_code=404, detail="Camera not found.")
    return {"deleted": True}


@app.post("/api/cameras/{camera_id}/connect")
def connect_camera_route(camera_id: str, _user: UserPublic = Depends(get_current_user)):
    ok, msg = camera_manager.connect_camera(camera_id)
    cam = get_camera(camera_id)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    return {"connected": True, "message": msg, "camera": cam}


@app.post("/api/cameras/{camera_id}/disconnect")
def disconnect_camera_route(camera_id: str, _user: UserPublic = Depends(get_current_user)):
    camera_manager.disconnect_camera(camera_id)
    return {"connected": False, "camera": get_camera(camera_id)}


@app.post("/api/cameras/{camera_id}/detection/start")
def start_camera_detection(camera_id: str, _user: UserPublic = Depends(get_current_user)):
    model_info = detection_engine.get_model_status()
    if not model_info["ready"]:
        raise HTTPException(status_code=409, detail=model_info["error_detail"])
    cam = get_camera(camera_id)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found.")
    if cam["source_type"] != "browser_webcam":
        if not camera_manager.set_detection(camera_id, True):
            raise HTTPException(status_code=400, detail="Connect the camera before starting detection.")
    return {"detecting": True, "camera_id": camera_id}


@app.post("/api/cameras/{camera_id}/detection/stop")
def stop_camera_detection(camera_id: str, _user: UserPublic = Depends(get_current_user)):
    camera_manager.set_detection(camera_id, False)
    return {"detecting": False, "camera_id": camera_id}


@app.get("/api/cameras/{camera_id}/telemetry")
def camera_telemetry(camera_id: str, _user: UserPublic = Depends(get_current_user)):
    worker = camera_manager.get_worker(camera_id)
    if not worker:
        return {"connected": False, "persons": 0, "helmets": 0, "no_helmets": 0, "inference_ms": 0.0}
    data = worker.get_telemetry()
    data["connected"] = True
    data["detecting"] = worker.detecting
    return data


@app.get("/api/cameras/{camera_id}/stream")
async def camera_mjpeg_stream(camera_id: str, _user: UserPublic = Depends(get_current_user)):
    worker = camera_manager.get_worker(camera_id)
    if not worker:
        raise HTTPException(status_code=404, detail="No active OpenCV camera stream for this camera.")

    async def frame_generator():
        while True:
            w = camera_manager.get_worker(camera_id)
            if not w:
                break
            jpg = w.get_latest_jpeg()
            if jpg:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                )
            await asyncio.sleep(0.04)

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


# ---- Violation Management ----

@app.get("/api/violations")
def get_violations(
    search: str = Query(default=""),
    camera_id: str = Query(default=""),
    status_filter: str = Query(default="", alias="status"),
    date_from: str = Query(default=""),
    date_to: str = Query(default=""),
    limit: int = Query(default=100, ge=1, le=500),
    _user: UserPublic = Depends(get_current_user),
):
    items = list_violations(
        search=search,
        camera_id=camera_id,
        status=status_filter,
        date_from=date_from,
        date_to=date_to,
        limit=limit,
    )
    return {"violations": items}


@app.get("/api/violations/{violation_id}/image")
def get_violation_image(
    violation_id: str,
    download: bool = Query(default=False),
    _user: UserPublic = Depends(get_current_user),
):
    vio = get_violation(violation_id)
    if not vio:
        raise HTTPException(status_code=404, detail="Violation not found.")
    safe_filename = Path(vio["screenshot_file"]).name
    file_path = database.EVIDENCE_DIR / safe_filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Evidence screenshot file is missing.")

    headers = {}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="{safe_filename}"'
    return FileResponse(str(file_path), media_type="image/jpeg", headers=headers)


@app.patch("/api/violations/{violation_id}")
def patch_violation(
    violation_id: str,
    payload: ViolationUpdateRequest,
    _user: UserPublic = Depends(get_current_user),
):
    updated = update_violation_status(violation_id, payload.status)
    if not updated:
        raise HTTPException(status_code=404, detail="Violation not found.")
    return {"violation": updated}


@app.delete("/api/violations/{violation_id}")
def remove_violation(violation_id: str, _user: UserPublic = Depends(get_current_user)):
    filename = delete_violation(violation_id)
    if filename is None:
        raise HTTPException(status_code=404, detail="Violation not found.")
    file_path = database.EVIDENCE_DIR / Path(filename).name
    if file_path.exists():
        file_path.unlink()
    return {"deleted": True}


# ---- Reports & Analytics ----

@app.get("/api/analytics/summary")
def analytics_summary(
    period: str = Query(default="daily", pattern="^(daily|weekly|monthly)$"),
    _user: UserPublic = Depends(get_current_user),
):
    return get_analytics_summary(period=period)


@app.get("/api/reports/export/csv")
def export_csv_report(
    period: str = Query(default="daily", pattern="^(daily|weekly|monthly)$"),
    _user: UserPublic = Depends(get_current_user),
):
    summary = get_analytics_summary(period=period)
    csv_text = generate_csv_report(summary)
    return Response(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="vista_helmet_report_{period}.csv"'
        },
    )


@app.get("/api/reports/export/pdf")
def export_pdf_report(
    period: str = Query(default="daily", pattern="^(daily|weekly|monthly)$"),
    current_user: UserPublic = Depends(get_current_user),
):
    summary = get_analytics_summary(period=period)
    pdf_bytes = generate_pdf_report(summary, generated_by=f"{current_user.full_name} ({current_user.email})")
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="vista_helmet_report_{period}.pdf"'
        },
    )


# ---- Notifications ----

@app.get("/api/notifications")
def get_notifications(_user: UserPublic = Depends(get_current_user)):
    return list_notifications()


@app.post("/api/notifications/{ntf_id}/read")
def read_notification(ntf_id: str, _user: UserPublic = Depends(get_current_user)):
    mark_notification_read(ntf_id)
    return {"ok": True}


@app.post("/api/notifications/read-all")
def read_all_notifications(_user: UserPublic = Depends(get_current_user)):
    mark_all_notifications_read()
    return {"ok": True}


@app.delete("/api/notifications/{ntf_id}")
def remove_notification(ntf_id: str, _user: UserPublic = Depends(get_current_user)):
    if not delete_notification(ntf_id):
        raise HTTPException(status_code=404, detail="Notification not found.")
    return {"deleted": True}


# ---- Settings ----

@app.get("/api/settings")
def read_settings(_user: UserPublic = Depends(get_current_user)):
    return {
        "settings": get_all_settings(),
        "model_status": detection_engine.get_model_status(),
    }


@app.put("/api/settings")
def save_settings(
    payload: SettingsUpdateRequest,
    _user: UserPublic = Depends(get_current_user),
):
    prev_settings = get_all_settings()
    updates = {k: v for k, v in payload.model_dump().items() if v is not None}
    updated = update_settings(updates)
    if (
        "model_path" in updates and updates["model_path"] != prev_settings["model_path"]
    ) or "helmet_class_names" in updates or "no_helmet_class_names" in updates or "detection_mode" in updates:
        model_info = detection_engine.reload_model()
    else:
        model_info = detection_engine.get_model_status()

    return {"settings": updated, "model_status": model_info}


# ---- Recorded Footage Management ----

@app.get("/api/recordings")
def get_recordings(_user: UserPublic = Depends(get_current_user)):
    return {"recordings": list_recordings()}


@app.post("/api/recordings/upload", status_code=status.HTTP_201_CREATED)
async def upload_recording(
    file: UploadFile = File(...),
    camera_id: str = Form("cam_browser_default"),
    camera_name: str = Form("Primary Webcam"),
    zone: str = Form("Local Workstation"),
    duration_seconds: int = Form(30),
    persons_detected: int = Form(0),
    helmets_detected: int = Form(0),
    violations_count: int = Form(0),
    _user: UserPublic = Depends(get_current_user),
):
    ext = Path(file.filename or "clip.webm").suffix.lower()
    if ext not in (".webm", ".mp4", ".avi", ".mkv"):
        raise HTTPException(status_code=400, detail="Unsupported recording video format.")

    database.RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    safe_filename = f"vista_rec_{int(time.time())}_{uuid.uuid4().hex[:8]}{ext}"
    out_path = database.RECORDINGS_DIR / safe_filename

    max_bytes = 250 * 1024 * 1024
    written = 0
    try:
        with out_path.open("wb") as f_out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(status_code=413, detail="Recording exceeds 250 MB limit.")
                f_out.write(chunk)
    except HTTPException:
        if out_path.exists():
            out_path.unlink()
        raise
    except Exception as exc:
        if out_path.exists():
            out_path.unlink()
        raise HTTPException(status_code=500, detail=f"Failed to save recording: {exc}") from exc

    rec = create_recording_record(
        camera_id=camera_id,
        camera_name=camera_name,
        zone=zone,
        duration_seconds=max(1, duration_seconds),
        persons_detected=persons_detected,
        helmets_detected=helmets_detected,
        violations_count=violations_count,
        video_file=safe_filename,
    )
    return {"recording": rec}


@app.get("/api/recordings/{recording_id}/video")
def get_recording_video(
    recording_id: str,
    download: bool = Query(default=False),
    _user: UserPublic = Depends(get_current_user),
):
    rec = get_recording(recording_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Recording not found.")
    safe_file = Path(rec["video_file"]).name
    file_path = database.RECORDINGS_DIR / safe_file
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Recording video file not found.")

    ext = file_path.suffix.lower()
    media_type = "video/mp4" if ext == ".mp4" else "video/webm"
    headers = {}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="{safe_file}"'
    return FileResponse(str(file_path), media_type=media_type, headers=headers)


@app.delete("/api/recordings/{recording_id}")
def remove_recording(recording_id: str, _user: UserPublic = Depends(get_current_user)):
    filename = delete_recording(recording_id)
    if filename is None:
        raise HTTPException(status_code=404, detail="Recording not found.")
    file_path = database.RECORDINGS_DIR / Path(filename).name
    if file_path.exists():
        file_path.unlink()
    return {"deleted": True}

