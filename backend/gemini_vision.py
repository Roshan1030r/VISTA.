import base64
import json
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import httpx

DEFAULT_PRIMARY_MODEL = "gemini-flash-lite-latest"
FALLBACK_MODELS = ("gemini-flash-lite-latest", "gemini-3.1-flash-lite", "gemini-3.5-flash-lite")
MIN_USER_INTERVAL_SECONDS = 0.45

HELMET_RESPONSE_SCHEMA: Dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "people": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "classification": {
                        "type": "STRING",
                        "enum": ["helmet_detected", "no_helmet_detected", "uncertain"],
                    },
                    "confidence": {"type": "NUMBER"},
                    "helmet_color": {"type": "STRING"},
                    "reason": {"type": "STRING"},
                    "box_2d": {
                        "type": "ARRAY",
                        "items": {"type": "INTEGER"},
                    },
                },
                "required": ["classification", "confidence", "helmet_color", "reason", "box_2d"],
            },
        }
    },
    "required": ["people"],
}

HELMET_SYSTEM_PROMPT = "\n".join(
    [
        "You are an expert industrial & road safety computer vision inspector specializing in real-time helmet detection.",
        "Inspect EVERY visible person in the image simultaneously — foreground, background, indoor webcam, outdoor CCTV, side profile, facing away, dim lighting, harsh backlight, and distant workers.",
        "For each person, tightly locate ONLY their head/helmet region as box_2d = [ymin, xmin, ymax, xmax] normalized as integers 0..1000.",
        "Classify decisively based on visible evidence:",
        '- "helmet_detected": ANY protective helmet or hard hat of ANY color (black, matte black, white, yellow, red, blue, orange, green, grey, pink, silver, multi-color), including motorcycle helmets (full-face, open-face, half-shell, visor up or down), cycling helmets, climbing helmets, bump caps, and construction hard hats — even if worn indoors in front of a webcam or under dim lighting.',
        '- "no_helmet_detected": Clearly bare head, visible hair/scalp, bald head, baseball cap, beanie, knit hat, hoodie, scarf, turban, sun hat, or headphones with NO rigid protective helmet shell.',
        '- "uncertain": ONLY if the head is severely cropped out, extremely motion-blurred into unrecognizable pixels, heavily blocked by a foreground object, or genuinely impossible to tell whether it is a hard shell helmet or a soft cap.',
        'Do NOT mark a clearly visible helmet as "uncertain" just because it is dark-colored, indoors, slightly tilted, or partially backlit — classify it as "helmet_detected".',
        'Keep helmet_color short (e.g. "black", "yellow", "white", "red", "blue", "none", "unknown") and reason factual under 10 words.',
        'If no person is visible, return {"people": []}.',
    ]
)

_lock = threading.Lock()
_http_client: Optional[httpx.Client] = None
_rate_map: Dict[str, float] = {}


def _get_client() -> httpx.Client:
    global _http_client
    with _lock:
        if _http_client is None or _http_client.is_closed:
            _http_client = httpx.Client(timeout=9.0)
        return _http_client


def get_gemini_config() -> Dict[str, Any]:
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    preferred = (os.getenv("GEMINI_MODEL") or DEFAULT_PRIMARY_MODEL).strip() or DEFAULT_PRIMARY_MODEL
    models: List[str] = []
    for candidate in (preferred, *FALLBACK_MODELS):
        if candidate and candidate not in models:
            models.append(candidate)
    return {
        "configured": bool(api_key),
        "api_key": api_key,
        "model": models[0],
        "models": models,
    }


def check_rate_limit(user_id: str) -> Tuple[bool, float]:
    now = time.monotonic()
    with _lock:
        last = _rate_map.get(user_id, 0.0)
        if now - last < MIN_USER_INTERVAL_SECONDS:
            return False, MIN_USER_INTERVAL_SECONDS - (now - last)
        if len(_rate_map) > 1000:
            _rate_map.clear()
        _rate_map[user_id] = now
        return True, 0.0


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


def _box_iou(a: Dict[str, float], b: Dict[str, float]) -> float:
    ix1, iy1 = max(a["x1"], b["x1"]), max(a["y1"], b["y1"])
    ix2, iy2 = min(a["x2"], b["x2"]), min(a["y2"], b["y2"])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a["x2"] - a["x1"]) * (a["y2"] - a["y1"]))
    area_b = max(1e-6, (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]))
    return inter / (area_a + area_b - inter)


def normalize_gemini_detections(
    people: Any,
    uncertain_threshold: float = 0.50,
) -> List[Dict[str, Any]]:
    threshold = max(0.40, min(0.85, float(uncertain_threshold or 0.50)))
    items: List[Dict[str, Any]] = []
    if not isinstance(people, list):
        return items

    for person in people:
        if not isinstance(person, dict):
            continue
        raw_box = person.get("box_2d")
        if not isinstance(raw_box, list) or len(raw_box) != 4:
            continue
        try:
            ymin, xmin, ymax, xmax = (float(n) for n in raw_box)
        except (TypeError, ValueError):
            continue

        is_unit = max(ymin, xmin, ymax, xmax) <= 1.05
        if not is_unit:
            ymin /= 1000.0
            xmin /= 1000.0
            ymax /= 1000.0
            xmax /= 1000.0

        x1 = _clamp01(min(xmin, xmax))
        y1 = _clamp01(min(ymin, ymax))
        x2 = _clamp01(max(xmin, xmax))
        y2 = _clamp01(max(ymin, ymax))
        if (x2 - x1) < 0.015 or (y2 - y1) < 0.015:
            continue

        try:
            conf = _clamp01(float(person.get("confidence", 0.0)))
        except (TypeError, ValueError):
            conf = 0.0

        raw_cls = str(person.get("classification", "uncertain")).strip().lower()
        status_val = "uncertain"
        label = "Uncertain"
        is_violation = False
        is_uncertain = True

        if raw_cls == "helmet_detected" and conf >= threshold:
            status_val = "helmet"
            label = "Helmet Detected"
            is_violation = False
            is_uncertain = False
        elif raw_cls == "no_helmet_detected" and conf >= threshold:
            status_val = "no_helmet"
            label = "No Helmet Detected"
            is_violation = True
            is_uncertain = False

        items.append(
            {
                "x1": round(x1, 4),
                "y1": round(y1, 4),
                "x2": round(x2, 4),
                "y2": round(y2, 4),
                "status": status_val,
                "label": label,
                "raw_class": raw_cls,
                "is_violation": is_violation,
                "is_uncertain": is_uncertain,
                "confidence": round(conf, 4),
                "confidence_pct": round(conf * 100.0, 1),
                "helmet_color": str(person.get("helmet_color", "unknown"))[:32],
                "reason": str(person.get("reason", ""))[:120],
            }
        )

    items.sort(key=lambda d: d["confidence"], reverse=True)
    kept: List[Dict[str, Any]] = []
    for cand in items:
        if not any(_box_iou(cand, existing) > 0.55 for existing in kept):
            kept.append(cand)
    return kept


def detect_helmets_with_gemini(
    image_bytes: bytes,
    mime_type: str = "image/jpeg",
    hint_count: int = 0,
    uncertain_threshold: float = 0.58,
) -> Dict[str, Any]:
    cfg = get_gemini_config()
    if not cfg["configured"]:
        return {
            "ok": False,
            "status_code": 503,
            "error": (
                "GEMINI_API_KEY is not configured in backend environment variables. "
                "Add GEMINI_API_KEY to .env to enable Gemini Vision helmet detection."
            ),
            "detections": [],
        }

    b64_data = base64.b64encode(image_bytes).decode("ascii")
    hint_line = (
        f"Note: Local tracker currently sees approximately {min(20, max(1, int(hint_count)))} person(s), "
        "but inspect the ENTIRE frame for any additional or distant workers."
        if hint_count and int(hint_count) > 0
        else "Inspect the entire frame carefully for any visible persons at any distance or angle."
    )

    def _build_payload(include_thinking: bool) -> Dict[str, Any]:
        gen_cfg: Dict[str, Any] = {
            "responseMimeType": "application/json",
            "responseSchema": HELMET_RESPONSE_SCHEMA,
            "temperature": 0.1,
            "maxOutputTokens": 1024,
        }
        if include_thinking:
            gen_cfg["thinkingConfig"] = {"thinkingLevel": "minimal"}
        return {
            "systemInstruction": {"parts": [{"text": HELMET_SYSTEM_PROMPT}]},
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "text": (
                                f"{hint_line}\n"
                                "Detect all visible people and classify each head/helmet region."
                            )
                        },
                        {"inlineData": {"mimeType": mime_type, "data": b64_data}},
                    ],
                }
            ],
            "generationConfig": gen_cfg,
        }

    client = _get_client()
    last_error = "Gemini Vision detection failed."
    last_status = 502

    for model in cfg["models"]:
        for use_thinking in (True, False):
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model}:generateContent"
            )
            try:
                resp = client.post(
                    url,
                    headers={
                        "Content-Type": "application/json",
                        "x-goog-api-key": cfg["api_key"],
                    },
                    json=_build_payload(use_thinking),
                )
            except httpx.TimeoutException:
                last_status = 504
                last_error = "Gemini Vision request timed out."
                break
            except httpx.HTTPError as exc:
                last_status = 502
                last_error = f"Unable to reach Gemini Vision API: {exc}"
                break

            if resp.status_code != 200:
                last_status = resp.status_code
                body_lower = resp.text.lower()
                if resp.status_code in (401, 403):
                    return {
                        "ok": False,
                        "status_code": 502,
                        "error": "Gemini API key was rejected by Google AI. Verify GEMINI_API_KEY in backend environment variables.",
                        "detections": [],
                    }
                if resp.status_code == 400 and use_thinking and "thinking" in body_lower:
                    continue
                if resp.status_code == 429:
                    last_error = f"Gemini rate limit reached on model '{model}'."
                    break
                if resp.status_code in (404, 500, 502, 503, 504) or "not found" in body_lower or "not supported" in body_lower or "overload" in body_lower:
                    last_error = f"Gemini model '{model}' temporarily unavailable (HTTP {resp.status_code})."
                    break
                last_error = f"Gemini API error (HTTP {resp.status_code})."
                break

            try:
                payload = resp.json()
                parts = payload["candidates"][0]["content"]["parts"]
                text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
            except Exception:
                last_error = "Gemini Vision returned an unexpected response payload."
                last_status = 502
                break

            if not text:
                last_error = "Gemini Vision returned an empty response."
                last_status = 502
                break

            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                start = text.find("{")
                end = text.rfind("}")
                if start >= 0 and end > start:
                    parsed = json.loads(text[start : end + 1])
                else:
                    last_error = "Malformed JSON response from Gemini Vision."
                    last_status = 502
                    break

            detections = normalize_gemini_detections(parsed.get("people"), uncertain_threshold)
            return {
                "ok": True,
                "model": model,
                "detections": detections,
            }

    return {
        "ok": False,
        "status_code": last_status,
        "error": last_error,
        "detections": [],
    }
