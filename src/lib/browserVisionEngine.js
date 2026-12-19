/**
 * Hybrid Browser AI Vision Engine:
 * 1. MediaPipe FaceDetector + EfficientDet ObjectDetector (person) for smooth,
 *    zero-flicker real-time multi-person localization & tracking in the browser.
 * 2. Low-light luminance enhancement for dark, backlit, or uneven lighting scenes.
 * 3. Visual-change-gated Gemini Vision API classification (called strictly via
 *    authenticated server endpoints — ZERO API keys in frontend code).
 * 4. Three honest classifications:
 *    - Helmet Detected (Green #10B981)
 *    - No Helmet Detected (Red #EF4444)
 *    - Uncertain (Yellow #F59E0B) — shown while verifying or if unclear / API unavailable.
 *
 * ZERO hardcoded, random, or simulated detection results.
 */

const WASM_BASE_PATH = '/mediapipe/wasm';
const FACE_MODEL_PATH = '/mediapipe/models/blaze_face_short_range.tflite';
const OBJECT_MODEL_PATH = '/mediapipe/models/efficientdet_lite0.tflite';

const SIG_W = 16;
const SIG_H = 12;
const GEMINI_MIN_CHANGE_INTERVAL_MS = 900;
const GEMINI_UNCERTAIN_RETRY_MS = 1800;
const GEMINI_STATIC_RECHECK_MS = 3800;
const GEMINI_EMPTY_RECHECK_MS = 4500;
const GEMINI_FRAME_DIFF_THRESHOLD = 9.0;
const VERIFIED_STATE_TTL_MS = 22_000;
const GEMINI_FRESH_LIST_TTL_MS = 18_000;

let _visionInitPromise = null;
let _faceDetector = null;
let _objectDetector = null;
let _visionInitError = '';
let _sigCanvas = null;
let _workCanvas = null;

function clamp01(v) {
  return Math.max(0, Math.min(1, v));
}

function boxIou(a, b) {
  const ix1 = Math.max(a.x1, b.x1);
  const iy1 = Math.max(a.y1, b.y1);
  const ix2 = Math.min(a.x2, b.x2);
  const iy2 = Math.min(a.y2, b.y2);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const areaA = Math.max(1e-6, (a.x2 - a.x1) * (a.y2 - a.y1));
  const areaB = Math.max(1e-6, (b.x2 - b.x1) * (b.y2 - b.y1));
  return inter / (areaA + areaB - inter);
}

export async function ensureBrowserVisionReady() {
  if (_faceDetector) {
    return { ready: true, error: '' };
  }
  if (_visionInitPromise) {
    return _visionInitPromise;
  }

  _visionInitPromise = (async () => {
    try {
      const vision = await import('@mediapipe/tasks-vision');
      const { FilesetResolver, FaceDetector, ObjectDetector } = vision;
      const wasmFileset = await FilesetResolver.forVisionTasks(WASM_BASE_PATH);

      _faceDetector = await FaceDetector.createFromOptions(wasmFileset, {
        baseOptions: {
          modelAssetPath: FACE_MODEL_PATH,
          delegate: 'CPU',
        },
        runningMode: 'IMAGE',
        minDetectionConfidence: 0.34,
        minSuppressionThreshold: 0.3,
      });

      try {
        _objectDetector = await ObjectDetector.createFromOptions(wasmFileset, {
          baseOptions: {
            modelAssetPath: OBJECT_MODEL_PATH,
            delegate: 'CPU',
          },
          runningMode: 'IMAGE',
          scoreThreshold: 0.34,
          categoryAllowlist: ['person'],
          maxResults: 12,
        });
      } catch {
        _objectDetector = null;
      }

      _visionInitError = '';
      return { ready: true, error: '' };
    } catch (err) {
      _visionInitError =
        err?.message || 'Unable to initialize MediaPipe browser vision engine.';
      _faceDetector = null;
      _objectDetector = null;
      _visionInitPromise = null;
      return { ready: false, error: _visionInitError };
    }
  })();

  return _visionInitPromise;
}

export function getBrowserVisionInfo() {
  return {
    initialized: Boolean(_faceDetector),
    hasObjectDetector: Boolean(_objectDetector),
    initError: _visionInitError,
  };
}

/**
 * Computes a tiny 16x12 grayscale signature and mean luminance of the frame.
 */
function computeFrameSignature(canvas) {
  if (!_sigCanvas) {
    _sigCanvas = document.createElement('canvas');
    _sigCanvas.width = SIG_W;
    _sigCanvas.height = SIG_H;
  }
  const ctx = _sigCanvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(canvas, 0, 0, SIG_W, SIG_H);
  const data = ctx.getImageData(0, 0, SIG_W, SIG_H).data;
  const lumas = new Float32Array(SIG_W * SIG_H);
  let sum = 0;
  for (let i = 0, p = 0; i < data.length; i += 4, p += 1) {
    const y = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
    lumas[p] = y;
    sum += y;
  }
  return {
    sig: lumas,
    meanLuma: sum / lumas.length,
  };
}

function signatureDiff(a, b) {
  if (!a || !b || a.length !== b.length) return 999;
  let total = 0;
  for (let i = 0; i < a.length; i += 1) {
    total += Math.abs(a[i] - b[i]);
  }
  return total / a.length;
}

/**
 * Returns a brightness/contrast-normalized working canvas for low-light frames
 * so MediaPipe & Gemini detect helmets accurately even in dim or backlit environments.
 */
function prepareEnhancedCanvas(sourceCanvas, meanLuma) {
  if (meanLuma >= 58) {
    return sourceCanvas;
  }
  if (!_workCanvas) {
    _workCanvas = document.createElement('canvas');
  }
  const w = Math.max(1, sourceCanvas.width);
  const h = Math.max(1, sourceCanvas.height);
  _workCanvas.width = w;
  _workCanvas.height = h;
  const ctx = _workCanvas.getContext('2d');
  // Gentle lift only for truly dim scenes so dark/glossy helmets never wash out
  const gain = meanLuma < 36 ? 1.24 : 1.12;
  ctx.filter = `brightness(${gain.toFixed(2)}) contrast(1.10)`;
  ctx.drawImage(sourceCanvas, 0, 0, w, h);
  ctx.filter = 'none';
  return _workCanvas;
}

/**
 * Encodes a downscaled JPEG (max 768px width) to minimize API payload size & latency
 * while preserving crisp helmet details across multiple workers and distances.
 */
export function encodeCanvasForGemini(sourceCanvas, maxWidth = 768, quality = 0.82) {
  const nw = Math.max(1, sourceCanvas.width);
  const nh = Math.max(1, sourceCanvas.height);
  const scale = Math.min(1, maxWidth / nw);
  const out = document.createElement('canvas');
  out.width = Math.round(nw * scale);
  out.height = Math.round(nh * scale);
  const ctx = out.getContext('2d');
  ctx.drawImage(sourceCanvas, 0, 0, out.width, out.height);
  return out.toDataURL('image/jpeg', quality);
}

class BrowserCameraTracker {
  constructor(iouThreshold = 0.18, maxMissedSeconds = 3.5) {
    this.iouThreshold = iouThreshold;
    this.maxMissedSeconds = maxMissedSeconds;
    this.nextId = 1;
    this.tracks = new Map();
    this.recentViolationZones = [];

    // Gemini scheduling & caching state
    this.lastGeminiTsMs = 0;
    this.lastFrameSig = null;
    this.lastMediaPipeCount = -1;
    this.lastGeminiDets = [];
    this.lastGeminiDetsTsMs = 0;
    this.geminiInFlight = false;
    this.geminiBackoffUntilMs = 0;
    this.geminiLastError = '';
    this.geminiConfigured = null;
    this.lastGeminiModel = '';
    this.lastGeminiLatencyMs = 0;
  }

  _pruneStale(nowSec) {
    for (const [tid, track] of this.tracks.entries()) {
      if (nowSec - track.lastSeen > this.maxMissedSeconds) {
        this.tracks.delete(tid);
      }
    }
  }

  _matchTrack(box, excluded) {
    let bestTid = null;
    let bestIou = 0;

    for (const [tid, track] of this.tracks.entries()) {
      if (excluded.has(tid)) continue;
      const iou = boxIou(box, track.box);
      if (iou >= this.iouThreshold && iou > bestIou) {
        bestIou = iou;
        bestTid = tid;
      }
    }

    if (!bestTid) {
      const cx = (box.x1 + box.x2) / 2;
      const cy = (box.y1 + box.y2) / 2;
      let bestDist = 0.24;
      for (const [tid, track] of this.tracks.entries()) {
        if (excluded.has(tid)) continue;
        const tcx = (track.box.x1 + track.box.x2) / 2;
        const tcy = (track.box.y1 + track.box.y2) / 2;
        const dist = Math.hypot(cx - tcx, cy - tcy);
        if (dist < bestDist) {
          bestDist = dist;
          bestTid = tid;
        }
      }
    }

    return bestTid;
  }

  applyGeminiResults(geminiDets, nowMs) {
    this.lastGeminiDets = Array.isArray(geminiDets) ? geminiDets : [];
    this.lastGeminiDetsTsMs = nowMs;
    this.geminiLastError = '';
    this.geminiConfigured = true;

    const usedGemini = new Set();
    for (const track of this.tracks.values()) {
      let bestIdx = -1;
      let bestScore = 0;
      for (let i = 0; i < this.lastGeminiDets.length; i += 1) {
        if (usedGemini.has(i)) continue;
        const gd = this.lastGeminiDets[i];
        const iou = boxIou(track.box, gd);
        const cx = (track.box.x1 + track.box.x2) / 2;
        const cy = (track.box.y1 + track.box.y2) / 2;
        const gcx = (gd.x1 + gd.x2) / 2;
        const gcy = (gd.y1 + gd.y2) / 2;
        const dist = Math.hypot(cx - gcx, cy - gcy);
        const score = iou >= 0.08 ? iou + 0.6 : dist < 0.26 ? 0.55 - dist : 0;
        if (score > bestScore) {
          bestScore = score;
          bestIdx = i;
        }
      }

      if (bestIdx >= 0) {
        usedGemini.add(bestIdx);
        const matched = this.lastGeminiDets[bestIdx];
        track.verifiedStatus = matched.status;
        track.verifiedLabel = matched.label;
        track.verifiedConfidence = matched.confidence;
        track.verifiedConfidencePct = matched.confidence_pct;
        track.verifiedHelmetColor = matched.helmet_color || 'unknown';
        track.verifiedReason = matched.reason || '';
        track.verifiedAtMs = nowMs;
      }
    }
  }

  buildTrackedDetections(headBoxes, nowSec, nowMs, cooldownSeconds) {
    this._pruneStale(nowSec);
    this.recentViolationZones = this.recentViolationZones.filter(
      (z) => nowSec - z.ts < cooldownSeconds
    );

    const matchedTracks = new Set();
    const matchedGeminiIdx = new Set();
    const trackedDetections = [];
    const newEventTracks = [];

    const geminiFresh = nowMs - this.lastGeminiDetsTsMs < GEMINI_FRESH_LIST_TTL_MS;

    // 1. Match each MediaPipe head box onto a smooth persistent track
    for (const box of headBoxes) {
      let tid = this._matchTrack(box, matchedTracks);
      if (!tid) {
        tid = `TRK-${this.nextId}`;
        this.nextId += 1;
        this.tracks.set(tid, {
          box,
          lastSeen: nowSec,
          consecutiveViolation: 0,
          lastViolationLogged: 0,
          countedAsPerson: false,
          countedState: null,
          verifiedStatus: 'uncertain',
          verifiedLabel: 'Uncertain',
          verifiedConfidence: 0,
          verifiedConfidencePct: 0,
          verifiedHelmetColor: 'unknown',
          verifiedReason: '',
          verifiedAtMs: 0,
        });
      }

      const track = this.tracks.get(tid);
      // Smooth box jitter slightly when moving slowly
      track.box = {
        x1: box.x1 * 0.72 + track.box.x1 * 0.28,
        y1: box.y1 * 0.72 + track.box.y1 * 0.28,
        x2: box.x2 * 0.72 + track.box.x2 * 0.28,
        y2: box.y2 * 0.72 + track.box.y2 * 0.28,
      };
      track.lastSeen = nowSec;
      matchedTracks.add(tid);

      // Pair with fresh Gemini classification if available
      if (geminiFresh && this.lastGeminiDets.length > 0) {
        let bestIdx = -1;
        let bestScore = 0;
        for (let i = 0; i < this.lastGeminiDets.length; i += 1) {
          if (matchedGeminiIdx.has(i)) continue;
          const gd = this.lastGeminiDets[i];
          const iou = boxIou(track.box, gd);
          const dist = Math.hypot(
            (track.box.x1 + track.box.x2) / 2 - (gd.x1 + gd.x2) / 2,
            (track.box.y1 + track.box.y2) / 2 - (gd.y1 + gd.y2) / 2
          );
          const score = iou >= 0.08 ? iou + 0.6 : dist < 0.26 ? 0.55 - dist : 0;
          if (score > bestScore) {
            bestScore = score;
            bestIdx = i;
          }
        }
        if (bestIdx >= 0) {
          matchedGeminiIdx.add(bestIdx);
          const gd = this.lastGeminiDets[bestIdx];
          track.verifiedStatus = gd.status;
          track.verifiedLabel = gd.label;
          track.verifiedConfidence = gd.confidence;
          track.verifiedConfidencePct = gd.confidence_pct;
          track.verifiedHelmetColor = gd.helmet_color || 'unknown';
          track.verifiedReason = gd.reason || '';
          track.verifiedAtMs = this.lastGeminiDetsTsMs;
        }
      }

      const verifiedFresh =
        track.verifiedAtMs > 0 && nowMs - track.verifiedAtMs < VERIFIED_STATE_TTL_MS;
      const status = verifiedFresh ? track.verifiedStatus : 'uncertain';
      const isVio = status === 'no_helmet';
      const isUncertain = status !== 'helmet' && status !== 'no_helmet';
      const waitingFirstScan =
        isUncertain && this.lastGeminiDetsTsMs === 0 && !this.geminiLastError;
      const label =
        status === 'helmet'
          ? 'Helmet Detected'
          : status === 'no_helmet'
            ? 'No Helmet Detected'
            : waitingFirstScan
              ? 'Scanning...'
              : 'Uncertain';
      const conf = verifiedFresh ? Number(track.verifiedConfidence || 0) : 0;
      const confPct = verifiedFresh ? Number(track.verifiedConfidencePct || 0) : 0;

      track.consecutiveViolation = isVio ? (track.consecutiveViolation || 0) + 1 : 0;

      const out = {
        x1: track.box.x1,
        y1: track.box.y1,
        x2: track.box.x2,
        y2: track.box.y2,
        status,
        label,
        raw_class: status,
        is_violation: isVio,
        is_uncertain: isUncertain,
        confidence: conf,
        confidence_pct: confPct,
        helmet_color: verifiedFresh ? track.verifiedHelmetColor : 'unknown',
        reason:
          verifiedFresh && track.verifiedReason
            ? track.verifiedReason
            : this.geminiLastError || 'Verifying with Gemini Vision',
        track_id: tid,
        consecutive_violation: track.consecutiveViolation,
      };
      trackedDetections.push(out);

      if (!isUncertain) {
        const stateLabel = isVio ? 'no_helmet' : 'helmet';
        if (
          !track.countedAsPerson ||
          (track.countedState !== stateLabel && stateLabel === 'no_helmet')
        ) {
          track.countedAsPerson = true;
          track.countedState = stateLabel;
          newEventTracks.push(out);
        }
      }
    }

    // 2. Include any people found directly by Gemini Vision that MediaPipe missed
    //    (e.g., far-away workers, back-turned angles, full-face helmets covering faces).
    //    Skip duplicates close to an already-matched MediaPipe track to prevent double-counting.
    if (geminiFresh) {
      for (let i = 0; i < this.lastGeminiDets.length; i += 1) {
        if (matchedGeminiIdx.has(i)) continue;
        const gd = this.lastGeminiDets[i];
        const gcx = (gd.x1 + gd.x2) / 2;
        const gcy = (gd.y1 + gd.y2) / 2;
        const overlapsExisting = trackedDetections.some((existing) => {
          const ecx = (existing.x1 + existing.x2) / 2;
          const ecy = (existing.y1 + existing.y2) / 2;
          return boxIou(gd, existing) >= 0.12 || Math.hypot(gcx - ecx, gcy - ecy) < 0.22;
        });
        if (overlapsExisting) continue;

        let tid = this._matchTrack(gd, matchedTracks);
        if (!tid) {
          tid = `TRK-${this.nextId}`;
          this.nextId += 1;
          this.tracks.set(tid, {
            box: { x1: gd.x1, y1: gd.y1, x2: gd.x2, y2: gd.y2 },
            lastSeen: nowSec,
            consecutiveViolation: gd.status === 'no_helmet' ? 1 : 0,
            lastViolationLogged: 0,
            countedAsPerson: false,
            countedState: null,
            verifiedStatus: gd.status,
            verifiedLabel: gd.label,
            verifiedConfidence: gd.confidence,
            verifiedConfidencePct: gd.confidence_pct,
            verifiedHelmetColor: gd.helmet_color || 'unknown',
            verifiedReason: gd.reason || '',
            verifiedAtMs: this.lastGeminiDetsTsMs,
          });
        } else {
          const track = this.tracks.get(tid);
          track.box = { x1: gd.x1, y1: gd.y1, x2: gd.x2, y2: gd.y2 };
          track.lastSeen = nowSec;
          track.consecutiveViolation =
            gd.status === 'no_helmet' ? (track.consecutiveViolation || 0) + 1 : 0;
        }
        matchedTracks.add(tid);
        const track = this.tracks.get(tid);
        const isVio = gd.status === 'no_helmet';
        const isUncertain = gd.status !== 'helmet' && gd.status !== 'no_helmet';

        const out = {
          ...gd,
          track_id: tid,
          consecutive_violation: track.consecutiveViolation,
        };
        trackedDetections.push(out);

        if (!isUncertain) {
          const stateLabel = isVio ? 'no_helmet' : 'helmet';
          if (
            !track.countedAsPerson ||
            (track.countedState !== stateLabel && stateLabel === 'no_helmet')
          ) {
            track.countedAsPerson = true;
            track.countedState = stateLabel;
            newEventTracks.push(out);
          }
        }
      }
    }

    return { trackedDetections, newEventTracks };
  }

  shouldQueryGemini(sig, mediaPipeCount, currentDetections, nowMs) {
    if (this.geminiInFlight) return false;
    if (nowMs < this.geminiBackoffUntilMs) return false;
    if (this.geminiConfigured === false && nowMs - this.lastGeminiTsMs < 30_000) {
      return false;
    }

    const elapsed = nowMs - this.lastGeminiTsMs;
    if (this.lastGeminiTsMs === 0) return true;

    const countChanged = mediaPipeCount !== this.lastMediaPipeCount;
    if (countChanged && elapsed >= 650) return true;

    const diff = signatureDiff(sig, this.lastFrameSig);
    if (diff >= GEMINI_FRAME_DIFF_THRESHOLD && elapsed >= GEMINI_MIN_CHANGE_INTERVAL_MS) {
      return true;
    }

    const hasUncertain = currentDetections.some((d) => d.is_uncertain);
    if (hasUncertain && elapsed >= GEMINI_UNCERTAIN_RETRY_MS) {
      return true;
    }

    if (mediaPipeCount === 0 && currentDetections.length === 0) {
      return elapsed >= GEMINI_EMPTY_RECHECK_MS;
    }

    return elapsed >= GEMINI_STATIC_RECHECK_MS;
  }

  canTriggerViolation(tid, box, nowSec, cooldownSeconds) {
    const track = this.tracks.get(tid);
    if (!track) return false;
    if (nowSec - track.lastViolationLogged < cooldownSeconds) return false;
    const cx = (box.x1 + box.x2) / 2;
    const cy = (box.y1 + box.y2) / 2;
    for (const prev of this.recentViolationZones) {
      if (nowSec - prev.ts >= cooldownSeconds) continue;
      const pcx = (prev.box.x1 + prev.box.x2) / 2;
      const pcy = (prev.box.y1 + prev.box.y2) / 2;
      if (boxIou(box, prev.box) > 0.25 || Math.hypot(cx - pcx, cy - pcy) < 0.22) {
        return false;
      }
    }
    return true;
  }

  markViolationLogged(tid, box, nowSec) {
    const track = this.tracks.get(tid);
    if (track) {
      track.lastViolationLogged = nowSec;
    }
    this.recentViolationZones.push({ ts: nowSec, box });
  }
}

const _cameraTrackers = new Map();

function getTracker(cameraKey) {
  let tracker = _cameraTrackers.get(cameraKey);
  if (!tracker) {
    tracker = new BrowserCameraTracker();
    _cameraTrackers.set(cameraKey, tracker);
  }
  return tracker;
}

export function resetBrowserTrackers() {
  _cameraTrackers.clear();
}

async function resolveCanvasFromPayload(payload) {
  if (
    payload?.source_canvas &&
    payload.source_canvas.width > 0 &&
    payload.source_canvas.height > 0
  ) {
    return payload.source_canvas;
  }

  const dataUrl = String(payload?.image_base64 || '');
  if (!dataUrl) {
    throw new Error('No camera image data available for detection.');
  }

  const img = new Image();
  await new Promise((resolve, reject) => {
    img.onload = resolve;
    img.onerror = () => reject(new Error('Invalid or unreadable camera frame.'));
    img.src = dataUrl;
  });

  const canvas = document.createElement('canvas');
  canvas.width = img.naturalWidth || img.width || 640;
  canvas.height = img.naturalHeight || img.height || 480;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
  return canvas;
}

function detectHeadBoxesOnCanvas(canvas) {
  const w = Math.max(1, canvas.width);
  const h = Math.max(1, canvas.height);
  const headBoxes = [];

  if (_faceDetector) {
    const faceResult = _faceDetector.detect(canvas);
    const faces = faceResult?.detections || [];
    for (const det of faces) {
      const bb = det.boundingBox;
      if (!bb || bb.width <= 4 || bb.height <= 4) continue;
      const cand = {
        x1: clamp01((bb.originX - 0.16 * bb.width) / w),
        y1: clamp01((bb.originY - 0.50 * bb.height) / h),
        x2: clamp01((bb.originX + 1.16 * bb.width) / w),
        y2: clamp01((bb.originY + 1.00 * bb.height) / h),
      };
      if (!headBoxes.some((existing) => boxIou(cand, existing) > 0.35)) {
        headBoxes.push(cand);
      }
    }
  }

  // Catch persons whose faces are small, far away, side-profile, or obscured by helmets
  if (_objectDetector) {
    const objResult = _objectDetector.detect(canvas);
    const objects = objResult?.detections || [];
    for (const det of objects) {
      const cat = det.categories?.[0];
      if (!cat || String(cat.categoryName || '').toLowerCase() !== 'person') continue;
      const bb = det.boundingBox;
      if (!bb || bb.width <= 8 || bb.height <= 16) continue;

      const px1 = clamp01(bb.originX / w);
      const py1 = clamp01(bb.originY / h);
      const px2 = clamp01((bb.originX + bb.width) / w);
      const py2 = clamp01((bb.originY + bb.height) / h);
      const pw = Math.max(0.02, px2 - px1);
      const ph = Math.max(0.04, py2 - py1);

      const hasOverlappingFace = headBoxes.some((hb) => {
        const cx = (hb.x1 + hb.x2) / 2;
        const cy = (hb.y1 + hb.y2) / 2;
        return (
          cx >= px1 - 0.05 &&
          cx <= px2 + 0.05 &&
          cy >= py1 - 0.05 &&
          cy <= py1 + 0.55 * ph
        );
      });
      if (hasOverlappingFace) continue;

      const cand = {
        x1: clamp01(px1 + 0.18 * pw),
        y1: clamp01(py1),
        x2: clamp01(px1 + 0.82 * pw),
        y2: clamp01(py1 + Math.min(0.32 * ph, Math.max(0.14, 0.28 * ph))),
      };
      if (!headBoxes.some((existing) => boxIou(cand, existing) > 0.35)) {
        headBoxes.push(cand);
      }
    }
  }

  return headBoxes;
}

export async function renderAnnotatedJpegBlob(sourceCanvas, detections, bannerText, quality = 0.92) {
  const w = Math.max(1, sourceCanvas.width);
  const h = Math.max(1, sourceCanvas.height);

  const outCanvas = document.createElement('canvas');
  outCanvas.width = w;
  outCanvas.height = h;
  const ctx = outCanvas.getContext('2d');
  ctx.drawImage(sourceCanvas, 0, 0, w, h);

  detections.forEach((det) => {
    const x1 = det.x1 * w;
    const y1 = det.y1 * h;
    const bw = Math.max(8, (det.x2 - det.x1) * w);
    const bh = Math.max(8, (det.y2 - det.y1) * h);
    const isUncertain = Boolean(det.is_uncertain) || det.status === 'uncertain';
    const isVio = !isUncertain && Boolean(det.is_violation);

    const color = isUncertain ? '#F59E0B' : isVio ? '#EF4444' : '#10B981';
    const tint = isUncertain
      ? 'rgba(245, 158, 11, 0.14)'
      : isVio
        ? 'rgba(239, 68, 68, 0.12)'
        : 'rgba(16, 185, 129, 0.10)';

    ctx.fillStyle = tint;
    ctx.fillRect(x1, y1, bw, bh);

    ctx.strokeStyle = color;
    ctx.lineWidth = Math.max(2.5, Math.round(w / 240));
    ctx.strokeRect(x1, y1, bw, bh);

    const fontPx = Math.max(12, Math.round(w / 46));
    ctx.font = `700 ${fontPx}px Inter, system-ui, sans-serif`;
    const pct = Number(det.confidence_pct || 0);
    const labelTxt = pct > 0 ? `${det.label} ${pct.toFixed(1)}%` : det.label;
    const metrics = ctx.measureText(labelTxt);
    const padX = 7;
    const pillH = fontPx + 10;
    const pillW = Math.min(w - x1, metrics.width + padX * 2);
    const ty = y1 - pillH >= 28 ? y1 - pillH : Math.min(h - pillH, y1);

    ctx.fillStyle = color;
    ctx.fillRect(x1, ty, pillW, pillH);
    ctx.fillStyle = isUncertain ? '#111827' : '#FFFFFF';
    ctx.textBaseline = 'middle';
    ctx.fillText(labelTxt, x1 + padX, ty + pillH / 2);
  });

  if (bannerText) {
    ctx.fillStyle = 'rgba(11, 20, 38, 0.85)';
    ctx.fillRect(0, 0, w, 28);
    ctx.fillStyle = '#F8FAFC';
    ctx.font = '600 12px Inter, system-ui, sans-serif';
    ctx.textBaseline = 'middle';
    ctx.fillText(bannerText, 10, 14);
  }

  return new Promise((resolve, reject) => {
    outCanvas.toBlob(
      (blob) => {
        if (!blob) {
          reject(new Error('Failed to encode annotated JPEG frame.'));
          return;
        }
        resolve(blob);
      },
      'image/jpeg',
      quality
    );
  });
}

/**
 * Runs real-time MediaPipe tracking and schedules non-blocking Gemini Vision API
 * classification via the supplied `classifyWithGemini` server callback.
 */
export async function runBrowserFrameAnalysis(
  payload,
  settings,
  userId = 'anon',
  options = {}
) {
  const { classifyWithGemini = null, forceGemini = false } = options;

  const readyState = await ensureBrowserVisionReady();
  if (!readyState.ready) {
    throw new Error(readyState.error || 'Browser vision runtime failed to initialize.');
  }

  const rawCanvas = await resolveCanvasFromPayload(payload);
  const t0 = performance.now();
  const { sig, meanLuma } = computeFrameSignature(rawCanvas);
  const enhancedCanvas = prepareEnhancedCanvas(rawCanvas, meanLuma);

  const headBoxes = detectHeadBoxesOnCanvas(enhancedCanvas);
  const nowMs = Date.now();
  const nowSec = nowMs / 1000;
  const tracker = getTracker(`${userId}:${payload?.camera_id || 'cam_browser_default'}`);
  const cooldownSeconds = Number(settings?.cooldown_seconds ?? 30);

  // Force synchronous Gemini call on Photo Capture for peak accuracy
  let preferGeminiOnly = false;
  if (forceGemini && typeof classifyWithGemini === 'function') {
    const imageBase64 = encodeCanvasForGemini(enhancedCanvas, 768, 0.85);
    const apiStart = performance.now();
    try {
      const geminiResp = await classifyWithGemini({
        camera_id: payload?.camera_id || 'cam_browser_default',
        camera_name: payload?.camera_name || 'Primary Webcam',
        zone: payload?.zone || 'Local Workstation',
        image_base64: imageBase64,
        hint_count: headBoxes.length,
        confidence_threshold: Math.max(0.45, Number(settings?.confidence_threshold ?? 0.5)),
      });
      tracker.lastGeminiLatencyMs = Math.round(performance.now() - apiStart);
      tracker.lastGeminiTsMs = nowMs;
      tracker.lastFrameSig = sig;
      tracker.lastMediaPipeCount = headBoxes.length;
      if (geminiResp?.configured === false) {
        tracker.geminiConfigured = false;
        tracker.geminiLastError = geminiResp.error || 'GEMINI_API_KEY not configured on server.';
      } else if (geminiResp?.ok) {
        tracker.lastGeminiModel = geminiResp.model || '';
        tracker.applyGeminiResults(geminiResp.detections || [], nowMs);
        preferGeminiOnly = true;
      } else if (geminiResp?.error) {
        tracker.geminiLastError = geminiResp.error;
      }
    } catch (err) {
      tracker.geminiLastError = err?.message || 'Gemini Vision request failed.';
    }
  }

  let { trackedDetections, newEventTracks } = tracker.buildTrackedDetections(
    preferGeminiOnly ? [] : headBoxes,
    nowSec,
    nowMs,
    cooldownSeconds
  );

  // Non-blocking background Gemini Vision scheduling during live video stream
  if (
    !forceGemini &&
    typeof classifyWithGemini === 'function' &&
    tracker.shouldQueryGemini(sig, headBoxes.length, trackedDetections, nowMs)
  ) {
    tracker.geminiInFlight = true;
    tracker.lastGeminiTsMs = nowMs;
    tracker.lastFrameSig = sig;
    tracker.lastMediaPipeCount = headBoxes.length;
    const imageBase64 = encodeCanvasForGemini(enhancedCanvas, 640, 0.78);
    const apiStart = performance.now();

    classifyWithGemini({
      camera_id: payload?.camera_id || 'cam_browser_default',
      camera_name: payload?.camera_name || 'Primary Webcam',
      zone: payload?.zone || 'Local Workstation',
      image_base64: imageBase64,
      hint_count: headBoxes.length,
      confidence_threshold: Math.max(0.45, Number(settings?.confidence_threshold ?? 0.5)),
    })
      .then((geminiResp) => {
        const doneAt = Date.now();
        tracker.lastGeminiLatencyMs = Math.round(performance.now() - apiStart);
        if (geminiResp?.configured === false) {
          tracker.geminiConfigured = false;
          tracker.geminiLastError =
            geminiResp.error || 'GEMINI_API_KEY not configured on server.';
          return;
        }
        if (geminiResp?.ok) {
          tracker.lastGeminiModel = geminiResp.model || '';
          tracker.applyGeminiResults(geminiResp.detections || [], doneAt);
          return;
        }
        tracker.geminiLastError = geminiResp?.error || 'Gemini Vision request failed.';
        if (geminiResp?.status === 429) {
          const waitSec = Number(geminiResp.retryAfter || 6);
          tracker.geminiBackoffUntilMs = doneAt + Math.max(4000, waitSec * 1000);
        }
      })
      .catch((err) => {
        tracker.geminiLastError = err?.message || 'Unable to reach Gemini Vision endpoint.';
      })
      .finally(() => {
        tracker.geminiInFlight = false;
      });
  }

  const inferenceMs = Math.round((performance.now() - t0) * 10) / 10;
  const helmetsNow = trackedDetections.filter((d) => d.status === 'helmet').length;
  const noHelmetsNow = trackedDetections.filter((d) => d.status === 'no_helmet').length;
  const uncertainNow = trackedDetections.filter((d) => d.is_uncertain).length;

  return {
    sourceCanvas: rawCanvas,
    tracker,
    nowSec,
    detections: trackedDetections,
    newEventTracks,
    persons: trackedDetections.length,
    helmets: helmetsNow,
    no_helmets: noHelmetsNow,
    uncertain: uncertainNow,
    inference_ms: inferenceMs,
    gemini_latency_ms: tracker.lastGeminiLatencyMs,
    gemini_model: tracker.lastGeminiModel,
    gemini_configured: tracker.geminiConfigured,
    gemini_error: tracker.geminiLastError,
    active_engine:
      tracker.geminiConfigured === true ? 'gemini_vision' : 'browser_mediapipe',
  };
}
