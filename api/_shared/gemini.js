/**
 * Shared server-only helpers for VISTA Gemini Vision API serverless functions.
 * Reads GEMINI_API_KEY exclusively from server environment variables.
 */

const ALLOWED_ORIGINS = new Set([
  'https://vista-eta-nine.vercel.app',
  'http://localhost:3000',
  'http://127.0.0.1:3000',
  'http://localhost:4173',
  'http://127.0.0.1:4173',
]);

const DEFAULT_PRIMARY_MODEL = 'gemini-flash-lite-latest';
const FALLBACK_MODELS = ['gemini-flash-lite-latest', 'gemini-3.1-flash-lite', 'gemini-3.5-flash-lite'];
const MAX_IMAGE_BYTES = 2.5 * 1024 * 1024;
const ALLOWED_MIME_TYPES = new Set(['image/jpeg', 'image/png', 'image/webp']);
const MIN_USER_INTERVAL_MS = 450;

const _tokenCache = new Map();
const _rateLimiter = new Map();

export const HELMET_RESPONSE_SCHEMA = {
  type: 'OBJECT',
  properties: {
    people: {
      type: 'ARRAY',
      items: {
        type: 'OBJECT',
        properties: {
          classification: {
            type: 'STRING',
            enum: ['helmet_detected', 'no_helmet_detected', 'uncertain'],
          },
          confidence: { type: 'NUMBER' },
          helmet_color: { type: 'STRING' },
          reason: { type: 'STRING' },
          box_2d: {
            type: 'ARRAY',
            items: { type: 'INTEGER' },
          },
        },
        required: ['classification', 'confidence', 'helmet_color', 'reason', 'box_2d'],
      },
    },
  },
  required: ['people'],
};

export const HELMET_SYSTEM_PROMPT = [
  'You are an expert industrial & road safety computer vision inspector specializing in real-time helmet detection.',
  'Inspect EVERY visible person in the image simultaneously — foreground, background, indoor webcam, outdoor CCTV, side profile, facing away, dim lighting, harsh backlight, and distant workers.',
  'For each person, tightly locate ONLY their head/helmet region as box_2d = [ymin, xmin, ymax, xmax] normalized as integers 0..1000.',
  'Classify decisively based on visible evidence:',
  '- "helmet_detected": ANY protective helmet or hard hat of ANY color (black, matte black, white, yellow, red, blue, orange, green, grey, pink, silver, multi-color), including motorcycle helmets (full-face, open-face, half-shell, visor up or down), cycling helmets, climbing helmets, bump caps, and construction hard hats — even if worn indoors in front of a webcam or under dim lighting.',
  '- "no_helmet_detected": Clearly bare head, visible hair/scalp, bald head, baseball cap, beanie, knit hat, hoodie, scarf, turban, sun hat, or headphones with NO rigid protective helmet shell.',
  '- "uncertain": ONLY if the head is severely cropped out, extremely motion-blurred into unrecognizable pixels, heavily blocked by a foreground object, or genuinely impossible to tell whether it is a hard shell helmet or a soft cap.',
  'Do NOT mark a clearly visible helmet as "uncertain" just because it is dark-colored, indoors, slightly tilted, or partially backlit — classify it as "helmet_detected".',
  'Keep helmet_color short (e.g. "black", "yellow", "white", "red", "blue", "none", "unknown") and reason factual under 10 words.',
  'If no person is visible, return {"people": []}.',
].join('\n');

export function applyCors(req, res) {
  const origin = req.headers?.origin || '';
  if (origin && (ALLOWED_ORIGINS.has(origin) || origin.endsWith('.vercel.app'))) {
    res.setHeader('Access-Control-Allow-Origin', origin);
    res.setHeader('Vary', 'Origin');
  }
  res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type, Authorization');
  if (req.method === 'OPTIONS') {
    res.status(204).end();
    return true;
  }
  return false;
}

export function getGeminiConfig() {
  const apiKey = String(process.env.GEMINI_API_KEY || '').trim();
  const preferredModel = String(process.env.GEMINI_MODEL || DEFAULT_PRIMARY_MODEL).trim();
  const models = Array.from(new Set([preferredModel || DEFAULT_PRIMARY_MODEL, ...FALLBACK_MODELS]));
  return {
    configured: Boolean(apiKey),
    apiKey,
    model: models[0],
    models,
  };
}

function getSupabaseServerConfig() {
  const url = String(process.env.SUPABASE_URL || process.env.VITE_SUPABASE_URL || '')
    .trim()
    .replace(/\/+$/, '');
  const key = String(
    process.env.SUPABASE_PUBLISHABLE_KEY ||
      process.env.VITE_SUPABASE_PUBLISHABLE_KEY ||
      process.env.SUPABASE_ANON_KEY ||
      ''
  ).trim();
  return { url, key };
}

export async function verifySupabaseCaller(req) {
  const authHeader = String(req.headers?.authorization || '');
  const match = authHeader.match(/^Bearer\s+(.+)$/i);
  const token = match ? match[1].trim() : '';
  if (!token) {
    return { ok: false, status: 401, error: 'Authentication required.' };
  }

  const now = Date.now();
  const cached = _tokenCache.get(token);
  if (cached && cached.expiresAt > now) {
    return { ok: true, userId: cached.userId };
  }

  const { url, key } = getSupabaseServerConfig();
  if (!url || !key) {
    return { ok: false, status: 500, error: 'Server Supabase configuration is missing.' };
  }

  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 6000);
    const resp = await fetch(`${url}/auth/v1/user`, {
      method: 'GET',
      headers: {
        apikey: key,
        Authorization: `Bearer ${token}`,
      },
      signal: controller.signal,
    });
    clearTimeout(timer);

    if (!resp.ok) {
      return { ok: false, status: 401, error: 'Invalid or expired session token.' };
    }
    const user = await resp.json();
    if (!user?.id) {
      return { ok: false, status: 401, error: 'Unable to verify authenticated user.' };
    }

    if (_tokenCache.size >= 500) {
      _tokenCache.clear();
    }
    _tokenCache.set(token, { userId: String(user.id), expiresAt: now + 60_000 });
    return { ok: true, userId: String(user.id) };
  } catch {
    return { ok: false, status: 503, error: 'Unable to validate authentication token right now.' };
  }
}

export function checkUserRateLimit(userId) {
  const now = Date.now();
  const last = _rateLimiter.get(userId) || 0;
  if (now - last < MIN_USER_INTERVAL_MS) {
    return { allowed: false, retryAfterMs: MIN_USER_INTERVAL_MS - (now - last) };
  }
  if (_rateLimiter.size >= 1000) {
    _rateLimiter.clear();
  }
  _rateLimiter.set(userId, now);
  return { allowed: true, retryAfterMs: 0 };
}

export function parseImageInput(imageBase64) {
  const raw = String(imageBase64 || '').trim();
  if (!raw) return { error: 'Image payload is required.' };

  let mimeType = 'image/jpeg';
  let b64Data = raw;

  const dataUrlMatch = raw.match(/^data:([^;]+);base64,(.+)$/s);
  if (dataUrlMatch) {
    mimeType = dataUrlMatch[1].trim().toLowerCase();
    b64Data = dataUrlMatch[2].trim();
  }

  if (!ALLOWED_MIME_TYPES.has(mimeType)) {
    return { error: 'Unsupported image MIME type. Use JPEG, PNG, or WebP.' };
  }

  // Approximate decoded byte length from base64 length
  const estimatedBytes = Math.floor((b64Data.length * 3) / 4);
  if (estimatedBytes < 64) {
    return { error: 'Image frame is empty or corrupted.' };
  }
  if (estimatedBytes > MAX_IMAGE_BYTES) {
    return { error: 'Image payload exceeds 2.5 MB limit.' };
  }

  return { mimeType, b64Data };
}

function clamp01(v) {
  return Math.max(0, Math.min(1, v));
}

function boxIou(a, b) {
  const ix1 = Math.max(a.x1, b.x1);
  const iy1 = Math.max(a.y1, b.y1);
  const ix2 = Math.min(a.x2, b.x2);
  const iy2 = Math.min(a.y2, b.y2);
  const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
  if (inter <= 0) return 0;
  const areaA = Math.max(1e-6, (a.x2 - a.x1) * (a.y2 - a.y1));
  const areaB = Math.max(1e-6, (b.x2 - b.x1) * (b.y2 - b.y1));
  return inter / (areaA + areaB - inter);
}

export function normalizeGeminiDetections(people, uncertainThreshold = 0.5) {
  const threshold = Math.max(0.4, Math.min(0.85, Number(uncertainThreshold) || 0.5));
  const items = [];

  for (const person of Array.isArray(people) ? people : []) {
    const rawBox = Array.isArray(person?.box_2d) ? person.box_2d : null;
    if (!rawBox || rawBox.length !== 4) continue;

    let [ymin, xmin, ymax, xmax] = rawBox.map((n) => Number(n));
    if (![ymin, xmin, ymax, xmax].every((n) => Number.isFinite(n))) continue;

    // Normalize 0..1000 scale (tolerate already-normalized 0..1 defensively)
    const isUnitScale = Math.max(ymin, xmin, ymax, xmax) <= 1.05;
    if (!isUnitScale) {
      ymin /= 1000;
      xmin /= 1000;
      ymax /= 1000;
      xmax /= 1000;
    }

    const x1 = clamp01(Math.min(xmin, xmax));
    const y1 = clamp01(Math.min(ymin, ymax));
    const x2 = clamp01(Math.max(xmin, xmax));
    const y2 = clamp01(Math.max(ymin, ymax));
    if (x2 - x1 < 0.015 || y2 - y1 < 0.015) continue;

    const conf = clamp01(Number(person?.confidence ?? 0));
    const rawCls = String(person?.classification || 'uncertain').trim().toLowerCase();

    let status = 'uncertain';
    let label = 'Uncertain';
    let isViolation = false;
    let isUncertain = true;

    if (rawCls === 'helmet_detected' && conf >= threshold) {
      status = 'helmet';
      label = 'Helmet Detected';
      isViolation = false;
      isUncertain = false;
    } else if (rawCls === 'no_helmet_detected' && conf >= threshold) {
      status = 'no_helmet';
      label = 'No Helmet Detected';
      isViolation = true;
      isUncertain = false;
    }

    items.push({
      x1: Math.round(x1 * 10000) / 10000,
      y1: Math.round(y1 * 10000) / 10000,
      x2: Math.round(x2 * 10000) / 10000,
      y2: Math.round(y2 * 10000) / 10000,
      status,
      label,
      raw_class: rawCls,
      is_violation: isViolation,
      is_uncertain: isUncertain,
      confidence: Math.round(conf * 10000) / 10000,
      confidence_pct: Math.round(conf * 1000) / 10,
      helmet_color: String(person?.helmet_color || 'unknown').slice(0, 32),
      reason: String(person?.reason || '').slice(0, 120),
    });
  }

  // Deduplicate overlapping detections (keep highest confidence)
  items.sort((a, b) => b.confidence - a.confidence);
  const kept = [];
  for (const cand of items) {
    if (!kept.some((existing) => boxIou(cand, existing) > 0.55)) {
      kept.push(cand);
    }
  }
  return kept;
}

export async function callGeminiHelmetApi({
  apiKey,
  models,
  mimeType,
  b64Data,
  hintCount = 0,
  uncertainThreshold = 0.58,
}) {
  const hintLine =
    Number(hintCount) > 0
      ? `Note: Local tracker currently sees approximately ${Math.min(20, Math.round(hintCount))} person(s), but inspect the ENTIRE frame for any additional or distant workers.`
      : 'Inspect the entire frame carefully for any visible persons at any distance or angle.';

  const buildPayload = (includeThinkingConfig) => {
    const generationConfig = {
      responseMimeType: 'application/json',
      responseSchema: HELMET_RESPONSE_SCHEMA,
      temperature: 0.1,
      maxOutputTokens: 1024,
    };
    if (includeThinkingConfig) {
      generationConfig.thinkingConfig = { thinkingLevel: 'minimal' };
    }
    return {
      systemInstruction: { parts: [{ text: HELMET_SYSTEM_PROMPT }] },
      contents: [
        {
          role: 'user',
          parts: [
            { text: `${hintLine}\nDetect all visible people and classify each head/helmet region.` },
            { inlineData: { mimeType, data: b64Data } },
          ],
        },
      ],
      generationConfig,
    };
  };

  let lastError = null;
  let lastStatus = 502;
  let retryAfter = null;

  for (const model of models) {
    for (const useThinkingCfg of [true, false]) {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 8500);
      try {
        const resp = await fetch(
          `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(
            model
          )}:generateContent`,
          {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
              'x-goog-api-key': apiKey,
            },
            body: JSON.stringify(buildPayload(useThinkingCfg)),
            signal: controller.signal,
          }
        );
        clearTimeout(timer);

        if (!resp.ok) {
          const errText = await resp.text().catch(() => '');
          lastStatus = resp.status;
          const lower = errText.toLowerCase();

          if (resp.status === 401 || resp.status === 403) {
            return {
              ok: false,
              status: 502,
              error: 'Gemini API key was rejected by Google AI. Verify GEMINI_API_KEY in server environment variables.',
            };
          }
          if (resp.status === 400 && useThinkingCfg && lower.includes('thinking')) {
            continue;
          }
          if (resp.status === 429) {
            retryAfter = resp.headers.get('retry-after') || '5';
            lastError = 'Gemini API rate limit reached on model ' + model + '.';
            break; // try backup model before surfacing 429
          }
          if (
            resp.status === 404 ||
            resp.status === 500 ||
            resp.status === 502 ||
            resp.status === 503 ||
            resp.status === 504 ||
            lower.includes('not found') ||
            lower.includes('not supported') ||
            lower.includes('overload')
          ) {
            lastError = `Gemini model '${model}' temporarily unavailable (HTTP ${resp.status}).`;
            break; // fail over to next backup model immediately
          }
          lastError = `Gemini API error (HTTP ${resp.status}).`;
          break;
        }

        const data = await resp.json();
        const text =
          data?.candidates?.[0]?.content?.parts
            ?.map((p) => (typeof p?.text === 'string' ? p.text : ''))
            .join('')
            .trim() || '';

        if (!text) {
          lastError = 'Gemini Vision returned an empty response.';
          lastStatus = 502;
          break;
        }

        let parsed;
        try {
          parsed = JSON.parse(text);
        } catch {
          const start = text.indexOf('{');
          const end = text.lastIndexOf('}');
          if (start >= 0 && end > start) {
            parsed = JSON.parse(text.slice(start, end + 1));
          } else {
            throw new Error('Malformed JSON response from Gemini Vision.');
          }
        }

        const detections = normalizeGeminiDetections(parsed?.people, uncertainThreshold);
        return {
          ok: true,
          model,
          detections,
        };
      } catch (err) {
        clearTimeout(timer);
        if (err?.name === 'AbortError') {
          lastStatus = 504;
          lastError = 'Gemini Vision request timed out.';
        } else {
          lastStatus = 502;
          lastError = err?.message || 'Failed to call Gemini Vision API.';
        }
        break;
      }
    }
  }

  return {
    ok: false,
    status: lastStatus,
    error: lastError || 'Gemini Vision detection failed.',
    retryAfter,
  };
}
