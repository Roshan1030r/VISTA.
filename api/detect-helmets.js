import {
  applyCors,
  callGeminiHelmetApi,
  checkUserRateLimit,
  getGeminiConfig,
  parseImageInput,
  verifySupabaseCaller,
} from './_shared/gemini.js';

/**
 * POST /api/detect-helmets
 * Authenticated server-side proxy calling Gemini Vision API for multi-person
 * Helmet Detected / No Helmet Detected / Uncertain classification.
 */
export default async function handler(req, res) {
  if (applyCors(req, res)) return;
  res.setHeader('Cache-Control', 'no-store');

  if (req.method !== 'POST') {
    res.status(405).json({ error: 'Method not allowed.' });
    return;
  }

  const auth = await verifySupabaseCaller(req);
  if (!auth.ok) {
    res.status(auth.status).json({ error: auth.error });
    return;
  }

  const cfg = getGeminiConfig();
  if (!cfg.configured) {
    res.status(503).json({
      configured: false,
      error:
        'GEMINI_API_KEY is not configured on the server. Set GEMINI_API_KEY in Vercel Project Environment Variables (no VITE_ prefix).',
      detections: [],
    });
    return;
  }

  const rate = checkUserRateLimit(auth.userId);
  if (!rate.allowed) {
    res.setHeader('Retry-After', String(Math.ceil(rate.retryAfterMs / 1000)));
    res.status(429).json({
      error: 'Too many detection requests. Please wait briefly.',
      retry_after_ms: rate.retryAfterMs,
    });
    return;
  }

  let body = req.body;
  if (typeof body === 'string') {
    try {
      body = JSON.parse(body);
    } catch {
      res.status(400).json({ error: 'Invalid JSON request body.' });
      return;
    }
  }
  if (!body || typeof body !== 'object') {
    res.status(400).json({ error: 'Request body must be a JSON object.' });
    return;
  }

  const parsedImg = parseImageInput(body.image_base64);
  if (parsedImg.error) {
    res.status(400).json({ error: parsedImg.error });
    return;
  }

  const startedAt = Date.now();
  const result = await callGeminiHelmetApi({
    apiKey: cfg.apiKey,
    models: cfg.models,
    mimeType: parsedImg.mimeType,
    b64Data: parsedImg.b64Data,
    hintCount: Number(body.hint_count || 0),
    uncertainThreshold: Number(body.confidence_threshold || 0.58),
  });

  if (!result.ok) {
    if (result.retryAfter) {
      res.setHeader('Retry-After', String(result.retryAfter));
    }
    res.status(result.status || 502).json({
      configured: true,
      error: result.error,
      detections: [],
    });
    return;
  }

  const detections = result.detections;
  const helmets = detections.filter((d) => d.status === 'helmet').length;
  const noHelmets = detections.filter((d) => d.status === 'no_helmet').length;
  const uncertain = detections.filter((d) => d.status === 'uncertain').length;

  res.status(200).json({
    ready: true,
    configured: true,
    active_engine: 'gemini_vision',
    model: result.model,
    inference_ms: Date.now() - startedAt,
    persons: detections.length,
    helmets,
    no_helmets: noHelmets,
    uncertain,
    detections,
  });
}
