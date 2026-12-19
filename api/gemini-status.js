import { applyCors, getGeminiConfig } from './_shared/gemini.js';

/**
 * GET /api/gemini-status
 * Reports whether GEMINI_API_KEY is configured on the server without exposing the key.
 */
export default async function handler(req, res) {
  if (applyCors(req, res)) return;
  if (req.method !== 'GET') {
    res.status(405).json({ error: 'Method not allowed.' });
    return;
  }

  const cfg = getGeminiConfig();
  res.setHeader('Cache-Control', 'no-store');
  res.status(200).json({
    configured: cfg.configured,
    model: cfg.model,
    provider: 'gemini_vision',
    message: cfg.configured
      ? `Gemini Vision (${cfg.model}) is configured on the server.`
      : 'GEMINI_API_KEY is not configured in Vercel environment variables. Add GEMINI_API_KEY (without VITE_ prefix) to enable accurate helmet classification.',
  });
}
