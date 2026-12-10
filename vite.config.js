import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

function resolveBasePath() {
  const raw = process.env.VITE_BASE_PATH || '/';
  const withLeading = raw.startsWith('/') ? raw : `/${raw}`;
  return withLeading.endsWith('/') ? withLeading : `${withLeading}/`;
}

/**
 * Prevents the frontend dev server from serving anything under /backend (such as users.json).
 */
function blockBackendStaticAccess() {
  const guardMiddleware = (req, res, next) => {
    const reqPath = (req.url || '').split('?')[0].toLowerCase();
    if (reqPath.startsWith('/backend')) {
      res.statusCode = 403;
      res.setHeader('Content-Type', 'application/json');
      res.end(JSON.stringify({ detail: 'Access denied' }));
      return;
    }
    next();
  };

  return {
    name: 'block-backend-static-access',
    configureServer(server) {
      server.middlewares.use(guardMiddleware);
    },
    configurePreviewServer(server) {
      server.middlewares.use(guardMiddleware);
    },
  };
}

export default defineConfig({
  base: resolveBasePath(),
  plugins: [react(), blockBackendStaticAccess()],
  server: {
    port: 3000,
    open: false,
    fs: {
      deny: ['.env', '.env.*', 'backend/**'],
    },
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
        ws: true,
      },
    },
  },
  preview: {
    port: 4173,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
        ws: true,
      },
    },
  },
});
