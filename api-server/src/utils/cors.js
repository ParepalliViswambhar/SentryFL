/**
 * Shared CORS origin helper for HTTP API and Socket.IO WebSocket server.
 * Supports comma-separated origins (e.g. "http://localhost,https://localhost")
 * or "*" wildcard.
 */

function getCorsOptions() {
  const raw = process.env.CORS_ORIGIN;
  if (!raw) {
    return {
      origin: ['http://localhost:5173', 'http://localhost', 'https://localhost', 'http://127.0.0.1'],
      credentials: true,
    };
  }
  const trimmed = raw.trim();
  if (trimmed === '*') {
    return { origin: true, credentials: true };
  }
  const allowed = trimmed
    .split(',')
    .map((item) => item.trim())
    .filter(Boolean);
  if (allowed.length === 1) {
    return { origin: allowed[0], credentials: true };
  }
  return {
    origin(origin, callback) {
      if (!origin || allowed.includes(origin)) {
        return callback(null, true);
      }
      return callback(new Error(`Origin ${origin} not allowed by CORS`), false);
    },
    credentials: true,
  };
}

module.exports = { getCorsOptions };
