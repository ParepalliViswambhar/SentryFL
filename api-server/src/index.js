/**
 * SentryFL API Server
 * Entry point for the Node.js + Express middleware server
 */

const express = require('express');
const helmet = require('helmet');
const cors = require('cors');
const morgan = require('morgan');
const rateLimit = require('express-rate-limit');
const http = require('http');
require('dotenv').config();

const { notFoundHandler, errorHandler } = require('./middleware/errorHandler');
const WebSocketServer = require('./websocket');
const db = require('./db/connection');
const { seedDefaultAdmin } = require('./services/userService');
const { getCorsOptions } = require('./utils/cors');
const {
  cleanupExpiredExperiments,
  startExpiredExperimentCleanupScheduler,
  stopExpiredExperimentCleanupScheduler,
} = require('./services/experimentCleanupService');

const app = express();
// Trust the immediate reverse proxy (nginx) so rate limiting tracks real client IPs via X-Forwarded-For.
app.set('trust proxy', 1);
const server = http.createServer(app);
const PORT = process.env.PORT || 3000;

// Rate limiting middleware - keep strict defaults in test env while allowing active dashboard polling in live deployments
const isTestEnv = process.env.NODE_ENV === 'test';
const configuredRateLimitMax = parseInt(process.env.RATE_LIMIT_MAX_REQUESTS, 10);
const limiter = rateLimit({
  windowMs: parseInt(process.env.RATE_LIMIT_WINDOW_MS, 10) || 15 * 60 * 1000, // 15 minutes
  max: isTestEnv
    ? configuredRateLimitMax || 100
    : Math.max(configuredRateLimitMax || 0, 10000),
  skip: (req) => !isTestEnv && (
    req.path === '/health' ||
    req.path === '/api/auth/me' ||
    /^\/api\/experiments\/[^/]+\/status$/.test(req.path)
  ),
  standardHeaders: true, // Return rate limit info in the `RateLimit-*` headers
  legacyHeaders: false, // Disable the `X-RateLimit-*` headers
  message: {
    error: 'Too many requests from this IP, please try again later.',
    retryAfter: '15 minutes',
  },
});

// Middleware
app.use(helmet()); // Security headers
app.use(cors(getCorsOptions()));
app.use(morgan(process.env.LOG_FORMAT || 'combined')); // Request logging
app.use(express.json({ limit: '100mb' })); // JSON body parser with increased limit for model updates
app.use(express.urlencoded({ extended: true, limit: '100mb' })); // URL-encoded body parser
app.use(express.raw({ type: 'application/octet-stream', limit: '100mb' })); // Binary model update parser
app.use(limiter); // Rate limiting

// Health check endpoint
app.get('/health', (req, res) => {
  const dbConnected = db.isConnected();
  res.status(dbConnected ? 200 : 503).json({
    status: dbConnected ? 'healthy' : 'degraded',
    timestamp: new Date().toISOString(),
    service: 'sentryfl-api-server',
    version: process.env.API_VERSION || 'v1',
    database: dbConnected ? 'connected' : 'disconnected',
  });
});

// Root endpoint
app.get('/', (req, res) => {
  res.json({
    message: 'SentryFL API Server',
    version: process.env.API_VERSION || 'v1',
    documentation: '/api/docs',
  });
});

// Mount API routes
const authRouter = require('./routes/auth');
const experimentsRouter = require('./routes/experiments');
const configsRouter = require('./routes/configs');
const internalRouter = require('./routes/internal');
const adminRouter = require('./routes/admin');
const miaReportsRouter = require('./routes/miaReports');
const feedbackRouter = require('./routes/feedback');
app.use('/api/auth', authRouter);
app.use('/api/experiments', experimentsRouter);
app.use('/api/configs', configsRouter);
app.use('/api/admin', adminRouter);
app.use('/api/mia-reports', miaReportsRouter);
app.use('/api/feedback', feedbackRouter);
app.use('/internal', internalRouter);

// Initialize WebSocket server
const wsServer = new WebSocketServer(server);
app.locals.wsServer = wsServer;

console.info('WebSocket server initialized');

// 404 handler - must be after all routes
app.use(notFoundHandler);

// Global error handler - must be last middleware
app.use(errorHandler);

// Start server (connect to PostgreSQL first). Tests manage their own connection
// via src/test/setup.js, so skip startup there.
async function start() {
  try {
     await db.connect(); // Connect to PostgreSQL
     console.info(`🗄️  Connected to PostgreSQL (${db.getDatabaseUrl()})`);
    await seedDefaultAdmin();
  } catch (err) {
     console.error('❌ Failed to connect to PostgreSQL:', err.message);
    process.exit(1);
  }

  const cleanupOpts = {
    experimentCache: experimentsRouter.experimentCache,
    invalidateCaches: () => experimentsRouter.experimentCache?.flushAll?.(),
    wsServer,
  };
  cleanupExpiredExperiments({ ...cleanupOpts, force: true }).catch((err) => {
    console.warn('Initial expired experiment cleanup error:', err.message);
  });
  startExpiredExperimentCleanupScheduler(cleanupOpts);

  server.listen(PORT, () => {
    console.info(`🚀 SentryFL API Server running on port ${PORT}`);
    console.info(`📝 Environment: ${process.env.NODE_ENV || 'development'}`);
    console.info(`🔗 Python Backend: ${process.env.PYTHON_BACKEND_URL || 'http://localhost:5000'}`);
    console.info(`🔌 WebSocket server listening on port ${PORT}`);
  });
}

// Graceful shutdown
async function shutdown(signal) {
  console.info(`\n${signal} received, shutting down gracefully...`);
  const forceExitTimer = setTimeout(() => process.exit(1), 5000);
  if (typeof forceExitTimer.unref === 'function') forceExitTimer.unref();
  try {
    wsServer.io.close();
  } catch (err) {
    // Ignore socket close error during shutdown
  }
  try {
    stopExpiredExperimentCleanupScheduler();
    experimentsRouter.experimentCache?.close?.();
    require('./services/cacheService').cache?.close?.();
  } catch (err) {
    // Ignore cache timer cleanup errors
  }
  await new Promise((resolve) => server.close(() => resolve()));
  await db.disconnect();
  process.exit(0);
}

if (process.env.NODE_ENV !== 'test') {
  start();
  process.on('SIGTERM', () => shutdown('SIGTERM'));
  process.on('SIGINT', () => shutdown('SIGINT'));
}

module.exports = { app, server, wsServer };
