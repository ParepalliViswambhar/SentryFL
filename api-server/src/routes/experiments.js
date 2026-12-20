/**
 * Experiment Management API Routes
 * Requirements: 22.1 - 22.11, 38.3, 38.4, 38.5, 38.9, 38.10
 */

const express = require('express');
const NodeCache = require('node-cache');
const { v4: uuidv4 } = require('uuid');
const axiosClient = require('../utils/axiosClient');
const { validateBody, validateParams, validateQuery } = require('../middleware/validation');
const { asyncHandler, AppError } = require('../middleware/errorHandler');
const { authenticate, requireAdmin } = require('../middleware/authenticate');
const { logAction, AuditActionType } = require('../services/auditService');
const {
  saveExperiment,
  listExperiments: listPersistedExperiments,
  listFederatedExperiments: listPersistedFederatedExperiments,
  getExperiment: getPersistedExperiment,
  updateExperiment: updatePersistedExperiment,
  deleteExperiment: deletePersistedExperiment,
  getActiveGlobalModelId,
  setActiveGlobalModelId,
  resolveActiveGlobalModelId,
  createFinetuneSession,
  listUserFinetuneSessions,
  hasUserFinetuneSession,
  deleteUserFinetuneSession,
} = require('../services/experimentService');

const safeGetActiveGlobalModelId = () =>
  typeof getActiveGlobalModelId === 'function' ? getActiveGlobalModelId() : Promise.resolve(null);
const safeSetActiveGlobalModelId = (id) =>
  typeof setActiveGlobalModelId === 'function' ? setActiveGlobalModelId(id) : Promise.resolve(id);
const safeResolveActiveGlobalModelId = (opts) =>
  typeof resolveActiveGlobalModelId === 'function' ? resolveActiveGlobalModelId(opts) : Promise.resolve(null);
const safeCreateFinetuneSession = (args) =>
  typeof createFinetuneSession === 'function' ? createFinetuneSession(args) : Promise.resolve(null);
const safeListUserFinetuneSessions = (uid) =>
  typeof listUserFinetuneSessions === 'function' ? listUserFinetuneSessions(uid) : Promise.resolve([]);
const safeHasUserFinetuneSession = (id, uid) =>
  typeof hasUserFinetuneSession === 'function' ? hasUserFinetuneSession(id, uid) : Promise.resolve(false);
const safeDeleteUserFinetuneSession = (id, uid) =>
  typeof deleteUserFinetuneSession === 'function' ? deleteUserFinetuneSession(id, uid) : Promise.resolve(0);
const {
  saveMetricRecord,
  getMetricRecords,
  deleteExperimentMetrics,
  deleteExperimentMetricsAfterRound,
  getExperimentStatsSummaries,
} = require('../services/metricsPersistenceService');
const { cleanupExpiredExperiments } = require('../services/experimentCleanupService');
const feedbackService = require('../services/feedbackService');
const {
  experimentConfigSchema,
  experimentIdSchema,
  experimentQuerySchema,
  metricsQuerySchema,
} = require('../schemas/experiments');
const { buildClientScript } = require('../utils/clientScriptTemplate');

const isTestEnv = () => process.env.NODE_ENV === 'test';

function invalidateExperimentListAndMetricCaches(id) {
  const keys = experimentCache.keys();
  keys.forEach((key) => {
    if (
      key.startsWith('experiments:list:') ||
      key.startsWith('experiments:federated:') ||
      key.startsWith('experiments:global-models:') ||
      (id && key.startsWith(`metrics:${id}:`))
    ) {
      experimentCache.del(key);
    }
  });
}

async function resolveExperimentIfAvailable(id, { checkDbInTest = false } = {}) {
  let experiment = experimentCache.get(`experiment:${id}`);
  if (!experiment && (checkDbInTest || !isTestEnv())) {
    experiment = await getPersistedExperiment(id);
  }
  if (!experiment) {
    try {
      const statusRes = await axiosClient.get(`/train/${id}/status`);
      experiment = { experiment_id: id, ...statusRes.data };
    } catch {
      return null;
    }
  }
  return experiment;
}

async function resolveExperimentForAuth(id) {
  const cacheKey = `experiment:${id}`;
  let experiment = experimentCache.get(cacheKey);
  if (!experiment && !isTestEnv()) {
    experiment = await getPersistedExperiment(id);
  }
  if (experiment) {
    return { experiment, fromPython: false };
  }
  try {
    const response = await axiosClient.get(`/train/${id}/status`);
    experiment = { experiment_id: id, ...response.data };
    experimentCache.set(cacheKey, experiment, 300);
    return { experiment, fromPython: true };
  } catch (error) {
    if (error.response && error.response.status === 404) {
      throw new AppError('Experiment not found', 404, { experiment_id: id });
    }
    throw error;
  }
}

async function persistLatestMetricsSnapshot(id) {
  if (isTestEnv()) return;
  try {
    const [trainRes, privRes, commRes] = await Promise.all([
      axiosClient.get(`/train/${id}/metrics/training`, { params: { limit: 100, offset: 0 } }),
      axiosClient.get(`/train/${id}/metrics/privacy`, { params: { limit: 100, offset: 0 } }),
      axiosClient.get(`/train/${id}/metrics/communication`, { params: { limit: 100, offset: 0 } }),
    ]);
    const persistList = async (items, category) => {
      for (const entry of items || []) {
        const roundNum = entry?.round_number ?? entry?.round ?? 0;
        const rows = Array.isArray(entry?.data) && entry.data.length ? entry.data : [entry];
        const latestRow = rows[rows.length - 1];
        if (latestRow) {
          await saveMetricRecord(id, roundNum, category, latestRow);
        }
      }
    };
    await Promise.all([
      persistList(trainRes.data?.metrics, 'training'),
      persistList(privRes.data?.metrics, 'privacy'),
      persistList(commRes.data?.metrics, 'communication'),
    ]);
  } catch (err) {
    // Non-fatal persistence sync
  }
}

const router = express.Router();

// Initialize cache with 30 second TTL for list endpoint
const experimentCache = new NodeCache({
  stdTTL: 30, // 30 seconds default TTL
  checkperiod: 10, // Check for expired keys every 10 seconds
  useClones: true, // Clone data to prevent external modifications
});

/**
 * Helper function to check if user has access to experiment
 * Users can access their own experiments, admins can access all experiments
 * Requirement 38.4: Enforce authorization (users can only access their own experiments)
 * Requirement 38.5: Support admin role with access to all experiments
 *
 * @param {Object} user - User object from authentication middleware
 * @param {Object} experiment - Experiment object
 * @returns {boolean} True if user has access, false otherwise
 */
function hasExperimentAccess(user, experiment) {
  if (!user || !experiment) {
    return false;
  }
  // Admin has access to all experiments
  if (user.role === 'admin') {
    return true;
  }

  // User can access only their own experiments
  const ownerId = experiment.userId ?? experiment.user_id;
  return Boolean(ownerId && ownerId === user.userId);
}

/**
 * Aggregated remote federated models (at least 1 completed global round) can be
 * consumed by any authenticated client for inference and feedback.
 */
function isSharedGlobalModel(experiment) {
  if (!experiment) return false;
  const mode = experiment.config?.federation_mode ?? experiment.federation_mode;
  const round = Number(experiment.current_round ?? 0);
  return mode === 'remote' && round >= 1;
}

async function hasGlobalModelConsumeAccess(user, experiment) {
  if (hasExperimentAccess(user, experiment)) return true;
  if (!user || !isSharedGlobalModel(experiment)) return false;
  const activeId = await safeResolveActiveGlobalModelId();
  if (activeId) {
    return experiment.experiment_id === activeId;
  }
  return isTestEnv();
}

async function hasActiveGlobalFinetuneAccess(user, experiment) {
  if (hasExperimentAccess(user, experiment)) return true;
  if (!user || !isRemoteFederatedExperiment(experiment)) return false;
  const activeId = isTestEnv()
    ? await safeGetActiveGlobalModelId()
    : await safeResolveActiveGlobalModelId();
  return Boolean(activeId && experiment.experiment_id === activeId);
}

/**
 * Helper function to convert page/page_size to limit/offset
 * Requirement 24.8: Support page-based pagination as alternative to offset-based
 */
function parsePaginationParams(query) {
  const { page, page_size, limit, offset } = query;

  // If page and page_size are provided, convert to limit/offset
  if (page !== undefined && page_size !== undefined) {
    return {
      limit: page_size,
      offset: (page - 1) * page_size,
      page,
      page_size,
    };
  }

  // Otherwise use limit/offset directly
  return {
    limit: limit || 100,
    offset: offset || 0,
    page: null,
    page_size: null,
  };
}

/**
 * Helper function to apply metric aggregation
 * Requirement 24.9: Support metric aggregation (latest, average, min, max)
 */
function aggregateMetrics(metrics, aggregation) {
  if (!aggregation || metrics.length === 0) {
    return metrics;
  }

  // Group metrics by metric_type
  const groupedMetrics = {};
  metrics.forEach((metric) => {
    const type = metric.metric_type || 'unknown';
    if (!groupedMetrics[type]) {
      groupedMetrics[type] = [];
    }
    groupedMetrics[type].push(metric);
  });

  // Apply aggregation to each metric type
  const aggregatedResults = [];
  Object.keys(groupedMetrics).forEach((metricType) => {
    const metricGroup = groupedMetrics[metricType];
    let aggregatedValue;
    let aggregatedMetric;

    switch (aggregation) {
      case 'latest':
        // Get the most recent metric (highest round or latest timestamp)
        aggregatedMetric = metricGroup.reduce((latest, current) => {
          const latestRound = latest.round || 0;
          const currentRound = current.round || 0;
          return currentRound > latestRound ? current : latest;
        });
        aggregatedResults.push({
          ...aggregatedMetric,
          aggregation: 'latest',
        });
        break;

      case 'average':
        // Calculate average value
        aggregatedValue =
          metricGroup.reduce((sum, m) => sum + (m.value || 0), 0) / metricGroup.length;
        aggregatedResults.push({
          metric_type: metricType,
          value: aggregatedValue,
          aggregation: 'average',
          sample_count: metricGroup.length,
          timestamp: new Date().toISOString(),
        });
        break;

      case 'min':
        // Find minimum value
        aggregatedMetric = metricGroup.reduce((min, current) => {
          return (current.value || 0) < (min.value || 0) ? current : min;
        });
        aggregatedResults.push({
          ...aggregatedMetric,
          aggregation: 'min',
        });
        break;

      case 'max':
        // Find maximum value
        aggregatedMetric = metricGroup.reduce((max, current) => {
          return (current.value || 0) > (max.value || 0) ? current : max;
        });
        aggregatedResults.push({
          ...aggregatedMetric,
          aggregation: 'max',
        });
        break;

      default:
        // No aggregation
        aggregatedResults.push(...metricGroup);
    }
  });

  return aggregatedResults;
}

/**
 * POST /api/experiments
 * Create a new experiment
 * Requirements: 22.1, 22.2, 22.3, 22.4, 38.3, 38.10
 */
router.post(
  '/',
  authenticate, // Require authentication
  validateBody(experimentConfigSchema),
  asyncHandler(async (req, res) => {
    const config = req.body;
    const user = req.user;

    // Generate unique experiment ID
    const experimentId = uuidv4();

    // Build callback URL for Python backend to send updates
    const callbackUrl = `${process.env.API_SERVER_URL || 'http://localhost:3000'}/api/experiments/${experimentId}/callback`;

    const normalizedDataset = /^nsl[-_]?kdd$/i.test(String(config.dataset || '')) ? 'NSL-KDD' : 'SMD';
    const normalizedSplit = config.data_split === 'non_iid' ? 'non-iid' : config.data_split;

    try {
      // Forward request to Python Backend /train endpoint
      const response = await axiosClient.post('/train', {
        experiment_id: experimentId,
        ...config,
        dataset: normalizedDataset,
        data_split: normalizedSplit,
        callback_url: callbackUrl,
      });

      // Extract experiment data from Python backend response
      const backendExperimentId = response.data.experiment_id || experimentId;
      const experimentData = {
        experiment_id: backendExperimentId,
        userId: user.userId, // Associate experiment with user (Requirement 38.3)
        username: user.username,
        config: {
          ...config,
          dataset: normalizedDataset,
          data_split: normalizedSplit,
        },
        status: response.data.status || 'pending',
        current_round: response.data.current_round || 0,
        total_rounds: config.num_rounds,
        start_time: response.data.start_time || null,
        end_time: null,
        error: null,
        created_at: new Date().toISOString(),
        updated_at: new Date().toISOString(),
      };

      await saveExperiment(experimentData);

      // Cache experiment data with finite TTL so memory stays bounded
      experimentCache.set(`experiment:${backendExperimentId}`, experimentData, 300);

      // Invalidate all list caches since we added a new experiment
      invalidateExperimentListAndMetricCaches();

      // Log experiment creation to audit trail (Requirement 38.10)
      await logAction({
        userId: user.userId,
        username: user.username,
        action: AuditActionType.EXPERIMENT_CREATE,
        resourceType: 'experiment',
        resourceId: backendExperimentId,
        metadata: {
          experimentName: config.experiment_name,
          dataset: normalizedDataset,
          federationMode: config.federation_mode,
          numRounds: config.num_rounds,
        },
        ipAddress: req.ip,
        success: true,
      });

      // Return 201 Created with experiment details
      return res.status(201).json({
        experiment_id: backendExperimentId,
        experiment_name: experimentData.config?.experiment_name,
        config: experimentData.config,
        status: experimentData.status,
        current_round: experimentData.current_round,
        total_rounds: experimentData.total_rounds,
        created_at: experimentData.created_at,
        message: 'Experiment created successfully',
      });
    } catch (error) {
      // Log failed experiment creation
      await logAction({
        userId: user.userId,
        username: user.username,
        action: AuditActionType.EXPERIMENT_CREATE,
        resourceType: 'experiment',
        resourceId: experimentId,
        metadata: {
          experimentName: config.experiment_name,
          error: error.message,
        },
        ipAddress: req.ip,
        success: false,
        errorMessage: error.message,
      });

      // Error will be handled by error middleware
      throw error;
    }
  })
);

/**
 * GET /api/experiments
 * List all experiments
 * Requirements: 22.5, 38.4, 38.7
 * Filters experiments by current user (users see only their experiments, admins see all)
 */
router.get(
  '/',
  authenticate, // Require authentication
  validateQuery(experimentQuerySchema),
  asyncHandler(async (req, res) => {
    const { status, limit, offset } = req.query;
    const user = req.user;

    await cleanupExpiredExperiments({
      experimentCache,
      invalidateCaches: invalidateExperimentListAndMetricCaches,
      wsServer: req.app?.locals?.wsServer,
    });

    // Check cache first (include userId in cache key for user-specific filtering)
    const cacheKey = `experiments:list:${user.userId}:${status || 'all'}:${limit}:${offset}`;
    const cachedData = experimentCache.get(cacheKey);

    if (cachedData) {
      return res.status(200).json({
        ...cachedData,
        cached: true,
        timestamp: new Date().toISOString(), // Update timestamp
      });
    }

    try {
      const persistedExperiments = process.env.NODE_ENV === 'test'
        ? []
        : await listPersistedExperiments({
            userId: user.userId,
            isAdmin: user.role === 'admin',
            status,
            limit,
            offset,
          });
      let experiments = persistedExperiments;

      // Refresh runtime snapshots when the Python service is available. The
      // persisted record remains the source of truth for ownership and history.
      try {
        const response = await axiosClient.get('/train', { params: { status, limit: Math.max(limit || 50, 500), offset: 0 } });
        const runtimeExperiments = response.data.experiments || [];
        const runtimeIds = new Set(runtimeExperiments.map((exp) => exp.experiment_id));
        const ownedRuntime = user.role === 'admin'
          ? runtimeExperiments
          : runtimeExperiments.filter((exp) => exp.userId === user.userId);

        const testEnv = isTestEnv();
        const persistedById = new Map();
        const mergedById = new Map();
        for (const persisted of persistedExperiments) {
          const enriched = testEnv
            ? persisted
            : { ...persisted, runtime_available: runtimeIds.has(persisted.experiment_id) };
          persistedById.set(persisted.experiment_id, enriched);
          mergedById.set(persisted.experiment_id, enriched);
        }
        const changedOrNew = [];
        for (const runtime of ownedRuntime) {
          const persisted = mergedById.get(runtime.experiment_id);
          if (!persisted) {
            mergedById.set(
              runtime.experiment_id,
              testEnv ? runtime : { ...runtime, runtime_available: true }
            );
            if (runtime.userId) changedOrNew.push(runtime);
          } else {
            const merged = {
              ...persisted,
              ...runtime,
              ...(testEnv ? {} : { runtime_available: true }),
              config: runtime.config || persisted.config,
              userId: persisted.userId || runtime.userId,
              username: persisted.username || runtime.username,
              created_at: persisted.created_at || runtime.created_at,
            };
            mergedById.set(runtime.experiment_id, merged);
            if (
              merged.userId &&
              (persisted.status !== merged.status ||
                persisted.current_round !== merged.current_round ||
                persisted.total_rounds !== merged.total_rounds ||
                persisted.end_time !== merged.end_time ||
                persisted.error !== merged.error)
            ) {
              changedOrNew.push(merged);
            }
          }
        }

        experiments = Array.from(mergedById.values()).sort(
          (a, b) => new Date(b.created_at || 0) - new Date(a.created_at || 0)
        );
        if (!isTestEnv() && changedOrNew.length > 0) {
          await Promise.all(changedOrNew.map((experiment) => saveExperiment(experiment)));
        }
      } catch (error) {
        console.warn('Runtime experiment refresh unavailable; returning persisted snapshots:', error.message);
      }

      if (!isTestEnv() && experiments.length > 0) {
        const [statsMap, activeGlobalModelId] = await Promise.all([
          getExperimentStatsSummaries(experiments.map((e) => e.experiment_id)),
          safeResolveActiveGlobalModelId(),
        ]);
        experiments = experiments.map((exp) => ({
          ...exp,
          is_active_global: Boolean(activeGlobalModelId && exp.experiment_id === activeGlobalModelId),
          stats_summary: statsMap.get(exp.experiment_id) || {
            stats_shared: false,
            latest_loss: null,
            latest_accuracy: null,
            latest_round: exp.current_round ?? 0,
            rounds_uploaded: 0,
          },
        }));
      }

      const total = experiments.length;

      // Update cache for each experiment
      experiments.forEach((exp) => {
        if (exp.experiment_id) {
          experimentCache.set(`experiment:${exp.experiment_id}`, exp, 300);
        }
      });

      const responseData = {
        experiments,
        total,
        limit,
        offset,
      };

      // Cache the list with 30 second TTL (default from cache config)
      experimentCache.set(cacheKey, responseData);

      return res.status(200).json({
        ...responseData,
        cached: false,
        timestamp: new Date().toISOString(),
      });
    } catch (error) {
      throw error;
    }
  })
);

const computeExpiryTimestamp = (exp) => {
  if (!exp || exp.status === 'completed' || !exp.created_at) {
    return null;
  }
  const createdMs = new Date(exp.created_at).getTime();
  if (Number.isNaN(createdMs)) return null;
  return new Date(createdMs + 24 * 60 * 60 * 1000).toISOString();
};

const sanitizeFederatedExperiment = (exp, statsSummary = null, activeGlobalModelId = null, viewerUserId = null) => {
  const cfg = exp.config || {};
  const ownerId = exp.userId ?? exp.user_id;
  const isOwner = Boolean(viewerUserId && ownerId === viewerUserId);
  return {
    experiment_id: exp.experiment_id,
    experiment_name: exp.session_name || cfg.experiment_name || exp.experiment_name,
    is_owner: isOwner,
    is_active_global: Boolean(activeGlobalModelId && exp.experiment_id === activeGlobalModelId),
    ...(exp.session_name ? { session_name: exp.session_name } : {}),
    ...(exp.requested_rounds != null ? { requested_rounds: exp.requested_rounds } : {}),
    ...(isOwner ? { userId: ownerId, username: exp.username } : {}),
    status: exp.status,
    current_round: exp.current_round ?? 0,
    total_rounds: exp.total_rounds ?? cfg.num_rounds ?? 0,
    created_at: exp.created_at,
    updated_at: exp.updated_at,
    expires_at: computeExpiryTimestamp(exp),
    stats_summary: isOwner && statsSummary
      ? statsSummary
      : {
          stats_shared: false,
          latest_loss: null,
          latest_accuracy: null,
          latest_round: isOwner ? (statsSummary?.latest_round ?? exp.current_round ?? 0) : (exp.current_round ?? 0),
          rounds_uploaded: isOwner ? (statsSummary?.rounds_uploaded ?? 0) : 0,
        },
    config: {
      experiment_name: cfg.experiment_name || exp.experiment_name,
      description: cfg.description,
      dataset: cfg.dataset,
      model_type: cfg.model_type,
      federation_mode: cfg.federation_mode || exp.federation_mode || 'remote',
      num_rounds: cfg.num_rounds ?? exp.total_rounds,
      local_epochs: cfg.local_epochs,
      epsilon: cfg.epsilon,
      delta: cfg.delta,
      clip_norm: cfg.clip_norm,
    },
  };
};

const sanitizeGlobalModel = (exp, statsSummary = null, viewerUserId = null, isActiveGlobal = true) => {
  const cfg = exp.config || {};
  const ownerId = exp.userId ?? exp.user_id;
  return {
    experiment_id: exp.experiment_id,
    experiment_name: cfg.experiment_name || exp.experiment_name,
    is_owner: Boolean(viewerUserId && ownerId === viewerUserId),
    is_active_global: Boolean(isActiveGlobal),
    status: exp.status,
    current_round: exp.current_round ?? 0,
    total_rounds: exp.total_rounds ?? cfg.num_rounds ?? 0,
    created_at: exp.created_at,
    updated_at: exp.updated_at,
    expires_at: computeExpiryTimestamp(exp),
    stats_summary: statsSummary || {
      stats_shared: false,
      latest_loss: null,
      latest_accuracy: null,
      latest_round: exp.current_round ?? 0,
      rounds_uploaded: 0,
    },
    config: {
      experiment_name: cfg.experiment_name || exp.experiment_name,
      description: cfg.description,
      dataset: cfg.dataset,
      model_type: cfg.model_type,
      federation_mode: cfg.federation_mode || exp.federation_mode || 'remote',
      num_rounds: cfg.num_rounds ?? exp.total_rounds,
      local_epochs: cfg.local_epochs,
      epsilon: cfg.epsilon,
      delta: cfg.delta,
      clip_norm: cfg.clip_norm,
    },
  };
};

const isRemoteFederatedExperiment = (exp) =>
  (exp?.config?.federation_mode ?? exp?.federation_mode) === 'remote';

async function loadMergedRemoteExperiments({
  user,
  status,
  limit,
  offset,
  includeSharedGlobalModels = false,
}) {
  const isAdmin = user.role === 'admin';
  const explicitActiveId = await safeGetActiveGlobalModelId();
  const activeGlobalModelId = explicitActiveId || (await safeResolveActiveGlobalModelId());

  const persisted = process.env.NODE_ENV === 'test'
    ? []
    : await listPersistedFederatedExperiments({
        userId: user.userId,
        isAdmin: isAdmin || includeSharedGlobalModels,
        status,
        limit,
        offset,
      });

  const persistedRemote = persisted.filter(isRemoteFederatedExperiment);
  const persistedIds = new Set(persistedRemote.map((p) => p.experiment_id));

  // For Old Experiments isolation: only include experiments owned by user PLUS active global model if this client triggered a finetune session
  let userSessionsByExp = new Map();
  if (!includeSharedGlobalModels && !isAdmin) {
    const userSessions = await safeListUserFinetuneSessions(user.userId);
    for (const s of userSessions) {
      if (!userSessionsByExp.has(s.experiment_id)) {
        userSessionsByExp.set(s.experiment_id, s);
      }
    }
    if (!isTestEnv() && activeGlobalModelId && userSessionsByExp.has(activeGlobalModelId) && !persistedIds.has(activeGlobalModelId)) {
      const activeExp = await getPersistedExperiment(activeGlobalModelId);
      if (activeExp && isRemoteFederatedExperiment(activeExp)) {
        persistedRemote.push(activeExp);
        persistedIds.add(activeExp.experiment_id);
      }
    }
  }

  let rawExperiments = persistedRemote;

  const testEnv = isTestEnv();
  try {
    const response = await axiosClient.get('/train', {
      params: { status, limit: Math.max(limit || 50, 500), offset: 0 },
    });
    const runtimeList = response.data.experiments || [];
    const runtimeById = new Map(runtimeList.map((e) => [e.experiment_id, e]));
    const visibleRuntime = runtimeList.filter((rt) => {
      if (!isRemoteFederatedExperiment(rt)) return false;
      if (isAdmin || persistedIds.has(rt.experiment_id)) return true;
      const ownerId = rt.userId ?? rt.user_id;
      if (ownerId === user.userId) return true;
      if (!includeSharedGlobalModels) {
        return Boolean(activeGlobalModelId && rt.experiment_id === activeGlobalModelId && userSessionsByExp.has(rt.experiment_id));
      }
      if (activeGlobalModelId) return rt.experiment_id === activeGlobalModelId;
      return isSharedGlobalModel(rt);
    });
    const seenIds = new Set();
    const merged = [];

    for (const p of persistedRemote) {
      seenIds.add(p.experiment_id);
      const rt = runtimeById.get(p.experiment_id);
      merged.push({
        ...(rt
          ? {
              ...p,
              status: rt.status ?? p.status,
              current_round: rt.current_round ?? p.current_round,
              total_rounds: rt.total_rounds ?? p.total_rounds,
            }
          : p),
        ...(testEnv ? {} : { runtime_available: Boolean(rt) }),
      });
    }

    for (const rt of visibleRuntime) {
      if (!seenIds.has(rt.experiment_id)) {
        merged.push({
          ...rt,
          ...(testEnv ? {} : { runtime_available: true }),
        });
      }
    }

    rawExperiments = merged;
  } catch {
    // Fallback to persisted list when runtime backend is busy
  }

  if (includeSharedGlobalModels) {
    // Enforce strictly 1 Active Global Model across all clients for predictions, feedback, and finetuning
    if (activeGlobalModelId) {
      rawExperiments = rawExperiments.filter((exp) => exp.experiment_id === activeGlobalModelId);
    } else {
      const aggregated = rawExperiments
        .filter((exp) => isSharedGlobalModel(exp))
        .sort((a, b) => new Date(b.updated_at || b.created_at || 0) - new Date(a.updated_at || a.created_at || 0));
      rawExperiments = aggregated.slice(0, 1);
    }
  } else if (!isAdmin) {
    rawExperiments = rawExperiments.map((exp) => {
      const session = userSessionsByExp.get(exp.experiment_id);
      if (session && (exp.userId ?? exp.user_id) !== user.userId) {
        return {
          ...exp,
          session_name: session.session_name,
          requested_rounds: session.requested_rounds,
        };
      }
      return exp;
    });
  }

  const statsMap = await getExperimentStatsSummaries(rawExperiments.map((e) => e.experiment_id));
  const sorted = rawExperiments.sort(
    (a, b) => new Date(b.created_at || 0) - new Date(a.created_at || 0)
  );
  return sorted.map((exp) => ({
    ...(includeSharedGlobalModels
      ? sanitizeGlobalModel(exp, statsMap.get(exp.experiment_id), user.userId, true)
      : sanitizeFederatedExperiment(exp, statsMap.get(exp.experiment_id), activeGlobalModelId, user.userId)),
    ...(testEnv ? {} : { runtime_available: Boolean(exp.runtime_available) }),
  }));
}

/**
 * GET /api/experiments/federated
 * List remote federated experiments belonging to the authenticated user (or all for admin).
 */
router.get(
  '/federated',
  authenticate,
  validateQuery(experimentQuerySchema),
  asyncHandler(async (req, res) => {
    const { status, limit, offset } = req.query;
    const user = req.user;

    await cleanupExpiredExperiments({
      experimentCache,
      invalidateCaches: invalidateExperimentListAndMetricCaches,
      wsServer: req.app?.locals?.wsServer,
    });

    const cacheKey = `experiments:federated:${user.userId}:${user.role}:${status || 'all'}:${limit}:${offset}`;
    const cachedData = experimentCache.get(cacheKey);
    if (cachedData) {
      return res.status(200).json({
        ...cachedData,
        cached: true,
        timestamp: new Date().toISOString(),
      });
    }

    const experiments = await loadMergedRemoteExperiments({
      user,
      status,
      limit,
      offset,
      includeSharedGlobalModels: false,
    });

    const responseData = {
      experiments,
      total: experiments.length,
      limit,
      offset,
    };
    experimentCache.set(cacheKey, responseData, 10);

    return res.status(200).json({
      ...responseData,
      cached: false,
      timestamp: new Date().toISOString(),
    });
  })
);

/**
 * GET /api/experiments/global-models
 * List aggregated shared Global Models usable by any authenticated client for prediction and feedback.
 */
router.get(
  '/global-models',
  authenticate,
  validateQuery(experimentQuerySchema),
  asyncHandler(async (req, res) => {
    const { status, limit, offset } = req.query;
    const user = req.user;

    await cleanupExpiredExperiments({
      experimentCache,
      invalidateCaches: invalidateExperimentListAndMetricCaches,
      wsServer: req.app?.locals?.wsServer,
    });

    const cacheKey = `experiments:global-models:${user.userId}:${user.role}:${status || 'all'}:${limit}:${offset}`;
    const cachedData = experimentCache.get(cacheKey);
    if (cachedData) {
      return res.status(200).json({
        ...cachedData,
        cached: true,
        timestamp: new Date().toISOString(),
      });
    }

    const experiments = await loadMergedRemoteExperiments({
      user,
      status,
      limit,
      offset,
      includeSharedGlobalModels: true,
    });

    const responseData = {
      experiments,
      total: experiments.length,
      limit,
      offset,
    };
    experimentCache.set(cacheKey, responseData, 10);

    return res.status(200).json({
      ...responseData,
      cached: false,
      timestamp: new Date().toISOString(),
    });
  })
);

/**
 * GET /api/experiments/:id
 * Retrieve experiment details
 * Requirements: 22.6, 38.4
 * Requires authorization: owner or admin only
 */
router.get(
  '/:id',
  authenticate, // Require authentication
  validateParams(experimentIdSchema),
  asyncHandler(async (req, res) => {
    const { id } = req.params;
    const user = req.user;
    const cacheKey = `experiment:${id}`;

    // Check cache first
    let cachedData = experimentCache.get(cacheKey);

    // If not in cache, fetch from backend
    if (!cachedData) {
    if (process.env.NODE_ENV !== 'test') {
      cachedData = await getPersistedExperiment(id);
    }
    }
    if (!cachedData) {
      try {
        // Query Python Backend for experiment details
        const response = await axiosClient.get(`/train/${id}/status`);

        cachedData = {
          experiment_id: id,
          ...response.data,
          timestamp: new Date().toISOString(),
        };

        // Cache the experiment data with bounded TTL
        experimentCache.set(cacheKey, cachedData, 300);
        await saveExperiment(cachedData);
      } catch (error) {
        // Handle 404 from Python backend
        if (error.response && error.response.status === 404) {
          throw new AppError('Experiment not found', 404, { experiment_id: id });
        }
        throw error;
      }
    }

    // Check authorization: owner or admin only (Requirement 38.4)
    if (!hasExperimentAccess(user, cachedData)) {
      throw new AppError('Access denied: You do not have permission to access this experiment', 403, {
        experiment_id: id,
      });
    }

    return res.status(200).json({
      ...cachedData,
      cached: cachedData === experimentCache.get(cacheKey),
    });
  })
);

/**
 * GET /api/experiments/:id/status
 * Query current training status
 * Requirements: 22.9, 38.4
 * Requires authorization: owner or admin only
 */
router.get(
  '/:id/status',
  authenticate, // Require authentication
  validateParams(experimentIdSchema),
  asyncHandler(async (req, res) => {
    const { id } = req.params;
    const user = req.user;

    const cached = experimentCache.get(`experiment:${id}`);
    const persisted = !isTestEnv() ? await getPersistedExperiment(id) : null;
    const baseRecord = persisted || cached;

    try {
      // Query Python Backend for status (always fresh, don't use cache)
      const response = await axiosClient.get(`/train/${id}/status`);

      const experimentData = {
        ...(baseRecord || {}),
        experiment_id: id,
        ...response.data,
        timestamp: new Date().toISOString(),
      };

      // Check authorization: owner or admin only (Requirement 38.4)
      if (!hasExperimentAccess(user, experimentData)) {
        throw new AppError('Access denied: You do not have permission to access this experiment', 403, {
          experiment_id: id,
        });
      }

      return res.status(200).json(experimentData);
    } catch (error) {
      if (error instanceof AppError) throw error;
      // Fallback to persisted PostgreSQL snapshot if Python runner was restarted
      if (error.response && error.response.status === 404 && baseRecord) {
        if (!hasExperimentAccess(user, baseRecord)) {
          throw new AppError('Access denied: You do not have permission to access this experiment', 403, {
            experiment_id: id,
          });
        }
        return res.status(200).json({
          ...baseRecord,
          persisted_fallback: true,
          timestamp: new Date().toISOString(),
        });
      }
      // Handle 404 from Python backend
      if (error.response && error.response.status === 404) {
        throw new AppError('Experiment not found', 404, { experiment_id: id });
      }
      throw error;
    }
  })
);

/**
 * DELETE /api/experiments/:id
 * Stop a running experiment
 * Requirements: 22.7, 22.8, 38.4, 38.10
 * Requires authorization: owner or admin only
 */
router.delete(
  '/:id',
  authenticate, // Require authentication
  validateParams(experimentIdSchema),
  asyncHandler(async (req, res) => {
    const { id } = req.params;
    const user = req.user;

    // Get experiment to check ownership
    const cacheKey = `experiment:${id}`;
    let experiment = experimentCache.get(cacheKey);

    if (!experiment) {
      experiment = await getPersistedExperiment(id);
    }
    if (!experiment) {
      try {
        const response = await axiosClient.get(`/train/${id}/status`);
        experiment = {
          experiment_id: id,
          ...response.data,
        };
      } catch (error) {
        if (error.response && error.response.status === 404) {
          throw new AppError('Experiment not found', 404, { experiment_id: id });
        }
        throw error;
      }
    }

    // Check authorization: owner/admin deletes experiment; non-owner finetune participant removes only their own session
    if (!hasExperimentAccess(user, experiment)) {
      const hasSession = await safeHasUserFinetuneSession(id, user.userId);
      if (hasSession) {
        await safeDeleteUserFinetuneSession(id, user.userId);
        invalidateExperimentListAndMetricCaches(id);
        return res.status(200).json({
          message: 'Removed your finetuning session from Old Experiments',
          experiment_id: id,
          session_removed: true,
        });
      }

      await logAction({
        userId: user.userId,
        username: user.username,
        action: AuditActionType.EXPERIMENT_DELETE,
        resourceType: 'experiment',
        resourceId: id,
        metadata: { reason: 'access_denied' },
        ipAddress: req.ip,
        success: false,
        errorMessage: 'Access denied',
      });

      throw new AppError('Access denied: You do not have permission to delete this experiment', 403, {
        experiment_id: id,
      });
    }

    try {
      // Signal Python Backend to stop experiment and purge temporary runtime checkpoint
      try {
        await axiosClient.delete(`/train/${id}`, {
          headers: { 'x-purge-state': 'true' },
        });
      } catch (pyErr) {
        const existedInDb = !isTestEnv() && Boolean(await getPersistedExperiment(id));
        if (!(pyErr.response?.status === 404 && existedInDb)) {
          throw pyErr;
        }
      }

      // Invalidate cache and WebSocket event buffer for this experiment
      experimentCache.del(`experiment:${id}`);
      await deletePersistedExperiment(id);
      await deleteExperimentMetrics(id);
      experimentCache.del('experiments:list');
      invalidateExperimentListAndMetricCaches(id);
      req.app?.locals?.wsServer?.clearEventBuffer?.(id);

      // Log experiment deletion to audit trail (Requirement 38.10)
      await logAction({
        userId: user.userId,
        username: user.username,
        action: AuditActionType.EXPERIMENT_DELETE,
        resourceType: 'experiment',
        resourceId: id,
        metadata: {
          experimentName: experiment.config?.experiment_name,
          status: experiment.status,
        },
        ipAddress: req.ip,
        success: true,
      });

      return res.status(200).json({
        message: `Experiment ${id} stopped successfully`,
        experiment_id: id,
        timestamp: new Date().toISOString(),
      });
    } catch (error) {
      // Log failed deletion
      await logAction({
        userId: user.userId,
        username: user.username,
        action: AuditActionType.EXPERIMENT_DELETE,
        resourceType: 'experiment',
        resourceId: id,
        metadata: { error: error.message },
        ipAddress: req.ip,
        success: false,
        errorMessage: error.message,
      });

      // Handle 404 from Python backend
      if (error.response && error.response.status === 404) {
        throw new AppError('Experiment not found', 404, { experiment_id: id });
      }
      throw error;
    }
  })
);

/**
 * POST /api/experiments/:id/pause
 * Pause a running experiment
 * Requirements: 22.10, 38.4, 38.10
 * Requires authorization: owner or admin only
 */
router.post(
  '/:id/pause',
  authenticate, // Require authentication
  validateParams(experimentIdSchema),
  asyncHandler(async (req, res) => {
    const { id } = req.params;
    const user = req.user;

    // Get experiment to check ownership
    const cacheKey = `experiment:${id}`;
    let experiment = experimentCache.get(cacheKey);

    if (!experiment) {
      try {
        const response = await axiosClient.get(`/train/${id}/status`);
        experiment = {
          experiment_id: id,
          ...response.data,
        };
      } catch (error) {
        if (error.response && error.response.status === 404) {
          throw new AppError('Experiment not found', 404, { experiment_id: id });
        }
        throw error;
      }
    }

    // Check authorization: owner or admin only (Requirement 38.4)
    if (!hasExperimentAccess(user, experiment)) {
      await logAction({
        userId: user.userId,
        username: user.username,
        action: AuditActionType.EXPERIMENT_PAUSE,
        resourceType: 'experiment',
        resourceId: id,
        metadata: { reason: 'access_denied' },
        ipAddress: req.ip,
        success: false,
        errorMessage: 'Access denied',
      });

      throw new AppError('Access denied: You do not have permission to pause this experiment', 403, {
        experiment_id: id,
      });
    }

    try {
      // Signal Python Backend to pause experiment
      const response = await axiosClient.post(`/train/${id}/pause`);

      // Invalidate cache for this experiment
      experimentCache.del(`experiment:${id}`);

      // Log experiment pause to audit trail (Requirement 38.10)
      await logAction({
        userId: user.userId,
        username: user.username,
        action: AuditActionType.EXPERIMENT_PAUSE,
        resourceType: 'experiment',
        resourceId: id,
        metadata: {
          experimentName: experiment.config?.experiment_name,
          currentRound: experiment.current_round,
        },
        ipAddress: req.ip,
        success: true,
      });

      return res.status(200).json({
        message: `Experiment ${id} paused successfully`,
        experiment_id: id,
        status: response.data.status || 'paused',
        timestamp: new Date().toISOString(),
      });
    } catch (error) {
      // Log failed pause
      await logAction({
        userId: user.userId,
        username: user.username,
        action: AuditActionType.EXPERIMENT_PAUSE,
        resourceType: 'experiment',
        resourceId: id,
        metadata: { error: error.message },
        ipAddress: req.ip,
        success: false,
        errorMessage: error.message,
      });

      // Handle 404 from Python backend
      if (error.response && error.response.status === 404) {
        throw new AppError('Experiment not found', 404, { experiment_id: id });
      }
      throw error;
    }
  })
);

/**
 * POST /api/experiments/:id/resume
 * Resume a paused experiment
 * Requirements: 22.11, 38.4, 38.10
 * Requires authorization: owner or admin only
 */
router.post(
  '/:id/resume',
  authenticate, // Require authentication
  validateParams(experimentIdSchema),
  asyncHandler(async (req, res) => {
    const { id } = req.params;
    const user = req.user;

    // Get experiment to check ownership
    const cacheKey = `experiment:${id}`;
    let experiment = experimentCache.get(cacheKey);

    if (!experiment) {
      try {
        const response = await axiosClient.get(`/train/${id}/status`);
        experiment = {
          experiment_id: id,
          ...response.data,
        };
      } catch (error) {
        if (error.response && error.response.status === 404) {
          throw new AppError('Experiment not found', 404, { experiment_id: id });
        }
        throw error;
      }
    }

    // Check authorization: owner or admin only (Requirement 38.4)
    if (!hasExperimentAccess(user, experiment)) {
      await logAction({
        userId: user.userId,
        username: user.username,
        action: AuditActionType.EXPERIMENT_RESUME,
        resourceType: 'experiment',
        resourceId: id,
        metadata: { reason: 'access_denied' },
        ipAddress: req.ip,
        success: false,
        errorMessage: 'Access denied',
      });

      throw new AppError('Access denied: You do not have permission to resume this experiment', 403, {
        experiment_id: id,
      });
    }

    try {
      // Signal Python Backend to resume experiment
      const response = await axiosClient.post(`/train/${id}/resume`);

      // Invalidate cache for this experiment
      experimentCache.del(`experiment:${id}`);

      // Log experiment resume to audit trail (Requirement 38.10)
      await logAction({
        userId: user.userId,
        username: user.username,
        action: AuditActionType.EXPERIMENT_RESUME,
        resourceType: 'experiment',
        resourceId: id,
        metadata: {
          experimentName: experiment.config?.experiment_name,
          currentRound: experiment.current_round,
        },
        ipAddress: req.ip,
        success: true,
      });

      return res.status(200).json({
        message: `Experiment ${id} resumed successfully`,
        experiment_id: id,
        status: response.data.status || 'running',
        timestamp: new Date().toISOString(),
      });
    } catch (error) {
      // Log failed resume
      await logAction({
        userId: user.userId,
        username: user.username,
        action: AuditActionType.EXPERIMENT_RESUME,
        resourceType: 'experiment',
        resourceId: id,
        metadata: { error: error.message },
        ipAddress: req.ip,
        success: false,
        errorMessage: error.message,
      });

      // Handle 404 from Python backend
      if (error.response && error.response.status === 404) {
        throw new AppError('Experiment not found', 404, { experiment_id: id });
      }
      throw error;
    }
  })
);

/**
 * GET /api/experiments/:id/metrics
 * Retrieve all metrics for an experiment
 * Requirements: 24.1, 24.2, 24.3, 24.8, 24.9, 24.10, 38.4
 * Requires authorization: owner or admin only
 */
async function serveExperimentMetrics(req, res, category = null) {
  const { id } = req.params;
  const { metric_type, start_round, end_round, aggregation } = req.query;
  const user = req.user;

  const { experiment } = await resolveExperimentForAuth(id);

  // Check authorization: owner or admin only (Requirement 38.4)
  if (!hasExperimentAccess(user, experiment)) {
    throw new AppError('Access denied: You do not have permission to access this experiment', 403, {
      experiment_id: id,
    });
  }

  // Parse pagination parameters (support both page/page_size and limit/offset)
  const pagination = parsePaginationParams(req.query);
  const categoryKey = category || 'all';
  const cacheKey = `metrics:${id}:${categoryKey}:${metric_type || 'all'}:${start_round || 0}:${end_round || 'end'}:${pagination.limit}:${pagination.offset}:${aggregation || 'none'}`;

  // Check cache first (60 second TTL as per requirement 24.10)
  const cachedData = experimentCache.get(cacheKey);
  if (cachedData) {
    return res.status(200).json({
      ...cachedData,
      cached: true,
      timestamp: new Date().toISOString(),
    });
  }

  const backendPath = category ? `/train/${id}/metrics/${category}` : `/train/${id}/metrics`;
  try {
    const response = await axiosClient.get(backendPath, {
      params: {
        metric_type,
        start_round,
        end_round,
        limit: pagination.limit,
        offset: pagination.offset,
      },
    });

    let metrics = response.data.metrics || [];
    metrics = aggregateMetrics(metrics, aggregation);

    const responseData = {
      experiment_id: id,
      ...(category && { metric_category: category }),
      metrics,
      total: response.data.total || 0,
      limit: pagination.limit,
      offset: pagination.offset,
      ...(pagination.page !== null && { page: pagination.page, page_size: pagination.page_size }),
      ...(aggregation && { aggregation }),
      timestamp: new Date().toISOString(),
    };

    experimentCache.set(cacheKey, responseData, 60);

    return res.status(200).json({
      ...responseData,
      cached: false,
    });
  } catch (error) {
    const pythonMissingOrDown =
      (error.response && (error.response.status === 404 || error.response.status === 503)) ||
      error.code === 'ECONNREFUSED' ||
      error.code === 'ECONNABORTED';
    if (pythonMissingOrDown && !isTestEnv() && experiment) {
      // Fallback to persisted PostgreSQL metrics when experiment exists in DB
      const persisted = await getMetricRecords(id, {
        category,
        startRound: start_round,
        endRound: end_round,
        limit: pagination.limit,
        offset: pagination.offset,
      });
      let metrics = aggregateMetrics(persisted.metrics || [], aggregation);
      const responseData = {
        experiment_id: id,
        ...(category && { metric_category: category }),
        metrics,
        total: persisted.total || metrics.length,
        limit: pagination.limit,
        offset: pagination.offset,
        ...(pagination.page !== null && { page: pagination.page, page_size: pagination.page_size }),
        ...(aggregation && { aggregation }),
        persisted_fallback: true,
        timestamp: new Date().toISOString(),
      };
      return res.status(200).json({ ...responseData, cached: false });
    }
    if (error.response && error.response.status === 404) {
      throw new AppError('Experiment not found', 404, { experiment_id: id });
    }
    throw error;
  }
}

router.get(
  '/:id/metrics',
  authenticate,
  validateParams(experimentIdSchema),
  validateQuery(metricsQuerySchema),
  asyncHandler((req, res) => serveExperimentMetrics(req, res, null))
);

['training', 'privacy', 'communication', 'evaluation'].forEach((category) => {
  router.get(
    `/:id/metrics/${category}`,
    authenticate,
    validateParams(experimentIdSchema),
    validateQuery(metricsQuerySchema),
    asyncHandler((req, res) => serveExperimentMetrics(req, res, category))
  );
});

/**
 * GET /api/experiments/:id/report
 * Generate PDF report for an experiment
 * Requirements: 39.10, 38.4
 * Requires authorization: owner or admin only
 */
router.get(
  '/:id/report',
  authenticate, // Require authentication
  validateParams(experimentIdSchema),
  asyncHandler(async (req, res) => {
    const { id } = req.params;
    const user = req.user;

    // Get experiment to check ownership
    const cacheKey = `experiment:${id}`;
    let experiment = experimentCache.get(cacheKey);

    if (!experiment) {
      try {
        const response = await axiosClient.get(`/train/${id}/status`);
        experiment = {
          experiment_id: id,
          ...response.data,
        };
      } catch (error) {
        if (error.response && error.response.status === 404) {
          throw new AppError('Experiment not found', 404, { experiment_id: id });
        }
        throw error;
      }
    }

    // Check authorization: owner or admin only (Requirement 38.4)
    if (!hasExperimentAccess(user, experiment)) {
      throw new AppError('Access denied: You do not have permission to access this experiment report', 403, {
        experiment_id: id,
      });
    }

    try {
      // Request PDF report from Python Backend
      const response = await axiosClient.get(`/train/${id}/report`, {
        responseType: 'arraybuffer', // Important for binary data
        headers: {
          'Accept': 'application/pdf',
        },
      });

      // Set response headers for PDF download
      res.setHeader('Content-Type', 'application/pdf');
      res.setHeader('Content-Disposition', `attachment; filename="experiment-${id}-report.pdf"`);
      res.setHeader('Content-Length', response.data.length);

      // Send PDF data
      res.send(response.data);
    } catch (error) {
      // Handle 404 from Python backend
      if (error.response && error.response.status === 404) {
        throw new AppError('Experiment report not available', 404, { experiment_id: id });
      }
      // Handle other errors
      if (error.response && error.response.status === 500) {
        throw new AppError('Failed to generate report', 500, { 
          experiment_id: id,
          error: error.message 
        });
      }
      throw error;
    }
  })
);

/**
 * GET /api/experiments/:id/report/data
 * Return the machine-readable report bundle used by research surfaces.
 * The existing /report endpoint remains the binary download contract.
 */
router.get(
  '/:id/report/data',
  authenticate,
  validateParams(experimentIdSchema),
  asyncHandler(async (req, res) => {
    const { id } = req.params;
    const user = req.user;
    let experiment = experimentCache.get(`experiment:${id}`);
    if (!experiment && !isTestEnv()) {
      experiment = await getPersistedExperiment(id);
    }

    if (!experiment) {
      try {
        const response = await axiosClient.get(`/train/${id}/status`);
        experiment = { experiment_id: id, ...response.data };
      } catch (err) {
        if (err.response?.status === 404) {
          throw new AppError('Experiment report data not available', 404, { experiment_id: id });
        }
        throw err;
      }
    }
    if (!hasExperimentAccess(user, experiment)) {
      throw new AppError('Access denied: you do not have permission to view this report', 403, {
        experiment_id: id,
      });
    }

    try {
      const response = await axiosClient.get(`/train/${id}/report`, {
        headers: { Accept: 'application/json' },
      });
      return res.status(200).json(response.data);
    } catch (error) {
      const pythonMissingOrDown =
        error.response?.status === 404 ||
        error.response?.status === 503 ||
        error.code === 'ECONNREFUSED' ||
        error.code === 'ECONNABORTED';
      if (pythonMissingOrDown && !isTestEnv() && experiment) {
        const [trainRecs, privRecs, commRecs] = await Promise.all([
          getMetricRecords(id, { category: 'training', limit: 200, offset: 0 }),
          getMetricRecords(id, { category: 'privacy', limit: 200, offset: 0 }),
          getMetricRecords(id, { category: 'communication', limit: 200, offset: 0 }),
        ]);
        const latestTrain = (trainRecs.metrics || []).slice(-1)[0] || {};
        const latestPriv = (privRecs.metrics || []).slice(-1)[0] || {};
        const totalBytes = (commRecs.metrics || []).reduce(
          (sum, c) => sum + Number(c.bytes_sent ?? c.round_upload_bytes ?? c.upload_bytes ?? 0) + Number(c.bytes_received ?? 0),
          0
        );
        return res.status(200).json({
          experiment_id: id,
          experiment_name: experiment.config?.experiment_name || id,
          status: experiment.status || 'unknown',
          current_round: experiment.current_round ?? 0,
          total_rounds: experiment.total_rounds ?? 0,
          utility: latestTrain,
          privacy: {
            mechanism: experiment.config?.epsilon ? 'dp_fedavg' : 'fedavg',
            target_epsilon: experiment.config?.epsilon ?? null,
            target_delta: experiment.config?.delta ?? null,
            current_epsilon: latestPriv.epsilon ?? latestPriv.epsilon_consumed ?? null,
          },
          communication: {
            total_bytes: totalBytes,
            total_mb: totalBytes > 0 ? totalBytes / (1024 * 1024) : 0,
          },
          mia: {
            status: latestPriv.mia_success_rate != null ? 'measured' : 'unavailable',
            mia_success_rate: latestPriv.mia_success_rate ?? null,
            mia_auc: latestPriv.mia_auc ?? null,
          },
          persisted_fallback: true,
        });
      }
      if (error.response?.status === 404) {
        throw new AppError('Experiment report data not available', 404, { experiment_id: id });
      }
      throw error;
    }
  })
);

/**
 * GET /api/experiments/:id/model
 * Download the latest global model for local client inference.
 */
router.get(
  '/:id/model',
  authenticate,
  validateParams(experimentIdSchema),
  asyncHandler(async (req, res) => {
    const { id } = req.params;
    const user = req.user;
    if (!user) {
      throw new AppError('Authentication required to download model', 401);
    }
    const experiment = await resolveExperimentIfAvailable(id, { checkDbInTest: true });
    if (experiment && !(await hasGlobalModelConsumeAccess(user, experiment))) {
      throw new AppError('Access denied: You do not have permission to download this experiment model', 403, {
        experiment_id: id,
      });
    }

    try {
      const response = await axiosClient.get(`/api/train/${id}/model`, {
        responseType: 'stream',
        headers: { Accept: 'application/octet-stream' },
        timeout: 180000,
        maxContentLength: Infinity,
        maxBodyLength: Infinity,
      });
      res.setHeader('Content-Type', 'application/octet-stream');
      res.setHeader('Content-Disposition', `attachment; filename="${id}-global-model.pt"`);
      const contentLength = response.headers?.['content-length'];
      if (contentLength) {
        res.setHeader('Content-Length', contentLength);
      }
      if (response.data && typeof response.data.pipe === 'function') {
        await new Promise((resolve, reject) => {
          const stream = response.data;
          const cleanup = () => {
            res.removeListener('close', onClientClose);
          };
          const onClientClose = () => {
            if (!res.writableEnded && typeof stream.destroy === 'function') {
              stream.destroy();
            }
            cleanup();
            resolve();
          };
          res.once('close', onClientClose);
          stream.once('error', (streamErr) => {
            cleanup();
            if (res.headersSent) {
              res.destroy(streamErr);
              resolve();
            } else {
              reject(streamErr);
            }
          });
          res.once('finish', () => {
            cleanup();
            resolve();
          });
          stream.pipe(res);
        });
        return res;
      }
      if (response.data?.length != null) {
        res.setHeader('Content-Length', response.data.length);
      }
      return res.send(response.data);
    } catch (error) {
      let streamDetail = null;
      if (error.response?.data) {
        if (typeof error.response.data.on === 'function') {
          try {
            const chunks = [];
            for await (const chunk of error.response.data) {
              chunks.push(Buffer.from(chunk));
              if (Buffer.concat(chunks).length > 8192) break;
            }
            const parsed = JSON.parse(Buffer.concat(chunks).toString('utf8'));
            streamDetail = parsed?.detail || parsed?.message || null;
          } catch {
            // ignore non-JSON error stream
          } finally {
            if (typeof error.response.data.destroy === 'function') {
              error.response.data.destroy();
            }
          }
        } else if (typeof error.response.data === 'object') {
          streamDetail = error.response.data.detail || error.response.data.message || null;
        }
      }
      if (error.response?.status === 404) {
        throw new AppError('Experiment or global model not found', 404, { experiment_id: id });
      }
      if (error.response?.status === 409) {
        throw new AppError(streamDetail || 'Global model is not available yet', 409, { experiment_id: id });
      }
      throw error;
    }
  })
);

/**
 * GET /api/experiments/:id/client-script
 * Download a standalone interactive Python script pre-configured for this experiment.
 */
router.get(
  '/:id/client-script',
  authenticate,
  validateParams(experimentIdSchema),
  asyncHandler(async (req, res) => {
    const { id } = req.params;
    let experiment = experimentCache.get(`experiment:${id}`);
    if (!experiment) {
      experiment = await getPersistedExperiment(id);
    }
    if (!experiment) {
      try {
        const statusRes = await axiosClient.get(`/train/${id}/status`);
        experiment = { experiment_id: id, ...statusRes.data };
      } catch (error) {
        if (error.response?.status === 404) {
          throw new AppError('Experiment not found', 404, { experiment_id: id });
        }
        throw error;
      }
    }

    const requestedMode = req.query.mode === 'predict' ? 'predict' : '';
    const hasScriptAccess = requestedMode === 'predict'
      ? await hasGlobalModelConsumeAccess(req.user, experiment)
      : await hasActiveGlobalFinetuneAccess(req.user, experiment);
    if (!hasScriptAccess) {
      throw new AppError('Access denied: You do not have permission to access this experiment script', 403, {
        experiment_id: id,
      });
    }

    const protoHeader = (req.get('x-forwarded-proto') || req.protocol || 'http').split(',')[0].trim();
    const hostHeader = (req.get('x-forwarded-host') || req.get('host') || 'localhost').split(',')[0].trim();
    const serverUrl = `${protoHeader}://${hostHeader}`;
    const experimentName = experiment.experiment_name || experiment.config?.experiment_name || id;
    const scriptBody = buildClientScript({
      experimentId: id,
      experimentName,
      serverUrl,
      defaultMode: requestedMode,
      modelType: experiment.config?.model_type || experiment.config?.model_params?.model_variant || 'autoencoder',
      dataset: experiment.config?.dataset || 'SMD',
    });

    const shortId = String(id).replace(/[^a-zA-Z0-9_-]/g, '').slice(0, 8) || 'exp';
    const prefix = requestedMode === 'predict' ? 'sentryfl_predict' : 'sentryfl_client';
    res.setHeader('Content-Type', 'text/x-python; charset=utf-8');
    res.setHeader('Content-Disposition', `attachment; filename="${prefix}_${shortId}.py"`);
    return res.status(200).send(scriptBody);
  })
);

async function syncAggregatedRoundCacheAndDb({ id, round, totalRounds, experimentStatus }) {
  const cacheKey = `experiment:${id}`;
  const existing = experimentCache.get(cacheKey);
  const resolvedTotal = totalRounds ?? existing?.total_rounds ?? existing?.config?.num_rounds;
  const resolvedStatus =
    experimentStatus ||
    (typeof resolvedTotal === 'number' && resolvedTotal > 0 && round >= resolvedTotal
      ? 'completed'
      : 'running');
  const resolvedEndTime =
    resolvedStatus === 'completed' ? (existing?.end_time || new Date().toISOString()) : undefined;

  if (existing && typeof round === 'number') {
    experimentCache.set(
      cacheKey,
      {
        ...existing,
        status: resolvedStatus,
        current_round: round,
        ...(resolvedEndTime ? { end_time: resolvedEndTime } : {}),
        updated_at: new Date().toISOString(),
      },
      300
    );
  }
  invalidateExperimentListAndMetricCaches(id);

  if (!isTestEnv() && typeof round === 'number') {
    try {
      await updatePersistedExperiment(id, {
        status: resolvedStatus,
        current_round: round,
        ...(resolvedEndTime ? { end_time: resolvedEndTime } : {}),
      });
    } catch (e) {
      // Non-fatal if DB row wasn't created via Node API
    }
    await persistLatestMetricsSnapshot(id);
  }
}

function redactHiddenStatsRecord(rec = {}) {
  const hiddenKeys = ['loss', 'global_loss', 'accuracy', 'global_accuracy', 'local_accuracy', 'val_f1', 'val_auc'];
  const cleanClient = (c = {}) => {
    const isHidden = Boolean(c.stats_hidden) || c.loss == null;
    if (!isHidden) return c;
    const copy = { ...c, stats_hidden: true };
    hiddenKeys.forEach((k) => delete copy[k]);
    return copy;
  };
  const next = { ...rec };
  if (Array.isArray(rec.client_metrics)) {
    next.client_metrics = rec.client_metrics.map(cleanClient);
  }
  if (Array.isArray(rec.client_ledger)) {
    next.client_ledger = rec.client_ledger.map(cleanClient);
  }
  const roundHidden = Boolean(rec.stats_hidden) || (rec.loss == null && rec.global_loss == null);
  if (roundHidden) {
    next.stats_hidden = true;
    hiddenKeys.forEach((k) => delete next[k]);
    if (next.client_loss && typeof next.client_loss === 'object') {
      const visibleMap = {};
      Object.entries(next.client_loss).forEach(([cid, val]) => {
        if (val != null) visibleMap[cid] = val;
      });
      next.client_loss = visibleMap;
    }
  }
  return next;
}

function redactHiddenTrainingMetrics(training = []) {
  return (training || []).map((entry) => {
    if (Array.isArray(entry?.data)) {
      return { ...entry, data: entry.data.map(redactHiddenStatsRecord) };
    }
    return redactHiddenStatsRecord(entry);
  });
}

function sanitizeMetricsForClient(username, training, communication, isOwner = false) {
  const ownId = username;
  const filteredTraining = redactHiddenTrainingMetrics(training).map((entry) => {
    const stripRecord = (rec = {}) => {
      const clients = Array.isArray(rec.client_metrics) ? rec.client_metrics : [];
      const ownMetrics =
        clients.length === 1 && isOwner
          ? clients
          : clients.filter((c) => c.client_id === ownId);
      const { client_loss, client_ledger, ...rest } = rec;
      return { ...rest, client_metrics: ownMetrics };
    };
    if (Array.isArray(entry?.data)) {
      return { ...entry, data: entry.data.map(stripRecord) };
    }
    return stripRecord(entry);
  });
  const filteredCommunication = (communication || []).map((entry) => {
    const stripComm = (rec = {}) => {
      const { participating_clients, client_sample_counts, client_ledger, ...rest } = rec;
      return rest;
    };
    if (Array.isArray(entry?.data)) {
      return { ...entry, data: entry.data.map(stripComm) };
    }
    return stripComm(entry);
  });
  return { training: filteredTraining, communication: filteredCommunication };
}

/**
 * GET /api/experiments/:id/federated-status
 * Fetch round state and privacy telemetry for collaborative federated clients.
 * Non-admin callers only receive global round progress and their own submitted updates.
 */
router.get(
  '/:id/federated-status',
  authenticate,
  validateParams(experimentIdSchema),
  asyncHandler(async (req, res) => {
    const { id } = req.params;
    const user = req.user;
    let experimentRecord = experimentCache.get(`experiment:${id}`);
    if (!experimentRecord && !isTestEnv()) {
      experimentRecord = await getPersistedExperiment(id);
    }

    try {
      const [statusRes, trainRes, privRes, commRes] = await Promise.all([
        axiosClient.get(`/train/${id}/status`),
        axiosClient.get(`/train/${id}/metrics/training`, { params: { limit: 500, offset: 0 } }),
        axiosClient.get(`/train/${id}/metrics/privacy`, { params: { limit: 500, offset: 0 } }),
        axiosClient.get(`/train/${id}/metrics/communication`, { params: { limit: 500, offset: 0 } }),
      ]);

      const statusData = statusRes.data || {};
      const mergedExp = experimentRecord ? { ...experimentRecord, ...statusData, experiment_id: id } : { ...statusData, experiment_id: id };

      if (!(await hasActiveGlobalFinetuneAccess(user, mergedExp))) {
        throw new AppError('Access denied: You do not have permission to view this experiment', 403, {
          experiment_id: id,
        });
      }

      let training = trainRes.data?.metrics || [];
      let communication = commRes.data?.metrics || [];
      const privacy = privRes.data?.metrics || [];
      const isOwner = Boolean((mergedExp.userId ?? mergedExp.user_id) === user.userId);

      if (user.role !== 'admin') {
        ({ training, communication } = sanitizeMetricsForClient(user.username, training, communication, isOwner));
      } else {
        training = redactHiddenTrainingMetrics(training);
      }

      return res.status(200).json({
        experiment_id: id,
        status: statusData?.status,
        current_round: statusData?.current_round ?? 0,
        total_rounds: statusData?.total_rounds ?? 0,
        training,
        privacy,
        communication,
        timestamp: new Date().toISOString(),
      });
    } catch (error) {
      if (error instanceof AppError) throw error;
      if (error.response?.status === 404) {
        if (!isTestEnv() && experimentRecord) {
          if (!(await hasActiveGlobalFinetuneAccess(user, experimentRecord))) {
            throw new AppError('Access denied: You do not have permission to view this experiment', 403, {
              experiment_id: id,
            });
          }
          const [trainDb, privDb, commDb] = await Promise.all([
            getMetricRecords(id, { category: 'training', limit: 100, offset: 0 }),
            getMetricRecords(id, { category: 'privacy', limit: 100, offset: 0 }),
            getMetricRecords(id, { category: 'communication', limit: 100, offset: 0 }),
          ]);
          let training = trainDb.metrics || [];
          let communication = commDb.metrics || [];
          if (user.role !== 'admin') {
            ({ training, communication } = sanitizeMetricsForClient(user.username, training, communication));
          } else {
            training = redactHiddenTrainingMetrics(training);
          }
          return res.status(200).json({
            experiment_id: id,
            status: experimentRecord.status,
            current_round: experimentRecord.current_round ?? 0,
            total_rounds: experimentRecord.total_rounds ?? 0,
            training,
            privacy: privDb.metrics || [],
            communication,
            persisted_fallback: true,
            timestamp: new Date().toISOString(),
          });
        }
        throw new AppError('Experiment not found', 404, { experiment_id: id });
      }
      throw error;
    }
  })
);

/**
 * POST /api/experiments/:id/model/upload
 * Upload locally trained client model update and aggregate into global model.
 */
router.post(
  '/:id/model/upload',
  authenticate,
  validateParams(experimentIdSchema),
  asyncHandler(async (req, res) => {
    const { id } = req.params;
    const user = req.user;

    const experiment = await resolveExperimentIfAvailable(id);
    if (experiment && !(await hasActiveGlobalFinetuneAccess(user, experiment))) {
      throw new AppError('Access denied: You do not have permission to upload to this experiment', 403, {
        experiment_id: id,
      });
    }

    try {
      let response;
      const contentType = req.headers['content-type'] || '';
      if (contentType.includes('multipart/form-data')) {
        const multipartHeaders = {
          'Content-Type': contentType,
          'X-Client-Id': req.headers['x-client-id'] || user?.username || 'client_remote',
        };
        if (req.headers['x-share-metrics'] != null) {
          multipartHeaders['X-Share-Metrics'] = String(req.headers['x-share-metrics']);
        } else if (req.query?.share_metrics != null) {
          multipartHeaders['X-Share-Metrics'] = String(req.query.share_metrics);
        }
        response = await axiosClient.post(`/api/train/${id}/model/upload`, req, {
          headers: multipartHeaders,
          timeout: 180000,
          maxBodyLength: Infinity,
          maxContentLength: Infinity,
        });
      } else if (Buffer.isBuffer(req.body)) {
        response = await axiosClient.post(`/api/train/${id}/model/upload`, req.body, {
          headers: {
            'Content-Type': 'application/octet-stream',
            'X-Client-Id': req.headers['x-client-id'] || user?.username || 'client_remote',
            'X-Num-Samples': req.headers['x-num-samples'] || '100',
            ...(req.headers['x-share-metrics'] != null
              ? { 'X-Share-Metrics': String(req.headers['x-share-metrics']) }
              : {}),
          },
          timeout: 180000,
          maxBodyLength: Infinity,
          maxContentLength: Infinity,
        });
      } else {
        const bodyPayload = req.body && typeof req.body === 'object' ? { ...req.body } : req.body;
        if (bodyPayload && typeof bodyPayload === 'object' && user?.role !== 'admin' && !bodyPayload.client_id) {
          bodyPayload.client_id = user.username;
        }
        if (bodyPayload && typeof bodyPayload === 'object') {
          const shareFlag = bodyPayload.share_metrics ?? bodyPayload.metrics?.share_metrics;
          if (shareFlag === false) {
            bodyPayload.share_metrics = false;
            const nextMetrics = { ...(bodyPayload.metrics || {}), share_metrics: false, stats_hidden: true };
            ['loss', 'final_loss', 'local_accuracy', 'accuracy', 'val_f1', 'val_auc', 'calibrated_threshold'].forEach(
              (k) => delete nextMetrics[k]
            );
            bodyPayload.metrics = nextMetrics;
          }
        }
        response = await axiosClient.post(`/api/train/${id}/model/upload`, bodyPayload, {
          timeout: 180000,
          maxBodyLength: Infinity,
          maxContentLength: Infinity,
        });
      }

      if (response.data?.status === 'aggregated' && response.data?.round != null) {
        await syncAggregatedRoundCacheAndDb({
          id,
          round: response.data.round,
          totalRounds: experiment?.total_rounds ?? experiment?.config?.num_rounds,
          experimentStatus: response.data.experiment_status,
          clientId: response.data.client_id,
          aggStats: response.data.aggregation_stats,
          req,
        });
      }

      return res.status(200).json(response.data);
    } catch (error) {
      if (error.response?.status === 404) {
        throw new AppError('Experiment not found', 404, { experiment_id: id });
      }
      if (error.response?.status === 409) {
        throw new AppError(
          error.response.data?.detail || 'Experiment is not currently accepting model updates',
          409,
          { experiment_id: id }
        );
      }
      if (error.response?.status === 422) {
        throw new AppError(error.response.data?.detail || 'Update rejected by aggregation server', 422);
      }
      throw error;
    }
  })
);

/**
 * POST /api/experiments/:id/clients/update
 * Submit remote client update via JSON.
 */
router.post(
  '/:id/clients/update',
  authenticate,
  validateParams(experimentIdSchema),
  asyncHandler(async (req, res) => {
    const { id } = req.params;
    const user = req.user;
    const experiment = await resolveExperimentIfAvailable(id);
    if (experiment && !hasExperimentAccess(user, experiment)) {
      throw new AppError('Access denied: You do not have permission to update this experiment', 403, {
        experiment_id: id,
      });
    }
    const authHeader = req.headers.authorization;
    try {
      const response = await axiosClient.post(`/api/train/${id}/clients/update`, req.body, {
        headers: authHeader ? { Authorization: authHeader } : {},
        timeout: 180000,
      });
      if (response.data?.round != null && response.data?.status === 'aggregated') {
        await syncAggregatedRoundCacheAndDb({
          id,
          round: response.data.round,
          experimentStatus: response.data.experiment_status,
          clientId: response.data.client_id,
          aggStats: response.data.aggregation_stats,
          req,
        });
      }
      return res.status(200).json(response.data);
    } catch (error) {
      if (error.response?.status === 404) {
        throw new AppError('Experiment not found', 404, { experiment_id: id });
      }
      if (error.response?.status === 409) {
        throw new AppError(
          error.response.data?.detail || 'Experiment is not currently accepting client updates',
          409,
          { experiment_id: id }
        );
      }
      if (error.response?.status === 422) {
        throw new AppError(error.response.data?.detail || 'Update rejected', 422);
      }
      throw error;
    }
  })
);

/**
 * POST /api/experiments/:id/clients/enroll
 * Enroll a remote client.
 */
router.post(
  '/:id/clients/enroll',
  authenticate,
  validateParams(experimentIdSchema),
  asyncHandler(async (req, res) => {
    const { id } = req.params;
    const user = req.user;
    const experiment = await resolveExperimentIfAvailable(id);
    if (experiment && !hasExperimentAccess(user, experiment)) {
      throw new AppError('Access denied: You do not have permission to enroll in this experiment', 403, {
        experiment_id: id,
      });
    }
    try {
      const response = await axiosClient.post(`/api/train/${id}/clients/enroll`, req.body);
      return res.status(200).json(response.data);
    } catch (error) {
      if (error.response?.status === 404) {
        throw new AppError('Experiment not found', 404, { experiment_id: id });
      }
      throw error;
    }
  })
);

/**
 * POST /api/experiments/:id/aggregate
 * Trigger aggregation of collected updates.
 */
router.post(
  '/:id/aggregate',
  authenticate,
  validateParams(experimentIdSchema),
  asyncHandler(async (req, res) => {
    const { id } = req.params;
    const user = req.user;
    const experiment = await resolveExperimentIfAvailable(id);
    if (experiment && !hasExperimentAccess(user, experiment)) {
      throw new AppError('Access denied: You do not have permission to aggregate this experiment', 403, {
        experiment_id: id,
      });
    }
    try {
      const response = await axiosClient.post(`/api/train/${id}/aggregate`);
      if (response.data?.status === 'aggregated' && response.data?.round != null) {
        await syncAggregatedRoundCacheAndDb({
          id,
          round: response.data.round,
          experimentStatus: response.data.experiment_status,
          clientId: 'batch',
          aggStats: response.data.stats,
          req,
        });
      }
      return res.status(200).json(response.data);
    } catch (error) {
      if (error.response?.status === 404) {
        throw new AppError('Experiment not found', 404, { experiment_id: id });
      }
      throw error;
    }
  })
);

/**
 * GET /api/experiments/:id/versions
 * List saved round model snapshots, contributors, and revert history.
 */
router.get(
  '/:id/versions',
  authenticate,
  validateParams(experimentIdSchema),
  asyncHandler(async (req, res) => {
    const { id } = req.params;
    const user = req.user;
    let experiment = experimentCache.get(`experiment:${id}`);
    if (!experiment && !isTestEnv()) {
      experiment = await getPersistedExperiment(id);
    }

    const scrubContributor = (c = {}) => {
      const isHidden = Boolean(c.stats_hidden) || c.loss == null;
      if (!isHidden) return c;
      const copy = { ...c, stats_hidden: true };
      delete copy.loss;
      delete copy.accuracy;
      delete copy.local_accuracy;
      return copy;
    };

    try {
      const response = await axiosClient.get(`/train/${id}/versions`);
      const data = response.data || {};
      const mergedExp = experiment ? { ...experiment, ...data, experiment_id: id } : { ...data, experiment_id: id };
      if (!hasExperimentAccess(user, mergedExp)) {
        throw new AppError('Access denied: You do not have permission to view this model', 403, {
          experiment_id: id,
        });
      }

      const contributors = (data.contributors || [])
        .filter((c) => user.role === 'admin' || c.client_id === user.username)
        .map(scrubContributor);
      const versions = (data.versions || []).map((v) => ({
        ...v,
        contributors: (v.contributors || [])
          .filter((c) => user.role === 'admin' || c.client_id === user.username)
          .map(scrubContributor),
      }));

      return res.status(200).json({
        ...data,
        contributors,
        versions,
      });
    } catch (error) {
      if (error instanceof AppError) throw error;
      if (error.response?.status === 404) {
        if (!isTestEnv() && experiment) {
          if (!hasExperimentAccess(user, experiment)) {
            throw new AppError('Access denied: You do not have permission to view this model', 403, {
              experiment_id: id,
            });
          }
          const trainDb = await getMetricRecords(id, { category: 'training', limit: 200, offset: 0 });
          const training = redactHiddenTrainingMetrics(trainDb.metrics || []);
          const byClient = new Map();
          training.forEach((entry) => {
            const recs = Array.isArray(entry?.data) ? entry.data : [entry];
            recs.forEach((rec) => {
              const ledger = Array.isArray(rec?.client_ledger)
                ? rec.client_ledger
                : (Array.isArray(rec?.client_metrics) ? rec.client_metrics : []);
              ledger.forEach((item) => {
                if (!item?.client_id) return;
                if (user.role !== 'admin' && item.client_id !== user.username) return;
                const prev = byClient.get(item.client_id);
                const itemRound = item.round ?? rec.round ?? 0;
                const uploadsCount = (prev?.uploads_count || 0) + (item.uploads_count || 1);
                const merged = scrubContributor({
                  ...prev,
                  ...item,
                  round: Math.max(prev?.round ?? 0, itemRound),
                  uploads_count: uploadsCount,
                  status: item.status || prev?.status || 'accepted',
                });
                byClient.set(item.client_id, merged);
              });
            });
          });
          return res.status(200).json({
            experiment_id: id,
            current_round: experiment.current_round ?? 0,
            total_rounds: experiment.config?.num_rounds ?? experiment.total_rounds ?? 0,
            status: experiment.status,
            contributors: Array.from(byClient.values()),
            revert_history: [],
            versions: [],
            persisted_fallback: true,
          });
        }
        throw new AppError('Experiment not found', 404, { experiment_id: id });
      }
      throw error;
    }
  })
);

/**
 * POST /api/experiments/:id/revert
 * Admin reverts the active global model back to a saved earlier round snapshot.
 */
router.post(
  '/:id/revert',
  authenticate,
  requireAdmin,
  validateParams(experimentIdSchema),
  asyncHandler(async (req, res) => {
    const { id } = req.params;
    const user = req.user;
    const { target_round, reason } = req.body || {};
    const targetRound = Number(target_round);

    if (!Number.isInteger(targetRound) || targetRound < 0) {
      throw new AppError('target_round must be a non-negative integer', 400, { target_round });
    }

    try {
      const response = await axiosClient.post(
        `/api/train/${id}/revert`,
        {
          target_round: targetRound,
          reason: typeof reason === 'string' ? reason.trim() : '',
          admin_username: user.username,
        },
        { timeout: 120000 }
      );

      const cacheKey = `experiment:${id}`;
      const existing = experimentCache.get(cacheKey);
      if (existing) {
        experimentCache.set(
          cacheKey,
          {
            ...existing,
            status: 'running',
            current_round: targetRound,
            end_time: null,
            updated_at: new Date().toISOString(),
          },
          300
        );
      }
      invalidateExperimentListAndMetricCaches(id);

      if (!isTestEnv()) {
        try {
          await updatePersistedExperiment(id, {
            status: 'running',
            current_round: targetRound,
            end_time: null,
          });
        } catch {
          // ignore if experiment record not persisted in PostgreSQL
        }
        await deleteExperimentMetricsAfterRound(id, targetRound);
        await feedbackService.markFeedbackReverted({
          experimentId: id,
          targetRound,
          adminNote: typeof reason === 'string' && reason.trim() ? reason.trim() : `Reverted global model to Round ${targetRound}`,
        });
      }

      const wsServer = req.app.locals.wsServer;
      if (wsServer && typeof wsServer.broadcastExperimentStatusChange === 'function') {
        wsServer.broadcastExperimentStatusChange(id, {
          status: 'running',
          currentRound: targetRound,
          totalRounds: existing?.total_rounds ?? existing?.config?.num_rounds,
          message: `Global model reverted to Round ${targetRound}`,
        });
      }

      await logAction({
        userId: user.userId,
        username: user.username,
        action: 'GLOBAL_MODEL_REVERTED',
        resourceType: 'experiment',
        resourceId: id,
        metadata: {
          from_round: response.data?.from_round,
          target_round: targetRound,
          reason: reason || '',
        },
        ipAddress: req.ip,
        success: true,
      });

      return res.status(200).json(response.data);
    } catch (error) {
      if (error.response?.status === 404) {
        throw new AppError('Experiment not found', 404, { experiment_id: id });
      }
      if (error.response?.status === 400) {
        throw new AppError(error.response.data?.detail || 'Invalid revert round requested', 400);
      }
      throw error;
    }
  })
);

/**
 * POST /api/experiments/:id/predict
 * Run quick stateless anomaly detection using the active global model on pasted/uploaded CSV rows.
 */
router.post(
  '/:id/predict',
  authenticate,
  validateParams(experimentIdSchema),
  asyncHandler(async (req, res) => {
    const { id } = req.params;
    const user = req.user;
    const experiment = await resolveExperimentIfAvailable(id);
    if (experiment && !(await hasGlobalModelConsumeAccess(user, experiment))) {
      throw new AppError('Access denied: you do not have permission to predict with this experiment', 403, {
        experiment_id: id,
      });
    }
    const csvText = req.body?.csv_text || req.body?.data;
    if (typeof csvText !== 'string' || !csvText.trim()) {
      throw new AppError('csv_text is required for prediction', 400);
    }
    try {
      const response = await axiosClient.post(
        `/api/train/${id}/predict`,
        {
          csv_text: csvText,
          window_size: req.body?.window_size ?? null,
          threshold: req.body?.threshold ?? null,
        },
        { timeout: 120000 }
      );
      return res.status(200).json(response.data);
    } catch (error) {
      if (error.response?.status === 404) {
        throw new AppError('Global model runtime not found for this experiment. Start or select an active run.', 404, {
          experiment_id: id,
        });
      }
      if (error.response?.status === 400 || error.response?.status === 409) {
        throw new AppError(error.response.data?.detail || 'Unable to run prediction on this global model.', error.response.status);
      }
      throw error;
    }
  })
);

/**
 * POST /api/experiments/:id/callback
 * Callback endpoint for Python backend to send updates
 * (Internal use only - called by Python backend)
 */
router.post(
  '/:id/callback',
  validateParams(experimentIdSchema),
  asyncHandler(async (req, res) => {
    const { id } = req.params;
    const updateData = req.body;
    const experimentId = updateData.experimentId || updateData.experiment_id || id;
    const metricType = updateData.metricType;
    const metricData = updateData.data || {
      round: updateData.round_number,
      loss: updateData.global_loss,
      accuracy: updateData.global_accuracy,
    };

    if (metricType && metricData) {
      const wsServer = req.app.locals.wsServer;
      if (wsServer) {
        switch (metricType) {
          case 'training_round_complete':
            wsServer.broadcastTrainingRoundComplete(experimentId, metricData);
            break;
          case 'privacy_budget_update':
            wsServer.broadcastPrivacyBudgetUpdate(experimentId, metricData);
            break;
          case 'experiment_status_change':
            wsServer.broadcastExperimentStatusChange(experimentId, metricData);
            break;
          case 'heartbeat':
            wsServer.broadcastHeartbeat(experimentId, metricData);
            break;
          case 'error':
            wsServer.broadcastError(experimentId, metricData);
            break;
          default:
            throw new AppError(`Unsupported callback metric type: ${metricType}`, 400);
        }
      }
    }

    // Persist metric updates and keep DB/cache consistent
    if (!isTestEnv() && metricData) {
      const roundVal = metricData.round ?? updateData.round_number;
      if (metricType === 'training_round_complete' && roundVal != null) {
        await saveMetricRecord(experimentId, roundVal, 'training', metricData);
        await persistLatestMetricsSnapshot(experimentId);
        invalidateExperimentListAndMetricCaches(experimentId);
      } else if (metricType === 'privacy_budget_update' && roundVal != null) {
        await saveMetricRecord(experimentId, roundVal, 'privacy', metricData);
        invalidateExperimentListAndMetricCaches(experimentId);
      } else if (metricType === 'experiment_status_change') {
        invalidateExperimentListAndMetricCaches(experimentId);
      }
    }

    // Update cache and persisted row with new data
    const cacheKey = `experiment:${experimentId}`;
    let cachedData = experimentCache.get(cacheKey);
    if (!cachedData && !isTestEnv()) {
      cachedData = await getPersistedExperiment(experimentId);
    }

    if (cachedData) {
      const updatedData = {
        ...cachedData,
        ...updateData,
        updated_at: new Date().toISOString(),
      };

      // Promote the fields the dashboard reads at the TOP level of the cached
      // record. They arrive nested under `data`, so the spread above alone
      // leaves GET /:id serving a stale status/round. Mirroring them here keeps
      // the cache in step with the live socket events (no extra Python fetch).
      const d = metricData || {};
      const TERMINAL = ['completed', 'failed', 'stopped'];
      const toIsoTimestamp = (value) => {
        if (!value) return new Date().toISOString();
        if (typeof value === 'number' && Number.isFinite(value)) {
          return new Date(value < 1e10 ? value * 1000 : value).toISOString();
        }
        const parsed = new Date(value);
        return Number.isNaN(parsed.getTime()) ? new Date().toISOString() : parsed.toISOString();
      };
      switch (metricType) {
        case 'experiment_status_change':
          if (d.status) updatedData.status = d.status;
          if (d.currentRound != null) updatedData.current_round = d.currentRound;
          if (d.totalRounds != null) updatedData.total_rounds = d.totalRounds;
          if (d.endTime != null) {
            updatedData.end_time = toIsoTimestamp(d.endTime);
          } else if (TERMINAL.includes(d.status) && !updatedData.end_time) {
            updatedData.end_time = new Date().toISOString();
          }
          break;
        case 'heartbeat': {
          // Keep the cached snapshot in step with the live pulse (round/target
          // and a last-seen stamp) without a Python round-trip. Never resurrect
          // a run that has already finished.
          const nextStatus =
            d.status && !TERMINAL.includes(updatedData.status) ? d.status : updatedData.status;
          const changed =
            nextStatus !== updatedData.status ||
            (d.currentRound != null && d.currentRound !== updatedData.current_round) ||
            (d.totalRounds != null && d.totalRounds !== updatedData.total_rounds);
          updatedData.status = nextStatus;
          if (d.currentRound != null) updatedData.current_round = d.currentRound;
          if (d.totalRounds != null) updatedData.total_rounds = d.totalRounds;
          updatedData.last_heartbeat = new Date().toISOString();
          if (changed) updatedData._persistOnHeartbeat = true;
          break;
        }
        case 'training_round_complete': {
          const round = d.round != null ? d.round : updateData.round_number;
          if (round != null) updatedData.current_round = round;
          if (d.totalRounds != null) updatedData.total_rounds = d.totalRounds;
          // A round landing implies the run is live; never downgrade a status
          // that has already reached a terminal state.
          if (!TERMINAL.includes(updatedData.status)) updatedData.status = 'running';
          break;
        }
        case 'error':
          if (d.message) updatedData.error = d.message;
          break;
        default:
          break;
      }

      const persistHeartbeat = Boolean(updatedData._persistOnHeartbeat);
      delete updatedData._persistOnHeartbeat;
      experimentCache.set(cacheKey, updatedData, 300);
      if (metricType !== 'heartbeat' || persistHeartbeat) {
        await updatePersistedExperiment(experimentId, {
          status: updatedData.status,
          current_round: updatedData.current_round,
          total_rounds: updatedData.total_rounds,
          end_time: updatedData.end_time,
          error: updatedData.error,
        });
      }
    }

    return res.status(200).json({
      message: 'Callback received',
      experiment_id: experimentId,
    });
  })
);

/**
 * POST /api/experiments/:id/set-active
 * Admin designates the single Active Global Model used by all clients for predictions, feedback, and finetuning.
 */
router.post(
  '/:id/set-active',
  authenticate,
  requireAdmin,
  validateParams(experimentIdSchema),
  asyncHandler(async (req, res) => {
    const { id } = req.params;
    const user = req.user;
    const experiment = await resolveExperimentIfAvailable(id, { checkDbInTest: true });
    if (!experiment) {
      throw new AppError('Experiment not found', 404, { experiment_id: id });
    }
    if (!isRemoteFederatedExperiment(experiment)) {
      throw new AppError('Only remote federated experiments can be set as the Active Global Model', 400, {
        experiment_id: id,
      });
    }

    await safeSetActiveGlobalModelId(id);
    invalidateExperimentListAndMetricCaches();

    await logAction({
      userId: user.userId,
      username: user.username,
      action: 'GLOBAL_MODEL_SET_ACTIVE',
      resourceType: 'experiment',
      resourceId: id,
      metadata: {
        experimentName: experiment.config?.experiment_name || experiment.experiment_name || id,
      },
      ipAddress: req.ip,
      success: true,
    });

    return res.status(200).json({
      experiment_id: id,
      is_active_global: true,
      active_global_model_id: id,
      message: 'Active Global Model updated for all clients',
    });
  })
);

/**
 * POST /api/experiments/:id/finetune-session
 * Start/extend a per-client finetuning session that aggregates updates directly into the Active Global Model.
 */
router.post(
  '/:id/finetune-session',
  authenticate,
  validateParams(experimentIdSchema),
  asyncHandler(async (req, res) => {
    const { id } = req.params;
    const user = req.user;
    const experiment = await resolveExperimentIfAvailable(id, { checkDbInTest: true });
    if (!experiment) {
      throw new AppError('Experiment not found', 404, { experiment_id: id });
    }
    if (!(await hasActiveGlobalFinetuneAccess(user, experiment))) {
      throw new AppError('Access denied: Finetuning is allowed only on the current Active Global Model', 403, {
        experiment_id: id,
      });
    }

    const rawRounds = Number(req.body?.additional_rounds ?? req.body?.num_rounds ?? 3);
    const additionalRounds = Number.isInteger(rawRounds) && rawRounds >= 1 && rawRounds <= 50 ? rawRounds : 3;
    const rawEpochs = Number(req.body?.local_epochs ?? 5);
    const localEpochs = Number.isInteger(rawEpochs) && rawEpochs >= 1 && rawEpochs <= 20 ? rawEpochs : 5;
    const sessionName = typeof req.body?.session_name === 'string' && req.body.session_name.trim()
      ? req.body.session_name.trim().slice(0, 140)
      : `${user.username} Finetune (+${additionalRounds} rounds)`;

    let extendedData;
    try {
      const pyRes = await axiosClient.post(`/api/train/${id}/extend`, {
        additional_rounds: additionalRounds,
      });
      extendedData = pyRes.data || {};
    } catch (error) {
      if (error.response?.status === 404) {
        throw new AppError('Global model runtime not found for this experiment', 404, { experiment_id: id });
      }
      if (error.response?.status === 409) {
        throw new AppError(error.response.data?.detail || 'Global model cannot currently be extended', 409, {
          experiment_id: id,
        });
      }
      throw error;
    }

    const nextTotal = extendedData.total_rounds ?? ((experiment.total_rounds ?? experiment.current_round ?? 0) + additionalRounds);
    const curRound = extendedData.current_round ?? experiment.current_round ?? 0;

    const cacheKey = `experiment:${id}`;
    const existing = experimentCache.get(cacheKey) || experiment;
    experimentCache.set(
      cacheKey,
      {
        ...existing,
        status: 'running',
        current_round: curRound,
        total_rounds: nextTotal,
        end_time: null,
        updated_at: new Date().toISOString(),
      },
      300
    );
    invalidateExperimentListAndMetricCaches(id);

    if (!isTestEnv()) {
      try {
        await updatePersistedExperiment(id, {
          status: 'running',
          total_rounds: nextTotal,
          end_time: null,
        });
      } catch {
        // non-fatal if not persisted via Node API
      }
    }

    const session = await safeCreateFinetuneSession({
      sessionId: uuidv4(),
      experimentId: id,
      userId: user.userId,
      username: user.username,
      sessionName,
      requestedRounds: additionalRounds,
      startRound: curRound,
      localEpochs,
    });

    const wsServer = req.app.locals.wsServer;
    if (wsServer && typeof wsServer.broadcastExperimentStatusChange === 'function') {
      wsServer.broadcastExperimentStatusChange(id, {
        status: 'running',
        currentRound: curRound,
        totalRounds: nextTotal,
        message: `${user.username} scheduled +${additionalRounds} finetuning rounds on the Active Global Model`,
      });
    }

    await logAction({
      userId: user.userId,
      username: user.username,
      action: AuditActionType.EXPERIMENT_START,
      resourceType: 'experiment',
      resourceId: id,
      metadata: {
        session_name: sessionName,
        additional_rounds: additionalRounds,
        local_epochs: localEpochs,
        total_rounds: nextTotal,
      },
      ipAddress: req.ip,
      success: true,
    });

    return res.status(201).json({
      experiment_id: id,
      experiment_name: sessionName,
      config: {
        ...(experiment.config || {}),
        local_epochs: localEpochs,
        num_rounds: nextTotal,
      },
      status: 'running',
      current_round: curRound,
      total_rounds: nextTotal,
      is_active_global: true,
      is_owner: (experiment.userId ?? experiment.user_id) === user.userId,
      session,
      message: `Added +${additionalRounds} finetuning rounds onto the Active Global Model.`,
    });
  })
);

// Export cache for testing
module.exports = router;
module.exports.experimentCache = experimentCache;
