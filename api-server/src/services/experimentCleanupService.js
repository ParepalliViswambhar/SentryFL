/**
 * Automatic 24-hour expiration and purge service for uncompleted experiments.
 */

const db = require('../db/connection');
const axiosClient = require('../utils/axiosClient');
const { logAction, AuditActionType } = require('./auditService');

const DEFAULT_MAX_AGE_HOURS = 24;
const LAZY_CHECK_COOLDOWN_MS = 30 * 1000;
const PERIODIC_INTERVAL_MS = 10 * 60 * 1000;

let lastCheckAt = 0;
let inFlightPromise = null;
let cleanupTimer = null;

const toEpochMs = (value) => {
  if (value == null) return null;
  if (typeof value === 'number' && Number.isFinite(value)) {
    return value < 1e10 ? value * 1000 : value;
  }
  const ms = new Date(value).getTime();
  return Number.isNaN(ms) ? null : ms;
};

async function purgeSingleExpiredExperiment(
  exp,
  { experimentCache, invalidateCaches, wsServer } = {}
) {
  const id = exp.experiment_id;
  if (!id) return false;

  try {
    await axiosClient.delete(`/train/${id}`, {
      headers: { 'x-purge-state': 'true' },
      timeout: 15000,
    });
  } catch (err) {
    // 404 or transient backend unavailability must not block DB/cache cleanup.
    if (err?.response?.status !== 404) {
      // Non-fatal: Python state may already be evicted or unloaded.
    }
  }

  try {
    await db.query('DELETE FROM client_finetune_sessions WHERE experiment_id = $1', [id]);
    await db.query("DELETE FROM system_settings WHERE setting_key = 'active_global_model_id' AND setting_value = $1", [id]);
    await db.query('DELETE FROM mia_report_requests WHERE experiment_id = $1', [id]);
    await db.query('DELETE FROM model_feedback WHERE experiment_id = $1', [id]);
    await db.query('DELETE FROM experiment_metrics WHERE experiment_id = $1', [id]);
    await db.query('DELETE FROM experiments WHERE experiment_id = $1', [id]);
  } catch (dbErr) {
    console.warn(`Failed to delete expired experiment ${id} from PostgreSQL:`, dbErr.message);
    return false;
  }

  experimentCache?.del?.(`experiment:${id}`);
  invalidateCaches?.(id);
  wsServer?.clearEventBuffer?.(id);

  try {
    await logAction({
      userId: exp.userId || exp.user_id || 'system',
      username: exp.username || 'system',
      action: AuditActionType.EXPERIMENT_DELETE,
      resourceType: 'experiment',
      resourceId: id,
      metadata: {
        reason: 'expired_24h_incomplete',
        previousStatus: exp.status,
        experimentName: exp.config?.experiment_name,
      },
      success: true,
    });
  } catch {
    // Audit logging must not abort cleanup.
  }

  return true;
}

/**
 * Find and delete all uncompleted experiments older than maxAgeHours (default 24h).
 */
async function cleanupExpiredExperiments({
  maxAgeHours = DEFAULT_MAX_AGE_HOURS,
  experimentCache,
  invalidateCaches,
  wsServer,
  force = false,
} = {}) {
  if (process.env.NODE_ENV === 'test' && !force) {
    return { deletedIds: [] };
  }

  const now = Date.now();
  if (!force && inFlightPromise) {
    return inFlightPromise;
  }
  if (!force && now - lastCheckAt < LAZY_CHECK_COOLDOWN_MS) {
    return { deletedIds: [], throttled: true };
  }

  const run = async () => {
    lastCheckAt = Date.now();
    const cutoffMs = Date.now() - maxAgeHours * 60 * 60 * 1000;
    const cutoffIso = new Date(cutoffMs).toISOString();
    const expiredMap = new Map();

    try {
      const result = await db.query(
        `SELECT experiment_id, user_id, username, config, status, created_at
         FROM experiments
         WHERE COALESCE(status, 'pending') <> 'completed'
           AND created_at <= $1`,
        [cutoffIso]
      );
      for (const row of result.rows) {
        expiredMap.set(row.experiment_id, row);
      }
    } catch (err) {
      console.warn('Expired experiment DB query failed:', err.message);
    }

    try {
      const runtimeRes = await axiosClient.get('/train', { params: { limit: 500, offset: 0 }, timeout: 10000 });
      const runtimeList = runtimeRes.data?.experiments || [];
      for (const rt of runtimeList) {
        if (!rt?.experiment_id || rt.status === 'completed') continue;
        const createdMs = toEpochMs(rt.created_at ?? rt.start_time);
        if (createdMs != null && createdMs <= cutoffMs && !expiredMap.has(rt.experiment_id)) {
          expiredMap.set(rt.experiment_id, rt);
        }
      }
    } catch {
      // Python backend might still be booting or unreachable; DB cleanup still proceeds.
    }

    const deletedIds = [];
    for (const exp of expiredMap.values()) {
      const ok = await purgeSingleExpiredExperiment(exp, {
        experimentCache,
        invalidateCaches,
        wsServer,
      });
      if (ok) {
        deletedIds.push(exp.experiment_id);
      }
    }

    if (deletedIds.length > 0) {
      console.info(`Purged ${deletedIds.length} expired uncompleted experiment(s) older than ${maxAgeHours}h.`);
    }
    return { deletedIds };
  };

  inFlightPromise = run().finally(() => {
    inFlightPromise = null;
  });
  return inFlightPromise;
}

function startExpiredExperimentCleanupScheduler(options = {}) {
  if (process.env.NODE_ENV === 'test' || cleanupTimer) return;
  cleanupTimer = setInterval(() => {
    cleanupExpiredExperiments({ ...options, force: true }).catch((err) => {
      console.warn('Scheduled expired experiment cleanup error:', err.message);
    });
  }, PERIODIC_INTERVAL_MS);
  if (typeof cleanupTimer.unref === 'function') {
    cleanupTimer.unref();
  }
}

function stopExpiredExperimentCleanupScheduler() {
  if (cleanupTimer) {
    clearInterval(cleanupTimer);
    cleanupTimer = null;
  }
}

module.exports = {
  DEFAULT_MAX_AGE_HOURS,
  cleanupExpiredExperiments,
  startExpiredExperimentCleanupScheduler,
  stopExpiredExperimentCleanupScheduler,
};
