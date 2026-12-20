const db = require('../db/connection');

const normalizeDate = (value) => {
  if (value == null) return null;
  if (typeof value === 'number') return new Date(value < 10000000000 ? value * 1000 : value).toISOString();
  return value;
};

const toExperiment = (row) => ({
  experiment_id: row.experiment_id,
  userId: row.user_id,
  username: row.username,
  config: row.config,
  status: row.status,
  current_round: row.current_round,
  total_rounds: row.total_rounds,
  start_time: row.start_time,
  end_time: row.end_time,
  error: row.error,
  created_at: row.created_at,
  updated_at: row.updated_at,
});

const saveExperiment = async (experiment) => {
  const result = await db.query(
    `INSERT INTO experiments (
      experiment_id, user_id, username, config, status, current_round,
      total_rounds, start_time, end_time, error, created_at, updated_at
    ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
    ON CONFLICT (experiment_id) DO UPDATE SET
      user_id = COALESCE(EXCLUDED.user_id, experiments.user_id),
      username = COALESCE(EXCLUDED.username, experiments.username),
      config = CASE
        WHEN EXCLUDED.config = '{}'::jsonb AND experiments.config IS NOT NULL AND experiments.config <> '{}'::jsonb
          THEN experiments.config
        ELSE EXCLUDED.config
      END,
      status = EXCLUDED.status,
      current_round = EXCLUDED.current_round,
      total_rounds = EXCLUDED.total_rounds,
      start_time = EXCLUDED.start_time,
      end_time = EXCLUDED.end_time,
      error = EXCLUDED.error,
      updated_at = EXCLUDED.updated_at
    RETURNING *`,
    [
      experiment.experiment_id,
      experiment.userId,
      experiment.username || null,
      experiment.config || {},
      experiment.status || 'queued',
      experiment.current_round || 0,
      experiment.total_rounds || 0,
      normalizeDate(experiment.start_time),
      normalizeDate(experiment.end_time),
      experiment.error || null,
      normalizeDate(experiment.created_at) || new Date().toISOString(),
      normalizeDate(experiment.updated_at) || new Date().toISOString(),
    ]
  );
  return toExperiment(result.rows[0]);
};

const listExperiments = async ({ userId, isAdmin, status, limit, offset }) => {
  const values = [];
  const filters = [];
  if (!isAdmin) {
    values.push(userId);
    filters.push(`user_id = $${values.length}`);
  }
  if (status) {
    values.push(status);
    filters.push(`status = $${values.length}`);
  }
  values.push(limit);
  const limitParam = values.length;
  values.push(offset);
  const offsetParam = values.length;
  const where = filters.length ? `WHERE ${filters.join(' AND ')}` : '';
  const result = await db.query(
    `SELECT * FROM experiments ${where}
     ORDER BY created_at DESC
     LIMIT $${limitParam} OFFSET $${offsetParam}`,
    values
  );
  return result.rows.map(toExperiment);
};

const listFederatedExperiments = async ({ userId, isAdmin = false, status, limit = 100, offset = 0 } = {}) => {
  const values = [];
  const filters = [`(config->>'federation_mode') = 'remote'`];
  if (!isAdmin) {
    values.push(userId);
    filters.push(`user_id = $${values.length}`);
  }
  if (status) {
    values.push(status);
    filters.push(`status = $${values.length}`);
  }
  values.push(limit);
  const limitParam = values.length;
  values.push(offset);
  const offsetParam = values.length;
  const where = `WHERE ${filters.join(' AND ')}`;
  const result = await db.query(
    `SELECT * FROM experiments ${where}
     ORDER BY created_at DESC
     LIMIT $${limitParam} OFFSET $${offsetParam}`,
    values
  );
  return result.rows.map(toExperiment);
};

const getExperiment = async (experimentId) => {
  const result = await db.query('SELECT * FROM experiments WHERE experiment_id = $1', [experimentId]);
  return result.rows[0] ? toExperiment(result.rows[0]) : null;
};

const updateExperiment = async (experimentId, fields) => {
  const allowed = ['status', 'current_round', 'total_rounds', 'start_time', 'end_time', 'error'];
  const entries = Object.entries(fields).filter(([key, value]) => allowed.includes(key) && value !== undefined);
  if (!entries.length) return getExperiment(experimentId);
  const values = [experimentId];
  const assignments = entries.map(([key, value], index) => {
    values.push(value);
    return `${key} = $${index + 2}`;
  });
  values.push(new Date().toISOString());
  assignments.push(`updated_at = $${values.length}`);
  const result = await db.query(
    `UPDATE experiments SET ${assignments.join(', ')} WHERE experiment_id = $1 RETURNING *`,
    values
  );
  return result.rows[0] ? toExperiment(result.rows[0]) : null;
};

const deleteExperiment = async (experimentId) => {
  await db.query('DELETE FROM client_finetune_sessions WHERE experiment_id = $1', [experimentId]);
  await db.query("DELETE FROM system_settings WHERE setting_key = 'active_global_model_id' AND setting_value = $1", [experimentId]);
  await db.query('DELETE FROM mia_report_requests WHERE experiment_id = $1', [experimentId]);
  await db.query('DELETE FROM model_feedback WHERE experiment_id = $1', [experimentId]);
  await db.query('DELETE FROM experiment_metrics WHERE experiment_id = $1', [experimentId]);
  await db.query('DELETE FROM experiments WHERE experiment_id = $1', [experimentId]);
};

const getActiveGlobalModelId = async () => {
  const res = await db.query(
    "SELECT setting_value FROM system_settings WHERE setting_key = 'active_global_model_id'"
  );
  return res.rows[0]?.setting_value || null;
};

const setActiveGlobalModelId = async (experimentId) => {
  await db.query(
    `INSERT INTO system_settings (setting_key, setting_value, updated_at)
     VALUES ('active_global_model_id', $1, NOW())
     ON CONFLICT (setting_key) DO UPDATE SET
       setting_value = EXCLUDED.setting_value,
       updated_at = NOW()`,
    [experimentId]
  );
  return experimentId;
};

const resolveActiveGlobalModelId = async ({ allowAutoFallback = process.env.NODE_ENV !== 'test' } = {}) => {
  const explicit = await getActiveGlobalModelId();
  if (explicit) return explicit;
  if (!allowAutoFallback) return null;
  const fallbackRes = await db.query(
    `SELECT experiment_id FROM experiments
     WHERE (config->>'federation_mode') = 'remote'
     ORDER BY (CASE WHEN current_round >= 1 THEN 0 ELSE 1 END) ASC, updated_at DESC, created_at DESC
     LIMIT 1`
  );
  const chosen = fallbackRes.rows[0]?.experiment_id || null;
  if (chosen) {
    await setActiveGlobalModelId(chosen);
  }
  return chosen;
};

const createFinetuneSession = async ({
  sessionId,
  experimentId,
  userId,
  username,
  sessionName,
  requestedRounds = 3,
  startRound = 0,
  localEpochs = 5,
}) => {
  const res = await db.query(
    `INSERT INTO client_finetune_sessions (
      session_id, experiment_id, user_id, username, session_name, requested_rounds, start_round, local_epochs, created_at
    ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, NOW())
    RETURNING *`,
    [
      sessionId,
      experimentId,
      userId,
      username,
      sessionName || null,
      Number(requestedRounds) || 3,
      Number(startRound) || 0,
      Number(localEpochs) || 5,
    ]
  );
  return res.rows[0];
};

const listUserFinetuneSessions = async (userId) => {
  if (!userId) return [];
  const res = await db.query(
    `SELECT * FROM client_finetune_sessions WHERE user_id = $1 ORDER BY created_at DESC`,
    [userId]
  );
  return res.rows;
};

const hasUserFinetuneSession = async (experimentId, userId) => {
  if (!experimentId || !userId) return false;
  const res = await db.query(
    `SELECT 1 FROM client_finetune_sessions WHERE experiment_id = $1 AND user_id = $2 LIMIT 1`,
    [experimentId, userId]
  );
  return res.rows.length > 0;
};

const deleteUserFinetuneSession = async (experimentId, userId) => {
  if (!experimentId || !userId) return 0;
  const res = await db.query(
    `DELETE FROM client_finetune_sessions WHERE experiment_id = $1 AND user_id = $2`,
    [experimentId, userId]
  );
  return res.rowCount || 0;
};

const attachExperimentNames = async (records) => {
  if (!Array.isArray(records) || records.length === 0 || process.env.NODE_ENV === 'test') {
    return records;
  }
  const ids = [...new Set(records.map((record) => record && record.experiment_id).filter(Boolean))];
  if (ids.length === 0) {
    return records;
  }
  try {
    const result = await db.query(
      `SELECT experiment_id, config->>'experiment_name' AS experiment_name
       FROM experiments
       WHERE experiment_id = ANY($1::text[])`,
      [ids]
    );
    const nameById = new Map(
      result.rows.map((row) => [row.experiment_id, row.experiment_name || null])
    );
    return records.map((record) => ({
      ...record,
      experiment_name: record.experiment_name || nameById.get(record.experiment_id) || undefined,
    }));
  } catch {
    return records;
  }
};

module.exports = {
  saveExperiment,
  listExperiments,
  listFederatedExperiments,
  getExperiment,
  updateExperiment,
  deleteExperiment,
  attachExperimentNames,
  getActiveGlobalModelId,
  setActiveGlobalModelId,
  resolveActiveGlobalModelId,
  createFinetuneSession,
  listUserFinetuneSessions,
  hasUserFinetuneSession,
  deleteUserFinetuneSession,
};
