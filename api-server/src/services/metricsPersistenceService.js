/** PostgreSQL persistence helpers for round-level experiment metrics. */

const db = require('../db/connection');

const saveMetricRecord = async (experimentId, roundNumber, category, payload) => {
  if (process.env.NODE_ENV === 'test' || !experimentId || !category) return;
  const roundNum = Number.isFinite(Number(roundNumber)) ? Number(roundNumber) : 0;
  await db.query(
    `INSERT INTO experiment_metrics (experiment_id, round_number, metric_category, payload, created_at)
     VALUES ($1, $2, $3, $4::jsonb, NOW())
     ON CONFLICT (experiment_id, round_number, metric_category) DO UPDATE SET
       payload = EXCLUDED.payload`,
    [experimentId, roundNum, category, JSON.stringify(payload || {})]
  );
};

const getMetricRecords = async (
  experimentId,
  { category = null, startRound = null, endRound = null, limit = 100, offset = 0 } = {}
) => {
  if (process.env.NODE_ENV === 'test') return { metrics: [], total: 0 };
  const filters = ['experiment_id = $1'];
  const values = [experimentId];
  if (category) {
    values.push(category);
    filters.push(`metric_category = $${values.length}`);
  }
  if (startRound != null) {
    values.push(Number(startRound));
    filters.push(`round_number >= $${values.length}`);
  }
  if (endRound != null) {
    values.push(Number(endRound));
    filters.push(`round_number <= $${values.length}`);
  }

  const where = filters.join(' AND ');
  const countRes = await db.query(
    `SELECT COUNT(*)::int AS total FROM experiment_metrics WHERE ${where}`,
    values
  );
  const total = countRes.rows[0]?.total || 0;

  const dataValues = [...values, limit || 100, offset || 0];
  const rowsRes = await db.query(
    `SELECT experiment_id, round_number, metric_category, payload, created_at
     FROM experiment_metrics
     WHERE ${where}
     ORDER BY round_number ASC, metric_category ASC
     LIMIT $${dataValues.length - 1} OFFSET $${dataValues.length}`,
    dataValues
  );

  if (category) {
    return {
      metrics: rowsRes.rows.map((r) => ({
        experiment_id: r.experiment_id,
        round_number: r.round_number,
        timestamp: r.payload?.timestamp ?? (new Date(r.created_at).getTime() / 1000),
        metric_type: r.metric_category,
        data: [r.payload],
      })),
      total,
    };
  }

  // Group combined rounds for /metrics envelope
  const byRound = new Map();
  for (const row of rowsRes.rows) {
    if (!byRound.has(row.round_number)) {
      byRound.set(row.round_number, {
        experiment_id: row.experiment_id,
        round_number: row.round_number,
        timestamp: row.payload?.timestamp ?? (new Date(row.created_at).getTime() / 1000),
        metrics: {},
      });
    }
    const entry = byRound.get(row.round_number);
    if (!entry.metrics[row.metric_category]) {
      entry.metrics[row.metric_category] = [];
    }
    entry.metrics[row.metric_category].push(row.payload);
    if (row.metric_category === 'training') {
      entry.global_loss = row.payload?.loss ?? row.payload?.global_loss ?? entry.global_loss;
      entry.global_accuracy = row.payload?.accuracy ?? row.payload?.global_accuracy ?? entry.global_accuracy;
    }
  }

  const combined = Array.from(byRound.values());
  return { metrics: combined, total: combined.length };
};

const deleteExperimentMetrics = async (experimentId) => {
  if (process.env.NODE_ENV === 'test') return;
  await db.query('DELETE FROM experiment_metrics WHERE experiment_id = $1', [experimentId]);
};

const deleteExperimentMetricsAfterRound = async (experimentId, maxRound) => {
  if (process.env.NODE_ENV === 'test') return;
  await db.query(
    'DELETE FROM experiment_metrics WHERE experiment_id = $1 AND round_number > $2',
    [experimentId, Number(maxRound)]
  );
};

/**
 * Summarize shared training stats per experiment for card/thumbnail previews.
 * Never returns loss or accuracy for rounds where stats were hidden.
 */
const getExperimentStatsSummaries = async (experimentIds = []) => {
  const summaries = new Map();
  if (process.env.NODE_ENV === 'test' || !Array.isArray(experimentIds) || experimentIds.length === 0) {
    return summaries;
  }
  const uniqueIds = [...new Set(experimentIds.filter(Boolean))];
  if (uniqueIds.length === 0) return summaries;
  try {
    const result = await db.query(
      `SELECT experiment_id, round_number, payload
       FROM experiment_metrics
       WHERE experiment_id = ANY($1::text[]) AND metric_category = 'training'
       ORDER BY experiment_id ASC, round_number ASC`,
      [uniqueIds]
    );
    for (const row of result.rows) {
      const payload = row.payload || {};
      const entry = summaries.get(row.experiment_id) || {
        stats_shared: false,
        latest_loss: null,
        latest_accuracy: null,
        latest_round: 0,
        rounds_uploaded: 0,
      };
      entry.rounds_uploaded += 1;
      entry.latest_round = Math.max(entry.latest_round, Number(row.round_number) || 0);
      const clientRows = Array.isArray(payload.client_metrics) ? payload.client_metrics : [];
      const firstSharedClient = clientRows.find(
        (c) => c && !c.stats_hidden && (c.loss != null || c.accuracy != null)
      );
      const roundHidden = Boolean(payload.stats_hidden);
      const rawLoss =
        !roundHidden && (payload.loss ?? payload.global_loss ?? firstSharedClient?.loss) != null
          ? (payload.loss ?? payload.global_loss ?? firstSharedClient?.loss)
          : firstSharedClient?.loss;
      const rawAcc =
        !roundHidden && (payload.accuracy ?? payload.global_accuracy ?? firstSharedClient?.accuracy) != null
          ? (payload.accuracy ?? payload.global_accuracy ?? firstSharedClient?.accuracy)
          : firstSharedClient?.accuracy;
      if (rawLoss != null || rawAcc != null) {
        entry.stats_shared = true;
        if (rawLoss != null && Number.isFinite(Number(rawLoss))) {
          entry.latest_loss = Number(rawLoss);
        }
        if (rawAcc != null && Number.isFinite(Number(rawAcc))) {
          entry.latest_accuracy = Number(rawAcc);
        }
      }
      summaries.set(row.experiment_id, entry);
    }
  } catch {
    // Non-fatal preview enrichment fallback
  }
  return summaries;
};

module.exports = {
  saveMetricRecord,
  getMetricRecords,
  deleteExperimentMetrics,
  deleteExperimentMetricsAfterRound,
  getExperimentStatsSummaries,
};
