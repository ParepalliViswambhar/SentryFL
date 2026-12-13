/**
 * Model Feedback Service
 *
 * Stores client assessments of global model rounds (including poor-performance reports
 * recommending rollback) so administrators can review feedback and revert models.
 */

const { randomUUID } = require('crypto');
const db = require('../db/connection');

const toFeedback = (row) => ({
  feedback_id: row.feedback_id,
  experiment_id: row.experiment_id,
  round_number: row.round_number != null ? Number(row.round_number) : null,
  user_id: row.user_id,
  username: row.username,
  sentiment: row.sentiment,
  rating: row.rating != null ? Number(row.rating) : null,
  comment: row.comment || '',
  reverted: Boolean(row.reverted),
  admin_note: row.admin_note || '',
  created_at: row.created_at instanceof Date ? row.created_at.toISOString() : row.created_at,
});

const createFeedback = async ({
  experimentId,
  roundNumber = null,
  userId,
  username,
  sentiment = 'needs_improvement',
  rating = null,
  comment,
}) => {
  const feedbackId = randomUUID();
  const result = await db.query(
    `INSERT INTO model_feedback (
      feedback_id, experiment_id, round_number, user_id, username, sentiment, rating, comment
    ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
    RETURNING *`,
    [
      feedbackId,
      experimentId,
      roundNumber != null ? Number(roundNumber) : null,
      userId,
      username || userId,
      sentiment || 'needs_improvement',
      rating != null ? Number(rating) : null,
      comment,
    ]
  );
  return toFeedback(result.rows[0]);
};

const listFeedback = async ({ userId, isAdmin, experimentId, limit = 100, offset = 0 } = {}) => {
  const filters = [];
  const values = [];

  if (!isAdmin && userId) {
    values.push(userId);
    filters.push(`user_id = $${values.length}`);
  }
  if (experimentId) {
    values.push(experimentId);
    filters.push(`experiment_id = $${values.length}`);
  }

  const where = filters.length ? `WHERE ${filters.join(' AND ')}` : '';
  values.push(limit);
  const limitParam = values.length;
  values.push(offset);
  const offsetParam = values.length;

  const result = await db.query(
    `SELECT * FROM model_feedback ${where}
     ORDER BY created_at DESC
     LIMIT $${limitParam} OFFSET $${offsetParam}`,
    values
  );

  return result.rows.map(toFeedback);
};

const markFeedbackReverted = async ({ experimentId, targetRound, adminNote = '' }) => {
  if (!experimentId) return 0;
  const result = await db.query(
    `UPDATE model_feedback
     SET reverted = TRUE,
         admin_note = CASE WHEN $3 <> '' THEN $3 ELSE admin_note END
     WHERE experiment_id = $1 AND (round_number IS NULL OR round_number > $2)`,
    [experimentId, Number(targetRound), adminNote || '']
  );
  return result.rowCount || 0;
};

module.exports = {
  createFeedback,
  listFeedback,
  markFeedbackReverted,
};
