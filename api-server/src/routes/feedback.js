/**
 * Model Feedback Routes
 *
 * Clients submit feedback on global model versions/rounds; Admin reviews feedback
 * to decide when to revert a global model back to an earlier round snapshot.
 */

const express = require('express');
const Joi = require('joi');
const { authenticate } = require('../middleware/authenticate');
const { validateBody, validateQuery } = require('../middleware/validation');
const { asyncHandler, AppError } = require('../middleware/errorHandler');
const {
  getExperiment: getPersistedExperiment,
  attachExperimentNames,
  getActiveGlobalModelId,
  resolveActiveGlobalModelId,
} = require('../services/experimentService');
const { logAction } = require('../services/auditService');
const feedbackService = require('../services/feedbackService');

const router = express.Router();

const createFeedbackSchema = Joi.object({
  experiment_id: Joi.string().uuid().required(),
  round_number: Joi.number().integer().min(0).optional().allow(null),
  sentiment: Joi.string()
    .valid('working_well', 'needs_improvement', 'recommend_revert')
    .default('needs_improvement'),
  rating: Joi.number().integer().min(1).max(5).optional().allow(null),
  comment: Joi.string().trim().min(3).max(1000).required(),
});

const listFeedbackQuerySchema = Joi.object({
  experiment_id: Joi.string().uuid().optional(),
  limit: Joi.number().integer().min(1).max(200).default(100),
  offset: Joi.number().integer().min(0).default(0),
});

router.post(
  '/',
  authenticate,
  validateBody(createFeedbackSchema),
  asyncHandler(async (req, res) => {
    const { experiment_id, round_number, sentiment, rating, comment } = req.body;
    const user = req.user;

    if (process.env.NODE_ENV !== 'test') {
      const exp = await getPersistedExperiment(experiment_id);
      if (!exp) {
        throw new AppError('Experiment not found', 404, { experiment_id });
      }
      const ownerId = exp.userId ?? exp.user_id;
      const activeGlobalId = await resolveActiveGlobalModelId();
      const isCurrentActiveGlobal = Boolean(
        activeGlobalId &&
        exp.experiment_id === activeGlobalId &&
        (exp.config?.federation_mode ?? exp.federation_mode) === 'remote' &&
        Number(exp.current_round ?? 0) >= 1
      );
      if (user.role !== 'admin' && ownerId !== user.userId && !isCurrentActiveGlobal) {
        throw new AppError('Access denied: You can only submit feedback for the current Active Global Model', 403, {
          experiment_id,
        });
      }
    } else if (typeof getActiveGlobalModelId === 'function' && user.role !== 'admin') {
      const explicitActiveId = await getActiveGlobalModelId();
      if (explicitActiveId && experiment_id !== explicitActiveId) {
        throw new AppError('Access denied: You can only submit feedback for the current Active Global Model', 403, {
          experiment_id,
        });
      }
    }

    const record = await feedbackService.createFeedback({
      experimentId: experiment_id,
      roundNumber: round_number,
      userId: user.userId,
      username: user.username,
      sentiment,
      rating,
      comment,
    });

    await logAction({
      userId: user.userId,
      username: user.username,
      action: 'MODEL_FEEDBACK_SUBMITTED',
      resourceType: 'experiment',
      resourceId: experiment_id,
      metadata: {
        feedback_id: record.feedback_id,
        round_number: record.round_number,
        sentiment: record.sentiment,
      },
      ipAddress: req.ip,
      success: true,
    });

    return res.status(201).json({
      message: 'Model feedback recorded for administrator review.',
      feedback: record,
    });
  })
);

router.get(
  '/',
  authenticate,
  validateQuery(listFeedbackQuerySchema),
  asyncHandler(async (req, res) => {
    const { experiment_id, limit, offset } = req.query;
    const isAdmin = req.user.role === 'admin';
    const items = await feedbackService.listFeedback({
      userId: req.user.userId,
      isAdmin,
      experimentId: experiment_id,
      limit,
      offset,
    });
    const enrichedItems = await attachExperimentNames(items);

    return res.status(200).json({
      feedback: enrichedItems,
      total: enrichedItems.length,
    });
  })
);

module.exports = router;
