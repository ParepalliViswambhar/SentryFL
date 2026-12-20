import { useCallback, useEffect, useState } from 'react';
import { useDispatch, useSelector } from 'react-redux';
import {
  Alert,
  Box,
  Button,
  Chip,
  MenuItem,
  Stack,
  TextField,
  Typography,
} from '@mui/material';
import { alpha } from '@mui/material/styles';
import RateReviewRoundedIcon from '@mui/icons-material/RateReviewRounded';
import SendRoundedIcon from '@mui/icons-material/SendRounded';
import RefreshRoundedIcon from '@mui/icons-material/RefreshRounded';
import StarRoundedIcon from '@mui/icons-material/StarRounded';
import StarBorderRoundedIcon from '@mui/icons-material/StarBorderRounded';
import ForumRoundedIcon from '@mui/icons-material/ForumRounded';
import { fetchGlobalModels, selectGlobalModels } from '../store/slices/experimentsSlice';
import apiClient from '../api/client';
import { EmptyState, PageHeader, Panel } from '../components/ui';

const SENTIMENTS = [
  { value: 'working_well', label: 'Working Well', color: 'success' },
  { value: 'needs_improvement', label: 'Needs Improvement', color: 'warning' },
  { value: 'recommend_revert', label: 'Degraded — Recommend Admin Revert', color: 'error' },
];

const sentimentMeta = (val) => SENTIMENTS.find((s) => s.value === val) || { label: val, color: 'default' };

function RatingStars({ value }) {
  if (!value) return null;
  return (
    <Stack direction="row" spacing={0.25} sx={{ alignItems: 'center' }}>
      {[1, 2, 3, 4, 5].map((idx) => (
        idx <= value ? (
          <StarRoundedIcon key={idx} sx={{ fontSize: 15, color: 'warning.main' }} />
        ) : (
          <StarBorderRoundedIcon key={idx} sx={{ fontSize: 15, color: 'text.disabled' }} />
        )
      ))}
    </Stack>
  );
}

const ModelFeedback = () => {
  const dispatch = useDispatch();
  const experiments = useSelector(selectGlobalModels);
  const [roundNumber, setRoundNumber] = useState('');
  const [sentiment, setSentiment] = useState('needs_improvement');
  const [rating, setRating] = useState(3);
  const [comment, setComment] = useState('');
  const [submitState, setSubmitState] = useState({ status: 'idle', message: '' });
  const [history, setHistory] = useState([]);

  const activeExperiment = experiments[0];
  const expId = activeExperiment?.id;
  const expNameById = Object.fromEntries(experiments.map((exp) => [exp.id, exp.name || exp.id]));

  const loadFeedback = useCallback(async () => {
    try {
      const { data } = await apiClient.get('/feedback', { skipErrorToast: true });
      setHistory(data?.feedback || []);
    } catch {
      // ignore on mount if endpoint unavailable in mock unit test
    }
  }, []);

  useEffect(() => {
    dispatch(fetchGlobalModels());
    loadFeedback();
  }, [dispatch, loadFeedback]);

  useEffect(() => {
    if (activeExperiment && roundNumber === '') {
      setRoundNumber(String(activeExperiment.currentRound ?? 0));
    }
  }, [activeExperiment, roundNumber]);

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!expId) return;
    setSubmitState({ status: 'loading', message: '' });
    try {
      await apiClient.post('/feedback', {
        experiment_id: expId,
        round_number: roundNumber === '' ? null : Number(roundNumber),
        sentiment,
        rating: Number(rating),
        comment: comment.trim(),
      });
      setComment('');
      setSubmitState({
        status: 'success',
        message: 'Feedback sent to the Administrator. If performance degraded, the admin can revert the global model to an earlier round.',
      });
      await loadFeedback();
    } catch (err) {
      setSubmitState({
        status: 'error',
        message: err.response?.data?.message || 'Unable to submit model feedback.',
      });
    }
  };

  return (
    <Box className="sentry-page-enter">
      <PageHeader
        eyebrow="Model Quality"
        title="Feedback of Model"
        subtitle="Report how the global model performs on your local data so the admin can keep or revert a round."
        icon={<RateReviewRoundedIcon />}
        actions={(
          <Button
            size="small"
            variant="outlined"
            startIcon={<RefreshRoundedIcon />}
            onClick={() => {
              dispatch(fetchGlobalModels());
              loadFeedback();
            }}
          >
            Refresh
          </Button>
        )}
      />

      <Stack spacing={3}>
        <Panel
          title="Submit Global Model Feedback"
          subtitle="Flag regressions or confirm healthy detection quality on your private telemetry."
          icon={<RateReviewRoundedIcon />}
        >
          {!activeExperiment ? (
            <EmptyState
              icon={<RateReviewRoundedIcon fontSize="large" />}
              title="No active global model yet"
              description="Once an Active Global Model has at least one aggregated round, you can evaluate it and send feedback here."
              sx={{ py: 3 }}
            />
          ) : (
            <Box component="form" onSubmit={handleSubmit}>
              <Stack spacing={2.25}>
                {submitState.message && (
                  <Alert severity={submitState.status === 'error' ? 'error' : 'success'}>
                    {submitState.message}
                  </Alert>
                )}

                <Box
                  sx={(theme) => ({
                    p: 1.75,
                    borderRadius: 2.5,
                    border: `1px solid ${theme.palette.divider}`,
                    bgcolor: theme.sentry?.isDark ? alpha('#0f172a', 0.45) : alpha(theme.palette.primary.main, 0.04),
                  })}
                >
                  <Stack direction={{ xs: 'column', sm: 'row' }} spacing={1} sx={{ justifyContent: 'space-between', alignItems: { sm: 'center' } }}>
                    <Box>
                      <Typography variant="caption" color="text.secondary" fontWeight={700}>
                        ACTIVE GLOBAL MODEL
                      </Typography>
                      <Typography variant="subtitle1" fontWeight={800}>
                        {activeExperiment.name || activeExperiment.id}
                      </Typography>
                      <Typography variant="caption" color="text.secondary">
                        Dataset: {activeExperiment.config?.dataset || 'SMD'} · Current Checkpoint: Round {activeExperiment.currentRound ?? 0}
                      </Typography>
                    </Box>
                    <Chip size="small" color="success" label="Active Global Model" />
                  </Stack>
                </Box>

                <Stack direction={{ xs: 'column', sm: 'row' }} spacing={2}>
                  <TextField
                    label="Model Round"
                    type="number"
                    size="small"
                    value={roundNumber}
                    onChange={(e) => setRoundNumber(e.target.value)}
                    slotProps={{ htmlInput: { min: 0 } }}
                    sx={{ flex: 1 }}
                  />
                  <TextField
                    select
                    label="Assessment"
                    size="small"
                    value={sentiment}
                    onChange={(e) => setSentiment(e.target.value)}
                    sx={{ flex: 2 }}
                  >
                    {SENTIMENTS.map((opt) => (
                      <MenuItem key={opt.value} value={opt.value}>{opt.label}</MenuItem>
                    ))}
                  </TextField>
                  <TextField
                    select
                    label="Rating"
                    size="small"
                    value={rating}
                    onChange={(e) => setRating(Number(e.target.value))}
                    sx={{ flex: 1 }}
                  >
                    {[5, 4, 3, 2, 1].map((r) => (
                      <MenuItem key={r} value={r}>{r} / 5</MenuItem>
                    ))}
                  </TextField>
                </Stack>

                <TextField
                  label="Feedback Details"
                  placeholder="Describe local prediction accuracy, false positives, or why a revert is needed..."
                  multiline
                  minRows={3}
                  required
                  value={comment}
                  onChange={(e) => setComment(e.target.value)}
                />

                <Button
                  type="submit"
                  variant="contained"
                  startIcon={<SendRoundedIcon />}
                  disabled={submitState.status === 'loading' || comment.trim().length < 3}
                  sx={{ alignSelf: 'flex-start' }}
                >
                  {submitState.status === 'loading' ? 'Submitting…' : 'Send Feedback to Admin'}
                </Button>
              </Stack>
            </Box>
          )}
        </Panel>

        <Panel title="My Submitted Feedback" icon={<ForumRoundedIcon />}>
          {history.length === 0 ? (
            <EmptyState
              icon={<ForumRoundedIcon fontSize="large" />}
              title="No feedback submitted yet"
              description="Feedback you send to the administrator will be tracked here along with any round reverts."
              sx={{ py: 3 }}
            />
          ) : (
            <Stack spacing={1.75}>
              {history.map((item) => {
                const meta = sentimentMeta(item.sentiment);
                return (
                  <Box
                    key={item.feedback_id}
                    sx={(theme) => {
                      const accent = theme.palette[meta.color]?.main || theme.palette.primary.main;
                      return {
                        p: 2.25,
                        borderRadius: '14px',
                        position: 'relative',
                        overflow: 'hidden',
                        bgcolor: theme.sentry?.isDark ? alpha('#0f172a', 0.55) : '#ffffff',
                        border: `1px solid ${theme.palette.divider}`,
                        '&::before': {
                          content: '""',
                          position: 'absolute',
                          left: 0,
                          top: 0,
                          bottom: 0,
                          width: 4,
                          bgcolor: accent,
                        },
                      };
                    }}
                  >
                    <Stack direction={{ xs: 'column', sm: 'row' }} spacing={1} sx={{ justifyContent: 'space-between', alignItems: { sm: 'center' }, mb: 1.25 }}>
                      <Box>
                        <Typography fontWeight={700}>
                          {item.experiment_name || expNameById[item.experiment_id] || item.experiment_id} {item.round_number != null ? `· Round ${item.round_number}` : ''}
                        </Typography>
                        <Stack direction="row" spacing={1} sx={{ alignItems: 'center', mt: 0.25 }}>
                          <Typography variant="caption" color="text.secondary">
                            Submitted {new Date(item.created_at).toLocaleString()}
                          </Typography>
                          <RatingStars value={item.rating} />
                        </Stack>
                      </Box>
                      <Stack direction="row" spacing={0.75} sx={{ flexShrink: 0 }}>
                        <Chip size="small" label={meta.label} color={meta.color} />
                        {item.reverted && <Chip size="small" label="Model Reverted by Admin" color="info" />}
                      </Stack>
                    </Stack>
                    <Box
                      sx={(t) => ({
                        p: 1.5,
                        borderRadius: '10px',
                        bgcolor: t.sentry?.surfaceSubtle || 'action.hover',
                        border: `1px solid ${t.palette.divider}`,
                      })}
                    >
                      <Typography variant="body2">{item.comment}</Typography>
                    </Box>
                    {item.admin_note && (
                      <Typography variant="caption" display="block" color="text.secondary" sx={{ mt: 1 }}>
                        Admin note: {item.admin_note}
                      </Typography>
                    )}
                  </Box>
                );
              })}
            </Stack>
          )}
        </Panel>
      </Stack>
    </Box>
  );
};

export default ModelFeedback;
