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
import RateReviewRoundedIcon from '@mui/icons-material/RateReviewRounded';
import SendRoundedIcon from '@mui/icons-material/SendRounded';
import RefreshRoundedIcon from '@mui/icons-material/RefreshRounded';
import { fetchFederatedExperiments, selectFederatedExperiments } from '../store/slices/experimentsSlice';
import apiClient from '../api/client';
import { PageHeader, Panel } from '../components/ui';

const SENTIMENTS = [
  { value: 'working_well', label: 'Working Well', color: 'success' },
  { value: 'needs_improvement', label: 'Needs Improvement', color: 'warning' },
  { value: 'recommend_revert', label: 'Degraded — Recommend Admin Revert', color: 'error' },
];

const sentimentMeta = (val) => SENTIMENTS.find((s) => s.value === val) || { label: val, color: 'default' };

const ModelFeedback = () => {
  const dispatch = useDispatch();
  const experiments = useSelector(selectFederatedExperiments);
  const [selectedExpId, setSelectedExpId] = useState('');
  const [roundNumber, setRoundNumber] = useState('');
  const [sentiment, setSentiment] = useState('needs_improvement');
  const [rating, setRating] = useState(3);
  const [comment, setComment] = useState('');
  const [submitState, setSubmitState] = useState({ status: 'idle', message: '' });
  const [history, setHistory] = useState([]);

  const activeExperiment = experiments.find((exp) => exp.id === selectedExpId) || experiments[0];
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
    dispatch(fetchFederatedExperiments());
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
    <Box>
      <PageHeader
        title="Feedback of Model"
        subtitle="Report how the global model performs on your local data so the admin can keep or revert a round."
        icon={<RateReviewRoundedIcon />}
        actions={(
          <Button size="small" variant="outlined" startIcon={<RefreshRoundedIcon />} onClick={loadFeedback}>
            Refresh
          </Button>
        )}
      />

      <Stack spacing={3}>
        <Panel title="Submit Global Model Feedback">
          {experiments.length === 0 ? (
            <Typography color="text.secondary">
              No experiments available yet. Start an experiment first.
            </Typography>
          ) : (
            <Box component="form" onSubmit={handleSubmit}>
              <Stack spacing={2}>
                {submitState.message && (
                  <Alert severity={submitState.status === 'error' ? 'error' : 'success'}>
                    {submitState.message}
                  </Alert>
                )}

                <TextField
                  select
                  fullWidth
                  size="small"
                  label="Experiment / Global Model"
                  value={expId || ''}
                  onChange={(e) => {
                    const nextId = e.target.value;
                    setSelectedExpId(nextId);
                    const picked = experiments.find((x) => x.id === nextId);
                    setRoundNumber(picked ? String(picked.currentRound ?? 0) : '');
                  }}
                >
                  {experiments.map((exp) => (
                    <MenuItem key={exp.id} value={exp.id}>
                      {exp.name || exp.id} · Round {exp.currentRound ?? 0} ({exp.status})
                    </MenuItem>
                  ))}
                </TextField>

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

        <Panel title="My Submitted Feedback">
          {history.length === 0 ? (
            <Typography color="text.secondary">
              You have not submitted any model feedback yet.
            </Typography>
          ) : (
            <Stack spacing={1.5}>
              {history.map((item) => {
                const meta = sentimentMeta(item.sentiment);
                return (
                  <Box
                    key={item.feedback_id}
                    sx={{ p: 2, borderRadius: 2, bgcolor: 'action.hover', border: '1px solid', borderColor: 'divider' }}
                  >
                    <Stack direction={{ xs: 'column', sm: 'row' }} spacing={1} sx={{ justifyContent: 'space-between', alignItems: { sm: 'center' }, mb: 1 }}>
                      <Box>
                        <Typography fontWeight={700}>
                          Experiment: {item.experiment_name || expNameById[item.experiment_id] || item.experiment_id} {item.round_number != null ? `· Round ${item.round_number}` : ''}
                        </Typography>
                        <Typography variant="caption" color="text.secondary">
                          Submitted {new Date(item.created_at).toLocaleString()} {item.rating ? `· Rating ${item.rating}/5` : ''}
                        </Typography>
                      </Box>
                      <Stack direction="row" spacing={1}>
                        <Chip size="small" label={meta.label} color={meta.color} />
                        {item.reverted && <Chip size="small" label="Model Reverted by Admin" color="info" />}
                      </Stack>
                    </Stack>
                    <Typography variant="body2">{item.comment}</Typography>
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
