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
import RestoreRoundedIcon from '@mui/icons-material/RestoreRounded';
import RefreshRoundedIcon from '@mui/icons-material/RefreshRounded';
import { fetchExperiments, selectAllExperiments } from '../store/slices/experimentsSlice';
import apiClient from '../api/client';
import { PageHeader, Panel } from '../components/ui';

const sentimentChip = (sentiment) => {
  if (sentiment === 'recommend_revert') return { label: 'Recommend Revert', color: 'error' };
  if (sentiment === 'needs_improvement') return { label: 'Needs Improvement', color: 'warning' };
  return { label: 'Working Well', color: 'success' };
};

const AdminFeedback = () => {
  const dispatch = useDispatch();
  const experiments = useSelector(selectAllExperiments);
  const expNameById = Object.fromEntries(experiments.map((exp) => [exp.id, exp.name || exp.id]));
  const [feedback, setFeedback] = useState([]);
  const [filterSentiment, setFilterSentiment] = useState('all');
  const [statusMsg, setStatusMsg] = useState({ state: 'idle', message: '' });

  const loadFeedback = useCallback(async () => {
    try {
      const { data } = await apiClient.get('/feedback', { skipErrorToast: true });
      setFeedback(data?.feedback || []);
    } catch {
      // ignore if unavailable
    }
  }, []);

  useEffect(() => {
    dispatch(fetchExperiments({ limit: 100 }));
    loadFeedback();
  }, [dispatch, loadFeedback]);

  const handleRevertFromFeedback = async (item) => {
    const fallbackTarget = Math.max(0, (item.round_number ?? 1) - 1);
    const expLabel = expNameById[item.experiment_id] || item.experiment_id;
    setStatusMsg({ state: 'loading', message: '' });
    try {
      const { data } = await apiClient.post(`/experiments/${item.experiment_id}/revert`, {
        target_round: fallbackTarget,
        reason: `Reverted after client ${item.username} feedback: ${item.comment}`,
      });
      setStatusMsg({
        state: 'success',
        message: `Global model "${expLabel}" reverted from Round ${data.from_round} to Round ${data.current_round}.`,
      });
      await loadFeedback();
    } catch (err) {
      setStatusMsg({
        state: 'error',
        message: err.response?.data?.message || 'Unable to revert global model from this feedback item.',
      });
    }
  };

  const visible = filterSentiment === 'all'
    ? feedback
    : feedback.filter((item) => item.sentiment === filterSentiment);

  return (
    <Box>
      <PageHeader
        title="Client Model Feedback"
        subtitle="Review client assessments on global model rounds and revert degraded rounds back to a healthy checkpoint."
        icon={<RateReviewRoundedIcon />}
        actions={(
          <Button size="small" variant="outlined" startIcon={<RefreshRoundedIcon />} onClick={loadFeedback}>
            Refresh
          </Button>
        )}
      />

      <Stack spacing={3}>
        {statusMsg.message && (
          <Alert severity={statusMsg.state === 'error' ? 'error' : 'success'}>
            {statusMsg.message}
          </Alert>
        )}

        <Panel
          title="Submitted Client Feedback"
          action={(
            <TextField
              select
              size="small"
              label="Filter"
              value={filterSentiment}
              onChange={(e) => setFilterSentiment(e.target.value)}
              sx={{ minWidth: 180 }}
            >
              <MenuItem value="all">All feedback ({feedback.length})</MenuItem>
              <MenuItem value="recommend_revert">Recommend Revert</MenuItem>
              <MenuItem value="needs_improvement">Needs Improvement</MenuItem>
              <MenuItem value="working_well">Working Well</MenuItem>
            </TextField>
          )}
        >
          {visible.length === 0 ? (
            <Typography color="text.secondary">
              No client model feedback recorded yet.
            </Typography>
          ) : (
            <Stack spacing={1.5}>
              {visible.map((item) => {
                const sMeta = sentimentChip(item.sentiment);
                const canRevert = !item.reverted && (item.round_number == null || item.round_number > 0);
                return (
                  <Box
                    key={item.feedback_id}
                    sx={{ p: 2, borderRadius: 2, bgcolor: 'action.hover', border: '1px solid', borderColor: 'divider' }}
                  >
                    <Stack direction={{ xs: 'column', sm: 'row' }} spacing={1} sx={{ justifyContent: 'space-between', alignItems: { sm: 'center' }, mb: 1 }}>
                      <Box>
                        <Typography fontWeight={700}>
                          {item.username} · Experiment: {item.experiment_name || expNameById[item.experiment_id] || item.experiment_id}
                          {item.round_number != null ? ` · Round ${item.round_number}` : ''}
                        </Typography>
                        <Typography variant="caption" color="text.secondary">
                          {new Date(item.created_at).toLocaleString()}
                          {item.rating ? ` · Rating ${item.rating}/5` : ''}
                        </Typography>
                      </Box>
                      <Stack direction="row" spacing={1} sx={{ alignItems: 'center' }}>
                        <Chip size="small" label={sMeta.label} color={sMeta.color} />
                        {item.reverted && <Chip size="small" label="Reverted" color="info" />}
                      </Stack>
                    </Stack>

                    <Typography variant="body2" sx={{ mb: canRevert ? 1.5 : 0 }}>
                      {item.comment}
                    </Typography>

                    {canRevert && item.sentiment !== 'working_well' && (
                      <Button
                        size="small"
                        variant="outlined"
                        color="warning"
                        startIcon={<RestoreRoundedIcon />}
                        onClick={() => handleRevertFromFeedback(item)}
                        disabled={statusMsg.state === 'loading'}
                      >
                        Revert to Round {Math.max(0, (item.round_number ?? 1) - 1)}
                      </Button>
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

export default AdminFeedback;
