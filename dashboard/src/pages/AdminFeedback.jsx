import { useCallback, useEffect, useMemo, useState } from 'react';
import { useDispatch, useSelector } from 'react-redux';
import {
  Alert,
  Avatar,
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
import RestoreRoundedIcon from '@mui/icons-material/RestoreRounded';
import RefreshRoundedIcon from '@mui/icons-material/RefreshRounded';
import ThumbUpRoundedIcon from '@mui/icons-material/ThumbUpRounded';
import BuildRoundedIcon from '@mui/icons-material/BuildRounded';
import ReportProblemRoundedIcon from '@mui/icons-material/ReportProblemRounded';
import StarRoundedIcon from '@mui/icons-material/StarRounded';
import StarBorderRoundedIcon from '@mui/icons-material/StarBorderRounded';
import ForumRoundedIcon from '@mui/icons-material/ForumRounded';
import { fetchExperiments, selectAllExperiments } from '../store/slices/experimentsSlice';
import apiClient from '../api/client';
import { EmptyState, PageHeader, Panel, StatTile } from '../components/ui';

const sentimentChip = (sentiment) => {
  if (sentiment === 'recommend_revert') return { label: 'Recommend Revert', color: 'error' };
  if (sentiment === 'needs_improvement') return { label: 'Needs Improvement', color: 'warning' };
  return { label: 'Working Well', color: 'success' };
};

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

const AdminFeedback = () => {
  const dispatch = useDispatch();
  const experiments = useSelector(selectAllExperiments);
  const expNameById = useMemo(
    () => Object.fromEntries(experiments.map((exp) => [exp.id, exp.name || exp.id])),
    [experiments]
  );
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

  const counts = useMemo(() => ({
    total: feedback.length,
    working: feedback.filter((i) => i.sentiment === 'working_well').length,
    needs: feedback.filter((i) => i.sentiment === 'needs_improvement').length,
    revert: feedback.filter((i) => i.sentiment === 'recommend_revert').length,
  }), [feedback]);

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
    <Box className="sentry-page-enter">
      <PageHeader
        eyebrow="Model Quality"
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
        <Box sx={{ display: 'grid', gap: 2, gridTemplateColumns: { xs: 'repeat(2, 1fr)', md: 'repeat(4, 1fr)' } }}>
          <StatTile label="Total Feedback" value={counts.total} hint="Client submissions" icon={<ForumRoundedIcon />} accent="primary" />
          <StatTile label="Working Well" value={counts.working} hint="Positive reports" icon={<ThumbUpRoundedIcon />} accent="success" />
          <StatTile label="Needs Tuning" value={counts.needs} hint="Minor degradation flagged" icon={<BuildRoundedIcon />} accent="warning" />
          <StatTile label="Revert Requests" value={counts.revert} hint="Urgent rollback recommendations" icon={<ReportProblemRoundedIcon />} accent={counts.revert > 0 ? 'error' : 'info'} />
        </Box>

        {statusMsg.message && (
          <Alert
            severity={statusMsg.state === 'error' ? 'error' : 'success'}
            onClose={() => setStatusMsg({ state: 'idle', message: '' })}
          >
            {statusMsg.message}
          </Alert>
        )}

        <Panel
          title="Submitted Client Feedback"
          subtitle="Feedback is linked directly to global model rounds so rollbacks stay auditable."
          icon={<RateReviewRoundedIcon />}
          action={(
            <TextField
              select
              size="small"
              label="Filter"
              value={filterSentiment}
              onChange={(e) => setFilterSentiment(e.target.value)}
              sx={{ minWidth: 195 }}
            >
              <MenuItem value="all">All feedback ({feedback.length})</MenuItem>
              <MenuItem value="recommend_revert">Recommend Revert ({counts.revert})</MenuItem>
              <MenuItem value="needs_improvement">Needs Improvement ({counts.needs})</MenuItem>
              <MenuItem value="working_well">Working Well ({counts.working})</MenuItem>
            </TextField>
          )}
        >
          {visible.length === 0 ? (
            <EmptyState
              icon={<RateReviewRoundedIcon fontSize="large" />}
              title="No feedback found"
              description={
                feedback.length === 0
                  ? 'No client model feedback has been submitted yet.'
                  : 'No feedback entries match the selected sentiment filter.'
              }
              sx={{ py: 4 }}
            />
          ) : (
            <Stack spacing={2}>
              {visible.map((item) => {
                const sMeta = sentimentChip(item.sentiment);
                const canRevert = !item.reverted && (item.round_number == null || item.round_number > 0);
                return (
                  <Box
                    key={item.feedback_id}
                    sx={(theme) => {
                      const accent = theme.palette[sMeta.color]?.main || theme.palette.primary.main;
                      return {
                        p: { xs: 2, sm: 2.25 },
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
                    <Stack
                      direction={{ xs: 'column', sm: 'row' }}
                      spacing={1.25}
                      sx={{ justifyContent: 'space-between', alignItems: { sm: 'center' }, mb: 1.5 }}
                    >
                      <Stack direction="row" spacing={1.25} sx={{ alignItems: 'center', minWidth: 0 }}>
                        <Avatar
                          sx={(theme) => ({
                            width: 36,
                            height: 36,
                            fontSize: '0.88rem',
                            fontWeight: 800,
                            bgcolor: alpha(theme.palette[sMeta.color]?.main || theme.palette.primary.main, 0.14),
                            color: theme.palette[sMeta.color]?.dark || theme.palette.primary.main,
                          })}
                        >
                          {String(item.username || 'C').charAt(0).toUpperCase()}
                        </Avatar>
                        <Box sx={{ minWidth: 0 }}>
                          <Typography fontWeight={700} variant="body1">
                            {item.username} · {item.experiment_name || expNameById[item.experiment_id] || item.experiment_id}
                            {item.round_number != null ? ` · Round ${item.round_number}` : ''}
                          </Typography>
                          <Stack direction="row" spacing={1} sx={{ alignItems: 'center', mt: 0.25 }}>
                            <Typography variant="caption" color="text.secondary">
                              {new Date(item.created_at).toLocaleString()}
                            </Typography>
                            <RatingStars value={item.rating} />
                          </Stack>
                        </Box>
                      </Stack>
                      <Stack direction="row" spacing={0.75} sx={{ alignItems: 'center', flexShrink: 0 }}>
                        <Chip size="small" label={sMeta.label} color={sMeta.color} />
                        {item.reverted && <Chip size="small" label="Reverted" color="info" />}
                      </Stack>
                    </Stack>

                    <Box
                      sx={(t) => ({
                        p: 1.5,
                        borderRadius: '10px',
                        bgcolor: t.sentry?.surfaceSubtle || 'action.hover',
                        border: `1px solid ${t.palette.divider}`,
                        mb: canRevert && item.sentiment !== 'working_well' ? 1.5 : 0,
                      })}
                    >
                      <Typography variant="body2">{item.comment}</Typography>
                    </Box>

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
