import { useCallback, useEffect, useMemo, useState } from 'react';
import { useDispatch, useSelector } from 'react-redux';
import {
  Alert,
  Avatar,
  Box,
  Button,
  Chip,
  CircularProgress,
  Divider,
  LinearProgress,
  MenuItem,
  Stack,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  TextField,
  Typography,
} from '@mui/material';
import { alpha } from '@mui/material/styles';
import HubRoundedIcon from '@mui/icons-material/HubRounded';
import DownloadRoundedIcon from '@mui/icons-material/DownloadRounded';
import RestoreRoundedIcon from '@mui/icons-material/RestoreRounded';
import RefreshRoundedIcon from '@mui/icons-material/RefreshRounded';
import MergeTypeRoundedIcon from '@mui/icons-material/MergeTypeRounded';
import DeleteOutlineRoundedIcon from '@mui/icons-material/DeleteOutlineRounded';
import GroupRoundedIcon from '@mui/icons-material/GroupRounded';
import ShieldRoundedIcon from '@mui/icons-material/ShieldRounded';
import HistoryRoundedIcon from '@mui/icons-material/HistoryRounded';
import LayersRoundedIcon from '@mui/icons-material/LayersRounded';
import CheckCircleRoundedIcon from '@mui/icons-material/CheckCircleRounded';
import ArrowBackRoundedIcon from '@mui/icons-material/ArrowBackRounded';
import SearchRoundedIcon from '@mui/icons-material/SearchRounded';
import PersonOutlineRoundedIcon from '@mui/icons-material/PersonOutlineRounded';
import LockRoundedIcon from '@mui/icons-material/LockRounded';
import QueryStatsRoundedIcon from '@mui/icons-material/QueryStatsRounded';
import OpenInNewRoundedIcon from '@mui/icons-material/OpenInNewRounded';
import InputAdornment from '@mui/material/InputAdornment';
import { fetchExperiments, selectAllExperiments, setActiveGlobalModel } from '../store/slices/experimentsSlice';
import { useSearchParams } from 'react-router-dom';
import apiClient from '../api/client';
import { EmptyState, PageHeader, Panel, StatTile, StatusChip } from '../components/ui';
import { progressOf, roundsOf } from '../utils/status';

const formatThumbAccuracy = (value) => {
  if (value == null || Number.isNaN(Number(value))) return '—';
  const num = Number(value);
  return `${(num <= 1 ? num * 100 : num).toFixed(1)}%`;
};

function AdminModelThumbnailCard({
  exp,
  confirmDeleteId,
  onRequestDelete,
  onCancelDelete,
  onConfirmDelete,
  deleting,
  settingActiveId,
  onSetActive,
  onOpen,
}) {
  const { current, total } = roundsOf(exp);
  const progress = progressOf(exp);
  const stats = exp.stats_summary || {};
  const hasStats = Boolean(stats.stats_shared);
  const dataset = exp.config?.dataset || 'Dataset';
  const arch = exp.config?.model_type || exp.config?.model_variant || 'patch_plm';
  const owner = exp.username || 'client';
  const epsilon = exp.config?.epsilon ?? 8;
  const isCompleted = exp.status === 'completed';
  const isRunning = ['running', 'pending', 'queued'].includes(exp.status);
  const isConfirming = confirmDeleteId === exp.id;

  return (
    <Box
      role="button"
      tabIndex={0}
      onClick={() => onOpen(exp.id)}
      onKeyDown={(e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          onOpen(exp.id);
        }
      }}
      sx={(theme) => {
        const accentColor = exp.is_active_global
          ? theme.palette.success.main
          : isCompleted
            ? theme.palette.success.main
            : isRunning
              ? theme.palette.primary.main
              : exp.status === 'paused'
                ? theme.palette.warning.main
                : theme.palette.text.secondary;
        return {
          position: 'relative',
          display: 'flex',
          flexDirection: 'column',
          gap: 1.5,
          p: 2.25,
          borderRadius: 3,
          cursor: 'pointer',
          outline: 'none',
          border: `1px solid ${alpha(accentColor, theme.palette.mode === 'dark' ? 0.24 : 0.2)}`,
          backgroundColor: theme.palette.background.paper,
          backgroundImage: `linear-gradient(155deg, ${alpha(accentColor, theme.palette.mode === 'dark' ? 0.12 : 0.06)} 0%, transparent 55%)`,
          boxShadow: theme.shadows[1],
          transition: 'transform 160ms ease, border-color 160ms ease, box-shadow 160ms ease',
          '&::before': {
            content: '""',
            position: 'absolute',
            top: 0,
            left: 18,
            right: 18,
            height: '3px',
            borderRadius: '0 0 4px 4px',
            background: `linear-gradient(90deg, ${accentColor}, ${alpha(accentColor, 0.25)})`,
          },
          '&:hover, &:focus-visible': {
            transform: 'translateY(-2px)',
            borderColor: accentColor,
            boxShadow: `0 12px 26px ${alpha(accentColor, 0.18)}`,
          },
        };
      }}
    >
      <Stack direction="row" spacing={1.25} sx={{ justifyContent: 'space-between', alignItems: 'flex-start' }}>
        <Box sx={{ minWidth: 0, flex: 1 }}>
          <Typography variant="subtitle1" fontWeight={700} noWrap title={exp.name || exp.id}>
            {exp.name || exp.id}
          </Typography>
          <Stack direction="row" spacing={1} sx={{ alignItems: 'center', mt: 0.4, flexWrap: 'wrap', gap: 0.5 }}>
            <Chip
              size="small"
              icon={<PersonOutlineRoundedIcon sx={{ fontSize: 14 }} />}
              label={owner}
              variant="outlined"
              sx={{ height: 22, '& .MuiChip-label': { px: 0.85, fontSize: '0.72rem', fontWeight: 600 } }}
            />
            <Typography
              variant="caption"
              color="text.secondary"
              sx={{ fontFamily: (t) => t.sentry?.fontMono, fontSize: '0.72rem' }}
            >
              {String(exp.id || '').slice(0, 8)}
            </Typography>
          </Stack>
        </Box>
        <Stack direction="row" spacing={0.75} sx={{ alignItems: 'center', flexWrap: 'wrap', justifyContent: 'flex-end' }}>
          {Boolean(exp.is_active_global) && (
            <Chip
              size="small"
              color="success"
              icon={<CheckCircleRoundedIcon sx={{ fontSize: 15 }} />}
              label="Active Global"
              sx={{ fontWeight: 700 }}
            />
          )}
          <StatusChip status={exp.status} />
        </Stack>
      </Stack>

      <Stack direction="row" spacing={0.75} sx={{ flexWrap: 'wrap', gap: 0.75 }}>
        <Chip size="small" label={dataset} variant="outlined" />
        <Chip size="small" label={arch} variant="outlined" />
        <Chip size="small" label={`DP ε=${epsilon}`} variant="outlined" />
        <Chip
          size="small"
          icon={hasStats ? <QueryStatsRoundedIcon sx={{ fontSize: 14 }} /> : <LockRoundedIcon sx={{ fontSize: 14 }} />}
          label={hasStats ? 'Stats Shared' : 'Weights Only'}
          color={hasStats ? 'success' : 'default'}
          variant={hasStats ? 'filled' : 'outlined'}
        />
      </Stack>

      <Box>
        <Stack direction="row" sx={{ justifyContent: 'space-between', mb: 0.6 }}>
          <Typography variant="caption" color="text.secondary" fontWeight={600}>
            Round {current} / {total ?? '—'}
          </Typography>
          <Typography
            variant="caption"
            fontWeight={700}
            sx={{ fontFamily: (t) => t.sentry?.fontMono }}
          >
            {Math.round(progress)}%
          </Typography>
        </Stack>
        <LinearProgress
          variant="determinate"
          value={progress}
          color={isCompleted ? 'success' : 'primary'}
          sx={{ height: 7, borderRadius: 4 }}
        />
      </Box>

      <Box
        sx={(theme) => ({
          px: 1.5,
          py: 1.1,
          borderRadius: 2,
          bgcolor: alpha(theme.palette.text.primary, theme.palette.mode === 'dark' ? 0.045 : 0.03),
          border: `1px solid ${theme.palette.divider}`,
        })}
      >
        {hasStats ? (
          <Stack direction="row" spacing={1.5} sx={{ justifyContent: 'space-between', flexWrap: 'wrap', gap: 1 }}>
            <Box>
              <Typography variant="caption" color="text.secondary" display="block">
                Accuracy
              </Typography>
              <Typography variant="body2" fontWeight={700} color="success.main">
                {formatThumbAccuracy(stats.latest_accuracy)}
              </Typography>
            </Box>
            <Box>
              <Typography variant="caption" color="text.secondary" display="block">
                Loss
              </Typography>
              <Typography variant="body2" fontWeight={700}>
                {stats.latest_loss != null ? Number(stats.latest_loss).toFixed(4) : '—'}
              </Typography>
            </Box>
            <Box>
              <Typography variant="caption" color="text.secondary" display="block">
                Rounds Logged
              </Typography>
              <Typography variant="body2" fontWeight={700}>
                {stats.rounds_uploaded ?? current}
              </Typography>
            </Box>
          </Stack>
        ) : (
          <Stack direction="row" spacing={1} sx={{ alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap' }}>
            <Typography variant="caption" color="text.secondary">
              Metrics hidden (weights-only privacy)
            </Typography>
            <Typography variant="caption" fontWeight={600} color="text.secondary">
              {exp.runtime_available === false ? 'Snapshot only' : 'Runtime ready'}
            </Typography>
          </Stack>
        )}
      </Box>

      <Divider />

      <Stack direction="row" spacing={1} sx={{ justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 1 }}>
        <Typography variant="caption" color="text.secondary">
          {exp.runtime_available === false ? 'Snapshot only' : 'Runtime ready'}
          {exp.createdAt ? ` · ${new Date(exp.createdAt).toLocaleDateString()}` : ''}
        </Typography>

        <Stack direction="row" spacing={0.75} sx={{ alignItems: 'center', flexWrap: 'wrap' }}>
          {isConfirming ? (
            <>
              <Button
                size="small"
                color="error"
                variant="contained"
                disabled={deleting}
                onClick={(e) => {
                  e.stopPropagation();
                  onConfirmDelete(exp.id);
                }}
              >
                Confirm Delete
              </Button>
              <Button
                size="small"
                variant="outlined"
                disabled={deleting}
                onClick={(e) => {
                  e.stopPropagation();
                  onCancelDelete();
                }}
              >
                Cancel
              </Button>
            </>
          ) : (
            <>
              <Button
                size="small"
                color="error"
                variant="text"
                aria-label={`Delete ${exp.name || exp.id}`}
                startIcon={<DeleteOutlineRoundedIcon />}
                onClick={(e) => {
                  e.stopPropagation();
                  onRequestDelete(exp.id);
                }}
              >
                Delete
              </Button>
              {!exp.is_active_global && exp.runtime_available !== false && (
                <Button
                  size="small"
                  color="success"
                  variant="outlined"
                  startIcon={<CheckCircleRoundedIcon />}
                  disabled={deleting || settingActiveId === exp.id}
                  onClick={(e) => {
                    e.stopPropagation();
                    onSetActive?.(exp.id);
                  }}
                >
                  {settingActiveId === exp.id ? 'Activating...' : 'Set Active'}
                </Button>
              )}
              <Button
                size="small"
                variant="outlined"
                endIcon={<OpenInNewRoundedIcon />}
                onClick={(e) => {
                  e.stopPropagation();
                  onOpen(exp.id);
                }}
              >
                Open
              </Button>
            </>
          )}
        </Stack>
      </Stack>
    </Box>
  );
}

const AdminGlobalModels = () => {
  const dispatch = useDispatch();
  const [searchParams, setSearchParams] = useSearchParams();
  const experiments = useSelector(selectAllExperiments);
  const selectedId = searchParams.get('experiment') || '';
  const setSelectedId = useCallback(
    (nextId) => {
      if (nextId) {
        setSearchParams({ experiment: nextId });
      } else {
        setSearchParams({});
      }
    },
    [setSearchParams]
  );
  const [searchQuery, setSearchQuery] = useState('');
  const [statusFilter, setStatusFilter] = useState('all');
  const [cardDeleteId, setCardDeleteId] = useState('');
  const [versionsData, setVersionsData] = useState(null);
  const [loadingVersions, setLoadingVersions] = useState(false);
  const [revertReason, setRevertReason] = useState('');
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [settingActiveId, setSettingActiveId] = useState('');
  const [actionState, setActionState] = useState({ state: 'idle', message: '' });

  const selected = useMemo(
    () => (selectedId ? experiments.find((exp) => exp.id === selectedId) || null : null),
    [experiments, selectedId]
  );
  const expId = selected?.id || '';

  useEffect(() => {
    setConfirmDelete(false);
    setVersionsData(null);
  }, [expId]);

  const loadModelState = useCallback(async () => {
    dispatch(fetchExperiments({ limit: 100 }));
    if (!expId) {
      setLoadingVersions(false);
      return;
    }
    setLoadingVersions(true);
    try {
      const { data } = await apiClient.get(`/experiments/${expId}/versions`, { skipErrorToast: true });
      setVersionsData(data);
    } catch {
      setVersionsData(null);
    } finally {
      setLoadingVersions(false);
    }
  }, [dispatch, expId]);

  useEffect(() => {
    loadModelState();
  }, [loadModelState]);

  const handleDownloadModel = async () => {
    if (!expId) return;
    setActionState({ state: 'loading', message: '' });
    try {
      const response = await apiClient.get(`/experiments/${expId}/model`, {
        responseType: 'blob',
        timeout: 180000,
      });
      const url = URL.createObjectURL(response.data);
      const link = document.createElement('a');
      link.href = url;
      link.download = `${expId}-round-${versionsData?.current_round ?? selected?.currentRound ?? 0}-global-model.pt`;
      link.click();
      URL.revokeObjectURL(url);
      setActionState({ state: 'success', message: 'Global model downloaded.' });
    } catch (err) {
      setActionState({
        state: 'error',
        message: err.response?.data?.message || 'Global model checkpoint is not ready yet.',
      });
    }
  };

  const handleAggregatePending = async () => {
    if (!expId) return;
    setActionState({ state: 'loading', message: '' });
    try {
      const { data } = await apiClient.post(`/experiments/${expId}/aggregate`);
      setActionState({
        state: 'success',
        message: data.status === 'aggregated'
          ? `Aggregated pending updates into Round ${data.round} with DP-FedAvg.`
          : `Aggregation status: ${data.status}`,
      });
      await loadModelState();
    } catch (err) {
      setActionState({
        state: 'error',
        message: err.response?.data?.message || 'Failed to run aggregation.',
      });
    }
  };

  const handleRevert = async (targetRound) => {
    if (!expId) return;
    setActionState({ state: 'loading', message: `Reverting global model to Round ${targetRound}...` });
    try {
      const { data } = await apiClient.post(`/experiments/${expId}/revert`, {
        target_round: targetRound,
        reason: revertReason.trim() || `Admin reverted global model to Round ${targetRound}`,
      });
      setRevertReason('');
      setActionState({
        state: 'success',
        message: `Global model reverted from Round ${data.from_round} to Round ${data.current_round}. Experiment is active and ready for clients.`,
      });
      await loadModelState();
    } catch (err) {
      setActionState({
        state: 'error',
        message: err.response?.data?.message || 'Unable to revert global model.',
      });
    }
  };

  const handleDeleteExperiment = async (maybeId) => {
    const targetId = typeof maybeId === 'string' ? maybeId : expId;
    if (!targetId) return;
    setActionState({ state: 'loading', message: 'Deleting experiment...' });
    try {
      await apiClient.delete(`/experiments/${targetId}`, { timeout: 60000 });
      setConfirmDelete(false);
      setCardDeleteId('');
      if (targetId === expId) {
        setSelectedId('');
        setVersionsData(null);
      }
      setActionState({ state: 'success', message: 'Experiment deleted successfully.' });
      await dispatch(fetchExperiments({ limit: 100 }));
    } catch (err) {
      setConfirmDelete(false);
      setCardDeleteId('');
      setActionState({
        state: 'error',
        message: err.response?.data?.message || 'Unable to delete experiment.',
      });
    }
  };

  const handleSetActiveGlobal = async (maybeId) => {
    const targetId = typeof maybeId === 'string' ? maybeId : expId;
    if (!targetId) return;
    setSettingActiveId(targetId);
    setActionState({ state: 'loading', message: 'Setting Active Global Model...' });
    try {
      await dispatch(setActiveGlobalModel(targetId)).unwrap();
      await dispatch(fetchExperiments({ limit: 100 }));
      setActionState({
        state: 'success',
        message: 'Active Global Model updated. All clients now predict, feedback, and finetune on this model.',
      });
    } catch (err) {
      setActionState({
        state: 'error',
        message: typeof err === 'string' ? err : (err?.message || 'Unable to set Active Global Model.'),
      });
    } finally {
      setSettingActiveId('');
    }
  };

  const modelCounts = useMemo(() => {
    const running = experiments.filter((e) => ['running', 'pending', 'queued'].includes(e.status)).length;
    const completed = experiments.filter((e) => e.status === 'completed').length;
    const other = Math.max(0, experiments.length - running - completed);
    const shared = experiments.filter((e) => Boolean(e.stats_summary?.stats_shared)).length;
    return { all: experiments.length, running, completed, other, shared };
  }, [experiments]);

  const filteredExperiments = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return experiments.filter((exp) => {
      const isRun = ['running', 'pending', 'queued'].includes(exp.status);
      const isDone = exp.status === 'completed';
      if (statusFilter === 'running' && !isRun) return false;
      if (statusFilter === 'completed' && !isDone) return false;
      if (statusFilter === 'other' && (isRun || isDone)) return false;
      if (!q) return true;
      const hay = [
        exp.name,
        exp.id,
        exp.username,
        exp.config?.dataset,
        exp.config?.model_type,
        exp.config?.model_variant,
      ]
        .filter(Boolean)
        .join(' ')
        .toLowerCase();
      return hay.includes(q);
    });
  }, [experiments, searchQuery, statusFilter]);

  const currentRound = versionsData?.current_round ?? selected?.currentRound ?? 0;
  const totalRounds = versionsData?.total_rounds ?? selected?.totalRounds ?? 0;
  const roundPct = totalRounds > 0 ? Math.min(100, Math.round((currentRound / totalRounds) * 100)) : 0;
  const contributors = versionsData?.contributors || [];
  const versions = versionsData?.versions || [];
  const revertHistory = versionsData?.revert_history || [];
  const anyVisibleStats = contributors.some((c) => !c.stats_hidden && (c.loss != null || c.accuracy != null));
  const isRuntimeUnavailable = selected?.runtime_available === false;

  return (
    <Box className="sentry-page-enter">
      <PageHeader
        eyebrow="Control Plane"
        title="Global Models & Contributors"
        subtitle="Inspect active global model versions, contributing clients, DP-FedAvg aggregation, and revert if client feedback reports degradation."
        icon={<HubRoundedIcon />}
        actions={(
          <Stack direction="row" spacing={1} sx={{ alignItems: 'center', flexWrap: 'wrap' }}>
            {selected && (
              <Button
                size="small"
                variant="outlined"
                startIcon={<ArrowBackRoundedIcon />}
                onClick={() => setSelectedId('')}
              >
                Back to Global Models
              </Button>
            )}
            <Button size="small" variant="outlined" startIcon={<RefreshRoundedIcon />} onClick={loadModelState}>
              Refresh
            </Button>
            {selected?.is_active_global && (
              <Chip
                size="small"
                color="success"
                icon={<CheckCircleRoundedIcon sx={{ fontSize: 15 }} />}
                label="Active Global Model"
                sx={{ fontWeight: 700 }}
              />
            )}
            {selected && <StatusChip status={versionsData?.status || selected.status} />}
          </Stack>
        )}
      />

      {!selected && actionState.state !== 'idle' && actionState.message && (
        <Alert
          severity={actionState.state === 'error' ? 'error' : actionState.state === 'loading' ? 'info' : 'success'}
          sx={{ mb: 2.5 }}
          onClose={() => setActionState({ state: 'idle', message: '' })}
        >
          {actionState.message}
        </Alert>
      )}

      {experiments.length === 0 ? (
        <Panel>
          <EmptyState
            icon={<HubRoundedIcon fontSize="large" />}
            title="No global models yet"
            description="No federated experiments have been created by clients yet. Once a client initializes an experiment, its checkpoints will appear here."
          />
        </Panel>
      ) : !selected ? (
        <Stack spacing={3}>
          <Box sx={{ display: 'grid', gap: 2, gridTemplateColumns: { xs: 'repeat(2, 1fr)', md: 'repeat(4, 1fr)' } }}>
            <StatTile
              label="Global Models"
              value={modelCounts.all}
              hint="Total models in control plane"
              icon={<LayersRoundedIcon />}
              accent="primary"
            />
            <StatTile
              label="Active Runs"
              value={modelCounts.running}
              hint="Training or queued right now"
              icon={<HubRoundedIcon />}
              accent="primary"
            />
            <StatTile
              label="Completed"
              value={modelCounts.completed}
              hint="Ready for audit or prediction"
              icon={<CheckCircleRoundedIcon />}
              accent="success"
            />
            <StatTile
              label="Stats Shared"
              value={modelCounts.shared}
              hint="Client metrics opted in"
              icon={<ShieldRoundedIcon />}
              accent="secondary"
            />
          </Box>

          <Panel
            title="All Global Models"
            subtitle="Click any model thumbnail to inspect round snapshots, contributors, shared client metrics, or revert checkpoints."
          >
            <Stack spacing={2.5}>
              <Stack
                direction={{ xs: 'column', md: 'row' }}
                spacing={1.5}
                sx={{ justifyContent: 'space-between', alignItems: { md: 'center' } }}
              >
                <TextField
                  size="small"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="Search by experiment, owner, dataset, or model..."
                  sx={{ minWidth: { md: 320 }, flex: { md: '0 1 380px' } }}
                  slotProps={{
                    input: {
                      startAdornment: (
                        <InputAdornment position="start">
                          <SearchRoundedIcon fontSize="small" color="action" />
                        </InputAdornment>
                      ),
                    },
                  }}
                />
                <Stack direction="row" spacing={1} sx={{ flexWrap: 'wrap', gap: 0.75 }}>
                  {[
                    { key: 'all', label: `All (${modelCounts.all})` },
                    { key: 'running', label: `Running (${modelCounts.running})` },
                    { key: 'completed', label: `Completed (${modelCounts.completed})` },
                    ...(modelCounts.other > 0 ? [{ key: 'other', label: `Paused / Other (${modelCounts.other})` }] : []),
                  ].map((pill) => (
                    <Chip
                      key={pill.key}
                      clickable
                      label={pill.label}
                      color={statusFilter === pill.key ? 'primary' : 'default'}
                      variant={statusFilter === pill.key ? 'filled' : 'outlined'}
                      onClick={() => setStatusFilter(pill.key)}
                    />
                  ))}
                </Stack>
              </Stack>

              {filteredExperiments.length === 0 ? (
                <EmptyState
                  icon={<HubRoundedIcon fontSize="large" />}
                  title="No matching global models"
                  description="Try clearing your search query or switching the status filter."
                />
              ) : (
                <Box
                  sx={{
                    display: 'grid',
                    gap: 2.25,
                    gridTemplateColumns: {
                      xs: '1fr',
                      md: 'repeat(2, minmax(0, 1fr))',
                      xl: 'repeat(3, minmax(0, 1fr))',
                    },
                  }}
                >
                  {filteredExperiments.map((exp) => (
                    <AdminModelThumbnailCard
                      key={exp.id}
                      exp={exp}
                      confirmDeleteId={cardDeleteId}
                      onRequestDelete={(id) => setCardDeleteId(id)}
                      onCancelDelete={() => setCardDeleteId('')}
                      onConfirmDelete={(id) => handleDeleteExperiment(id)}
                      deleting={actionState.state === 'loading'}
                      settingActiveId={settingActiveId}
                      onSetActive={(id) => handleSetActiveGlobal(id)}
                      onOpen={(id) => setSelectedId(id)}
                    />
                  ))}
                </Box>
              )}
            </Stack>
          </Panel>
        </Stack>
      ) : (
        <Stack spacing={3}>
          <Box sx={{ display: 'grid', gap: 2, gridTemplateColumns: { xs: 'repeat(2, 1fr)', md: 'repeat(4, 1fr)' } }}>
            <StatTile
              label="Active Global Model"
              value={`R${currentRound} / ${totalRounds || '—'}`}
              hint={selected?.name || expId}
              icon={<LayersRoundedIcon />}
              accent="primary"
            />
            <StatTile
              label="Contributors"
              value={contributors.length}
              hint="Clients accepted into model"
              icon={<GroupRoundedIcon />}
              accent="info"
            />
            <StatTile
              label="Privacy Guard"
              value="DP-FedAvg"
              hint="DP-SGD clip & noise enforced"
              icon={<ShieldRoundedIcon />}
              accent="success"
            />
            <StatTile
              label="Reverts Recorded"
              value={revertHistory.length}
              hint="Rollback actions in audit log"
              icon={<HistoryRoundedIcon />}
              accent="warning"
            />
          </Box>

          <Panel
            title="Selected Global Model"
            subtitle="Switch active checkpoint, download global weights, aggregate pending updates, or remove stale runs."
            icon={<HubRoundedIcon />}
          >
            <Stack spacing={2.25}>
              {actionState.message && (
                <Alert
                  severity={actionState.state === 'error' ? 'error' : actionState.state === 'success' ? 'success' : 'info'}
                  onClose={() => setActionState({ state: 'idle', message: '' })}
                >
                  {actionState.message}
                </Alert>
              )}

              {isRuntimeUnavailable && (
                <Alert severity="warning">
                  Historical experiment metadata only — the live Python checkpoint runtime is not loaded in memory (e.g., after a container restart). Model download, aggregation, and rollback require an active runtime. You may still delete stale experiments below.
                </Alert>
              )}

              <Stack direction={{ xs: 'column', md: 'row' }} spacing={2} sx={{ alignItems: { md: 'center' } }}>
                <TextField
                  select
                  size="small"
                  label="Experiment / Global Model"
                  value={expId || ''}
                  onChange={(e) => setSelectedId(e.target.value)}
                  sx={{ flex: { md: 1 }, minWidth: 0, width: { xs: '100%', md: 'auto' } }}
                >
                  {experiments.map((exp) => (
                    <MenuItem key={exp.id} value={exp.id}>
                      {exp.name || exp.id} · Round {exp.currentRound ?? 0}/{exp.totalRounds ?? '?'} · {exp.status}
                    </MenuItem>
                  ))}
                </TextField>

                <Box sx={{ minWidth: { md: 220 }, flexShrink: 0 }}>
                  <Stack direction="row" sx={{ justifyContent: 'space-between', mb: 0.5 }}>
                    <Typography variant="caption" color="text.secondary" fontWeight={700}>
                      Round Progress
                    </Typography>
                    <Typography variant="caption" fontWeight={800} sx={{ fontFamily: (t) => t.sentry?.fontMono }}>
                      {roundPct}%
                    </Typography>
                  </Stack>
                  <LinearProgress
                    variant="determinate"
                    value={roundPct}
                    color={(versionsData?.status || selected?.status) === 'completed' ? 'success' : 'primary'}
                    sx={{ height: 7 }}
                  />
                </Box>
              </Stack>

              <Divider />

              <Stack
                direction="row"
                spacing={1.25}
                useFlexGap
                sx={{ flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center' }}
              >
                <Stack direction="row" spacing={1.25} useFlexGap sx={{ flexWrap: 'wrap' }}>
                  <Button
                    variant="contained"
                    startIcon={<DownloadRoundedIcon />}
                    onClick={handleDownloadModel}
                    disabled={!expId || isRuntimeUnavailable || actionState.state === 'loading'}
                  >
                    Download Global Model (Round {currentRound})
                  </Button>
                  <Button
                    variant="outlined"
                    startIcon={<MergeTypeRoundedIcon />}
                    onClick={handleAggregatePending}
                    disabled={!expId || isRuntimeUnavailable || actionState.state === 'loading'}
                  >
                    Aggregate Queued Updates
                  </Button>
                  {selected?.is_active_global ? (
                    <Chip
                      color="success"
                      icon={<CheckCircleRoundedIcon />}
                      label="Current Active Global Model"
                      sx={{ fontWeight: 700, alignSelf: 'center' }}
                    />
                  ) : (
                    <Button
                      variant="contained"
                      color="success"
                      startIcon={<CheckCircleRoundedIcon />}
                      onClick={() => handleSetActiveGlobal(expId)}
                      disabled={!expId || isRuntimeUnavailable || actionState.state === 'loading'}
                    >
                      {settingActiveId === expId ? 'Activating...' : 'Set as Active Global Model'}
                    </Button>
                  )}
                </Stack>

                {confirmDelete ? (
                  <Stack direction="row" spacing={1} sx={{ alignItems: 'center' }}>
                    <Button
                      variant="contained"
                      color="error"
                      startIcon={<DeleteOutlineRoundedIcon />}
                      onClick={() => handleDeleteExperiment(expId)}
                      disabled={!expId || actionState.state === 'loading'}
                    >
                      Confirm Delete
                    </Button>
                    <Button
                      variant="text"
                      onClick={() => setConfirmDelete(false)}
                      disabled={actionState.state === 'loading'}
                    >
                      Cancel
                    </Button>
                  </Stack>
                ) : (
                  <Button
                    variant="outlined"
                    color="error"
                    startIcon={<DeleteOutlineRoundedIcon />}
                    onClick={() => setConfirmDelete(true)}
                    disabled={!expId || actionState.state === 'loading'}
                  >
                    Delete Experiment
                  </Button>
                )}
              </Stack>
            </Stack>
          </Panel>

          <Panel
            title="Contributors to This Global Model"
            subtitle="Local training metrics are displayed only when the contributing client chose to share stats; otherwise only weights and sample counts are visible."
            icon={<GroupRoundedIcon />}
          >
            {loadingVersions ? (
              <Box sx={{ py: 3, display: 'flex', justifyContent: 'center' }}>
                <CircularProgress size={26} />
              </Box>
            ) : contributors.length === 0 ? (
              <EmptyState
                icon={<GroupRoundedIcon fontSize="large" />}
                title="No client updates yet"
                description="Once edge clients upload DP-SGD updates for this experiment, participation metrics will appear here."
                sx={{ py: 4 }}
              />
            ) : (
              <TableContainer>
                <Table size="small">
                  <TableHead>
                    <TableRow>
                      <TableCell>Client</TableCell>
                      <TableCell>Latest Round</TableCell>
                      <TableCell>Uploads</TableCell>
                      <TableCell>Local Samples</TableCell>
                      {anyVisibleStats && <TableCell>Shared Loss / Acc</TableCell>}
                      <TableCell>Metrics Visibility</TableCell>
                      <TableCell>Status</TableCell>
                    </TableRow>
                  </TableHead>
                  <TableBody>
                    {contributors.map((c) => {
                      const hidden = Boolean(c.stats_hidden) || c.loss == null;
                      return (
                        <TableRow key={c.client_id}>
                          <TableCell>
                            <Stack direction="row" spacing={1.25} sx={{ alignItems: 'center' }}>
                              <Avatar
                                sx={(t) => ({
                                  width: 28,
                                  height: 28,
                                  fontSize: '0.75rem',
                                  fontWeight: 800,
                                  bgcolor: alpha(t.palette.primary.main, 0.14),
                                  color: t.palette.primary.main,
                                })}
                              >
                                {String(c.client_id || 'C').charAt(0).toUpperCase()}
                              </Avatar>
                              <Typography variant="body2" fontWeight={700}>{c.client_id}</Typography>
                            </Stack>
                          </TableCell>
                          <TableCell sx={{ fontFamily: (t) => t.sentry?.fontMono, fontWeight: 600 }}>
                            Round {c.round ?? '—'}
                          </TableCell>
                          <TableCell sx={{ fontFamily: (t) => t.sentry?.fontMono }}>{c.uploads_count ?? 1}</TableCell>
                          <TableCell sx={{ fontFamily: (t) => t.sentry?.fontMono }}>{c.num_samples ?? '—'}</TableCell>
                          {anyVisibleStats && (
                            <TableCell sx={{ fontFamily: (t) => t.sentry?.fontMono, fontSize: '0.8rem' }}>
                              {hidden
                                ? '—'
                                : `Loss ${Number(c.loss).toFixed(4)}${c.accuracy != null ? ` · Acc ${(Number(c.accuracy) * 100).toFixed(1)}%` : ''}`}
                            </TableCell>
                          )}
                          <TableCell>
                            <Chip
                              size="small"
                              label={hidden ? 'Hidden (Weights Only)' : 'Shared by Client'}
                              color={hidden ? 'default' : 'info'}
                              variant={hidden ? 'outlined' : 'filled'}
                            />
                          </TableCell>
                          <TableCell>
                            <Chip size="small" color={c.status === 'accepted' ? 'success' : 'default'} label={c.status || 'accepted'} />
                          </TableCell>
                        </TableRow>
                      );
                    })}
                  </TableBody>
                </Table>
              </TableContainer>
            )}
          </Panel>

          <Panel
            title="Model Snapshots & Revert"
            subtitle="Roll back the active global model to any earlier round snapshot if client feedback reports poor performance."
            icon={<HistoryRoundedIcon />}
          >
            <Stack spacing={2.25}>
              <TextField
                size="small"
                label="Revert Reason (optional, saved to audit log & client feedback)"
                placeholder="e.g., Client feedback flagged degraded precision after Round 2"
                value={revertReason}
                onChange={(e) => setRevertReason(e.target.value)}
                fullWidth
              />
              {versions.length === 0 ? (
                <Typography color="text.secondary" variant="body2">No saved round snapshots found yet.</Typography>
              ) : (
                <Stack spacing={0} sx={{ position: 'relative' }}>
                  {versions.map((ver, idx) => {
                    const isLast = idx === versions.length - 1;
                    return (
                      <Box
                        key={ver.round}
                        sx={{
                          display: 'flex',
                          gap: 2,
                          pb: isLast ? 0 : 1.75,
                          position: 'relative',
                        }}
                      >
                        {/* Timeline spine */}
                        <Box sx={{ display: 'flex', flexDirection: 'column', alignItems: 'center', width: 24, flexShrink: 0 }}>
                          <Box
                            sx={(theme) => ({
                              width: 14,
                              height: 14,
                              mt: 2.25,
                              borderRadius: '50%',
                              bgcolor: ver.is_current ? theme.palette.primary.main : 'transparent',
                              border: `2.5px solid ${ver.is_current ? theme.palette.primary.main : theme.palette.divider}`,
                              boxShadow: ver.is_current ? `0 0 0 4px ${alpha(theme.palette.primary.main, 0.2)}` : 'none',
                              zIndex: 1,
                            })}
                          />
                          {!isLast && (
                            <Box sx={{ width: 2, flexGrow: 1, bgcolor: 'divider', mt: 0.5 }} />
                          )}
                        </Box>

                        <Box
                          sx={(theme) => ({
                            flex: 1,
                            minWidth: 0,
                            p: 2,
                            borderRadius: '12px',
                            bgcolor: ver.is_current
                              ? alpha(theme.palette.primary.main, theme.sentry?.isDark ? 0.10 : 0.05)
                              : (theme.sentry?.surfaceSubtle || 'action.hover'),
                            border: '1px solid',
                            borderColor: ver.is_current ? alpha(theme.palette.primary.main, 0.45) : 'divider',
                            display: 'flex',
                            justifyContent: 'space-between',
                            alignItems: 'center',
                            flexWrap: 'wrap',
                            gap: 1.5,
                          })}
                        >
                          <Box sx={{ minWidth: 0 }}>
                            <Stack direction="row" spacing={1} useFlexGap sx={{ alignItems: 'center', flexWrap: 'wrap' }}>
                              <Typography fontWeight={700}>{ver.label}</Typography>
                              {ver.is_current && (
                                <Chip
                                  size="small"
                                  color="primary"
                                  icon={<CheckCircleRoundedIcon />}
                                  label="Active Global Model"
                                />
                              )}
                              <Chip
                                size="small"
                                variant="outlined"
                                label={ver.has_snapshot ? 'Snapshot Ready' : 'No Disk Snapshot'}
                              />
                            </Stack>
                            <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mt: 0.4 }}>
                              {ver.contributors?.length
                                ? `Contributors: ${ver.contributors.map((c) => c.client_id).join(', ')}`
                                : 'Base checkpoint'}
                            </Typography>
                          </Box>
                          {!ver.is_current && ver.round < currentRound && ver.has_snapshot && (
                            <Button
                              size="small"
                              variant="outlined"
                              color="warning"
                              startIcon={<RestoreRoundedIcon />}
                              onClick={() => handleRevert(ver.round)}
                              disabled={actionState.state === 'loading'}
                            >
                              Revert to Round {ver.round}
                            </Button>
                          )}
                        </Box>
                      </Box>
                    );
                  })}
                </Stack>
              )}

              {revertHistory.length > 0 && (
                <Box
                  sx={(t) => ({
                    p: 1.75,
                    borderRadius: '12px',
                    bgcolor: t.sentry?.surfaceSubtle || 'action.hover',
                    border: `1px solid ${t.palette.divider}`,
                  })}
                >
                  <Typography variant="subtitle2" fontWeight={700} gutterBottom>
                    Revert Audit History
                  </Typography>
                  <Stack spacing={0.75}>
                    {revertHistory.map((rev, idx) => (
                      <Typography key={`${rev.timestamp}-${idx}`} variant="caption" color="text.secondary" sx={{ fontFamily: (t) => t.sentry?.fontMono }}>
                        • Reverted Round {rev.from_round} → Round {rev.to_round} by {rev.admin || 'admin'}
                        {rev.reason ? ` — "${rev.reason}"` : ''}
                      </Typography>
                    ))}
                  </Stack>
                </Box>
              )}
            </Stack>
          </Panel>
        </Stack>
      )}
    </Box>
  );
};

export default AdminGlobalModels;
