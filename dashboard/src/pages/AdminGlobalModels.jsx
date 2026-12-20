import { useCallback, useEffect, useState } from 'react';
import { useDispatch, useSelector } from 'react-redux';
import {
  Alert,
  Box,
  Button,
  Chip,
  CircularProgress,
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
import HubRoundedIcon from '@mui/icons-material/HubRounded';
import DownloadRoundedIcon from '@mui/icons-material/DownloadRounded';
import RestoreRoundedIcon from '@mui/icons-material/RestoreRounded';
import RefreshRoundedIcon from '@mui/icons-material/RefreshRounded';
import MergeTypeRoundedIcon from '@mui/icons-material/MergeTypeRounded';
import DeleteOutlineRoundedIcon from '@mui/icons-material/DeleteOutlineRounded';
import { fetchExperiments, selectAllExperiments } from '../store/slices/experimentsSlice';
import apiClient from '../api/client';
import { PageHeader, Panel, StatTile, StatusChip } from '../components/ui';

const AdminGlobalModels = () => {
  const dispatch = useDispatch();
  const experiments = useSelector(selectAllExperiments);
  const [selectedId, setSelectedId] = useState('');
  const [versionsData, setVersionsData] = useState(null);
  const [loadingVersions, setLoadingVersions] = useState(false);
  const [revertReason, setRevertReason] = useState('');
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [actionState, setActionState] = useState({ state: 'idle', message: '' });

  const selected = experiments.find((exp) => exp.id === selectedId) || experiments[0];
  const expId = selected?.id;

  useEffect(() => {
    setConfirmDelete(false);
  }, [expId]);

  const loadModelState = useCallback(async () => {
    dispatch(fetchExperiments({ limit: 50 }));
    if (!expId) return;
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

  const handleDeleteExperiment = async () => {
    if (!expId) return;
    setActionState({ state: 'loading', message: 'Deleting experiment...' });
    try {
      await apiClient.delete(`/experiments/${expId}`, { timeout: 60000 });
      setConfirmDelete(false);
      setSelectedId('');
      setVersionsData(null);
      setActionState({ state: 'success', message: 'Experiment deleted successfully.' });
      await dispatch(fetchExperiments({ limit: 50 }));
    } catch (err) {
      setConfirmDelete(false);
      setActionState({
        state: 'error',
        message: err.response?.data?.message || 'Unable to delete experiment.',
      });
    }
  };

  const currentRound = versionsData?.current_round ?? selected?.currentRound ?? 0;
  const totalRounds = versionsData?.total_rounds ?? selected?.totalRounds ?? 0;
  const contributors = versionsData?.contributors || [];
  const versions = versionsData?.versions || [];
  const revertHistory = versionsData?.revert_history || [];
  const anyVisibleStats = contributors.some((c) => !c.stats_hidden && (c.loss != null || c.accuracy != null));
  const isRuntimeUnavailable = selected?.runtime_available === false;

  return (
    <Box>
      <PageHeader
        title="Global Models & Contributors"
        subtitle="Inspect active global model versions, contributing clients, DP-FedAvg aggregation, and revert if client feedback reports degradation."
        icon={<HubRoundedIcon />}
        actions={(
          <Stack direction="row" spacing={1} sx={{ alignItems: 'center' }}>
            <Button size="small" variant="outlined" startIcon={<RefreshRoundedIcon />} onClick={loadModelState}>
              Refresh
            </Button>
            {selected && <StatusChip status={versionsData?.status || selected.status} />}
          </Stack>
        )}
      />

      {experiments.length === 0 ? (
        <Alert severity="info">
          No federated experiments have been created by clients yet.
        </Alert>
      ) : (
        <Stack spacing={3}>
          <Box sx={{ display: 'grid', gap: 2, gridTemplateColumns: { xs: 'repeat(2, 1fr)', md: 'repeat(4, 1fr)' } }}>
            <StatTile label="Active Global Model" value={`Round ${currentRound} / ${totalRounds || '—'}`} hint={selected?.name || expId} accent="primary" />
            <StatTile label="Contributors" value={contributors.length} hint="Clients accepted" accent="info" />
            <StatTile label="Privacy Enforcement" value="DP-SGD + DP-FedAvg" hint="Applied on client & server aggregation" accent="success" />
            <StatTile label="Reverts" value={revertHistory.length} hint="Rollback actions recorded" accent="warning" />
          </Box>

          <Panel title="Selected Global Model">
            <Stack spacing={2}>
              {actionState.message && (
                <Alert severity={actionState.state === 'error' ? 'error' : actionState.state === 'success' ? 'success' : 'info'}>
                  {actionState.message}
                </Alert>
              )}

              {isRuntimeUnavailable && (
                <Alert severity="warning">
                  Historical experiment metadata only — the live Python checkpoint runtime is not loaded in memory (e.g., after a container restart). Model download, aggregation, and rollback require an active runtime. You may still delete stale experiments below.
                </Alert>
              )}

              <TextField
                select
                fullWidth
                size="small"
                label="Experiment / Global Model"
                value={expId || ''}
                onChange={(e) => setSelectedId(e.target.value)}
              >
                {experiments.map((exp) => (
                  <MenuItem key={exp.id} value={exp.id}>
                    {exp.name || exp.id} · Round {exp.currentRound ?? 0}/{exp.totalRounds ?? '?'} · {exp.status}
                  </MenuItem>
                ))}
              </TextField>

              <Stack direction="row" spacing={1.5} flexWrap="wrap" useFlexGap>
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
                {confirmDelete ? (
                  <Stack direction="row" spacing={1} sx={{ alignItems: 'center' }}>
                    <Button
                      variant="contained"
                      color="error"
                      startIcon={<DeleteOutlineRoundedIcon />}
                      onClick={handleDeleteExperiment}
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
          >
            {loadingVersions ? (
              <CircularProgress size={24} />
            ) : contributors.length === 0 ? (
              <Typography color="text.secondary">No client updates have been aggregated for this model yet.</Typography>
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
                          <TableCell sx={{ fontWeight: 700 }}>{c.client_id}</TableCell>
                          <TableCell>Round {c.round ?? '—'}</TableCell>
                          <TableCell>{c.uploads_count ?? 1}</TableCell>
                          <TableCell>{c.num_samples ?? '—'}</TableCell>
                          {anyVisibleStats && (
                            <TableCell>
                              {hidden
                                ? '—'
                                : `Loss ${Number(c.loss).toFixed(4)}${c.accuracy != null ? ` · Acc ${(Number(c.accuracy) * 100).toFixed(1)}%` : ''}`}
                            </TableCell>
                          )}
                          <TableCell>
                            <Chip
                              size="small"
                              label={hidden ? 'Hidden (Weights Only)' : 'Shared by Client'}
                              variant="outlined"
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
          >
            <Stack spacing={2}>
              <TextField
                size="small"
                label="Revert Reason (optional, saved to audit log & client feedback)"
                placeholder="e.g., Client feedback flagged degraded precision after Round 2"
                value={revertReason}
                onChange={(e) => setRevertReason(e.target.value)}
                fullWidth
              />
              {versions.length === 0 ? (
                <Typography color="text.secondary">No saved round snapshots found yet.</Typography>
              ) : (
                <Stack spacing={1.25}>
                  {versions.map((ver) => (
                    <Box
                      key={ver.round}
                      sx={{
                        p: 1.75,
                        borderRadius: 2,
                        bgcolor: 'action.hover',
                        border: '1px solid',
                        borderColor: ver.is_current ? 'primary.main' : 'divider',
                        display: 'flex',
                        justifyContent: 'space-between',
                        alignItems: 'center',
                        flexWrap: 'wrap',
                        gap: 1.5,
                      }}
                    >
                      <Box>
                        <Stack direction="row" spacing={1} sx={{ alignItems: 'center' }}>
                          <Typography fontWeight={700}>{ver.label}</Typography>
                          {ver.is_current && <Chip size="small" color="primary" label="Active Global Model" />}
                          <Chip size="small" variant="outlined" label={ver.has_snapshot ? 'Snapshot Ready' : 'No Disk Snapshot'} />
                        </Stack>
                        <Typography variant="caption" color="text.secondary">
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
                  ))}
                </Stack>
              )}

              {revertHistory.length > 0 && (
                <Box sx={{ pt: 1 }}>
                  <Typography variant="subtitle2" fontWeight={700} gutterBottom>
                    Revert Audit History
                  </Typography>
                  <Stack spacing={0.75}>
                    {revertHistory.map((rev, idx) => (
                      <Typography key={`${rev.timestamp}-${idx}`} variant="caption" color="text.secondary">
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
