import { useCallback, useEffect, useMemo, useState } from 'react';
import { useDispatch, useSelector } from 'react-redux';
import {
  Alert,
  Avatar,
  Box,
  Button,
  Chip,
  CircularProgress,
  InputAdornment,
  LinearProgress,
  MenuItem,
  Stack,
  TextField,
  Typography,
} from '@mui/material';
import { alpha } from '@mui/material/styles';
import SecurityIcon from '@mui/icons-material/Security';
import SendRoundedIcon from '@mui/icons-material/SendRounded';
import RefreshRoundedIcon from '@mui/icons-material/RefreshRounded';
import PlayArrowRoundedIcon from '@mui/icons-material/PlayArrowRounded';
import SearchRoundedIcon from '@mui/icons-material/SearchRounded';
import PendingActionsRoundedIcon from '@mui/icons-material/PendingActionsRounded';
import CheckCircleRoundedIcon from '@mui/icons-material/CheckCircleRounded';
import WarningAmberRoundedIcon from '@mui/icons-material/WarningAmberRounded';
import AssignmentRoundedIcon from '@mui/icons-material/AssignmentRounded';
import ScienceRoundedIcon from '@mui/icons-material/ScienceRounded';
import CloseRoundedIcon from '@mui/icons-material/CloseRounded';
import { fetchExperiments, selectAllExperiments } from '../store/slices/experimentsSlice';
import { EmptyState, PageHeader, Panel, StatTile } from '../components/ui';
import apiClient from '../api/client';

const severityColor = (severity) => {
  if (severity === 'HIGH') return 'error';
  if (severity === 'MEDIUM') return 'warning';
  return 'success';
};

const statusPalette = (status) => {
  if (status === 'sent') return { color: 'success', label: 'Approved & Sent' };
  if (status === 'rejected') return { color: 'error', label: 'Declined' };
  return { color: 'warning', label: 'Pending Review' };
};

const AdminMiaReports = () => {
  const dispatch = useDispatch();
  const experiments = useSelector(selectAllExperiments);
  const [selectedId, setSelectedId] = useState('');
  const [miaRequests, setMiaRequests] = useState([]);
  const [adminNotes, setAdminNotes] = useState({});
  const [dispatchState, setDispatchState] = useState({ loadingId: null, message: '', severity: 'info' });
  const [directReport, setDirectReport] = useState(null);
  const [evaluatingDirect, setEvaluatingDirect] = useState(false);
  const [statusFilter, setStatusFilter] = useState('all');
  const [searchQuery, setSearchQuery] = useState('');

  const selected = experiments.find((item) => item.id === selectedId) || experiments[0];
  const expNameById = useMemo(
    () => Object.fromEntries(experiments.map((exp) => [exp.id, exp.name || exp.id])),
    [experiments]
  );
  const isSelectedRuntimeUnavailable = selected?.runtime_available === false;

  const loadMiaRequests = useCallback(async () => {
    try {
      const { data } = await apiClient.get('/mia-reports', { skipErrorToast: true });
      setMiaRequests(data?.requests || []);
    } catch {
      // ignore if unavailable in mock tests
    }
  }, []);

  useEffect(() => {
    dispatch(fetchExperiments({ limit: 100 }));
    loadMiaRequests();
  }, [dispatch, loadMiaRequests]);

  const counts = useMemo(() => {
    const pending = miaRequests.filter((r) => r.status === 'pending').length;
    const sent = miaRequests.filter((r) => r.status === 'sent').length;
    const rejected = miaRequests.filter((r) => r.status === 'rejected').length;
    const highRisk = miaRequests.filter((r) => r.mia_report?.mia?.leakage_severity === 'HIGH').length;
    return { total: miaRequests.length, pending, sent, rejected, highRisk };
  }, [miaRequests]);

  const filteredRequests = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return miaRequests.filter((reqItem) => {
      if (statusFilter !== 'all' && reqItem.status !== statusFilter) return false;
      if (!q) return true;
      const expName = reqItem.experiment_name || reqItem.mia_report?.experiment_name || expNameById[reqItem.experiment_id] || reqItem.experiment_id;
      return (
        String(reqItem.client_username || '').toLowerCase().includes(q) ||
        String(expName || '').toLowerCase().includes(q)
      );
    });
  }, [miaRequests, statusFilter, searchQuery, expNameById]);

  const handleSendMiaReport = async (requestId) => {
    setDispatchState({ loadingId: requestId, message: '', severity: 'info' });
    try {
      const { data } = await apiClient.post(
        `/mia-reports/${requestId}/send`,
        { admin_note: adminNotes[requestId] || '' },
        { timeout: 180000 }
      );
      const miaRate = data?.request?.mia_report?.mia?.mia_success_rate;
      setDispatchState({
        loadingId: null,
        message: `Approved & generated MIA report for ${data?.request?.client_username || 'client'}${
          miaRate != null ? ` (MIA success rate: ${(miaRate * 100).toFixed(1)}%)` : ''
        }. Now reflected in the client's workspace.`,
        severity: 'success',
      });
      await loadMiaRequests();
    } catch (err) {
      setDispatchState({
        loadingId: null,
        message: err.response?.data?.message || 'Failed to evaluate and send MIA report.',
        severity: 'error',
      });
    }
  };

  const handleRejectMiaRequest = async (requestId) => {
    setDispatchState({ loadingId: requestId, message: '', severity: 'info' });
    try {
      await apiClient.post(`/mia-reports/${requestId}/reject`, {
        admin_note: adminNotes[requestId] || 'Declined by administrator',
      });
      setDispatchState({
        loadingId: null,
        message: 'MIA report request declined.',
        severity: 'info',
      });
      await loadMiaRequests();
    } catch (err) {
      setDispatchState({
        loadingId: null,
        message: err.response?.data?.message || 'Failed to decline MIA report request.',
        severity: 'error',
      });
    }
  };

  const handleGenerateDirectMia = async () => {
    if (!selected?.id) return;
    setEvaluatingDirect(true);
    setDispatchState({ loadingId: null, message: '', severity: 'info' });
    try {
      const { data } = await apiClient.post(
        '/mia-reports/evaluate',
        { experiment_id: selected.id },
        { timeout: 180000 }
      );
      setDirectReport(data?.report || null);
      setDispatchState({
        loadingId: null,
        message: `Live empirical MIA evaluation completed for Round ${data?.report?.round ?? 0}.`,
        severity: 'success',
      });
    } catch (err) {
      setDispatchState({
        loadingId: null,
        message: err.response?.data?.message || 'Unable to run MIA evaluation on selected global model.',
        severity: 'error',
      });
    } finally {
      setEvaluatingDirect(false);
    }
  };

  const filterTabs = [
    { key: 'all', label: `All (${counts.total})` },
    { key: 'pending', label: `Pending (${counts.pending})` },
    { key: 'sent', label: `Approved (${counts.sent})` },
    { key: 'rejected', label: `Declined (${counts.rejected})` },
  ];

  return (
    <Box className="sentry-page-enter">
      <PageHeader
        eyebrow="Privacy Auditing"
        title="MIA Report Generation & Approval"
        subtitle="Approve client MIA requests and run live empirical Membership Inference Attack evaluations on global models."
        icon={<SecurityIcon />}
        actions={(
          <Button
            size="small"
            variant="outlined"
            startIcon={<RefreshRoundedIcon />}
            onClick={loadMiaRequests}
          >
            Refresh requests
          </Button>
        )}
      />

      <Stack spacing={3}>
        {/* Overview KPI Strip */}
        <Box sx={{ display: 'grid', gap: 2, gridTemplateColumns: { xs: 'repeat(2, 1fr)', md: 'repeat(4, 1fr)' } }}>
          <StatTile
            label="Total Requests"
            value={counts.total}
            hint="Across all client workspaces"
            icon={<AssignmentRoundedIcon />}
            accent="primary"
          />
          <StatTile
            label="Pending Review"
            value={counts.pending}
            hint={counts.pending > 0 ? 'Awaiting admin evaluation' : 'Queue is clear'}
            icon={<PendingActionsRoundedIcon />}
            accent="warning"
          />
          <StatTile
            label="Approved & Sent"
            value={counts.sent}
            hint="Delivered back to clients"
            icon={<CheckCircleRoundedIcon />}
            accent="success"
          />
          <StatTile
            label="High Leakage"
            value={counts.highRisk}
            hint="Reports flagged HIGH risk"
            icon={<WarningAmberRoundedIcon />}
            accent={counts.highRisk > 0 ? 'error' : 'info'}
          />
        </Box>

        {dispatchState.message && (
          <Alert
            severity={dispatchState.severity}
            onClose={() => setDispatchState((prev) => ({ ...prev, message: '' }))}
          >
            {dispatchState.message}
          </Alert>
        )}

        <Panel
          title="Client MIA Report Requests"
          subtitle="Approving runs an empirical MIA evaluation on the current global model and dispatches the report back to the client."
          icon={<SecurityIcon />}
          action={miaRequests.length > 0 && (
            <TextField
              size="small"
              placeholder="Search client or run…"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              slotProps={{
                input: {
                  startAdornment: (
                    <InputAdornment position="start">
                      <SearchRoundedIcon sx={{ fontSize: 18, color: 'text.secondary' }} />
                    </InputAdornment>
                  ),
                },
              }}
              sx={{ minWidth: { xs: '100%', sm: 240 } }}
            />
          )}
        >
          {miaRequests.length > 0 && (
            <Stack direction="row" spacing={1} useFlexGap sx={{ mb: 2.5, flexWrap: 'wrap' }}>
              {filterTabs.map((tab) => {
                const active = statusFilter === tab.key;
                return (
                  <Chip
                    key={tab.key}
                    label={tab.label}
                    clickable
                    size="small"
                    color={active ? 'primary' : 'default'}
                    variant={active ? 'filled' : 'outlined'}
                    onClick={() => setStatusFilter(tab.key)}
                    sx={{ fontWeight: active ? 700 : 600 }}
                  />
                );
              })}
            </Stack>
          )}

          {filteredRequests.length === 0 ? (
            <EmptyState
              icon={<SecurityIcon fontSize="large" />}
              title={miaRequests.length === 0 ? 'No MIA report requests yet' : 'No matching requests'}
              description={
                miaRequests.length === 0
                  ? 'Client requests for empirical Membership Inference Attack reports will appear here for review.'
                  : 'Try adjusting your status filter or search query.'
              }
              sx={{ py: 4 }}
            />
          ) : (
            <Stack spacing={2}>
              {filteredRequests.map((reqItem) => {
                const mia = reqItem.mia_report?.mia;
                const priv = reqItem.mia_report?.privacy;
                const loading = dispatchState.loadingId === reqItem.request_id;
                const sMeta = statusPalette(reqItem.status);
                const expName = reqItem.experiment_name || reqItem.mia_report?.experiment_name || expNameById[reqItem.experiment_id] || reqItem.experiment_id;
                const ratePct = mia?.mia_success_rate != null ? Number(mia.mia_success_rate) * 100 : null;
                const sev = mia?.leakage_severity;

                return (
                  <Box
                    key={reqItem.request_id}
                    sx={(theme) => {
                      const accent = theme.palette[sMeta.color]?.main || theme.palette.primary.main;
                      const isDark = theme.sentry?.isDark;
                      return {
                        p: { xs: 2, sm: 2.5 },
                        borderRadius: '14px',
                        position: 'relative',
                        overflow: 'hidden',
                        bgcolor: isDark ? alpha('#0f172a', 0.55) : '#ffffff',
                        border: `1px solid ${theme.palette.divider}`,
                        boxShadow: isDark
                          ? 'none'
                          : '0 1px 2px rgba(15,23,42,0.03), 0 8px 20px -16px rgba(15,23,42,0.18)',
                        transition: 'border-color .18s ease, box-shadow .18s ease',
                        '&::before': {
                          content: '""',
                          position: 'absolute',
                          left: 0,
                          top: 0,
                          bottom: 0,
                          width: 4,
                          bgcolor: accent,
                        },
                        '&:hover': {
                          borderColor: alpha(accent, 0.45),
                        },
                      };
                    }}
                  >
                    {/* Header row */}
                    <Stack
                      direction={{ xs: 'column', sm: 'row' }}
                      spacing={1.5}
                      sx={{ justifyContent: 'space-between', alignItems: { sm: 'flex-start' }, mb: 1.75 }}
                    >
                      <Stack direction="row" spacing={1.5} sx={{ alignItems: 'center', minWidth: 0 }}>
                        <Avatar
                          sx={(theme) => ({
                            width: 40,
                            height: 40,
                            fontSize: '0.95rem',
                            fontWeight: 800,
                            bgcolor: alpha(theme.palette[sMeta.color]?.main || theme.palette.primary.main, 0.14),
                            color: theme.palette[sMeta.color]?.dark || theme.palette.primary.main,
                            border: `1px solid ${alpha(theme.palette[sMeta.color]?.main || theme.palette.primary.main, 0.3)}`,
                            flexShrink: 0,
                          })}
                        >
                          {String(reqItem.client_username || 'C').charAt(0).toUpperCase()}
                        </Avatar>
                        <Box sx={{ minWidth: 0 }}>
                          <Stack direction="row" spacing={1} useFlexGap sx={{ alignItems: 'center', flexWrap: 'wrap' }}>
                            <Typography variant="subtitle1" fontWeight={700} noWrap>
                              {reqItem.client_username}
                            </Typography>
                            <Typography variant="body2" color="text.secondary">•</Typography>
                            <Typography variant="subtitle2" color="text.primary" sx={{ fontWeight: 600 }}>
                              {expName}
                            </Typography>
                          </Stack>
                          <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mt: 0.25 }}>
                            Requested {new Date(reqItem.requested_at).toLocaleString()}
                          </Typography>
                        </Box>
                      </Stack>
                      <Chip
                        size="small"
                        color={sMeta.color}
                        label={sMeta.label}
                        sx={{ fontWeight: 700, flexShrink: 0, alignSelf: { xs: 'flex-start', sm: 'center' } }}
                      />
                    </Stack>

                    {/* Client Note Callout */}
                    {reqItem.request_note && (
                      <Box
                        sx={(theme) => ({
                          mb: 1.75,
                          px: 1.5,
                          py: 1,
                          borderRadius: '10px',
                          bgcolor: theme.sentry?.surfaceSubtle || 'action.hover',
                          border: `1px solid ${theme.palette.divider}`,
                        })}
                      >
                        <Typography variant="caption" color="text.secondary" sx={{ fontWeight: 700, display: 'block' }}>
                          CLIENT NOTE
                        </Typography>
                        <Typography variant="body2" sx={{ fontStyle: 'italic' }}>
                          &ldquo;{reqItem.request_note}&rdquo;
                        </Typography>
                      </Box>
                    )}

                    {/* Structured Empirical MIA Metrics Grid */}
                    {reqItem.status === 'sent' && mia && (
                      <Box
                        sx={{
                          display: 'grid',
                          gap: 1.25,
                          gridTemplateColumns: { xs: 'repeat(2, 1fr)', md: 'repeat(5, 1fr)' },
                          mb: 2,
                        }}
                      >
                        <Box sx={(t) => ({ p: 1.25, borderRadius: '10px', bgcolor: t.sentry?.surfaceSubtle || 'action.hover', border: `1px solid ${t.palette.divider}` })}>
                          <Typography variant="caption" color="text.secondary" sx={{ fontWeight: 600, display: 'block' }}>
                            Round Evaluated
                          </Typography>
                          <Typography variant="subtitle1" fontWeight={800} sx={{ fontFamily: (t) => t.sentry?.fontMono }}>
                            #{reqItem.mia_report?.round ?? 0}
                          </Typography>
                        </Box>

                        <Box sx={(t) => ({ p: 1.25, borderRadius: '10px', bgcolor: t.sentry?.surfaceSubtle || 'action.hover', border: `1px solid ${t.palette.divider}` })}>
                          <Typography variant="caption" color="text.secondary" sx={{ fontWeight: 600, display: 'block' }}>
                            MIA Attack Accuracy
                          </Typography>
                          <Typography variant="subtitle1" fontWeight={800} sx={{ fontFamily: (t) => t.sentry?.fontMono }}>
                            {ratePct != null ? `${ratePct.toFixed(1)}%` : '—'}
                          </Typography>
                          {ratePct != null && (
                            <LinearProgress
                              variant="determinate"
                              value={Math.min(100, ratePct)}
                              color={severityColor(sev)}
                              sx={{ height: 5, mt: 0.6 }}
                            />
                          )}
                        </Box>

                        <Box sx={(t) => ({ p: 1.25, borderRadius: '10px', bgcolor: t.sentry?.surfaceSubtle || 'action.hover', border: `1px solid ${t.palette.divider}` })}>
                          <Typography variant="caption" color="text.secondary" sx={{ fontWeight: 600, display: 'block' }}>
                            MIA ROC AUC
                          </Typography>
                          <Typography variant="subtitle1" fontWeight={800} sx={{ fontFamily: (t) => t.sentry?.fontMono }}>
                            {mia.mia_auc != null ? Number(mia.mia_auc).toFixed(3) : '—'}
                          </Typography>
                          <Typography variant="caption" color="text.secondary" sx={{ fontSize: '0.68rem' }}>
                            0.50 = ideal baseline
                          </Typography>
                        </Box>

                        <Box sx={(t) => ({ p: 1.25, borderRadius: '10px', bgcolor: t.sentry?.surfaceSubtle || 'action.hover', border: `1px solid ${t.palette.divider}` })}>
                          <Typography variant="caption" color="text.secondary" sx={{ fontWeight: 600, display: 'block', mb: 0.5 }}>
                            Leakage Risk
                          </Typography>
                          <Chip
                            size="small"
                            color={severityColor(sev)}
                            label={sev || 'LOW'}
                            sx={{ fontWeight: 700 }}
                          />
                        </Box>

                        <Box sx={(t) => ({ p: 1.25, borderRadius: '10px', bgcolor: t.sentry?.surfaceSubtle || 'action.hover', border: `1px solid ${t.palette.divider}` })}>
                          <Typography variant="caption" color="text.secondary" sx={{ fontWeight: 600, display: 'block' }}>
                            Privacy Budget (DP ε)
                          </Typography>
                          <Typography variant="subtitle1" fontWeight={800} sx={{ fontFamily: (t) => t.sentry?.fontMono }}>
                            {priv?.current_epsilon != null ? Number(priv.current_epsilon).toFixed(4) : '—'}
                          </Typography>
                        </Box>
                      </Box>
                    )}

                    {/* Review Note + Non-Clipping Action Controls */}
                    <Stack
                      direction={{ xs: 'column', md: 'row' }}
                      spacing={1.5}
                      sx={{
                        alignItems: { xs: 'stretch', md: 'center' },
                        pt: 1.5,
                        borderTop: '1px dashed',
                        borderColor: 'divider',
                      }}
                    >
                      <TextField
                        size="small"
                        label="Admin review note (optional)"
                        value={adminNotes[reqItem.request_id] ?? reqItem.admin_note ?? ''}
                        onChange={(e) => setAdminNotes((prev) => ({ ...prev, [reqItem.request_id]: e.target.value }))}
                        sx={{ flex: { md: 1 }, minWidth: 0, width: { xs: '100%', md: 'auto' } }}
                      />
                      <Stack
                        direction="row"
                        spacing={1}
                        sx={{ flexShrink: 0, justifyContent: { xs: 'flex-start', md: 'flex-end' }, flexWrap: 'wrap' }}
                      >
                        <Button
                          variant="contained"
                          size="small"
                          startIcon={loading ? <CircularProgress size={15} color="inherit" /> : <SendRoundedIcon />}
                          onClick={() => handleSendMiaReport(reqItem.request_id)}
                          disabled={loading}
                          sx={{ flexShrink: 0, whiteSpace: 'nowrap' }}
                        >
                          {reqItem.status === 'sent' ? 'Re-evaluate & Resend' : 'Approve & Send MIA Report'}
                        </Button>
                        {reqItem.status === 'pending' && (
                          <Button
                            variant="outlined"
                            color="error"
                            size="small"
                            startIcon={<CloseRoundedIcon />}
                            onClick={() => handleRejectMiaRequest(reqItem.request_id)}
                            disabled={loading}
                            sx={{ flexShrink: 0, whiteSpace: 'nowrap' }}
                          >
                            Decline
                          </Button>
                        )}
                      </Stack>
                    </Stack>
                  </Box>
                );
              })}
            </Stack>
          )}
        </Panel>

        <Panel
          title="On-Demand Empirical MIA Evaluation"
          subtitle="Measure Membership Inference Attack leakage directly against any active global model checkpoint."
          icon={<ScienceRoundedIcon />}
        >
          {experiments.length === 0 ? (
            <Typography color="text.secondary">No experiments available yet.</Typography>
          ) : (
            <Stack spacing={2}>
              <Stack direction={{ xs: 'column', sm: 'row' }} spacing={1.5} sx={{ alignItems: { sm: 'center' } }}>
                <TextField
                  select
                  size="small"
                  label="Target Global Model"
                  value={selected?.id || ''}
                  onChange={(e) => {
                    setSelectedId(e.target.value);
                    setDirectReport(null);
                  }}
                  sx={{ flex: { sm: 1 }, minWidth: 0, width: { xs: '100%', sm: 'auto' } }}
                >
                  {experiments.map((exp) => (
                    <MenuItem key={exp.id} value={exp.id}>
                      {exp.name || exp.id} · Round {exp.currentRound ?? 0}
                    </MenuItem>
                  ))}
                </TextField>
                <Button
                  variant="contained"
                  startIcon={evaluatingDirect ? <CircularProgress size={16} color="inherit" /> : <PlayArrowRoundedIcon />}
                  onClick={handleGenerateDirectMia}
                  disabled={!selected?.id || isSelectedRuntimeUnavailable || evaluatingDirect}
                  sx={{ flexShrink: 0, whiteSpace: 'nowrap' }}
                >
                  {evaluatingDirect ? 'Evaluating…' : 'Generate Live MIA Report'}
                </Button>
              </Stack>

              {isSelectedRuntimeUnavailable && (
                <Alert severity="warning">
                  Live Python runtime for this historical experiment is not loaded in memory, so live MIA evaluation cannot run on this checkpoint.
                </Alert>
              )}

              {directReport && (
                <Box sx={{ pt: 1 }}>
                  <Box sx={{ display: 'grid', gap: 2, gridTemplateColumns: { xs: 'repeat(2, 1fr)', md: 'repeat(4, 1fr)' }, mb: 2 }}>
                    <StatTile
                      label="MIA Attack Accuracy"
                      value={directReport.mia?.mia_success_rate != null ? `${(directReport.mia.mia_success_rate * 100).toFixed(1)}%` : '—'}
                      hint="Chance baseline = 50.0%"
                      accent="warning"
                    />
                    <StatTile
                      label="MIA ROC AUC"
                      value={directReport.mia?.mia_auc != null ? Number(directReport.mia.mia_auc).toFixed(3) : '—'}
                      hint="0.50 = indistinguishable"
                      accent="info"
                    />
                    <StatTile
                      label="Leakage Severity"
                      value={directReport.mia?.leakage_severity || '—'}
                      hint={`Advantage: ${directReport.mia?.privacy_leakage != null ? `${(directReport.mia.privacy_leakage * 100).toFixed(1)}%` : '—'}`}
                      accent={directReport.mia?.leakage_severity === 'HIGH' ? 'error' : 'success'}
                    />
                    <StatTile
                      label="DP Accountant"
                      value={directReport.privacy?.current_epsilon != null ? `ε = ${Number(directReport.privacy.current_epsilon).toFixed(4)}` : directReport.privacy?.mechanism || 'dp_fedavg'}
                      hint={`Target ε=${directReport.privacy?.target_epsilon ?? '—'}, δ=${directReport.privacy?.target_delta ?? '—'}`}
                      accent="primary"
                    />
                  </Box>
                  <Typography variant="caption" color="text.secondary" sx={{ fontFamily: (t) => t.sentry?.fontMono }}>
                    Protocol: {directReport.mia?.protocol || 'bounded_threshold_attack'} · Round {directReport.round ?? 0} · Contributors: {(directReport.participating_clients || []).join(', ') || 'none'}
                  </Typography>
                </Box>
              )}
            </Stack>
          )}
        </Panel>
      </Stack>
    </Box>
  );
};

export default AdminMiaReports;
