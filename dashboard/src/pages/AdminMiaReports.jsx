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
  TextField,
  Typography,
} from '@mui/material';
import SecurityIcon from '@mui/icons-material/Security';
import SendRoundedIcon from '@mui/icons-material/SendRounded';
import RefreshRoundedIcon from '@mui/icons-material/RefreshRounded';
import PlayArrowRoundedIcon from '@mui/icons-material/PlayArrowRounded';
import { fetchExperiments, selectAllExperiments } from '../store/slices/experimentsSlice';
import { PageHeader, Panel, StatTile } from '../components/ui';
import apiClient from '../api/client';

const severityColor = (severity) => {
  if (severity === 'HIGH') return 'error';
  if (severity === 'MEDIUM') return 'warning';
  return 'success';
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

  const selected = experiments.find((item) => item.id === selectedId) || experiments[0];
  const expNameById = Object.fromEntries(experiments.map((exp) => [exp.id, exp.name || exp.id]));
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

  return (
    <Box>
      <PageHeader
        title="MIA Report Generation & Approval"
        subtitle="Approve client MIA requests and run live empirical Membership Inference Attack evaluations on global models."
        icon={<SecurityIcon />}
        actions={(
          <Button
            size="small"
            variant="outlined"
            startIcon={<RefreshRoundedIcon />}
            onClick={loadMiaRequests}
            sx={{ whiteSpace: 'nowrap' }}
          >
            Refresh requests
          </Button>
        )}
      />

      <Stack spacing={3}>
        {dispatchState.message && (
          <Alert severity={dispatchState.severity}>{dispatchState.message}</Alert>
        )}

        <Panel
          title="Client MIA Report Requests"
          subtitle="Approving generates an empirical MIA attack report on the current global model and dispatches it back to the requesting client."
        >
          {miaRequests.length === 0 ? (
            <Typography color="text.secondary">
              No client MIA report requests have been submitted yet.
            </Typography>
          ) : (
            <Stack spacing={1.5}>
              {miaRequests.map((reqItem) => {
                const mia = reqItem.mia_report?.mia;
                const priv = reqItem.mia_report?.privacy;
                const loading = dispatchState.loadingId === reqItem.request_id;
                return (
                  <Box
                    key={reqItem.request_id}
                    sx={{ p: 2, borderRadius: 2, bgcolor: 'action.hover', border: '1px solid', borderColor: 'divider' }}
                  >
                    <Stack direction={{ xs: 'column', sm: 'row' }} spacing={1} sx={{ justifyContent: 'space-between', alignItems: { sm: 'center' }, mb: 1 }}>
                      <Box>
                        <Typography fontWeight={700}>
                          Client: {reqItem.client_username} · Experiment: {reqItem.experiment_name || reqItem.mia_report?.experiment_name || expNameById[reqItem.experiment_id] || reqItem.experiment_id}
                        </Typography>
                        <Typography variant="caption" color="text.secondary">
                          Requested {new Date(reqItem.requested_at).toLocaleString()}
                          {reqItem.request_note ? ` · Client note: "${reqItem.request_note}"` : ''}
                        </Typography>
                      </Box>
                      <Chip
                        size="small"
                        label={reqItem.status === 'sent' ? 'APPROVED & SENT' : reqItem.status.toUpperCase()}
                        color={reqItem.status === 'sent' ? 'success' : reqItem.status === 'rejected' ? 'error' : 'warning'}
                      />
                    </Stack>

                    {reqItem.status === 'sent' && mia && (
                      <Stack direction="row" spacing={1} flexWrap="wrap" useFlexGap sx={{ mb: 1.5 }}>
                        <Chip size="small" label={`Round ${reqItem.mia_report?.round ?? 0}`} />
                        <Chip size="small" label={`MIA Attack Accuracy: ${mia.mia_success_rate != null ? `${(mia.mia_success_rate * 100).toFixed(1)}%` : '—'}`} />
                        <Chip size="small" label={`MIA AUC: ${mia.mia_auc != null ? Number(mia.mia_auc).toFixed(3) : '—'}`} />
                        {mia.leakage_severity && (
                          <Chip size="small" color={severityColor(mia.leakage_severity)} label={`Leakage: ${mia.leakage_severity}`} />
                        )}
                        {priv?.current_epsilon != null && (
                          <Chip size="small" variant="outlined" label={`DP ε = ${Number(priv.current_epsilon).toFixed(4)}`} />
                        )}
                      </Stack>
                    )}

                    <Stack direction={{ xs: 'column', md: 'row' }} spacing={1.5} sx={{ alignItems: { md: 'center' } }}>
                      <TextField
                        size="small"
                        label="Admin review note (optional)"
                        value={adminNotes[reqItem.request_id] ?? reqItem.admin_note ?? ''}
                        onChange={(e) => setAdminNotes((prev) => ({ ...prev, [reqItem.request_id]: e.target.value }))}
                        fullWidth
                      />
                      <Button
                        variant="contained"
                        size="small"
                        startIcon={loading ? <CircularProgress size={16} color="inherit" /> : <SendRoundedIcon />}
                        onClick={() => handleSendMiaReport(reqItem.request_id)}
                        disabled={loading}
                        sx={{ whiteSpace: 'nowrap' }}
                      >
                        {reqItem.status === 'sent' ? 'Re-evaluate & Resend' : 'Approve & Send MIA Report'}
                      </Button>
                      {reqItem.status === 'pending' && (
                        <Button
                          variant="outlined"
                          color="error"
                          size="small"
                          onClick={() => handleRejectMiaRequest(reqItem.request_id)}
                          disabled={loading}
                        >
                          Decline
                        </Button>
                      )}
                    </Stack>
                  </Box>
                );
              })}
            </Stack>
          )}
        </Panel>

        <Panel
          title="On-Demand Empirical MIA Evaluation"
          subtitle="Measure Membership Inference Attack leakage directly against any global model checkpoint."
        >
          {experiments.length === 0 ? (
            <Typography color="text.secondary">No experiments available yet.</Typography>
          ) : (
            <Stack spacing={2}>
              <Stack direction={{ xs: 'column', sm: 'row' }} spacing={1.5}>
                <TextField
                  select
                  fullWidth
                  size="small"
                  label="Target Global Model"
                  value={selected?.id || ''}
                  onChange={(e) => {
                    setSelectedId(e.target.value);
                    setDirectReport(null);
                  }}
                >
                  {experiments.map((exp) => (
                    <MenuItem key={exp.id} value={exp.id}>
                      {exp.name || exp.id} · Round {exp.currentRound ?? 0}
                    </MenuItem>
                  ))}
                </TextField>
                <Button
                  variant="outlined"
                  startIcon={evaluatingDirect ? <CircularProgress size={16} /> : <PlayArrowRoundedIcon />}
                  onClick={handleGenerateDirectMia}
                  disabled={!selected?.id || isSelectedRuntimeUnavailable || evaluatingDirect}
                  sx={{ whiteSpace: 'nowrap' }}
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
                  <Typography variant="caption" color="text.secondary">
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
