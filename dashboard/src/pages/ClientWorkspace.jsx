import { useCallback, useEffect, useState } from 'react';
import { useDispatch, useSelector } from 'react-redux';
import { useSearchParams } from 'react-router-dom';
import {
  Alert,
  Box,
  Button,
  Chip,
  CircularProgress,
  Divider,
  FormControlLabel,
  MenuItem,
  Stack,
  Switch,
  TextField,
  Typography,
} from '@mui/material';
import DeviceHubRoundedIcon from '@mui/icons-material/DeviceHubRounded';
import CloudUploadRoundedIcon from '@mui/icons-material/CloudUploadRounded';
import DownloadRoundedIcon from '@mui/icons-material/DownloadRounded';
import ShieldRoundedIcon from '@mui/icons-material/ShieldRounded';
import CheckCircleRoundedIcon from '@mui/icons-material/CheckCircleRounded';
import TerminalRoundedIcon from '@mui/icons-material/TerminalRounded';
import RefreshRoundedIcon from '@mui/icons-material/RefreshRounded';
import SecurityRoundedIcon from '@mui/icons-material/SecurityRounded';
import ContentCopyRoundedIcon from '@mui/icons-material/ContentCopyRounded';
import { fetchFederatedExperiments, selectFederatedExperiments } from '../store/slices/experimentsSlice';
import { selectCurrentUser } from '../store/slices/authSlice';
import apiClient from '../api/client';
import { PageHeader, Panel, StatTile, StatusChip } from '../components/ui';
import { generateSampleTelemetryCsv, triggerCsvDownload } from '../utils/sampleTelemetry';

const severityColor = (severity) => {
  if (severity === 'HIGH') return 'error';
  if (severity === 'MEDIUM') return 'warning';
  return 'success';
};

const ClientWorkspace = () => {
  const dispatch = useDispatch();
  const [searchParams] = useSearchParams();
  const currentUser = useSelector(selectCurrentUser);
  const experiments = useSelector(selectFederatedExperiments);
  const [selectedExpId, setSelectedExpId] = useState(searchParams.get('experiment') || '');

  useEffect(() => {
    const queryExp = searchParams.get('experiment');
    if (queryExp) {
      setSelectedExpId(queryExp);
    }
  }, [searchParams]);

  const targetExpId = selectedExpId || searchParams.get('experiment') || '';
  const activeExperiment = experiments.find((exp) => exp.id === targetExpId) || experiments[0];
  const expId = activeExperiment?.id;

  const [federatedStatus, setFederatedStatus] = useState(null);

  // Upload state
  const [selectedFile, setSelectedFile] = useState(null);
  const [clientId, setClientId] = useState(currentUser?.username || 'client_remote_1');
  const [numSamples, setNumSamples] = useState(250);
  const [shareStats, setShareStats] = useState(false);
  const [uploadStatus, setUploadStatus] = useState({ state: 'idle', message: '', details: null });

  // Download state
  const [downloadStatus, setDownloadStatus] = useState({ state: 'idle', message: '' });
  const [scriptStatus, setScriptStatus] = useState({ state: 'idle', message: '' });

  // MIA Report Request state
  const [miaNote, setMiaNote] = useState('');
  const [miaRequests, setMiaRequests] = useState([]);
  const [miaReqState, setMiaReqState] = useState({ status: 'idle', message: '' });
  const [copiedCmd, setCopiedCmd] = useState('');

  useEffect(() => {
    if (currentUser?.username) {
      setClientId(currentUser.username);
    }
  }, [currentUser?.username]);

  useEffect(() => {
    setFederatedStatus(null);
    setDownloadStatus({ state: 'idle', message: '' });
    setScriptStatus({ state: 'idle', message: '' });
    setUploadStatus({ state: 'idle', message: '', details: null });
    setMiaReqState({ status: 'idle', message: '' });
    setSelectedFile(null);
    setCopiedCmd('');
  }, [expId]);

  const loadWorkspaceData = useCallback(async () => {
    dispatch(fetchFederatedExperiments());
    if (expId) {
      try {
        const { data } = await apiClient.get(`/experiments/${expId}/federated-status`, { skipErrorToast: true });
        setFederatedStatus(data);
      } catch {
        setFederatedStatus(null);
      }
    }
    try {
      const { data } = await apiClient.get('/mia-reports', { skipErrorToast: true });
      setMiaRequests(data?.requests || []);
    } catch {
      // ignore on mount if endpoint unavailable
    }
  }, [dispatch, expId]);

  useEffect(() => {
    loadWorkspaceData();
  }, [loadWorkspaceData]);

  const trainingEntries = federatedStatus?.training || [];
  const ownClientId = currentUser?.username || clientId;
  const mySubmissions = trainingEntries.flatMap((entry) => {
    const roundNum = entry?.round ?? entry?.round_number;
    const rows = Array.isArray(entry?.data) ? entry.data : [entry];
    return rows.flatMap((rec) =>
      (rec?.client_metrics || [])
        .filter((c) => c?.client_id === ownClientId)
        .map((c) => ({ ...c, round: c.round ?? rec?.round ?? roundNum }))
    );
  });

  const currentRound = federatedStatus?.current_round ?? activeExperiment?.currentRound ?? 0;
  const totalRounds = federatedStatus?.total_rounds ?? activeExperiment?.totalRounds ?? 3;

  const handleDownload = async () => {
    if (!expId) return;
    setDownloadStatus({ state: 'loading', message: '' });
    try {
      const response = await apiClient.get(`/experiments/${expId}/model`, {
        responseType: 'blob',
        timeout: 180000,
      });
      const url = URL.createObjectURL(response.data);
      const link = document.createElement('a');
      link.href = url;
      link.download = `${expId}-round-${currentRound}-global-model.pt`;
      link.click();
      URL.revokeObjectURL(url);
      setDownloadStatus({
        state: 'success',
        message: `Global model (Round ${currentRound}) downloaded successfully.`,
      });
    } catch (err) {
      setDownloadStatus({
        state: 'error',
        message: err.response?.data?.message || 'Global model is still initializing or not yet ready.',
      });
    }
  };

  const handleDownloadClientScript = async () => {
    if (!expId) return;
    setScriptStatus({ state: 'loading', message: '' });
    try {
      const response = await apiClient.get(`/experiments/${expId}/client-script`, {
        responseType: 'blob',
        timeout: 30000,
      });
      const url = URL.createObjectURL(response.data);
      const link = document.createElement('a');
      link.href = url;
      const filename = `sentryfl_client_${String(expId).slice(0, 8)}.py`;
      link.download = filename;
      link.click();
      URL.revokeObjectURL(url);
      setScriptStatus({
        state: 'success',
        message: `Downloaded ${filename}. Run 4-5 DP-SGD epochs per round across ${totalRounds || 3} rounds in your terminal.`,
      });
    } catch (err) {
      setScriptStatus({
        state: 'error',
        message: err.response?.data?.message || 'Unable to download client script.',
      });
    }
  };

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      setSelectedFile(e.target.files[0]);
      setUploadStatus({ state: 'idle', message: '', details: null });
    }
    e.target.value = '';
  };

  const originUrl = typeof window !== 'undefined' ? window.location.origin : 'http://localhost';
  const shortExpId = expId ? String(expId).slice(0, 8) : '<EXP>';
  const effectiveUser = currentUser?.username || 'client1';
  const baseCli = `python sentryfl_client_${shortExpId}.py --mode finetune --server ${originUrl} --username ${effectiveUser} --password <PASSWORD> --experiment ${expId || '<EXP_ID>'} --data private_telemetry.csv --epochs 5`;
  const cliCommands = [
    {
      key: 'no_stats',
      label: '# 1. Auto-upload weights only (stats hidden from dashboards — maximum privacy):',
      cmd: `${baseCli} --no-stats`,
    },
    {
      key: 'share_stats',
      label: '# 2. Auto-upload weights + share local training loss/accuracy metrics:',
      cmd: `${baseCli} --share-stats`,
    },
    {
      key: 'no_upload',
      label: '# 3. Train offline & export .pt update file for manual Step 2 upload:',
      cmd: `${baseCli} --no-upload`,
    },
  ];

  const handleCopyCmd = async (key, cmd) => {
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(cmd);
      }
      setCopiedCmd(key);
      setTimeout(() => setCopiedCmd((prev) => (prev === key ? '' : prev)), 2000);
    } catch {
      setCopiedCmd('');
    }
  };

  const handleDownloadSampleCsv = () => {
    const csvText = generateSampleTelemetryCsv(150);
    triggerCsvDownload('private_telemetry.csv', csvText);
    setScriptStatus({
      state: 'success',
      message: 'Downloaded 150-row private_telemetry.csv (baseline + burst anomaly segment) ready for terminal training.',
    });
  };

  const handleUpload = async () => {
    if (!expId || !selectedFile) return;

    if (selectedFile.size > 80 * 1024 * 1024) {
      setUploadStatus({
        state: 'error',
        message: `Selected file (${(selectedFile.size / (1024 * 1024)).toFixed(1)} MB) is too large. Select your small local update file (e.g. client1-update.pt), not the 500 MB global-model.pt.`,
        details: null,
      });
      return;
    }

    setUploadStatus({ state: 'loading', message: 'Uploading DP-SGD weight update & aggregating on server...', details: null });

    try {
      const effectiveClientId = clientId.trim() || currentUser?.username || 'client_remote';
      const formData = new FormData();
      formData.append('client_id', effectiveClientId);
      formData.append('num_samples', String(Math.max(1, parseInt(numSamples, 10) || 100)));
      formData.append('auto_aggregate', 'true');
      formData.append('share_metrics', shareStats ? 'true' : 'false');
      formData.append(
        'metrics_json',
        JSON.stringify({
          client_id: effectiveClientId,
          share_metrics: shareStats,
          stats_hidden: !shareStats,
        })
      );
      formData.append('file', selectedFile);

      const res = await apiClient.post(`/experiments/${expId}/model/upload`, formData, {
        headers: {
          'X-Client-Id': effectiveClientId,
          'X-Share-Metrics': shareStats ? 'true' : 'false',
        },
        timeout: 300000,
      });

      setUploadStatus({
        state: 'success',
        message: `Update accepted! Global model updated to Round ${res.data?.round ?? 'next'} (${shareStats ? 'stats shared' : 'weights only — stats hidden'}).`,
        details: res.data,
      });

      await loadWorkspaceData();
      setSelectedFile(null);
    } catch (err) {
      setUploadStatus({
        state: 'error',
        message: err.response?.data?.message || err.response?.data?.detail || err.message || 'Failed to upload model update.',
        details: null,
      });
    }
  };

  const handleRequestMia = async () => {
    if (!expId) return;
    setMiaReqState({ status: 'loading', message: '' });
    try {
      await apiClient.post('/mia-reports/request', {
        experiment_id: expId,
        note: miaNote.trim(),
      });
      setMiaNote('');
      setMiaReqState({
        status: 'success',
        message: 'MIA report request sent to administrator. Approved reports appear below.',
      });
      await loadWorkspaceData();
    } catch (err) {
      setMiaReqState({
        status: 'error',
        message: err.response?.data?.message || 'Unable to submit MIA report request.',
      });
    }
  };

  const handleDownloadMiaReport = async (requestId) => {
    try {
      const response = await apiClient.get(`/mia-reports/${requestId}/download`, { responseType: 'blob' });
      const url = URL.createObjectURL(response.data);
      const link = document.createElement('a');
      link.href = url;
      link.download = `mia-report-${requestId}.json`;
      link.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setMiaReqState({
        status: 'error',
        message: err.response?.data?.message || 'Unable to download MIA report.',
      });
    }
  };

  const anyVisibleStats = mySubmissions.some((c) => !c.stats_hidden && (c.loss != null || c.accuracy != null));
  const expNameById = Object.fromEntries(experiments.map((exp) => [exp.id, exp.name || exp.id]));
  const isRuntimeUnavailable = activeExperiment?.runtime_available === false;

  return (
    <Box>
      <PageHeader
        title="Old Experiments & Federated Rounds"
        subtitle="Select an experiment, run local DP-SGD epochs in your terminal, upload weight updates, and request MIA reports from the admin."
        icon={<DeviceHubRoundedIcon />}
        actions={(
          <Stack direction="row" spacing={1} sx={{ alignItems: 'center' }}>
            <Button size="small" variant="outlined" startIcon={<RefreshRoundedIcon />} onClick={loadWorkspaceData}>
              Refresh
            </Button>
            {activeExperiment && <StatusChip status={federatedStatus?.status || activeExperiment.status} />}
          </Stack>
        )}
      />

      <Box sx={{ display: 'grid', gap: 2, gridTemplateColumns: { xs: 'repeat(2, 1fr)', md: 'repeat(4, 1fr)' }, mb: 3 }}>
        <StatTile label="Boundary" value="LOCAL ONLY" hint="Zero raw records transmitted" accent="success" />
        <StatTile label="Current Global Model" value={activeExperiment ? `Round ${currentRound} / ${totalRounds}` : '—'} hint="Shared checkpoint" accent="primary" />
        <StatTile label="Local Protection" value="DP-SGD" hint="Clip + Gaussian noise on client & server" accent="info" />
        <StatTile label="Metric Telemetry" value="OPT-IN" hint="Hidden from dashboards unless shared" accent="warning" />
      </Box>

      <Alert severity="info" icon={<ShieldRoundedIcon />} sx={{ mb: 3 }}>
        <strong>Client Privacy Guarantee:</strong> Local training runs strictly on your terminal. If you keep stats hidden, <strong>neither client nor admin dashboards display training loss or accuracy</strong> — only weight deltas are aggregated with DP-FedAvg.
      </Alert>

      <Stack spacing={3}>
        {experiments.length > 0 ? (
          <Panel title="Select Experiment">
            <TextField
              select
              fullWidth
              size="small"
              label="Experiment"
              value={expId || ''}
              onChange={(e) => setSelectedExpId(e.target.value)}
            >
              {experiments.map((exp) => (
                <MenuItem key={exp.id} value={exp.id}>
                  {exp.name || exp.id} · {exp.status} · Round {exp.currentRound ?? 0}/{exp.totalRounds ?? 3}
                </MenuItem>
              ))}
            </TextField>
            {isRuntimeUnavailable && (
              <Alert severity="warning" sx={{ mt: 2 }}>
                Live Python training runtime for this historical experiment is not currently loaded (e.g., after a container restart). Saved metadata remains visible; create a new experiment or select an active run to download or aggregate live weights.
              </Alert>
            )}
          </Panel>
        ) : (
          <Alert severity="info">
            No experiments started yet. Open <strong>New Experiment</strong> in the sidebar to start one.
          </Alert>
        )}

        {/* 1. Global Model & Script Download */}
        <Panel
          title="1. Download Global Model & Terminal Finetuning Script"
          subtitle="Run 4-5 DP-SGD epochs locally across 3 rounds via terminal, choosing whether to show or hide training stats."
        >
          <Stack spacing={2}>
            {downloadStatus.message && (
              <Alert severity={downloadStatus.state === 'error' ? 'error' : 'success'}>
                {downloadStatus.message}
              </Alert>
            )}
            {scriptStatus.message && (
              <Alert severity={scriptStatus.state === 'error' ? 'error' : 'success'}>
                {scriptStatus.message}
              </Alert>
            )}

            <Stack direction="row" spacing={1.5} useFlexGap sx={{ flexWrap: 'wrap' }}>
              <Button
                variant="contained"
                startIcon={<DownloadRoundedIcon />}
                onClick={handleDownload}
                disabled={!activeExperiment || isRuntimeUnavailable || downloadStatus.state === 'loading'}
              >
                {downloadStatus.state === 'loading' ? 'Preparing Download…' : `Download Global Model (Round ${currentRound})`}
              </Button>
              <Button
                variant="outlined"
                startIcon={<TerminalRoundedIcon />}
                onClick={handleDownloadClientScript}
                disabled={!activeExperiment || isRuntimeUnavailable || scriptStatus.state === 'loading'}
              >
                {scriptStatus.state === 'loading' ? 'Generating…' : 'Download Finetuning Script (.py)'}
              </Button>
              <Button
                variant="outlined"
                color="secondary"
                startIcon={<DownloadRoundedIcon />}
                onClick={handleDownloadSampleCsv}
              >
                Download Sample Telemetry (.csv)
              </Button>
            </Stack>

            <Box
              sx={{
                p: 2,
                bgcolor: 'grey.900',
                color: 'grey.100',
                borderRadius: 1.5,
                fontFamily: 'monospace',
                fontSize: '0.82rem',
                lineHeight: 1.6,
              }}
            >
              <Stack spacing={1.75}>
                {cliCommands.map((item) => (
                  <Box key={item.key}>
                    <Stack direction="row" spacing={1} sx={{ justifyContent: 'space-between', alignItems: 'center', mb: 0.5 }}>
                      <Typography component="div" variant="caption" sx={{ color: 'grey.400', fontFamily: 'monospace' }}>
                        {item.label}
                      </Typography>
                      <Button
                        size="small"
                        variant="outlined"
                        startIcon={<ContentCopyRoundedIcon />}
                        onClick={() => handleCopyCmd(item.key, item.cmd)}
                        sx={{ color: '#93c5fd', borderColor: 'rgba(147,197,253,0.4)', py: 0.2, px: 1, minWidth: 0, textTransform: 'none', flexShrink: 0 }}
                      >
                        {copiedCmd === item.key ? 'Copied!' : 'Copy'}
                      </Button>
                    </Stack>
                    <Box sx={{ color: '#4ade80', overflowX: 'auto', whiteSpace: 'pre-wrap', wordBreak: 'break-all' }}>
                      {item.cmd}
                    </Box>
                  </Box>
                ))}
              </Stack>
            </Box>
          </Stack>
        </Panel>

        {/* 2. Upload Model Update Button */}
        <Panel
          title="2. Upload Weight Update (.pt)"
          subtitle="Upload your locally saved client update file (e.g., client1-update.pt) to trigger DP-FedAvg aggregation on the admin backend."
        >
          <Stack spacing={2}>
            {uploadStatus.message && (
              <Alert
                severity={uploadStatus.state === 'error' ? 'error' : uploadStatus.state === 'success' ? 'success' : 'info'}
              >
                {uploadStatus.message}
              </Alert>
            )}

            <Stack direction={{ xs: 'column', sm: 'row' }} spacing={2}>
              <TextField
                label="Client ID"
                value={clientId}
                onChange={(e) => setClientId(e.target.value)}
                size="small"
                sx={{ flex: 1 }}
              />
              <TextField
                label="Local Sample Count (n_k)"
                type="number"
                value={numSamples}
                onChange={(e) => setNumSamples(e.target.value)}
                size="small"
                sx={{ flex: 1 }}
              />
            </Stack>

            <FormControlLabel
              control={<Switch checked={shareStats} onChange={(e) => setShareStats(e.target.checked)} />}
              label="Share local loss/accuracy stats with Admin dashboard (turn OFF to upload weights only)"
            />

            <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1.5 }}>
              <input
                id="model-file-input"
                type="file"
                accept=".pt,.bin,.pth"
                style={{ display: 'none' }}
                onChange={handleFileChange}
              />
              <Box sx={{ display: 'flex', gap: 2, alignItems: 'center' }}>
                <label htmlFor="model-file-input">
                  <Button variant="outlined" component="span" startIcon={<CloudUploadRoundedIcon />}>
                    Select Update File (.pt)
                  </Button>
                </label>
                <Typography variant="body2" color={selectedFile ? 'text.primary' : 'text.secondary'}>
                  {selectedFile ? `${selectedFile.name} (${(selectedFile.size / 1024).toFixed(1)} KiB)` : 'No file chosen'}
                </Typography>
              </Box>

              <Button
                variant="contained"
                color="primary"
                onClick={handleUpload}
                disabled={!selectedFile || !expId || isRuntimeUnavailable || uploadStatus.state === 'loading'}
                sx={{ alignSelf: 'flex-start', mt: 1 }}
                startIcon={uploadStatus.state === 'loading' ? <CircularProgress size={18} color="inherit" /> : <CheckCircleRoundedIcon />}
              >
                {uploadStatus.state === 'loading' ? 'Aggregating Weights…' : 'Upload & Aggregate into Global Model'}
              </Button>
            </Box>
          </Stack>
        </Panel>

        {/* 3. MIA Reports */}
        <Panel
          title="3. Request & View MIA Privacy Reports"
          subtitle="Request an empirical Membership Inference Attack report; once approved by Admin, results reflect here automatically."
        >
          <Stack spacing={2}>
            {miaReqState.message && (
              <Alert severity={miaReqState.status === 'error' ? 'error' : 'success'}>
                {miaReqState.message}
              </Alert>
            )}

            <Stack direction={{ xs: 'column', sm: 'row' }} spacing={1.5} useFlexGap flexWrap="wrap" sx={{ alignItems: { sm: 'center' } }}>
              <TextField
                label="Request Note (Optional)"
                placeholder="e.g., Requesting MIA evaluation after Round upload"
                value={miaNote}
                onChange={(e) => setMiaNote(e.target.value)}
                size="small"
                sx={{ flex: '1 1 260px', minWidth: 0 }}
              />
              <Button
                variant="outlined"
                color="secondary"
                startIcon={miaReqState.status === 'loading' ? <CircularProgress size={16} /> : <SecurityRoundedIcon />}
                onClick={handleRequestMia}
                disabled={!expId || miaReqState.status === 'loading'}
                sx={{ whiteSpace: 'nowrap', flexShrink: 0 }}
              >
                Request MIA Report from Admin
              </Button>
            </Stack>

            <Divider />

            <Typography variant="subtitle2" fontWeight={700}>
              My MIA Report Requests &amp; Approved Reports
            </Typography>
            {miaRequests.length === 0 ? (
              <Typography variant="body2" color="text.secondary">
                No MIA report requests submitted yet.
              </Typography>
            ) : (
              <Stack spacing={1.5}>
                {miaRequests.map((reqItem) => {
                  const mia = reqItem.mia_report?.mia;
                  const priv = reqItem.mia_report?.privacy;
                  return (
                    <Box
                      key={reqItem.request_id}
                      sx={{ p: 2, borderRadius: 2, bgcolor: 'action.hover', border: '1px solid', borderColor: 'divider' }}
                    >
                      <Stack direction={{ xs: 'column', sm: 'row' }} spacing={1} sx={{ justifyContent: 'space-between', alignItems: { sm: 'center' } }}>
                        <Box>
                          <Typography fontWeight={700}>
                            Experiment: {reqItem.experiment_name || reqItem.mia_report?.experiment_name || expNameById[reqItem.experiment_id] || reqItem.experiment_id}
                          </Typography>
                          <Typography variant="caption" color="text.secondary">
                            Requested {new Date(reqItem.requested_at).toLocaleString()}
                            {reqItem.request_note ? ` · Note: "${reqItem.request_note}"` : ''}
                          </Typography>
                        </Box>
                        <Chip
                          size="small"
                          label={reqItem.status === 'sent' ? 'Approved & Sent by Admin' : reqItem.status === 'rejected' ? 'Declined' : 'Pending Admin Approval'}
                          color={reqItem.status === 'sent' ? 'success' : reqItem.status === 'rejected' ? 'error' : 'warning'}
                        />
                      </Stack>

                      {reqItem.status === 'sent' && reqItem.mia_report && (
                        <Box sx={{ mt: 1.5, pt: 1.5, borderTop: '1px dashed', borderColor: 'divider' }}>
                          <Stack direction="row" spacing={1} flexWrap="wrap" useFlexGap sx={{ mb: 1 }}>
                            <Chip size="small" label={`Round ${reqItem.mia_report.round ?? 0}`} />
                            <Chip
                              size="small"
                              label={`MIA Success Rate: ${mia?.mia_success_rate != null ? `${(mia.mia_success_rate * 100).toFixed(1)}%` : '—'}`}
                            />
                            <Chip
                              size="small"
                              label={`MIA AUC: ${mia?.mia_auc != null ? Number(mia.mia_auc).toFixed(3) : '—'}`}
                            />
                            {mia?.leakage_severity && (
                              <Chip size="small" color={severityColor(mia.leakage_severity)} label={`Leakage: ${mia.leakage_severity}`} />
                            )}
                            {priv?.current_epsilon != null && (
                              <Chip size="small" label={`ε = ${Number(priv.current_epsilon).toFixed(3)}`} />
                            )}
                          </Stack>
                          {reqItem.admin_note && (
                            <Typography variant="caption" display="block" color="text.secondary" sx={{ mt: 0.75, mb: 1.5 }}>
                              Admin ({reqItem.admin_username || 'admin'}): {reqItem.admin_note}
                            </Typography>
                          )}
                          <Button
                            size="small"
                            variant="contained"
                            startIcon={<DownloadRoundedIcon />}
                            onClick={() => handleDownloadMiaReport(reqItem.request_id)}
                          >
                            Download MIA Report (JSON)
                          </Button>
                        </Box>
                      )}

                      {reqItem.status === 'rejected' && reqItem.admin_note && (
                        <Typography variant="caption" display="block" color="error.main" sx={{ mt: 1 }}>
                          Admin response: {reqItem.admin_note}
                        </Typography>
                      )}
                    </Box>
                  );
                })}
              </Stack>
            )}
          </Stack>
        </Panel>

        {/* 4. My Submitted Updates (respecting no-show stats) */}
        <Panel title="My Submitted Updates" subtitle="Updates you contributed to this global model.">
          {mySubmissions.length === 0 ? (
            <Typography color="text.secondary">
              No updates submitted by {ownClientId} yet.
            </Typography>
          ) : (
            <Stack spacing={1}>
              {mySubmissions.map((client, idx) => {
                const isHidden = Boolean(client.stats_hidden) || client.loss == null;
                return (
                  <Box
                    key={`${client.client_id}-${client.round ?? idx}-${idx}`}
                    sx={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      gap: 2,
                      alignItems: 'center',
                      p: 1.5,
                      borderRadius: 2,
                      bgcolor: 'action.hover',
                    }}
                  >
                    <Box>
                      <Typography fontWeight={700}>{client.client_id} · Round {client.round ?? '—'}</Typography>
                      <Typography variant="caption" color="text.secondary">
                        {client.num_samples} local samples
                        {anyVisibleStats && !isHidden && client.loss != null ? ` · loss ${Number(client.loss).toFixed(4)}` : ' · weights only (stats hidden)'}
                      </Typography>
                    </Box>
                    <Chip size="small" label={client.status || 'accepted'} color={client.status === 'accepted' ? 'success' : 'primary'} />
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

export default ClientWorkspace;
