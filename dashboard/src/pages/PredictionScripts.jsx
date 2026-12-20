import { useEffect, useState } from 'react';
import { useDispatch, useSelector } from 'react-redux';
import {
  Alert,
  Box,
  Button,
  Chip,
  CircularProgress,
  LinearProgress,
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
import DownloadRoundedIcon from '@mui/icons-material/DownloadRounded';
import TerminalRoundedIcon from '@mui/icons-material/TerminalRounded';
import ShieldRoundedIcon from '@mui/icons-material/ShieldRounded';
import RefreshRoundedIcon from '@mui/icons-material/RefreshRounded';
import ContentCopyRoundedIcon from '@mui/icons-material/ContentCopyRounded';
import PlayArrowRoundedIcon from '@mui/icons-material/PlayArrowRounded';
import UploadFileRoundedIcon from '@mui/icons-material/UploadFileRounded';
import ScienceRoundedIcon from '@mui/icons-material/ScienceRounded';
import WarningAmberRoundedIcon from '@mui/icons-material/WarningAmberRounded';
import AnalyticsRoundedIcon from '@mui/icons-material/AnalyticsRounded';
import SpeedRoundedIcon from '@mui/icons-material/SpeedRounded';
import { fetchGlobalModels, selectGlobalModels } from '../store/slices/experimentsSlice';
import { selectCurrentUser } from '../store/slices/authSlice';
import apiClient from '../api/client';
import { EmptyState, PageHeader, Panel, StatTile, StatusChip } from '../components/ui';
import { generateSampleTelemetryCsv } from '../utils/sampleTelemetry';

function triggerBlobDownload(blobData, filename) {
  const url = URL.createObjectURL(blobData);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}

const PredictionScripts = () => {
  const dispatch = useDispatch();
  const currentUser = useSelector(selectCurrentUser);
  const experiments = useSelector(selectGlobalModels);
  const [scriptStatus, setScriptStatus] = useState({ state: 'idle', message: '' });
  const [downloadingModel, setDownloadingModel] = useState(false);
  const [copiedCmd, setCopiedCmd] = useState('');
  const [predictCsv, setPredictCsv] = useState('');
  const [predictState, setPredictState] = useState({ status: 'idle', message: '', result: null });

  useEffect(() => {
    dispatch(fetchGlobalModels());
  }, [dispatch]);

  const activeExperiment = experiments[0];
  const expId = activeExperiment?.id;
  const currentRound = activeExperiment?.currentRound ?? 0;
  const isRuntimeUnavailable = activeExperiment?.runtime_available === false;

  useEffect(() => {
    setScriptStatus({ state: 'idle', message: '' });
    setPredictState({ status: 'idle', message: '', result: null });
    setCopiedCmd('');
  }, [expId]);

  const handleDownloadPredictionScript = async () => {
    if (!expId) return;
    setScriptStatus({ state: 'loading', message: '' });
    try {
      const response = await apiClient.get(`/experiments/${expId}/client-script?mode=predict`, {
        responseType: 'blob',
        timeout: 30000,
      });
      const filename = `sentryfl_predict_${String(expId).slice(0, 8)}.py`;
      triggerBlobDownload(response.data, filename);
      setScriptStatus({
        state: 'success',
        message: `Downloaded ${filename}. Run it locally to score your private dataset and export CSV/JSON anomaly predictions.`,
      });
    } catch (err) {
      setScriptStatus({
        state: 'error',
        message: err.response?.data?.message || 'Unable to download prediction script.',
      });
    }
  };

  const handleDownloadGlobalModel = async () => {
    if (!expId) return;
    setDownloadingModel(true);
    try {
      const response = await apiClient.get(`/experiments/${expId}/model`, {
        responseType: 'blob',
        timeout: 180000,
      });
      const filename = `${String(expId).slice(0, 8)}-global-model.pt`;
      triggerBlobDownload(response.data, filename);
      setScriptStatus({
        state: 'success',
        message: `Downloaded ${filename} (Round ${currentRound}). Pass it via --model ${filename} for offline local predictions.`,
      });
    } catch (err) {
      setScriptStatus({
        state: 'error',
        message: err.response?.data?.message || 'Unable to download global model checkpoint.',
      });
    } finally {
      setDownloadingModel(false);
    }
  };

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

  const handleLoadSampleIntoTester = () => {
    setPredictCsv(generateSampleTelemetryCsv(150));
    setPredictState({
      status: 'idle',
      message: 'Loaded 150-row sample telemetry CSV (baseline + rows 101-125 anomaly burst).',
      result: null,
    });
  };

  const handleCsvFileSelect = async (event) => {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) return;
    try {
      const text = await file.text();
      setPredictCsv(text);
      setPredictState({
        status: 'idle',
        message: `Loaded ${file.name} (${text.split(/\r?\n/).filter(Boolean).length} non-empty lines).`,
        result: null,
      });
    } catch {
      setPredictState({
        status: 'error',
        message: 'Unable to read selected CSV file.',
        result: null,
      });
    }
  };

  const handleRunBrowserPredict = async () => {
    if (!expId || !predictCsv.trim()) return;
    setPredictState({ status: 'loading', message: '', result: null });
    try {
      const { data } = await apiClient.post(
        `/experiments/${expId}/predict`,
        { csv_text: predictCsv },
        { timeout: 120000 }
      );
      setPredictState({
        status: 'success',
        message: `Scored ${data.total_windows ?? 0} windows: ${data.anomalies_detected ?? 0} anomalies detected.`,
        result: data,
      });
    } catch (err) {
      setPredictState({
        status: 'error',
        message: err.response?.data?.message || err.response?.data?.detail || 'Prediction request failed.',
        result: null,
      });
    }
  };

  const shortId = expId ? String(expId).slice(0, 8) : '<EXP>';
  const originUrl = typeof window !== 'undefined' ? window.location.origin : 'http://localhost';
  const isLocalHttps =
    typeof window !== 'undefined' &&
    window.location.protocol === 'https:' &&
    ['localhost', '127.0.0.1', '::1'].includes(window.location.hostname);
  const tlsFlag = isLocalHttps ? ' --insecure' : '';
  const effectiveUser = currentUser?.username || 'client1';
  const onlinePredictCmd = `python sentryfl_predict_${shortId}.py --mode predict --server ${originUrl}${tlsFlag} --username ${effectiveUser} --password <PASSWORD> --experiment ${expId || '<EXP_ID>'} --data private_telemetry.csv`;
  const offlinePredictCmd = `python sentryfl_predict_${shortId}.py --mode predict --model ${shortId}-global-model.pt --data private_telemetry.csv --out-csv predictions.csv`;
  const result = predictState.result;
  const maxScore = result?.anomaly_scores_summary?.max || 1;

  return (
    <Box className="sentry-page-enter">
      <PageHeader
        eyebrow="Inference Tools"
        title="Scripts for Predictions"
        subtitle="Download standalone Python prediction scripts or run a quick in-browser test against the selected global model."
        icon={<TerminalRoundedIcon />}
        actions={(
          <Button size="small" variant="outlined" startIcon={<RefreshRoundedIcon />} onClick={() => dispatch(fetchGlobalModels())}>
            Refresh models
          </Button>
        )}
      />

      <Stack spacing={3}>
        <Alert severity="info" icon={<ShieldRoundedIcon />}>
          CLI prediction runs <strong>100% locally</strong> on your machine with zero data upload. All clients run inference against SentryFL&apos;s single <strong>Active Global Model</strong>; if the administrator reverts a round after client feedback, predictions automatically use the reverted checkpoint.
        </Alert>

        <Panel title="1. Active Global Model" icon={<ScienceRoundedIcon />}>
          {!activeExperiment ? (
            <EmptyState
              icon={<TerminalRoundedIcon fontSize="large" />}
              title="No active global model yet"
              description="No Active Global Model is available yet. Wait for the administrator or initial experiment to publish at least one federated round."
              sx={{ py: 3 }}
            />
          ) : (
            <Stack spacing={1.75}>
              <Stack direction={{ xs: 'column', sm: 'row' }} spacing={1.5} sx={{ justifyContent: 'space-between', alignItems: { sm: 'center' } }}>
                <Box>
                  <Typography variant="h6" fontWeight={800}>
                    {activeExperiment.name || activeExperiment.id}
                  </Typography>
                  <Typography variant="body2" color="text.secondary">
                    Dataset: <strong>{activeExperiment.config?.dataset || 'SMD'}</strong> · Architecture:{' '}
                    <strong>{activeExperiment.config?.model_type || 'patch_plm'}</strong> · Checkpoint:{' '}
                    <strong>Round {currentRound}</strong>
                  </Typography>
                </Box>
                <Stack direction="row" spacing={1} useFlexGap sx={{ flexWrap: 'wrap', alignItems: 'center' }}>
                  <Chip size="small" color="success" label="Active Global Model" />
                  <StatusChip status={activeExperiment.status} />
                  {activeExperiment.stats_summary?.stats_shared && activeExperiment.stats_summary?.latest_accuracy != null && (
                    <Chip
                      size="small"
                      variant="outlined"
                      color="primary"
                      label={`Val Acc ${(
                        Number(activeExperiment.stats_summary.latest_accuracy) <= 1
                          ? Number(activeExperiment.stats_summary.latest_accuracy) * 100
                          : Number(activeExperiment.stats_summary.latest_accuracy)
                      ).toFixed(1)}%`}
                    />
                  )}
                </Stack>
              </Stack>
              {isRuntimeUnavailable && (
                <Alert severity="warning">
                  Live Python runtime for this global model is not loaded in memory (e.g., after a restart). Reload or promote a live model to run predictions.
                </Alert>
              )}
            </Stack>
          )}
        </Panel>

        <Panel
          title="2. Download Prediction Script"
          subtitle="Use your downloaded global model or let the script fetch your latest round checkpoint automatically."
          icon={<DownloadRoundedIcon />}
          action={(
            <Stack direction="row" spacing={1} useFlexGap sx={{ flexWrap: 'wrap' }}>
              <Button
                variant="outlined"
                size="small"
                startIcon={<DownloadRoundedIcon />}
                onClick={handleDownloadGlobalModel}
                disabled={!expId || isRuntimeUnavailable || downloadingModel || currentRound < 1}
              >
                {downloadingModel ? 'Downloading…' : 'Download Global Model (.pt)'}
              </Button>
              <Button
                variant="contained"
                size="small"
                startIcon={<DownloadRoundedIcon />}
                onClick={handleDownloadPredictionScript}
                disabled={!expId || isRuntimeUnavailable || scriptStatus.state === 'loading'}
              >
                {scriptStatus.state === 'loading' ? 'Generating…' : 'Download Prediction Script (.py)'}
              </Button>
            </Stack>
          )}
        >
          <Stack spacing={2}>
            {scriptStatus.message && (
              <Alert severity={scriptStatus.state === 'error' ? 'error' : 'success'}>
                {scriptStatus.message}
              </Alert>
            )}

            <Box
              sx={(theme) => ({
                borderRadius: '14px',
                overflow: 'hidden',
                bgcolor: theme.sentry?.codeBg || '#0b1220',
                border: `1px solid ${theme.sentry?.codeBorder || 'rgba(148,163,184,0.2)'}`,
                boxShadow: '0 14px 32px -18px rgba(0,0,0,0.55)',
              })}
            >
              <Stack
                direction="row"
                sx={{
                  px: 2,
                  py: 1,
                  bgcolor: 'rgba(255,255,255,0.04)',
                  borderBottom: '1px solid rgba(255,255,255,0.08)',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                }}
              >
                <Stack direction="row" spacing={0.75} sx={{ alignItems: 'center' }}>
                  <Box sx={{ width: 10, height: 10, borderRadius: '50%', bgcolor: '#fb7185' }} />
                  <Box sx={{ width: 10, height: 10, borderRadius: '50%', bgcolor: '#fbbf24' }} />
                  <Box sx={{ width: 10, height: 10, borderRadius: '50%', bgcolor: '#34d399' }} />
                  <Typography variant="caption" sx={{ ml: 1.5, color: 'rgba(226,232,240,0.75)', fontFamily: 'monospace', fontWeight: 600 }}>
                    sentryfl_predict_{shortId}.py · local-cli
                  </Typography>
                </Stack>
                <TerminalRoundedIcon sx={{ fontSize: 16, color: 'rgba(148,163,184,0.7)' }} />
              </Stack>

              <Stack spacing={2} sx={{ p: 2, fontFamily: 'monospace', fontSize: '0.82rem', lineHeight: 1.65 }}>
                {[
                  { key: 'online', label: '# Download latest global model & predict on your private CSV:', cmd: onlinePredictCmd },
                  { key: 'offline', label: '# Offline prediction using an already-downloaded global-model.pt file (no network call):', cmd: offlinePredictCmd },
                ].map((item) => (
                  <Box key={item.key}>
                    <Stack direction="row" spacing={1} sx={{ justifyContent: 'space-between', alignItems: 'center', mb: 0.75 }}>
                      <Typography component="div" variant="caption" sx={{ color: '#94a3b8', fontFamily: 'monospace' }}>
                        {item.label}
                      </Typography>
                      <Button
                        size="small"
                        variant="outlined"
                        startIcon={<ContentCopyRoundedIcon />}
                        onClick={() => handleCopyCmd(item.key, item.cmd)}
                        sx={{
                          color: copiedCmd === item.key ? '#6ee7b7' : '#7dd3fc',
                          borderColor: copiedCmd === item.key ? 'rgba(110,231,183,0.45)' : 'rgba(125,211,252,0.35)',
                          bgcolor: 'rgba(255,255,255,0.03)',
                          py: 0.25,
                          px: 1.25,
                          minHeight: 28,
                          fontSize: '0.72rem',
                          flexShrink: 0,
                        }}
                      >
                        {copiedCmd === item.key ? 'Copied!' : 'Copy'}
                      </Button>
                    </Stack>
                    <Box
                      sx={{
                        p: 1.25,
                        borderRadius: '8px',
                        bgcolor: 'rgba(255,255,255,0.03)',
                        border: '1px solid rgba(255,255,255,0.06)',
                        color: '#4ade80',
                        overflowX: 'auto',
                        whiteSpace: 'pre-wrap',
                        wordBreak: 'break-all',
                      }}
                    >
                      {item.cmd}
                    </Box>
                  </Box>
                ))}
              </Stack>
            </Box>
          </Stack>
        </Panel>

        <Panel
          title="3. Quick In-Browser Prediction Test"
          subtitle="Verify anomaly scores right away using sample telemetry or a local CSV file."
          icon={<PlayArrowRoundedIcon />}
        >
          <Stack spacing={2}>
            {predictState.message && (
              <Alert severity={predictState.status === 'error' ? 'error' : predictState.status === 'success' ? 'success' : 'info'}>
                {predictState.message}
              </Alert>
            )}

            <Stack direction="row" spacing={1.5} useFlexGap sx={{ flexWrap: 'wrap', alignItems: 'center' }}>
              <Button type="button" variant="outlined" onClick={handleLoadSampleIntoTester}>
                Load Sample CSV
              </Button>
              <input
                id="predict-csv-file-input"
                type="file"
                accept=".csv,.txt"
                style={{ display: 'none' }}
                onChange={handleCsvFileSelect}
              />
              <label htmlFor="predict-csv-file-input">
                <Button variant="outlined" component="span" startIcon={<UploadFileRoundedIcon />}>
                  Choose CSV File
                </Button>
              </label>
              <Button
                variant="contained"
                startIcon={predictState.status === 'loading' ? <CircularProgress size={16} color="inherit" /> : <PlayArrowRoundedIcon />}
                onClick={handleRunBrowserPredict}
                disabled={!expId || isRuntimeUnavailable || !predictCsv.trim() || predictState.status === 'loading'}
              >
                {predictState.status === 'loading' ? 'Running Prediction…' : 'Run Prediction Test'}
              </Button>
            </Stack>

            <TextField
              label="Telemetry / NSL-KDD CSV Content"
              placeholder="Paste CSV rows here or click Load Sample CSV..."
              multiline
              minRows={5}
              maxRows={10}
              fullWidth
              value={predictCsv}
              onChange={(e) => setPredictCsv(e.target.value)}
              slotProps={{ input: { sx: { fontFamily: 'monospace', fontSize: '0.82rem' } } }}
            />

            {result && (
              <Stack spacing={2.5} sx={{ pt: 1 }}>
                <Box sx={{ display: 'grid', gap: 2, gridTemplateColumns: { xs: 'repeat(2, 1fr)', md: 'repeat(4, 1fr)' } }}>
                  <StatTile label="Windows Scored" value={result.total_windows ?? 0} hint={`${result.input_rows ?? 0} rows · ws=${result.window_size ?? 1}`} icon={<AnalyticsRoundedIcon />} accent="primary" />
                  <StatTile
                    label="Anomalies Detected"
                    value={result.anomalies_detected ?? 0}
                    hint={`${((result.anomaly_rate ?? 0) * 100).toFixed(1)}% anomaly rate`}
                    icon={<WarningAmberRoundedIcon />}
                    accent={(result.anomalies_detected ?? 0) > 0 ? 'warning' : 'success'}
                  />
                  <StatTile
                    label="Decision Threshold"
                    value={result.threshold != null ? Number(result.threshold).toFixed(3) : '—'}
                    hint={`Round ${result.round ?? 0}`}
                    icon={<SpeedRoundedIcon />}
                    accent="info"
                  />
                  <StatTile
                    label="Max Anomaly Score"
                    value={result.anomaly_scores_summary?.max != null ? Number(result.anomaly_scores_summary.max).toFixed(3) : '—'}
                    hint={result.anomaly_scores_summary?.mean != null ? `Mean: ${Number(result.anomaly_scores_summary.mean).toFixed(3)}` : 'Window score'}
                    icon={<ScienceRoundedIcon />}
                    accent="secondary"
                  />
                </Box>

                {result.validation && (
                  <Stack direction="row" spacing={1} useFlexGap sx={{ flexWrap: 'wrap' }}>
                    <Chip size="small" color="primary" label={`Accuracy: ${(result.validation.accuracy * 100).toFixed(1)}%`} />
                    <Chip size="small" color="success" label={`F1 Score: ${result.validation.f1_score.toFixed(3)}`} />
                    <Chip size="small" label={`Precision: ${result.validation.precision.toFixed(3)}`} />
                    <Chip size="small" label={`Recall: ${result.validation.recall.toFixed(3)}`} />
                    {result.validation.auc_roc != null && (
                      <Chip size="small" variant="outlined" label={`ROC AUC: ${result.validation.auc_roc.toFixed(3)}`} />
                    )}
                  </Stack>
                )}

                {Array.isArray(result.top_anomalies) && result.top_anomalies.length > 0 && (
                  <TableContainer>
                    <Table size="small">
                      <TableHead>
                        <TableRow>
                          <TableCell>Window #</TableCell>
                          <TableCell>Row Range</TableCell>
                          <TableCell sx={{ minWidth: 160 }}>Score</TableCell>
                          <TableCell>Prediction</TableCell>
                          {result.validation && <TableCell>Ground Truth</TableCell>}
                        </TableRow>
                      </TableHead>
                      <TableBody>
                        {result.top_anomalies.slice(0, 10).map((row) => (
                          <TableRow key={row.index}>
                            <TableCell sx={{ fontFamily: (t) => t.sentry?.fontMono, fontWeight: 700 }}>{row.index}</TableCell>
                            <TableCell sx={{ fontFamily: (t) => t.sentry?.fontMono }}>{row.start_row}–{row.end_row}</TableCell>
                            <TableCell>
                              <Stack spacing={0.4}>
                                <Typography variant="caption" fontWeight={700} sx={{ fontFamily: (t) => t.sentry?.fontMono }}>
                                  {Number(row.anomaly_score).toFixed(4)}
                                </Typography>
                                <LinearProgress
                                  variant="determinate"
                                  value={maxScore > 0 ? Math.min(100, (Number(row.anomaly_score) / maxScore) * 100) : 0}
                                  color={row.is_anomaly ? 'error' : 'success'}
                                  sx={{ height: 5 }}
                                />
                              </Stack>
                            </TableCell>
                            <TableCell>
                              <Chip size="small" label={row.label} color={row.is_anomaly ? 'error' : 'success'} />
                            </TableCell>
                            {result.validation && (
                              <TableCell>{row.true_label || '—'}</TableCell>
                            )}
                          </TableRow>
                        ))}
                      </TableBody>
                    </Table>
                  </TableContainer>
                )}
              </Stack>
            )}
          </Stack>
        </Panel>
      </Stack>
    </Box>
  );
};

export default PredictionScripts;
