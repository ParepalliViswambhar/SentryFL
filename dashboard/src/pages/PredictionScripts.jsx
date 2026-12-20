import { useEffect, useState } from 'react';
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
import DownloadRoundedIcon from '@mui/icons-material/DownloadRounded';
import TerminalRoundedIcon from '@mui/icons-material/TerminalRounded';
import ShieldRoundedIcon from '@mui/icons-material/ShieldRounded';
import RefreshRoundedIcon from '@mui/icons-material/RefreshRounded';
import ContentCopyRoundedIcon from '@mui/icons-material/ContentCopyRounded';
import PlayArrowRoundedIcon from '@mui/icons-material/PlayArrowRounded';
import UploadFileRoundedIcon from '@mui/icons-material/UploadFileRounded';
import { fetchFederatedExperiments, selectFederatedExperiments } from '../store/slices/experimentsSlice';
import { selectCurrentUser } from '../store/slices/authSlice';
import apiClient from '../api/client';
import { PageHeader, Panel, StatTile, StatusChip } from '../components/ui';
import { generateSampleTelemetryCsv, triggerCsvDownload } from '../utils/sampleTelemetry';

const PredictionScripts = () => {
  const dispatch = useDispatch();
  const currentUser = useSelector(selectCurrentUser);
  const experiments = useSelector(selectFederatedExperiments);
  const [selectedExpId, setSelectedExpId] = useState('');
  const [scriptStatus, setScriptStatus] = useState({ state: 'idle', message: '' });
  const [copiedCmd, setCopiedCmd] = useState('');
  const [predictCsv, setPredictCsv] = useState('');
  const [predictState, setPredictState] = useState({ status: 'idle', message: '', result: null });

  useEffect(() => {
    dispatch(fetchFederatedExperiments());
  }, [dispatch]);

  const activeExperiment = experiments.find((exp) => exp.id === selectedExpId) || experiments[0];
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
      const url = URL.createObjectURL(response.data);
      const link = document.createElement('a');
      link.href = url;
      const filename = `sentryfl_predict_${String(expId).slice(0, 8)}.py`;
      link.download = filename;
      link.click();
      URL.revokeObjectURL(url);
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

  const handleDownloadSampleTelemetry = () => {
    const csvText = generateSampleTelemetryCsv(150);
    triggerCsvDownload('sample_client_telemetry.csv', csvText);
    setScriptStatus({
      state: 'success',
      message: 'Downloaded 150-row sample_client_telemetry.csv (with burst anomaly rows 101-125) for prediction.',
    });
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
  const effectiveUser = currentUser?.username || 'client1';
  const onlinePredictCmd = `python sentryfl_predict_${shortId}.py --mode predict --server ${originUrl} --username ${effectiveUser} --password <PASSWORD> --experiment ${expId || '<EXP_ID>'} --data private_telemetry.csv`;
  const offlinePredictCmd = `python sentryfl_predict_${shortId}.py --mode predict --model ${shortId}-global-model.pt --data private_telemetry.csv --out-csv predictions.csv`;
  const result = predictState.result;

  return (
    <Box>
      <PageHeader
        title="Scripts for Predictions"
        subtitle="Download standalone Python prediction scripts or run a quick in-browser test against the selected global model."
        icon={<TerminalRoundedIcon />}
        actions={(
          <Button size="small" variant="outlined" startIcon={<RefreshRoundedIcon />} onClick={() => dispatch(fetchFederatedExperiments())}>
            Refresh models
          </Button>
        )}
      />

      <Alert severity="info" icon={<ShieldRoundedIcon />} sx={{ mb: 3 }}>
        CLI prediction runs <strong>100% locally</strong> on your machine with zero data upload. The optional Quick In-Browser Tester below sends only the pasted sample CSV for instant sanity checks.
      </Alert>

      <Stack spacing={3}>
        <Panel title="1. Choose Target Global Model">
          {experiments.length === 0 ? (
            <Typography color="text.secondary">
              No federated experiments found yet. Create one in New Experiment first.
            </Typography>
          ) : (
            <Stack spacing={2}>
              <TextField
                select
                fullWidth
                size="small"
                label="Experiment / Global Model"
                value={expId || ''}
                onChange={(e) => setSelectedExpId(e.target.value)}
              >
                {experiments.map((exp) => (
                  <MenuItem key={exp.id} value={exp.id}>
                    {exp.name || exp.id} · {exp.status} · Round {exp.currentRound ?? 0}
                  </MenuItem>
                ))}
              </TextField>
              {activeExperiment && (
                <Stack direction="row" spacing={1.5} sx={{ alignItems: 'center' }}>
                  <StatusChip status={activeExperiment.status} />
                  <Typography variant="body2" color="text.secondary">
                    Latest Global Checkpoint: Round {currentRound}
                  </Typography>
                </Stack>
              )}
              {isRuntimeUnavailable && (
                <Alert severity="warning">
                  Live Python runtime for this historical experiment is not loaded in memory (e.g., after a restart). Start or select an active experiment to download scripts or run live predictions.
                </Alert>
              )}
            </Stack>
          )}
        </Panel>

        <Panel
          title="2. Download Prediction Script & Sample Telemetry"
          subtitle="Use the downloaded global model or let the script fetch the latest round checkpoint automatically."
        >
          <Stack spacing={2}>
            {scriptStatus.message && (
              <Alert severity={scriptStatus.state === 'error' ? 'error' : 'success'}>
                {scriptStatus.message}
              </Alert>
            )}
            <Stack direction="row" spacing={1.5} useFlexGap sx={{ flexWrap: 'wrap' }}>
              <Button
                variant="contained"
                startIcon={<DownloadRoundedIcon />}
                onClick={handleDownloadPredictionScript}
                disabled={!expId || isRuntimeUnavailable || scriptStatus.state === 'loading'}
              >
                {scriptStatus.state === 'loading' ? 'Generating…' : 'Download Prediction Script (.py)'}
              </Button>
              <Button
                variant="outlined"
                startIcon={<DownloadRoundedIcon />}
                onClick={handleDownloadSampleTelemetry}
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
                lineHeight: 1.65,
              }}
            >
              <Stack spacing={1.75}>
                <Box>
                  <Stack direction="row" spacing={1} sx={{ justifyContent: 'space-between', alignItems: 'center', mb: 0.5 }}>
                    <Typography component="div" variant="caption" sx={{ color: 'grey.400', fontFamily: 'monospace' }}>
                      # Download latest global model &amp; predict on your private CSV:
                    </Typography>
                    <Button
                      size="small"
                      variant="outlined"
                      startIcon={<ContentCopyRoundedIcon />}
                      onClick={() => handleCopyCmd('online', onlinePredictCmd)}
                      sx={{ color: '#93c5fd', borderColor: 'rgba(147,197,253,0.4)', py: 0.2, px: 1, minWidth: 0, textTransform: 'none', flexShrink: 0 }}
                    >
                      {copiedCmd === 'online' ? 'Copied!' : 'Copy'}
                    </Button>
                  </Stack>
                  <Box sx={{ color: '#4ade80', overflowX: 'auto', whiteSpace: 'pre-wrap', wordBreak: 'break-all' }}>
                    {onlinePredictCmd}
                  </Box>
                </Box>

                <Box>
                  <Stack direction="row" spacing={1} sx={{ justifyContent: 'space-between', alignItems: 'center', mb: 0.5 }}>
                    <Typography component="div" variant="caption" sx={{ color: 'grey.400', fontFamily: 'monospace' }}>
                      # Offline prediction using an already-downloaded global-model.pt file (no network call):
                    </Typography>
                    <Button
                      size="small"
                      variant="outlined"
                      startIcon={<ContentCopyRoundedIcon />}
                      onClick={() => handleCopyCmd('offline', offlinePredictCmd)}
                      sx={{ color: '#93c5fd', borderColor: 'rgba(147,197,253,0.4)', py: 0.2, px: 1, minWidth: 0, textTransform: 'none', flexShrink: 0 }}
                    >
                      {copiedCmd === 'offline' ? 'Copied!' : 'Copy'}
                    </Button>
                  </Stack>
                  <Box sx={{ color: '#4ade80', overflowX: 'auto', whiteSpace: 'pre-wrap', wordBreak: 'break-all' }}>
                    {offlinePredictCmd}
                  </Box>
                </Box>
              </Stack>
            </Box>
          </Stack>
        </Panel>

        <Panel
          title="3. Quick In-Browser Prediction Test"
          subtitle="Verify anomaly scores right away using sample telemetry or a local CSV file."
        >
          <Stack spacing={2}>
            {predictState.message && (
              <Alert severity={predictState.status === 'error' ? 'error' : predictState.status === 'success' ? 'success' : 'info'}>
                {predictState.message}
              </Alert>
            )}

            <Stack direction="row" spacing={1.5} useFlexGap sx={{ flexWrap: 'wrap' }}>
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
              <Stack spacing={2} sx={{ pt: 1 }}>
                <Box sx={{ display: 'grid', gap: 2, gridTemplateColumns: { xs: 'repeat(2, 1fr)', md: 'repeat(4, 1fr)' } }}>
                  <StatTile label="Windows Scored" value={result.total_windows ?? 0} hint={`${result.input_rows ?? 0} rows · ws=${result.window_size ?? 1}`} accent="primary" />
                  <StatTile
                    label="Anomalies Detected"
                    value={result.anomalies_detected ?? 0}
                    hint={`${((result.anomaly_rate ?? 0) * 100).toFixed(1)}% anomaly rate`}
                    accent={(result.anomalies_detected ?? 0) > 0 ? 'warning' : 'success'}
                  />
                  <StatTile
                    label="Decision Threshold"
                    value={result.threshold != null ? Number(result.threshold).toFixed(3) : '—'}
                    hint={`Round ${result.round ?? 0}`}
                    accent="info"
                  />
                  <StatTile
                    label="Max Anomaly Score"
                    value={result.anomaly_scores_summary?.max != null ? Number(result.anomaly_scores_summary.max).toFixed(3) : '—'}
                    hint={result.anomaly_scores_summary?.mean != null ? `Mean: ${Number(result.anomaly_scores_summary.mean).toFixed(3)}` : 'Window score'}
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
                          <TableCell>Score</TableCell>
                          <TableCell>Prediction</TableCell>
                          {result.validation && <TableCell>Ground Truth</TableCell>}
                        </TableRow>
                      </TableHead>
                      <TableBody>
                        {result.top_anomalies.slice(0, 10).map((row) => (
                          <TableRow key={row.index}>
                            <TableCell>{row.index}</TableCell>
                            <TableCell>{row.start_row}–{row.end_row}</TableCell>
                            <TableCell>{Number(row.anomaly_score).toFixed(4)}</TableCell>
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
