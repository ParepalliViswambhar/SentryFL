import { useEffect, useState } from 'react';
import { useDispatch, useSelector } from 'react-redux';
import {
  Alert,
  Box,
  Button,
  MenuItem,
  Stack,
  TextField,
  Typography,
} from '@mui/material';
import DownloadRoundedIcon from '@mui/icons-material/DownloadRounded';
import TerminalRoundedIcon from '@mui/icons-material/TerminalRounded';
import ShieldRoundedIcon from '@mui/icons-material/ShieldRounded';
import RefreshRoundedIcon from '@mui/icons-material/RefreshRounded';
import { fetchFederatedExperiments, selectFederatedExperiments } from '../store/slices/experimentsSlice';
import { selectCurrentUser } from '../store/slices/authSlice';
import apiClient from '../api/client';
import { PageHeader, Panel, StatusChip } from '../components/ui';

const PredictionScripts = () => {
  const dispatch = useDispatch();
  const currentUser = useSelector(selectCurrentUser);
  const experiments = useSelector(selectFederatedExperiments);
  const [selectedExpId, setSelectedExpId] = useState('');
  const [scriptStatus, setScriptStatus] = useState({ state: 'idle', message: '' });

  useEffect(() => {
    dispatch(fetchFederatedExperiments());
  }, [dispatch]);

  const activeExperiment = experiments.find((exp) => exp.id === selectedExpId) || experiments[0];
  const expId = activeExperiment?.id;
  const currentRound = activeExperiment?.currentRound ?? 0;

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
    const header = 'timestamp,cpu_usage,memory_usage,network_in,network_out,temperature';
    const lines = [header];
    const startMs = Date.UTC(2026, 10, 25, 0, 0, 0);
    for (let i = 0; i < 150; i += 1) {
      const ts = new Date(startMs + i * 60000).toISOString().replace('T', ' ').slice(0, 19);
      const spike = i === 30 || i === 75 || i === 120;
      const cpu = spike ? 98.4 : Number((44 + Math.sin(i / 5) * 8 + (i % 7)).toFixed(2));
      const mem = Number((58 + Math.cos(i / 6) * 6 + (i % 5)).toFixed(2));
      const netIn = spike ? 94.2 : Number((14 + (i % 11) * 1.4).toFixed(2));
      const netOut = Number((18 + (i % 9) * 1.6).toFixed(2));
      const temp = spike ? 83.5 : Number((53 + Math.sin(i / 8) * 3.5).toFixed(2));
      lines.push(`${ts},${cpu},${mem},${netIn},${netOut},${temp}`);
    }
    const blob = new Blob([`${lines.join('\n')}\n`], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'sample_client_telemetry.csv';
    link.click();
    URL.revokeObjectURL(url);
    setScriptStatus({
      state: 'success',
      message: 'Downloaded 150-row sample_client_telemetry.csv for local prediction.',
    });
  };

  const shortId = expId ? String(expId).slice(0, 8) : '<EXP>';
  const originUrl = typeof window !== 'undefined' ? window.location.origin : 'http://localhost';

  return (
    <Box>
      <PageHeader
        title="Scripts for Predictions"
        subtitle="Download standalone Python scripts to run local anomaly detection on private data without uploading weights or data."
        icon={<TerminalRoundedIcon />}
        actions={(
          <Button size="small" variant="outlined" startIcon={<RefreshRoundedIcon />} onClick={() => dispatch(fetchFederatedExperiments())}>
            Refresh models
          </Button>
        )}
      />

      <Alert severity="info" icon={<ShieldRoundedIcon />} sx={{ mb: 3 }}>
        Prediction runs <strong>100% locally</strong> on your machine. Your raw telemetry never leaves your host, and inference results are written only to local <code>.csv</code> and <code>.json</code> files.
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
            <Stack direction="row" spacing={1.5} flexWrap="wrap" useFlexGap>
              <Button
                variant="contained"
                startIcon={<DownloadRoundedIcon />}
                onClick={handleDownloadPredictionScript}
                disabled={!expId || scriptStatus.state === 'loading'}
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
                fontSize: '0.85rem',
                lineHeight: 1.65,
                overflowX: 'auto',
              }}
            >
              <div># Download latest global model &amp; predict on your private CSV (saves predictions .csv + .json):</div>
              <div style={{ color: '#4ade80' }}>
                python sentryfl_predict_{shortId}.py --mode predict --server {originUrl} --username {currentUser?.username || 'client1'} --password &lt;PASSWORD&gt; --experiment {expId || '<EXP_ID>'} --data private_telemetry.csv
              </div>
              <br />
              <div># Offline prediction using an already-downloaded global-model.pt file (no network call):</div>
              <div style={{ color: '#4ade80' }}>
                python sentryfl_predict_{shortId}.py --mode predict --model {shortId}-global-model.pt --data private_telemetry.csv --out-csv predictions.csv
              </div>
            </Box>
          </Stack>
        </Panel>
      </Stack>
    </Box>
  );
};

export default PredictionScripts;
