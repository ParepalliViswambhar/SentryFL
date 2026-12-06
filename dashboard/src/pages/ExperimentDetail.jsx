/**
 * Experiment Detail Page
 *
 * Deep-dive view of a single run: a live hero header (status, round counter,
 * progress bar with a ticking elapsed heartbeat) followed by the full chart
 * suite. Realtime data arrives through the app-wide {@link useLiveExperiments}
 * subscription mounted in the Layout, which already tracks the focused
 * experiment id parsed from the URL — so this page owns no socket of its own and
 * simply renders the Redux state those live events + the REST status-poll keep
 * fresh.
 */

import { useEffect, useMemo, useState } from 'react';
import { useParams } from 'react-router-dom';
import { useDispatch, useSelector } from 'react-redux';
import { Alert, Box, Button, CircularProgress, Stack, Typography, Chip } from '@mui/material';
import ScienceIcon from '@mui/icons-material/Science';
import DownloadIcon from '@mui/icons-material/Download';
import DescriptionIcon from '@mui/icons-material/Description';
import apiClient from '../api/client';
import {
  TrainingMetricsChart,
  CommunicationCostChart,
  CommunicationEfficiencyMetrics,
  PrivacyBudgetGauge,
  MIAVisualization,
} from '../components/LazyCharts';
import {
  fetchAllMetrics,
  selectTrainingMetrics,
  selectCommunicationMetrics,
  selectPrivacyMetrics,
} from '../store/slices/metricsSlice';
import { fetchExperimentById, selectCurrentExperiment, selectExperimentsStatus } from '../store/slices/experimentsSlice';
import { PageHeader, Panel, StatusChip, RunProgress } from '../components/ui';
import { roundsOf, progressOf, isLiveStatus } from '../utils/status';

const ExperimentDetail = () => {
  const { id } = useParams();
  const dispatch = useDispatch();
  const experiment = useSelector(selectCurrentExperiment);
  const trainingMetrics = useSelector(selectTrainingMetrics(id));
  const communicationMetrics = useSelector(selectCommunicationMetrics(id));
  const privacyMetrics = useSelector(selectPrivacyMetrics(id));
  const status = useSelector(selectExperimentsStatus);
  const [downloadError, setDownloadError] = useState('');
  const [runReport, setRunReport] = useState(null);

  useEffect(() => {
    dispatch(fetchExperimentById(id));
    dispatch(fetchAllMetrics(id));
    apiClient.get(`/experiments/${id}/report/data`).then(({ data }) => setRunReport(data)).catch(() => setRunReport(null));
  }, [dispatch, id, experiment?.currentRound]);

  // All hooks must execute unconditionally before any loading/not-found return.
  const clientLedger = useMemo(() => {
    const map = new Map();
    for (const metric of trainingMetrics) {
      const roundNum = metric?.round ?? metric?.round_number;
      const list = Array.isArray(metric?.client_ledger) && metric.client_ledger.length > 0
        ? metric.client_ledger
        : (metric?.client_metrics || []);
      for (const client of list) {
        if (!client?.client_id) continue;
        const prev = map.get(client.client_id);
        const bytes = Number(client.total_upload_bytes ?? client.upload_bytes ?? 0);
        const isLedger = Array.isArray(metric?.client_ledger) && metric.client_ledger.includes(client);
        map.set(client.client_id, {
          ...client,
          round: client.round ?? roundNum,
          uploadsCount: isLedger ? (client.uploads_count ?? 1) : ((prev?.uploadsCount || 0) + 1),
          totalUploadBytes: isLedger ? bytes : ((prev?.totalUploadBytes || 0) + Number(client.upload_bytes || 0)),
        });
      }
    }
    return Array.from(map.values());
  }, [trainingMetrics]);

  const perClientStats = useMemo(() => clientLedger.map((client) => {
    const totalBytes = Number(client.totalUploadBytes ?? client.total_upload_bytes ?? client.upload_bytes ?? 0);
    const rounds = Number(client.uploadsCount ?? client.uploads_count ?? 1) || 1;
    return {
      clientId: client.client_id,
      totalBytes,
      rounds,
      avgBytesPerRound: totalBytes / rounds,
    };
  }), [clientLedger]);

  if (status === 'loading' && !experiment) {
    return (
      <Box sx={{ display: 'flex', justifyContent: 'center', py: 8 }}>
        <CircularProgress aria-label="Loading experiment" />
      </Box>
    );
  }
  if (!experiment) return <Alert severity="error">Experiment {id} could not be found.</Alert>;

  const { current, total } = roundsOf(experiment);
  const live = isLiveStatus(experiment.status);

  const downloadModel = async () => {
    setDownloadError('');
    try {
      const response = await apiClient.get(`/experiments/${id}/model`, { responseType: 'blob' });
      const url = URL.createObjectURL(response.data);
      const anchor = document.createElement('a');
      anchor.href = url;
      anchor.download = `${id}-global-model.pt`;
      anchor.click();
      URL.revokeObjectURL(url);
    } catch (error) {
      setDownloadError(error.response?.data?.message || 'Global model is not available yet.');
    }
  };

  const downloadReport = async () => {
    setDownloadError('');
    try {
      const response = await apiClient.get(`/experiments/${id}/report/data`, { responseType: 'blob' });
      const url = URL.createObjectURL(response.data);
      const anchor = document.createElement('a');
      anchor.href = url;
      anchor.download = `${id}-report.json`;
      anchor.click();
      URL.revokeObjectURL(url);
    } catch (error) {
      setDownloadError(error.response?.data?.message || 'Report is not available yet.');
    }
  };

  return (
    <Box>
      <PageHeader
        title={experiment.name || 'Experiment details'}
        subtitle={id}
        icon={<ScienceIcon />}
        actions={(
          <Stack direction="row" gap={1} sx={{ alignItems: 'center', flexWrap: 'wrap' }}>
            <Button variant="outlined" startIcon={<DownloadIcon />} onClick={downloadModel}>
              Download global model
            </Button>
            <Button variant="outlined" startIcon={<DescriptionIcon />} onClick={downloadReport}>
              Download report data
            </Button>
            <StatusChip status={experiment.status} />
          </Stack>
        )}
      />
      {downloadError && <Alert severity="warning" sx={{ mb: 3 }}>{downloadError}</Alert>}

      {experiment.config?.federation_mode === 'remote' && (
        <Alert severity="info" sx={{ mb: 3 }}>
          <strong>Remote Client Privacy Boundary:</strong> Client local training runs on separate client hosts and cannot be monitored by the Admin server while training. Admin sees participating client metrics here only after each client uploads weight updates.
        </Alert>
      )}

      {/* Live proof-of-life band: initializing / round counter / progress + elapsed heartbeat. */}
      <Panel sx={{ mb: 3 }}>
        <RunProgress
          status={experiment.status}
          value={progressOf(experiment)}
          current={current}
          total={total}
          federationMode={experiment.config?.federation_mode}
          start={experiment.startTime}
          end={experiment.endTime}
        />
      </Panel>

      <Stack spacing={3}>
        <Panel title="Workflow evidence" subtitle="Measured mode, client topology, and final performance for this run.">
          <Stack direction={{ xs: 'column', sm: 'row' }} spacing={2} sx={{ flexWrap: 'wrap' }}>
            <Chip label={experiment.config?.workflow_mode === 'standard_fedavg' ? 'Standard FedAvg baseline' : 'SentryFL workflow'} color={experiment.config?.workflow_mode === 'standard_fedavg' ? 'warning' : 'primary'} />
            <Chip label={experiment.config?.federation_mode === 'remote' ? `Collaborative remote clients (${clientLedger.length} joined)` : (experiment.config?.client_data_mode === 'disjoint' ? 'Disjoint client shards' : 'Redundant synthetic client shards')} />
            {runReport?.evaluation?.f1_score != null && <Chip label={`Final F1 ${Number(runReport.evaluation.f1_score).toFixed(3)}`} />}
            {runReport?.evaluation?.auc_roc != null && <Chip label={`Final AUC ${Number(runReport.evaluation.auc_roc).toFixed(3)}`} />}
          </Stack>
          <Typography variant="body2" color="text.secondary" sx={{ mt: 2 }}>
            Run a SentryFL workflow and a Standard FedAvg baseline with the same dataset caps and seed, then select both in Comparison for a direct performance and privacy comparison.
          </Typography>
        </Panel>

        <Panel title={`Participating Clients (${clientLedger.length})`} subtitle="All clients that completed local finetuning and uploaded weight updates.">
          {clientLedger.length === 0 ? (
            <Typography color="text.secondary">Waiting for clients to complete local training and upload weights.</Typography>
          ) : (
            <Stack spacing={1}>
              {clientLedger.map((client) => (
                <Box
                  key={client.client_id}
                  sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 2, p: 1.5, borderRadius: 2, bgcolor: 'action.hover' }}
                >
                  <Box>
                    <Typography variant="body2" fontWeight={700}>{client.client_id}</Typography>
                    <Typography variant="caption" color="text.secondary">
                      Round {client.round ?? '—'} · {client.num_samples} local windows · {client.uploadsCount || 1} upload(s)
                    </Typography>
                  </Box>
                  <Stack direction="row" spacing={1} sx={{ flexWrap: 'wrap', justifyContent: 'flex-end' }}>
                    <Chip size="small" label={`loss ${client.loss == null ? '—' : Number(client.loss).toFixed(4)}`} />
                    <Chip size="small" color="success" label={client.status || 'accepted'} />
                  </Stack>
                </Box>
              ))}
            </Stack>
          )}
        </Panel>
        {/* Training Metrics — status drives the chart's own "Live" badge from the run state. */}
        <TrainingMetricsChart
          metrics={trainingMetrics}
          totalRounds={experiment.totalRounds || experiment.total_rounds}
          status={live ? 'connected' : experiment.status || 'idle'}
        />

        {/* Privacy Budget & Membership Inference */}
        <PrivacyBudgetGauge
          privacyMetrics={privacyMetrics}
          maxEpsilon={experiment.config?.epsilon || experiment.epsilon}
          maxDelta={experiment.config?.delta || experiment.delta}
        />

        <MIAVisualization miaResults={privacyMetrics} />

        {/* Communication Efficiency Visualizations */}
        <CommunicationCostChart metrics={communicationMetrics} />

        <CommunicationEfficiencyMetrics
          communicationMetrics={communicationMetrics}
          trainingMetrics={trainingMetrics}
          perClientStats={perClientStats}
        />
      </Stack>
    </Box>
  );
};

export default ExperimentDetail;
