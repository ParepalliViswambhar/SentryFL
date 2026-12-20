/**
 * New Experiment Page Component
 *
 * Form for creating and configuring isolated federated learning experiments.
 */

import { useEffect, useState } from 'react';
import { useDispatch, useSelector } from 'react-redux';
import { useNavigate } from 'react-router-dom';
import {
  Accordion,
  AccordionDetails,
  AccordionSummary,
  Alert,
  Box,
  Button,
  Card,
  CardActionArea,
  Chip,
  Divider,
  FormControlLabel,
  MenuItem,
  Stack,
  Switch,
  TextField,
  Typography,
} from '@mui/material';
import { alpha } from '@mui/material/styles';
import ExpandMoreIcon from '@mui/icons-material/ExpandMore';
import ScienceIcon from '@mui/icons-material/Science';
import AutoAwesomeRoundedIcon from '@mui/icons-material/AutoAwesomeRounded';
import SpeedRoundedIcon from '@mui/icons-material/SpeedRounded';
import BoltRoundedIcon from '@mui/icons-material/BoltRounded';
import ShieldRoundedIcon from '@mui/icons-material/ShieldRounded';
import CheckCircleRoundedIcon from '@mui/icons-material/CheckCircleRounded';
import StorageRoundedIcon from '@mui/icons-material/StorageRounded';
import HubRoundedIcon from '@mui/icons-material/HubRounded';
import LockRoundedIcon from '@mui/icons-material/LockRounded';
import RocketLaunchRoundedIcon from '@mui/icons-material/RocketLaunchRounded';
import TuneRoundedIcon from '@mui/icons-material/TuneRounded';
import {
  createExperiment,
  fetchGlobalModels,
  selectExperimentsError,
  selectExperimentsStatus,
  selectGlobalModels,
  startFinetuneSession,
} from '../store/slices/experimentsSlice';
import { PageHeader, Panel } from '../components/ui';

const MODEL_OPTIONS = [
  { value: 'patch_plm', label: 'Patch-PLM (LoRA GPT-2 — Recommended)' },
  { value: 'gpt2', label: 'GPT-2 Anomaly Detector (Full PLM)' },
  { value: 'window_vae', label: 'Window VAE (Probabilistic Autoencoder)' },
  { value: 'student_lstm', label: 'Student LSTM (Lightweight Edge)' },
];

const MODEL_LABELS = {
  patch_plm: 'Patch-PLM',
  gpt2: 'GPT-2 PLM',
  window_vae: 'Window VAE',
  student_lstm: 'Student LSTM',
};

const defaultConfig = {
  experiment: { name: '', seed: 42 },
  data: { dataset: 'SMD', data_source: 'synthetic', window_size: 16, stride: 1, max_train_rows: 2000, max_test_rows: 400 },
  model: { model_type: 'patch_plm', backbone: 'gpt2', hidden_dim: 128, dropout: 0.1 },
  training: { num_rounds: 3, local_epochs: 5, batch_size: 32, learning_rate: 0.001 },
  federated: { num_clients: 20, clients_per_round: 1, partition_strategy: 'iid', client_data_mode: 'redundant', client_overlap_ratio: 0.5, aggregation: 'fedavg', aggregation_flow: 'sequential_fedavg', federation_mode: 'remote' },
  privacy: { enabled: true, epsilon: 6, delta: 0.00001, clip_norm: 0.03 },
  parameter_efficiency: { adms_enabled: true, selection_ratio: 0.05 },
  optimization: { quantization_enabled: true },
  workflow_mode: 'sentryfl',
};

const PRESETS = [
  {
    id: 'balanced',
    label: 'Balanced Privacy & Accuracy',
    badge: 'Recommended',
    accent: 'primary',
    icon: <AutoAwesomeRoundedIcon />,
    description: 'Patch-PLM on SMD with remote DP-FedAvg (LOW MIA <= 0.55)',
    specs: ['Patch-PLM', '3 rounds', 'ε = 6'],
    patch: {
      defaultName: 'Balanced SMD Patch-PLM',
      data: { dataset: 'SMD', data_source: 'synthetic', window_size: 16, max_train_rows: 2000, max_test_rows: 400 },
      model: { model_type: 'patch_plm' },
      training: { num_rounds: 3, local_epochs: 2, batch_size: 32, learning_rate: 0.001 },
      federated: { federation_mode: 'remote', num_clients: 20, clients_per_round: 1, aggregation: 'fedavg' },
      privacy: { enabled: true, epsilon: 6, clip_norm: 0.03 },
      parameter_efficiency: { adms_enabled: true, selection_ratio: 0.05 },
      optimization: { quantization_enabled: true },
      workflow_mode: 'sentryfl',
    },
  },
  {
    id: 'pefad',
    label: 'PeFAD-Beating Time-Series',
    badge: 'Benchmark',
    accent: 'secondary',
    icon: <SpeedRoundedIcon />,
    description: 'Real SMD remote training with Patch-PLM & INT8 QAT',
    specs: ['Patch-PLM', '5 rounds', 'ε = 8'],
    patch: {
      defaultName: 'PeFAD-Beating SMD Patch-PLM',
      data: { dataset: 'SMD', data_source: 'real', window_size: 16, max_train_rows: 2000, max_test_rows: 1000 },
      model: { model_type: 'patch_plm' },
      training: { num_rounds: 5, local_epochs: 3, batch_size: 32, learning_rate: 0.001 },
      federated: { federation_mode: 'remote', num_clients: 28, clients_per_round: 1, aggregation: 'fedavg' },
      privacy: { enabled: true, epsilon: 8, clip_norm: 0.2 },
      parameter_efficiency: { adms_enabled: true, selection_ratio: 0.05 },
      optimization: { quantization_enabled: true },
      workflow_mode: 'sentryfl',
    },
  },
  {
    id: 'edge',
    label: 'Fast Edge Demo',
    badge: 'Lightweight',
    accent: 'info',
    icon: <BoltRoundedIcon />,
    description: 'Lightweight Student LSTM for quick local finetuning',
    specs: ['Student LSTM', '3 rounds', 'ε = 6'],
    patch: {
      defaultName: 'Fast Edge Student LSTM',
      data: { dataset: 'SMD', data_source: 'synthetic', window_size: 16, max_train_rows: 2000, max_test_rows: 400 },
      model: { model_type: 'student_lstm' },
      training: { num_rounds: 3, local_epochs: 2, batch_size: 32, learning_rate: 0.001 },
      federated: { federation_mode: 'remote', num_clients: 20, clients_per_round: 1, aggregation: 'fedavg' },
      privacy: { enabled: true, epsilon: 6, clip_norm: 0.03 },
      optimization: { quantization_enabled: true },
      workflow_mode: 'sentryfl',
    },
  },
  {
    id: 'strict_mia',
    label: 'Strict Low-MIA',
    badge: 'Max Privacy',
    accent: 'success',
    icon: <ShieldRoundedIcon />,
    description: 'Strong DP budget (epsilon=4, clip=0.025) for sensitive telemetry',
    specs: ['Patch-PLM', '2 rounds', 'ε = 4'],
    patch: {
      defaultName: 'Strict Low-MIA Patch-PLM',
      data: { dataset: 'SMD', data_source: 'synthetic', window_size: 16, max_train_rows: 2000, max_test_rows: 400 },
      model: { model_type: 'patch_plm' },
      training: { num_rounds: 2, local_epochs: 1, batch_size: 32, learning_rate: 0.001 },
      federated: { federation_mode: 'remote', num_clients: 20, clients_per_round: 1, aggregation: 'fedavg' },
      privacy: { enabled: true, epsilon: 4, clip_norm: 0.025 },
      parameter_efficiency: { adms_enabled: true, selection_ratio: 0.05 },
      optimization: { quantization_enabled: true },
      workflow_mode: 'sentryfl',
    },
  },
];

const update = (config, section, field, value) => ({ ...config, [section]: { ...config[section], [field]: value } });
const toApiConfig = (config) => ({
  model_type: config.model.model_type || 'patch_plm',
  num_clients: config.federated.num_clients,
  num_rounds: config.training.num_rounds,
  clients_per_round: config.federated.clients_per_round,
  epsilon: config.privacy.epsilon,
  delta: config.privacy.delta,
  batch_size: config.training.batch_size,
  learning_rate: config.training.learning_rate,
  local_epochs: config.training.local_epochs,
  enable_quantization: config.optimization.quantization_enabled,
  enable_byzantine_robust: config.federated.aggregation === 'trimmed_mean',
  dataset: config.data.dataset === 'NSL-KDD' ? 'NSL-KDD' : 'SMD',
  data_source: config.data.data_source,
  max_train_rows: config.data.max_train_rows,
  max_test_rows: config.data.max_test_rows,
  client_data_mode: config.federated.client_data_mode,
  client_overlap_ratio: config.federated.client_overlap_ratio,
  aggregation_flow: config.federated.aggregation_flow,
  workflow_mode: config.privacy.enabled ? config.workflow_mode : 'standard_fedavg',
  federation_mode: 'remote',
  clip_norm: Number(config.privacy.clip_norm) || 0.15,
  data_split: config.federated.partition_strategy === 'non_iid' ? 'non-iid' : config.federated.partition_strategy,
  experiment_name: config.experiment.name,
  model_params: {
    backbone: config.model.backbone,
    hidden_dim: config.model.hidden_dim,
    dropout: config.model.dropout,
    window_size: config.data.window_size,
    stride: config.data.stride,
    seed: config.experiment.seed,
    adms_enabled: config.parameter_efficiency.adms_enabled,
    selection_ratio: config.parameter_efficiency.selection_ratio,
  },
});

const NewExperiment = () => {
  const dispatch = useDispatch();
  const navigate = useNavigate();
  const currentUser = useSelector((state) => state.auth?.user);
  const status = useSelector(selectExperimentsStatus);
  const error = useSelector(selectExperimentsError);
  const globalModels = useSelector(selectGlobalModels);
  const activeGlobalModel = globalModels[0] || null;
  const useGlobalFinetuneMode = Boolean(activeGlobalModel && currentUser?.role !== 'admin');
  const [config, setConfig] = useState(defaultConfig);
  const [activePreset, setActivePreset] = useState('');
  const [message, setMessage] = useState('');
  const [finetuneForm, setFinetuneForm] = useState({
    sessionName: '',
    additionalRounds: 3,
    localEpochs: 5,
  });

  useEffect(() => {
    dispatch(fetchGlobalModels());
  }, [dispatch]);

  const submitFinetuneSession = async (event) => {
    event.preventDefault();
    setMessage('');
    if (!activeGlobalModel?.id) return;
    if (!finetuneForm.sessionName.trim()) {
      setMessage('Finetuning session name is required.');
      return;
    }
    const result = await dispatch(
      startFinetuneSession({
        experimentId: activeGlobalModel.id,
        sessionName: finetuneForm.sessionName.trim(),
        additionalRounds: Number(finetuneForm.additionalRounds) || 3,
        localEpochs: Number(finetuneForm.localEpochs) || 5,
      })
    );
    if (startFinetuneSession.fulfilled.match(result)) {
      navigate(`/client?experiment=${activeGlobalModel.id}`);
    }
  };

  const field = (section, name, label, type = 'number') => (
    <TextField
      label={label}
      size="small"
      type={type}
      value={config[section][name]}
      onChange={(event) => setConfig(update(config, section, name, type === 'number' ? Number(event.target.value) : event.target.value))}
      slotProps={type === 'number' ? { htmlInput: { min: 0, step: 'any' } } : undefined}
      fullWidth
    />
  );

  const submit = async (event) => {
    event.preventDefault();
    setMessage('');
    if (!config.experiment.name.trim()) { setMessage('Experiment name is required.'); return; }
    if (config.data.max_train_rows < 1000) { setMessage('Train sample cap must be at least 1000 rows.'); return; }
    if (config.data.max_test_rows < 200) { setMessage('Test sample cap must be at least 200 rows.'); return; }
    const result = await dispatch(createExperiment(toApiConfig(config)));
    if (createExperiment.fulfilled.match(result)) {
      const newId = result.payload.id ?? result.payload.experiment_id;
      if (newId) {
        navigate(currentUser?.role === 'admin' ? '/' : `/client?experiment=${newId}`);
      }
    }
  };

  const applyPreset = (preset) => {
    setMessage('');
    setActivePreset(preset.id);
    const p = preset.patch;
    setConfig((prev) => ({
      ...prev,
      experiment: { ...prev.experiment, name: prev.experiment.name.trim() || p.defaultName },
      data: { ...prev.data, ...(p.data || {}) },
      model: { ...prev.model, ...(p.model || {}) },
      training: { ...prev.training, ...(p.training || {}) },
      federated: { ...prev.federated, ...(p.federated || {}), federation_mode: 'remote' },
      privacy: { ...prev.privacy, ...(p.privacy || {}) },
      parameter_efficiency: { ...prev.parameter_efficiency, ...(p.parameter_efficiency || {}) },
      optimization: { ...prev.optimization, ...(p.optimization || {}) },
      workflow_mode: p.workflow_mode || prev.workflow_mode,
    }));
    setMessage(`Loaded "${preset.label}" preset.`);
  };

  const applyDemoPreset = () => {
    setMessage('');
    setActivePreset('demo');
    setConfig((prev) => ({
      ...prev,
      experiment: {
        ...prev.experiment,
        name: prev.experiment.name.trim() || `Demo Run ${new Date().toLocaleTimeString()}`,
      },
      data: {
        ...prev.data,
        data_source: 'synthetic',
        max_train_rows: 1000,
        max_test_rows: 200,
        window_size: prev.data.dataset === 'NSL-KDD' ? 1 : 16,
        stride: 1,
      },
      model: { ...prev.model, hidden_dim: 128 },
      training: { ...prev.training, num_rounds: 5, local_epochs: 1, batch_size: 16 },
      federated: { ...prev.federated, federation_mode: 'remote', num_clients: 3, clients_per_round: 1 },
    }));
    setMessage('Loaded 5-round quick demo preset (remote client mode, hidden_dim=128).');
  };

  const privacyTier = !config.privacy.enabled
    ? { label: 'Disabled', color: 'warning' }
    : config.privacy.epsilon <= 4
      ? { label: 'Strict DP', color: 'success' }
      : config.privacy.epsilon <= 8
        ? { label: 'Balanced DP', color: 'primary' }
        : { label: 'Relaxed DP', color: 'warning' };

  return (
    <Box className="sentry-page-enter">
      <PageHeader
        eyebrow={useGlobalFinetuneMode ? 'Active Global Model' : 'Launch Workflow'}
        title={useGlobalFinetuneMode ? 'Finetune Active Global Model' : 'Create New Experiment'}
        subtitle={
          useGlobalFinetuneMode
            ? 'Train locally on your private dataset via DP-SGD and aggregate updates directly into the shared Active Global Model.'
            : 'Pick a one-click preset or customize the dataset and differential privacy budget for your isolated training run.'
        }
        icon={<ScienceIcon />}
      />

      {(error || message) && (
        <Alert
          severity={error || message.toLowerCase().includes('must') || message.toLowerCase().includes('required') || message.toLowerCase().includes('unable') ? 'error' : 'success'}
          sx={{ mb: 2.5 }}
          onClose={() => setMessage('')}
        >
          {error ? (typeof error === 'string' ? error : error.message || 'Unable to create experiment.') : message}
        </Alert>
      )}

      {useGlobalFinetuneMode ? (
        <Box component="form" onSubmit={submitFinetuneSession}>
          <Stack spacing={3}>
            <Alert severity="info" icon={<ShieldRoundedIcon />}>
              All clients finetune and aggregate weight updates directly into SentryFL&apos;s single <strong>Active Global Model</strong>. Your session configuration, uploaded round metrics, and MIA audit requests remain isolated to your account in <strong>Old Experiments</strong>.
            </Alert>

            <Panel
              title="Target Active Global Model"
              subtitle="All local finetuning rounds download from and aggregate into this global checkpoint."
              icon={<HubRoundedIcon />}
            >
              <Stack spacing={1.5}>
                <Stack direction={{ xs: 'column', sm: 'row' }} spacing={1} sx={{ justifyContent: 'space-between', alignItems: { sm: 'center' } }}>
                  <Typography variant="h6" fontWeight={800}>
                    {activeGlobalModel.name || activeGlobalModel.id}
                  </Typography>
                  <Chip size="small" color="success" label={`Active · Round ${activeGlobalModel.currentRound ?? 0}`} />
                </Stack>
                <Stack direction="row" spacing={1} useFlexGap sx={{ flexWrap: 'wrap' }}>
                  <Chip size="small" variant="outlined" label={`Dataset: ${activeGlobalModel.config?.dataset || 'SMD'}`} />
                  <Chip size="small" variant="outlined" label={`Architecture: ${MODEL_LABELS[activeGlobalModel.config?.model_type] || activeGlobalModel.config?.model_type || 'Patch-PLM'}`} />
                  <Chip size="small" variant="outlined" label={`DP ε = ${activeGlobalModel.config?.epsilon ?? 6}`} />
                  {activeGlobalModel.stats_summary?.stats_shared && activeGlobalModel.stats_summary?.latest_accuracy != null && (
                    <Chip
                      size="small"
                      color="primary"
                      variant="outlined"
                      label={`Val Acc ${(
                        Number(activeGlobalModel.stats_summary.latest_accuracy) <= 1
                          ? Number(activeGlobalModel.stats_summary.latest_accuracy) * 100
                          : Number(activeGlobalModel.stats_summary.latest_accuracy)
                      ).toFixed(1)}%`}
                    />
                  )}
                </Stack>
              </Stack>
            </Panel>

            <Panel
              title="Configure Your Finetuning Session"
              subtitle="Set how many sequential DP-SGD rounds to contribute to the Active Global Model."
              icon={<TuneRoundedIcon />}
            >
              <Stack spacing={2.25}>
                <TextField
                  label="Finetuning session name"
                  placeholder={`${currentUser?.username || 'client'} Local Finetune`}
                  size="small"
                  required
                  value={finetuneForm.sessionName}
                  onChange={(e) => setFinetuneForm((prev) => ({ ...prev, sessionName: e.target.value }))}
                  fullWidth
                />
                <Stack direction={{ xs: 'column', sm: 'row' }} spacing={2}>
                  <TextField
                    label="Finetuning rounds"
                    type="number"
                    size="small"
                    value={finetuneForm.additionalRounds}
                    onChange={(e) => setFinetuneForm((prev) => ({ ...prev, additionalRounds: Math.max(1, Math.min(50, Number(e.target.value) || 1)) }))}
                    slotProps={{ htmlInput: { min: 1, max: 50 } }}
                    fullWidth
                  />
                  <TextField
                    label="Local epochs per round"
                    type="number"
                    size="small"
                    value={finetuneForm.localEpochs}
                    onChange={(e) => setFinetuneForm((prev) => ({ ...prev, localEpochs: Math.max(1, Math.min(20, Number(e.target.value) || 1)) }))}
                    slotProps={{ htmlInput: { min: 1, max: 20 } }}
                    fullWidth
                  />
                </Stack>
                <Button
                  type="submit"
                  variant="contained"
                  size="large"
                  startIcon={<RocketLaunchRoundedIcon />}
                  disabled={status === 'loading'}
                  sx={{ alignSelf: 'flex-start' }}
                >
                  {status === 'loading' ? 'Preparing Finetuning Session…' : 'Start Finetuning on Active Global Model'}
                </Button>
              </Stack>
            </Panel>
          </Stack>
        </Box>
      ) : (
      <Box component="form" onSubmit={submit}>
        <Stack spacing={3}>
          {/* Selectable Quick Start Presets */}
          <Panel
            title="Quick Start Presets"
            subtitle="Choose a ready-made profile for low MIA leakage and calibrated predictions, or fine-tune below."
            icon={<AutoAwesomeRoundedIcon />}
          >
            <Box
              sx={{
                display: 'grid',
                gap: 2,
                gridTemplateColumns: { xs: '1fr', sm: 'repeat(2, 1fr)', xl: 'repeat(4, 1fr)' },
              }}
            >
              {PRESETS.map((preset) => {
                const selected = activePreset === preset.id;
                return (
                  <Card
                    key={preset.id}
                    sx={(theme) => {
                      const main = theme.palette[preset.accent]?.main || theme.palette.primary.main;
                      return {
                        height: '100%',
                        position: 'relative',
                        borderColor: selected ? main : theme.palette.divider,
                        bgcolor: selected
                          ? alpha(main, theme.sentry?.isDark ? 0.14 : 0.06)
                          : theme.sentry?.surfaceSubtle || '#f8fafc',
                        boxShadow: selected
                          ? `0 0 0 1.5px ${main}, 0 12px 26px -14px ${alpha(main, 0.45)}`
                          : 'none',
                        '&:hover': {
                          borderColor: alpha(main, 0.55),
                          transform: 'translateY(-2px)',
                        },
                      };
                    }}
                  >
                    <CardActionArea
                      onClick={() => applyPreset(preset)}
                      sx={{ p: 2, height: '100%', display: 'flex', flexDirection: 'column', alignItems: 'flex-start', justifyContent: 'space-between' }}
                    >
                      <Box sx={{ width: '100%' }}>
                        <Stack direction="row" sx={{ justifyContent: 'space-between', alignItems: 'center', mb: 1.5 }}>
                          <Box
                            sx={(theme) => {
                              const main = theme.palette[preset.accent]?.main || theme.palette.primary.main;
                              return {
                                width: 34,
                                height: 34,
                                borderRadius: '10px',
                                display: 'grid',
                                placeItems: 'center',
                                color: main,
                                bgcolor: alpha(main, theme.sentry?.isDark ? 0.18 : 0.12),
                                border: `1px solid ${alpha(main, 0.28)}`,
                                '& svg': { fontSize: 18 },
                              };
                            }}
                          >
                            {preset.icon}
                          </Box>
                          <Stack direction="row" spacing={0.5} sx={{ alignItems: 'center' }}>
                            <Chip size="small" label={preset.badge} color={preset.accent} />
                            {selected && <CheckCircleRoundedIcon color={preset.accent} sx={{ fontSize: 18 }} />}
                          </Stack>
                        </Stack>
                        <Typography variant="subtitle1" fontWeight={800} sx={{ lineHeight: 1.25 }}>
                          {preset.label}
                        </Typography>
                        <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mt: 0.75, lineHeight: 1.45 }}>
                          {preset.description}
                        </Typography>
                      </Box>

                      <Stack direction="row" spacing={0.75} useFlexGap sx={{ mt: 1.75, flexWrap: 'wrap' }}>
                        {preset.specs.map((spec) => (
                          <Chip
                            key={spec}
                            size="small"
                            variant="outlined"
                            label={spec}
                            sx={{ fontSize: '0.69rem', height: 22, fontFamily: (t) => t.sentry?.fontMono }}
                          />
                        ))}
                      </Stack>
                    </CardActionArea>
                  </Card>
                );
              })}
            </Box>
          </Panel>

          {/* Main 2-column Config + Live Summary */}
          <Box
            sx={{
              display: 'grid',
              gap: 3,
              gridTemplateColumns: { xs: '1fr', lg: 'minmax(0, 1fr) 310px' },
              alignItems: 'start',
            }}
          >
            <Stack spacing={3}>
              <Panel
                title="Experiment"
                subtitle="Give this isolated run a clear name for tracking rounds and MIA reports."
                icon={<ScienceIcon />}
              >
                <TextField
                  label="Experiment name"
                  required
                  size="small"
                  value={config.experiment.name}
                  onChange={(e) => setConfig(update(config, 'experiment', 'name', e.target.value))}
                  placeholder="e.g., SMD Edge Client Run"
                  fullWidth
                  helperText="Isolated to your account. Incomplete experiments automatically expire after 24 hours."
                />
              </Panel>

              <Panel
                title="Dataset and model"
                subtitle="Choose your telemetry schema and checkpoint initialization source."
                icon={<StorageRoundedIcon />}
              >
                <Stack direction={{ xs: 'column', sm: 'row' }} spacing={2}>
                  <TextField
                    select
                    size="small"
                    label="Dataset"
                    value={config.data.dataset}
                    onChange={(e) => {
                      const nextDs = e.target.value;
                      setConfig((prev) => ({
                        ...prev,
                        data: { ...prev.data, dataset: nextDs, window_size: nextDs === 'NSL-KDD' ? 1 : 16 },
                      }));
                    }}
                    fullWidth
                  >
                    <MenuItem value="SMD">SMD (Server Machine Telemetry)</MenuItem>
                    <MenuItem value="NSL-KDD">NSL-KDD (Network Intrusion)</MenuItem>
                  </TextField>
                  <TextField
                    select
                    size="small"
                    label="Data source"
                    value={config.data.data_source}
                    onChange={(e) => setConfig(update(config, 'data', 'data_source', e.target.value))}
                    helperText={config.data.data_source === 'synthetic' ? 'Generated baseline initialization — zero setup' : 'Real dataset files'}
                    fullWidth
                  >
                    <MenuItem value="synthetic">Demo (synthetic)</MenuItem>
                    <MenuItem value="real">Real dataset</MenuItem>
                  </TextField>
                </Stack>
                <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mt: 1.5 }}>
                  Model architecture defaults to <strong>Patch-PLM (LoRA GPT-2 — Recommended)</strong>. Advanced architecture options are available below.
                </Typography>
              </Panel>

              <Panel
                title="Training and federation"
                subtitle="Your training script runs all configured rounds sequentially on your private data, uploading weight updates automatically."
                icon={<HubRoundedIcon />}
              >
                <Box sx={{ display: 'grid', gap: 2, gridTemplateColumns: { xs: 'repeat(2, 1fr)', md: 'repeat(4, 1fr)' } }}>
                  {field('training', 'num_rounds', 'Training rounds')}
                  {field('training', 'local_epochs', 'Local epochs')}
                  {field('federated', 'num_clients', 'Clients')}
                  {field('federated', 'clients_per_round', 'Clients per round')}
                </Box>
              </Panel>

              <Panel
                title="Privacy and efficiency"
                subtitle="Configure differential privacy (DP-FedAvg) guarantees and INT8 quantization-aware training."
                icon={<LockRoundedIcon />}
              >
                <Stack spacing={2}>
                  <Stack direction={{ xs: 'column', sm: 'row' }} spacing={2} sx={{ alignItems: { sm: 'center' } }}>
                    <FormControlLabel
                      control={<Switch checked={config.privacy.enabled} onChange={(e) => setConfig(update(config, 'privacy', 'enabled', e.target.checked))} />}
                      label="Differential privacy (DP-FedAvg)"
                    />
                    <FormControlLabel
                      control={<Switch checked={config.optimization?.quantization_enabled ?? true} onChange={(e) => setConfig(update(config, 'optimization', 'quantization_enabled', e.target.checked))} />}
                      label="INT8 QAT"
                    />
                  </Stack>
                  <Stack direction={{ xs: 'column', sm: 'row' }} spacing={2}>
                    {field('privacy', 'epsilon', 'Epsilon (Privacy budget)')}
                    {field('privacy', 'clip_norm', 'DP clip norm')}
                  </Stack>
                </Stack>
              </Panel>

              <Accordion defaultExpanded={false}>
                <AccordionSummary expandIcon={<ExpandMoreIcon />}>
                  <Stack direction="row" spacing={1.25} sx={{ alignItems: 'center' }}>
                    <TuneRoundedIcon color="primary" sx={{ fontSize: 20 }} />
                    <Typography fontWeight={700}>Advanced Research Settings (Optional)</Typography>
                  </Stack>
                </AccordionSummary>
                <AccordionDetails>
                  <Stack spacing={2.5}>
                    <Box sx={{ display: 'grid', gap: 2, gridTemplateColumns: { xs: '1fr', sm: 'repeat(2, 1fr)' } }}>
                      <TextField
                        select
                        size="small"
                        label="Model architecture"
                        value={config.model.model_type}
                        onChange={(e) => setConfig(update(config, 'model', 'model_type', e.target.value))}
                        fullWidth
                      >
                        {MODEL_OPTIONS.map((opt) => (
                          <MenuItem key={opt.value} value={opt.value}>{opt.label}</MenuItem>
                        ))}
                      </TextField>
                      <TextField
                        select
                        size="small"
                        label="Training workflow"
                        value={config.workflow_mode}
                        onChange={(e) => setConfig({ ...config, workflow_mode: e.target.value })}
                        fullWidth
                      >
                        <MenuItem value="sentryfl">SentryFL workflow (privacy + efficiency)</MenuItem>
                        <MenuItem value="standard_fedavg">Standard FedAvg baseline (no DP/ADMS)</MenuItem>
                      </TextField>
                      <TextField
                        select
                        size="small"
                        label="Client update flow"
                        value={config.federated.aggregation_flow}
                        onChange={(e) => setConfig(update(config, 'federated', 'aggregation_flow', e.target.value))}
                        fullWidth
                      >
                        <MenuItem value="sequential_fedavg">Sequential client upload + FedAvg</MenuItem>
                        <MenuItem value="standard_fedavg">Round-based standard FedAvg</MenuItem>
                      </TextField>
                      <TextField
                        select
                        size="small"
                        label="Aggregation"
                        value={config.federated.aggregation}
                        onChange={(e) => setConfig(update(config, 'federated', 'aggregation', e.target.value))}
                        fullWidth
                      >
                        <MenuItem value="fedavg">FedAvg</MenuItem>
                        <MenuItem value="trimmed_mean">Trimmed mean (Byzantine-robust)</MenuItem>
                      </TextField>
                    </Box>

                    <Box sx={{ display: 'grid', gap: 2, gridTemplateColumns: { xs: 'repeat(2, 1fr)', md: 'repeat(4, 1fr)' } }}>
                      {field('data', 'window_size', 'Window size')}
                      {field('data', 'stride', 'Stride')}
                      <TextField
                        size="small"
                        label="Train sample cap"
                        type="number"
                        value={config.data.max_train_rows}
                        onChange={(e) => setConfig(update(config, 'data', 'max_train_rows', Number(e.target.value)))}
                        slotProps={{ htmlInput: { min: 1000 } }}
                        fullWidth
                      />
                      <TextField
                        size="small"
                        label="Test sample cap"
                        type="number"
                        value={config.data.max_test_rows}
                        onChange={(e) => setConfig(update(config, 'data', 'max_test_rows', Number(e.target.value)))}
                        slotProps={{ htmlInput: { min: 200 } }}
                        fullWidth
                      />
                    </Box>

                    <Box sx={{ display: 'grid', gap: 2, gridTemplateColumns: { xs: 'repeat(2, 1fr)', md: 'repeat(4, 1fr)' } }}>
                      {field('training', 'batch_size', 'Batch size')}
                      {field('training', 'learning_rate', 'Learning rate')}
                      {field('model', 'hidden_dim', 'Hidden dimension')}
                      {field('model', 'dropout', 'Dropout')}
                    </Box>

                    <Box sx={{ display: 'grid', gap: 2, gridTemplateColumns: { xs: 'repeat(2, 1fr)', md: 'repeat(4, 1fr)' } }}>
                      {field('experiment', 'seed', 'Random seed')}
                      {field('privacy', 'delta', 'Delta')}
                      {field('parameter_efficiency', 'selection_ratio', 'ADMS selection ratio')}
                      <TextField
                        select
                        size="small"
                        label="Partition strategy"
                        value={config.federated.partition_strategy === 'non_iid' ? 'non-iid' : config.federated.partition_strategy}
                        onChange={(e) => setConfig(update(config, 'federated', 'partition_strategy', e.target.value))}
                        fullWidth
                      >
                        <MenuItem value="iid">IID</MenuItem>
                        <MenuItem value="non-iid">Non-IID</MenuItem>
                      </TextField>
                    </Box>
                  </Stack>
                </AccordionDetails>
              </Accordion>
            </Stack>

            {/* Sticky Live Configuration Summary Card */}
            <Box sx={{ position: { lg: 'sticky' }, top: { lg: 84 } }}>
              <Panel
                title="Run Summary"
                subtitle="Live preview before launch"
                icon={<RocketLaunchRoundedIcon />}
              >
                <Stack spacing={1.75}>
                  <Stack direction="row" sx={{ justifyContent: 'space-between', alignItems: 'center' }}>
                    <Typography variant="caption" color="text.secondary" fontWeight={700}>PRIVACY POSTURE</Typography>
                    <Chip size="small" label={privacyTier.label} color={privacyTier.color} />
                  </Stack>
                  <Divider />
                  {[
                    ['Dataset', `${config.data.dataset} (${config.data.data_source})`],
                    ['Architecture', MODEL_LABELS[config.model.model_type] || config.model.model_type],
                    ['Schedule', `${config.training.num_rounds} rounds × ${config.training.local_epochs} epochs`],
                    ['DP Budget', config.privacy.enabled ? `ε = ${config.privacy.epsilon} · clip ${config.privacy.clip_norm}` : 'Off'],
                    ['Quantization', config.optimization.quantization_enabled ? 'INT8 QAT enabled' : 'FP32'],
                    ['Retention', '24h TTL if incomplete'],
                  ].map(([k, v]) => (
                    <Stack key={k} direction="row" sx={{ justifyContent: 'space-between', alignItems: 'center', gap: 1 }}>
                      <Typography variant="caption" color="text.secondary">{k}</Typography>
                      <Typography variant="caption" fontWeight={700} sx={{ fontFamily: (t) => t.sentry?.fontMono, textAlign: 'right' }}>
                        {v}
                      </Typography>
                    </Stack>
                  ))}
                  <Divider />
                  <Stack spacing={1.25}>
                    <Button
                      type="submit"
                      variant="contained"
                      size="large"
                      fullWidth
                      startIcon={<RocketLaunchRoundedIcon />}
                      disabled={status === 'loading'}
                    >
                      {status === 'loading' ? 'Starting...' : 'Start experiment'}
                    </Button>
                    <Button
                      type="button"
                      variant="outlined"
                      size="small"
                      fullWidth
                      onClick={applyDemoPreset}
                    >
                      Load 5-Round Demo Preset
                    </Button>
                  </Stack>
                </Stack>
              </Panel>
            </Box>
          </Box>
        </Stack>
      </Box>
      )}
    </Box>
  );
};

export default NewExperiment;
