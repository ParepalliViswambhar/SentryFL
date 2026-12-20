/**
 * New Experiment Page Component
 * 
 * Form for creating and configuring new federated learning experiments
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
  Chip,
  Divider,
  FormControlLabel,
  MenuItem,
  Paper,
  Stack,
  Switch,
  TextField,
  Typography,
} from '@mui/material';
import ExpandMoreIcon from '@mui/icons-material/ExpandMore';
import { createExperiment, selectExperimentsError, selectExperimentsStatus } from '../store/slices/experimentsSlice';
import apiClient from '../api/client';
import ScienceIcon from '@mui/icons-material/Science';
import { PageHeader } from '../components/ui';

const MODEL_OPTIONS = [
  { value: 'patch_plm', label: 'Patch-PLM (LoRA GPT-2 — Recommended)' },
  { value: 'gpt2', label: 'GPT-2 Anomaly Detector (Full PLM)' },
  { value: 'window_vae', label: 'Window VAE (Probabilistic Autoencoder)' },
  { value: 'student_lstm', label: 'Student LSTM (Lightweight Edge)' },
];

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
    description: 'Patch-PLM on SMD with remote DP-FedAvg (LOW MIA <= 0.55)',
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
    description: 'Real SMD 28-client simulation with Patch-PLM & INT8 QAT',
    patch: {
      defaultName: 'PeFAD-Beating SMD Patch-PLM',
      data: { dataset: 'SMD', data_source: 'real', window_size: 16, max_train_rows: 2000, max_test_rows: 1000 },
      model: { model_type: 'patch_plm' },
      training: { num_rounds: 5, local_epochs: 3, batch_size: 32, learning_rate: 0.001 },
      federated: { federation_mode: 'simulated', num_clients: 28, clients_per_round: 28, aggregation: 'fedavg' },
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
    description: 'Lightweight Student LSTM for quick local finetuning',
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
    description: 'Strong DP budget (epsilon=4, clip=0.025) for sensitive telemetry',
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
  federation_mode: config.federated.federation_mode || 'remote',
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
  const [config, setConfig] = useState(defaultConfig);
  const [activePreset, setActivePreset] = useState('');
  const [templates, setTemplates] = useState([]);
  const [template, setTemplate] = useState('');
  const [message, setMessage] = useState('');
  useEffect(() => { apiClient.get('/configs').then(({ data }) => setTemplates(Array.isArray(data) ? data : data.configs || [])).catch(() => {}); }, []);
  const field = (section, name, label, type = 'number') => <TextField label={label} type={type} value={config[section][name]} onChange={(event) => setConfig(update(config, section, name, type === 'number' ? Number(event.target.value) : event.target.value))} slotProps={type === 'number' ? { htmlInput: { min: 0, step: 'any' } } : undefined} fullWidth />;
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
      federated: { ...prev.federated, ...(p.federated || {}) },
      privacy: { ...prev.privacy, ...(p.privacy || {}) },
      parameter_efficiency: { ...prev.parameter_efficiency, ...(p.parameter_efficiency || {}) },
      optimization: { ...prev.optimization, ...(p.optimization || {}) },
      workflow_mode: p.workflow_mode || prev.workflow_mode,
    }));
    setMessage(`Loaded "${preset.label}" preset.`);
  };
  const loadTemplate = async (event) => {
    const selected = templates.find((item) => (item.id || item.name) === event.target.value);
    if (selected) {
      if (selected.ui_config) {
        setConfig(selected.ui_config);
      } else if (selected.config?.ui_config) {
        setConfig(selected.config.ui_config);
      } else {
        setConfig({
          ...defaultConfig,
          experiment: { ...defaultConfig.experiment, name: selected.name || '' },
          data: {
            ...defaultConfig.data,
            dataset: /nsl/i.test(selected.dataset || '') ? 'NSL-KDD' : 'SMD',
            data_source: selected.data_source || defaultConfig.data.data_source,
            window_size: selected.model_params?.window_size ?? (/nsl/i.test(selected.dataset || '') ? 1 : 16),
            max_train_rows: selected.max_train_rows || defaultConfig.data.max_train_rows,
            max_test_rows: selected.max_test_rows || defaultConfig.data.max_test_rows,
          },
          model: {
            ...defaultConfig.model,
            model_type: selected.model_type || defaultConfig.model.model_type,
          },
          training: {
            ...defaultConfig.training,
            num_rounds: selected.num_rounds || defaultConfig.training.num_rounds,
            local_epochs: selected.local_epochs || defaultConfig.training.local_epochs,
            batch_size: selected.batch_size || defaultConfig.training.batch_size,
            learning_rate: selected.learning_rate || defaultConfig.training.learning_rate,
          },
          federated: {
            ...defaultConfig.federated,
            num_clients: selected.num_clients || defaultConfig.federated.num_clients,
            clients_per_round: selected.clients_per_round || defaultConfig.federated.clients_per_round,
            partition_strategy: selected.data_split || defaultConfig.federated.partition_strategy,
            federation_mode: selected.federation_mode || defaultConfig.federated.federation_mode,
          },
          privacy: {
            ...defaultConfig.privacy,
            epsilon: selected.epsilon ?? defaultConfig.privacy.epsilon,
            delta: selected.delta ?? defaultConfig.privacy.delta,
            clip_norm: selected.clip_norm ?? defaultConfig.privacy.clip_norm,
          },
        });
      }
    }
    setTemplate(event.target.value);
  };
  const saveTemplate = async () => {
    if (!config.experiment.name.trim()) { setMessage('Add an experiment name before saving a template.'); return; }
    try {
      const apiCfg = toApiConfig(config);
      const { experiment_name, ...rest } = apiCfg;
      const { data } = await apiClient.post('/configs', {
        ...rest,
        name: config.experiment.name.trim(),
        ui_config: config,
        is_public: true,
      });
      if (data?.config) {
        setTemplates((prev) => [data.config, ...prev]);
        setTemplate(data.config.id);
      }
      setMessage('Configuration template saved to PostgreSQL.');
    } catch (err) {
      setMessage(err.response?.data?.message || 'Unable to save configuration template.');
    }
  };
  const deleteTemplate = async () => {
    if (!template) return;
    try {
      await apiClient.delete(`/configs/${template}`);
      setTemplates((prev) => prev.filter((item) => item.id !== template));
      setTemplate('');
      setMessage('Saved configuration template removed.');
    } catch (err) {
      setMessage(err.response?.data?.message || 'Unable to delete configuration template.');
    }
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
      model: {
        ...prev.model,
        hidden_dim: 128,
      },
      training: {
        ...prev.training,
        num_rounds: 5,
        local_epochs: 1,
        batch_size: 16,
      },
      federated: {
        ...prev.federated,
        num_clients: 3,
        clients_per_round: prev.federated.federation_mode === 'remote' ? 1 : 3,
      },
    }));
    setMessage('Loaded 5-round quick demo preset (3 clients, hidden_dim=128).');
  };

  const isRemote = (config.federated.federation_mode || 'remote') === 'remote';

  return (
    <Box>
      <PageHeader
        title="Create New Experiment"
        subtitle="Pick a one-click preset or customize the dataset, model architecture, and differential privacy budget."
        icon={<ScienceIcon />}
      />
      {(error || message) && <Alert severity={error || message.toLowerCase().includes('must') || message.toLowerCase().includes('unable') ? 'error' : 'success'} sx={{ mb: 2 }}>{error ? (typeof error === 'string' ? error : error.message || 'Unable to create experiment.') : message}</Alert>}
      <Paper component="form" onSubmit={submit} sx={{ p: { xs: 2, md: 3 } }}><Stack spacing={3}>
        <Box>
          <Typography variant="h6">Quick Start Presets</Typography>
          <Typography variant="body2" color="text.secondary" sx={{ mb: 1.5 }}>
            Choose a ready-made profile for low MIA leakage and calibrated predictions, or fine-tune below.
          </Typography>
          <Stack direction={{ xs: 'column', sm: 'row' }} spacing={1.5} useFlexGap sx={{ flexWrap: 'wrap' }}>
            {PRESETS.map((preset) => (
              <Button
                key={preset.id}
                type="button"
                variant={activePreset === preset.id ? 'contained' : 'outlined'}
                onClick={() => applyPreset(preset)}
                sx={{ flex: '1 1 210px', textAlign: 'left', justifyContent: 'flex-start', py: 1.25, px: 1.5, textTransform: 'none' }}
              >
                <Box>
                  <Stack direction="row" spacing={1} sx={{ alignItems: 'center', mb: 0.25 }}>
                    <Typography variant="subtitle2" fontWeight={700}>{preset.label}</Typography>
                    <Chip size="small" label={preset.badge} color={activePreset === preset.id ? 'default' : 'primary'} variant="outlined" />
                  </Stack>
                  <Typography variant="caption" color={activePreset === preset.id ? 'inherit' : 'text.secondary'} display="block">
                    {preset.description}
                  </Typography>
                </Box>
              </Button>
            ))}
          </Stack>
        </Box>

        <Stack direction={{ xs: 'column', sm: 'row' }} spacing={1.5} sx={{ alignItems: { sm: 'flex-start' } }}>
          <TextField select fullWidth label="Load saved configuration" value={template} onChange={loadTemplate} helperText="Optional"><MenuItem value="">Start from defaults</MenuItem>{templates.map((item) => <MenuItem key={item.id || item.name} value={item.id || item.name}>{item.name || item.id}</MenuItem>)}</TextField>
          {template && templates.some((item) => item.id === template) && (
            <Button type="button" variant="outlined" color="error" onClick={deleteTemplate} sx={{ mt: { sm: 0.5 }, whiteSpace: 'nowrap', flexShrink: 0 }}>
              Delete template
            </Button>
          )}
        </Stack>

        <Box>
          <Typography variant="h6">Experiment</Typography>
          <Divider sx={{ my: 1 }} />
          <Stack direction={{ xs: 'column', sm: 'row' }} spacing={2}>
            <TextField label="Experiment name" required value={config.experiment.name} onChange={(e) => setConfig(update(config, 'experiment', 'name', e.target.value))} placeholder="e.g., SMD Edge Client Run" fullWidth />
            <TextField
              select
              label="Federation topology"
              value={config.federated.federation_mode || 'remote'}
              onChange={(e) => setConfig(update(config, 'federated', 'federation_mode', e.target.value))}
              helperText={isRemote ? 'Clients download this model, train locally, and upload updates.' : 'Server simulates bounded client rounds in-process.'}
              fullWidth
            >
              <MenuItem value="remote">Collaborative Remote Clients (Recommended)</MenuItem>
              <MenuItem value="simulated">In-Process Benchmark Simulator</MenuItem>
            </TextField>
          </Stack>
        </Box>

        <Box>
          <Typography variant="h6">Dataset and model</Typography>
          <Divider sx={{ my: 1 }} />
          <Stack direction={{ xs: 'column', sm: 'row' }} spacing={2}>
            <TextField
              select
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
              label="Model architecture"
              value={config.model.model_type}
              onChange={(e) => setConfig(update(config, 'model', 'model_type', e.target.value))}
              fullWidth
            >
              {MODEL_OPTIONS.map((opt) => (
                <MenuItem key={opt.value} value={opt.value}>{opt.label}</MenuItem>
              ))}
            </TextField>
            <TextField select label="Data source" value={config.data.data_source} onChange={(e) => setConfig(update(config, 'data', 'data_source', e.target.value))} helperText={config.data.data_source === 'synthetic' ? 'Generated demo data — zero setup' : 'Real dataset files'} fullWidth>
              <MenuItem value="synthetic">Demo (synthetic)</MenuItem>
              <MenuItem value="real">Real dataset</MenuItem>
            </TextField>
          </Stack>
        </Box>

        <Box>
          <Typography variant="h6">Training and federation</Typography>
          <Divider sx={{ my: 1 }} />
          <Stack direction={{ xs: 'column', sm: 'row' }} spacing={2}>
            {field('training', 'num_rounds', 'Training rounds')}
            {field('training', 'local_epochs', 'Local epochs')}
            {field('federated', 'num_clients', 'Clients')}
            {field('federated', 'clients_per_round', 'Clients per round')}
          </Stack>
          <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mt: 1 }}>
            {isRemote
              ? 'Remote collaborative clients connect at any time, run local DP-SGD epochs, and optionally hide training metrics.'
              : `Bounded simulator: ${config.federated.num_clients} clients receive separate dataset shards across rounds.`}
          </Typography>
        </Box>

        <Box>
          <Typography variant="h6">Privacy and efficiency</Typography>
          <Divider sx={{ my: 1 }} />
          <Stack direction={{ xs: 'column', sm: 'row' }} spacing={2} sx={{ alignItems: 'center' }}>
            <FormControlLabel control={<Switch checked={config.privacy.enabled} onChange={(e) => setConfig(update(config, 'privacy', 'enabled', e.target.checked))} />} label="Differential privacy (DP-FedAvg)" />
            <FormControlLabel control={<Switch checked={config.optimization?.quantization_enabled ?? true} onChange={(e) => setConfig(update(config, 'optimization', 'quantization_enabled', e.target.checked))} />} label="INT8 QAT" />
            {field('privacy', 'epsilon', 'Epsilon (Privacy budget)')}
            {field('privacy', 'clip_norm', 'DP clip norm')}
          </Stack>
        </Box>

        <Accordion defaultExpanded={false} variant="outlined" sx={{ borderRadius: 1.5, '&:before': { display: 'none' } }}>
          <AccordionSummary expandIcon={<ExpandMoreIcon />}>
            <Typography fontWeight={600}>Advanced Research Settings (Optional)</Typography>
          </AccordionSummary>
          <AccordionDetails>
            <Stack spacing={2.5}>
              <Stack direction={{ xs: 'column', sm: 'row' }} spacing={2}>
                <TextField select label="Training workflow" value={config.workflow_mode} onChange={(e) => setConfig({ ...config, workflow_mode: e.target.value })} fullWidth>
                  <MenuItem value="sentryfl">SentryFL workflow (privacy + efficiency)</MenuItem>
                  <MenuItem value="standard_fedavg">Standard FedAvg baseline (no DP/ADMS)</MenuItem>
                </TextField>
                <TextField select label="Client update flow" value={config.federated.aggregation_flow} onChange={(e) => setConfig(update(config, 'federated', 'aggregation_flow', e.target.value))} fullWidth>
                  <MenuItem value="sequential_fedavg">Sequential client upload + FedAvg</MenuItem>
                  <MenuItem value="standard_fedavg">Round-based standard FedAvg</MenuItem>
                </TextField>
                <TextField select label="Aggregation" value={config.federated.aggregation} onChange={(e) => setConfig(update(config, 'federated', 'aggregation', e.target.value))} fullWidth>
                  <MenuItem value="fedavg">FedAvg</MenuItem>
                  <MenuItem value="trimmed_mean">Trimmed mean (Byzantine-robust)</MenuItem>
                </TextField>
              </Stack>

              <Stack direction={{ xs: 'column', sm: 'row' }} spacing={2}>
                {field('data', 'window_size', 'Window size')}
                {field('data', 'stride', 'Stride')}
                <TextField label="Train sample cap" type="number" value={config.data.max_train_rows} onChange={(e) => setConfig(update(config, 'data', 'max_train_rows', Number(e.target.value)))} slotProps={{ htmlInput: { min: 1000 } }} fullWidth />
                <TextField label="Test sample cap" type="number" value={config.data.max_test_rows} onChange={(e) => setConfig(update(config, 'data', 'max_test_rows', Number(e.target.value)))} slotProps={{ htmlInput: { min: 200 } }} fullWidth />
              </Stack>

              <Stack direction={{ xs: 'column', sm: 'row' }} spacing={2}>
                {field('training', 'batch_size', 'Batch size')}
                {field('training', 'learning_rate', 'Learning rate')}
                {field('model', 'hidden_dim', 'Hidden dimension')}
                {field('model', 'dropout', 'Dropout')}
              </Stack>

              <Stack direction={{ xs: 'column', sm: 'row' }} spacing={2}>
                {field('experiment', 'seed', 'Random seed')}
                {field('privacy', 'delta', 'Delta')}
                {field('parameter_efficiency', 'selection_ratio', 'ADMS selection ratio')}
                <TextField select label="Partition strategy" value={config.federated.partition_strategy === 'non_iid' ? 'non-iid' : config.federated.partition_strategy} onChange={(e) => setConfig(update(config, 'federated', 'partition_strategy', e.target.value))} fullWidth>
                  <MenuItem value="iid">IID</MenuItem>
                  <MenuItem value="non-iid">Non-IID</MenuItem>
                </TextField>
              </Stack>

              {!isRemote && (
                <Stack direction={{ xs: 'column', sm: 'row' }} spacing={2}>
                  <TextField select label="Client data mode" value={config.federated.client_data_mode} onChange={(e) => setConfig(update(config, 'federated', 'client_data_mode', e.target.value))} fullWidth>
                    <MenuItem value="redundant">Redundant synthetic shards</MenuItem>
                    <MenuItem value="disjoint">Disjoint shards</MenuItem>
                  </TextField>
                  {field('federated', 'client_overlap_ratio', 'Overlap ratio')}
                </Stack>
              )}
            </Stack>
          </AccordionDetails>
        </Accordion>

        <Stack direction={{ xs: 'column', sm: 'row' }} spacing={1.5} sx={{ justifyContent: 'space-between', alignItems: { sm: 'center' } }}>
          <Stack direction="row" spacing={1} useFlexGap sx={{ flexWrap: 'wrap' }}>
            <Button type="button" onClick={saveTemplate}>Save template</Button>
            <Button type="button" variant="outlined" onClick={applyDemoPreset}>Load 5-Round Demo Preset</Button>
          </Stack>
          <Button type="submit" variant="contained" disabled={status === 'loading'}>{status === 'loading' ? 'Starting...' : 'Start experiment'}</Button>
        </Stack>
      </Stack></Paper>
    </Box>
  );
};

export default NewExperiment;
