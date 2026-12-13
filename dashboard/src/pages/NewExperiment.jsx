/**
 * New Experiment Page Component
 * 
 * Form for creating and configuring new federated learning experiments
 */

import { useEffect, useState } from 'react';
import { useDispatch, useSelector } from 'react-redux';
import { useNavigate } from 'react-router-dom';
import { Box, Typography, Paper, TextField, MenuItem, Button, Stack, Alert, Divider, FormControlLabel, Switch } from '@mui/material';
import { createExperiment, selectExperimentsError, selectExperimentsStatus } from '../store/slices/experimentsSlice';
import apiClient from '../api/client';
import ScienceIcon from '@mui/icons-material/Science';
import { PageHeader } from '../components/ui';

const defaultConfig = { experiment: { name: '', seed: 42 }, data: { dataset: 'SMD', data_source: 'synthetic', window_size: 100, stride: 1, max_train_rows: 1000, max_test_rows: 200 }, model: { backbone: 'gpt2', hidden_dim: 128, dropout: 0.1 }, training: { num_rounds: 3, local_epochs: 5, batch_size: 32, learning_rate: 0.001 }, federated: { num_clients: 3, clients_per_round: 1, partition_strategy: 'iid', client_data_mode: 'redundant', client_overlap_ratio: 0.5, aggregation: 'fedavg', aggregation_flow: 'sequential_fedavg', federation_mode: 'remote' }, privacy: { enabled: true, epsilon: 1, delta: 0.00001 }, parameter_efficiency: { adms_enabled: true, selection_ratio: 0.05 }, optimization: { quantization_enabled: true }, workflow_mode: 'sentryfl' };
const update = (config, section, field, value) => ({ ...config, [section]: { ...config[section], [field]: value } });
const toApiConfig = (config) => ({
  model_type: 'autoencoder',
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
  workflow_mode: config.workflow_mode,
  federation_mode: config.federated.federation_mode || 'remote',
  clip_norm: (config.federated.federation_mode || 'remote') === 'remote' ? 1.0 : 0.01,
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
            max_train_rows: selected.max_train_rows || defaultConfig.data.max_train_rows,
            max_test_rows: selected.max_test_rows || defaultConfig.data.max_test_rows,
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
        window_size: 100,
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

  return (
    <Box>
      <PageHeader
        title="Create New Experiment"
        subtitle="Declare the dataset, protocol, privacy scope, and resource budget before starting."
        icon={<ScienceIcon />}
      />
      {(error || message) && <Alert severity={error || message.toLowerCase().includes('must') || message.toLowerCase().includes('unable') ? 'error' : 'success'} sx={{ mb: 2 }}>{error ? (typeof error === 'string' ? error : error.message || 'Unable to create experiment.') : message}</Alert>}
      <Paper component="form" onSubmit={submit} sx={{ p: { xs: 2, md: 3 } }}><Stack spacing={3}>
        <Stack direction={{ xs: 'column', sm: 'row' }} spacing={1.5} sx={{ alignItems: { sm: 'flex-start' } }}>
          <TextField select fullWidth label="Load saved configuration" value={template} onChange={loadTemplate} helperText="Optional"><MenuItem value="">Start from defaults</MenuItem>{templates.map((item) => <MenuItem key={item.id || item.name} value={item.id || item.name}>{item.name || item.id}</MenuItem>)}</TextField>
          {template && templates.some((item) => item.id === template) && (
            <Button type="button" variant="outlined" color="error" onClick={deleteTemplate} sx={{ mt: { sm: 0.5 }, whiteSpace: 'nowrap', flexShrink: 0 }}>
              Delete template
            </Button>
          )}
        </Stack>
        <Box><Typography variant="h6">Experiment</Typography><Divider sx={{ my: 1 }} /><Stack direction={{ xs: 'column', sm: 'row' }} spacing={2}><TextField label="Experiment name" required value={config.experiment.name} onChange={(e) => setConfig(update(config, 'experiment', 'name', e.target.value))} fullWidth />{field('experiment', 'seed', 'Random seed')}</Stack></Box>
        <Box><Typography variant="h6">Workflow comparison</Typography><Divider sx={{ my: 1 }} /><TextField select label="Federation topology" value={config.federated.federation_mode || 'remote'} onChange={(e) => setConfig(update(config, 'federated', 'federation_mode', e.target.value))} helperText="Remote collaborative mode initializes the global model and waits for external clients to download, use/finetune locally, and upload updates." fullWidth sx={{ mb: 2 }}><MenuItem value="remote">Collaborative Remote Clients (Download -&gt; Local Use/Finetune -&gt; Upload &amp; Aggregate)</MenuItem><MenuItem value="simulated">In-Process Benchmark Simulator (Server runs synthetic client rounds)</MenuItem></TextField><TextField select label="Training workflow" value={config.workflow_mode} onChange={(e) => setConfig({ ...config, workflow_mode: e.target.value })} helperText="Run both modes on the same bounded dataset to compare performance and MIA." fullWidth><MenuItem value="sentryfl">SentryFL workflow (privacy + efficiency)</MenuItem><MenuItem value="standard_fedavg">Standard FedAvg baseline (without SentryFL workflow)</MenuItem></TextField><TextField select label="Client update flow" value={config.federated.aggregation_flow} onChange={(e) => setConfig(update(config, 'federated', 'aggregation_flow', e.target.value))} helperText="Sequential mode applies FedAvg after each client upload; the next client downloads the new global weights." fullWidth sx={{ mt: 2 }}><MenuItem value="sequential_fedavg">Sequential client upload + FedAvg</MenuItem><MenuItem value="standard_fedavg">Round-based standard FedAvg</MenuItem></TextField></Box>
        <Box><Typography variant="h6">Dataset and model</Typography><Divider sx={{ my: 1 }} /><Stack direction={{ xs: 'column', sm: 'row' }} spacing={2}><TextField select label="Dataset" value={config.data.dataset} onChange={(e) => setConfig(update(config, 'data', 'dataset', e.target.value))} fullWidth><MenuItem value="SMD">SMD</MenuItem><MenuItem value="NSL-KDD">NSL-KDD</MenuItem></TextField><TextField select label="Data source" value={config.data.data_source} onChange={(e) => setConfig(update(config, 'data', 'data_source', e.target.value))} helperText={config.data.data_source === 'synthetic' ? 'Generated demo data — runs with zero setup' : 'Requires downloaded dataset files'} fullWidth><MenuItem value="synthetic">Demo (synthetic)</MenuItem><MenuItem value="real">Real dataset</MenuItem></TextField>{field('data', 'window_size', 'Window size')}{field('data', 'stride', 'Stride')}</Stack><Stack direction={{ xs: 'column', sm: 'row' }} spacing={2} mt={2}><TextField label="Train sample cap" type="number" value={config.data.max_train_rows} onChange={(e) => setConfig(update(config, 'data', 'max_train_rows', Number(e.target.value)))} slotProps={{ htmlInput: { min: 1000 } }} helperText="Minimum 1000 rows; capped to keep client simulation light" fullWidth /> <TextField label="Test sample cap" type="number" value={config.data.max_test_rows} onChange={(e) => setConfig(update(config, 'data', 'max_test_rows', Number(e.target.value)))} slotProps={{ htmlInput: { min: 200 } }} helperText="Minimum 200 rows" fullWidth /><TextField label="Backbone" value="gpt2" helperText="Fixed by the research workflow" InputProps={{ readOnly: true }} fullWidth />{field('model', 'hidden_dim', 'Hidden dimension')}{field('model', 'dropout', 'Dropout')}</Stack></Box>
        <Box><Typography variant="h6">Training and federation</Typography><Divider sx={{ my: 1 }} /><Stack direction={{ xs: 'column', sm: 'row' }} spacing={2}>{field('training', 'num_rounds', 'Training rounds')}{field('training', 'local_epochs', 'Local epochs')}{field('training', 'batch_size', 'Batch size')}{field('training', 'learning_rate', 'Learning rate')}</Stack><Stack direction={{ xs: 'column', sm: 'row' }} spacing={2} mt={2}>{field('federated', 'num_clients', 'Clients')}{field('federated', 'clients_per_round', 'Clients per round')}<Typography variant="body2" color="text.secondary">Bounded simulator: 20–30 clients receive separate dataset shards.</Typography><TextField select label="Client data mode" value={config.federated.client_data_mode} onChange={(e) => setConfig(update(config, 'federated', 'client_data_mode', e.target.value))} helperText="Redundant mode overlaps synthetic windows between clients" fullWidth><MenuItem value="redundant">Redundant synthetic shards</MenuItem><MenuItem value="disjoint">Disjoint shards</MenuItem></TextField>{field('federated', 'client_overlap_ratio', 'Overlap ratio')}<TextField select label="Partition strategy" value={config.federated.partition_strategy === 'non_iid' ? 'non-iid' : config.federated.partition_strategy} onChange={(e) => setConfig(update(config, 'federated', 'partition_strategy', e.target.value))} fullWidth><MenuItem value="iid">IID</MenuItem><MenuItem value="non-iid">Non-IID</MenuItem></TextField><TextField select label="Aggregation" value={config.federated.aggregation} onChange={(e) => setConfig(update(config, 'federated', 'aggregation', e.target.value))} fullWidth><MenuItem value="fedavg">FedAvg</MenuItem><MenuItem value="trimmed_mean">Trimmed mean</MenuItem></TextField></Stack></Box>
        <Box><Typography variant="h6">Privacy and efficiency</Typography><Divider sx={{ my: 1 }} /><Stack direction={{ xs: 'column', sm: 'row' }} spacing={2} sx={{ alignItems: 'center' }}><FormControlLabel control={<Switch checked={config.privacy.enabled} onChange={(e) => setConfig(update(config, 'privacy', 'enabled', e.target.checked))} />} label="Differential privacy" /><FormControlLabel control={<Switch checked={config.optimization?.quantization_enabled ?? true} onChange={(e) => setConfig(update(config, 'optimization', 'quantization_enabled', e.target.checked))} />} label="INT8 QAT" />{field('privacy', 'epsilon', 'Epsilon')}{field('privacy', 'delta', 'Delta')}{field('parameter_efficiency', 'selection_ratio', 'ADMS selection ratio')}</Stack></Box>
        <Stack direction={{ xs: 'column', sm: 'row' }} spacing={1.5} sx={{ justifyContent: 'space-between', alignItems: { sm: 'center' } }}>
          <Stack direction="row" spacing={1} flexWrap="wrap" useFlexGap>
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
