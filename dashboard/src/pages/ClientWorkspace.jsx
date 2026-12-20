import { useCallback, useEffect, useMemo, useState } from 'react';
import { useDispatch, useSelector } from 'react-redux';
import { useNavigate, useSearchParams } from 'react-router-dom';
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
  CircularProgress,
  Divider,
  FormControlLabel,
  InputAdornment,
  LinearProgress,
  Stack,
  Switch,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  TextField,
  Typography,
} from '@mui/material';
import { alpha } from '@mui/material/styles';
import ArrowBackRoundedIcon from '@mui/icons-material/ArrowBackRounded';
import AddRoundedIcon from '@mui/icons-material/AddRounded';
import DeviceHubRoundedIcon from '@mui/icons-material/DeviceHubRounded';
import CloudUploadRoundedIcon from '@mui/icons-material/CloudUploadRounded';
import DeleteOutlineRoundedIcon from '@mui/icons-material/DeleteOutlineRounded';
import DownloadRoundedIcon from '@mui/icons-material/DownloadRounded';
import ExpandMoreRoundedIcon from '@mui/icons-material/ExpandMoreRounded';
import ShieldRoundedIcon from '@mui/icons-material/ShieldRounded';
import CheckCircleRoundedIcon from '@mui/icons-material/CheckCircleRounded';
import TerminalRoundedIcon from '@mui/icons-material/TerminalRounded';
import RefreshRoundedIcon from '@mui/icons-material/RefreshRounded';
import SecurityRoundedIcon from '@mui/icons-material/SecurityRounded';
import ContentCopyRoundedIcon from '@mui/icons-material/ContentCopyRounded';
import InsightsRoundedIcon from '@mui/icons-material/InsightsRounded';
import AccessTimeRoundedIcon from '@mui/icons-material/AccessTimeRounded';
import ArrowForwardRoundedIcon from '@mui/icons-material/ArrowForwardRounded';
import SearchRoundedIcon from '@mui/icons-material/SearchRounded';
import ScienceRoundedIcon from '@mui/icons-material/ScienceRounded';
import PlayCircleRoundedIcon from '@mui/icons-material/PlayCircleRounded';
import TaskAltRoundedIcon from '@mui/icons-material/TaskAltRounded';
import LockRoundedIcon from '@mui/icons-material/LockRounded';
import {
  deleteExperiment,
  fetchFederatedExperiments,
  selectFederatedExperiments,
} from '../store/slices/experimentsSlice';
import { selectCurrentUser } from '../store/slices/authSlice';
import apiClient from '../api/client';
import { EmptyState, PageHeader, Panel, StatTile, StatusChip } from '../components/ui';

const severityColor = (severity) => {
  if (severity === 'HIGH') return 'error';
  if (severity === 'MEDIUM') return 'warning';
  return 'success';
};

const formatModelLabel = (modelType) => {
  const mt = String(modelType || 'patch_plm').toLowerCase();
  if (mt === 'patch_plm') return 'Patch-PLM';
  if (mt === 'student_lstm') return 'Student LSTM';
  if (mt === 'window_vae') return 'Window VAE';
  if (mt === 'gpt2') return 'GPT-2 PLM';
  return modelType || 'Patch-PLM';
};

const formatExpiryCountdown = (exp) => {
  if (!exp || exp.status === 'completed') return null;
  const expiryMs = exp.expires_at
    ? new Date(exp.expires_at).getTime()
    : exp.createdAt || exp.created_at
      ? new Date(exp.createdAt || exp.created_at).getTime() + 24 * 60 * 60 * 1000
      : null;
  if (!expiryMs || Number.isNaN(expiryMs)) return null;
  const remainingMs = expiryMs - Date.now();
  if (remainingMs <= 0) return 'Expiring soon';
  const totalMinutes = Math.floor(remainingMs / 60000);
  const hours = Math.floor(totalMinutes / 60);
  const minutes = totalMinutes % 60;
  return `${hours}h ${minutes}m left`;
};

function TerminalBlock({ title = 'sentryfl-cli · bash', commands, copiedCmd, onCopy }) {
  return (
    <Box
      sx={(theme) => ({
        borderRadius: '14px',
        overflow: 'hidden',
        bgcolor: theme.sentry?.codeBg || '#0b1220',
        border: `1px solid ${theme.sentry?.codeBorder || 'rgba(148,163,184,0.2)'}`,
        boxShadow: '0 14px 32px -18px rgba(0,0,0,0.6)',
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
            {title}
          </Typography>
        </Stack>
        <TerminalRoundedIcon sx={{ fontSize: 16, color: 'rgba(148,163,184,0.7)' }} />
      </Stack>

      <Stack spacing={2} sx={{ p: 2, fontFamily: 'monospace', fontSize: '0.82rem', lineHeight: 1.6 }}>
        {commands.map((item) => (
          <Box key={item.key}>
            <Stack direction="row" spacing={1} sx={{ justifyContent: 'space-between', alignItems: 'center', mb: 0.75 }}>
              <Typography component="div" variant="caption" sx={{ color: '#94a3b8', fontFamily: 'monospace' }}>
                {item.label}
              </Typography>
              <Button
                size="small"
                variant="outlined"
                startIcon={<ContentCopyRoundedIcon />}
                onClick={() => onCopy(item.key, item.cmd)}
                sx={{
                  color: copiedCmd === item.key ? '#6ee7b7' : '#7dd3fc',
                  borderColor: copiedCmd === item.key ? 'rgba(110,231,183,0.45)' : 'rgba(125,211,252,0.35)',
                  bgcolor: 'rgba(255,255,255,0.03)',
                  py: 0.25,
                  px: 1.25,
                  minHeight: 28,
                  fontSize: '0.72rem',
                  flexShrink: 0,
                  '&:hover': { bgcolor: 'rgba(125,211,252,0.1)', borderColor: '#7dd3fc' },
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
  );
}

function ExperimentThumbnailCard({ experiment, miaSummary, onOpen }) {
  const currentRound = experiment.currentRound ?? experiment.current_round ?? 0;
  const totalRounds = experiment.totalRounds ?? experiment.total_rounds ?? experiment.config?.num_rounds ?? 3;
  const pct = experiment.status === 'completed'
    ? 100
    : totalRounds > 0
      ? Math.min(100, Math.round((currentRound / totalRounds) * 100))
      : 0;
  const expiryLabel = formatExpiryCountdown(experiment);
  const statsSummary = experiment.stats_summary;
  const sentMia = miaSummary?.latestSent;
  const pendingMia = miaSummary?.hasPending;
  const dataset = experiment.config?.dataset || 'SMD';
  const modelLabel = formatModelLabel(experiment.config?.model_type);
  const epsilon = experiment.config?.epsilon;
  const isCompleted = experiment.status === 'completed';

  return (
    <Card
      sx={(theme) => {
        const accent = isCompleted ? theme.palette.success.main : theme.palette.primary.main;
        return {
          height: '100%',
          display: 'flex',
          flexDirection: 'column',
          position: 'relative',
          overflow: 'hidden',
          '&::before': {
            content: '""',
            position: 'absolute',
            left: 0,
            right: 0,
            top: 0,
            height: 3.5,
            backgroundImage: `linear-gradient(90deg, ${accent}, ${alpha(accent, 0.25)})`,
            zIndex: 2,
          },
          '&:hover': {
            transform: 'translateY(-3px)',
            borderColor: alpha(accent, 0.5),
            boxShadow: theme.sentry?.isDark
              ? `0 18px 38px -18px ${alpha(accent, 0.45)}`
              : `0 18px 36px -18px ${alpha(accent, 0.28)}`,
          },
        };
      }}
    >
      <CardActionArea
        onClick={() => onOpen(experiment.id)}
        sx={{
          height: '100%',
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'stretch',
          justifyContent: 'space-between',
        }}
      >
        {/* Visual Thumbnail Header */}
        <Box
          sx={(theme) => ({
            px: 2.25,
            pt: 2.5,
            pb: 1.75,
            borderBottom: `1px solid ${theme.palette.divider}`,
            backgroundImage: theme.sentry?.gradientSoft,
            backgroundColor: theme.sentry?.gradientSoft
              ? undefined
              : alpha(theme.palette.primary.main, 0.06),
          })}
        >
          <Stack direction="row" spacing={0.75} sx={{ justifyContent: 'space-between', alignItems: 'center', mb: 1.5, flexWrap: 'wrap', gap: 0.75 }}>
            <Chip size="small" label={`${dataset} · ${modelLabel}`} variant="outlined" />
            <Stack direction="row" spacing={0.75} sx={{ alignItems: 'center' }}>
              {Boolean(experiment.is_active_global) && (
                <Chip size="small" color="success" label="Active Global" sx={{ fontWeight: 700 }} />
              )}
              <StatusChip status={experiment.status} />
            </Stack>
          </Stack>
          <Typography variant="h6" fontWeight={800} noWrap title={experiment.session_name || experiment.name || experiment.id}>
            {experiment.session_name || experiment.name || experiment.id}
          </Typography>
          <Typography
            variant="caption"
            color="text.secondary"
            sx={{ fontFamily: (t) => t.sentry?.fontMono, display: 'block', mt: 0.3, mb: 1.5 }}
          >
            #{String(experiment.id).slice(0, 8)}
            {epsilon != null ? ` · DP ε=${epsilon}` : ''}
          </Typography>
          <Box>
            <Stack direction="row" sx={{ justifyContent: 'space-between', alignItems: 'center', mb: 0.5 }}>
              <Typography variant="caption" color="text.secondary" fontWeight={600}>
                Federated Progress
              </Typography>
              <Typography variant="caption" fontWeight={700} sx={{ fontFamily: (t) => t.sentry?.fontMono }}>
                Round {currentRound} / {totalRounds}
              </Typography>
            </Stack>
            <LinearProgress
              variant="determinate"
              value={pct}
              color={isCompleted ? 'success' : 'primary'}
              sx={{ height: 6 }}
            />
          </Box>
        </Box>

        {/* Thumbnail Metric Grid */}
        <Box sx={{ p: 2, flexGrow: 1, display: 'flex', flexDirection: 'column', justifyContent: 'space-between', gap: 1.75 }}>
          <Box sx={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 1.25 }}>
            <Box
              sx={(t) => ({
                p: 1.25,
                borderRadius: '10px',
                bgcolor: t.sentry?.surfaceSubtle || 'action.hover',
                border: `1px solid ${t.palette.divider}`,
              })}
            >
              <Typography variant="caption" color="text.secondary" sx={{ display: 'block', fontSize: '0.68rem', fontWeight: 700 }}>
                TELEMETRY
              </Typography>
              {statsSummary?.stats_shared ? (
                <Typography variant="body2" fontWeight={700} color="info.main" sx={{ mt: 0.25, fontFamily: (t) => t.sentry?.fontMono }}>
                  {statsSummary.latest_accuracy != null
                    ? `${(Number(statsSummary.latest_accuracy) * 100).toFixed(1)}%`
                    : statsSummary.latest_loss != null
                      ? `Loss ${Number(statsSummary.latest_loss).toFixed(3)}`
                      : 'Shared'}
                </Typography>
              ) : (
                <Typography variant="body2" fontWeight={600} color="text.secondary" sx={{ mt: 0.25, fontSize: '0.78rem' }}>
                  {currentRound > 0 ? 'Weights only' : 'Awaiting R1'}
                </Typography>
              )}
            </Box>

            <Box
              sx={(t) => ({
                p: 1.25,
                borderRadius: '10px',
                bgcolor: t.sentry?.surfaceSubtle || 'action.hover',
                border: `1px solid ${t.palette.divider}`,
              })}
            >
              <Typography variant="caption" color="text.secondary" sx={{ display: 'block', fontSize: '0.68rem', fontWeight: 700 }}>
                MIA REPORT
              </Typography>
              {sentMia ? (
                <Typography
                  variant="body2"
                  fontWeight={700}
                  color={`${severityColor(sentMia.mia_report?.mia?.leakage_severity)}.main`}
                  sx={{ mt: 0.25, fontFamily: (t) => t.sentry?.fontMono }}
                >
                  {sentMia.mia_report?.mia?.leakage_severity || 'LOW'}
                  {sentMia.mia_report?.mia?.mia_success_rate != null
                    ? ` · ${(sentMia.mia_report.mia.mia_success_rate * 100).toFixed(0)}%`
                    : ''}
                </Typography>
              ) : (
                <Typography
                  variant="body2"
                  fontWeight={600}
                  color={pendingMia ? 'warning.main' : 'text.secondary'}
                  sx={{ mt: 0.25, fontSize: '0.78rem' }}
                >
                  {pendingMia ? 'Pending' : 'None yet'}
                </Typography>
              )}
            </Box>
          </Box>

          <Stack direction="row" spacing={0.75} useFlexGap sx={{ flexWrap: 'wrap' }}>
            {statsSummary?.stats_shared ? (
              <Chip
                size="small"
                color="info"
                icon={<InsightsRoundedIcon />}
                label={`Stats Shared${statsSummary.latest_loss != null ? ` · Loss ${Number(statsSummary.latest_loss).toFixed(3)}` : ''}`}
              />
            ) : currentRound > 0 ? (
              <Chip size="small" variant="outlined" icon={<LockRoundedIcon />} label="Weights Only" />
            ) : (
              <Chip size="small" variant="outlined" label="Ready to Train" />
            )}

            {sentMia && (
              <Chip
                size="small"
                color={severityColor(sentMia.mia_report?.mia?.leakage_severity)}
                icon={<SecurityRoundedIcon />}
                label={`MIA ${sentMia.mia_report?.mia?.leakage_severity || 'Evaluated'}`}
              />
            )}
          </Stack>

          <Stack
            direction="row"
            sx={{ justifyContent: 'space-between', alignItems: 'center', pt: 1, borderTop: '1px dashed', borderColor: 'divider' }}
          >
            <Typography variant="caption" color="text.secondary" sx={{ display: 'flex', alignItems: 'center', gap: 0.5 }}>
              {expiryLabel ? (
                <>
                  <AccessTimeRoundedIcon sx={{ fontSize: 14, color: 'warning.main' }} />
                  {expiryLabel}
                </>
              ) : (
                <>Created {experiment.createdAt || experiment.created_at ? new Date(experiment.createdAt || experiment.created_at).toLocaleDateString() : '—'}</>
              )}
            </Typography>
            <Stack direction="row" spacing={0.4} sx={{ alignItems: 'center', color: 'primary.main' }}>
              <Typography variant="caption" fontWeight={700}>Inspect</Typography>
              <ArrowForwardRoundedIcon sx={{ fontSize: 14 }} />
            </Stack>
          </Stack>
        </Box>
      </CardActionArea>
    </Card>
  );
}

const ClientWorkspace = () => {
  const dispatch = useDispatch();
  const navigate = useNavigate();
  const [searchParams, setSearchParams] = useSearchParams();
  const currentUser = useSelector(selectCurrentUser);
  const experiments = useSelector(selectFederatedExperiments);

  const selectedExpId = searchParams.get('experiment') || '';
  const activeExperiment = useMemo(
    () => (selectedExpId ? experiments.find((exp) => exp.id === selectedExpId) || null : null),
    [experiments, selectedExpId]
  );
  const expId = activeExperiment?.id || '';

  const [federatedStatus, setFederatedStatus] = useState(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [clientId, setClientId] = useState(currentUser?.username || 'client1');
  const [numSamples, setNumSamples] = useState(250);
  const [shareStats, setShareStats] = useState(false);
  const [uploadStatus, setUploadStatus] = useState({ state: 'idle', message: '', details: null });
  const [downloadStatus, setDownloadStatus] = useState({ state: 'idle', message: '' });
  const [scriptStatus, setScriptStatus] = useState({ state: 'idle', message: '' });
  const [miaNote, setMiaNote] = useState('');
  const [miaRequests, setMiaRequests] = useState([]);
  const [miaReqState, setMiaReqState] = useState({ status: 'idle', message: '' });
  const [copiedCmd, setCopiedCmd] = useState('');
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [deleteState, setDeleteState] = useState({ loading: false, message: '' });
  const [listFilter, setListFilter] = useState('all');
  const [searchQuery, setSearchQuery] = useState('');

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
    setConfirmDelete(false);
    setDeleteState({ loading: false, message: '' });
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

  const openExperiment = (id) => {
    setSearchParams({ experiment: id });
  };

  const closeExperiment = () => {
    setSearchParams({});
  };

  const miaByExperiment = useMemo(() => {
    const map = {};
    for (const reqItem of miaRequests) {
      const eid = reqItem.experiment_id;
      if (!eid) continue;
      if (!map[eid]) map[eid] = { list: [], latestSent: null, hasPending: false };
      map[eid].list.push(reqItem);
      if (reqItem.status === 'sent' && reqItem.mia_report && !map[eid].latestSent) {
        map[eid].latestSent = reqItem;
      }
      if (reqItem.status === 'pending') {
        map[eid].hasPending = true;
      }
    }
    return map;
  }, [miaRequests]);

  const workspaceStats = useMemo(() => {
    const active = experiments.filter((e) => e.status !== 'completed').length;
    const completed = experiments.filter((e) => e.status === 'completed').length;
    const miaSent = Object.values(miaByExperiment).filter((entry) => entry.latestSent).length;
    return { total: experiments.length, active, completed, miaSent };
  }, [experiments, miaByExperiment]);

  const filteredExperiments = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return experiments.filter((exp) => {
      if (listFilter === 'active' && exp.status === 'completed') return false;
      if (listFilter === 'completed' && exp.status !== 'completed') return false;
      if (listFilter === 'mia' && !miaByExperiment[exp.id]?.latestSent) return false;
      if (!q) return true;
      return (
        String(exp.name || '').toLowerCase().includes(q) ||
        String(exp.id || '').toLowerCase().includes(q) ||
        String(exp.config?.dataset || '').toLowerCase().includes(q)
      );
    });
  }, [experiments, listFilter, searchQuery, miaByExperiment]);

  const trainingEntries = federatedStatus?.training || [];
  const ownClientId = currentUser?.username || clientId;
  const isSharedGlobalParticipant = activeExperiment?.is_owner === false;
  const matchesOwnClient = (c) => {
    const cid = String(c?.client_id || '');
    if (!ownClientId) return false;
    return cid === ownClientId || cid.startsWith(`${ownClientId}-`);
  };
  const mySubmissions = trainingEntries.flatMap((entry) => {
    const roundNum = entry?.round ?? entry?.round_number;
    const rows = Array.isArray(entry?.data) ? entry.data : [entry];
    return rows.flatMap((rec) => {
      const clients = Array.isArray(rec?.client_metrics) ? rec.client_metrics : [];
      const matching = isSharedGlobalParticipant
        ? clients.filter(matchesOwnClient)
        : clients.filter((c) => !ownClientId || matchesOwnClient(c) || clients.length === 1);
      if (matching.length === 0 && !isSharedGlobalParticipant && !rec?.stats_hidden && (rec?.loss != null || rec?.global_loss != null || rec?.accuracy != null || rec?.global_accuracy != null)) {
        return [{
          client_id: ownClientId || 'segment',
          round: rec?.round ?? roundNum,
          num_samples: rec?.num_samples ?? null,
          round_loss: rec?.loss ?? rec?.global_loss ?? null,
          round_accuracy: rec?.accuracy ?? rec?.global_accuracy ?? null,
          status: 'accepted',
        }];
      }
      return matching.map((c) => ({
        ...c,
        round: c.round ?? rec?.round ?? roundNum,
        round_loss: rec?.stats_hidden ? null : (c.loss ?? rec?.loss ?? rec?.global_loss),
        round_accuracy: rec?.stats_hidden ? null : (c.accuracy ?? c.local_accuracy ?? rec?.accuracy ?? rec?.global_accuracy),
      }));
    });
  });

  const sharedSubmissions = mySubmissions.filter(
    (c) => !c.stats_hidden && (c.round_loss != null || c.round_accuracy != null || c.loss != null || c.accuracy != null)
  );
  const currentRound = federatedStatus?.current_round ?? activeExperiment?.currentRound ?? 0;
  const totalRounds = federatedStatus?.total_rounds ?? activeExperiment?.totalRounds ?? activeExperiment?.config?.num_rounds ?? 3;
  const expStatus = federatedStatus?.status || activeExperiment?.status || 'pending';
  const isCompleted = expStatus === 'completed';
  const isRuntimeUnavailable = activeExperiment?.runtime_available === false;
  const expMiaRequests = expId ? (miaByExperiment[expId]?.list || []) : [];
  const latestSentMia = expId ? miaByExperiment[expId]?.latestSent : null;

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
        message: `Downloaded ${filename}. It automatically runs all ${totalRounds} rounds sequentially and uploads updates non-stop.`,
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
  const isLocalHttps =
    typeof window !== 'undefined' &&
    window.location.protocol === 'https:' &&
    ['localhost', '127.0.0.1', '::1'].includes(window.location.hostname);
  const tlsFlag = isLocalHttps ? ' --insecure' : '';
  const shortExpId = expId ? String(expId).slice(0, 8) : '<EXP>';
  const effectiveUser = currentUser?.username || 'client1';
  const baseCli = `python sentryfl_client_${shortExpId}.py --mode finetune --server ${originUrl}${tlsFlag} --username ${effectiveUser} --password <PASSWORD> --experiment ${expId || '<EXP_ID>'} --data private_telemetry.csv --epochs ${activeExperiment?.config?.local_epochs || 5}`;
  const cliCommands = [
    {
      key: 'no_stats',
      label: `# 1. Auto-run all ${totalRounds} rounds & upload weights only (stats hidden — maximum privacy):`,
      cmd: `${baseCli} --no-stats`,
    },
    {
      key: 'share_stats',
      label: `# 2. Auto-run all ${totalRounds} rounds & upload weights + share training loss/accuracy:`,
      cmd: `${baseCli} --share-stats`,
    },
    {
      key: 'no_upload',
      label: '# 3. Train 1 round offline & export .pt update file for manual upload:',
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

  const handleUpload = async () => {
    if (!expId || !selectedFile) return;

    if (selectedFile.size > 80 * 1024 * 1024) {
      setUploadStatus({
        state: 'error',
        message: `Selected file (${(selectedFile.size / (1024 * 1024)).toFixed(1)} MB) is too large. Select your small local update file (e.g. client1-update.pt), not the global-model.pt.`,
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

  const handleDeleteExperiment = async () => {
    if (!expId) return;
    setDeleteState({ loading: true, message: '' });
    const result = await dispatch(deleteExperiment(expId));
    if (deleteExperiment.fulfilled.match(result)) {
      closeExperiment();
      dispatch(fetchFederatedExperiments());
    } else {
      setConfirmDelete(false);
      setDeleteState({
        loading: false,
        message: result.payload?.message || result.payload || 'Unable to delete experiment.',
      });
    }
  };

  // Thumbnail Grid View (when no specific experiment is opened)
  if (!selectedExpId) {
    return (
      <Box className="sentry-page-enter">
        <PageHeader
          eyebrow="Client Workspace"
          title="Old Experiments & Federated Rounds"
          subtitle="Select an experiment thumbnail to inspect shared training stats, MIA privacy reports, or run training rounds."
          icon={<DeviceHubRoundedIcon />}
          actions={(
            <Stack direction="row" spacing={1} sx={{ alignItems: 'center' }}>
              <Button size="small" variant="outlined" startIcon={<RefreshRoundedIcon />} onClick={loadWorkspaceData}>
                Refresh
              </Button>
              <Button size="small" variant="contained" startIcon={<AddRoundedIcon />} onClick={() => navigate('/experiments/new')}>
                New Experiment
              </Button>
            </Stack>
          )}
        />

        <Stack spacing={3}>
          <Box sx={{ display: 'grid', gap: 2, gridTemplateColumns: { xs: 'repeat(2, 1fr)', md: 'repeat(4, 1fr)' } }}>
            <StatTile label="My Experiments" value={workspaceStats.total} hint={`Owned by ${effectiveUser}`} icon={<ScienceRoundedIcon />} accent="primary" />
            <StatTile label="Active / Pending" value={workspaceStats.active} hint="Auto-expires after 24h TTL" icon={<PlayCircleRoundedIcon />} accent="warning" />
            <StatTile label="Completed" value={workspaceStats.completed} hint="All rounds aggregated" icon={<TaskAltRoundedIcon />} accent="success" />
            <StatTile label="MIA Reports" value={workspaceStats.miaSent} hint="Approved & ready to download" icon={<SecurityRoundedIcon />} accent="info" />
          </Box>

          <Alert severity="info" icon={<ShieldRoundedIcon />}>
            <strong>Private Client Isolation:</strong> You only see your own experiments and your personal finetuning sessions on the Active Global Model under your account (<strong>{effectiveUser}</strong>). Training metrics from other clients remain completely hidden; uncompleted standalone experiments time out after 24 hours.
          </Alert>

          {experiments.length === 0 ? (
            <Panel>
              <EmptyState
                icon={<DeviceHubRoundedIcon fontSize="large" />}
                title="No experiments yet"
                description="Create your first isolated federated experiment to train locally on your private dataset and track MIA privacy reports."
                action={(
                  <Button variant="contained" startIcon={<AddRoundedIcon />} onClick={() => navigate('/experiments/new')}>
                    Create New Experiment
                  </Button>
                )}
              />
            </Panel>
          ) : (
            <>
              <Stack
                direction={{ xs: 'column', sm: 'row' }}
                spacing={1.5}
                sx={{ justifyContent: 'space-between', alignItems: { sm: 'center' } }}
              >
                <Stack direction="row" spacing={1} useFlexGap sx={{ flexWrap: 'wrap' }}>
                  {[
                    { key: 'all', label: `All (${workspaceStats.total})` },
                    { key: 'active', label: `Active (${workspaceStats.active})` },
                    { key: 'completed', label: `Completed (${workspaceStats.completed})` },
                    { key: 'mia', label: `With MIA (${workspaceStats.miaSent})` },
                  ].map((tab) => (
                    <Chip
                      key={tab.key}
                      size="small"
                      clickable
                      label={tab.label}
                      color={listFilter === tab.key ? 'primary' : 'default'}
                      variant={listFilter === tab.key ? 'filled' : 'outlined'}
                      onClick={() => setListFilter(tab.key)}
                    />
                  ))}
                </Stack>
                <TextField
                  size="small"
                  placeholder="Search experiments…"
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
                  sx={{ minWidth: { xs: '100%', sm: 230 } }}
                />
              </Stack>

              {filteredExperiments.length === 0 ? (
                <Panel>
                  <EmptyState
                    icon={<SearchRoundedIcon fontSize="large" />}
                    title="No matching experiments"
                    description="Try clearing your search or switching the status filter."
                    sx={{ py: 4 }}
                  />
                </Panel>
              ) : (
                <Box
                  sx={{
                    display: 'grid',
                    gap: 2.5,
                    gridTemplateColumns: { xs: '1fr', sm: 'repeat(2, 1fr)', lg: 'repeat(3, 1fr)' },
                  }}
                >
                  {filteredExperiments.map((exp) => (
                    <ExperimentThumbnailCard
                      key={exp.id}
                      experiment={exp}
                      miaSummary={miaByExperiment[exp.id]}
                      onOpen={openExperiment}
                    />
                  ))}
                </Box>
              )}
            </>
          )}
        </Stack>
      </Box>
    );
  }

  // Invalid / Expired / Unauthorized experiment ID in query param
  if (!activeExperiment) {
    return (
      <Box className="sentry-page-enter">
        <PageHeader
          eyebrow="Client Workspace"
          title="Old Experiments & Federated Rounds"
          subtitle="Experiment details"
          icon={<DeviceHubRoundedIcon />}
          actions={(
            <Button size="small" variant="outlined" startIcon={<ArrowBackRoundedIcon />} onClick={closeExperiment}>
              Back to Experiments
            </Button>
          )}
        />
        <Alert severity="warning">
          This experiment was not found in your account (it may have been deleted or expired after 24 hours without completion).
        </Alert>
      </Box>
    );
  }

  const latestShared = sharedSubmissions[sharedSubmissions.length - 1];
  const latestMiaRate = latestSentMia?.mia_report?.mia?.mia_success_rate;
  const latestMiaSeverity = latestSentMia?.mia_report?.mia?.leakage_severity;
  const latestMiaAuc = latestSentMia?.mia_report?.mia?.mia_auc;

  const trainingControls = (
    <Stack spacing={3}>
      <Panel
        title="Download Global Model & Terminal Finetuning Script"
        subtitle={`Runs ${totalRounds} DP-SGD round(s) sequentially from your terminal and uploads weight updates automatically.`}
        icon={<TerminalRoundedIcon />}
      >
        <Stack spacing={2.25}>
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
          </Stack>

          <TerminalBlock
            title={`sentryfl_client_${shortExpId}.py · bash`}
            commands={cliCommands}
            copiedCmd={copiedCmd}
            onCopy={handleCopyCmd}
          />
        </Stack>
      </Panel>

      {!isCompleted && (
        <Panel
          title="Manual Weight Update Upload (.pt)"
          subtitle="Use this if you ran --no-upload and want to upload a saved .pt update manually."
          icon={<CloudUploadRoundedIcon />}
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

            <Box
              sx={(t) => ({
                p: 2.25,
                borderRadius: '12px',
                border: `1.5px dashed ${selectedFile ? t.palette.primary.main : t.palette.divider}`,
                bgcolor: selectedFile ? alpha(t.palette.primary.main, 0.05) : (t.sentry?.surfaceSubtle || 'action.hover'),
                display: 'flex',
                flexDirection: { xs: 'column', sm: 'row' },
                gap: 2,
                alignItems: { xs: 'stretch', sm: 'center' },
                justifyContent: 'space-between',
              })}
            >
              <input
                id="model-file-input"
                type="file"
                accept=".pt,.bin,.pth"
                style={{ display: 'none' }}
                onChange={handleFileChange}
              />
              <Stack direction="row" spacing={1.5} sx={{ alignItems: 'center', minWidth: 0 }}>
                <label htmlFor="model-file-input">
                  <Button variant="outlined" component="span" startIcon={<CloudUploadRoundedIcon />}>
                    Select Update File (.pt)
                  </Button>
                </label>
                <Typography variant="body2" noWrap color={selectedFile ? 'text.primary' : 'text.secondary'}>
                  {selectedFile ? `${selectedFile.name} (${(selectedFile.size / 1024).toFixed(1)} KiB)` : 'No file chosen'}
                </Typography>
              </Stack>

              <Button
                variant="contained"
                color="primary"
                onClick={handleUpload}
                disabled={!selectedFile || !expId || isRuntimeUnavailable || uploadStatus.state === 'loading'}
                startIcon={uploadStatus.state === 'loading' ? <CircularProgress size={16} color="inherit" /> : <CheckCircleRoundedIcon />}
              >
                {uploadStatus.state === 'loading' ? 'Aggregating Weights…' : 'Upload & Aggregate into Global Model'}
              </Button>
            </Box>
          </Stack>
        </Panel>
      )}
    </Stack>
  );

  return (
    <Box className="sentry-page-enter">
      <PageHeader
        eyebrow={activeExperiment.is_active_global ? 'Active Global Model · Finetune Session' : 'Experiment Detail'}
        title="Old Experiments & Federated Rounds"
        subtitle={`${activeExperiment.session_name || activeExperiment.name || activeExperiment.id} · ${activeExperiment.config?.dataset || 'SMD'} · ${formatModelLabel(activeExperiment.config?.model_type)}`}
        icon={<DeviceHubRoundedIcon />}
        actions={(
          <Stack direction="row" spacing={1} sx={{ alignItems: 'center', flexWrap: 'wrap' }}>
            <Button size="small" variant="outlined" startIcon={<ArrowBackRoundedIcon />} onClick={closeExperiment}>
              Back to Experiments
            </Button>
            <Button size="small" variant="outlined" startIcon={<RefreshRoundedIcon />} onClick={loadWorkspaceData}>
              Refresh
            </Button>
            {activeExperiment.is_active_global && (
              <Chip size="small" color="success" label="Active Global Model" sx={{ fontWeight: 700 }} />
            )}
            <StatusChip status={expStatus} />
            {confirmDelete ? (
              <>
                <Button
                  size="small"
                  variant="contained"
                  color="error"
                  onClick={handleDeleteExperiment}
                  disabled={deleteState.loading}
                >
                  {activeExperiment.is_owner === false ? 'Confirm Remove' : 'Confirm Delete'}
                </Button>
                <Button size="small" variant="text" onClick={() => setConfirmDelete(false)} disabled={deleteState.loading}>
                  Cancel
                </Button>
              </>
            ) : (
              <Button
                size="small"
                variant="outlined"
                color="error"
                startIcon={<DeleteOutlineRoundedIcon />}
                onClick={() => setConfirmDelete(true)}
              >
                {activeExperiment.is_owner === false ? 'Remove Session' : 'Delete'}
              </Button>
            )}
          </Stack>
        )}
      />

      {deleteState.message && <Alert severity="error" sx={{ mb: 2 }}>{deleteState.message}</Alert>}

      {isRuntimeUnavailable && (
        <Alert severity="warning" sx={{ mb: 2.5 }}>
          Live Python training runtime for this experiment is not currently loaded in memory. Saved metrics and MIA reports remain visible below.
        </Alert>
      )}

      <Box sx={{ display: 'grid', gap: 2, gridTemplateColumns: { xs: 'repeat(2, 1fr)', md: 'repeat(4, 1fr)' }, mb: 3 }}>
        <StatTile label="Boundary" value="LOCAL" hint="Zero raw records transmitted" icon={<ShieldRoundedIcon />} accent="success" />
        <StatTile label="Global Model" value={`R${currentRound} / ${totalRounds}`} hint={isCompleted ? 'Completed' : formatExpiryCountdown(activeExperiment) || 'Active'} icon={<DeviceHubRoundedIcon />} accent="primary" />
        <StatTile
          label="Training Telemetry"
          value={
            sharedSubmissions.length > 0
              ? (latestShared?.round_accuracy != null ? `${(Number(latestShared.round_accuracy) * 100).toFixed(1)}%` : 'SHARED')
              : 'PRIVATE'
          }
          hint={
            sharedSubmissions.length > 0 && latestShared?.round_loss != null
              ? `Latest loss ${Number(latestShared.round_loss).toFixed(4)}`
              : 'Weights only unless --share-stats used'
          }
          icon={<InsightsRoundedIcon />}
          accent={sharedSubmissions.length > 0 ? 'info' : 'warning'}
        />
        <StatTile
          label="MIA Privacy"
          value={latestMiaRate != null ? `${(Number(latestMiaRate) * 100).toFixed(1)}%` : (miaByExperiment[expId]?.hasPending ? 'PENDING' : 'NONE')}
          hint={
            latestMiaRate != null
              ? `Severity: ${latestMiaSeverity || 'LOW'}${latestMiaAuc != null ? ` · AUC ${Number(latestMiaAuc).toFixed(3)}` : ''}`
              : 'Request evaluation below'
          }
          icon={<SecurityRoundedIcon />}
          accent={latestMiaSeverity === 'HIGH' ? 'error' : latestMiaRate != null ? 'success' : 'secondary'}
        />
      </Box>

      <Stack spacing={3}>
        {!isCompleted && trainingControls}

        {/* Shared Training Stats Section */}
        <Panel
          title="Shared Training Stats & Submitted Rounds"
          subtitle="Training loss and accuracy appear here only if you ran with --share-stats (or toggled sharing on)."
          icon={<InsightsRoundedIcon />}
        >
          {mySubmissions.length === 0 ? (
            <EmptyState
              icon={<InsightsRoundedIcon fontSize="large" />}
              title="No rounds uploaded yet"
              description="Run your downloaded training script to execute DP-SGD rounds and stream updates."
              sx={{ py: 4 }}
            />
          ) : sharedSubmissions.length === 0 ? (
            <Alert severity="info" icon={<ShieldRoundedIcon />}>
              <strong>Weights-Only Privacy Active:</strong> {mySubmissions.length} round update(s) were aggregated into the global model without sharing local loss or accuracy metrics.
            </Alert>
          ) : (
            <TableContainer>
              <Table size="small">
                <TableHead>
                  <TableRow>
                    <TableCell>Round</TableCell>
                    <TableCell>Segment / Client</TableCell>
                    <TableCell>Samples</TableCell>
                    <TableCell>Loss</TableCell>
                    <TableCell>Local Accuracy</TableCell>
                    <TableCell>Visibility</TableCell>
                    <TableCell>Status</TableCell>
                  </TableRow>
                </TableHead>
                <TableBody>
                  {mySubmissions.map((client, idx) => {
                    const isHidden = Boolean(client.stats_hidden) || (client.round_loss == null && client.round_accuracy == null);
                    return (
                      <TableRow key={`${client.client_id}-${client.round ?? idx}-${idx}`}>
                        <TableCell sx={{ fontWeight: 700, fontFamily: (t) => t.sentry?.fontMono }}>Round {client.round ?? '—'}</TableCell>
                        <TableCell sx={{ fontFamily: (t) => t.sentry?.fontMono, fontSize: '0.8rem' }}>{client.client_id || ownClientId || '—'}</TableCell>
                        <TableCell sx={{ fontFamily: (t) => t.sentry?.fontMono }}>{client.num_samples ?? '—'}</TableCell>
                        <TableCell sx={{ fontFamily: (t) => t.sentry?.fontMono }}>
                          {isHidden || client.round_loss == null ? '—' : Number(client.round_loss).toFixed(4)}
                        </TableCell>
                        <TableCell sx={{ fontFamily: (t) => t.sentry?.fontMono }}>
                          {isHidden || client.round_accuracy == null ? '—' : `${(Number(client.round_accuracy) * 100).toFixed(1)}%`}
                        </TableCell>
                        <TableCell>
                          <Chip size="small" variant={isHidden ? 'outlined' : 'filled'} label={isHidden ? 'Weights Only' : 'Shared Stats'} color={isHidden ? 'default' : 'info'} />
                        </TableCell>
                        <TableCell>
                          <Chip size="small" label={client.status || 'accepted'} color={client.status === 'accepted' ? 'success' : 'primary'} />
                        </TableCell>
                      </TableRow>
                    );
                  })}
                </TableBody>
              </Table>
            </TableContainer>
          )}
        </Panel>

        {/* MIA Privacy Reports Section */}
        <Panel
          title="MIA Privacy Evaluation & Reports"
          subtitle="View Membership Inference Attack (MIA) metrics approved by the administrator or request a new evaluation."
          icon={<SecurityRoundedIcon />}
        >
          <Stack spacing={2.25}>
            {miaReqState.message && (
              <Alert severity={miaReqState.status === 'error' ? 'error' : 'success'}>
                {miaReqState.message}
              </Alert>
            )}

            <Stack direction={{ xs: 'column', sm: 'row' }} spacing={1.5} sx={{ alignItems: { sm: 'center' } }}>
              <TextField
                label="Request Note (Optional)"
                placeholder="e.g., Evaluate MIA leakage on final global model"
                value={miaNote}
                onChange={(e) => setMiaNote(e.target.value)}
                size="small"
                sx={{ flex: { sm: 1 }, minWidth: 0, width: { xs: '100%', sm: 'auto' } }}
              />
              <Button
                variant="contained"
                color="secondary"
                startIcon={miaReqState.status === 'loading' ? <CircularProgress size={16} color="inherit" /> : <SecurityRoundedIcon />}
                onClick={handleRequestMia}
                disabled={!expId || miaReqState.status === 'loading'}
                sx={{ flexShrink: 0, whiteSpace: 'nowrap' }}
              >
                Request MIA Report from Admin
              </Button>
            </Stack>

            <Divider />

            {expMiaRequests.length === 0 ? (
              <Typography variant="body2" color="text.secondary">
                No MIA report requests submitted for this experiment yet.
              </Typography>
            ) : (
              <Stack spacing={1.75}>
                {expMiaRequests.map((reqItem) => {
                  const mia = reqItem.mia_report?.mia;
                  const priv = reqItem.mia_report?.privacy;
                  const accentKey = reqItem.status === 'sent' ? 'success' : reqItem.status === 'rejected' ? 'error' : 'warning';
                  const ratePct = mia?.mia_success_rate != null ? Number(mia.mia_success_rate) * 100 : null;
                  return (
                    <Box
                      key={reqItem.request_id}
                      sx={(theme) => ({
                        p: 2.25,
                        borderRadius: '14px',
                        position: 'relative',
                        overflow: 'hidden',
                        bgcolor: theme.sentry?.isDark ? alpha('#0f172a', 0.55) : '#ffffff',
                        border: `1px solid ${theme.palette.divider}`,
                        '&::before': {
                          content: '""',
                          position: 'absolute',
                          left: 0,
                          top: 0,
                          bottom: 0,
                          width: 4,
                          bgcolor: theme.palette[accentKey].main,
                        },
                      })}
                    >
                      <Stack direction={{ xs: 'column', sm: 'row' }} spacing={1} sx={{ justifyContent: 'space-between', alignItems: { sm: 'center' } }}>
                        <Box>
                          <Typography fontWeight={700}>
                            MIA Report Request · {new Date(reqItem.requested_at).toLocaleString()}
                          </Typography>
                          {reqItem.request_note && (
                            <Typography variant="caption" color="text.secondary">
                              Note: &ldquo;{reqItem.request_note}&rdquo;
                            </Typography>
                          )}
                        </Box>
                        <Chip
                          size="small"
                          label={reqItem.status === 'sent' ? 'Approved & Sent by Admin' : reqItem.status === 'rejected' ? 'Declined' : 'Pending Admin Approval'}
                          color={accentKey}
                        />
                      </Stack>

                      {reqItem.status === 'sent' && reqItem.mia_report && (
                        <Box sx={{ mt: 1.75, pt: 1.75, borderTop: '1px dashed', borderColor: 'divider' }}>
                          <Box
                            sx={{
                              display: 'grid',
                              gap: 1.25,
                              gridTemplateColumns: { xs: 'repeat(2, 1fr)', md: 'repeat(4, 1fr)' },
                              mb: 1.5,
                            }}
                          >
                            <Box sx={(t) => ({ p: 1.25, borderRadius: '10px', bgcolor: t.sentry?.surfaceSubtle || 'action.hover', border: `1px solid ${t.palette.divider}` })}>
                              <Typography variant="caption" color="text.secondary" sx={{ fontWeight: 600 }}>Round</Typography>
                              <Typography variant="subtitle1" fontWeight={800} sx={{ fontFamily: (t) => t.sentry?.fontMono }}>
                                #{reqItem.mia_report.round ?? 0}
                              </Typography>
                            </Box>
                            <Box sx={(t) => ({ p: 1.25, borderRadius: '10px', bgcolor: t.sentry?.surfaceSubtle || 'action.hover', border: `1px solid ${t.palette.divider}` })}>
                              <Typography variant="caption" color="text.secondary" sx={{ fontWeight: 600 }}>Success Rate</Typography>
                              <Typography variant="subtitle1" fontWeight={800} sx={{ fontFamily: (t) => t.sentry?.fontMono }}>
                                {ratePct != null ? `${ratePct.toFixed(1)}%` : '—'}
                              </Typography>
                              {ratePct != null && (
                                <LinearProgress
                                  variant="determinate"
                                  value={Math.min(100, ratePct)}
                                  color={severityColor(mia?.leakage_severity)}
                                  sx={{ height: 5, mt: 0.5 }}
                                />
                              )}
                            </Box>
                            <Box sx={(t) => ({ p: 1.25, borderRadius: '10px', bgcolor: t.sentry?.surfaceSubtle || 'action.hover', border: `1px solid ${t.palette.divider}` })}>
                              <Typography variant="caption" color="text.secondary" sx={{ fontWeight: 600 }}>ROC AUC</Typography>
                              <Typography variant="subtitle1" fontWeight={800} sx={{ fontFamily: (t) => t.sentry?.fontMono }}>
                                {mia?.mia_auc != null ? Number(mia.mia_auc).toFixed(3) : '—'}
                              </Typography>
                            </Box>
                            <Box sx={(t) => ({ p: 1.25, borderRadius: '10px', bgcolor: t.sentry?.surfaceSubtle || 'action.hover', border: `1px solid ${t.palette.divider}` })}>
                              <Typography variant="caption" color="text.secondary" sx={{ fontWeight: 600, display: 'block', mb: 0.5 }}>Leakage / DP ε</Typography>
                              <Stack direction="row" spacing={0.75} sx={{ alignItems: 'center', flexWrap: 'wrap' }}>
                                {mia?.leakage_severity && (
                                  <Chip size="small" color={severityColor(mia.leakage_severity)} label={mia.leakage_severity} />
                                )}
                                {priv?.current_epsilon != null && (
                                  <Typography variant="caption" fontWeight={700} sx={{ fontFamily: (t) => t.sentry?.fontMono }}>
                                    ε={Number(priv.current_epsilon).toFixed(2)}
                                  </Typography>
                                )}
                              </Stack>
                            </Box>
                          </Box>

                          {reqItem.admin_note && (
                            <Typography variant="caption" display="block" color="text.secondary" sx={{ mb: 1.5 }}>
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

        {isCompleted && (
          <Accordion defaultExpanded={false}>
            <AccordionSummary expandIcon={<ExpandMoreRoundedIcon />}>
              <Typography fontWeight={700}>Global Model Download &amp; Training Script Details</Typography>
            </AccordionSummary>
            <AccordionDetails>{trainingControls}</AccordionDetails>
          </Accordion>
        )}
      </Stack>
    </Box>
  );
};

export default ClientWorkspace;
