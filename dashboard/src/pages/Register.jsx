/**
 * Register Page Component
 *
 * Account creation page matching the split-screen Login aesthetic.
 */

import { useState } from 'react';
import { useNavigate, Link as RouterLink } from 'react-router-dom';
import { useDispatch } from 'react-redux';
import {
  Box,
  Paper,
  Typography,
  TextField,
  Button,
  Alert,
  Link,
  IconButton,
  InputAdornment,
  LinearProgress,
} from '@mui/material';
import PersonAddIcon from '@mui/icons-material/PersonAddOutlined';
import VisibilityIcon from '@mui/icons-material/Visibility';
import VisibilityOffIcon from '@mui/icons-material/VisibilityOff';
import ArrowForwardRoundedIcon from '@mui/icons-material/ArrowForwardRounded';
import CheckCircleRoundedIcon from '@mui/icons-material/CheckCircleRounded';
import HubRoundedIcon from '@mui/icons-material/HubRounded';
import ShieldRoundedIcon from '@mui/icons-material/ShieldRounded';
import LockIcon from '@mui/icons-material/LockOutlined';
import { register } from '../store/slices/authSlice';

const passwordStrength = (pw) => {
  if (!pw) return 0;
  let score = 0;
  if (pw.length >= 6) score += 1;
  if (pw.length >= 10) score += 1;
  if (/[a-z]/.test(pw) && /[A-Z]/.test(pw)) score += 1;
  if (/\d/.test(pw) && /[^A-Za-z0-9]/.test(pw)) score += 1;
  return score;
};

const STRENGTH_LEVELS = [
  { label: 'Too short', color: 'error' },
  { label: 'Weak', color: 'error' },
  { label: 'Fair', color: 'warning' },
  { label: 'Good', color: 'info' },
  { label: 'Strong', color: 'success' },
];

const Register = () => {
  const navigate = useNavigate();
  const dispatch = useDispatch();
  const [form, setForm] = useState({
    username: '',
    password: '',
    confirmPassword: '',
  });
  const [error, setError] = useState('');
  const [fieldErrors, setFieldErrors] = useState({});
  const [loading, setLoading] = useState(false);
  const [showPassword, setShowPassword] = useState(false);

  const passwordInputSlot = {
    endAdornment: (
      <InputAdornment position="end">
        <IconButton
          aria-label={showPassword ? 'Hide password' : 'Show password'}
          onClick={() => setShowPassword((show) => !show)}
          edge="end"
          disabled={loading}
        >
          {showPassword ? <VisibilityOffIcon /> : <VisibilityIcon />}
        </IconButton>
      </InputAdornment>
    ),
  };

  const strength = passwordStrength(form.password);
  const strengthLevel = STRENGTH_LEVELS[strength];

  const validateForm = () => {
    const errors = {};
    if (!form.username.trim()) {
      errors.username = 'Username is required';
    } else if (form.username.length < 3) {
      errors.username = 'Username must be at least 3 characters';
    } else if (form.username.length > 30) {
      errors.username = 'Username must not exceed 30 characters';
    } else if (!/^[a-zA-Z0-9]+$/.test(form.username)) {
      errors.username = 'Username must contain only letters and numbers';
    }

    if (!form.password) {
      errors.password = 'Password is required';
    } else if (form.password.length < 6) {
      errors.password = 'Password must be at least 6 characters';
    }

    if (!form.confirmPassword) {
      errors.confirmPassword = 'Please confirm your password';
    } else if (form.confirmPassword !== form.password) {
      errors.confirmPassword = 'Passwords do not match';
    }

    setFieldErrors(errors);
    return Object.keys(errors).length === 0;
  };

  const handleChange = (e) => {
    setForm({ ...form, [e.target.name]: e.target.value });
    if (fieldErrors[e.target.name]) {
      setFieldErrors({ ...fieldErrors, [e.target.name]: '' });
    }
    setError('');
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError('');
    if (!validateForm()) return;

    setLoading(true);
    try {
      await dispatch(register({ username: form.username, password: form.password })).unwrap();
      navigate('/', { replace: true });
    } catch (err) {
      setError(typeof err === 'string' ? err : err.message || 'Registration failed. Please try again.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <Box className="login-page">
      <Box className="login-shell">
        <Box className="login-story">
          <Box className="login-brand">
            <Box className="login-brand-mark"><LockIcon /></Box>
            <Typography className="login-brand-name">SentryFL</Typography>
          </Box>

          <Box className="login-story-copy">
            <Typography className="login-eyebrow">
              <span className="login-eyebrow-dot" />
              Edge client onboarding
            </Typography>
            <Typography component="h1" className="login-story-title">
              Your data stays.
              <br />
              <span>Your model learns.</span>
            </Typography>
            <Typography className="login-story-description">
              Spin up isolated federated experiments in seconds and train DP-SGD
              models strictly on your own infrastructure.
            </Typography>
          </Box>

          <Box className="login-feature-list">
            <Box className="login-feature">
              <ShieldRoundedIcon />
              <Box>
                <Typography className="login-feature-title">Per-client experiment isolation</Typography>
                <Typography className="login-feature-copy">Only you can view, run, and delete your experiments.</Typography>
              </Box>
            </Box>
            <Box className="login-feature">
              <HubRoundedIcon />
              <Box>
                <Typography className="login-feature-title">Zero raw telemetry upload</Typography>
                <Typography className="login-feature-copy">Share clipped, noisy weight deltas — optionally hide training stats.</Typography>
              </Box>
            </Box>
          </Box>
        </Box>

        <Paper component="main" className="login-panel">
          <Box className="login-panel-header">
            <Box className="login-panel-icon"><PersonAddIcon /></Box>
            <Typography className="login-product-label">Client Account Setup</Typography>
            <Typography component="h2">Create account</Typography>
            <Typography>Join the SentryFL federated learning workspace.</Typography>
          </Box>

          {error && (
            <Alert severity="error" sx={{ mb: 2 }}>
              {error}
            </Alert>
          )}

          <form onSubmit={handleSubmit}>
            <TextField
              fullWidth
              label="Username"
              name="username"
              value={form.username}
              onChange={handleChange}
              margin="normal"
              required
              autoFocus
              disabled={loading}
              error={Boolean(fieldErrors.username)}
              helperText={fieldErrors.username || 'Letters and numbers only, 3-30 characters'}
            />

            <TextField
              fullWidth
              label="Password"
              name="password"
              type={showPassword ? 'text' : 'password'}
              value={form.password}
              onChange={handleChange}
              margin="normal"
              required
              disabled={loading}
              error={Boolean(fieldErrors.password)}
              helperText={fieldErrors.password || 'At least 6 characters'}
              slotProps={{ input: passwordInputSlot }}
            />

            {form.password && (
              <Box sx={{ mt: 0.75, mb: 0.75 }}>
                <LinearProgress
                  variant="determinate"
                  value={(strength / 4) * 100}
                  color={strengthLevel.color}
                  sx={{ height: 6, borderRadius: 3 }}
                />
                <Typography variant="caption" color="text.secondary" sx={{ mt: 0.25, display: 'block' }}>
                  Password strength: {strengthLevel.label}
                </Typography>
              </Box>
            )}

            <TextField
              fullWidth
              label="Confirm password"
              name="confirmPassword"
              type={showPassword ? 'text' : 'password'}
              value={form.confirmPassword}
              onChange={handleChange}
              margin="normal"
              required
              disabled={loading}
              error={Boolean(fieldErrors.confirmPassword)}
              helperText={fieldErrors.confirmPassword}
              slotProps={{ input: passwordInputSlot }}
            />

            <Button
              type="submit"
              fullWidth
              variant="contained"
              size="large"
              className="login-submit"
              endIcon={!loading && <ArrowForwardRoundedIcon />}
              disabled={loading}
            >
              {loading ? 'Creating account...' : 'Create account'}
            </Button>
          </form>

          <Box className="login-trust-row">
            <CheckCircleRoundedIcon />
            <Typography>Encrypted session · Workspace protected</Typography>
          </Box>

          <Typography className="login-register-prompt">
            Already have an account?{' '}
            <Link component={RouterLink} to="/login">
              Sign in
            </Link>
          </Typography>
        </Paper>
      </Box>
    </Box>
  );
};

export default Register;
