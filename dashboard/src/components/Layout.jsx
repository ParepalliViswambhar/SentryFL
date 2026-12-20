/**
 * Layout
 *
 * The app shell: a branded command sidebar, a translucent top bar, and the
 * routed content area. Mounts the single app-wide live subscription via
 * {@link useLiveExperiments} so realtime updates flow across every route.
 */

import { useEffect, useMemo, useState } from 'react';
import { Outlet, Link, useNavigate, useLocation } from 'react-router-dom';
import { useSelector, useDispatch } from 'react-redux';
import { selectCurrentUser, logout } from '../store/slices/authSlice';
import {
  Box,
  Drawer,
  AppBar,
  Toolbar,
  List,
  Typography,
  Divider,
  IconButton,
  ListItem,
  ListItemButton,
  ListItemIcon,
  ListItemText,
  Avatar,
  Chip,
  LinearProgress,
  Menu,
  MenuItem,
  Stack,
  Tooltip,
  useMediaQuery,
  useTheme,
  Badge,
} from '@mui/material';
import { alpha } from '@mui/material/styles';
import MenuIcon from '@mui/icons-material/Menu';
import AddIcon from '@mui/icons-material/Add';
import SecurityIcon from '@mui/icons-material/Security';
import HubRoundedIcon from '@mui/icons-material/HubRounded';
import HistoryRoundedIcon from '@mui/icons-material/HistoryRounded';
import TerminalRoundedIcon from '@mui/icons-material/TerminalRounded';
import RateReviewRoundedIcon from '@mui/icons-material/RateReviewRounded';
import LogoutIcon from '@mui/icons-material/Logout';
import AccountIcon from '@mui/icons-material/AccountCircle';
import NotificationsIcon from '@mui/icons-material/Notifications';
import ShieldRoundedIcon from '@mui/icons-material/ShieldRounded';
import NotificationHistory from './NotificationHistory';
import { ColorModeToggle } from '../theme/ColorModeContext';
import { ConnectionPill, LiveDot } from './ui';
import { fetchExperiments, selectActiveExperiments, selectAllExperiments } from '../store/slices/experimentsSlice';
import { progressOf, roundsOf, statusMeta } from '../utils/status';
import { getEffectiveRole } from '../utils/tokenUtils';
import useLiveExperiments from '../hooks/useLiveExperiments';

const drawerWidth = 272;

const ADMIN_NAV_ITEMS = [
  { text: 'Global Models', icon: <HubRoundedIcon />, path: '/' },
  { text: 'MIA Reports', icon: <SecurityIcon />, path: '/admin/mia' },
  { text: 'Client Feedback', icon: <RateReviewRoundedIcon />, path: '/admin/feedback' },
];

const CLIENT_NAV_ITEMS = [
  { text: 'New Experiment', icon: <AddIcon />, path: '/experiments/new' },
  { text: 'Old Experiments', icon: <HistoryRoundedIcon />, path: '/client' },
  { text: 'Scripts for Predictions', icon: <TerminalRoundedIcon />, path: '/client/predictions' },
  { text: 'Feedback of Model', icon: <RateReviewRoundedIcon />, path: '/client/feedback' },
];

const PAGE_TITLES = [
  [/^\/$/, 'Global Models'],
  [/^\/admin\/mia/, 'MIA Reports'],
  [/^\/admin\/feedback/, 'Client Feedback'],
  [/^\/experiments\/new$/, 'New Experiment'],
  [/^\/client\/predictions/, 'Scripts for Predictions'],
  [/^\/client\/feedback/, 'Feedback of Model'],
  [/^\/client/, 'Old Experiments'],
];
const titleFor = (pathname) => (PAGE_TITLES.find(([re]) => re.test(pathname)) || [null, 'SentryFL'])[1];

const Layout = () => {
  const theme = useTheme();
  const navigate = useNavigate();
  const location = useLocation();
  const dispatch = useDispatch();
  const isMobile = useMediaQuery(theme.breakpoints.down('md'));

  const currentUser = useSelector(selectCurrentUser);
  const notificationCount = useSelector((state) => state.notifications.notifications.length);
  const activeExperiments = useSelector(selectActiveExperiments);

  const detailMatch = location.pathname.match(/^\/experiments\/([^/]+)$/);
  const focusedId = detailMatch && detailMatch[1] !== 'new' ? detailMatch[1] : null;

  const { status: liveStatus } = useLiveExperiments(focusedId);

  const [mobileOpen, setMobileOpen] = useState(false);
  const [anchorEl, setAnchorEl] = useState(null);
  const [notificationHistoryOpen, setNotificationHistoryOpen] = useState(false);

  const handleUserMenuOpen = (event) => setAnchorEl(event.currentTarget);
  const handleUserMenuClose = () => setAnchorEl(null);
  const handleDrawerToggle = () => setMobileOpen((prev) => !prev);
  const handleLogout = async () => {
    await dispatch(logout());
    handleUserMenuClose();
    navigate('/login');
  };

  const isSelected = (path) => {
    if (path === '/' || path === '/client') return location.pathname === path;
    if (path === '/experiments') {
      return location.pathname.startsWith('/experiments') && location.pathname !== '/experiments/new';
    }
    return location.pathname === path || location.pathname.startsWith(`${path}/`);
  };

  const pageTitle = useMemo(() => titleFor(location.pathname), [location.pathname]);
  const effectiveRole = getEffectiveRole(currentUser);
  const isAdminView = effectiveRole === 'admin' || !effectiveRole;
  const allExperiments = useSelector(selectAllExperiments);
  const runningCount = isAdminView ? activeExperiments.filter((exp) => exp.status === 'running').length : 0;
  const navItems = isAdminView ? ADMIN_NAV_ITEMS : CLIENT_NAV_ITEMS;

  useEffect(() => {
    if (isAdminView && allExperiments.length === 0) {
      dispatch(fetchExperiments({ limit: 100 }));
    }
  }, [dispatch, isAdminView, allExperiments.length]);

  const iconCapsuleSx = (t) => ({
    border: `1px solid ${t.palette.divider}`,
    bgcolor: t.sentry?.surfaceSubtle || 'transparent',
    borderRadius: '10px',
    width: 36,
    height: 36,
    transition: 'all .18s ease',
    '&:hover': {
      borderColor: alpha(t.palette.primary.main, 0.45),
      bgcolor: alpha(t.palette.primary.main, 0.08),
    },
  });

  const drawerContent = (
    <Box sx={{ display: 'flex', flexDirection: 'column', height: '100%' }}>
      {/* Brand header */}
      <Box sx={{ px: 2.25, py: 2, display: 'flex', alignItems: 'center', gap: 1.5 }}>
        <Box
          sx={(t) => ({
            width: 38,
            height: 38,
            borderRadius: '12px',
            display: 'grid',
            placeItems: 'center',
            flexShrink: 0,
            color: '#ffffff',
            backgroundImage: t.sentry?.gradient,
            backgroundColor: t.palette.primary.main,
            boxShadow: t.sentry?.isDark
              ? `0 0 22px -6px ${alpha(t.palette.primary.main, 0.85)}`
              : `0 10px 20px -8px ${alpha(t.palette.primary.main, 0.55)}`,
          })}
        >
          <ShieldRoundedIcon sx={{ fontSize: 21 }} />
        </Box>
        <Box sx={{ minWidth: 0, lineHeight: 1.1 }}>
          <Typography variant="h6" component="div" sx={{ fontWeight: 800, letterSpacing: '-0.02em', lineHeight: 1.15 }}>
            SentryFL
          </Typography>
          <Typography variant="caption" color="text.secondary" sx={{ fontWeight: 600, display: 'block', mt: 0.15 }}>
            {!currentUser ? 'Federated Learning' : currentUser.role === 'admin' ? 'Admin control plane' : 'Client workspace'}
          </Typography>
        </Box>
      </Box>
      <Divider />

      {/* Primary navigation */}
      <Box sx={{ px: 2.25, pt: 2.25, pb: 0.5 }}>
        <Typography variant="overline" color="text.disabled" sx={{ fontSize: '0.65rem', letterSpacing: '0.1em' }}>
          {isAdminView ? 'Control Plane' : 'Workspace'}
        </Typography>
      </Box>
      <List sx={{ px: 0.5, py: 0.5 }}>
        {navItems.map((item) => {
          const selected = isSelected(item.path);
          return (
            <ListItem key={item.text} disablePadding sx={{ mb: 0.5 }}>
              <ListItemButton
                component={Link}
                to={item.path}
                selected={selected}
                onClick={isMobile ? handleDrawerToggle : undefined}
                sx={{
                  py: 1.05,
                  position: 'relative',
                  overflow: 'hidden',
                  ...(selected && {
                    '&::before': {
                      content: '""',
                      position: 'absolute',
                      left: 0,
                      top: '20%',
                      bottom: '20%',
                      width: 3.5,
                      borderRadius: '0 4px 4px 0',
                      bgcolor: 'primary.main',
                    },
                  }),
                }}
              >
                <ListItemIcon sx={{ minWidth: 38, '& svg': { fontSize: 20 } }}>{item.icon}</ListItemIcon>
                <ListItemText
                  primary={item.text}
                  sx={{ '& .MuiListItemText-primary': { fontWeight: selected ? 700 : 600, fontSize: '0.88rem' } }}
                />
                {item.path === '/' && activeExperiments.length > 0 && (
                  <Chip
                    size="small"
                    color="primary"
                    label={activeExperiments.length}
                    sx={{ height: 20, minWidth: 24, fontSize: '0.7rem', fontWeight: 700, '& .MuiChip-label': { px: 0.75 } }}
                  />
                )}
              </ListItemButton>
            </ListItem>
          );
        })}
      </List>

      {/* Active Runs rail — shown only to administrators */}
      {isAdminView && (
        <Box sx={{ mt: 'auto', pt: 1 }}>
          <Divider sx={{ mx: 2, mb: 1.5 }} />
          <Stack direction="row" sx={{ px: 2.25, pb: 1, alignItems: 'center', justifyContent: 'space-between' }}>
            <Typography variant="overline" color="text.secondary" sx={{ fontSize: '0.65rem', letterSpacing: '0.1em' }}>
              Active Runs
            </Typography>
            {activeExperiments.length > 0 && (
              <Typography variant="caption" fontWeight={700} color="primary.main" sx={{ fontFamily: (t) => t.sentry?.fontMono }}>
                {activeExperiments.length}
              </Typography>
            )}
          </Stack>
          <Box sx={{ px: 1.5, pb: 1.5, overflowY: 'auto', maxHeight: { md: '34vh' } }}>
            {activeExperiments.length === 0 ? (
              <Typography variant="caption" color="text.disabled" sx={{ px: 1 }}>
                No experiments running.
              </Typography>
            ) : (
              <Stack spacing={1}>
                {activeExperiments.map((exp) => {
                  const meta = statusMeta(exp.status);
                  const { current, total } = roundsOf(exp);
                  const pct = Math.round(progressOf(exp));
                  const dotColor = meta.color === 'default' ? 'primary' : meta.color;
                  return (
                    <Box
                      key={exp.id}
                      onClick={() => {
                        navigate(`/?experiment=${exp.id}`);
                        if (isMobile) handleDrawerToggle();
                      }}
                      sx={(t) => ({
                        p: 1.25,
                        borderRadius: '12px',
                        cursor: 'pointer',
                        bgcolor: t.sentry?.surfaceSubtle || 'action.hover',
                        border: `1px solid ${t.palette.divider}`,
                        transition: 'border-color .18s ease, transform .18s ease',
                        '&:hover': {
                          borderColor: alpha(t.palette.primary.main, 0.45),
                          transform: 'translateY(-1px)',
                        },
                      })}
                    >
                      <Stack direction="row" spacing={1} sx={{ alignItems: 'center', mb: 0.75 }}>
                        <LiveDot color={dotColor} size={7} pulse={meta.live} />
                        <Typography variant="caption" noWrap sx={{ fontWeight: 700, flexGrow: 1 }}>
                          {exp.name || exp.id}
                        </Typography>
                        <Typography variant="caption" color="text.secondary" sx={{ fontFamily: (t) => t.sentry?.fontMono, fontWeight: 700 }}>
                          {pct}%
                        </Typography>
                      </Stack>
                      <LinearProgress
                        variant="determinate"
                        value={Math.min(100, pct)}
                        color={dotColor}
                        sx={{ height: 4.5, mb: 0.6 }}
                      />
                      <Typography variant="caption" color="text.secondary" noWrap sx={{ display: 'block', fontSize: '0.68rem' }}>
                        {total ? `${meta.label} · round ${current}/${total}` : meta.label}
                      </Typography>
                    </Box>
                  );
                })}
              </Stack>
            )}
          </Box>
        </Box>
      )}

      {/* Privacy Guarantee Footer Badge */}
      <Box sx={{ p: 1.5, mt: isAdminView ? 0 : 'auto' }}>
        <Box
          sx={(t) => ({
            p: 1.5,
            borderRadius: '12px',
            backgroundImage: t.sentry?.gradientSoft,
            border: `1px solid ${alpha(t.palette.primary.main, 0.2)}`,
          })}
        >
          <Stack direction="row" spacing={1} sx={{ alignItems: 'center', mb: 0.35 }}>
            <ShieldRoundedIcon sx={{ fontSize: 15, color: 'primary.main' }} />
            <Typography variant="caption" fontWeight={800} color="primary.main">
              DP-FedAvg Protected
            </Typography>
          </Stack>
          <Typography variant="caption" color="text.secondary" sx={{ display: 'block', fontSize: '0.7rem', lineHeight: 1.35 }}>
            {isAdminView ? 'Zero raw client data on server' : 'Training stays strictly local'}
          </Typography>
        </Box>
      </Box>
    </Box>
  );

  return (
    <Box sx={{ display: 'flex', minHeight: '100vh' }}>
      <AppBar
        position="fixed"
        sx={{
          width: { md: `calc(100% - ${drawerWidth}px)` },
          ml: { md: `${drawerWidth}px` },
        }}
      >
        <Toolbar sx={{ gap: 1.25, minHeight: { xs: 62, sm: 68 }, px: { xs: 2, md: 3 } }}>
          <IconButton
            color="inherit"
            aria-label="open drawer"
            edge="start"
            onClick={handleDrawerToggle}
            sx={{ mr: 0.5, display: { md: 'none' } }}
          >
            <MenuIcon />
          </IconButton>

          <Box sx={{ flexGrow: 1, minWidth: 0 }}>
            <Typography variant="h6" noWrap sx={{ fontWeight: 800, lineHeight: 1.2, letterSpacing: '-0.02em' }}>
              {pageTitle}
            </Typography>
            <Typography variant="caption" color="text.secondary" noWrap sx={{ display: { xs: 'none', sm: 'block' } }}>
              {!isAdminView
                ? 'Edge client workspace · local data stays private'
                : runningCount > 0
                  ? `${runningCount} experiment${runningCount > 1 ? 's' : ''} training now`
                  : 'All federated services operational'}
            </Typography>
          </Box>

          <ConnectionPill status={liveStatus} sx={{ display: { xs: 'none', sm: 'flex' } }} />
          <ColorModeToggle sx={iconCapsuleSx} />

          <Tooltip title="Notifications">
            <IconButton
              color="inherit"
              onClick={() => setNotificationHistoryOpen(true)}
              aria-label="notification history"
              sx={iconCapsuleSx}
            >
              <Badge badgeContent={notificationCount} color="error">
                <NotificationsIcon sx={{ fontSize: 19 }} />
              </Badge>
            </IconButton>
          </Tooltip>

          <Divider orientation="vertical" flexItem sx={{ mx: 0.25, my: 2, display: { xs: 'none', sm: 'block' } }} />

          <Stack
            direction="row"
            spacing={1}
            sx={{ alignItems: 'center', pl: 0.5 }}
          >
            {currentUser && (
              <Box sx={{ display: { xs: 'none', md: 'block' }, textAlign: 'right', lineHeight: 1.15 }}>
                <Typography variant="body2" sx={{ fontWeight: 700, lineHeight: 1.15 }}>
                  {currentUser.username || currentUser.email}
                </Typography>
                <Typography variant="caption" color="text.secondary" sx={{ fontSize: '0.68rem', textTransform: 'uppercase', letterSpacing: '0.06em' }}>
                  {currentUser.role || 'user'}
                </Typography>
              </Box>
            )}
            <IconButton
              size="small"
              aria-label="account of current user"
              aria-controls="menu-appbar"
              aria-haspopup="true"
              onClick={handleUserMenuOpen}
              color="inherit"
              sx={{ p: 0.25 }}
            >
              <Avatar
                sx={(t) => ({
                  width: 36,
                  height: 36,
                  backgroundImage: t.sentry?.gradient,
                  bgcolor: 'primary.main',
                  color: '#ffffff',
                  fontWeight: 800,
                  fontSize: '0.9rem',
                  boxShadow: `0 6px 14px -6px ${alpha(t.palette.primary.main, 0.55)}`,
                })}
              >
                {currentUser?.username ? currentUser.username.charAt(0).toUpperCase() : <AccountIcon />}
              </Avatar>
            </IconButton>
          </Stack>

          <Menu
            id="menu-appbar"
            anchorEl={anchorEl}
            anchorOrigin={{ vertical: 'bottom', horizontal: 'right' }}
            keepMounted
            transformOrigin={{ vertical: 'top', horizontal: 'right' }}
            open={Boolean(anchorEl)}
            onClose={handleUserMenuClose}
            slotProps={{ paper: { sx: { mt: 1, minWidth: 200 } } }}
          >
            <MenuItem disabled sx={{ opacity: '1 !important' }}>
              <Box>
                <Typography variant="body2" fontWeight={700}>
                  {currentUser?.username || 'User'}
                </Typography>
                {currentUser?.email && (
                  <Typography variant="caption" color="text.secondary" display="block">
                    {currentUser.email}
                  </Typography>
                )}
                {currentUser?.role && (
                  <Typography variant="caption" color="text.secondary" display="block">
                    Role: {currentUser.role}
                  </Typography>
                )}
              </Box>
            </MenuItem>
            <Divider />
            <MenuItem onClick={handleLogout}>
              <ListItemIcon>
                <LogoutIcon fontSize="small" />
              </ListItemIcon>
              <ListItemText>Logout</ListItemText>
            </MenuItem>
          </Menu>
        </Toolbar>
      </AppBar>

      {/* Navigation drawer */}
      <Box component="nav" sx={{ width: { md: drawerWidth }, flexShrink: { md: 0 } }}>
        <Drawer
          variant="temporary"
          open={mobileOpen}
          onClose={handleDrawerToggle}
          ModalProps={{ keepMounted: true }}
          sx={{
            display: { xs: 'block', md: 'none' },
            '& .MuiDrawer-paper': { boxSizing: 'border-box', width: drawerWidth },
          }}
        >
          {drawerContent}
        </Drawer>
        <Drawer
          variant="permanent"
          open
          sx={{
            display: { xs: 'none', md: 'block' },
            '& .MuiDrawer-paper': { boxSizing: 'border-box', width: drawerWidth },
          }}
        >
          {drawerContent}
        </Drawer>
      </Box>

      {/* Main content */}
      <Box
        component="main"
        sx={{
          flexGrow: 1,
          width: { md: `calc(100% - ${drawerWidth}px)` },
          minHeight: '100vh',
          backgroundColor: 'transparent',
        }}
      >
        <Toolbar sx={{ minHeight: { xs: 62, sm: 68 } }} />
        <Box sx={{ p: { xs: 2, sm: 2.5, md: 3.5 }, maxWidth: 1480, mx: 'auto' }}>
          <Outlet />
        </Box>
      </Box>

      <NotificationHistory
        open={notificationHistoryOpen}
        onClose={() => setNotificationHistoryOpen(false)}
      />
    </Box>
  );
};

export default Layout;
