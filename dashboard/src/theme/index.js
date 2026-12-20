/**
 * SentryFL design system — "Precision privacy console"
 *
 * A single token-driven theme factory producing a crisp, high-contrast light OR
 * dark Material-UI theme built around layered glass surfaces, disciplined
 * teal→cyan→indigo accents, subtle depth shadows, and rich atmospheric canvas
 * gradients. Every colour resolves to a token so the top-bar toggle re-skins
 * the entire product coherently.
 *
 * Non-standard tokens live under `theme.sentry.*`. Components read them
 * defensively (`theme.sentry?.x`) because a few unit tests render primitives
 * without the app ThemeProvider, and MUI's default theme has no `sentry` key.
 *
 * @module theme
 */

import { createTheme, alpha } from '@mui/material/styles';

export const FONT_SANS =
  "'Manrope', ui-sans-serif, system-ui, -apple-system, 'Segoe UI', sans-serif";
export const FONT_MONO =
  "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, 'Liberation Mono', monospace";

export const CHART_SERIES = [
  '#0ea5e9', // sky
  '#6366f1', // indigo
  '#10b981', // emerald
  '#f59e0b', // amber
  '#ec4899', // pink
  '#14b8a6', // teal
  '#f43f5e', // rose
  '#8b5cf6', // violet
];

const DARK = {
  primary: { main: '#22d3ee', light: '#67e8f9', dark: '#0891b2', contrastText: '#04121a' },
  secondary: { main: '#818cf8', light: '#a5b4fc', dark: '#4f46e5', contrastText: '#0f0e2b' },
  success: { main: '#34d399', light: '#6ee7b7', dark: '#059669', contrastText: '#04160e' },
  warning: { main: '#fbbf24', light: '#fcd34d', dark: '#d97706', contrastText: '#1a1204' },
  error: { main: '#fb7185', light: '#fda4af', dark: '#e11d48', contrastText: '#1f060c' },
  info: { main: '#38bdf8', light: '#7dd3fc', dark: '#0284c7', contrastText: '#04121a' },
  background: { default: '#060b16', paper: '#0e172a' },
  surfaceAlt: '#111c33',
  surfaceSubtle: 'rgba(15,23,42,0.52)',
  text: { primary: '#eef4ff', secondary: '#94a3b8', disabled: '#64748b' },
  divider: 'rgba(148,163,184,0.16)',
  accentGlow: 'rgba(34,211,238,0.45)',
  glassBg: 'rgba(14,23,42,0.72)',
  glassBorder: 'rgba(148,163,184,0.16)',
  glassHighlight: 'linear-gradient(180deg, rgba(255,255,255,0.06), rgba(255,255,255,0) 40%)',
  glassShadow:
    '0 1px 0 rgba(255,255,255,0.06) inset, 0 20px 44px -22px rgba(0,0,0,0.78), 0 4px 14px -6px rgba(0,0,0,0.5)',
  pageBackground:
    'radial-gradient(1100px 680px at 8% -8%, rgba(34,211,238,0.14), transparent 58%),' +
    'radial-gradient(1000px 680px at 100% 0%, rgba(129,140,248,0.15), transparent 55%),' +
    'radial-gradient(900px 800px at 50% 118%, rgba(52,211,153,0.08), transparent 60%),' +
    'linear-gradient(180deg, #060b16 0%, #091224 100%)',
  gradient: 'linear-gradient(135deg, #22d3ee 0%, #3b82f6 52%, #818cf8 100%)',
  gradientSoft: 'linear-gradient(135deg, rgba(34,211,238,0.16), rgba(129,140,248,0.16))',
  inputBg: 'rgba(9,16,32,0.72)',
  codeBg: '#070d19',
  codeBorder: 'rgba(148,163,184,0.18)',
};

const LIGHT = {
  primary: { main: '#0d9488', light: '#14b8a6', dark: '#0f766e', contrastText: '#ffffff' },
  secondary: { main: '#4f46e5', light: '#6366f1', dark: '#4338ca', contrastText: '#ffffff' },
  success: { main: '#059669', light: '#10b981', dark: '#047857', contrastText: '#ffffff' },
  warning: { main: '#d97706', light: '#f59e0b', dark: '#b45309', contrastText: '#ffffff' },
  error: { main: '#e11d48', light: '#f43f5e', dark: '#be123c', contrastText: '#ffffff' },
  info: { main: '#0284c7', light: '#0ea5e9', dark: '#0369a1', contrastText: '#ffffff' },
  background: { default: '#f4f7fb', paper: '#ffffff' },
  surfaceAlt: '#eef3f8',
  surfaceSubtle: '#f8fafc',
  text: { primary: '#0f172a', secondary: '#475569', disabled: '#94a3b8' },
  divider: 'rgba(15,23,42,0.09)',
  accentGlow: 'rgba(13,148,136,0.22)',
  glassBg: 'rgba(255,255,255,0.92)',
  glassBorder: 'rgba(15,23,42,0.08)',
  glassHighlight: 'linear-gradient(180deg, rgba(255,255,255,0.9), rgba(248,250,252,0.35) 100%)',
  glassShadow:
    '0 1px 0 rgba(255,255,255,0.9) inset, 0 1px 3px rgba(15,23,42,0.04), 0 14px 34px -22px rgba(15,23,42,0.22)',
  pageBackground:
    'radial-gradient(1100px 620px at 0% 0%, rgba(20,184,166,0.10), transparent 56%),' +
    'radial-gradient(960px 620px at 100% 4%, rgba(79,70,229,0.09), transparent 54%),' +
    'radial-gradient(900px 720px at 55% 110%, rgba(14,165,233,0.07), transparent 60%),' +
    'linear-gradient(180deg, #f4f7fb 0%, #edf2f8 100%)',
  gradient: 'linear-gradient(135deg, #0f766e 0%, #0d9488 45%, #0284c7 100%)',
  gradientSoft: 'linear-gradient(135deg, rgba(13,148,136,0.10), rgba(79,70,229,0.09))',
  inputBg: '#ffffff',
  codeBg: '#0b1220',
  codeBorder: 'rgba(15,23,42,0.18)',
};

const tokensFor = (mode) => (mode === 'light' ? LIGHT : DARK);

const buildTypography = () => ({
  fontFamily: FONT_SANS,
  h1: { fontWeight: 800, fontSize: '2.5rem', letterSpacing: '-0.03em', lineHeight: 1.08 },
  h2: { fontWeight: 800, fontSize: '1.95rem', letterSpacing: '-0.025em', lineHeight: 1.14 },
  h3: { fontWeight: 800, fontSize: '1.55rem', letterSpacing: '-0.02em', lineHeight: 1.18 },
  h4: { fontWeight: 800, fontSize: '1.35rem', letterSpacing: '-0.02em', lineHeight: 1.2 },
  h5: { fontWeight: 700, fontSize: '1.1rem', letterSpacing: '-0.01em' },
  h6: { fontWeight: 700, fontSize: '0.96rem', letterSpacing: '-0.01em' },
  subtitle1: { fontWeight: 600 },
  subtitle2: { fontWeight: 600 },
  body2: { lineHeight: 1.55 },
  button: { textTransform: 'none', fontWeight: 600, letterSpacing: '0.005em' },
  overline: { fontWeight: 700, letterSpacing: '0.09em', fontSize: '0.68rem' },
});

const softChipStyle = (color, isDark) => ({
  backgroundColor: alpha(color.main, isDark ? 0.16 : 0.10),
  color: isDark ? color.light : color.dark,
  border: `1px solid ${alpha(color.main, isDark ? 0.34 : 0.24)}`,
  '& .MuiChip-icon': { color: isDark ? color.light : color.dark },
  '& .MuiChip-deleteIcon': { color: isDark ? color.light : color.dark },
});

export function createAppTheme(mode = 'dark') {
  const isDark = mode !== 'light';
  const t = tokensFor(mode);
  const softShadow = isDark
    ? '0 1px 2px rgba(0,0,0,0.45), 0 12px 28px rgba(0,0,0,0.42)'
    : '0 1px 2px rgba(15,23,42,0.05), 0 12px 30px -10px rgba(15,23,42,0.12)';
  const glassBlur = 'blur(16px) saturate(145%)';
  const chromeBlur = 'blur(20px) saturate(165%)';

  return createTheme({
    palette: {
      mode: isDark ? 'dark' : 'light',
      primary: t.primary,
      secondary: t.secondary,
      success: t.success,
      warning: t.warning,
      error: t.error,
      info: t.info,
      background: t.background,
      text: t.text,
      divider: t.divider,
      action: {
        hover: alpha(t.primary.main, isDark ? 0.1 : 0.055),
        selected: alpha(t.primary.main, isDark ? 0.16 : 0.095),
      },
    },
    sentry: {
      surfaceAlt: t.surfaceAlt,
      surfaceSubtle: t.surfaceSubtle,
      accentGlow: t.accentGlow,
      fontMono: FONT_MONO,
      chartSeries: CHART_SERIES,
      softShadow,
      isDark,
      glassBg: t.glassBg,
      glassBorder: t.glassBorder,
      glassHighlight: t.glassHighlight,
      glassShadow: t.glassShadow,
      glassBlur,
      pageBackground: t.pageBackground,
      gradient: t.gradient,
      gradientSoft: t.gradientSoft,
      codeBg: t.codeBg,
      codeBorder: t.codeBorder,
    },
    typography: buildTypography(),
    shape: { borderRadius: 12 },
    components: {
      MuiCssBaseline: {
        styleOverrides: {
          ':root': { colorScheme: isDark ? 'dark' : 'light' },
          html: { background: t.background.default },
          body: {
            backgroundColor: t.background.default,
            backgroundImage: t.pageBackground,
            backgroundAttachment: 'fixed',
            backgroundRepeat: 'no-repeat',
            backgroundSize: 'cover',
            minHeight: '100vh',
          },
          '*::-webkit-scrollbar': { width: 9, height: 9 },
          '*::-webkit-scrollbar-track': { background: 'transparent' },
          '*::-webkit-scrollbar-thumb': {
            backgroundColor: alpha(t.text.secondary, isDark ? 0.28 : 0.26),
            borderRadius: 999,
            border: `2px solid ${t.background.default}`,
          },
          '*::-webkit-scrollbar-thumb:hover': {
            backgroundColor: alpha(t.text.secondary, 0.5),
          },
          '::selection': { backgroundColor: alpha(t.primary.main, 0.24) },
        },
      },
      MuiPaper: {
        defaultProps: { elevation: 0 },
        styleOverrides: {
          root: { backgroundImage: 'none' },
          outlined: {
            borderColor: t.glassBorder,
            boxShadow: isDark
              ? 'none'
              : '0 1px 2px rgba(15,23,42,0.03), 0 8px 24px -18px rgba(15,23,42,0.16)',
          },
        },
      },
      MuiCard: {
        defaultProps: { elevation: 0 },
        styleOverrides: {
          root: {
            backgroundColor: t.glassBg,
            backgroundImage: t.glassHighlight,
            backdropFilter: glassBlur,
            WebkitBackdropFilter: glassBlur,
            border: `1px solid ${t.glassBorder}`,
            borderRadius: 16,
            boxShadow: t.glassShadow,
            transition: 'border-color .2s ease, box-shadow .2s ease, transform .2s ease',
          },
        },
      },
      MuiButton: {
        defaultProps: { disableElevation: true },
        styleOverrides: {
          root: {
            borderRadius: 10,
            paddingInline: 16,
            minHeight: 38,
            fontWeight: 600,
            flexShrink: 0,
            whiteSpace: 'nowrap',
            transition: 'all .18s cubic-bezier(0.22, 1, 0.36, 1)',
            '&:active': { transform: 'translateY(1px)' },
          },
          sizeSmall: {
            minHeight: 34,
            paddingInline: 13,
            fontSize: '0.8125rem',
            borderRadius: 9,
          },
          sizeLarge: {
            minHeight: 46,
            paddingInline: 22,
            borderRadius: 12,
          },
          startIcon: {
            marginLeft: 0,
            marginRight: 7,
            flexShrink: 0,
            '& > *:nth-of-type(1)': { fontSize: '1.05rem' },
          },
          endIcon: {
            marginLeft: 7,
            marginRight: 0,
            flexShrink: 0,
            '& > *:nth-of-type(1)': { fontSize: '1.05rem' },
          },
          containedPrimary: {
            backgroundImage: t.gradient,
            color: t.primary.contrastText,
            boxShadow: isDark
              ? `0 0 0 1px ${alpha(t.primary.main, 0.38)}, 0 10px 24px -8px ${alpha(t.primary.main, 0.55)}`
              : `0 1px 2px ${alpha(t.primary.dark, 0.25)}, 0 10px 22px -10px ${alpha(t.primary.main, 0.55)}`,
            '&:hover': {
              backgroundImage: t.gradient,
              filter: 'brightness(1.06)',
              boxShadow: isDark
                ? `0 0 0 1px ${alpha(t.primary.light, 0.5)}, 0 12px 28px -8px ${alpha(t.primary.main, 0.65)}`
                : `0 2px 6px ${alpha(t.primary.dark, 0.2)}, 0 14px 26px -10px ${alpha(t.primary.main, 0.6)}`,
            },
            '&.Mui-disabled': {
              backgroundImage: 'none',
              backgroundColor: alpha(t.text.disabled, 0.16),
              color: t.text.disabled,
              boxShadow: 'none',
            },
          },
          containedError: {
            boxShadow: `0 8px 18px -10px ${alpha(t.error.main, 0.55)}`,
          },
          outlined: {
            borderColor: isDark ? 'rgba(148,163,184,0.28)' : 'rgba(15,23,42,0.16)',
            backgroundColor: isDark ? 'rgba(15,23,42,0.35)' : '#ffffff',
            '&:hover': {
              borderColor: alpha(t.primary.main, 0.5),
              backgroundColor: alpha(t.primary.main, isDark ? 0.08 : 0.04),
            },
          },
          outlinedError: {
            borderColor: alpha(t.error.main, isDark ? 0.45 : 0.34),
            '&:hover': {
              borderColor: t.error.main,
              backgroundColor: alpha(t.error.main, 0.07),
            },
          },
          outlinedWarning: {
            borderColor: alpha(t.warning.main, isDark ? 0.45 : 0.36),
            '&:hover': {
              borderColor: t.warning.main,
              backgroundColor: alpha(t.warning.main, 0.08),
            },
          },
          outlinedSecondary: {
            borderColor: alpha(t.secondary.main, isDark ? 0.45 : 0.34),
            '&:hover': {
              borderColor: t.secondary.main,
              backgroundColor: alpha(t.secondary.main, 0.07),
            },
          },
          text: {
            '&:hover': { backgroundColor: alpha(t.primary.main, isDark ? 0.12 : 0.07) },
          },
        },
      },
      MuiAppBar: {
        defaultProps: { elevation: 0, color: 'transparent' },
        styleOverrides: {
          root: {
            backgroundColor: alpha(t.background.paper, isDark ? 0.68 : 0.78),
            backdropFilter: chromeBlur,
            WebkitBackdropFilter: chromeBlur,
            borderBottom: `1px solid ${t.glassBorder}`,
            color: t.text.primary,
          },
        },
      },
      MuiDrawer: {
        styleOverrides: {
          paper: {
            backgroundColor: alpha(t.background.paper, isDark ? 0.78 : 0.88),
            backdropFilter: chromeBlur,
            WebkitBackdropFilter: chromeBlur,
            borderRight: `1px solid ${t.glassBorder}`,
          },
        },
      },
      MuiChip: {
        styleOverrides: {
          root: {
            fontWeight: 600,
            borderRadius: 999,
            letterSpacing: '0.01em',
          },
          sizeSmall: {
            height: 24,
            fontSize: '0.73rem',
          },
          label: { paddingInline: 10 },
          labelSmall: { paddingInline: 9 },
          outlined: {
            borderColor: isDark ? 'rgba(148,163,184,0.24)' : 'rgba(15,23,42,0.14)',
            backgroundColor: isDark ? 'rgba(15,23,42,0.4)' : '#f8fafc',
          },
          filledPrimary: softChipStyle(t.primary, isDark),
          filledSecondary: softChipStyle(t.secondary, isDark),
          filledSuccess: softChipStyle(t.success, isDark),
          filledWarning: softChipStyle(t.warning, isDark),
          filledError: softChipStyle(t.error, isDark),
          filledInfo: softChipStyle(t.info, isDark),
        },
      },
      MuiLinearProgress: {
        styleOverrides: {
          root: {
            height: 7,
            borderRadius: 999,
            backgroundColor: alpha(t.text.secondary, isDark ? 0.18 : 0.14),
          },
          bar: { borderRadius: 999 },
        },
      },
      MuiListItemButton: {
        styleOverrides: {
          root: {
            borderRadius: 10,
            marginInline: 8,
            transition: 'all .18s ease',
            '&.Mui-selected': {
              backgroundImage: t.gradientSoft,
              color: isDark ? t.primary.light : t.primary.dark,
              boxShadow: `inset 0 0 0 1px ${alpha(t.primary.main, isDark ? 0.28 : 0.2)}`,
              '& .MuiListItemIcon-root': { color: t.primary.main },
              '&:hover': { backgroundImage: t.gradientSoft },
            },
          },
        },
      },
      MuiTableHead: {
        styleOverrides: {
          root: {
            '& .MuiTableCell-head': {
              backgroundColor: t.surfaceSubtle,
              color: t.text.secondary,
              fontSize: '0.72rem',
              fontWeight: 700,
              textTransform: 'uppercase',
              letterSpacing: '0.06em',
              borderBottom: `1px solid ${t.divider}`,
              paddingBlock: 11,
            },
          },
        },
      },
      MuiTableBody: {
        styleOverrides: {
          root: {
            '& .MuiTableRow-root': {
              transition: 'background-color .15s ease',
              '&:hover': {
                backgroundColor: alpha(t.primary.main, isDark ? 0.06 : 0.03),
              },
              '&:last-child .MuiTableCell-root': { borderBottom: 0 },
            },
          },
        },
      },
      MuiTableCell: {
        styleOverrides: {
          root: { borderColor: t.divider, paddingBlock: 12 },
        },
      },
      MuiOutlinedInput: {
        styleOverrides: {
          root: {
            borderRadius: 10,
            backgroundColor: t.inputBg,
            transition: 'box-shadow .18s ease, border-color .18s ease',
            '& .MuiOutlinedInput-notchedOutline': {
              borderColor: isDark ? 'rgba(148,163,184,0.22)' : 'rgba(15,23,42,0.14)',
            },
            '&:hover .MuiOutlinedInput-notchedOutline': {
              borderColor: isDark ? 'rgba(148,163,184,0.38)' : 'rgba(15,23,42,0.28)',
            },
            '&.Mui-focused': {
              boxShadow: `0 0 0 3px ${alpha(t.primary.main, isDark ? 0.2 : 0.14)}`,
            },
            '&.Mui-focused .MuiOutlinedInput-notchedOutline': {
              borderColor: t.primary.main,
              borderWidth: 1.5,
            },
          },
        },
      },
      MuiInputLabel: {
        styleOverrides: {
          root: {
            fontSize: '0.88rem',
            '&.MuiInputLabel-shrink': {
              fontWeight: 600,
              letterSpacing: '0.01em',
            },
          },
        },
      },
      MuiAccordion: {
        defaultProps: { elevation: 0 },
        styleOverrides: {
          root: {
            backgroundColor: t.glassBg,
            border: `1px solid ${t.glassBorder}`,
            borderRadius: '14px !important',
            overflow: 'hidden',
            '&:before': { display: 'none' },
          },
        },
      },
      MuiAlert: {
        styleOverrides: {
          root: {
            borderRadius: 12,
            border: '1px solid',
            backdropFilter: 'none',
            WebkitBackdropFilter: 'none',
            alignItems: 'center',
          },
          standardInfo: {
            borderColor: alpha(t.info.main, isDark ? 0.34 : 0.22),
            backgroundColor: alpha(t.info.main, isDark ? 0.12 : 0.06),
          },
          standardSuccess: {
            borderColor: alpha(t.success.main, isDark ? 0.34 : 0.22),
            backgroundColor: alpha(t.success.main, isDark ? 0.12 : 0.06),
          },
          standardWarning: {
            borderColor: alpha(t.warning.main, isDark ? 0.36 : 0.26),
            backgroundColor: alpha(t.warning.main, isDark ? 0.12 : 0.07),
          },
          standardError: {
            borderColor: alpha(t.error.main, isDark ? 0.34 : 0.24),
            backgroundColor: alpha(t.error.main, isDark ? 0.12 : 0.06),
          },
        },
      },
      MuiTooltip: {
        styleOverrides: {
          tooltip: {
            backgroundColor: isDark ? '#1e293b' : '#0f172a',
            fontSize: '0.75rem',
            fontWeight: 500,
            borderRadius: 8,
            padding: '6px 10px',
            border: `1px solid ${alpha('#ffffff', 0.1)}`,
          },
        },
      },
      MuiDivider: {
        styleOverrides: {
          root: { borderColor: t.divider },
        },
      },
      MuiMenu: {
        styleOverrides: {
          paper: {
            borderRadius: 12,
            border: `1px solid ${t.glassBorder}`,
            boxShadow: softShadow,
          },
        },
      },
    },
  });
}
