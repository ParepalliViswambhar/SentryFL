/**
 * Surface primitives
 *
 * The structural building blocks every page composes from: a page header, a
 * titled content panel, a KPI stat tile, and an empty-state placeholder. All
 * colours resolve from theme tokens so they re-skin seamlessly with the
 * light/dark toggle. Token reads are defensive (`theme.sentry?.x`) so the
 * primitives still render cleanly under MUI's default theme in unit tests.
 *
 * @module components/ui/surfaces
 */

import PropTypes from 'prop-types';
import { Box, Card, Stack, Typography } from '@mui/material';
import { alpha } from '@mui/material/styles';

/** Page title block: crisp heading, optional eyebrow/subtitle, icon badge, right-aligned actions. */
export function PageHeader({ title, subtitle, eyebrow, actions, icon }) {
  return (
    <Stack
      direction={{ xs: 'column', sm: 'row' }}
      sx={{
        mb: 3,
        justifyContent: 'space-between',
        alignItems: { xs: 'flex-start', sm: 'center' },
        gap: 2,
      }}
    >
      <Stack direction="row" sx={{ alignItems: 'center', gap: 1.75, minWidth: 0 }}>
        {icon && (
          <Box
            sx={(theme) => ({
              display: 'grid',
              placeItems: 'center',
              width: 48,
              height: 48,
              borderRadius: '14px',
              flexShrink: 0,
              color: theme.sentry?.isDark ? theme.palette.primary.light : '#ffffff',
              backgroundImage: theme.sentry?.isDark
                ? theme.sentry?.gradientSoft
                : theme.sentry?.gradient,
              backgroundColor: theme.sentry?.isDark
                ? alpha(theme.palette.background.paper, 0.72)
                : theme.palette.primary.main,
              border: theme.sentry?.isDark
                ? `1px solid ${alpha(theme.palette.primary.main, 0.42)}`
                : 'none',
              boxShadow: theme.sentry?.isDark
                ? `0 0 28px -8px ${alpha(theme.palette.primary.main, 0.7)}`
                : `0 10px 22px -10px ${alpha(theme.palette.primary.main, 0.55)}`,
              '& svg': { fontSize: 24 },
            })}
          >
            {icon}
          </Box>
        )}
        <Box sx={{ minWidth: 0 }}>
          {eyebrow && (
            <Typography
              variant="overline"
              color="primary.main"
              sx={{ display: 'block', lineHeight: 1.2, mb: 0.25 }}
            >
              {eyebrow}
            </Typography>
          )}
          <Typography
            variant="h4"
            sx={(theme) => ({
              lineHeight: 1.15,
              color: theme.palette.text.primary,
              letterSpacing: '-0.025em',
            })}
          >
            {title}
          </Typography>
          {subtitle && (
            <Typography variant="body2" color="text.secondary" sx={{ mt: 0.5, maxWidth: 720 }}>
              {subtitle}
            </Typography>
          )}
        </Box>
      </Stack>
      {actions && (
        <Stack direction="row" sx={{ gap: 1, flexWrap: 'wrap', flexShrink: 0, alignItems: 'center' }}>
          {actions}
        </Stack>
      )}
    </Stack>
  );
}

PageHeader.propTypes = {
  title: PropTypes.node.isRequired,
  subtitle: PropTypes.node,
  eyebrow: PropTypes.node,
  actions: PropTypes.node,
  icon: PropTypes.node,
};

/** A titled glass content surface. The header row is omitted when no title/action is given. */
export function Panel({ title, subtitle, icon, action, children, sx, contentSx }) {
  return (
    <Card sx={{ p: 0, overflow: 'hidden', ...sx }}>
      {(title || action) && (
        <Stack
          direction={{ xs: 'column', sm: 'row' }}
          sx={{
            px: { xs: 2, sm: 2.75 },
            py: 2,
            borderBottom: (t) => `1px solid ${t.palette.divider}`,
            bgcolor: (t) => t.sentry?.surfaceSubtle || 'transparent',
            alignItems: { xs: 'flex-start', sm: 'center' },
            justifyContent: 'space-between',
            gap: 1.5,
          }}
        >
          <Stack direction="row" spacing={1.25} sx={{ alignItems: 'center', minWidth: 0 }}>
            {icon && (
              <Box
                sx={(theme) => ({
                  width: 32,
                  height: 32,
                  borderRadius: '10px',
                  display: 'grid',
                  placeItems: 'center',
                  flexShrink: 0,
                  color: 'primary.main',
                  bgcolor: alpha(theme.palette.primary.main, theme.sentry?.isDark ? 0.14 : 0.09),
                  border: `1px solid ${alpha(theme.palette.primary.main, 0.22)}`,
                  '& svg': { fontSize: 18 },
                })}
              >
                {icon}
              </Box>
            )}
            <Box sx={{ minWidth: 0 }}>
              {title && (
                <Typography variant="h6" sx={{ lineHeight: 1.25 }}>
                  {title}
                </Typography>
              )}
              {subtitle && (
                <Typography variant="body2" color="text.secondary" sx={{ mt: 0.25, fontSize: '0.82rem' }}>
                  {subtitle}
                </Typography>
              )}
            </Box>
          </Stack>
          {action && <Box sx={{ flexShrink: 0 }}>{action}</Box>}
        </Stack>
      )}
      <Box sx={{ p: { xs: 2, sm: 2.75 }, ...contentSx }}>{children}</Box>
    </Card>
  );
}

Panel.propTypes = {
  title: PropTypes.node,
  subtitle: PropTypes.node,
  icon: PropTypes.node,
  action: PropTypes.node,
  children: PropTypes.node,
  sx: PropTypes.object,
  contentSx: PropTypes.object,
};

/**
 * Rich KPI tile: large tabular value, label, optional icon inside a tinted
 * badge, subtle top gradient rule, corner aura glow, and hover elevation.
 */
export function StatTile({ label, value, icon, accent = 'primary', hint, sx }) {
  return (
    <Card
      sx={[
        (theme) => {
          const paletteEntry = theme.palette[accent] || theme.palette.primary;
          const main = paletteEntry.main;
          const isDark = theme.sentry?.isDark ?? theme.palette.mode === 'dark';
          return {
            p: 2.25,
            height: '100%',
            position: 'relative',
            overflow: 'hidden',
            '&::before': {
              content: '""',
              position: 'absolute',
              left: 0,
              right: 0,
              top: 0,
              height: 3,
              backgroundImage: `linear-gradient(90deg, ${main}, ${alpha(main, 0.15)})`,
            },
            '&::after': {
              content: '""',
              position: 'absolute',
              top: -40,
              insetInlineEnd: -28,
              width: 120,
              height: 120,
              borderRadius: '50%',
              background: alpha(main, isDark ? 0.14 : 0.08),
              filter: 'blur(24px)',
              pointerEvents: 'none',
            },
            '&:hover': {
              transform: 'translateY(-2px)',
              borderColor: alpha(main, isDark ? 0.48 : 0.36),
              boxShadow: isDark
                ? `0 16px 36px -18px ${alpha(main, 0.45)}`
                : `0 16px 32px -18px ${alpha(main, 0.28)}`,
            },
          };
        },
        sx,
      ]}
    >
      <Box sx={{ position: 'relative', zIndex: 1, display: 'flex', flexDirection: 'column', height: '100%' }}>
        <Stack direction="row" sx={{ justifyContent: 'space-between', alignItems: 'center', gap: 1 }}>
          <Typography variant="overline" color="text.secondary" sx={{ letterSpacing: '0.07em', lineHeight: 1.2 }}>
            {label}
          </Typography>
          {icon && (
            <Box
              sx={(theme) => {
                const main = theme.palette[accent]?.main || theme.palette.primary.main;
                const isDark = theme.sentry?.isDark ?? theme.palette.mode === 'dark';
                return {
                  width: 34,
                  height: 34,
                  borderRadius: '10px',
                  display: 'grid',
                  placeItems: 'center',
                  flexShrink: 0,
                  color: main,
                  bgcolor: alpha(main, isDark ? 0.15 : 0.1),
                  border: `1px solid ${alpha(main, isDark ? 0.28 : 0.18)}`,
                  '& svg': { fontSize: 18 },
                };
              }}
            >
              {icon}
            </Box>
          )}
        </Stack>
        <Typography
          variant="h3"
          sx={{
            mt: 1,
            lineHeight: 1.12,
            fontVariantNumeric: 'tabular-nums',
            fontFamily: (theme) => theme.sentry?.fontMono,
            letterSpacing: '-0.03em',
          }}
        >
          {value}
        </Typography>
        {hint && (
          <Typography variant="caption" color="text.secondary" sx={{ mt: 0.75, display: 'block', lineHeight: 1.4 }}>
            {hint}
          </Typography>
        )}
      </Box>
    </Card>
  );
}

StatTile.propTypes = {
  label: PropTypes.node.isRequired,
  value: PropTypes.node.isRequired,
  icon: PropTypes.node,
  accent: PropTypes.string,
  hint: PropTypes.node,
  sx: PropTypes.object,
};

/** Centered placeholder for empty lists / no-data panels, with a soft gradient icon halo. */
export function EmptyState({ icon, title, description, action, sx }) {
  return (
    <Stack sx={{ py: 6, px: 3, textAlign: 'center', alignItems: 'center', justifyContent: 'center', gap: 1.5, ...sx }}>
      {icon && (
        <Box
          sx={(theme) => ({
            display: 'grid',
            placeItems: 'center',
            width: 64,
            height: 64,
            borderRadius: '20px',
            color: 'primary.main',
            backgroundImage: theme.sentry?.gradientSoft,
            backgroundColor: theme.sentry?.gradientSoft ? undefined : theme.sentry?.surfaceAlt,
            border: `1px solid ${alpha(theme.palette.primary.main, 0.28)}`,
            boxShadow: `0 12px 26px -14px ${alpha(theme.palette.primary.main, 0.4)}`,
          })}
        >
          {icon}
        </Box>
      )}
      <Typography variant="h6">{title}</Typography>
      {description && (
        <Typography variant="body2" color="text.secondary" sx={{ maxWidth: 440 }}>
          {description}
        </Typography>
      )}
      {action && <Box sx={{ mt: 1 }}>{action}</Box>}
    </Stack>
  );
}

EmptyState.propTypes = {
  icon: PropTypes.node,
  title: PropTypes.node.isRequired,
  description: PropTypes.node,
  action: PropTypes.node,
  sx: PropTypes.object,
};
