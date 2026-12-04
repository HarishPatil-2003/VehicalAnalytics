import styles from './ui.module.css';

const VARIANT_CLASSES = {
  success: styles.badgeSuccess,
  warning: styles.badgeWarning,
  danger: styles.badgeDanger,
  info: styles.badgeInfo,
  neutral: styles.badgeNeutral,
};

export function StatusBadge({ variant = 'neutral', children, title }) {
  const cls = VARIANT_CLASSES[variant] || styles.badgeNeutral;
  return (
    <span className={`${styles.badge} ${cls}`} title={title}>
      {children}
    </span>
  );
}

export function DirectionBadge({ direction }) {
  if (direction === 'A_TO_B') {
    return <StatusBadge variant="info">A → B</StatusBadge>;
  }
  if (direction === 'B_TO_A') {
    return <StatusBadge variant="warning">B → A</StatusBadge>;
  }
  return <StatusBadge variant="neutral">{direction || '—'}</StatusBadge>;
}

export function RunStatusBadge({ status }) {
  const lower = String(status || '').toLowerCase();
  if (lower === 'completed') return <StatusBadge variant="success">Completed</StatusBadge>;
  if (lower === 'running') return <StatusBadge variant="info">Running</StatusBadge>;
  if (lower === 'queued') return <StatusBadge variant="warning">Queued</StatusBadge>;
  if (lower === 'cancelled') return <StatusBadge variant="neutral">Cancelled</StatusBadge>;
  if (lower === 'failed') return <StatusBadge variant="danger">Failed</StatusBadge>;
  return <StatusBadge variant="neutral">{status || 'Unknown'}</StatusBadge>;
}
