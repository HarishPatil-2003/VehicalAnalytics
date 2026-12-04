import { AlertTriangle, Database, Inbox, RefreshCw } from 'lucide-react';
import styles from './ui.module.css';

export function LoadingSkeleton({ rows = 4, height = 18 }) {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.65rem' }} aria-busy="true">
      {Array.from({ length: rows }).map((_, idx) => (
        <div
          key={idx}
          className={styles.skeletonBlock}
          style={{
            height: `${height}px`,
            width: idx === rows - 1 ? '68%' : '100%',
          }}
        />
      ))}
    </div>
  );
}

export function EmptyState({ icon: Icon = Inbox, title = 'No records available', message, action }) {
  return (
    <div className={styles.emptyState}>
      <Icon size={28} strokeWidth={1.6} aria-hidden="true" />
      <strong style={{ color: 'var(--text-primary)', fontSize: '0.92rem' }}>{title}</strong>
      {message ? <p style={{ fontSize: '0.82rem', maxWidth: '420px' }}>{message}</p> : null}
      {action ? <div style={{ marginTop: '0.45rem' }}>{action}</div> : null}
    </div>
  );
}

export function ErrorBanner({ error, onRetry, isStaleNotice = false }) {
  if (!error) return null;
  const isDbDown =
    error.code === 'DATABASE_UNAVAILABLE' || error.status === 503;

  return (
    <div
      className={`${styles.banner} ${isStaleNotice ? styles.bannerWarn : styles.bannerError}`}
      role="alert"
    >
      <div style={{ display: 'flex', gap: '0.65rem', alignItems: 'flex-start' }}>
        {isDbDown ? (
          <Database size={18} style={{ flexShrink: 0, marginTop: '2px' }} />
        ) : (
          <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: '2px' }} />
        )}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '0.2rem' }}>
          <strong>
            {isDbDown
              ? 'PostgreSQL Database Unavailable (HTTP 503)'
              : isStaleNotice
                ? 'Showing Previously Loaded Data — Refresh Error'
                : error.code || 'Backend Request Error'}
          </strong>
          <span style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
            {error.message || 'Unable to reach the FastAPI analytics server.'}
          </span>
          {isDbDown ? (
            <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
              Verify PostgreSQL 19.0 is running on port 5432 and check System Health diagnostics.
            </span>
          ) : null}
        </div>
      </div>
      {onRetry ? (
        <button type="button" className={styles.btnSecondary} onClick={onRetry}>
          <RefreshCw size={14} />
          <span>Retry</span>
        </button>
      ) : null}
    </div>
  );
}
