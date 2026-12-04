import { useEffect, useState } from 'react';
import { X } from 'lucide-react';
import { fetchEventDetail } from '../../api/analyticsApi.js';
import { usePreferences } from '../../context/PreferencesContext.jsx';
import { useApiClient } from '../../hooks/usePollingResource.js';
import { formatConfidence, formatTimestamp } from '../../utils/formatters.js';
import { ColorSwatch } from '../ui/ColorSwatch.jsx';
import { ErrorBanner, LoadingSkeleton } from '../ui/StateNotice.jsx';
import { DirectionBadge } from '../ui/StatusBadge.jsx';
import styles from '../ui/ui.module.css';

export function EventDetailModal({ eventUuid, onClose }) {
  const client = useApiClient();
  const { timestampMode } = usePreferences();
  const [state, setState] = useState({ loading: true, data: null, error: null });

  useEffect(() => {
    if (!eventUuid) return undefined;
    const controller = new AbortController();
    setState({ loading: true, data: null, error: null });
    fetchEventDetail(client, eventUuid, controller.signal)
      .then((res) => {
        if (!controller.signal.aborted) {
          setState({ loading: false, data: res.data, error: null });
        }
      })
      .catch((err) => {
        if (!controller.signal.aborted && err?.code !== 'REQUEST_CANCELED') {
          setState({ loading: false, data: null, error: err });
        }
      });
    return () => controller.abort();
  }, [client, eventUuid]);

  useEffect(() => {
    if (!eventUuid) return undefined;
    const onKey = (e) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [eventUuid, onClose]);

  if (!eventUuid) return null;

  const ev = state.data;

  return (
    <div
      className={styles.modalOverlay}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
      role="dialog"
      aria-modal="true"
      aria-labelledby="event-modal-title"
    >
      <div className={styles.modalCard}>
        <header className={styles.panelHeader}>
          <div className={styles.panelTitleGroup}>
            <h2 id="event-modal-title" className={styles.panelTitle}>
              Crossing Event Audit Record
            </h2>
            <span className="mono" style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>
              {eventUuid}
            </span>
          </div>
          <button
            type="button"
            className={styles.btnSecondary}
            onClick={onClose}
            aria-label="Close event details"
          >
            <X size={15} />
            <span>Close</span>
          </button>
        </header>

        <div className={styles.panelBody}>
          {state.loading ? (
            <LoadingSkeleton rows={6} height={22} />
          ) : state.error ? (
            <ErrorBanner error={state.error} />
          ) : ev ? (
            <div className={styles.kvGrid}>
              <div className={styles.kvItem}>
                <span className={styles.kvLabel}>Event UUID</span>
                <span className={`${styles.kvVal} mono`}>{ev.event_uuid}</span>
              </div>
              <div className={styles.kvItem}>
                <span className={styles.kvLabel}>DB Row ID / Local Event</span>
                <span className={`${styles.kvVal} mono tabular`}>
                  #{ev.id} (local #{ev.local_event_id})
                </span>
              </div>
              <div className={styles.kvItem}>
                <span className={styles.kvLabel}>Pipeline Run</span>
                <span className={`${styles.kvVal} mono`}>
                  Run #{ev.run_id} ({ev.run_uuid || '—'})
                </span>
              </div>
              <div className={styles.kvItem}>
                <span className={styles.kvLabel}>Camera / Line</span>
                <span className={`${styles.kvVal} mono`}>
                  {ev.camera_id} / {ev.line_id}
                </span>
              </div>
              <div className={styles.kvItem}>
                <span className={styles.kvLabel}>SORT Track ID</span>
                <span className={`${styles.kvVal} mono tabular`}>Track #{ev.track_id}</span>
              </div>
              <div className={styles.kvItem}>
                <span className={styles.kvLabel}>Direction</span>
                <div className={styles.kvVal}>
                  <DirectionBadge direction={ev.direction} />
                </div>
              </div>
              <div className={styles.kvItem}>
                <span className={styles.kvLabel}>Vehicle Class & Confidence</span>
                <span className={`${styles.kvVal} tabular`}>
                  {ev.vehicle_class} ({formatConfidence(ev.detection_confidence)})
                </span>
              </div>
              <div className={styles.kvItem}>
                <span className={styles.kvLabel}>Body Color & Samples</span>
                <div
                  className={styles.kvVal}
                  style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}
                >
                  <ColorSwatch color={ev.vehicle_color} />
                  <span className="mono tabular" style={{ fontSize: '0.78rem' }}>
                    {formatConfidence(ev.color_confidence)} ({ev.color_sample_count} samples)
                  </span>
                </div>
              </div>
              <div className={styles.kvItem}>
                <span className={styles.kvLabel}>Crossing Position & Frame</span>
                <span className={`${styles.kvVal} mono tabular`}>
                  ({Number(ev.crossing_x).toFixed(2)}, {Number(ev.crossing_y).toFixed(2)}) · Frame{' '}
                  {ev.frame_index ?? '—'}
                </span>
              </div>
              <div className={styles.kvItem}>
                <span className={styles.kvLabel}>Crossing Timestamp</span>
                <span className={`${styles.kvVal} mono tabular`}>
                  {formatTimestamp(ev.event_timestamp, timestampMode)}
                </span>
              </div>
              <div className={styles.kvItem}>
                <span className={styles.kvLabel}>DB Created At</span>
                <span className={`${styles.kvVal} mono tabular`}>
                  {formatTimestamp(ev.created_at, timestampMode)}
                </span>
              </div>
              <div className={styles.kvItem}>
                <span className={styles.kvLabel}>DB Updated At</span>
                <span className={`${styles.kvVal} mono tabular`}>
                  {formatTimestamp(ev.updated_at, timestampMode)}
                </span>
              </div>
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
}
