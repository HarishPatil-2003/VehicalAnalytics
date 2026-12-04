import { Cpu, Database, Globe, Radio, RefreshCw, Server } from 'lucide-react';
import {
  fetchAppHealth,
  fetchBootstrapHealth,
  fetchDatabaseHealth,
  fetchStreamHealth,
} from '../api/analyticsApi.js';
import { KpiCard } from '../components/ui/KpiCard.jsx';
import { Panel } from '../components/ui/Panel.jsx';
import { ErrorBanner, LoadingSkeleton } from '../components/ui/StateNotice.jsx';
import { StatusBadge } from '../components/ui/StatusBadge.jsx';
import ui from '../components/ui/ui.module.css';
import { usePreferences } from '../context/PreferencesContext.jsx';
import { usePollingResource } from '../hooks/usePollingResource.js';
import { formatTimestamp } from '../utils/formatters.js';

export function SystemHealthPage({ globalTick = 0 }) {
  const { effectiveApiBaseUrl, timestampMode } = usePreferences();

  const { data, loading, error, isStale, lastUpdatedAt, refresh } = usePollingResource(
    async (client, signal) => {
      const [appRes, bootstrapRes, streamRes, dbProbe] = await Promise.all([
        fetchAppHealth(client, signal),
        fetchBootstrapHealth(client, signal),
        fetchStreamHealth(client, signal)
          .then((r) => r.data)
          .catch(() => null),
        fetchDatabaseHealth(client, signal)
          .then((res) => ({ ok: true, payload: res.data, error: null }))
          .catch((err) => ({ ok: false, payload: err.details || null, error: err })),
      ]);
      return {
        app: appRes.data,
        bootstrap: bootstrapRes.data,
        streamHealth: streamRes,
        db: dbProbe,
      };
    },
    [globalTick]
  );

  const app = data?.app;
  const bootstrap = data?.bootstrap;
  const streamHealth = data?.streamHealth;
  const mediamtx = streamHealth?.mediamtx;
  const rtsp = streamHealth?.rtsp_ingestion;
  const signaling = streamHealth?.webrtc_signaling;
  const browser = streamHealth?.browser_playback;
  const pipeline = streamHealth?.pipeline_processing;
  const dbInfo = data?.db?.payload;
  const dbError = data?.db?.error;
  const dbConnected = Boolean(data?.db?.ok && dbInfo?.connected);
  const poolStats = dbInfo?.pool_stats;
  const legacyStream = app?.stream_playback;

  const mtOnline = Boolean(mediamtx?.reachable);
  const rtspActive = Boolean(rtsp?.stream_active);
  const rtspListening = Boolean(rtsp?.listening);
  const signalingReady = Boolean(signaling ? signaling.available : browser?.available);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.9rem' }}>
      {error ? (
        <ErrorBanner error={error} isStaleNotice={isStale} onRetry={refresh} />
      ) : null}
      {dbError ? <ErrorBanner error={dbError} onRetry={refresh} /> : null}

      <div className={ui.grid3}>
        <KpiCard
          label="FastAPI Service"
          value={app?.status === 'ok' ? 'Online' : loading ? 'Checking...' : 'Unavailable'}
          subtitle={`${app?.service || 'Vehicle Analytics API'} v${app?.version || '0.7.0'}`}
          icon={Server}
          tone={app?.status === 'ok' ? 'mint' : 'rose'}
        />
        <KpiCard
          label="PostgreSQL 19.0"
          value={dbConnected ? 'Connected' : loading && !data ? 'Checking...' : 'Unavailable'}
          subtitle={
            dbConnected && dbInfo?.latency_ms !== undefined
              ? `SELECT 1 latency: ${dbInfo.latency_ms} ms`
              : dbError?.message || 'Pool check pending'
          }
          icon={Database}
          tone={dbConnected ? 'mint' : 'rose'}
        />
        <KpiCard
          label="MediaMTX Server"
          value={mtOnline ? 'Online' : loading && !data ? 'Checking...' : 'Offline'}
          subtitle={
            mediamtx
              ? `${mediamtx.host}:${mediamtx.rtsp_port} RTSP · :${mediamtx.webrtc_port} WebRTC`
              : 'No stream probe data'
          }
          icon={Server}
          tone={mtOnline ? 'mint' : 'rose'}
        />
        <KpiCard
          label="RTSP Ingestion"
          value={
            rtspActive
              ? 'Streaming'
              : rtspListening
                ? 'Idle'
                : loading && !data
                  ? 'Checking...'
                  : 'Offline'
          }
          subtitle={rtsp?.url || app?.rtsp_url || 'rtsp://127.0.0.1:8554/traffic'}
          icon={Radio}
          tone={rtspActive ? 'mint' : rtspListening ? 'amber' : 'rose'}
        />
        <KpiCard
          label="WebRTC Signaling"
          value={
            signalingReady
              ? 'WHEP Ready'
              : (signaling?.status === 'waiting_for_stream' || browser?.status === 'waiting_for_stream')
                ? 'Waiting'
                : loading && !data
                  ? 'Checking...'
                  : mtOnline && browser?.configured === false
                    ? 'Disabled'
                    : 'Offline'
          }
          subtitle={
            signaling?.http_status
              ? `HTTP ${signaling.http_status} · ${signaling.whep_url || browser?.whep_url || ''}`
              : signaling?.whep_url || browser?.whep_url || browser?.reason || 'WHEP signaling status'
          }
          icon={Globe}
          tone={signalingReady ? 'mint' : browser?.configured ? 'amber' : 'rose'}
        />
        <KpiCard
          label="OpenVINO & Pipeline"
          value={app?.openvino_device || bootstrap?.openvino_device || 'CPU'}
          subtitle={
            pipeline
              ? `${pipeline.active_runs} active run(s) · pool ${poolStats ? `${poolStats.pool_available}/${poolStats.pool_max}` : '—'}`
              : 'Intel OpenVINO baseline runtime'
          }
          icon={Cpu}
          tone={(pipeline?.active_runs ?? 0) > 0 ? 'indigo' : 'blue'}
        />
      </div>

      <div className={ui.grid2}>
        <Panel
          title="Backend & Environment Metadata"
          subtitle={`Target API: ${effectiveApiBaseUrl}`}
          icon={Server}
          action={
            <button type="button" className={ui.btnSecondary} onClick={refresh}>
              <RefreshCw size={13} />
              <span>Probe Now</span>
            </button>
          }
        >
          {loading && !data ? (
            <LoadingSkeleton rows={5} height={20} />
          ) : (
            <div className={ui.kvGrid}>
              <div className={ui.kvItem}>
                <span className={ui.kvLabel}>App Status</span>
                <div className={ui.kvVal}>
                  <StatusBadge variant={app?.status === 'ok' ? 'success' : 'danger'}>
                    {app?.status === 'ok' ? 'Healthy' : 'Offline'}
                  </StatusBadge>
                </div>
              </div>
              <div className={ui.kvItem}>
                <span className={ui.kvLabel}>Environment / Phase</span>
                <span className={ui.kvVal}>
                  {app?.environment || '—'} · {app?.phase || '—'}
                </span>
              </div>
              <div className={ui.kvItem}>
                <span className={ui.kvLabel}>Default Camera ID</span>
                <span className={`${ui.kvVal} mono`}>{app?.camera_id || '—'}</span>
              </div>
              <div className={ui.kvItem}>
                <span className={ui.kvLabel}>Last Probe Time</span>
                <span className={`${ui.kvVal} mono tabular`}>
                  {formatTimestamp(lastUpdatedAt, timestampMode)}
                </span>
              </div>
            </div>
          )}
        </Panel>

        <Panel
          title="PostgreSQL Pool Diagnostics"
          subtitle="Shared psycopg_pool metrics (no credentials exposed)"
          icon={Database}
        >
          {loading && !data ? (
            <LoadingSkeleton rows={5} height={20} />
          ) : (
            <div className={ui.kvGrid}>
              <div className={ui.kvItem}>
                <span className={ui.kvLabel}>Database & User</span>
                <span className={`${ui.kvVal} mono`}>
                  {dbInfo?.database_name || '—'} ({dbInfo?.username || '—'})
                </span>
              </div>
              <div className={ui.kvItem}>
                <span className={ui.kvLabel}>Ping Latency</span>
                <span className={`${ui.kvVal} mono tabular`}>
                  {dbInfo?.latency_ms !== undefined && dbInfo?.latency_ms !== null
                    ? `${dbInfo.latency_ms} ms`
                    : '—'}
                </span>
              </div>
              <div className={ui.kvItem} style={{ gridColumn: '1 / -1' }}>
                <span className={ui.kvLabel}>Server Version</span>
                <span className={`${ui.kvVal} mono`} style={{ fontSize: '0.76rem' }}>
                  {dbInfo?.server_version || 'Unavailable'}
                </span>
              </div>
              <div className={ui.kvItem}>
                <span className={ui.kvLabel}>Pool Size (Min / Max / Cur)</span>
                <span className={`${ui.kvVal} mono tabular`}>
                  {poolStats
                    ? `${poolStats.pool_min ?? '—'} / ${poolStats.pool_max ?? '—'} / ${poolStats.pool_size ?? '—'}`
                    : '—'}
                </span>
              </div>
              <div className={ui.kvItem}>
                <span className={ui.kvLabel}>Open / Waiting</span>
                <span className={`${ui.kvVal} mono tabular`}>
                  {poolStats
                    ? `${poolStats.connections_num ?? 0} total · ${poolStats.requests_waiting ?? 0} waiting`
                    : '—'}
                </span>
              </div>
            </div>
          )}
        </Panel>
      </div>

      <details className={ui.disclosure}>
        <summary>
          <span>MediaMTX Streaming & Protocol Diagnostics</span>
          <span className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
            {mediamtx?.config_path || legacyStream?.config_path || 'video-ingestion/mediamtx.yml'}
          </span>
        </summary>
        <div className={ui.disclosureBody}>
          <div className={ui.kvGrid}>
            <div className={ui.kvItem}>
              <span className={ui.kvLabel}>RTSP URL</span>
              <span className={`${ui.kvVal} mono`}>{rtsp?.url || app?.rtsp_url || '—'}</span>
            </div>
            <div className={ui.kvItem}>
              <span className={ui.kvLabel}>WebRTC WHEP Endpoint</span>
              <span className={`${ui.kvVal} mono`}>
                {signaling?.whep_url || browser?.whep_url || 'Disabled'}
              </span>
            </div>
            <div className={ui.kvItem}>
              <span className={ui.kvLabel}>Protocol Flags</span>
              <span className={`${ui.kvVal} mono`}>
                rtsp={String(Boolean(legacyStream?.rtsp_enabled ?? rtsp?.enabled))} · webrtc=
                {String(Boolean(legacyStream?.webrtc_enabled ?? browser?.configured))} · hls=
                {String(Boolean(legacyStream?.hls_enabled))}
              </span>
            </div>
            <div className={ui.kvItem}>
              <span className={ui.kvLabel}>Signaling & Playback Diagnostics</span>
              <span className={ui.kvVal}>
                {signalingReady
                  ? `WHEP OPTIONS ready (${signaling?.http_status ? `HTTP ${signaling.http_status}` : '204'}); MediaMTX ice/WHEP operational`
                  : signaling?.reason || browser?.reason || (loading ? 'Probing MediaMTX stream status...' : 'Stream probe unavailable')}
              </span>
            </div>
          </div>
        </div>
      </details>
    </div>
  );
}
