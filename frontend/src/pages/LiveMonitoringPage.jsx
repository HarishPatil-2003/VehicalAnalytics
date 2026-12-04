import { useCallback, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { Activity, ArrowRight, Cpu, Globe, MonitorPlay, Radio, Server } from 'lucide-react';
import {
  fetchDatabaseHealth,
  fetchPipelineRuns,
  fetchRecentEvents,
  fetchStreamHealth,
} from '../api/analyticsApi.js';
import { WebRtcStreamPlayer } from '../components/telemetry/WebRtcStreamPlayer.jsx';
import { ColorSwatch } from '../components/ui/ColorSwatch.jsx';
import { KpiCard } from '../components/ui/KpiCard.jsx';
import { Panel } from '../components/ui/Panel.jsx';
import { EmptyState, ErrorBanner, LoadingSkeleton } from '../components/ui/StateNotice.jsx';
import { DirectionBadge, RunStatusBadge, StatusBadge } from '../components/ui/StatusBadge.jsx';
import ui from '../components/ui/ui.module.css';
import { usePreferences } from '../context/PreferencesContext.jsx';
import { usePollingResource } from '../hooks/usePollingResource.js';
import { formatNumber, formatTimestamp, shortUuid } from '../utils/formatters.js';

export function LiveMonitoringPage({ globalTick = 0 }) {
  const { defaultCameraId, streamPlaybackUrl, timestampMode } = usePreferences();
  const [playbackState, setPlaybackState] = useState({
    phase: 'idle',
    detail: '',
    width: 0,
    height: 0,
    fps: null,
    currentTime: 0,
    readyState: 0,
    iceState: 'new',
  });

  const handlePlaybackChange = useCallback((next) => {
    setPlaybackState((prev) => {
      if (
        prev.phase === next.phase &&
        prev.detail === next.detail &&
        prev.width === next.width &&
        prev.height === next.height &&
        prev.fps === next.fps &&
        Math.abs((prev.currentTime || 0) - (next.currentTime || 0)) < 0.05 &&
        prev.readyState === next.readyState
      ) {
        return prev;
      }
      return next;
    });
  }, []);

  const cameraFilter = useMemo(
    () => (defaultCameraId ? { camera_id: defaultCameraId } : {}),
    [defaultCameraId]
  );

  const { data, loading, error, isStale, refresh } = usePollingResource(
    async (client, signal) => {
      const [streamRes, eventsRes, runsRes, dbHealth] = await Promise.all([
        fetchStreamHealth(client, signal),
        fetchRecentEvents(client, { limit: 6, offset: 0, ...cameraFilter }, signal).catch(
          (err) => ({ __err: err })
        ),
        fetchPipelineRuns(client, { limit: 3, offset: 0, ...cameraFilter }, signal).catch(
          () => null
        ),
        fetchDatabaseHealth(client, signal)
          .then((r) => r.data)
          .catch(() => null),
      ]);
      return {
        stream: streamRes.data,
        events: eventsRes?.__err ? null : eventsRes.data,
        eventsError: eventsRes?.__err || null,
        runs: runsRes?.data || null,
        db: dbHealth,
      };
    },
    [cameraFilter, globalTick]
  );

  const stream = data?.stream;
  const mediamtx = stream?.mediamtx;
  const rtsp = stream?.rtsp_ingestion;
  const signaling = stream?.webrtc_signaling;
  const browser = stream?.browser_playback;
  const pipeline = stream?.pipeline_processing;

  const recentEvents = data?.events?.items || [];
  const latestRun = data?.runs?.items?.[0] || null;

  const mtStatus = mediamtx?.reachable ? 'Online' : loading && !data ? 'Checking...' : 'Offline';
  const rtspStatus = rtsp?.stream_active
    ? 'Streaming'
    : rtsp?.listening
      ? 'Idle'
      : loading && !data
        ? 'Checking...'
        : 'Offline';

  const sigReady = Boolean(signaling ? signaling.available : browser?.available);
  const sigEndpointUp = Boolean(signaling ? signaling.endpoint_ready : browser?.server_reachable);
  const sigConfigured = signaling ? Boolean(signaling.enabled) : Boolean(browser?.configured);
  const sigStatus = sigReady
    ? 'WHEP Ready'
    : sigEndpointUp
      ? 'Waiting'
      : sigConfigured
        ? loading && !data
          ? 'Checking...'
          : 'Offline'
        : 'Disabled';

  const playbackCardValue = (() => {
    switch (playbackState.phase) {
      case 'connected':
        return playbackState.width > 0 ? 'Playing Live' : 'Track Ready';
      case 'connecting':
        return 'Connecting';
      case 'reconnecting':
        return 'Reconnecting';
      case 'error':
        return 'Error';
      case 'unavailable':
        return 'Unavailable';
      default:
        return loading && !data ? 'Checking...' : 'Unavailable';
    }
  })();

  const playbackCardSub =
    playbackState.phase === 'connected' && playbackState.width > 0
      ? `${playbackState.width}×${playbackState.height}${playbackState.fps !== null ? ` · ${playbackState.fps} fps` : ''}`
      : browser?.whep_url || 'No active browser feed';

  const playbackTone =
    playbackState.phase === 'connected'
      ? 'mint'
      : playbackState.phase === 'connecting' || playbackState.phase === 'reconnecting'
        ? 'amber'
        : 'rose';

  const activeRunsCount = Number(pipeline?.active_runs ?? 0);
  const pipeStatus = activeRunsCount > 0 ? `Running (${activeRunsCount})` : 'Idle';

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.95rem' }}>
      {error ? (
        <ErrorBanner error={error} isStaleNotice={isStale} onRetry={refresh} />
      ) : null}
      {data?.eventsError ? (
        <ErrorBanner error={data.eventsError} onRetry={refresh} />
      ) : null}

      <div className={ui.grid5}>
        <KpiCard
          label="MediaMTX Server"
          value={mtStatus}
          subtitle={`${mediamtx?.host || '127.0.0.1'}:${mediamtx?.rtsp_port || 8554} · :${mediamtx?.webrtc_port || 8889}`}
          icon={Server}
          tone={mediamtx?.reachable ? 'mint' : 'rose'}
        />
        <KpiCard
          label="RTSP Ingestion"
          value={rtspStatus}
          subtitle={rtsp?.url || 'rtsp://127.0.0.1:8554/traffic'}
          icon={Radio}
          tone={rtsp?.stream_active ? 'mint' : rtsp?.listening ? 'amber' : 'rose'}
        />
        <KpiCard
          label="WebRTC Signaling"
          value={sigStatus}
          subtitle={signaling?.whep_url || browser?.whep_url || 'WHEP disabled'}
          icon={Globe}
          tone={sigReady ? 'mint' : sigEndpointUp ? 'amber' : 'rose'}
        />
        <KpiCard
          label="Browser Playback"
          value={playbackCardValue}
          subtitle={playbackCardSub}
          icon={MonitorPlay}
          tone={playbackTone}
        />
        <KpiCard
          label="CV Pipeline"
          value={pipeStatus}
          subtitle={`${formatNumber(data?.events?.pagination?.total ?? 0)} persisted crossings`}
          icon={Cpu}
          tone={activeRunsCount > 0 ? 'indigo' : 'blue'}
        />
      </div>

      <div className={ui.gridLiveSplit}>
        <Panel
          title="Live Camera Stream"
          subtitle="MediaMTX WebRTC (WHEP) browser video alongside OpenCV RTSP ingestion"
          icon={Radio}
          action={
            <StatusBadge
              variant={
                playbackState.phase === 'connected'
                  ? 'success'
                  : sigReady || sigEndpointUp
                    ? 'warning'
                    : 'danger'
              }
            >
              {playbackState.phase === 'connected'
                ? 'Live WebRTC Active'
                : sigReady
                  ? 'Signaling Ready'
                  : sigEndpointUp
                    ? 'Waiting for RTSP'
                    : 'Server Offline'}
            </StatusBadge>
          }
        >
          {loading && !data ? (
            <LoadingSkeleton rows={7} height={30} />
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem' }}>
              <WebRtcStreamPlayer
                streamHealth={stream}
                customPlaybackUrl={streamPlaybackUrl}
                cameraLabel={defaultCameraId || 'camera-001'}
                onRefreshHealth={refresh}
                onPlaybackChange={handlePlaybackChange}
              />

              <details className={ui.disclosure}>
                <summary>
                  <span>Streaming Protocol & MediaMTX Endpoint Diagnostics</span>
                  <span className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                    {mediamtx?.config_path || 'video-ingestion/mediamtx.yml'}
                  </span>
                </summary>
                <div className={ui.disclosureBody}>
                  <div className={ui.kvGrid}>
                    <div className={ui.kvItem}>
                      <span className={ui.kvLabel}>RTSP Ingestion URI (OpenCV / FFmpeg)</span>
                      <span className={`${ui.kvVal} mono`}>{rtsp?.url || '—'}</span>
                    </div>
                    <div className={ui.kvItem}>
                      <span className={ui.kvLabel}>WebRTC WHEP Endpoint (Browser)</span>
                      <span className={`${ui.kvVal} mono`}>
                        {signaling?.whep_url || browser?.whep_url || 'Disabled'}
                      </span>
                    </div>
                    <div className={ui.kvItem}>
                      <span className={ui.kvLabel}>WebRTC Signaling Probe</span>
                      <span className={ui.kvVal}>
                        {signaling?.reason || (sigReady ? 'WHEP OPTIONS 204 OK' : 'Unavailable')}
                      </span>
                    </div>
                    <div className={ui.kvItem}>
                      <span className={ui.kvLabel}>Browser Media State</span>
                      <span className={ui.kvVal}>
                        {playbackState.detail || browser?.reason || 'Probing'}
                      </span>
                    </div>
                  </div>
                  <div style={{ marginTop: '0.75rem' }}>
                    <Link to="/settings" className={ui.btnSecondary}>
                      <span>Override Custom Playback URL in Settings</span>
                    </Link>
                  </div>
                </div>
              </details>
            </div>
          )}
        </Panel>

        <Panel
          title="Live Crossing Detections"
          subtitle="Recent PostgreSQL crossings"
          icon={Activity}
          action={
            <Link to="/events" className={ui.btnSecondary} style={{ height: '30px', fontSize: '0.74rem' }}>
              <span>All Events</span>
              <ArrowRight size={13} />
            </Link>
          }
        >
          {loading && !data ? (
            <LoadingSkeleton rows={6} height={24} />
          ) : recentEvents.length === 0 ? (
            <EmptyState
              title="No crossings yet"
              message="Start stream_manager.py and pipeline.py to stream live crossings."
            />
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.55rem' }}>
              {recentEvents.map((ev) => (
                <div
                  key={ev.event_uuid}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: '0.5rem',
                    padding: '0.58rem 0.72rem',
                    borderRadius: 'var(--radius-sm)',
                    border: '1px solid var(--border-subtle)',
                    backgroundColor: 'var(--bg-panel-elevated)',
                    boxShadow: 'var(--neu-inset)',
                  }}
                >
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '0.14rem', minWidth: 0 }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.42rem' }}>
                      <strong style={{ fontSize: '0.83rem', color: 'var(--text-primary)' }}>
                        {ev.vehicle_class}
                      </strong>
                      <span className="mono" style={{ fontSize: '0.71rem', color: 'var(--text-muted)' }}>
                        #{ev.track_id} · {shortUuid(ev.event_uuid)}
                      </span>
                    </div>
                    <span className="mono tabular" style={{ fontSize: '0.7rem', color: 'var(--text-secondary)' }}>
                      {formatTimestamp(ev.event_timestamp, timestampMode)}
                    </span>
                  </div>

                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', flexShrink: 0 }}>
                    <ColorSwatch color={ev.vehicle_color} />
                    <DirectionBadge direction={ev.direction} />
                  </div>
                </div>
              ))}
            </div>
          )}
        </Panel>
      </div>

      {latestRun ? (
        <Panel title="Latest Pipeline Session" noBodyPadding>
          <div className={ui.tableWrap}>
            <table className={ui.table}>
              <thead>
                <tr>
                  <th>Run</th>
                  <th>Status</th>
                  <th>Camera</th>
                  <th>Source</th>
                  <th>Models</th>
                  <th>Frames / Tracks / Crossings</th>
                  <th>Started</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td className="mono">#{latestRun.id}</td>
                  <td>
                    <RunStatusBadge status={latestRun.status} />
                  </td>
                  <td className="mono">{latestRun.camera_id}</td>
                  <td className="mono">{String(latestRun.source_uri).split(/[/\\]/).pop()}</td>
                  <td className="mono" style={{ fontSize: '0.75rem' }}>
                    {latestRun.model_name} / {latestRun.segmentation_model || '—'} /{' '}
                    {latestRun.color_model || '—'}
                  </td>
                  <td className="mono tabular">
                    {latestRun.total_frames} / {latestRun.confirmed_tracks} /{' '}
                    {latestRun.total_crossings}
                  </td>
                  <td className="mono tabular">
                    {formatTimestamp(latestRun.started_at, timestampMode)}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </Panel>
      ) : null}
    </div>
  );
}
