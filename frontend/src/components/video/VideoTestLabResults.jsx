import { Download, Layers } from 'lucide-react';
import {
  formatConfidence,
  formatNumber,
  formatTimestamp,
} from '../../utils/formatters.js';
import { ColorSwatch } from '../ui/ColorSwatch.jsx';
import { Panel } from '../ui/Panel.jsx';
import { EmptyState } from '../ui/StateNotice.jsx';
import { DirectionBadge, StatusBadge } from '../ui/StatusBadge.jsx';
import ui from '../ui/ui.module.css';

export function VideoTestLabResults({
  resultsData,
  effectiveApiBaseUrl,
  timestampMode,
}) {
  if (!resultsData) {
    return (
      <Panel
        title="6. Analysis Results (Detection · SORT · Crossings · Color)"
        subtitle="Select a completed or cancelled run to inspect full PostgreSQL and CV pipeline outputs"
        icon={Layers}
      >
        <EmptyState
          title="No run results loaded"
          message="Run analysis on the selected video or pick a completed run from Run History below."
        />
      </Panel>
    );
  }

  const { job, detection_stats: det, tracking_stats: trk, crossing_stats: cross, color_stats: col } =
    resultsData;
  const runId = job?.run_id;
  const tracks = trk?.tracks || [];
  const events = cross?.events || [];
  const classEntries = Object.entries(det?.class_counts || {});
  const colorDist = col?.distribution || [];
  const byLine = Object.entries(cross?.by_line || {});

  const jsonExportUrl = runId
    ? `${String(effectiveApiBaseUrl || 'http://127.0.0.1:8000').replace(/\/+$/, '')}/api/v1/jobs/${runId}/export?format=json`
    : '#';
  const csvExportUrl = runId
    ? `${String(effectiveApiBaseUrl || 'http://127.0.0.1:8000').replace(/\/+$/, '')}/api/v1/jobs/${runId}/export?format=csv`
    : '#';

  return (
    <Panel
      title={`6. Analysis Results — Run #${runId ?? '—'}`}
      subtitle={`Persisted CV outputs for ${job?.video_name || 'selected video'} (${det?.avg_processing_fps ?? 0} fps avg)`}
      icon={Layers}
      action={
        runId ? (
          <div style={{ display: 'flex', gap: '0.45rem', flexWrap: 'wrap' }}>
            <a href={csvExportUrl} download className={ui.btnSecondary} style={{ height: '30px', fontSize: '0.73rem' }}>
              <Download size={13} />
              <span>Export Crossings CSV</span>
            </a>
            <a href={jsonExportUrl} download className={ui.btnPrimary} style={{ height: '30px', fontSize: '0.73rem' }}>
              <Download size={13} />
              <span>Export Run JSON</span>
            </a>
          </div>
        ) : null
      }
    >
      <div style={{ display: 'flex', flexDirection: 'column', gap: '0.9rem' }}>
        <div className={ui.grid4}>
          <div className={ui.kvItem}>
            <span className={ui.kvLabel}>Detection Throughput</span>
            <span className={`${ui.kvVal} mono tabular`}>
              {formatNumber(det?.total_frames_processed)}f · {formatNumber(det?.frames_with_detections)} det-frames
            </span>
            <span style={{ fontSize: '0.71rem', color: 'var(--text-secondary)' }}>
              {formatNumber(det?.total_detections)} detections ({det?.avg_inference_ms ?? 0} ms YOLO26s)
            </span>
          </div>

          <div className={ui.kvItem}>
            <span className={ui.kvLabel}>SORT Tracking</span>
            <span className={`${ui.kvVal} mono tabular`}>
              {formatNumber(trk?.confirmed_tracks)} confirmed · peak {formatNumber(trk?.active_tracks_peak ?? 0)}
            </span>
            <span style={{ fontSize: '0.71rem', color: 'var(--text-secondary)' }}>
              avg SORT {det?.avg_tracking_ms ?? 0} ms/frame
            </span>
          </div>

          <div className={ui.kvItem}>
            <span className={ui.kvLabel}>Line Crossings</span>
            <span className={`${ui.kvVal} mono tabular`}>
              {formatNumber(cross?.total_crossings)} total ({formatNumber(cross?.a_to_b_count)} A→B /{' '}
              {formatNumber(cross?.b_to_a_count)} B→A)
            </span>
            <span style={{ fontSize: '0.71rem', color: 'var(--text-secondary)' }}>
              {byLine.map(([lid, counts]) => `${lid}: ${counts.total}`).join(' · ') || 'No crossings'}
            </span>
          </div>

          <div className={ui.kvItem}>
            <span className={ui.kvLabel}>Masked Body Color</span>
            <span className={`${ui.kvVal} mono tabular`}>
              {formatNumber(col?.valid_color_observations ?? 0)} valid ·{' '}
              {formatNumber(col?.unknown_color_observations ?? 0)} unk obs
            </span>
            <span style={{ fontSize: '0.71rem', color: 'var(--text-secondary)' }}>
              mean conf {col?.avg_color_confidence ? formatConfidence(col.avg_color_confidence) : '—'} ·{' '}
              {det?.avg_color_ms ?? 0} ms/frame
            </span>
          </div>
        </div>

        <div className={ui.grid2}>
          <div className={ui.kvItem}>
            <span className={ui.kvLabel}>Vehicle Class Breakdown</span>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem', marginTop: '0.25rem' }}>
              {classEntries.length > 0 ? (
                classEntries.map(([cls, cnt]) => (
                  <StatusBadge key={cls} variant={cnt > 0 ? 'info' : 'neutral'}>
                    {cls}: {formatNumber(cnt)}
                  </StatusBadge>
                ))
              ) : (
                <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>No vehicle classes</span>
              )}
            </div>
          </div>

          <div className={ui.kvItem}>
            <span className={ui.kvLabel}>Track-Level Color Distribution</span>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem', marginTop: '0.25rem' }}>
              {colorDist.length > 0 ? (
                colorDist.map((item) => (
                  <span key={item.color} style={{ display: 'inline-flex', alignItems: 'center', gap: '0.3rem' }}>
                    <ColorSwatch color={item.color} />
                    <strong className="mono tabular" style={{ fontSize: '0.74rem' }}>
                      {item.count}
                    </strong>
                  </span>
                ))
              ) : (
                <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                  No track color observations
                </span>
              )}
            </div>
          </div>
        </div>

        {tracks.length > 0 ? (
          <details className={ui.disclosure} open>
            <summary>
              <span>Confirmed SORT Track Ledger ({tracks.length} tracks)</span>
              <span className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                Track durations · Trajectories · Aggregated Colors
              </span>
            </summary>
            <div className={ui.disclosureBody} style={{ padding: 0 }}>
              <div className={ui.tableWrap}>
                <table className={ui.table}>
                  <thead>
                    <tr>
                      <th>Track ID</th>
                      <th>Class</th>
                      <th>Aggregated Color</th>
                      <th>Frame Span</th>
                      <th>Duration</th>
                      <th>Hits</th>
                      <th>Trajectory Pts</th>
                      <th>Crossing</th>
                    </tr>
                  </thead>
                  <tbody>
                    {tracks.map((t) => (
                      <tr key={t.track_id}>
                        <td className="mono tabular"><strong>#{t.track_id}</strong></td>
                        <td>{t.vehicle_class}</td>
                        <td>
                          <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.35rem' }}>
                            <ColorSwatch color={t.final_color || 'Unknown'} />
                            {t.color_confidence > 0 ? (
                              <span className="mono" style={{ fontSize: '0.71rem', color: 'var(--text-secondary)' }}>
                                {formatConfidence(t.color_confidence)}
                              </span>
                            ) : null}
                          </span>
                        </td>
                        <td className="mono tabular">F{t.first_frame} → F{t.last_frame}</td>
                        <td className="mono tabular">
                          {t.duration_frames}f ({Number(t.duration_seconds || 0).toFixed(2)}s)
                        </td>
                        <td className="mono tabular">{t.hits}</td>
                        <td className="mono tabular">{Array.isArray(t.trajectory) ? t.trajectory.length : 0}</td>
                        <td>
                          {t.crossing_direction ? (
                            <DirectionBadge direction={t.crossing_direction} />
                          ) : (
                            <span style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>No crossing</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </details>
        ) : null}

        <details className={ui.disclosure} open={events.length > 0}>
          <summary>
            <span>Persisted Line-Crossing Events ({events.length})</span>
            <span className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
              PostgreSQL vehicle_crossing_events (run_id={runId})
            </span>
          </summary>
          <div className={ui.disclosureBody} style={{ padding: 0 }}>
            {events.length === 0 ? (
              <div style={{ padding: '0.85rem' }}>
                <EmptyState
                  title="No line crossings recorded in this run"
                  message="No confirmed tracks crossed the active virtual line bounds."
                />
              </div>
            ) : (
              <div className={ui.tableWrap}>
                <table className={ui.table}>
                  <thead>
                    <tr>
                      <th>Event #</th>
                      <th>Track</th>
                      <th>Line</th>
                      <th>Class (Conf)</th>
                      <th>Color (Conf)</th>
                      <th>Direction</th>
                      <th>Frame</th>
                      <th>Timestamp</th>
                    </tr>
                  </thead>
                  <tbody>
                    {events.map((ev) => (
                      <tr key={ev.event_uuid}>
                        <td className="mono tabular">#{ev.local_event_id}</td>
                        <td className="mono tabular">#{ev.track_id}</td>
                        <td className="mono">{ev.line_id}</td>
                        <td>
                          {ev.vehicle_class}{' '}
                          <span className="mono" style={{ fontSize: '0.71rem', color: 'var(--text-secondary)' }}>
                            ({formatConfidence(ev.detection_confidence)})
                          </span>
                        </td>
                        <td>
                          <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.35rem' }}>
                            <ColorSwatch color={ev.vehicle_color} />
                            {ev.color_confidence > 0 ? (
                              <span className="mono" style={{ fontSize: '0.71rem', color: 'var(--text-secondary)' }}>
                                {formatConfidence(ev.color_confidence)}
                              </span>
                            ) : null}
                          </span>
                        </td>
                        <td><DirectionBadge direction={ev.direction} /></td>
                        <td className="mono tabular">{ev.frame_index ?? '—'}</td>
                        <td className="mono tabular" style={{ fontSize: '0.73rem' }}>
                          {formatTimestamp(ev.event_timestamp, timestampMode)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </details>
      </div>
    </Panel>
  );
}
