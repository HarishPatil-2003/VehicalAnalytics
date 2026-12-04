import { GitCompare } from 'lucide-react';
import { formatNumber } from '../../utils/formatters.js';
import { Panel } from '../ui/Panel.jsx';
import { EmptyState, ErrorBanner, LoadingSkeleton } from '../ui/StateNotice.jsx';
import { RunStatusBadge } from '../ui/StatusBadge.jsx';
import ui from '../ui/ui.module.css';

function renderDistChips(distObj) {
  const entries = Object.entries(distObj || {});
  if (entries.length === 0) return '—';
  return entries
    .sort((a, b) => b[1] - a[1])
    .map(([k, v]) => `${k}: ${v}`)
    .join(', ');
}

function formatMetricPct(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return '—';
  return `${(Number(val) * 100).toFixed(1)}%`;
}

export function RunComparisonPanel({ comparisonData, loading, error, onClear }) {
  const runs = comparisonData?.runs || [];

  return (
    <Panel
      title="Side-by-Side Run Comparison"
      subtitle="Compare source videos, models, OpenVINO devices, performance, counts & evaluated accuracy"
      icon={GitCompare}
      noBodyPadding
      action={
        onClear ? (
          <button type="button" className={ui.btnSecondary} style={{ height: '30px' }} onClick={onClear}>
            <span>Clear Selection</span>
          </button>
        ) : null
      }
    >
      {error ? (
        <div style={{ padding: '0.85rem' }}>
          <ErrorBanner error={error} />
        </div>
      ) : loading ? (
        <div style={{ padding: '0.9rem' }}>
          <LoadingSkeleton rows={5} height={24} />
        </div>
      ) : runs.length < 2 ? (
        <EmptyState
          title="Select at least 2 runs to compare"
          message="Check two or more runs in the table to compare execution speed, counts, and accuracy."
        />
      ) : (
        <div className={ui.tableWrap}>
          <table className={ui.table}>
            <thead>
              <tr>
                <th>Metric</th>
                {runs.map((r) => (
                  <th key={r.run_id}>
                    Run #{r.run_id} ({r.device})
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>Source Video</strong></td>
                {runs.map((r) => (
                  <td key={r.run_id} className="mono">{r.video_name}</td>
                ))}
              </tr>
              <tr>
                <td><strong>Status</strong></td>
                {runs.map((r) => (
                  <td key={r.run_id}><RunStatusBadge status={r.status} /></td>
                ))}
              </tr>
              <tr>
                <td><strong>Models</strong></td>
                {runs.map((r) => (
                  <td key={r.run_id} className="mono" style={{ fontSize: '0.73rem' }}>
                    {r.model_name} · {r.segmentation_model || '—'} · {r.color_model || '—'}
                  </td>
                ))}
              </tr>
              <tr>
                <td><strong>Device & Thresholds</strong></td>
                {runs.map((r) => (
                  <td key={r.run_id} className="mono tabular" style={{ fontSize: '0.74rem' }}>
                    {r.device} · conf={r.confidence_threshold ?? 'default'} · iou={r.iou_threshold ?? 'default'}
                  </td>
                ))}
              </tr>
              <tr>
                <td><strong>Processing FPS / Frames</strong></td>
                {runs.map((r) => (
                  <td key={r.run_id} className="mono tabular">
                    {Number(r.processing_fps || 0).toFixed(2)} fps · {formatNumber(r.total_frames)}f ({Number(r.elapsed_seconds || 0).toFixed(1)}s)
                  </td>
                ))}
              </tr>
              <tr>
                <td><strong>Detections / Tracks / Crossings</strong></td>
                {runs.map((r) => (
                  <td key={r.run_id} className="mono tabular">
                    {formatNumber(r.total_detections)}d · {formatNumber(r.confirmed_tracks)}t ·{' '}
                    <strong>{formatNumber(r.total_crossings)}c</strong> ({r.a_to_b_count} A→B / {r.b_to_a_count} B→A)
                  </td>
                ))}
              </tr>
              <tr>
                <td><strong>Vehicle Classes</strong></td>
                {runs.map((r) => (
                  <td key={r.run_id} className="mono" style={{ fontSize: '0.73rem' }}>
                    {renderDistChips(r.vehicle_class_distribution)}
                  </td>
                ))}
              </tr>
              <tr>
                <td><strong>Color Distribution (Unknown)</strong></td>
                {runs.map((r) => (
                  <td key={r.run_id} className="mono" style={{ fontSize: '0.73rem' }}>
                    {renderDistChips(r.color_distribution)} ({r.unknown_color_count} Unk)
                  </td>
                ))}
              </tr>
              <tr>
                <td><strong>Ground-Truth Accuracy</strong></td>
                {runs.map((r) => {
                  const ev = r.evaluation;
                  if (!ev || !ev.evaluated) {
                    return (
                      <td key={r.run_id} style={{ fontSize: '0.74rem', color: 'var(--text-secondary)' }}>
                        Not evaluated — no GT
                      </td>
                    );
                  }
                  return (
                    <td key={r.run_id} className="mono tabular" style={{ fontSize: '0.73rem' }}>
                      {ev.detection ? `Det F1 ${formatMetricPct(ev.detection.f1_score)} (mAP@0.5 ${formatMetricPct(ev.detection.map_50)})` : ''}
                      {ev.tracking ? ` · MOTA ${formatMetricPct(ev.tracking.mota)} / IDF1 ${formatMetricPct(ev.tracking.idf1)}` : ''}
                      {ev.color ? ` · Color ${formatMetricPct(ev.color.accuracy)}` : ''}
                      {ev.crossing ? ` · Cross F1 ${formatMetricPct(ev.crossing.f1_score)}` : ''}
                    </td>
                  );
                })}
              </tr>
            </tbody>
          </table>
        </div>
      )}
    </Panel>
  );
}
