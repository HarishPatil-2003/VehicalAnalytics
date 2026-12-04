import { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowUpRight,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Cpu,
  RotateCcw,
  XCircle,
} from 'lucide-react';
import { fetchPipelineRuns, fetchRunComparison } from '../api/analyticsApi.js';
import { createApiHttpClient } from '../api/httpClient.js';
import { RunComparisonPanel } from '../components/runs/RunComparisonPanel.jsx';
import { KpiCard } from '../components/ui/KpiCard.jsx';
import { Panel } from '../components/ui/Panel.jsx';
import { EmptyState, ErrorBanner, LoadingSkeleton } from '../components/ui/StateNotice.jsx';
import { RunStatusBadge, StatusBadge } from '../components/ui/StatusBadge.jsx';
import ui from '../components/ui/ui.module.css';
import { usePreferences } from '../context/PreferencesContext.jsx';
import { usePollingResource } from '../hooks/usePollingResource.js';
import {
  formatDurationSeconds,
  formatNumber,
  formatTimestamp,
  shortUuid,
} from '../utils/formatters.js';

export function PipelineRunsPage({ globalTick = 0 }) {
  const { defaultCameraId, effectiveApiBaseUrl, timestampMode } = usePreferences();
  const [cameraId, setCameraId] = useState(defaultCameraId || '');
  const [statusFilter, setStatusFilter] = useState('');
  const [sourceType, setSourceType] = useState('');
  const [limit] = useState(20);
  const [offset, setOffset] = useState(0);
  const [selectedRunId, setSelectedRunId] = useState(null);
  const [compareIds, setCompareIds] = useState([]);
  const [compareData, setCompareData] = useState(null);
  const [compareLoading, setCompareLoading] = useState(false);
  const [compareError, setCompareError] = useState(null);

  const client = useMemo(() => createApiHttpClient(effectiveApiBaseUrl), [effectiveApiBaseUrl]);

  const toggleCompareRun = async (runId) => {
    const next = compareIds.includes(runId)
      ? compareIds.filter((id) => id !== runId)
      : [...compareIds, runId];
    setCompareIds(next);
    if (next.length >= 2) {
      setCompareLoading(true);
      setCompareError(null);
      try {
        const res = await fetchRunComparison(client, next);
        setCompareData(res.data);
      } catch (err) {
        setCompareError(err);
      } finally {
        setCompareLoading(false);
      }
    } else {
      setCompareData(null);
    }
  };

  const query = useMemo(
    () => ({
      limit,
      offset,
      camera_id: cameraId.trim() || undefined,
      status: statusFilter || undefined,
      source_type: sourceType || undefined,
    }),
    [limit, offset, cameraId, statusFilter, sourceType]
  );

  const { data, loading, error, isStale, refresh } = usePollingResource(
    (client, signal) => fetchPipelineRuns(client, query, signal),
    [query, globalTick]
  );

  const items = data?.items || [];
  const pagination = data?.pagination || {
    total: 0,
    limit,
    offset,
    returned: 0,
    has_more: false,
  };

  const completedInPage = items.filter((r) => r.status === 'completed').length;
  const failedInPage = items.filter((r) => r.status === 'failed').length;
  const totalCrossingsInPage = items.reduce((acc, r) => acc + Number(r.total_crossings || 0), 0);
  const inspectedRun = items.find((r) => r.id === selectedRunId) || items[0] || null;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.9rem' }}>
      <div className={ui.filterBar}>
        <div className={ui.fieldGroup}>
          <label htmlFor="run-camera" className={ui.fieldLabel}>
            Camera ID
          </label>
          <input
            id="run-camera"
            className={ui.inputControl}
            placeholder="All cameras"
            value={cameraId}
            onChange={(e) => {
              setCameraId(e.target.value);
              setOffset(0);
            }}
          />
        </div>
        <div className={ui.fieldGroup}>
          <label htmlFor="run-status" className={ui.fieldLabel}>
            Run Status
          </label>
          <select
            id="run-status"
            className={ui.selectControl}
            value={statusFilter}
            onChange={(e) => {
              setStatusFilter(e.target.value);
              setOffset(0);
            }}
          >
            <option value="">All Statuses</option>
            <option value="completed">Completed</option>
            <option value="running">Running</option>
            <option value="queued">Queued</option>
            <option value="cancelled">Cancelled</option>
            <option value="failed">Failed</option>
          </select>
        </div>
        <div className={ui.fieldGroup}>
          <label htmlFor="run-source" className={ui.fieldLabel}>
            Source Type
          </label>
          <select
            id="run-source"
            className={ui.selectControl}
            value={sourceType}
            onChange={(e) => {
              setSourceType(e.target.value);
              setOffset(0);
            }}
          >
            <option value="">All Sources</option>
            <option value="mp4">Local MP4</option>
            <option value="rtsp">Live RTSP</option>
          </select>
        </div>
        <button
          type="button"
          className={ui.btnSecondary}
          onClick={() => {
            setCameraId(defaultCameraId || '');
            setStatusFilter('');
            setSourceType('');
            setOffset(0);
          }}
        >
          <RotateCcw size={14} />
          <span>Reset</span>
        </button>
      </div>

      {error ? (
        <ErrorBanner error={error} isStaleNotice={isStale} onRetry={refresh} />
      ) : null}

      <div className={ui.grid4}>
        <KpiCard
          label="Recorded Runs"
          value={pagination.total}
          subtitle="PostgreSQL pipeline_runs"
          icon={Cpu}
          tone="indigo"
        />
        <KpiCard
          label="Completed (Page)"
          value={completedInPage}
          subtitle={`Out of ${items.length} session(s)`}
          icon={CheckCircle2}
          tone="mint"
        />
        <KpiCard
          label="Failed (Page)"
          value={failedInPage}
          subtitle="Aborted or unreachable inputs"
          icon={XCircle}
          tone="rose"
        />
        <KpiCard
          label="Crossings (Page)"
          value={totalCrossingsInPage}
          subtitle="Total across displayed runs"
          icon={Cpu}
          tone="amber"
        />
      </div>

      <Panel
        title="Pipeline Execution History"
        subtitle="Click any run row to inspect detailed model & virtual line provenance below"
        icon={Cpu}
        noBodyPadding
      >
        {loading && !data ? (
          <div style={{ padding: '0.9rem' }}>
            <LoadingSkeleton rows={5} height={24} />
          </div>
        ) : items.length === 0 ? (
          <EmptyState
            title="No pipeline runs found"
            message="No execution sessions match the active filters."
          />
        ) : (
          <div className={ui.tableWrap}>
            <table className={ui.table}>
              <thead>
                <tr>
                  <th>Compare</th>
                  <th>Run</th>
                  <th>Status</th>
                  <th>Camera</th>
                  <th>Source</th>
                  <th>Runtime</th>
                  <th>Frames / Tracks / Crossings</th>
                  <th>Started</th>
                  <th>Duration</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {items.map((r) => (
                  <tr
                    key={r.id}
                    className={ui.clickableRow}
                    onClick={() => setSelectedRunId(r.id)}
                  >
                    <td onClick={(e) => e.stopPropagation()}>
                      <input
                        type="checkbox"
                        checked={compareIds.includes(r.id)}
                        onChange={() => toggleCompareRun(r.id)}
                        aria-label={`Compare pipeline run ${r.id}`}
                      />
                    </td>
                    <td className="mono tabular">
                      <strong>#{r.id}</strong>{' '}
                      <span title={r.run_uuid} style={{ color: 'var(--text-muted)', fontSize: '0.73rem' }}>
                        {shortUuid(r.run_uuid)}
                      </span>
                    </td>
                    <td>
                      <RunStatusBadge status={r.status} />
                    </td>
                    <td className="mono">{r.camera_id}</td>
                    <td>
                      <StatusBadge variant={r.source_type === 'rtsp' ? 'info' : 'neutral'}>
                        {r.source_type.toUpperCase()}
                      </StatusBadge>
                    </td>
                    <td className="mono" style={{ fontSize: '0.74rem' }}>
                      {r.model_name} · {r.device}
                    </td>
                    <td className="mono tabular">
                      {formatNumber(r.total_frames)}f · {formatNumber(r.confirmed_tracks)}t ·{' '}
                      <strong>{formatNumber(r.total_crossings)}c</strong>
                    </td>
                    <td className="mono tabular" style={{ fontSize: '0.74rem' }}>
                      {formatTimestamp(r.started_at, timestampMode)}
                    </td>
                    <td className="mono tabular">
                      {formatDurationSeconds(r.started_at, r.ended_at)}
                    </td>
                    <td>
                      <div style={{ display: 'flex', gap: '0.35rem' }}>
                        <Link
                          to={`/events?run_id=${r.id}`}
                          className={ui.btnSecondary}
                          style={{ height: '26px', padding: '0 0.5rem', fontSize: '0.72rem', whiteSpace: 'nowrap' }}
                          onClick={(e) => e.stopPropagation()}
                        >
                          <span>Events</span>
                          <ArrowUpRight size={12} />
                        </Link>
                        {r.video_id ? (
                          <Link
                            to={`/test-lab?run_id=${r.id}`}
                            className={ui.btnSecondary}
                            style={{ height: '26px', padding: '0 0.5rem', fontSize: '0.72rem', whiteSpace: 'nowrap' }}
                            onClick={(e) => e.stopPropagation()}
                          >
                            <span>Test Lab</span>
                            <ArrowUpRight size={12} />
                          </Link>
                        ) : null}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        <div className={ui.paginationBar}>
          <span className="mono tabular">
            Total Runs: {formatNumber(pagination.total)}
          </span>
          <div style={{ display: 'flex', gap: '0.45rem' }}>
            <button
              type="button"
              className={ui.btnSecondary}
              disabled={pagination.offset <= 0}
              onClick={() => setOffset(Math.max(0, pagination.offset - limit))}
            >
              <ChevronLeft size={14} />
              <span>Previous</span>
            </button>
            <button
              type="button"
              className={ui.btnSecondary}
              disabled={!pagination.has_more}
              onClick={() => setOffset(pagination.offset + limit)}
            >
              <span>Next</span>
              <ChevronRight size={14} />
            </button>
          </div>
        </div>
      </Panel>

      {inspectedRun ? (
        <details className={ui.disclosure} open={Boolean(selectedRunId)}>
          <summary>
            <span>Model Provenance & Virtual Line Geometry — Run #{inspectedRun.id}</span>
            <span className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
              {inspectedRun.run_uuid}
            </span>
          </summary>
          <div className={ui.disclosureBody}>
            <div className={ui.kvGrid}>
              <div className={ui.kvItem}>
                <span className={ui.kvLabel}>Full Run UUID</span>
                <span className={`${ui.kvVal} mono`}>{inspectedRun.run_uuid}</span>
              </div>
              <div className={ui.kvItem}>
                <span className={ui.kvLabel}>Input Source URI</span>
                <span className={`${ui.kvVal} mono`} style={{ wordBreak: 'break-all' }}>
                  {inspectedRun.source_uri}
                </span>
              </div>
              <div className={ui.kvItem}>
                <span className={ui.kvLabel}>Detection & Tracker</span>
                <span className={`${ui.kvVal} mono`}>
                  {inspectedRun.model_name} ({inspectedRun.device}) · {inspectedRun.tracker_name || 'SORT'}
                </span>
              </div>
              <div className={ui.kvItem}>
                <span className={ui.kvLabel}>Segmentation & Body Color</span>
                <span className={`${ui.kvVal} mono`}>
                  {inspectedRun.segmentation_model || '—'} · {inspectedRun.color_model || '—'}
                </span>
              </div>
              <div className={ui.kvItem}>
                <span className={ui.kvLabel}>Counting Line ({inspectedRun.line_id})</span>
                <span className={`${ui.kvVal} mono tabular`}>
                  ({inspectedRun.line_start_x}, {inspectedRun.line_start_y}) → ({inspectedRun.line_end_x},{' '}
                  {inspectedRun.line_end_y})
                </span>
              </div>
              <div className={ui.kvItem}>
                <span className={ui.kvLabel}>Error / Notes</span>
                <span className={ui.kvVal}>{inspectedRun.error_message || 'None'}</span>
              </div>
            </div>
          </div>
        </details>
      ) : null}

      {compareIds.length >= 2 || compareData ? (
        <RunComparisonPanel
          comparisonData={compareData}
          loading={compareLoading}
          error={compareError}
          onClear={() => {
            setCompareIds([]);
            setCompareData(null);
          }}
        />
      ) : null}
    </div>
  );
}
