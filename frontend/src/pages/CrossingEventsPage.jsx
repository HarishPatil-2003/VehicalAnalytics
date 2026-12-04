import { useEffect, useMemo, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { ChevronLeft, ChevronRight, Eye, ListFilter } from 'lucide-react';
import { fetchRecentEvents } from '../api/analyticsApi.js';
import { EventDetailModal } from '../components/events/EventDetailModal.jsx';
import { FilterBar } from '../components/events/FilterBar.jsx';
import { ColorSwatch } from '../components/ui/ColorSwatch.jsx';
import { Panel } from '../components/ui/Panel.jsx';
import { EmptyState, ErrorBanner, LoadingSkeleton } from '../components/ui/StateNotice.jsx';
import { DirectionBadge } from '../components/ui/StatusBadge.jsx';
import ui from '../components/ui/ui.module.css';
import { usePreferences } from '../context/PreferencesContext.jsx';
import { usePollingResource } from '../hooks/usePollingResource.js';
import {
  formatConfidence,
  formatNumber,
  formatTimestamp,
  shortUuid,
  toUtcIsoInput,
} from '../utils/formatters.js';

export function CrossingEventsPage({ globalTick = 0 }) {
  const [searchParams, setSearchParams] = useSearchParams();
  const { defaultCameraId, timestampMode } = usePreferences();

  const initialRunId = searchParams.get('run_id') || '';
  const [filters, setFilters] = useState({
    camera_id: defaultCameraId || '',
    line_id: '',
    vehicle_class: '',
    vehicle_color: '',
    direction: '',
    run_id: initialRunId,
    start_local: '',
    end_local: '',
  });
  const [limit, setLimit] = useState(25);
  const [offset, setOffset] = useState(0);
  const [selectedEventUuid, setSelectedEventUuid] = useState(null);

  useEffect(() => {
    const paramRunId = searchParams.get('run_id') || '';
    if (paramRunId && paramRunId !== filters.run_id) {
      setFilters((prev) => ({ ...prev, run_id: paramRunId }));
      setOffset(0);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [searchParams]);

  const rangeValidationError = useMemo(() => {
    if (!filters.start_local || !filters.end_local) return null;
    const s = new Date(filters.start_local).getTime();
    const e = new Date(filters.end_local).getTime();
    if (!Number.isNaN(s) && !Number.isNaN(e) && s > e) {
      return {
        code: 'INVALID_TIME_RANGE',
        message: 'Start time must be earlier than or equal to End time.',
      };
    }
    return null;
  }, [filters.start_local, filters.end_local]);

  const activeQuery = useMemo(
    () => ({
      limit,
      offset,
      camera_id: filters.camera_id.trim() || undefined,
      line_id: filters.line_id.trim() || undefined,
      vehicle_class: filters.vehicle_class || undefined,
      vehicle_color: filters.vehicle_color || undefined,
      direction: filters.direction || undefined,
      run_id: filters.run_id ? Number(filters.run_id) : undefined,
      start_time: toUtcIsoInput(filters.start_local),
      end_time: toUtcIsoInput(filters.end_local),
    }),
    [filters, limit, offset]
  );

  const { data, loading, error, isStale, refresh } = usePollingResource(
    (client, signal) => fetchRecentEvents(client, activeQuery, signal),
    [activeQuery, globalTick],
    { enabled: !rangeValidationError }
  );

  const handleFiltersChange = (nextFilters) => {
    setFilters(nextFilters);
    setOffset(0);
    if (!nextFilters.run_id && searchParams.has('run_id')) {
      const copy = new URLSearchParams(searchParams);
      copy.delete('run_id');
      setSearchParams(copy, { replace: true });
    }
  };

  const resetFilters = () => {
    setFilters({
      camera_id: defaultCameraId || '',
      line_id: '',
      vehicle_class: '',
      vehicle_color: '',
      direction: '',
      run_id: '',
      start_local: '',
      end_local: '',
    });
    setOffset(0);
    if (searchParams.has('run_id')) {
      setSearchParams({}, { replace: true });
    }
  };

  const items = data?.items || [];
  const pagination = data?.pagination || {
    total: 0,
    limit,
    offset,
    returned: 0,
    has_more: false,
  };
  const rangeStart = pagination.total === 0 ? 0 : pagination.offset + 1;
  const rangeEnd = pagination.offset + pagination.returned;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.9rem' }}>
      <FilterBar
        filters={filters}
        onChange={handleFiltersChange}
        onReset={resetFilters}
        showRunIdFilter
        showDateFilters
      />

      {rangeValidationError ? <ErrorBanner error={rangeValidationError} /> : null}
      {!rangeValidationError && error ? (
        <ErrorBanner error={error} isStaleNotice={isStale} onRetry={refresh} />
      ) : null}

      <Panel
        title="Vehicle Crossing Events Ledger"
        subtitle={`Newest first · ${formatNumber(pagination.total)} matching row(s)`}
        icon={ListFilter}
        noBodyPadding
        action={
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem' }}>
            <label htmlFor="ev-page-size" className={ui.fieldLabel}>
              Rows:
            </label>
            <select
              id="ev-page-size"
              className={ui.selectControl}
              style={{ width: '78px', height: '30px' }}
              value={limit}
              onChange={(e) => {
                setLimit(Number(e.target.value));
                setOffset(0);
              }}
            >
              {[10, 25, 50, 100].map((sz) => (
                <option key={sz} value={sz}>
                  {sz}
                </option>
              ))}
            </select>
          </div>
        }
      >
        {loading && !data ? (
          <div style={{ padding: '0.9rem' }}>
            <LoadingSkeleton rows={6} height={24} />
          </div>
        ) : items.length === 0 ? (
          <EmptyState
            title="No crossing events match current filters"
            message="Adjust camera, vehicle class, body color, direction, or date-range filters."
            action={
              <button type="button" className={ui.btnSecondary} onClick={resetFilters}>
                Clear Filters
              </button>
            }
          />
        ) : (
          <div className={ui.tableWrap}>
            <table className={ui.table}>
              <thead>
                <tr>
                  <th>ID / Run</th>
                  <th>Event UUID</th>
                  <th>Timestamp</th>
                  <th>Camera / Line</th>
                  <th>Track</th>
                  <th>Class (Conf)</th>
                  <th>Body Color (Conf / Samples)</th>
                  <th>Direction</th>
                  <th>Position (X, Y)</th>
                  <th>Inspect</th>
                </tr>
              </thead>
              <tbody>
                {items.map((ev) => (
                  <tr
                    key={ev.event_uuid}
                    className={ui.clickableRow}
                    onClick={() => setSelectedEventUuid(ev.event_uuid)}
                  >
                    <td className="mono tabular">
                      #{ev.id} / R{ev.run_id}
                    </td>
                    <td className="mono" title={ev.event_uuid}>
                      {shortUuid(ev.event_uuid)}
                    </td>
                    <td className="mono tabular">
                      {formatTimestamp(ev.event_timestamp, timestampMode)}
                    </td>
                    <td className="mono">
                      {ev.camera_id} / {ev.line_id}
                    </td>
                    <td className="mono tabular">#{ev.track_id}</td>
                    <td className="tabular">
                      <strong>{ev.vehicle_class}</strong>{' '}
                      <span className="mono" style={{ fontSize: '0.73rem', color: 'var(--text-muted)' }}>
                        ({formatConfidence(ev.detection_confidence)})
                      </span>
                    </td>
                    <td>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
                        <ColorSwatch color={ev.vehicle_color} />
                        <span className="mono tabular" style={{ fontSize: '0.71rem', color: 'var(--text-muted)' }}>
                          {formatConfidence(ev.color_confidence)} · {ev.color_sample_count}s
                        </span>
                      </div>
                    </td>
                    <td>
                      <DirectionBadge direction={ev.direction} />
                    </td>
                    <td className="mono tabular" style={{ fontSize: '0.74rem' }}>
                      ({Number(ev.crossing_x).toFixed(1)}, {Number(ev.crossing_y).toFixed(1)})
                    </td>
                    <td>
                      <button
                        type="button"
                        className={ui.btnSecondary}
                        style={{ height: '26px', padding: '0 0.5rem', fontSize: '0.72rem' }}
                        onClick={(e) => {
                          e.stopPropagation();
                          setSelectedEventUuid(ev.event_uuid);
                        }}
                        aria-label={`Inspect event ${ev.event_uuid}`}
                      >
                        <Eye size={12} />
                        <span>View</span>
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        <div className={ui.paginationBar}>
          <span className="mono tabular">
            Showing {formatNumber(rangeStart)}–{formatNumber(rangeEnd)} of{' '}
            {formatNumber(pagination.total)}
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

      <EventDetailModal
        eventUuid={selectedEventUuid}
        onClose={() => setSelectedEventUuid(null)}
      />
    </div>
  );
}
