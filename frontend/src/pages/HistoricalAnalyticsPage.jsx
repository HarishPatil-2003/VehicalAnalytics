import { useMemo, useState } from 'react';
import { CalendarRange, Clock } from 'lucide-react';
import { fetchAnalyticsSummary, fetchTimeline } from '../api/analyticsApi.js';
import { TimelineChart } from '../components/charts/TimelineChart.jsx';
import { transformTimelineBuckets } from '../components/charts/chartTheme.js';
import chartStyles from '../components/charts/charts.module.css';
import { FilterBar } from '../components/events/FilterBar.jsx';
import { KpiCard } from '../components/ui/KpiCard.jsx';
import { Panel } from '../components/ui/Panel.jsx';
import { EmptyState, ErrorBanner, LoadingSkeleton } from '../components/ui/StateNotice.jsx';
import ui from '../components/ui/ui.module.css';
import { usePreferences } from '../context/PreferencesContext.jsx';
import { usePollingResource } from '../hooks/usePollingResource.js';
import {
  formatNumber,
  formatPercent,
  formatTimestamp,
  toUtcIsoInput,
} from '../utils/formatters.js';

function toLocalInputValue(date) {
  const pad = (n) => String(n).padStart(2, '0');
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}T${pad(
    date.getHours()
  )}:${pad(date.getMinutes())}`;
}

export function HistoricalAnalyticsPage({ globalTick = 0 }) {
  const { defaultCameraId, timestampMode } = usePreferences();
  const [intervalUnit, setIntervalUnit] = useState('hour');
  const [filters, setFilters] = useState({
    camera_id: defaultCameraId || '',
    line_id: '',
    vehicle_class: '',
    vehicle_color: '',
    direction: '',
    start_local: '',
    end_local: '',
  });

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

  const queryParams = useMemo(
    () => ({
      camera_id: filters.camera_id.trim() || undefined,
      line_id: filters.line_id.trim() || undefined,
      vehicle_class: filters.vehicle_class || undefined,
      vehicle_color: filters.vehicle_color || undefined,
      direction: filters.direction || undefined,
      start_time: toUtcIsoInput(filters.start_local),
      end_time: toUtcIsoInput(filters.end_local),
    }),
    [filters]
  );

  const { data, loading, error, isStale, refresh } = usePollingResource(
    async (client, signal) => {
      const [timelineRes, summaryRes] = await Promise.all([
        fetchTimeline(client, { interval: intervalUnit, ...queryParams }, signal),
        fetchAnalyticsSummary(client, queryParams, signal),
      ]);
      return {
        timeline: timelineRes.data,
        summary: summaryRes.data,
      };
    },
    [intervalUnit, queryParams, globalTick],
    { enabled: !rangeValidationError }
  );

  const applyPreset = (hoursBack) => {
    if (hoursBack === null) {
      setFilters((prev) => ({ ...prev, start_local: '', end_local: '' }));
      return;
    }
    const end = new Date();
    const start = new Date(end.getTime() - hoursBack * 3600 * 1000);
    setFilters((prev) => ({
      ...prev,
      start_local: toLocalInputValue(start),
      end_local: toLocalInputValue(end),
    }));
  };

  const buckets = data?.timeline?.buckets || [];
  const normalizedTimeline = transformTimelineBuckets(buckets, intervalUnit, timestampMode);
  const summaryMetrics = data?.summary?.summary;
  const totalInRange = data?.timeline?.total_crossings ?? 0;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.9rem' }}>
      <Panel
        title="Time Range & Granularity"
        subtitle="UTC DATE_TRUNC buckets computed directly in PostgreSQL"
        icon={CalendarRange}
        action={
          <div style={{ display: 'flex', gap: '0.35rem', flexWrap: 'wrap' }}>
            <button type="button" className={ui.btnSecondary} onClick={() => applyPreset(1)}>
              Last 1h
            </button>
            <button type="button" className={ui.btnSecondary} onClick={() => applyPreset(24)}>
              Last 24h
            </button>
            <button type="button" className={ui.btnSecondary} onClick={() => applyPreset(24 * 7)}>
              Last 7d
            </button>
            <button type="button" className={ui.btnSecondary} onClick={() => applyPreset(null)}>
              All Time
            </button>
          </div>
        }
      >
        <div style={{ display: 'flex', flexDirection: 'column', gap: '0.7rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.55rem', flexWrap: 'wrap' }}>
            <span className={ui.fieldLabel}>
              Bucket Interval:
            </span>
            <div className={chartStyles.segmentedGroup} role="group" aria-label="Historical interval">
              {['minute', 'hour', 'day'].map((unit) => (
                <button
                  key={unit}
                  type="button"
                  className={`${chartStyles.segmentBtn} ${
                    intervalUnit === unit ? chartStyles.segmentBtnActive : ''
                  }`}
                  onClick={() => setIntervalUnit(unit)}
                >
                  {unit.charAt(0).toUpperCase() + unit.slice(1)}
                </button>
              ))}
            </div>
          </div>

          <FilterBar
            filters={filters}
            onChange={setFilters}
            onReset={() => {
              setIntervalUnit('hour');
              setFilters({
                camera_id: defaultCameraId || '',
                line_id: '',
                vehicle_class: '',
                vehicle_color: '',
                direction: '',
                start_local: '',
                end_local: '',
              });
            }}
            showDateFilters
          />
        </div>
      </Panel>

      {rangeValidationError ? <ErrorBanner error={rangeValidationError} /> : null}
      {!rangeValidationError && error ? (
        <ErrorBanner error={error} isStaleNotice={isStale} onRetry={refresh} />
      ) : null}

      <div className={ui.grid4}>
        <KpiCard
          label="Crossings in Window"
          value={totalInRange}
          subtitle={`Bucketed by ${intervalUnit}`}
          icon={Clock}
          tone="indigo"
          sparklineData={
            normalizedTimeline.length >= 2
              ? normalizedTimeline.map((b) => Number(b.total_crossings || 0))
              : null
          }
        />
        <KpiCard
          label="Active Time Buckets"
          value={buckets.length}
          subtitle="Non-empty UTC intervals"
          icon={CalendarRange}
          tone="blue"
        />
        <KpiCard
          label="A → B in Window"
          value={summaryMetrics?.a_to_b_count ?? 0}
          subtitle="Entry trajectory crossings"
          icon={Clock}
          tone="mint"
        />
        <KpiCard
          label="B → A in Window"
          value={summaryMetrics?.b_to_a_count ?? 0}
          subtitle="Exit trajectory crossings"
          icon={Clock}
          tone="amber"
        />
      </div>

      <Panel
        title="Traffic Volume Trend"
        subtitle="Chronological crossing intensity (`A_TO_B` vs `B_TO_A`)"
      >
        {loading && !data ? (
          <LoadingSkeleton rows={5} height={28} />
        ) : (
          <TimelineChart buckets={buckets} interval={intervalUnit} height={250} />
        )}
      </Panel>

      <Panel title="Time-Bucketed Breakdown Ledger" noBodyPadding>
        {loading && !data ? (
          <div style={{ padding: '0.9rem' }}>
            <LoadingSkeleton rows={4} height={22} />
          </div>
        ) : buckets.length === 0 ? (
          <EmptyState
            title="No historical intervals recorded"
            message="Switch the interval to Minute/Day or widen the date range."
          />
        ) : (
          <div className={ui.tableWrap}>
            <table className={ui.table}>
              <thead>
                <tr>
                  <th>Bucket Start</th>
                  <th>A → B</th>
                  <th>B → A</th>
                  <th>Total Crossings</th>
                  <th>Share of Range</th>
                </tr>
              </thead>
              <tbody>
                {buckets.map((b) => (
                  <tr key={b.bucket_start}>
                    <td className="mono tabular">
                      {formatTimestamp(b.bucket_start, timestampMode)}
                    </td>
                    <td className="mono tabular">{formatNumber(b.a_to_b_count)}</td>
                    <td className="mono tabular">{formatNumber(b.b_to_a_count)}</td>
                    <td className="mono tabular" style={{ fontWeight: 600 }}>
                      {formatNumber(b.total_crossings)}
                    </td>
                    <td className="mono tabular">
                      {formatPercent(
                        totalInRange > 0 ? (b.total_crossings * 100) / totalInRange : 0
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>
    </div>
  );
}
