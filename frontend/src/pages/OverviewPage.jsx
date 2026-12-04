import { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Activity,
  ArrowLeftRight,
  ArrowRight,
  Car,
  Clock,
  Cpu,
  Palette,
  Route as RouteIcon,
} from 'lucide-react';
import {
  fetchAnalyticsSummary,
  fetchRecentEvents,
  fetchTimeline,
} from '../api/analyticsApi.js';
import { DirectionSplitChart } from '../components/charts/DirectionSplitChart.jsx';
import { TimelineChart } from '../components/charts/TimelineChart.jsx';
import { VehicleClassChart } from '../components/charts/VehicleClassChart.jsx';
import { VehicleColorChart } from '../components/charts/VehicleColorChart.jsx';
import { transformTimelineBuckets } from '../components/charts/chartTheme.js';
import chartStyles from '../components/charts/charts.module.css';
import { EventDetailModal } from '../components/events/EventDetailModal.jsx';
import { ColorSwatch } from '../components/ui/ColorSwatch.jsx';
import { KpiCard } from '../components/ui/KpiCard.jsx';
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
} from '../utils/formatters.js';

export function OverviewPage({ globalTick = 0 }) {
  const { defaultCameraId, timestampMode } = usePreferences();
  const [interval, setIntervalUnit] = useState('hour');
  const [selectedEventUuid, setSelectedEventUuid] = useState(null);

  const cameraFilter = useMemo(
    () => (defaultCameraId ? { camera_id: defaultCameraId } : {}),
    [defaultCameraId]
  );

  const { data, loading, error, isStale, refresh } = usePollingResource(
    async (client, signal) => {
      const [summaryRes, timelineRes, eventsRes] = await Promise.all([
        fetchAnalyticsSummary(client, cameraFilter, signal),
        fetchTimeline(client, { interval, ...cameraFilter }, signal),
        fetchRecentEvents(client, { limit: 6, offset: 0, ...cameraFilter }, signal),
      ]);
      return {
        summary: summaryRes.data,
        timeline: timelineRes.data,
        recentEvents: eventsRes.data,
      };
    },
    [cameraFilter, interval, globalTick]
  );

  const metrics = data?.summary?.summary;
  const recentItems = data?.recentEvents?.items || [];
  const buckets = data?.timeline?.buckets || [];
  const normalizedTimeline = transformTimelineBuckets(buckets, interval, timestampMode);
  const crossingSparkline =
    normalizedTimeline.length >= 2
      ? normalizedTimeline.map((b) => Number(b.total_crossings || 0))
      : null;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.95rem' }}>
      {error ? (
        <ErrorBanner error={error} isStaleNotice={isStale} onRetry={refresh} />
      ) : null}

      {loading && !data ? (
        <div className={ui.grid4}>
          {[0, 1, 2, 3].map((i) => (
            <Panel key={i}>
              <LoadingSkeleton rows={3} height={18} />
            </Panel>
          ))}
        </div>
      ) : (
        <div className={ui.grid4}>
          <KpiCard
            label="Total Crossings"
            value={metrics?.total_crossings ?? 0}
            subtitle={
              defaultCameraId
                ? `Camera: ${defaultCameraId}`
                : `Across ${formatNumber(metrics?.unique_cameras ?? 0)} camera(s)`
            }
            icon={Activity}
            tone="indigo"
            sparklineData={crossingSparkline}
          />
          <KpiCard
            label="Distinct Vehicles"
            value={metrics?.distinct_run_tracks ?? 0}
            subtitle="Unique (run_id, SORT track_id)"
            icon={Car}
            tone="mint"
          />
          <KpiCard
            label="Direction Split"
            value={`${formatNumber(metrics?.a_to_b_count ?? 0)} / ${formatNumber(metrics?.b_to_a_count ?? 0)}`}
            subtitle="A → B entry vs B → A exit"
            icon={ArrowLeftRight}
            tone="blue"
          />
          <KpiCard
            label="Pipeline Runs"
            value={metrics?.total_runs ?? 0}
            subtitle={
              metrics?.latest_event_at
                ? `Latest: ${formatTimestamp(metrics.latest_event_at, timestampMode).slice(0, 16)}`
                : 'No crossings recorded yet'
            }
            icon={Cpu}
            tone="amber"
          />
        </div>
      )}

      <div className={ui.grid2Asymmetric}>
        <Panel
          title="Crossing Activity Timeline"
          subtitle="Bidirectional vehicle flow aggregated in PostgreSQL"
          icon={Clock}
          action={
            <div className={chartStyles.segmentedGroup} role="group" aria-label="Timeline interval">
              {['minute', 'hour', 'day'].map((unit) => (
                <button
                  key={unit}
                  type="button"
                  className={`${chartStyles.segmentBtn} ${
                    interval === unit ? chartStyles.segmentBtnActive : ''
                  }`}
                  onClick={() => setIntervalUnit(unit)}
                >
                  {unit.charAt(0).toUpperCase() + unit.slice(1)}
                </button>
              ))}
            </div>
          }
        >
          {loading && !data ? (
            <LoadingSkeleton rows={5} height={28} />
          ) : (
            <TimelineChart buckets={buckets} interval={interval} height={220} />
          )}
        </Panel>

        <Panel
          title="Crossing Direction Split"
          subtitle="Virtual counting line balance"
          icon={RouteIcon}
        >
          {loading && !data ? (
            <LoadingSkeleton rows={5} height={26} />
          ) : (
            <DirectionSplitChart
              aToB={metrics?.a_to_b_count ?? 0}
              bToA={metrics?.b_to_a_count ?? 0}
              height={220}
            />
          )}
        </Panel>
      </div>

      <div className={ui.grid2}>
        <Panel
          title="Vehicle Class Distribution"
          subtitle="YOLO26s OpenVINO detections across confirmed tracks"
          icon={Car}
        >
          {loading && !data ? (
            <LoadingSkeleton rows={5} height={24} />
          ) : (
            <VehicleClassChart items={data?.summary?.by_vehicle_class || []} height={215} />
          )}
        </Panel>

        <Panel
          title="Painted-Body Color Distribution"
          subtitle="YOLO11n segmentation + MobileNetV3 classification"
          icon={Palette}
        >
          {loading && !data ? (
            <LoadingSkeleton rows={5} height={24} />
          ) : (
            <VehicleColorChart items={data?.summary?.by_vehicle_color || []} height={215} />
          )}
        </Panel>
      </div>

      <Panel
        title="Recent Crossing Events"
        subtitle="Click any row to inspect the complete UUID audit payload"
        noBodyPadding
        action={
          <div style={{ display: 'flex', gap: '0.45rem' }}>
            <Link to="/live" className={ui.btnSecondary} style={{ height: '30px', fontSize: '0.75rem' }}>
              <span>Live Stream</span>
            </Link>
            <Link to="/events" className={ui.btnSecondary} style={{ height: '30px', fontSize: '0.75rem' }}>
              <span>All Events</span>
              <ArrowRight size={13} />
            </Link>
          </div>
        }
      >
        {loading && !data ? (
          <div style={{ padding: '1rem' }}>
            <LoadingSkeleton rows={4} height={22} />
          </div>
        ) : recentItems.length === 0 ? (
          <EmptyState
            title="No crossing events recorded"
            message="Run computer-vision/pipeline.py with PostgreSQL persistence enabled to populate crossings."
          />
        ) : (
          <div className={ui.tableWrap}>
            <table className={ui.table}>
              <thead>
                <tr>
                  <th>Timestamp</th>
                  <th>Event UUID</th>
                  <th>Camera / Line</th>
                  <th>Track</th>
                  <th>Class</th>
                  <th>Color</th>
                  <th>Direction</th>
                  <th>Det / Color</th>
                </tr>
              </thead>
              <tbody>
                {recentItems.map((ev) => (
                  <tr
                    key={ev.event_uuid}
                    className={ui.clickableRow}
                    onClick={() => setSelectedEventUuid(ev.event_uuid)}
                  >
                    <td className="mono tabular">
                      {formatTimestamp(ev.event_timestamp, timestampMode)}
                    </td>
                    <td className="mono" title={ev.event_uuid}>
                      {shortUuid(ev.event_uuid)}
                    </td>
                    <td className="mono">
                      {ev.camera_id} · {ev.line_id}
                    </td>
                    <td className="mono tabular">#{ev.track_id}</td>
                    <td style={{ fontWeight: 600 }}>{ev.vehicle_class}</td>
                    <td>
                      <ColorSwatch color={ev.vehicle_color} />
                    </td>
                    <td>
                      <DirectionBadge direction={ev.direction} />
                    </td>
                    <td className="mono tabular">
                      {formatConfidence(ev.detection_confidence)} /{' '}
                      {formatConfidence(ev.color_confidence)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>

      <EventDetailModal
        eventUuid={selectedEventUuid}
        onClose={() => setSelectedEventUuid(null)}
      />
    </div>
  );
}
