import { useMemo, useState } from 'react';
import { ArrowLeftRight, Car, Palette, ShieldAlert } from 'lucide-react';
import {
  fetchDirections,
  fetchVehicleClasses,
  fetchVehicleColors,
} from '../api/analyticsApi.js';
import { DirectionSplitChart } from '../components/charts/DirectionSplitChart.jsx';
import { VehicleClassChart } from '../components/charts/VehicleClassChart.jsx';
import { VehicleColorChart } from '../components/charts/VehicleColorChart.jsx';
import { FilterBar } from '../components/events/FilterBar.jsx';
import { ColorSwatch } from '../components/ui/ColorSwatch.jsx';
import { KpiCard } from '../components/ui/KpiCard.jsx';
import { Panel } from '../components/ui/Panel.jsx';
import { EmptyState, ErrorBanner, LoadingSkeleton } from '../components/ui/StateNotice.jsx';
import { DirectionBadge } from '../components/ui/StatusBadge.jsx';
import ui from '../components/ui/ui.module.css';
import { usePreferences } from '../context/PreferencesContext.jsx';
import { usePollingResource } from '../hooks/usePollingResource.js';
import { formatNumber, formatPercent } from '../utils/formatters.js';

export function VehicleAnalyticsPage({ globalTick = 0 }) {
  const { defaultCameraId } = usePreferences();
  const [filters, setFilters] = useState({
    camera_id: defaultCameraId || '',
    line_id: '',
    vehicle_class: '',
    vehicle_color: '',
    direction: '',
    run_id: '',
  });

  const activeFilters = useMemo(
    () => ({
      camera_id: filters.camera_id.trim() || undefined,
      line_id: filters.line_id.trim() || undefined,
      vehicle_class: filters.vehicle_class || undefined,
      vehicle_color: filters.vehicle_color || undefined,
      direction: filters.direction || undefined,
      run_id: filters.run_id ? Number(filters.run_id) : undefined,
    }),
    [filters]
  );

  const { data, loading, error, isStale, refresh } = usePollingResource(
    async (client, signal) => {
      const [classesRes, colorsRes, dirsRes] = await Promise.all([
        fetchVehicleClasses(client, activeFilters, signal),
        fetchVehicleColors(client, activeFilters, signal),
        fetchDirections(client, activeFilters, signal),
      ]);
      return {
        classes: classesRes.data,
        colors: colorsRes.data,
        directions: dirsRes.data,
      };
    },
    [activeFilters, globalTick]
  );

  const classItems = data?.classes?.items || [];
  const colorItems = data?.colors?.items || [];
  const dirData = data?.directions;
  const totalCrossings = data?.classes?.total_crossings ?? 0;
  const unknownCount = data?.colors?.unknown_count ?? 0;
  const unknownShare = totalCrossings > 0 ? (unknownCount * 100) / totalCrossings : 0;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.9rem' }}>
      <FilterBar
        filters={filters}
        onChange={setFilters}
        onReset={() =>
          setFilters({
            camera_id: defaultCameraId || '',
            line_id: '',
            vehicle_class: '',
            vehicle_color: '',
            direction: '',
            run_id: '',
          })
        }
        showRunIdFilter
      />

      {error ? (
        <ErrorBanner error={error} isStaleNotice={isStale} onRetry={refresh} />
      ) : null}

      <div className={ui.grid4}>
        <KpiCard
          label="Filtered Crossings"
          value={totalCrossings}
          subtitle="PostgreSQL aggregate"
          icon={Car}
          tone="indigo"
        />
        <KpiCard
          label="Classes Observed"
          value={classItems.length}
          subtitle={classItems[0] ? `Top: ${classItems[0].vehicle_class}` : 'No classes'}
          icon={Car}
          tone="mint"
        />
        <KpiCard
          label="Unknown Body Color"
          value={unknownCount}
          subtitle={`${formatPercent(unknownShare)} quality-gated`}
          icon={ShieldAlert}
          tone="amber"
        />
        <KpiCard
          label="Direction Split"
          value={`${formatNumber(dirData?.a_to_b_count ?? 0)} : ${formatNumber(dirData?.b_to_a_count ?? 0)}`}
          subtitle="A → B vs B → A"
          icon={ArrowLeftRight}
          tone="blue"
        />
      </div>

      <div className={ui.grid2}>
        <Panel
          title="Vehicle Class Breakdown"
          subtitle="Count & share across matching events"
          icon={Car}
        >
          {loading && !data ? (
            <LoadingSkeleton rows={5} height={24} />
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem' }}>
              <VehicleClassChart items={classItems} height={200} />
              {classItems.length > 0 ? (
                <div className={ui.tableWrap}>
                  <table className={ui.table}>
                    <thead>
                      <tr>
                        <th>Class</th>
                        <th>Crossings</th>
                        <th>Share</th>
                      </tr>
                    </thead>
                    <tbody>
                      {classItems.map((row) => (
                        <tr key={row.vehicle_class}>
                          <td>{row.vehicle_class}</td>
                          <td className="mono tabular">{formatNumber(row.count)}</td>
                          <td className="mono tabular">{formatPercent(row.percentage)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : null}
            </div>
          )}
        </Panel>

        <Panel
          title="Body Color Distribution"
          subtitle="Painted-body extraction (`Unknown` preserved)"
          icon={Palette}
        >
          {loading && !data ? (
            <LoadingSkeleton rows={5} height={24} />
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem' }}>
              <VehicleColorChart items={colorItems} height={200} />
              {colorItems.length > 0 ? (
                <div className={ui.tableWrap}>
                  <table className={ui.table}>
                    <thead>
                      <tr>
                        <th>Color</th>
                        <th>Crossings</th>
                        <th>Share</th>
                      </tr>
                    </thead>
                    <tbody>
                      {colorItems.map((row) => (
                        <tr key={row.vehicle_color}>
                          <td>
                            <ColorSwatch color={row.vehicle_color} />
                          </td>
                          <td className="mono tabular">{formatNumber(row.count)}</td>
                          <td className="mono tabular">{formatPercent(row.percentage)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : null}
            </div>
          )}
        </Panel>
      </div>

      <Panel
        title="Directional Movement Split"
        subtitle="Signed-distance hysteresis transitions (`A_TO_B` and `B_TO_A`)"
        icon={ArrowLeftRight}
      >
        {loading && !data ? (
          <LoadingSkeleton rows={4} height={22} />
        ) : !dirData || dirData.total_crossings === 0 ? (
          <EmptyState
            title="No directional crossings match these filters"
            message="Reset filters or widen your camera selection."
          />
        ) : (
          <div className={ui.grid2} style={{ alignItems: 'center' }}>
            <DirectionSplitChart
              aToB={dirData.a_to_b_count}
              bToA={dirData.b_to_a_count}
              height={175}
            />
            <div className={ui.tableWrap}>
              <table className={ui.table}>
                <thead>
                  <tr>
                    <th>Direction</th>
                    <th>Count</th>
                    <th>Share</th>
                  </tr>
                </thead>
                <tbody>
                  {(dirData.items || []).map((d) => (
                    <tr key={d.direction}>
                      <td>
                        <DirectionBadge direction={d.direction} />
                      </td>
                      <td className="mono tabular">{formatNumber(d.count)}</td>
                      <td className="mono tabular">{formatPercent(d.percentage)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </Panel>
    </div>
  );
}
