import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from 'recharts';
import { usePreferences } from '../../context/PreferencesContext.jsx';
import { formatNumber, formatPercent } from '../../utils/formatters.js';
import { EmptyState } from '../ui/StateNotice.jsx';
import { ChartTooltip } from './ChartTooltip.jsx';
import { getColorSliceStyle } from './chartTheme.js';
import chartStyles from './charts.module.css';

export function VehicleColorChart({ items = [], height = 215 }) {
  const { theme } = usePreferences();

  if (!items || items.length === 0) {
    return (
      <EmptyState
        title="No color observations"
        message="No segmented vehicle color records match the current filters."
      />
    );
  }

  const data = items.map((item) => {
    const style = getColorSliceStyle(item.vehicle_color, theme);
    return {
      ...item,
      count: Number(item.count || 0),
      label: style.label,
      fill: style.fill,
      stroke: style.stroke,
      isUnknown: style.isUnknown,
    };
  });

  const totalCount = data.reduce((sum, entry) => sum + entry.count, 0);

  return (
    <div className={chartStyles.donutLayout}>
      <div className={chartStyles.donutStage} style={{ height: `${height}px` }}>
        <ResponsiveContainer width="100%" height="100%">
          <PieChart>
            <Pie
              data={data}
              dataKey="count"
              nameKey="label"
              cx="50%"
              cy="50%"
              innerRadius={56}
              outerRadius={82}
              paddingAngle={3}
              cornerRadius={5}
              isAnimationActive={false}
            >
              {data.map((entry) => (
                <Cell
                  key={entry.label}
                  fill={entry.fill}
                  stroke={entry.stroke}
                  strokeWidth={2}
                />
              ))}
            </Pie>
            <Tooltip
              content={
                <ChartTooltip titleFormatter={(row) => `${row.label} Body Color`} />
              }
            />
          </PieChart>
        </ResponsiveContainer>

        <div className={chartStyles.donutCenterSummary}>
          <span className={chartStyles.donutCenterNum}>{formatNumber(totalCount)}</span>
          <span className={chartStyles.donutCenterLabel}>Vehicles</span>
        </div>
      </div>

      <div className={chartStyles.legendList} aria-label="Body color distribution legend">
        {data.map((entry) => {
          const share =
            entry.percentage !== undefined && entry.percentage !== null
              ? entry.percentage
              : totalCount > 0
                ? (entry.count * 100) / totalCount
                : 0;
          return (
            <div key={entry.label} className={chartStyles.legendItem}>
              <span className={chartStyles.legendLeft}>
                <span
                  className={`${chartStyles.legendDot} ${
                    entry.isUnknown ? chartStyles.legendDotUnknown : ''
                  }`}
                  style={entry.isUnknown ? undefined : { backgroundColor: entry.fill }}
                  aria-hidden="true"
                />
                <span>{entry.label}</span>
              </span>
              <span className={chartStyles.legendRight}>
                <span className={chartStyles.legendCount}>{formatNumber(entry.count)}</span>
                <span className={chartStyles.legendPct}>({formatPercent(share)})</span>
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
