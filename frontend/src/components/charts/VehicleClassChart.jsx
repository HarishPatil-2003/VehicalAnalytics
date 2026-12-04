import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  LabelList,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { usePreferences } from '../../context/PreferencesContext.jsx';
import { EmptyState } from '../ui/StateNotice.jsx';
import { ChartTooltip } from './ChartTooltip.jsx';
import { getChartColors } from './chartTheme.js';

export function VehicleClassChart({ items = [], height = 215 }) {
  const { theme } = usePreferences();

  if (!items || items.length === 0) {
    return (
      <EmptyState
        title="No vehicle class data"
        message="Run the detection pipeline or adjust filters to inspect class distribution."
      />
    );
  }

  const colors = getChartColors(theme);
  const data = items.map((entry, idx) => {
    const pct = entry.percentage ?? 0;
    return {
      ...entry,
      count: Number(entry.count || 0),
      percentage: Number(pct),
      valueLabel: `${entry.count} (${Number(pct).toFixed(1)}%)`,
      fill: colors.seriesPalette[idx % colors.seriesPalette.length],
    };
  });

  return (
    <div style={{ width: '100%', height: `${height}px` }}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} layout="vertical" margin={{ top: 10, right: 98, left: 6, bottom: 6 }}>
          <CartesianGrid strokeDasharray="3 4" stroke="var(--chart-grid)" horizontal={false} />
          <XAxis
            type="number"
            allowDecimals={false}
            axisLine={false}
            tickLine={false}
            domain={[0, (max) => Math.max(2, max)]}
            tick={{ fontSize: 11, fill: 'var(--chart-axis)' }}
          />
          <YAxis
            type="category"
            dataKey="vehicle_class"
            width={88}
            axisLine={false}
            tickLine={false}
            tick={{ fontSize: 12, fontWeight: 500, fill: 'var(--text-primary)' }}
          />
          <Tooltip
            content={<ChartTooltip titleFormatter={(row) => `${row.vehicle_class} Class`} />}
            cursor={{ fill: 'var(--bg-hover)' }}
          />
          <Bar
            dataKey="count"
            name="Crossings"
            radius={[0, 8, 8, 0]}
            maxBarSize={32}
            isAnimationActive={false}
          >
            {data.map((entry) => (
              <Cell key={entry.vehicle_class} fill={entry.fill} />
            ))}
            <LabelList
              dataKey="valueLabel"
              position="right"
              offset={8}
              style={{
                fontSize: 11.5,
                fontWeight: 600,
                fill: 'var(--text-primary)',
                fontFamily: 'var(--font-mono)',
              }}
            />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
