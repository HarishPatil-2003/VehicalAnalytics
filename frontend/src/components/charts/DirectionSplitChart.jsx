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

export function DirectionSplitChart({ aToB = 0, bToA = 0, height = 210 }) {
  const { theme } = usePreferences();
  const total = aToB + bToA;
  if (total === 0) {
    return (
      <EmptyState
        title="No directional crossings"
        message="A → B and B → A counts will appear once vehicles cross the virtual line."
      />
    );
  }

  const colors = getChartColors(theme);
  const data = [
    {
      label: 'A → B (Entry)',
      direction: 'A_TO_B',
      count: aToB,
      pct: Number(((aToB * 100) / total).toFixed(1)),
      valueLabel: `${aToB} (${((aToB * 100) / total).toFixed(1)}%)`,
      fill: colors.indigo,
    },
    {
      label: 'B → A (Exit)',
      direction: 'B_TO_A',
      count: bToA,
      pct: Number(((bToA * 100) / total).toFixed(1)),
      valueLabel: `${bToA} (${((bToA * 100) / total).toFixed(1)}%)`,
      fill: colors.teal,
    },
  ];

  return (
    <div style={{ width: '100%', height: `${height}px` }}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} layout="vertical" margin={{ top: 10, right: 92, left: 6, bottom: 6 }}>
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
            dataKey="label"
            width={102}
            axisLine={false}
            tickLine={false}
            tick={{ fontSize: 12, fontWeight: 500, fill: 'var(--text-primary)' }}
          />
          <Tooltip
            content={<ChartTooltip titleFormatter={(row) => row.label} />}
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
              <Cell key={entry.direction} fill={entry.fill} />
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
