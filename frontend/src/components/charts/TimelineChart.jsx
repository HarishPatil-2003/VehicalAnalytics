import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { usePreferences } from '../../context/PreferencesContext.jsx';
import { EmptyState } from '../ui/StateNotice.jsx';
import { ChartTooltip } from './ChartTooltip.jsx';
import { getChartColors, transformTimelineBuckets } from './chartTheme.js';
import chartStyles from './charts.module.css';

export function TimelineChart({ buckets = [], interval = 'hour', height = 225 }) {
  const { timestampMode, theme } = usePreferences();
  const data = transformTimelineBuckets(buckets, interval, timestampMode);

  if (!data || data.length === 0) {
    return (
      <EmptyState
        title="No timeline buckets"
        message="No crossing events match the selected time window and filters."
      />
    );
  }

  const colors = getChartColors(theme);
  const showAllDots = data.length <= 24;

  return (
    <div style={{ width: '100%' }}>
      <div style={{ width: '100%', height: `${Math.max(185, height - 26)}px` }}>
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={data} margin={{ top: 10, right: 14, left: -10, bottom: 2 }}>
            <defs>
              <linearGradient id="vaTimelineIndigo" x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%" stopColor={colors.indigo} stopOpacity={0.22} />
                <stop offset="95%" stopColor={colors.indigo} stopOpacity={0.01} />
              </linearGradient>
              <linearGradient id="vaTimelineTeal" x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%" stopColor={colors.teal} stopOpacity={0.2} />
                <stop offset="95%" stopColor={colors.teal} stopOpacity={0.01} />
              </linearGradient>
            </defs>

            <CartesianGrid strokeDasharray="3 4" stroke="var(--chart-grid)" vertical={false} />
            <XAxis
              dataKey="label"
              axisLine={false}
              tickLine={false}
              padding={{ left: 16, right: 16 }}
              interval={data.length <= 6 ? 0 : 'preserveStartEnd'}
              minTickGap={20}
              tick={{ fontSize: 11, fill: 'var(--chart-axis)' }}
            />
            <YAxis
              allowDecimals={false}
              axisLine={false}
              tickLine={false}
              width={32}
              tick={{ fontSize: 11, fill: 'var(--chart-axis)' }}
            />
            <Tooltip
              content={<ChartTooltip showTotal unitLabel="crossings" />}
              cursor={{ stroke: 'var(--border-strong)', strokeWidth: 1, strokeDasharray: '4 4' }}
            />
            <Area
              type="monotone"
              dataKey="a_to_b_count"
              name="A → B (Entry)"
              stroke={colors.indigo}
              strokeWidth={2.4}
              fill="url(#vaTimelineIndigo)"
              isAnimationActive={false}
              dot={
                showAllDots
                  ? { r: 3.5, strokeWidth: 2, stroke: colors.pointStroke, fill: colors.indigo }
                  : false
              }
              activeDot={{ r: 5.5, strokeWidth: 2, stroke: colors.pointStroke, fill: colors.indigo }}
            />
            <Area
              type="monotone"
              dataKey="b_to_a_count"
              name="B → A (Exit)"
              stroke={colors.teal}
              strokeWidth={2.4}
              fill="url(#vaTimelineTeal)"
              isAnimationActive={false}
              dot={
                showAllDots
                  ? { r: 3.5, strokeWidth: 2, stroke: colors.pointStroke, fill: colors.teal }
                  : false
              }
              activeDot={{ r: 5.5, strokeWidth: 2, stroke: colors.pointStroke, fill: colors.teal }}
            />
          </AreaChart>
        </ResponsiveContainer>
      </div>

      <div className={chartStyles.inlineLegend}>
        <span className={chartStyles.inlineLegendItem}>
          <span className={chartStyles.inlineLegendSwatch} style={{ backgroundColor: colors.indigo }} />
          <span>A → B (Entry)</span>
        </span>
        <span className={chartStyles.inlineLegendItem}>
          <span className={chartStyles.inlineLegendSwatch} style={{ backgroundColor: colors.teal }} />
          <span>B → A (Exit)</span>
        </span>
      </div>
    </div>
  );
}
