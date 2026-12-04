import { formatNumber, formatPercent } from '../../utils/formatters.js';
import styles from './charts.module.css';

/**
 * Shared white/carbon neumorphic tooltip across timeline, bar, and donut charts.
 */
export function ChartTooltip({
  active,
  payload,
  label,
  titleFormatter,
  showTotal = false,
  unitLabel = 'crossings',
}) {
  if (!active || !Array.isArray(payload) || payload.length === 0) {
    return null;
  }

  const firstRow = payload[0]?.payload || {};
  const headerText = titleFormatter
    ? titleFormatter(firstRow, label)
    : firstRow.tooltipTitle || firstRow.label || firstRow.vehicle_class || label || 'Telemetry';

  const isZeroBucket = Boolean(firstRow.isZeroFilled);
  const sumVal = payload.reduce((acc, item) => acc + Number(item.value || 0), 0);

  return (
    <div className={styles.tooltipCard} role="status">
      <div className={styles.tooltipHeader}>
        <div>{headerText}</div>
        {isZeroBucket ? (
          <div className={styles.tooltipSub}>No crossings recorded in interval</div>
        ) : null}
      </div>

      <div className={styles.tooltipList}>
        {payload.map((entry, idx) => {
          const itemPayload = entry.payload || {};
          const dotColor = entry.color || itemPayload.fill || 'var(--accent-primary)';
          const name = entry.name || itemPayload.label || entry.dataKey || 'Count';
          const rawShare =
            itemPayload.percentage !== undefined ? itemPayload.percentage : itemPayload.pct;
          const hasShare = rawShare !== undefined && rawShare !== null && Number.isFinite(Number(rawShare));

          return (
            <div key={`${name}-${idx}`} className={styles.tooltipRow}>
              <span className={styles.tooltipSeries}>
                <span className={styles.tooltipDot} style={{ backgroundColor: dotColor }} />
                <span>{name}</span>
              </span>
              <span className={styles.tooltipValGroup}>
                <span className={styles.tooltipVal}>{formatNumber(entry.value)}</span>
                {hasShare ? (
                  <span className={styles.tooltipShare}>({formatPercent(rawShare)})</span>
                ) : null}
              </span>
            </div>
          );
        })}
      </div>

      {showTotal && payload.length > 1 ? (
        <div className={styles.tooltipFooter}>
          <span>Total {unitLabel}</span>
          <span className="mono tabular">{formatNumber(sumVal)}</span>
        </div>
      ) : null}
    </div>
  );
}
