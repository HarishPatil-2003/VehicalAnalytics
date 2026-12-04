import {
  formatShortBucket,
  formatTimestamp,
  getColorHex,
  normalizeVehicleColor,
} from '../../utils/formatters.js';

const INTERVAL_STEP_MS = {
  minute: 60 * 1000,
  hour: 60 * 60 * 1000,
  day: 24 * 60 * 60 * 1000,
};

const INTERVAL_MAX_ZERO_FILL_STEPS = {
  minute: 180,
  hour: 168,
  day: 90,
};

export function getChartColors(theme = 'light') {
  if (theme === 'dark') {
    return {
      indigo: '#857BF2',
      violet: '#A89FF9',
      teal: '#36B88D',
      amber: '#EDB55C',
      rose: '#EE7D86',
      trackBg: '#222433',
      pointStroke: '#1B1C27',
      seriesPalette: ['#857BF2', '#36B88D', '#A89FF9', '#EDB55C'],
    };
  }
  return {
    indigo: '#403DA8',
    violet: '#7569E8',
    teal: '#1F9D8B',
    amber: '#E8A94A',
    rose: '#E76C75',
    trackBg: '#F0F2F8',
    pointStroke: '#FFFFFF',
    seriesPalette: ['#403DA8', '#1F9D8B', '#7569E8', '#E8A94A'],
  };
}

export function getColorSliceStyle(rawColor, theme = 'light') {
  const label = normalizeVehicleColor(rawColor);
  if (label === 'Unknown') {
    return {
      label: 'Unknown',
      fill: theme === 'dark' ? '#64748B' : '#CBD5E1',
      stroke: 'var(--status-warning)',
      isUnknown: true,
    };
  }
  if (label === 'White') {
    return {
      label: 'White',
      fill: theme === 'dark' ? '#E2E8F0' : '#E9EEF5',
      stroke: '#94A3B8',
      isUnknown: false,
    };
  }
  return {
    label,
    fill: getColorHex(label),
    stroke: 'var(--bg-panel)',
    isUnknown: false,
  };
}

/**
 * Normalizes API timeline buckets in strict UTC ascending chronological order
 * and represents bounded missing intermediate time intervals factually as 0
 * so charts never interpolate phantom activity across idle windows.
 */
export function transformTimelineBuckets(buckets = [], interval = 'hour', timestampMode = 'utc') {
  if (!Array.isArray(buckets) || buckets.length === 0) return [];

  const valid = buckets
    .map((b) => {
      const ms = Date.parse(b.bucket_start);
      return Number.isFinite(ms)
        ? {
            bucketMs: ms,
            bucket_start: new Date(ms).toISOString(),
            total_crossings: Number(b.total_crossings || 0),
            a_to_b_count: Number(b.a_to_b_count || 0),
            b_to_a_count: Number(b.b_to_a_count || 0),
          }
        : null;
    })
    .filter(Boolean)
    .sort((a, b) => a.bucketMs - b.bucketMs);

  if (valid.length === 0) return [];

  // Deduplicate identical bucket timestamps defensively by summing
  const byMs = new Map();
  for (const row of valid) {
    const prev = byMs.get(row.bucketMs);
    if (prev) {
      prev.total_crossings += row.total_crossings;
      prev.a_to_b_count += row.a_to_b_count;
      prev.b_to_a_count += row.b_to_a_count;
    } else {
      byMs.set(row.bucketMs, { ...row, isZeroFilled: false });
    }
  }

  const ordered = Array.from(byMs.values()).sort((a, b) => a.bucketMs - b.bucketMs);
  const stepMs = INTERVAL_STEP_MS[interval];
  const maxSteps = INTERVAL_MAX_ZERO_FILL_STEPS[interval];

  const firstMs = ordered[0].bucketMs;
  const lastMs = ordered[ordered.length - 1].bucketMs;
  const expectedSteps = stepMs ? Math.round((lastMs - firstMs) / stepMs) : 0;

  let result;
  if (stepMs && maxSteps && expectedSteps > 0 && expectedSteps <= maxSteps) {
    result = [];
    for (let t = firstMs; t <= lastMs + stepMs * 0.25; t += stepMs) {
      const snapped = Math.round((t - firstMs) / stepMs) * stepMs + firstMs;
      const existing = byMs.get(snapped);
      if (existing) {
        result.push(existing);
      } else {
        result.push({
          bucketMs: snapped,
          bucket_start: new Date(snapped).toISOString(),
          total_crossings: 0,
          a_to_b_count: 0,
          b_to_a_count: 0,
          isZeroFilled: true,
        });
      }
    }
  } else {
    result = ordered;
  }

  return result.map((b) => ({
    ...b,
    label: formatShortBucket(b.bucket_start, interval, timestampMode),
    tooltipTitle: formatTimestamp(b.bucket_start, timestampMode),
  }));
}
