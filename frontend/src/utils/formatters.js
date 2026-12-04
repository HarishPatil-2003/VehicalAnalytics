/** Formatting utilities, color mappings, and telemetry helpers. */

export const VEHICLE_COLOR_HEX = {
  Black: '#1e293b',
  Blue: '#2563eb',
  Brown: '#92400e',
  Green: '#16a34a',
  Grey: '#64748b',
  Gray: '#64748b',
  Orange: '#ea580c',
  Pink: '#ec4899',
  Purple: '#9333ea',
  Red: '#dc2626',
  White: '#f8fafc',
  Silver: '#cbd5e1',
  Yellow: '#eab308',
  Unknown: null,
};

export function normalizeVehicleColor(rawColor) {
  const trimmed = String(rawColor ?? '').trim();
  if (!trimmed || trimmed.toLowerCase() === 'unknown') {
    return 'Unknown';
  }
  return trimmed.charAt(0).toUpperCase() + trimmed.slice(1).toLowerCase();
}

export function getColorHex(rawColor) {
  const normalized = normalizeVehicleColor(rawColor);
  return VEHICLE_COLOR_HEX[normalized] ?? '#64748b';
}

export function formatNumber(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return '—';
  }
  return new Intl.NumberFormat('en-US').format(Number(value));
}

export function formatPercent(value, digits = 1) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return '0.0%';
  }
  return `${Number(value).toFixed(digits)}%`;
}

export function formatConfidence(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return '0.0%';
  }
  return `${(Number(value) * 100).toFixed(1)}%`;
}

export function formatTimestamp(isoString, mode = 'utc') {
  if (!isoString) return '—';
  const dt = new Date(isoString);
  if (Number.isNaN(dt.getTime())) return String(isoString);

  if (mode === 'local') {
    return dt.toLocaleString(undefined, {
      year: 'numeric',
      month: 'short',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
      hour12: false,
    });
  }

  return dt.toISOString().replace('T', ' ').slice(0, 19) + ' UTC';
}

export function formatShortBucket(isoString, interval = 'hour', mode = 'utc') {
  if (!isoString) return '—';
  const dt = new Date(isoString);
  if (Number.isNaN(dt.getTime())) return String(isoString);

  if (mode === 'local') {
    if (interval === 'day') {
      return dt.toLocaleDateString(undefined, { month: 'short', day: '2-digit' });
    }
    return dt.toLocaleTimeString(undefined, {
      hour: '2-digit',
      minute: '2-digit',
      hour12: false,
    });
  }

  const iso = dt.toISOString();
  if (interval === 'day') return iso.slice(0, 10);
  return `${iso.slice(5, 10)} ${iso.slice(11, 16)}`;
}

export function formatDurationSeconds(startedAt, endedAt) {
  if (!startedAt) return '—';
  const startMs = new Date(startedAt).getTime();
  const endMs = endedAt ? new Date(endedAt).getTime() : Date.now();
  if (Number.isNaN(startMs) || Number.isNaN(endMs) || endMs < startMs) {
    return '—';
  }
  const totalSec = Math.round((endMs - startMs) / 1000);
  if (totalSec < 60) return `${totalSec}s`;
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  return `${mins}m ${secs}s`;
}

export function shortUuid(value) {
  const s = String(value ?? '');
  if (s.length <= 13) return s;
  return `${s.slice(0, 8)}...${s.slice(-4)}`;
}

export function toUtcIsoInput(datetimeLocalValue) {
  if (!datetimeLocalValue) return undefined;
  const parsed = new Date(datetimeLocalValue);
  if (Number.isNaN(parsed.getTime())) return undefined;
  return parsed.toISOString();
}

export function formatHmsTime(totalSeconds) {
  if (totalSeconds === null || totalSeconds === undefined || Number.isNaN(Number(totalSeconds))) {
    return '00:00:00';
  }
  const safe = Math.max(0, Math.floor(Number(totalSeconds)));
  const hours = Math.floor(safe / 3600);
  const mins = Math.floor((safe % 3600) / 60);
  const secs = safe % 60;
  return [hours, mins, secs].map((n) => String(n).padStart(2, '0')).join(':');
}

export function formatBytes(bytes) {
  if (bytes === null || bytes === undefined || Number.isNaN(Number(bytes))) {
    return '—';
  }
  const val = Number(bytes);
  if (val < 1024) return `${val} B`;
  if (val < 1024 * 1024) return `${(val / 1024).toFixed(1)} KB`;
  if (val < 1024 * 1024 * 1024) return `${(val / (1024 * 1024)).toFixed(2)} MB`;
  return `${(val / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}
