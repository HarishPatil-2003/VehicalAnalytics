import { cleanQueryParams, unwrapApiEnvelope } from './httpClient.js';

export async function fetchAppHealth(client, signal) {
  const res = await client.get('/api/v1/health', { signal });
  return unwrapApiEnvelope(res);
}

export async function fetchDatabaseHealth(client, signal) {
  const res = await client.get('/api/v1/health/database', { signal });
  return unwrapApiEnvelope(res);
}

export async function fetchStreamHealth(client, signal) {
  const res = await client.get('/api/v1/health/stream', { signal });
  return unwrapApiEnvelope(res);
}

export async function fetchBootstrapHealth(client, signal) {
  const res = await client.get('/health', { signal });
  return { data: res.data, serverTimestamp: null };
}

export async function fetchAnalyticsSummary(client, filters = {}, signal) {
  const res = await client.get('/api/v1/analytics/summary', {
    params: cleanQueryParams(filters),
    signal,
  });
  return unwrapApiEnvelope(res);
}

export async function fetchVehicleClasses(client, filters = {}, signal) {
  const res = await client.get('/api/v1/analytics/vehicle-classes', {
    params: cleanQueryParams(filters),
    signal,
  });
  return unwrapApiEnvelope(res);
}

export async function fetchVehicleColors(client, filters = {}, signal) {
  const res = await client.get('/api/v1/analytics/vehicle-colors', {
    params: cleanQueryParams(filters),
    signal,
  });
  return unwrapApiEnvelope(res);
}

export async function fetchDirections(client, filters = {}, signal) {
  const res = await client.get('/api/v1/analytics/directions', {
    params: cleanQueryParams(filters),
    signal,
  });
  return unwrapApiEnvelope(res);
}

export async function fetchTimeline(client, { interval = 'hour', ...filters } = {}, signal) {
  const res = await client.get('/api/v1/analytics/timeline', {
    params: cleanQueryParams({ interval, ...filters }),
    signal,
  });
  return unwrapApiEnvelope(res);
}

export async function fetchRecentEvents(
  client,
  { limit = 50, offset = 0, ...filters } = {},
  signal
) {
  const res = await client.get('/api/v1/events/recent', {
    params: cleanQueryParams({ limit, offset, ...filters }),
    signal,
  });
  return unwrapApiEnvelope(res);
}

export async function fetchEventDetail(client, eventUuid, signal) {
  const res = await client.get(`/api/v1/events/${encodeURIComponent(eventUuid)}`, { signal });
  return unwrapApiEnvelope(res);
}

export async function fetchPipelineRuns(
  client,
  { limit = 50, offset = 0, camera_id, status, source_type } = {},
  signal
) {
  const res = await client.get('/api/v1/runs', {
    params: cleanQueryParams({ limit, offset, camera_id, status, source_type }),
    signal,
  });
  return unwrapApiEnvelope(res);
}

export function resolveBackendAssetUrl(baseUrl, relativePath) {
  if (!relativePath) return '';
  if (/^https?:\/\//i.test(relativePath)) return relativePath;
  const base = String(baseUrl || 'http://127.0.0.1:8000').replace(/\/+$/, '');
  const rel = String(relativePath).startsWith('/') ? relativePath : `/${relativePath}`;
  return `${base}${rel}`;
}

export async function fetchVideos(client, signal) {
  const res = await client.get('/api/v1/videos', { signal });
  return unwrapApiEnvelope(res);
}

export async function uploadVideoFile(client, { file, displayName, onUploadProgress, signal }) {
  const formData = new FormData();
  formData.append('file', file);
  if (displayName && displayName.trim()) {
    formData.append('display_name', displayName.trim());
  }
  const res = await client.post('/api/v1/videos/upload', formData, {
    timeout: 180000,
    onUploadProgress,
    signal,
  });
  return unwrapApiEnvelope(res);
}

export async function startVideoAnalysis(client, videoId, config, signal) {
  const res = await client.post(`/api/v1/videos/${videoId}/analyze`, config, {
    timeout: 15000,
    signal,
  });
  return unwrapApiEnvelope(res);
}

export async function fetchAnalysisJobs(client, { video_id, status, limit = 30, offset = 0 } = {}, signal) {
  const res = await client.get('/api/v1/jobs', {
    params: cleanQueryParams({ video_id, status, limit, offset }),
    signal,
  });
  return unwrapApiEnvelope(res);
}

export async function fetchJobProgress(client, runId, signal) {
  const res = await client.get(`/api/v1/jobs/${runId}/progress`, { signal });
  return unwrapApiEnvelope(res);
}

export async function cancelAnalysisJob(client, runId, signal) {
  const res = await client.post(`/api/v1/jobs/${runId}/cancel`, {}, { signal });
  return unwrapApiEnvelope(res);
}

export async function fetchJobResults(client, runId, signal) {
  const res = await client.get(`/api/v1/jobs/${runId}/results`, { signal });
  return unwrapApiEnvelope(res);
}

export async function fetchJobOverlays(client, runId, signal) {
  const res = await client.get(`/api/v1/jobs/${runId}/overlays`, { timeout: 25000, signal });
  return unwrapApiEnvelope(res);
}

export async function fetchAnnotationSchema(client, signal) {
  const res = await client.get('/api/v1/videos/annotation-schema', { signal });
  return unwrapApiEnvelope(res);
}

export async function fetchVideoAnnotations(client, videoId, signal) {
  const res = await client.get(`/api/v1/videos/${videoId}/annotations`, { signal });
  return unwrapApiEnvelope(res);
}

export async function uploadVideoAnnotation(client, videoId, payload, signal) {
  const res = await client.post(`/api/v1/videos/${videoId}/annotations`, payload, { signal });
  return unwrapApiEnvelope(res);
}

export async function evaluateAnalysisRun(client, runId, payload = {}, signal) {
  const res = await client.post(`/api/v1/jobs/${runId}/evaluate`, payload, {
    timeout: 30000,
    signal,
  });
  return unwrapApiEnvelope(res);
}

export async function fetchRunComparison(client, runIds = [], signal) {
  const res = await client.get('/api/v1/runs/compare', {
    params: { run_ids: runIds.join(',') },
    signal,
  });
  return unwrapApiEnvelope(res);
}
