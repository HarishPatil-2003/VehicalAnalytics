import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { MemoryRouter } from 'react-router-dom';
import { createServer } from 'vite';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const frontendRoot = path.resolve(__dirname, '..');

async function renderAsyncHtml(element) {
  const { renderToReadableStream } = await import('react-dom/server');
  if (typeof renderToReadableStream === 'function') {
    const stream = await renderToReadableStream(element);
    await stream.allReady;
    return await new Response(stream).text();
  }
  return renderToStaticMarkup(element);
}

function installMockBrowserGlobals() {
  const store = new Map();
  const docElement = {
    dataset: { theme: 'light' },
    style: { colorScheme: 'light' },
  };
  globalThis.window = {
    location: { href: 'http://127.0.0.1:5173/' },
    localStorage: {
      getItem: (k) => (store.has(k) ? store.get(k) : null),
      setItem: (k, v) => store.set(k, String(v)),
      removeItem: (k) => store.delete(k),
      clear: () => store.clear(),
    },
    addEventListener: () => {},
    removeEventListener: () => {},
  };
  globalThis.document = {
    documentElement: docElement,
    hidden: false,
    addEventListener: () => {},
    removeEventListener: () => {},
  };
  return { store, docElement };
}

let viteServer;

test.before(async () => {
  installMockBrowserGlobals();
  viteServer = await createServer({
    root: frontendRoot,
    server: { middlewareMode: true },
    appType: 'custom',
    optimizeDeps: { noDiscovery: true },
    logLevel: 'error',
  });
});

test.after(async () => {
  await viteServer?.close();
});

test('API client unwraps success envelopes and normalizes FastAPI & DB unavailable errors', async () => {
  const httpMod = await viteServer.ssrLoadModule('/src/api/httpClient.js');
  const apiMod = await viteServer.ssrLoadModule('/src/api/analyticsApi.js');

  assert.deepEqual(
    httpMod.cleanQueryParams({ camera_id: 'camera-001', vehicle_class: '', run_id: null, limit: 25 }),
    { camera_id: 'camera-001', limit: 25 }
  );

  // Mock Axios adapter verifying every real endpoint contract
  const requests = [];
  const client = httpMod.createApiHttpClient('http://127.0.0.1:8000');
  client.defaults.adapter = async (config) => {
    requests.push({ url: config.url, params: config.params });
    if (config.url === '/api/v1/health/database') {
      const err = new Error('Service Unavailable');
      err.response = {
        status: 503,
        statusText: 'Service Unavailable',
        data: {
          success: false,
          error: {
            code: 'DATABASE_UNAVAILABLE',
            message: 'PostgreSQL is offline',
            details: { connected: false },
          },
        },
      };
      throw err;
    }
    return {
      status: 200,
      data: {
        success: true,
        timestamp: '2026-12-03T15:00:00Z',
        data:
          config.url === '/api/v1/analytics/summary'
            ? { summary: { total_crossings: 4, distinct_run_tracks: 4 } }
            : { ok: true },
      },
    };
  };

  const summary = await apiMod.fetchAnalyticsSummary(client, { camera_id: 'camera-001', empty: '' });
  assert.equal(summary.data.summary.total_crossings, 4);
  assert.equal(summary.serverTimestamp, '2026-12-03T15:00:00Z');
  assert.deepEqual(requests[0].params, { camera_id: 'camera-001' });

  await apiMod.fetchVehicleClasses(client);
  await apiMod.fetchVehicleColors(client);
  await apiMod.fetchDirections(client);
  await apiMod.fetchTimeline(client, { interval: 'minute' });
  await apiMod.fetchRecentEvents(client, { limit: 10, offset: 20 });
  await apiMod.fetchEventDetail(client, 'cffa6048-9c9b-5fd8-874c-b2d72e6dd1e7');
  await apiMod.fetchPipelineRuns(client, { status: 'completed' });
  await apiMod.fetchAppHealth(client);
  await apiMod.fetchStreamHealth(client);

  await assert.rejects(
    () => apiMod.fetchDatabaseHealth(client),
    (err) => err instanceof httpMod.ApiClientError && err.code === 'DATABASE_UNAVAILABLE' && err.status === 503
  );
});

test('Preferences & theme persistence default to light and persist updates in localStorage', async () => {
  const { store, docElement } = installMockBrowserGlobals();
  const prefMod = await viteServer.ssrLoadModule('/src/context/PreferencesContext.jsx');

  const initial = prefMod.loadInitialPreferences();
  assert.equal(initial.theme, 'light');
  assert.equal(initial.pollingIntervalSec, 15);
  assert.equal(initial.pauseWhenHidden, true);
  assert.equal(initial.sidebarCollapsed, false);

  store.set(prefMod.STORAGE_KEYS.theme, 'dark');
  store.set(prefMod.STORAGE_KEYS.pollingSec, '30');
  store.set(prefMod.STORAGE_KEYS.sidebarCollapsed, 'true');
  const reloaded = prefMod.loadInitialPreferences();
  assert.equal(reloaded.theme, 'dark');
  assert.equal(reloaded.pollingIntervalSec, 30);
  assert.equal(reloaded.sidebarCollapsed, true);

  prefMod.applyDocumentTheme('dark');
  assert.equal(docElement.dataset.theme, 'dark');
  prefMod.applyDocumentTheme('light');
  assert.equal(docElement.dataset.theme, 'light');
});

test('Charts, KPI cards, ColorSwatch (including Unknown), and empty/loading/503 banners render cleanly', async () => {
  const { KpiCard } = await viteServer.ssrLoadModule('/src/components/ui/KpiCard.jsx');
  const { ColorSwatch } = await viteServer.ssrLoadModule('/src/components/ui/ColorSwatch.jsx');
  const { EmptyState, ErrorBanner, LoadingSkeleton } = await viteServer.ssrLoadModule(
    '/src/components/ui/StateNotice.jsx'
  );
  const { VehicleClassChart } = await viteServer.ssrLoadModule('/src/components/charts/VehicleClassChart.jsx');
  const { VehicleColorChart } = await viteServer.ssrLoadModule('/src/components/charts/VehicleColorChart.jsx');
  const { TimelineChart } = await viteServer.ssrLoadModule('/src/components/charts/TimelineChart.jsx');
  const { DirectionSplitChart } = await viteServer.ssrLoadModule('/src/components/charts/DirectionSplitChart.jsx');

  const html = renderToStaticMarkup(
    React.createElement(
      'div',
      null,
      React.createElement(KpiCard, {
        label: 'Total Crossings',
        value: '11',
        subtitle: 'PG19',
        tone: 'indigo',
        sparklineData: [4, 7, 11],
      }),
      React.createElement(ColorSwatch, { color: 'Unknown' }),
      React.createElement(ColorSwatch, { color: 'Red' }),
      React.createElement(LoadingSkeleton, { rows: 3 }),
      React.createElement(ErrorBanner, {
        error: { code: 'DATABASE_UNAVAILABLE', message: 'PG unreachable', status: 503 },
        isStaleNotice: false,
      }),
      React.createElement(ErrorBanner, {
        error: { code: 'NETWORK_ERROR', message: 'Timeout' },
        isStaleNotice: true,
      }),
      React.createElement(VehicleClassChart, { items: [] }),
      React.createElement(VehicleColorChart, { items: [] }),
      React.createElement(TimelineChart, { buckets: [] }),
      React.createElement(DirectionSplitChart, { aToB: 0, bToA: 0 }),
      React.createElement(EmptyState, { title: 'Empty Ledger' })
    )
  );

  assert.match(html, /Total Crossings/);
  assert.match(html, /<polyline\b/);
  assert.match(html, /Unknown/);
  assert.match(html, /Red/);
  assert.match(html, /PostgreSQL Database Unavailable \(HTTP 503\)/);
  assert.match(html, /Showing Previously Loaded Data/);
  assert.match(html, /No vehicle class data/);
  assert.match(html, /No color observations/);
  assert.match(html, /No timeline buckets/);
  assert.match(html, /No directional crossings/);
});

test('Navigation and all 9 dashboard routes render without errors or fake video streams', async () => {
  const { NAV_ITEMS, AppShell } = await viteServer.ssrLoadModule('/src/components/Layout/AppShell.jsx');
  const { DashboardRoutes } = await viteServer.ssrLoadModule('/src/App.jsx');
  const { PreferencesProvider } = await viteServer.ssrLoadModule('/src/context/PreferencesContext.jsx');

  assert.equal(NAV_ITEMS.length, 9);

  const routes = ['/', '/live', '/test-lab', '/analytics', '/events', '/history', '/runs', '/health', '/settings'];
  for (const route of routes) {
    const html = await renderAsyncHtml(
      React.createElement(
        MemoryRouter,
        { initialEntries: [route] },
        React.createElement(
          PreferencesProvider,
          null,
          React.createElement(
            AppShell,
            {
              globalHealth: {
                appData: { status: 'ok', version: '0.7.0', openvino_device: 'CPU' },
                dbData: { connected: true, latency_ms: 1.2 },
                lastUpdatedAt: '2026-12-03T15:00:00Z',
              },
              onGlobalRefresh: () => {},
            },
            React.createElement(DashboardRoutes, { globalTick: 0 })
          )
        )
      )
    );
    assert.match(html, /Vehicle Analytics/);
    assert.match(html, /API Online/);
    assert.match(html, /PG 19\.0 · 1\.2 ms/);
    if (route === '/live') {
      assert.doesNotMatch(html, /<video\b/);
      assert.match(html, /MediaMTX Server/);
      assert.match(html, /RTSP Ingestion/);
      assert.match(html, /WebRTC Signaling/);
      assert.match(html, /Browser Playback/);
      assert.match(html, /CV Pipeline/);
    }
    if (route === '/test-lab') {
      assert.match(html, /1\. Video Library/);
      assert.match(html, /2\. Upload Test Video/);
      assert.match(html, /3\. Video Preview &amp; Detection Overlays/);
      assert.match(html, /Accuracy not evaluated — ground-truth annotations unavailable\./);
    }
    if (route === '/settings') {
      assert.match(html, /Light Indigo \(Default\)/);
      assert.match(html, /Dark Carbon/);
      assert.match(html, /Every 15 seconds/);
    }
  }
});

test('WebRtcStreamPlayer and MidnightLaneStage render honest live vs standby telemetry states', async () => {
  const { MidnightLaneStage } = await viteServer.ssrLoadModule(
    '/src/components/telemetry/MidnightLaneStage.jsx'
  );
  const { WebRtcStreamPlayer, resolvePlayerSource } = await viteServer.ssrLoadModule(
    '/src/components/telemetry/WebRtcStreamPlayer.jsx'
  );

  const stageHtml = renderToStaticMarkup(
    React.createElement(MidnightLaneStage, {
      totalCrossings: 15,
      aToB: 7,
      bToA: 8,
      latestEvent: { vehicle_class: 'Car', vehicle_color: 'White', direction: 'A_TO_B', line_id: 'line-1' },
      streamLive: true,
      activeRuns: 1,
    })
  );
  assert.match(stageHtml, /ACTIVE LANE/);
  assert.match(stageHtml, /Car \(White\)/);
  assert.match(stageHtml, /A→B 7/);
  assert.match(stageHtml, /B→A 8/);

  const idleStageHtml = renderToStaticMarkup(
    React.createElement(MidnightLaneStage, { totalCrossings: 0, streamLive: false, activeRuns: 0 })
  );
  assert.match(idleStageHtml, /STANDBY/);

  const unavailableSource = resolvePlayerSource({
    streamHealth: {
      mediamtx: { reachable: false },
      webrtc_signaling: { available: false, endpoint_ready: false, whep_url: null },
      browser_playback: { available: false, whep_url: null, reason: 'MediaMTX offline' },
    },
    customPlaybackUrl: '',
  });
  assert.equal(unavailableSource.readyToConnect, false);

  const liveSource = resolvePlayerSource({
    streamHealth: {
      mediamtx: { reachable: true },
      webrtc_signaling: {
        available: true,
        endpoint_ready: true,
        http_status: 204,
        whep_url: 'http://127.0.0.1:8889/traffic/whep',
      },
      browser_playback: {
        available: true,
        whep_url: 'http://127.0.0.1:8889/traffic/whep',
        reason: null,
      },
    },
    customPlaybackUrl: '',
  });
  assert.equal(liveSource.readyToConnect, true);
  assert.equal(liveSource.mode, 'whep');
  assert.equal(liveSource.url, 'http://127.0.0.1:8889/traffic/whep');

  const offlinePlayerHtml = renderToStaticMarkup(
    React.createElement(WebRtcStreamPlayer, {
      streamHealth: {
        mediamtx: { reachable: false },
        browser_playback: {
          available: false,
          whep_url: 'http://127.0.0.1:8889/traffic/whep',
          reason: 'MediaMTX RTSP/WebRTC server is currently unreachable.',
        },
      },
      cameraLabel: 'camera-001',
    })
  );
  assert.doesNotMatch(offlinePlayerHtml, /<video\b/);
  assert.match(offlinePlayerHtml, /Retry Stream/);
  assert.match(offlinePlayerHtml, /WebRTC \(WHEP\)/);
});

test('FilterBar & Pagination controls render expected options and active states', async () => {
  const { FilterBar } = await viteServer.ssrLoadModule('/src/components/events/FilterBar.jsx');
  const html = renderToStaticMarkup(
    React.createElement(FilterBar, {
      filters: { camera_id: 'camera-001', vehicle_class: 'Car', vehicle_color: 'White', direction: 'A_TO_B' },
      onChange: () => {},
      onReset: () => {},
      showRunIdFilter: true,
      showDateFilters: true,
    })
  );
  assert.match(html, /camera-001/);
  assert.match(html, /All Classes/);
  assert.match(html, /Unknown/);
  assert.match(html, /Start Time/);
  assert.match(html, /Reset/);
});

test('Populated charts render cleanly and polling helpers prevent overlaps while preserving stale data', async () => {
  const { VehicleClassChart } = await viteServer.ssrLoadModule('/src/components/charts/VehicleClassChart.jsx');
  const { VehicleColorChart } = await viteServer.ssrLoadModule('/src/components/charts/VehicleColorChart.jsx');
  const { TimelineChart } = await viteServer.ssrLoadModule('/src/components/charts/TimelineChart.jsx');
  const { DirectionSplitChart } = await viteServer.ssrLoadModule('/src/components/charts/DirectionSplitChart.jsx');
  const pollMod = await viteServer.ssrLoadModule('/src/hooks/usePollingResource.js');

  const populatedHtml = renderToStaticMarkup(
    React.createElement(
      'div',
      null,
      React.createElement(VehicleClassChart, {
        items: [
          { vehicle_class: 'Car', count: 8, percentage: 72.7 },
          { vehicle_class: 'Truck', count: 3, percentage: 27.3 },
        ],
      }),
      React.createElement(VehicleColorChart, {
        items: [
          { vehicle_color: 'White', count: 5, percentage: 45.5 },
          { vehicle_color: 'Unknown', count: 2, percentage: 18.2 },
        ],
      }),
      React.createElement(TimelineChart, {
        buckets: [
          {
            bucket_start: '2026-12-03T14:00:00Z',
            total_crossings: 11,
            a_to_b_count: 5,
            b_to_a_count: 6,
          },
          {
            bucket_start: '2026-12-03T16:00:00Z',
            total_crossings: 4,
            a_to_b_count: 2,
            b_to_a_count: 2,
          },
        ],
        interval: 'hour',
      }),
      React.createElement(DirectionSplitChart, { aToB: 5, bToA: 6 })
    )
  );
  assert.match(populatedHtml, /recharts-responsive-container/);
  assert.match(populatedHtml, /White/);
  assert.match(populatedHtml, /Unknown/);
  assert.match(populatedHtml, /45\.5%/);
  assert.match(populatedHtml, /Vehicles/);

  const chartThemeMod = await viteServer.ssrLoadModule('/src/components/charts/chartTheme.js');
  const tooltipMod = await viteServer.ssrLoadModule('/src/components/charts/ChartTooltip.jsx');
  const filled = chartThemeMod.transformTimelineBuckets(
    [
      { bucket_start: '2026-12-03T16:00:00Z', total_crossings: 4, a_to_b_count: 2, b_to_a_count: 2 },
      { bucket_start: '2026-12-03T14:00:00Z', total_crossings: 11, a_to_b_count: 5, b_to_a_count: 6 },
    ],
    'hour',
    'utc'
  );
  assert.equal(filled.length, 3);
  assert.equal(filled[0].total_crossings, 11);
  assert.equal(filled[1].total_crossings, 0);
  assert.equal(filled[1].isZeroFilled, true);
  assert.equal(filled[2].total_crossings, 4);

  const zeroTipHtml = renderToStaticMarkup(
    React.createElement(tooltipMod.ChartTooltip, {
      active: true,
      showTotal: true,
      payload: [
        {
          name: 'A → B (Entry)',
          value: 0,
          color: '#403DA8',
          payload: { tooltipTitle: '2026-12-03 15:00:00 UTC', isZeroFilled: true },
        },
        {
          name: 'B → A (Exit)',
          value: 0,
          color: '#1F9D8B',
          payload: { tooltipTitle: '2026-12-03 15:00:00 UTC', isZeroFilled: true },
        },
      ],
    })
  );
  assert.match(zeroTipHtml, /No crossings recorded in interval/);
  assert.match(zeroTipHtml, /Total crossings/);

  assert.equal(
    pollMod.shouldSkipAutoPoll({
      enabled: true,
      intervalSec: 15,
      pauseWhenHidden: true,
      isTabVisible: false,
      inFlight: false,
    }),
    true
  );
  assert.equal(
    pollMod.shouldSkipAutoPoll({
      enabled: true,
      intervalSec: 15,
      pauseWhenHidden: true,
      isTabVisible: true,
      inFlight: true,
    }),
    true
  );
  assert.equal(
    pollMod.shouldSkipAutoPoll({
      enabled: true,
      intervalSec: 15,
      pauseWhenHidden: true,
      isTabVisible: true,
      inFlight: false,
    }),
    false
  );

  const prevSuccess = pollMod.transitionPollSuccess({ total: 11 }, '2026-12-03T15:00:00Z');
  const afterTransientErr = pollMod.transitionPollFailure(prevSuccess, {
    code: 'DATABASE_UNAVAILABLE',
    status: 503,
  });
  assert.deepEqual(afterTransientErr.data, { total: 11 });
  assert.equal(afterTransientErr.isStale, true);
  assert.equal(afterTransientErr.error.code, 'DATABASE_UNAVAILABLE');
});

test('Video Test Lab formatters, FiniteVideoPlayer, Evaluation, and Comparison render cleanly', async () => {
  const { formatHmsTime, formatBytes } = await viteServer.ssrLoadModule('/src/utils/formatters.js');
  const { FiniteVideoPlayer } = await viteServer.ssrLoadModule(
    '/src/components/video/FiniteVideoPlayer.jsx'
  );
  const { VideoTestLabEvaluation } = await viteServer.ssrLoadModule(
    '/src/components/video/VideoTestLabEvaluation.jsx'
  );
  const { VideoTestLabResults } = await viteServer.ssrLoadModule(
    '/src/components/video/VideoTestLabResults.jsx'
  );
  const { RunComparisonPanel } = await viteServer.ssrLoadModule(
    '/src/components/runs/RunComparisonPanel.jsx'
  );

  assert.equal(formatHmsTime(12), '00:00:12');
  assert.equal(formatHmsTime(30), '00:00:30');
  assert.equal(formatHmsTime(3665), '01:01:05');
  assert.equal(formatBytes(2097152), '2.00 MB');

  const playerHtml = renderToStaticMarkup(
    React.createElement(FiniteVideoPlayer, {
      video: {
        id: 1,
        display_name: 'Default Traffic Sample (traffic.mp4)',
        resolution: '768x432',
        fps: 12.5,
        duration_seconds: 30.16,
      },
      streamUrl: 'http://127.0.0.1:8000/api/v1/videos/1/stream',
      overlaysData: {
        resolution: [768, 432],
        fps: 12.5,
        line: { line_id: 'line-1', start: [0, 216], end: [768, 216] },
        frames: [],
        crossings: [],
      },
      jobStatus: null,
    })
  );
  assert.match(playerHtml, /00:00:00 \/ 00:00:30/);
  assert.match(playerHtml, /768x432/);
  assert.match(playerHtml, /Play/);
  assert.match(playerHtml, /Seg Masks/);
  assert.match(playerHtml, /Track IDs/);
  assert.match(playerHtml, /Trajectories/);
  assert.match(playerHtml, /Counting Line/);
  assert.match(playerHtml, /Original video selected/);

  const annotatedPlayerHtml = renderToStaticMarkup(
    React.createElement(FiniteVideoPlayer, {
      video: {
        id: 2,
        display_name: 'Uploaded Clip',
        resolution: '720x1280',
        fps: 30,
        duration_seconds: 10.33,
      },
      streamUrl: 'http://127.0.0.1:8000/api/v1/videos/2/stream',
      annotatedVideoUrl: 'http://127.0.0.1:8000/api/v1/jobs/50/annotated-video',
      jobStatus: 'completed',
    })
  );
  assert.match(annotatedPlayerHtml, /Annotated output available · Processing completed/);
  assert.match(annotatedPlayerHtml, /Annotated Output/);
  assert.match(annotatedPlayerHtml, /Original Video/);

  const queuedPlayerHtml = renderToStaticMarkup(
    React.createElement(FiniteVideoPlayer, {
      video: { id: 2, display_name: 'Uploaded Clip', resolution: '720x1280', fps: 30, duration_seconds: 10.33 },
      streamUrl: 'http://127.0.0.1:8000/api/v1/videos/2/stream',
      jobStatus: 'queued',
    })
  );
  assert.match(queuedPlayerHtml, /Processing queued/);

  const runningPlayerHtml = renderToStaticMarkup(
    React.createElement(FiniteVideoPlayer, {
      video: { id: 2, display_name: 'Uploaded Clip', resolution: '720x1280', fps: 30, duration_seconds: 10.33 },
      streamUrl: 'http://127.0.0.1:8000/api/v1/videos/2/stream',
      jobStatus: 'running',
    })
  );
  assert.match(runningPlayerHtml, /Processing running/);

  const failedPlayerHtml = renderToStaticMarkup(
    React.createElement(FiniteVideoPlayer, {
      video: { id: 2, display_name: 'Uploaded Clip', resolution: '720x1280', fps: 30, duration_seconds: 10.33 },
      streamUrl: 'http://127.0.0.1:8000/api/v1/videos/2/stream',
      jobStatus: 'failed',
    })
  );
  assert.match(failedPlayerHtml, /Processing failed/);

  const unavailEvalHtml = renderToStaticMarkup(
    React.createElement(VideoTestLabEvaluation, {
      selectedVideo: { id: 1, display_name: 'traffic.mp4' },
      selectedRunId: 19,
      runStatus: 'completed',
      annotations: [],
      evaluation: {
        evaluated: false,
        status: 'unavailable',
        reason: 'Accuracy not evaluated — ground-truth annotations unavailable.',
      },
    })
  );
  assert.match(unavailEvalHtml, /Accuracy not evaluated — ground-truth annotations unavailable\./);

  const realEvalHtml = renderToStaticMarkup(
    React.createElement(VideoTestLabEvaluation, {
      selectedVideo: { id: 2, display_name: 'clip.mp4' },
      selectedRunId: 20,
      runStatus: 'completed',
      annotations: [{ id: 1, name: 'GT Fixture' }],
      evaluation: {
        evaluated: true,
        status: 'evaluated',
        iou_threshold: 0.5,
        annotation: { name: 'GT Fixture', annotated_frames: 10, annotated_objects: 14, annotated_crossings: 2 },
        detection: { precision: 0.9, recall: 0.85, f1_score: 0.874, map_50: 0.88, map_50_95: 0.62 },
        tracking: { mota: 0.8, idf1: 0.84, id_switches: 1, track_fragmentation: 0 },
        color: { accuracy: 0.9, macro_f1: 0.89, unknown_prediction_rate: 0.1, matched_samples: 10 },
        crossing: { tp: 2, fp: 0, fn: 0, precision: 1.0, recall: 1.0, direction_accuracy: 1.0 },
      },
    })
  );
  assert.match(realEvalHtml, /mAP@0\.5: 88\.0%/);
  assert.match(realEvalHtml, /MOTA 80\.0%/);
  assert.match(realEvalHtml, /IDF1 84\.0%/);

  const cmpHtml = renderToStaticMarkup(
    React.createElement(RunComparisonPanel, {
      comparisonData: {
        runs: [
          {
            run_id: 19,
            video_name: 'traffic.mp4',
            status: 'completed',
            model_name: 'yolo26s',
            device: 'CPU',
            processing_fps: 3.8,
            total_frames: 377,
            elapsed_seconds: 99.1,
            total_detections: 1200,
            confirmed_tracks: 7,
            total_crossings: 3,
            a_to_b_count: 1,
            b_to_a_count: 2,
            vehicle_class_distribution: { Car: 3 },
            color_distribution: { White: 2, Unknown: 1 },
            unknown_color_count: 1,
            evaluation: null,
          },
          {
            run_id: 20,
            video_name: 'clip2.mp4',
            status: 'completed',
            model_name: 'yolo26s',
            device: 'CPU',
            processing_fps: 6.2,
            total_frames: 120,
            elapsed_seconds: 19.3,
            total_detections: 220,
            confirmed_tracks: 2,
            total_crossings: 2,
            a_to_b_count: 1,
            b_to_a_count: 1,
            vehicle_class_distribution: { Truck: 2 },
            color_distribution: { Red: 2 },
            unknown_color_count: 0,
            evaluation: null,
          },
        ],
      },
    })
  );
  assert.match(cmpHtml, /Side-by-Side Run Comparison/);
  assert.match(cmpHtml, /traffic\.mp4/);
  assert.match(cmpHtml, /clip2\.mp4/);

  const resHtml = renderToStaticMarkup(
    React.createElement(VideoTestLabResults, {
      effectiveApiBaseUrl: 'http://127.0.0.1:8000',
      resultsData: {
        job: { run_id: 19, video_name: 'traffic.mp4' },
        detection_stats: {
          total_frames_processed: 377,
          frames_with_detections: 350,
          total_detections: 1200,
          avg_inference_ms: 95,
          avg_tracking_ms: 1.5,
          avg_color_ms: 45,
          avg_processing_fps: 3.8,
          class_counts: { Car: 1200 },
        },
        tracking_stats: { confirmed_tracks: 7, active_tracks_peak: 4, tracks: [] },
        crossing_stats: { total_crossings: 3, a_to_b_count: 1, b_to_a_count: 2, by_line: {}, events: [] },
        color_stats: { valid_color_observations: 90, unknown_color_observations: 10, distribution: [] },
      },
    })
  );
  assert.match(resHtml, /Export Crossings CSV/);
  assert.match(resHtml, /Export Run JSON/);
});
