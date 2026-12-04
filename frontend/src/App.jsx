import { lazy, Suspense, useCallback, useState } from 'react';
import { Navigate, Route, Routes } from 'react-router-dom';
import { fetchAppHealth, fetchDatabaseHealth } from './api/analyticsApi.js';
import { AppShell } from './components/Layout/AppShell.jsx';
import { Panel } from './components/ui/Panel.jsx';
import { LoadingSkeleton } from './components/ui/StateNotice.jsx';
import { usePollingResource } from './hooks/usePollingResource.js';

const OverviewPage = lazy(() =>
  import('./pages/OverviewPage.jsx').then((m) => ({ default: m.OverviewPage }))
);
const LiveMonitoringPage = lazy(() =>
  import('./pages/LiveMonitoringPage.jsx').then((m) => ({ default: m.LiveMonitoringPage }))
);
const VideoTestLabPage = lazy(() =>
  import('./pages/VideoTestLabPage.jsx').then((m) => ({ default: m.VideoTestLabPage }))
);
const VehicleAnalyticsPage = lazy(() =>
  import('./pages/VehicleAnalyticsPage.jsx').then((m) => ({ default: m.VehicleAnalyticsPage }))
);
const CrossingEventsPage = lazy(() =>
  import('./pages/CrossingEventsPage.jsx').then((m) => ({ default: m.CrossingEventsPage }))
);
const HistoricalAnalyticsPage = lazy(() =>
  import('./pages/HistoricalAnalyticsPage.jsx').then((m) => ({
    default: m.HistoricalAnalyticsPage,
  }))
);
const PipelineRunsPage = lazy(() =>
  import('./pages/PipelineRunsPage.jsx').then((m) => ({ default: m.PipelineRunsPage }))
);
const SystemHealthPage = lazy(() =>
  import('./pages/SystemHealthPage.jsx').then((m) => ({ default: m.SystemHealthPage }))
);
const SettingsPage = lazy(() =>
  import('./pages/SettingsPage.jsx').then((m) => ({ default: m.SettingsPage }))
);

function RouteLoadingFallback() {
  return (
    <Panel title="Loading View" subtitle="Preparing dashboard telemetry module...">
      <LoadingSkeleton rows={6} height={24} />
    </Panel>
  );
}

export function DashboardRoutes({ globalTick = 0 }) {
  return (
    <Suspense fallback={<RouteLoadingFallback />}>
      <Routes>
        <Route path="/" element={<OverviewPage globalTick={globalTick} />} />
        <Route path="/live" element={<LiveMonitoringPage globalTick={globalTick} />} />
        <Route path="/test-lab" element={<VideoTestLabPage globalTick={globalTick} />} />
        <Route path="/analytics" element={<VehicleAnalyticsPage globalTick={globalTick} />} />
        <Route path="/events" element={<CrossingEventsPage globalTick={globalTick} />} />
        <Route path="/history" element={<HistoricalAnalyticsPage globalTick={globalTick} />} />
        <Route path="/runs" element={<PipelineRunsPage globalTick={globalTick} />} />
        <Route path="/health" element={<SystemHealthPage globalTick={globalTick} />} />
        <Route path="/settings" element={<SettingsPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </Suspense>
  );
}

function App() {
  const [globalTick, setGlobalTick] = useState(0);

  const healthStatus = usePollingResource(async (client, signal) => {
    const [appRes, dbRes] = await Promise.all([
      fetchAppHealth(client, signal).catch(() => null),
      fetchDatabaseHealth(client, signal)
        .then((res) => res.data)
        .catch(() => ({ connected: false })),
    ]);
    return {
      appData: appRes?.data || null,
      dbData: dbRes,
    };
  }, []);

  const handleGlobalRefresh = useCallback(() => {
    healthStatus.refresh();
    setGlobalTick((t) => t + 1);
  }, [healthStatus]);

  return (
    <AppShell
      globalHealth={{
        appData: healthStatus.data?.appData || null,
        dbData: healthStatus.data?.dbData || null,
        isRefreshing: healthStatus.isRefreshing,
        isPollingPaused: healthStatus.isPollingPaused,
        lastUpdatedAt: healthStatus.lastUpdatedAt,
      }}
      onGlobalRefresh={handleGlobalRefresh}
    >
      <DashboardRoutes globalTick={globalTick} />
    </AppShell>
  );
}

export default App;
