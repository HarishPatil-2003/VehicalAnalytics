import { useState } from 'react';
import { NavLink, useLocation } from 'react-router-dom';
import {
  Activity,
  CalendarRange,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Film,
  HeartPulse,
  LayoutDashboard,
  ListFilter,
  Menu,
  Moon,
  PieChart,
  Radio,
  RefreshCw,
  Settings,
  Sun,
  X,
} from 'lucide-react';
import { usePreferences } from '../../context/PreferencesContext.jsx';
import { formatTimestamp } from '../../utils/formatters.js';
import styles from '../../styles/layout.module.css';

export const NAV_ITEMS = [
  { to: '/', label: 'Overview', group: 'Analytics', icon: LayoutDashboard, subtitle: 'Real-time traffic command view' },
  { to: '/live', label: 'Live Monitoring', group: 'Monitoring', icon: Radio, subtitle: 'MediaMTX WebRTC feed & live detections' },
  { to: '/test-lab', label: 'Video Test Lab', group: 'Monitoring', icon: Film, subtitle: 'Multi-video upload, preview, benchmark & GT accuracy' },
  { to: '/analytics', label: 'Vehicle Analytics', group: 'Analytics', icon: PieChart, subtitle: 'Class, color & directional distribution' },
  { to: '/events', label: 'Crossing Events', group: 'Analytics', icon: ListFilter, subtitle: 'Searchable event ledger & UUID audit' },
  { to: '/history', label: 'Historical Analytics', group: 'Analytics', icon: CalendarRange, subtitle: 'Time-bucketed UTC traffic trends' },
  { to: '/runs', label: 'Pipeline Runs', group: 'Operations', icon: Cpu, subtitle: 'Execution sessions & model provenance' },
  { to: '/health', label: 'System Health', group: 'Operations', icon: HeartPulse, subtitle: 'FastAPI, PostgreSQL pool, MediaMTX & OpenVINO' },
  { to: '/settings', label: 'Settings', group: 'Configuration', icon: Settings, subtitle: 'Theme, polling & API preferences' },
];

export function AppShell({ children, globalHealth, onGlobalRefresh }) {
  const [mobileOpen, setMobileOpen] = useState(false);
  const location = useLocation();
  const {
    theme,
    toggleTheme,
    sidebarCollapsed,
    toggleSidebar,
    pollingIntervalSec,
    timestampMode,
  } = usePreferences();

  const currentNav =
    NAV_ITEMS.find((item) =>
      item.to === '/' ? location.pathname === '/' : location.pathname.startsWith(item.to)
    ) || NAV_ITEMS[0];

  const dbConnected = Boolean(globalHealth?.dbData?.connected);
  const apiConnected = Boolean(globalHealth?.appData?.status === 'ok');
  const dbLatency = globalHealth?.dbData?.latency_ms;
  const lastSync = globalHealth?.lastUpdatedAt;
  const isRefreshing = Boolean(globalHealth?.isRefreshing);
  const isPaused = Boolean(globalHealth?.isPollingPaused);

  const syncLabel = isPaused
    ? 'Paused'
    : pollingIntervalSec > 0
      ? `Refresh (${pollingIntervalSec}s)`
      : 'Refresh';

  return (
    <div className={styles.shell}>
      {mobileOpen ? (
        <div
          className={styles.backdrop}
          onClick={() => setMobileOpen(false)}
          aria-hidden="true"
        />
      ) : null}

      <aside
        className={`${styles.sidebar} ${sidebarCollapsed ? styles.sidebarCollapsed : ''} ${
          mobileOpen ? styles.sidebarOpen : ''
        }`}
        aria-label="Primary navigation"
      >
        <div className={styles.brandHeader}>
          <div className={styles.brandIdentity}>
            <span className={styles.brandMark} aria-hidden="true">
              <Activity size={17} />
            </span>
            {!sidebarCollapsed ? (
              <div className={styles.brandTextWrap}>
                <div className={styles.brandTitle}>Vehicle Intel</div>
                <div className={styles.brandSub}>Traffic Analytics</div>
              </div>
            ) : null}
          </div>

          <div className={styles.sidebarActionSlot}>
            <button
              type="button"
              className={`${styles.collapseBtn} ${styles.collapseBtnDesktop}`}
              onClick={toggleSidebar}
              aria-label={sidebarCollapsed ? 'Expand sidebar navigation' : 'Collapse sidebar navigation'}
              title={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            >
              {sidebarCollapsed ? <ChevronRight size={14} /> : <ChevronLeft size={14} />}
            </button>

            <button
              type="button"
              className={`${styles.collapseBtn} ${styles.closeMobileBtn}`}
              onClick={() => setMobileOpen(false)}
              aria-label="Close navigation menu"
            >
              <X size={15} />
            </button>
          </div>
        </div>

        <nav className={styles.navSection}>
          {!sidebarCollapsed ? (
            <div className={styles.navGroupLabel}>Monitoring & Analytics</div>
          ) : null}
          {NAV_ITEMS.slice(0, 6).map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.to === '/'}
                title={sidebarCollapsed ? item.label : undefined}
                onClick={() => setMobileOpen(false)}
                className={({ isActive }) =>
                  `${styles.navLink} ${isActive ? styles.navLinkActive : ''}`
                }
              >
                <Icon size={17} strokeWidth={1.9} aria-hidden="true" />
                {!sidebarCollapsed ? <span>{item.label}</span> : null}
              </NavLink>
            );
          })}

          {sidebarCollapsed ? (
            <div className={styles.navDivider} role="separator" />
          ) : (
            <div className={styles.navGroupLabel} style={{ marginTop: '0.45rem' }}>
              Operations
            </div>
          )}

          {NAV_ITEMS.slice(6).map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.to}
                to={item.to}
                title={sidebarCollapsed ? item.label : undefined}
                onClick={() => setMobileOpen(false)}
                className={({ isActive }) =>
                  `${styles.navLink} ${isActive ? styles.navLinkActive : ''}`
                }
              >
                <Icon size={17} strokeWidth={1.9} aria-hidden="true" />
                {!sidebarCollapsed ? <span>{item.label}</span> : null}
              </NavLink>
            );
          })}
        </nav>

        <div className={styles.sidebarFooter}>
          {sidebarCollapsed ? (
            <span title={`OpenVINO ${globalHealth?.appData?.openvino_device || 'CPU'}`}>
              {globalHealth?.appData?.openvino_device || 'CPU'}
            </span>
          ) : (
            <>
              <span>OpenVINO {globalHealth?.appData?.openvino_device || 'CPU'}</span>
              <span>v{globalHealth?.appData?.version || '0.7.0'}</span>
            </>
          )}
        </div>
      </aside>

      <div className={styles.workspace}>
        <header className={styles.topbar}>
          <div className={styles.topbarLeft}>
            <button
              type="button"
              className={styles.mobileMenuBtn}
              onClick={() => setMobileOpen(true)}
              aria-label="Open navigation menu"
            >
              <Menu size={17} />
            </button>
            <div className={styles.pageTitleGroup}>
              <span className={styles.pageBreadcrumb}>
                Dashboard / {currentNav.group}
              </span>
              <h1 className={styles.pageHeading} title={currentNav.subtitle}>
                {currentNav.label}
              </h1>
            </div>
          </div>

          <div className={styles.topbarRight}>
            <span className={styles.statusCapsule} title="FastAPI service status">
              <span
                className={`${styles.dot} ${
                  apiConnected ? `${styles.dotOk} ${styles.dotPulse}` : styles.dotErr
                }`}
              />
              <span>{apiConnected ? 'API Online' : 'API Offline'}</span>
            </span>

            <span className={styles.statusCapsule} title="PostgreSQL 19.0 database status">
              <span className={`${styles.dot} ${dbConnected ? styles.dotOk : styles.dotErr}`} />
              <span>
                {dbConnected
                  ? `PG 19.0 · ${dbLatency !== null && dbLatency !== undefined ? `${dbLatency} ms` : 'OK'}`
                  : 'DB Unavailable'}
              </span>
            </span>

            <button
              type="button"
              className={`${styles.neuControlBtn} ${isRefreshing ? styles.iconBtnSpin : ''}`}
              onClick={onGlobalRefresh}
              aria-label="Refresh telemetry now"
              title={
                lastSync
                  ? `Last sync: ${formatTimestamp(lastSync, timestampMode)} (${
                      isPaused ? 'Paused when hidden' : `Auto ${pollingIntervalSec}s`
                    })`
                  : 'Force refresh now'
              }
            >
              <RefreshCw size={13} />
              <span>{syncLabel}</span>
            </button>

            <button
              type="button"
              className={styles.neuControlBtn}
              onClick={toggleTheme}
              aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
              title={`Theme: ${theme === 'dark' ? 'Dark Carbon' : 'Light Indigo'}`}
            >
              {theme === 'dark' ? <Sun size={13} /> : <Moon size={13} />}
              <span>{theme === 'dark' ? 'Light' : 'Dark'}</span>
            </button>
          </div>
        </header>

        <main className={`${styles.mainContent} pageFadeIn`}>{children}</main>
      </div>
    </div>
  );
}
