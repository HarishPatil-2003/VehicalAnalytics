import { useState } from 'react';
import { Check, Moon, RotateCcw, Server, Settings as SettingsIcon, Sun } from 'lucide-react';
import { fetchDatabaseHealth } from '../api/analyticsApi.js';
import { createApiHttpClient } from '../api/httpClient.js';
import { Panel } from '../components/ui/Panel.jsx';
import { ErrorBanner } from '../components/ui/StateNotice.jsx';
import { StatusBadge } from '../components/ui/StatusBadge.jsx';
import ui from '../components/ui/ui.module.css';
import { getEnvApiBaseUrl, usePreferences } from '../context/PreferencesContext.jsx';

export function SettingsPage() {
  const {
    theme,
    pollingIntervalSec,
    pauseWhenHidden,
    timestampMode,
    defaultCameraId,
    apiBaseUrlOverride,
    streamPlaybackUrl,
    effectiveApiBaseUrl,
    setTheme,
    updatePreferences,
    resetPreferences,
  } = usePreferences();

  const [formState, setFormState] = useState({
    pollingIntervalSec,
    pauseWhenHidden,
    timestampMode,
    defaultCameraId,
    apiBaseUrlOverride,
    streamPlaybackUrl,
  });
  const [savedNotice, setSavedNotice] = useState(false);
  const [probeState, setProbeState] = useState({ loading: false, ok: null, detail: null, error: null });

  const handleSave = (e) => {
    e.preventDefault();
    updatePreferences({
      pollingIntervalSec: Number(formState.pollingIntervalSec),
      pauseWhenHidden: Boolean(formState.pauseWhenHidden),
      timestampMode: formState.timestampMode,
      defaultCameraId: formState.defaultCameraId.trim(),
      apiBaseUrlOverride: formState.apiBaseUrlOverride.trim().replace(/\/+$/, ''),
      streamPlaybackUrl: formState.streamPlaybackUrl.trim(),
    });
    setSavedNotice(true);
    setTimeout(() => setSavedNotice(false), 2500);
  };

  const handleReset = () => {
    resetPreferences();
    setFormState({
      pollingIntervalSec: 15,
      pauseWhenHidden: true,
      timestampMode: 'utc',
      defaultCameraId: '',
      apiBaseUrlOverride: '',
      streamPlaybackUrl: '',
    });
    setSavedNotice(true);
    setTimeout(() => setSavedNotice(false), 2500);
  };

  const handleTestConnection = async () => {
    const targetUrl =
      formState.apiBaseUrlOverride.trim().replace(/\/+$/, '') || getEnvApiBaseUrl();
    setProbeState({ loading: true, ok: null, detail: null, error: null });
    try {
      const client = createApiHttpClient(targetUrl);
      const res = await fetchDatabaseHealth(client);
      setProbeState({
        loading: false,
        ok: true,
        detail: `Connected to ${res.data.database_name} (${res.data.latency_ms} ms) via ${targetUrl}`,
        error: null,
      });
    } catch (err) {
      setProbeState({
        loading: false,
        ok: false,
        detail: null,
        error: err,
      });
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.9rem' }}>
      <Panel
        title="Appearance & Theme"
        subtitle="Theme preference persists automatically in localStorage across reloads"
        icon={theme === 'dark' ? Moon : Sun}
      >
        <div style={{ display: 'flex', gap: '0.65rem', flexWrap: 'wrap' }}>
          <button
            type="button"
            className={theme === 'light' ? ui.btnPrimary : ui.btnSecondary}
            onClick={() => setTheme('light')}
          >
            <Sun size={14} />
            <span>Light Indigo (Default)</span>
          </button>
          <button
            type="button"
            className={theme === 'dark' ? ui.btnPrimary : ui.btnSecondary}
            onClick={() => setTheme('dark')}
          >
            <Moon size={14} />
            <span>Dark Carbon</span>
          </button>
        </div>
      </Panel>

      <form onSubmit={handleSave} style={{ display: 'flex', flexDirection: 'column', gap: '0.9rem' }}>
        <Panel
          title="Telemetry Polling & Backend Connection"
          subtitle={`Env default: ${getEnvApiBaseUrl()} · Active: ${effectiveApiBaseUrl}`}
          icon={SettingsIcon}
        >
          <div className={ui.kvGrid}>
            <div className={ui.fieldGroup}>
              <label htmlFor="cfg-poll" className={ui.fieldLabel}>
                Auto-Refresh Interval
              </label>
              <select
                id="cfg-poll"
                className={ui.selectControl}
                value={formState.pollingIntervalSec}
                onChange={(e) =>
                  setFormState((p) => ({ ...p, pollingIntervalSec: Number(e.target.value) }))
                }
              >
                <option value={5}>Every 5 seconds</option>
                <option value={10}>Every 10 seconds</option>
                <option value={15}>Every 15 seconds (Default)</option>
                <option value={30}>Every 30 seconds</option>
                <option value={60}>Every 60 seconds</option>
                <option value={0}>Manual Refresh Only (Off)</option>
              </select>
            </div>

            <div className={ui.fieldGroup}>
              <label htmlFor="cfg-ts" className={ui.fieldLabel}>
                Timestamp Display
              </label>
              <select
                id="cfg-ts"
                className={ui.selectControl}
                value={formState.timestampMode}
                onChange={(e) =>
                  setFormState((p) => ({ ...p, timestampMode: e.target.value }))
                }
              >
                <option value="utc">UTC (Matches PostgreSQL TIMESTAMPTZ)</option>
                <option value="local">Local Browser Timezone</option>
              </select>
            </div>

            <div className={ui.fieldGroup}>
              <label htmlFor="cfg-cam" className={ui.fieldLabel}>
                Default Camera ID Filter
              </label>
              <input
                id="cfg-cam"
                className={ui.inputControl}
                placeholder="Blank = All Cameras (or camera-001)"
                value={formState.defaultCameraId}
                onChange={(e) =>
                  setFormState((p) => ({ ...p, defaultCameraId: e.target.value }))
                }
              />
            </div>

            <div className={ui.fieldGroup}>
              <label htmlFor="cfg-api" className={ui.fieldLabel}>
                Backend API Base URL Override
              </label>
              <input
                id="cfg-api"
                className={ui.inputControl}
                placeholder={getEnvApiBaseUrl()}
                value={formState.apiBaseUrlOverride}
                onChange={(e) =>
                  setFormState((p) => ({ ...p, apiBaseUrlOverride: e.target.value }))
                }
              />
            </div>

            <div className={ui.fieldGroup} style={{ gridColumn: '1 / -1' }}>
              <label htmlFor="cfg-hls" className={ui.fieldLabel}>
                Optional Custom Stream URL (Leave blank to auto-use MediaMTX WebRTC WHEP)
              </label>
              <input
                id="cfg-hls"
                className={ui.inputControl}
                placeholder="Blank = Auto MediaMTX WHEP (http://127.0.0.1:8889/traffic/whep)"
                value={formState.streamPlaybackUrl}
                onChange={(e) =>
                  setFormState((p) => ({ ...p, streamPlaybackUrl: e.target.value }))
                }
              />
            </div>
          </div>

          <label
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '0.5rem',
              marginTop: '0.85rem',
              fontSize: '0.82rem',
              color: 'var(--text-secondary)',
              cursor: 'pointer',
            }}
          >
            <input
              type="checkbox"
              checked={formState.pauseWhenHidden}
              onChange={(e) =>
                setFormState((p) => ({ ...p, pauseWhenHidden: e.target.checked }))
              }
            />
            <span>Pause automatic background polling while browser tab is hidden</span>
          </label>

          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '0.55rem',
              marginTop: '0.95rem',
              flexWrap: 'wrap',
            }}
          >
            <button type="submit" className={ui.btnPrimary}>
              <Check size={14} />
              <span>Save Preferences</span>
            </button>
            <button
              type="button"
              className={ui.btnSecondary}
              onClick={handleTestConnection}
              disabled={probeState.loading}
            >
              <Server size={14} />
              <span>{probeState.loading ? 'Testing...' : 'Test API + DB Connection'}</span>
            </button>
            <button type="button" className={ui.btnSecondary} onClick={handleReset}>
              <RotateCcw size={14} />
              <span>Reset Defaults</span>
            </button>
            {savedNotice ? <StatusBadge variant="success">Preferences Saved</StatusBadge> : null}
          </div>
        </Panel>
      </form>

      {probeState.ok ? (
        <div
          className={ui.banner}
          style={{
            backgroundColor: 'var(--status-success-soft)',
            borderColor: 'rgba(182, 243, 107, 0.35)',
          }}
        >
          <span>{probeState.detail}</span>
        </div>
      ) : null}
      {probeState.error ? <ErrorBanner error={probeState.error} /> : null}
    </div>
  );
}
