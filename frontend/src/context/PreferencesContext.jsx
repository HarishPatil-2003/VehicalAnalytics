import { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react';

export const STORAGE_KEYS = {
  theme: 'va_theme',
  pollingSec: 'va_polling_sec',
  pauseWhenHidden: 'va_pause_hidden',
  timestampMode: 'va_timestamp_mode',
  defaultCameraId: 'va_camera_id',
  apiBaseUrl: 'va_api_base_url',
  streamPlaybackUrl: 'va_stream_playback_url',
  sidebarCollapsed: 'va_sidebar_collapsed',
};

export function getEnvApiBaseUrl() {
  const raw =
    typeof import.meta !== 'undefined' && import.meta.env
      ? import.meta.env.VITE_API_BASE_URL
      : undefined;
  const trimmed = String(raw ?? '').trim().replace(/\/+$/, '');
  return trimmed || 'http://127.0.0.1:8000';
}

export const DEFAULT_PREFERENCES = {
  theme: 'light',
  pollingIntervalSec: 15,
  pauseWhenHidden: true,
  timestampMode: 'utc',
  defaultCameraId: '',
  apiBaseUrlOverride: '',
  streamPlaybackUrl: '',
  sidebarCollapsed: false,
};

function readStorage(key, fallback) {
  try {
    if (typeof window === 'undefined' || !window.localStorage) return fallback;
    const raw = window.localStorage.getItem(key);
    return raw === null ? fallback : raw;
  } catch {
    return fallback;
  }
}

function writeStorage(key, value) {
  try {
    if (typeof window === 'undefined' || !window.localStorage) return;
    if (value === '' || value === null || value === undefined) {
      window.localStorage.removeItem(key);
    } else {
      window.localStorage.setItem(key, String(value));
    }
  } catch {
    // Ignore storage quota or sandbox errors cleanly
  }
}

export function loadInitialPreferences() {
  const rawTheme = readStorage(STORAGE_KEYS.theme, DEFAULT_PREFERENCES.theme);
  const theme = rawTheme === 'dark' || rawTheme === 'light' ? rawTheme : 'light';

  const rawPoll = Number(
    readStorage(STORAGE_KEYS.pollingSec, String(DEFAULT_PREFERENCES.pollingIntervalSec))
  );
  const pollingIntervalSec =
    Number.isFinite(rawPoll) && rawPoll >= 0 ? rawPoll : DEFAULT_PREFERENCES.pollingIntervalSec;

  const rawPause = readStorage(STORAGE_KEYS.pauseWhenHidden, 'true');
  const pauseWhenHidden = rawPause !== 'false';

  const rawTs = readStorage(STORAGE_KEYS.timestampMode, DEFAULT_PREFERENCES.timestampMode);
  const timestampMode = rawTs === 'local' ? 'local' : 'utc';

  const rawCollapsed = readStorage(STORAGE_KEYS.sidebarCollapsed, 'false');
  const sidebarCollapsed = rawCollapsed === 'true';

  return {
    theme,
    pollingIntervalSec,
    pauseWhenHidden,
    timestampMode,
    defaultCameraId: readStorage(STORAGE_KEYS.defaultCameraId, ''),
    apiBaseUrlOverride: readStorage(STORAGE_KEYS.apiBaseUrl, ''),
    streamPlaybackUrl: readStorage(STORAGE_KEYS.streamPlaybackUrl, ''),
    sidebarCollapsed,
  };
}

export function applyDocumentTheme(theme) {
  if (typeof document === 'undefined') return;
  const resolved = theme === 'light' ? 'light' : 'dark';
  document.documentElement.dataset.theme = resolved;
  document.documentElement.style.colorScheme = resolved;
}

const PreferencesContext = createContext(null);

export function PreferencesProvider({ children, initialOverrides }) {
  const [prefs, setPrefs] = useState(() => ({
    ...loadInitialPreferences(),
    ...(initialOverrides || {}),
  }));

  useEffect(() => {
    applyDocumentTheme(prefs.theme);
  }, [prefs.theme]);

  const setTheme = useCallback((nextTheme) => {
    const resolved = nextTheme === 'light' ? 'light' : 'dark';
    writeStorage(STORAGE_KEYS.theme, resolved);
    applyDocumentTheme(resolved);
    setPrefs((prev) => ({ ...prev, theme: resolved }));
  }, []);

  const toggleTheme = useCallback(() => {
    setPrefs((prev) => {
      const resolved = prev.theme === 'dark' ? 'light' : 'dark';
      writeStorage(STORAGE_KEYS.theme, resolved);
      applyDocumentTheme(resolved);
      return { ...prev, theme: resolved };
    });
  }, []);

  const toggleSidebar = useCallback(() => {
    setPrefs((prev) => {
      const nextCollapsed = !prev.sidebarCollapsed;
      writeStorage(STORAGE_KEYS.sidebarCollapsed, nextCollapsed ? 'true' : 'false');
      return { ...prev, sidebarCollapsed: nextCollapsed };
    });
  }, []);

  const updatePreferences = useCallback((partial) => {
    setPrefs((prev) => {
      const next = { ...prev, ...partial };
      writeStorage(STORAGE_KEYS.theme, next.theme);
      writeStorage(STORAGE_KEYS.pollingSec, next.pollingIntervalSec);
      writeStorage(STORAGE_KEYS.pauseWhenHidden, next.pauseWhenHidden);
      writeStorage(STORAGE_KEYS.timestampMode, next.timestampMode);
      writeStorage(STORAGE_KEYS.defaultCameraId, next.defaultCameraId);
      writeStorage(STORAGE_KEYS.apiBaseUrl, next.apiBaseUrlOverride);
      writeStorage(STORAGE_KEYS.streamPlaybackUrl, next.streamPlaybackUrl);
      writeStorage(STORAGE_KEYS.sidebarCollapsed, next.sidebarCollapsed ? 'true' : 'false');
      applyDocumentTheme(next.theme);
      return next;
    });
  }, []);

  const resetPreferences = useCallback(() => {
    Object.values(STORAGE_KEYS).forEach((k) => writeStorage(k, ''));
    writeStorage(STORAGE_KEYS.theme, DEFAULT_PREFERENCES.theme);
    applyDocumentTheme(DEFAULT_PREFERENCES.theme);
    setPrefs({ ...DEFAULT_PREFERENCES });
  }, []);

  const effectiveApiBaseUrl = useMemo(() => {
    const override = String(prefs.apiBaseUrlOverride || '').trim().replace(/\/+$/, '');
    return override || getEnvApiBaseUrl();
  }, [prefs.apiBaseUrlOverride]);

  const value = useMemo(
    () => ({
      ...prefs,
      effectiveApiBaseUrl,
      setTheme,
      toggleTheme,
      toggleSidebar,
      updatePreferences,
      resetPreferences,
    }),
    [prefs, effectiveApiBaseUrl, setTheme, toggleTheme, toggleSidebar, updatePreferences, resetPreferences]
  );

  return <PreferencesContext.Provider value={value}>{children}</PreferencesContext.Provider>;
}

export function usePreferences() {
  const ctx = useContext(PreferencesContext);
  if (!ctx) {
    return {
      ...DEFAULT_PREFERENCES,
      effectiveApiBaseUrl: getEnvApiBaseUrl(),
      setTheme: () => {},
      toggleTheme: () => {},
      toggleSidebar: () => {},
      updatePreferences: () => {},
      resetPreferences: () => {},
    };
  }
  return ctx;
}
