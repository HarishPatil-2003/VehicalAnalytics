import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { createApiHttpClient } from '../api/httpClient.js';
import { usePreferences } from '../context/PreferencesContext.jsx';

export function shouldSkipAutoPoll({ enabled, intervalSec, pauseWhenHidden, isTabVisible, inFlight }) {
  if (!enabled || intervalSec <= 0) return true;
  if (pauseWhenHidden && !isTabVisible) return true;
  if (inFlight) return true;
  return false;
}

export function transitionPollSuccess(payload, serverTimestamp) {
  return {
    data: payload,
    serverTimestamp,
    loading: false,
    isRefreshing: false,
    error: null,
    isStale: false,
    lastUpdatedAt: new Date().toISOString(),
  };
}

export function transitionPollFailure(prev, err) {
  return {
    ...prev,
    loading: false,
    isRefreshing: false,
    error: err,
    isStale: prev.data !== null,
  };
}

export function useApiClient() {
  const { effectiveApiBaseUrl } = usePreferences();
  return useMemo(() => createApiHttpClient(effectiveApiBaseUrl), [effectiveApiBaseUrl]);
}

/**
 * Controlled polling hook preventing overlapping requests, preserving stale data on transient
 * refresh errors, and pausing/resuming cleanly when document visibility changes.
 */
export function usePollingResource(fetcher, deps = [], options = {}) {
  const {
    enabled = true,
    intervalSec: overrideIntervalSec,
    pauseWhenHidden: overridePauseWhenHidden,
  } = options;

  const client = useApiClient();
  const { pollingIntervalSec, pauseWhenHidden } = usePreferences();
  const effectiveInterval =
    overrideIntervalSec !== undefined ? overrideIntervalSec : pollingIntervalSec;
  const effectivePauseHidden =
    overridePauseWhenHidden !== undefined ? overridePauseWhenHidden : pauseWhenHidden;

  const [state, setState] = useState({
    data: null,
    serverTimestamp: null,
    loading: true,
    isRefreshing: false,
    error: null,
    isStale: false,
    lastUpdatedAt: null,
  });
  const [isTabVisible, setIsTabVisible] = useState(() =>
    typeof document === 'undefined' ? true : !document.hidden
  );

  const inFlightRef = useRef(false);
  const abortRef = useRef(null);
  const timerRef = useRef(null);
  const fetcherRef = useRef(fetcher);
  fetcherRef.current = fetcher;

  const clearScheduledTimer = useCallback(() => {
    if (timerRef.current !== null) {
      clearTimeout(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  const executeFetch = useCallback(
    async ({ manual = false } = {}) => {
      if (!enabled) return;
      if (inFlightRef.current) {
        if (!manual) return;
        abortRef.current?.abort();
      }

      const controller = new AbortController();
      abortRef.current = controller;
      inFlightRef.current = true;

      setState((prev) => ({
        ...prev,
        loading: prev.data === null && prev.error === null,
        isRefreshing: true,
      }));

      try {
        const result = await fetcherRef.current(client, controller.signal);
        if (controller.signal.aborted) return;

        const payload =
          result && typeof result === 'object' && 'data' in result ? result.data : result;
        const srvTs =
          result && typeof result === 'object' && 'serverTimestamp' in result
            ? result.serverTimestamp
            : null;

        setState(transitionPollSuccess(payload, srvTs));
      } catch (err) {
        if (controller.signal.aborted || err?.code === 'REQUEST_CANCELED') {
          return;
        }
        setState((prev) => transitionPollFailure(prev, err));
      } finally {
        if (abortRef.current === controller) {
          inFlightRef.current = false;
        }
      }
    },
    [client, enabled]
  );

  useEffect(() => {
    if (typeof document === 'undefined') return undefined;
    const handleVisibility = () => {
      setIsTabVisible(!document.hidden);
    };
    document.addEventListener('visibilitychange', handleVisibility);
    return () => document.removeEventListener('visibilitychange', handleVisibility);
  }, []);

  // Re-fetch when dependencies or API client base URL change
  useEffect(() => {
    if (!enabled) return undefined;
    clearScheduledTimer();
    executeFetch({ manual: true });
    return () => {
      clearScheduledTimer();
      abortRef.current?.abort();
      inFlightRef.current = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [enabled, client, executeFetch, ...deps]);

  // Single sequential polling loop (reschedules only after current timer fires & finishes)
  useEffect(() => {
    clearScheduledTimer();
    if (
      shouldSkipAutoPoll({
        enabled,
        intervalSec: effectiveInterval,
        pauseWhenHidden: effectivePauseHidden,
        isTabVisible,
        inFlight: false,
      })
    ) {
      return undefined;
    }

    let cancelled = false;
    const scheduleNext = () => {
      if (cancelled) return;
      timerRef.current = setTimeout(async () => {
        if (cancelled) return;
        if (!inFlightRef.current) {
          await executeFetch({ manual: false });
        }
        scheduleNext();
      }, effectiveInterval * 1000);
    };

    scheduleNext();
    return () => {
      cancelled = true;
      clearScheduledTimer();
    };
  }, [
    enabled,
    effectiveInterval,
    effectivePauseHidden,
    isTabVisible,
    executeFetch,
    clearScheduledTimer,
  ]);

  const manualRefresh = useCallback(() => executeFetch({ manual: true }), [executeFetch]);

  return {
    ...state,
    isTabVisible,
    isPollingPaused: effectivePauseHidden && !isTabVisible,
    pollingIntervalSec: effectiveInterval,
    refresh: manualRefresh,
  };
}
