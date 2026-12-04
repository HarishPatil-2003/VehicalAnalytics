import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Loader2,
  Maximize2,
  Minimize2,
  Radio,
  RefreshCw,
  VideoOff,
  Volume2,
  VolumeX,
} from 'lucide-react';
import uiStyles from '../ui/ui.module.css';
import { StatusBadge } from '../ui/StatusBadge.jsx';
import styles from './telemetry.module.css';

const MAX_AUTO_RETRIES = 3;

function isCustomWhepUrl(url) {
  const clean = String(url || '').trim().toLowerCase();
  return clean.includes('/whep');
}

function waitForIceGathering(pc, timeoutMs = 450) {
  if (pc.iceGatheringState === 'complete') return Promise.resolve();
  return new Promise((resolve) => {
    const timer = setTimeout(() => {
      pc.removeEventListener('icegatheringstatechange', onChange);
      resolve();
    }, timeoutMs);
    function onChange() {
      if (pc.iceGatheringState === 'complete') {
        clearTimeout(timer);
        pc.removeEventListener('icegatheringstatechange', onChange);
        resolve();
      }
    }
    pc.addEventListener('icegatheringstatechange', onChange);
  });
}

export function resolvePlayerSource({ streamHealth, customPlaybackUrl }) {
  const custom = String(customPlaybackUrl || '').trim();
  const bp = streamHealth?.browser_playback;

  if (custom) {
    if (isCustomWhepUrl(custom)) {
      return {
        mode: 'whep',
        url: custom,
        readyToConnect: true,
        waitReason: null,
      };
    }
    return {
      mode: 'direct',
      url: custom,
      readyToConnect: true,
      waitReason: null,
    };
  }

  if (!streamHealth) {
    return {
      mode: 'whep',
      url: null,
      readyToConnect: false,
      waitReason: 'Checking MediaMTX stream health...',
    };
  }

  if (bp?.available && bp?.whep_url) {
    return {
      mode: 'whep',
      url: bp.whep_url,
      readyToConnect: true,
      waitReason: null,
    };
  }

  return {
    mode: 'whep',
    url: bp?.whep_url || null,
    readyToConnect: false,
    waitReason:
      bp?.reason ||
      (streamHealth?.mediamtx?.reachable === false
        ? 'MediaMTX streaming server is currently unreachable.'
        : 'Waiting for active RTSP publisher on MediaMTX.'),
  };
}

/**
 * Browser-native MediaMTX WebRTC (WHEP) video player with real SDP signaling,
 * live frame/currentTime/RTT telemetry, mute/fullscreen controls, and clean teardown.
 */
export function WebRtcStreamPlayer({
  streamHealth,
  customPlaybackUrl = '',
  cameraLabel = 'camera-001',
  onRefreshHealth,
  onPlaybackChange,
}) {
  const stageRef = useRef(null);
  const videoRef = useRef(null);
  const remoteStreamRef = useRef(null);
  const pcRef = useRef(null);
  const sessionUrlRef = useRef(null);
  const retryAttemptRef = useRef(0);
  const prevFramesRef = useRef({ count: 0, ts: 0 });

  const [reconnectNonce, setReconnectNonce] = useState(0);
  const [muted, setMuted] = useState(true);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [connState, setConnState] = useState({
    phase: 'idle', // 'idle' | 'connecting' | 'reconnecting' | 'connected' | 'unavailable' | 'error'
    detail: '',
  });
  const [mediaStats, setMediaStats] = useState({
    width: 0,
    height: 0,
    fps: null,
    rttMs: null,
    codec: null,
    framesDecoded: 0,
    currentTime: 0,
    readyState: 0,
    iceState: 'new',
  });

  const hasStreamHealth = Boolean(streamHealth);
  const bpAvailable = Boolean(streamHealth?.browser_playback?.available);
  const bpWhepUrl = streamHealth?.browser_playback?.whep_url || null;
  const bpReason = streamHealth?.browser_playback?.reason || null;
  const mediamtxReachable = streamHealth?.mediamtx?.reachable;

  const source = useMemo(
    () =>
      resolvePlayerSource({
        streamHealth: hasStreamHealth
          ? {
              browser_playback: {
                available: bpAvailable,
                whep_url: bpWhepUrl,
                reason: bpReason,
              },
              mediamtx: { reachable: mediamtxReachable },
            }
          : null,
        customPlaybackUrl,
      }),
    [hasStreamHealth, bpAvailable, bpWhepUrl, bpReason, mediamtxReachable, customPlaybackUrl]
  );

  const teardownSession = useCallback(() => {
    if (sessionUrlRef.current && typeof fetch === 'function') {
      const target = sessionUrlRef.current;
      sessionUrlRef.current = null;
      fetch(target, { method: 'DELETE' }).catch(() => {});
    }
    if (pcRef.current) {
      try {
        pcRef.current.ontrack = null;
        pcRef.current.onconnectionstatechange = null;
        pcRef.current.oniceconnectionstatechange = null;
        pcRef.current.close();
      } catch {
        // Ignore close cleanup error
      }
      pcRef.current = null;
    }
    if (videoRef.current) {
      try {
        const currentStream = videoRef.current.srcObject;
        if (currentStream && typeof currentStream.getTracks === 'function') {
          currentStream.getTracks().forEach((track) => track.stop());
        }
        videoRef.current.srcObject = null;
      } catch {
        // Ignore media element cleanup error
      }
    }
    remoteStreamRef.current = null;
    prevFramesRef.current = { count: 0, ts: 0 };
  }, []);

  useEffect(() => {
    if (typeof document === 'undefined') return undefined;
    const onFsChange = () => {
      setIsFullscreen(Boolean(document.fullscreenElement));
    };
    document.addEventListener('fullscreenchange', onFsChange);
    return () => document.removeEventListener('fullscreenchange', onFsChange);
  }, []);

  // Reset retry budget whenever stream availability toggles or source URL changes cleanly.
  useEffect(() => {
    retryAttemptRef.current = 0;
  }, [source.readyToConnect, source.url, source.mode]);

  useEffect(() => {
    if (onPlaybackChange) {
      onPlaybackChange({
        phase: connState.phase,
        detail: connState.detail,
        width: mediaStats.width,
        height: mediaStats.height,
        fps: mediaStats.fps,
        rttMs: mediaStats.rttMs,
        currentTime: mediaStats.currentTime,
        readyState: mediaStats.readyState,
        iceState: mediaStats.iceState,
      });
    }
  }, [
    onPlaybackChange,
    connState.phase,
    connState.detail,
    mediaStats.width,
    mediaStats.height,
    mediaStats.fps,
    mediaStats.rttMs,
    mediaStats.currentTime,
    mediaStats.readyState,
    mediaStats.iceState,
  ]);

  useEffect(() => {
    if (source.mode === 'direct') {
      teardownSession();
      setConnState({ phase: 'connected', detail: 'Custom stream URL configured' });
      return undefined;
    }

    if (!source.readyToConnect || !source.url) {
      teardownSession();
      retryAttemptRef.current = 0;
      setMediaStats({
        width: 0,
        height: 0,
        fps: null,
        rttMs: null,
        codec: null,
        framesDecoded: 0,
        currentTime: 0,
        readyState: 0,
        iceState: 'closed',
      });
      setConnState({
        phase: hasStreamHealth ? 'unavailable' : 'idle',
        detail: source.waitReason || 'Stream unavailable',
      });
      return undefined;
    }

    if (typeof window === 'undefined' || typeof window.RTCPeerConnection === 'undefined') {
      setConnState({
        phase: 'error',
        detail: 'WebRTC RTCPeerConnection is not supported in this browser runtime.',
      });
      return undefined;
    }

    let cancelled = false;
    let statsTimer = null;
    let retryTimer = null;
    const abortCtrl = new AbortController();

    function scheduleRetry(reasonText) {
      if (cancelled) return;
      if (retryAttemptRef.current < MAX_AUTO_RETRIES) {
        retryAttemptRef.current += 1;
        setConnState({
          phase: 'reconnecting',
          detail: `${reasonText} — retry ${retryAttemptRef.current}/${MAX_AUTO_RETRIES}...`,
        });
        retryTimer = window.setTimeout(() => {
          if (!cancelled) {
            setReconnectNonce((n) => n + 1);
          }
        }, 1600);
      } else {
        setConnState({
          phase: 'error',
          detail: `${reasonText}. Verify MediaMTX WebRTC ports (8889 / 8189).`,
        });
      }
    }

    async function connectWhep() {
      teardownSession();
      const attempt = retryAttemptRef.current;
      setConnState({
        phase: attempt > 0 ? 'reconnecting' : 'connecting',
        detail:
          attempt > 0
            ? `Reconnecting WebRTC session (${attempt}/${MAX_AUTO_RETRIES})...`
            : 'Negotiating MediaMTX WebRTC WHEP session...',
      });

      const pc = new window.RTCPeerConnection({ iceServers: [] });
      pcRef.current = pc;

      try {
        pc.addTransceiver('video', { direction: 'recvonly' });
        pc.addTransceiver('audio', { direction: 'recvonly' });

        pc.ontrack = (event) => {
          if (cancelled || pc.signalingState === 'closed') return;
          const [remoteStream] = event.streams || [];
          if (remoteStream) {
            remoteStreamRef.current = remoteStream;
            if (videoRef.current) {
              videoRef.current.srcObject = remoteStream;
              const playPromise = videoRef.current.play?.();
              if (playPromise && typeof playPromise.catch === 'function') {
                playPromise.catch(() => {});
              }
            }
          }
        };

        pc.oniceconnectionstatechange = () => {
          if (cancelled) return;
          setMediaStats((prev) => ({ ...prev, iceState: pc.iceConnectionState || prev.iceState }));
        };

        pc.onconnectionstatechange = () => {
          if (cancelled || pc.signalingState === 'closed') return;
          const state = pc.connectionState;
          if (state === 'connected') {
            retryAttemptRef.current = 0;
            setConnState({ phase: 'connected', detail: 'Live WebRTC stream connected' });
          } else if (state === 'failed' || state === 'disconnected') {
            scheduleRetry(`WebRTC connection ${state}`);
          }
        };

        const offer = await pc.createOffer();
        if (cancelled || pc.signalingState === 'closed') return;
        await pc.setLocalDescription(offer);
        if (cancelled || pc.signalingState === 'closed') return;
        await waitForIceGathering(pc, 450);
        if (cancelled || pc.signalingState === 'closed') return;

        const resp = await fetch(source.url, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/sdp',
            Accept: 'application/sdp',
          },
          body: pc.localDescription?.sdp || offer.sdp,
          signal: abortCtrl.signal,
        });

        if (!resp.ok) {
          throw new Error(`MediaMTX WHEP returned HTTP ${resp.status}`);
        }

        const locationHeader = resp.headers.get('location');
        if (locationHeader) {
          sessionUrlRef.current = new URL(locationHeader, source.url).toString();
        }

        const answerSdp = await resp.text();
        if (cancelled || pc.signalingState === 'closed') return;
        await pc.setRemoteDescription({ type: 'answer', sdp: answerSdp });
        if (cancelled || pc.signalingState === 'closed') return;

        statsTimer = window.setInterval(async () => {
          if (cancelled || !pcRef.current || pcRef.current.signalingState === 'closed') return;
          try {
            const report = await pcRef.current.getStats();
            let framesDecoded = 0;
            let codec = null;
            let rttMs = null;

            report.forEach((stat) => {
              if (stat.type === 'inbound-rtp' && stat.kind === 'video') {
                framesDecoded = Number(stat.framesDecoded || 0);
                if (stat.codecId && report.get(stat.codecId)) {
                  codec = report.get(stat.codecId).mimeType || null;
                }
              }
              if (
                stat.type === 'candidate-pair' &&
                stat.state === 'succeeded' &&
                stat.currentRoundTripTime !== undefined
              ) {
                rttMs = Number((Number(stat.currentRoundTripTime) * 1000).toFixed(1));
              }
            });

            const now = Date.now();
            const prev = prevFramesRef.current;
            let computedFps = null;
            if (prev.ts > 0 && now > prev.ts && framesDecoded >= prev.count) {
              const dtSec = (now - prev.ts) / 1000;
              computedFps = Number(((framesDecoded - prev.count) / dtSec).toFixed(1));
            }
            prevFramesRef.current = { count: framesDecoded, ts: now };

            const vw = videoRef.current?.videoWidth || 0;
            const vh = videoRef.current?.videoHeight || 0;
            const curTime = Number(videoRef.current?.currentTime || 0);
            const rState = Number(videoRef.current?.readyState || 0);
            setMediaStats({
              width: vw,
              height: vh,
              fps: computedFps,
              rttMs,
              codec: codec ? codec.replace('video/', '') : null,
              framesDecoded,
              currentTime: curTime,
              readyState: rState,
              iceState: pcRef.current?.iceConnectionState || 'connected',
            });
          } catch {
            // Ignore transient getStats error during teardown
          }
        }, 1000);
      } catch (err) {
        if (cancelled || err?.name === 'AbortError') return;
        teardownSession();
        scheduleRetry(err?.message || 'WHEP handshake failed');
      }
    }

    connectWhep();

    return () => {
      cancelled = true;
      abortCtrl.abort();
      if (statsTimer) window.clearInterval(statsTimer);
      if (retryTimer) window.clearTimeout(retryTimer);
      teardownSession();
    };
  }, [
    source.mode,
    source.url,
    source.readyToConnect,
    source.waitReason,
    hasStreamHealth,
    reconnectNonce,
    teardownSession,
  ]);

  const handleManualRetry = () => {
    retryAttemptRef.current = 0;
    setReconnectNonce((n) => n + 1);
    if (onRefreshHealth) onRefreshHealth();
  };

  const handleToggleFullscreen = async () => {
    try {
      if (typeof document !== 'undefined' && document.fullscreenElement) {
        await document.exitFullscreen();
      } else if (stageRef.current?.requestFullscreen) {
        await stageRef.current.requestFullscreen();
      }
    } catch {
      // Ignore fullscreen denial in restricted environments
    }
  };

  const statusMeta = (() => {
    switch (connState.phase) {
      case 'connected':
        return { variant: 'success', label: 'LIVE WEBRTC' };
      case 'connecting':
        return { variant: 'info', label: 'CONNECTING' };
      case 'reconnecting':
        return { variant: 'warning', label: 'RECONNECTING' };
      case 'error':
        return { variant: 'danger', label: 'STREAM ERROR' };
      case 'unavailable':
        return { variant: 'warning', label: 'UNAVAILABLE' };
      default:
        return { variant: 'neutral', label: 'CHECKING' };
    }
  })();

  const isVideoVisible = connState.phase === 'connected' || source.mode === 'direct';
  const canRenderVideoElement =
    source.mode === 'direct' ||
    (source.readyToConnect &&
      (connState.phase === 'connecting' ||
        connState.phase === 'reconnecting' ||
        connState.phase === 'connected'));

  useEffect(() => {
    if (canRenderVideoElement && videoRef.current && remoteStreamRef.current) {
      if (videoRef.current.srcObject !== remoteStreamRef.current) {
        videoRef.current.srcObject = remoteStreamRef.current;
        const playPromise = videoRef.current.play?.();
        if (playPromise && typeof playPromise.catch === 'function') {
          playPromise.catch(() => {});
        }
      }
    }
  }, [canRenderVideoElement, connState.phase]);

  return (
    <div>
      <div
        ref={stageRef}
        className={styles.playerStage}
        data-player-phase={connState.phase}
        data-video-time={mediaStats.currentTime.toFixed(2)}
      >
        {canRenderVideoElement ? (
          <video
            ref={videoRef}
            className={styles.videoElement}
            autoPlay
            playsInline
            muted={muted}
            src={source.mode === 'direct' ? source.url : undefined}
            onLoadedMetadata={() => {
              if (videoRef.current) {
                setMediaStats((prev) => ({
                  ...prev,
                  width: videoRef.current.videoWidth || prev.width,
                  height: videoRef.current.videoHeight || prev.height,
                  readyState: videoRef.current.readyState || prev.readyState,
                }));
              }
            }}
            style={{ display: isVideoVisible ? 'block' : 'none' }}
            aria-label={`Live camera feed for ${cameraLabel}`}
          />
        ) : null}

        {!isVideoVisible ? (
          <div className={styles.playerFallback}>
            {connState.phase === 'connecting' || connState.phase === 'reconnecting' ? (
              <Loader2 size={30} className="spin" style={{ color: 'var(--accent-primary)' }} />
            ) : (
              <VideoOff
                size={32}
                style={{
                  color:
                    connState.phase === 'error' ? 'var(--status-danger)' : 'var(--status-warning)',
                }}
              />
            )}
            <strong style={{ color: 'var(--text-primary)', fontSize: '0.94rem' }}>
              {connState.phase === 'connecting'
                ? 'Connecting Browser WebRTC Feed'
                : connState.phase === 'reconnecting'
                  ? 'Reconnecting WebRTC Stream'
                  : connState.phase === 'error'
                    ? 'Live Video Connection Failed'
                    : 'Live Browser Video Unavailable'}
            </strong>
            <span style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
              {connState.detail}
            </span>
            <button
              type="button"
              className={uiStyles.btnPrimary}
              onClick={handleManualRetry}
              style={{ marginTop: '0.25rem' }}
            >
              <RefreshCw size={14} />
              <span>Retry Stream</span>
            </button>
          </div>
        ) : null}

        <div className={styles.playerHudTop}>
          <span className={styles.playerHudPill}>
            <Radio size={12} style={{ color: '#958CF7' }} />
            <span>{cameraLabel || 'camera-001'}</span>
          </span>

          <div style={{ display: 'flex', gap: '0.4rem', alignItems: 'center' }}>
            {mediaStats.width > 0 ? (
              <span className={styles.playerHudPill}>
                {mediaStats.width}×{mediaStats.height}
                {mediaStats.codec ? ` · ${mediaStats.codec}` : ''}
                {mediaStats.fps !== null ? ` · ${mediaStats.fps} fps` : ''}
                {mediaStats.rttMs !== null ? ` · ${mediaStats.rttMs} ms` : ''}
              </span>
            ) : null}
            <StatusBadge variant={statusMeta.variant}>{statusMeta.label}</StatusBadge>
          </div>
        </div>
      </div>

      <div className={styles.playerControlsBar}>
        <div className={styles.playerTelemetryRow}>
          <span>Protocol: {source.mode === 'direct' ? 'Custom Stream' : 'WebRTC (WHEP)'}</span>
          {mediaStats.framesDecoded > 0 ? (
            <span>· Decoded {mediaStats.framesDecoded} frames</span>
          ) : null}
          {isVideoVisible && mediaStats.currentTime > 0 ? (
            <span>· t={mediaStats.currentTime.toFixed(1)}s</span>
          ) : null}
        </div>

        <div style={{ display: 'flex', gap: '0.45rem', alignItems: 'center' }}>
          <button
            type="button"
            className={uiStyles.btnSecondary}
            onClick={() => setMuted((m) => !m)}
            aria-label={muted ? 'Unmute stream audio' : 'Mute stream audio'}
          >
            {muted ? <VolumeX size={14} /> : <Volume2 size={14} />}
            <span>{muted ? 'Muted' : 'Audio On'}</span>
          </button>

          <button
            type="button"
            className={uiStyles.btnSecondary}
            onClick={handleManualRetry}
            aria-label="Reconnect live stream"
          >
            <RefreshCw size={14} />
            <span>Reconnect</span>
          </button>

          <button
            type="button"
            className={uiStyles.btnSecondary}
            onClick={handleToggleFullscreen}
            aria-label={isFullscreen ? 'Exit fullscreen' : 'Enter fullscreen'}
          >
            {isFullscreen ? <Minimize2 size={14} /> : <Maximize2 size={14} />}
            <span>{isFullscreen ? 'Exit Fullscreen' : 'Fullscreen'}</span>
          </button>
        </div>
      </div>
    </div>
  );
}
