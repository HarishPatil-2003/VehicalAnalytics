import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Film,
  Maximize2,
  Pause,
  Play,
  RotateCcw,
  Volume2,
  VolumeX,
} from 'lucide-react';
import { formatHmsTime } from '../../utils/formatters.js';
import ui from '../ui/ui.module.css';
import styles from './video.module.css';

const CLASS_COLORS = {
  Car: '#22c55e',
  Motorcycle: '#f59e0b',
  Bus: '#38bdf8',
  Truck: '#f97316',
};

export const DEFAULT_OVERLAY_FLAGS = {
  segmentationMasks: true,
  boxes: true,
  classLabels: true,
  confidence: true,
  trackIds: true,
  trajectories: true,
  countingLine: true,
  crossingMarkers: true,
  colorLabels: true,
};

const OVERLAY_CONTROL_DEFS = [
  { key: 'segmentationMasks', label: 'Seg Masks' },
  { key: 'boxes', label: 'Boxes' },
  { key: 'classLabels', label: 'Class' },
  { key: 'confidence', label: 'Confidence' },
  { key: 'trackIds', label: 'Track IDs' },
  { key: 'trajectories', label: 'Trajectories' },
  { key: 'countingLine', label: 'Counting Line' },
  { key: 'crossingMarkers', label: 'Crossings' },
  { key: 'colorLabels', label: 'Color' },
];

export function resolvePreviewStatus({ video, jobStatus, annotatedVideoUrl, useAnnotatedSource }) {
  if (!video) {
    return { label: 'No video selected', tone: 'neutral' };
  }
  if (jobStatus === 'queued') {
    return { label: 'Processing queued', tone: 'warning' };
  }
  if (jobStatus === 'running') {
    return { label: 'Processing running', tone: 'info' };
  }
  if (jobStatus === 'failed') {
    return { label: 'Processing failed', tone: 'danger' };
  }
  if (annotatedVideoUrl) {
    return {
      label: useAnnotatedSource
        ? 'Annotated output available · Processing completed'
        : 'Annotated output available · Original video selected',
      tone: 'success',
    };
  }
  if (jobStatus === 'completed') {
    return { label: 'Processing completed', tone: 'success' };
  }
  return { label: 'Original video selected', tone: 'neutral' };
}

export function computeContainedMediaRect(containerW, containerH, mediaW, mediaH) {
  if (!containerW || !containerH || !mediaW || !mediaH) {
    return { offsetX: 0, offsetY: 0, drawW: containerW, drawH: containerH, scale: 1 };
  }
  const containerRatio = containerW / containerH;
  const mediaRatio = mediaW / mediaH;
  let drawW = containerW;
  let drawH = containerH;
  let offsetX = 0;
  let offsetY = 0;
  if (mediaRatio > containerRatio) {
    drawW = containerW;
    drawH = containerW / mediaRatio;
    offsetY = (containerH - drawH) / 2;
  } else {
    drawH = containerH;
    drawW = containerH * mediaRatio;
    offsetX = (containerW - drawW) / 2;
  }
  return {
    offsetX,
    offsetY,
    drawW,
    drawH,
    scale: drawW / mediaW,
  };
}

/**
 * Reusable finite-duration MP4 preview & run overlay viewer.
 * Displays real `HH:MM:SS / HH:MM:SS` time, seekable timeline, speed/volume controls,
 * and toggleable HTML5 canvas overlays driven by saved CV pipeline telemetry.
 */
export function FiniteVideoPlayer({
  video,
  streamUrl = '',
  annotatedVideoUrl = '',
  overlaysData = null,
  jobStatus = null,
}) {
  const containerRef = useRef(null);
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const prevVideoIdRef = useRef(video?.id);
  const prevAnnotatedUrlRef = useRef(annotatedVideoUrl || '');
  const pendingSeekRef = useRef(null);

  const [playing, setPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(Number(video?.duration_seconds || 0));
  const [volume, setVolume] = useState(0.8);
  const [muted, setMuted] = useState(true);
  const [playbackRate, setPlaybackRate] = useState(1);
  const [useAnnotatedSource, setUseAnnotatedSource] = useState(Boolean(annotatedVideoUrl));
  const [overlayFlags, setOverlayFlags] = useState(DEFAULT_OVERLAY_FLAGS);
  const [mediaError, setMediaError] = useState(null);

  const activeSrc = useMemo(() => {
    if (useAnnotatedSource && annotatedVideoUrl) return annotatedVideoUrl;
    return streamUrl || '';
  }, [useAnnotatedSource, annotatedVideoUrl, streamUrl]);

  useEffect(() => {
    if (video?.id !== prevVideoIdRef.current) {
      prevVideoIdRef.current = video?.id;
      prevAnnotatedUrlRef.current = annotatedVideoUrl || '';
      pendingSeekRef.current = null;
      setPlaying(false);
      setCurrentTime(0);
      setDuration(Number(video?.duration_seconds || 0));
      setMediaError(null);
      setUseAnnotatedSource(Boolean(annotatedVideoUrl));
      return;
    }
    if (annotatedVideoUrl && annotatedVideoUrl !== prevAnnotatedUrlRef.current) {
      prevAnnotatedUrlRef.current = annotatedVideoUrl;
      pendingSeekRef.current = 0;
      setPlaying(false);
      setCurrentTime(0);
      setMediaError(null);
      setUseAnnotatedSource(true);
    } else if (!annotatedVideoUrl && prevAnnotatedUrlRef.current) {
      prevAnnotatedUrlRef.current = '';
      setUseAnnotatedSource(false);
    }
  }, [video?.id, streamUrl, annotatedVideoUrl, video?.duration_seconds]);

  const previewStatus = useMemo(
    () =>
      resolvePreviewStatus({
        video,
        jobStatus,
        annotatedVideoUrl,
        useAnnotatedSource,
      }),
    [video, jobStatus, annotatedVideoUrl, useAnnotatedSource]
  );

  const switchSourceMode = (nextAnnotated) => {
    const targetAnnotated = Boolean(nextAnnotated && annotatedVideoUrl);
    if (targetAnnotated === useAnnotatedSource) return;
    pendingSeekRef.current = Number(videoRef.current?.currentTime ?? currentTime ?? 0);
    setPlaying(false);
    setMediaError(null);
    setUseAnnotatedSource(targetAnnotated);
  };

  const effectiveDuration = duration > 0 ? duration : Number(video?.duration_seconds || 0);
  const fps = Number(overlaysData?.fps || video?.fps || 12.5);
  const currentFrameIndex = Math.max(0, Math.round(currentTime * fps));

  const drawOverlayFrame = useCallback(() => {
    const canvas = canvasRef.current;
    const vidEl = videoRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const rect = canvas.getBoundingClientRect();
    const cw = Math.max(1, Math.round(rect.width));
    const ch = Math.max(1, Math.round(rect.height));
    if (canvas.width !== cw || canvas.height !== ch) {
      canvas.width = cw;
      canvas.height = ch;
    }
    ctx.clearRect(0, 0, cw, ch);

    if (!overlaysData || useAnnotatedSource) return;

    const mediaW = vidEl?.videoWidth || overlaysData.resolution?.[0] || video?.width || 768;
    const mediaH = vidEl?.videoHeight || overlaysData.resolution?.[1] || video?.height || 432;
    const fit = computeContainedMediaRect(cw, ch, mediaW, mediaH);
    const sx = (x) => fit.offsetX + x * fit.scale;
    const sy = (y) => fit.offsetY + y * fit.scale;

    // 1. Counting line + A/B sides
    if (overlayFlags.countingLine && overlaysData.line?.start && overlaysData.line?.end) {
      const [x1, y1] = overlaysData.line.start;
      const [x2, y2] = overlaysData.line.end;
      const dx = x2 - x1;
      const dy = y2 - y1;
      const segLen = Math.hypot(dx, dy) || 1;
      const nx = -dy / segLen;
      const ny = dx / segLen;
      const midX = (x1 + x2) / 2;
      const midY = (y1 + y2) / 2;
      ctx.save();
      ctx.strokeStyle = '#facc15';
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(sx(x1), sy(y1));
      ctx.lineTo(sx(x2), sy(y2));
      ctx.stroke();
      ctx.font = '600 12px Inter, sans-serif';
      ctx.fillStyle = '#facc15';
      ctx.fillText(overlaysData.line.line_id || 'line-1', sx(midX) - 24, sy(midY) - 8);
      ctx.font = '600 10px Inter, sans-serif';
      ctx.fillStyle = 'rgba(224, 242, 254, 0.9)';
      ctx.fillText('SIDE A', sx(midX - nx * 24) - 16, sy(midY - ny * 24));
      ctx.fillText('SIDE B', sx(midX + nx * 24) - 16, sy(midY + ny * 24));
      ctx.restore();
    }

    // 2. Frame detections/tracks + YOLO11n segmentation masks + centers
    const effectiveSec =
      pendingSeekRef.current !== null
        ? pendingSeekRef.current
        : vidEl && vidEl.readyState >= 1
          ? vidEl.currentTime
          : currentTime;
    const frameIdx = Math.max(0, Math.round(effectiveSec * fps));
    const frames = overlaysData.frames || [];
    const frameEntry =
      frames[frameIdx] || frames.find((f) => f.frame_index === frameIdx) || null;

    if (frameEntry) {
      const tracks = frameEntry.tracks || [];
      const detections = frameEntry.detections || [];
      const items = tracks.length > 0 ? tracks : detections;

      for (const item of items) {
        const [bx1, by1, bx2, by2] = item.bbox || [0, 0, 0, 0];
        const color = CLASS_COLORS[item.class_name] || '#60a5fa';

        if (overlayFlags.segmentationMasks && Array.isArray(item.mask_polygons) && item.mask_polygons.length > 0) {
          ctx.save();
          ctx.fillStyle = 'rgba(34, 211, 238, 0.34)';
          ctx.strokeStyle = '#67e8f9';
          ctx.lineWidth = 1.4;
          for (const poly of item.mask_polygons) {
            if (!Array.isArray(poly) || poly.length < 3) continue;
            ctx.beginPath();
            poly.forEach(([px, py], i) => {
              if (i === 0) ctx.moveTo(sx(px), sy(py));
              else ctx.lineTo(sx(px), sy(py));
            });
            ctx.closePath();
            ctx.fill();
            ctx.stroke();
          }
          ctx.restore();
        }

        if (overlayFlags.trajectories && Array.isArray(item.trajectory) && item.trajectory.length >= 2) {
          ctx.save();
          ctx.strokeStyle = '#fde047';
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          item.trajectory.forEach(([px, py], i) => {
            if (i === 0) ctx.moveTo(sx(px), sy(py));
            else ctx.lineTo(sx(px), sy(py));
          });
          ctx.stroke();
          ctx.restore();
        }

        if (overlayFlags.boxes) {
          ctx.save();
          ctx.strokeStyle = color;
          ctx.lineWidth = item.is_confirmed === false ? 1.4 : 2.2;
          if (item.is_confirmed === false) ctx.setLineDash([4, 3]);
          ctx.strokeRect(sx(bx1), sy(by1), (bx2 - bx1) * fit.scale, (by2 - by1) * fit.scale);
          ctx.restore();
        }

        if (Array.isArray(item.center) && item.center.length === 2) {
          ctx.save();
          ctx.fillStyle = color;
          ctx.strokeStyle = '#090d16';
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.arc(sx(item.center[0]), sy(item.center[1]), 3.5, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
          ctx.restore();
        }

        const labelParts = [];
        if (overlayFlags.trackIds && item.track_id !== undefined && item.track_id !== null) {
          labelParts.push(`#${item.track_id}`);
        }
        if (overlayFlags.classLabels && item.class_name) {
          labelParts.push(item.class_name);
        }
        if (overlayFlags.colorLabels && item.color) {
          labelParts.push(
            item.color !== 'Unknown' && item.color_confidence > 0
              ? `${item.color} (${(Number(item.color_confidence) * 100).toFixed(0)}%)`
              : item.color
          );
        }
        if (overlayFlags.confidence && item.confidence !== undefined) {
          labelParts.push(`${(Number(item.confidence) * 100).toFixed(0)}%`);
        }

        if (labelParts.length > 0) {
          const text = labelParts.join(' · ');
          ctx.save();
          ctx.font = '600 11px JetBrains Mono, monospace';
          const tw = ctx.measureText(text).width;
          const lx = sx(bx1);
          const ly = Math.max(16, sy(by1) - 4);
          ctx.fillStyle = color;
          ctx.fillRect(lx, ly - 14, tw + 8, 16);
          ctx.fillStyle = '#090d16';
          ctx.fillText(text, lx + 4, ly - 2);
          ctx.restore();
        }
      }
    }

    // 3. Crossing markers near/before current frame
    if (overlayFlags.crossingMarkers && Array.isArray(overlaysData.crossings)) {
      for (const c of overlaysData.crossings) {
        if (c.frame_index !== null && c.frame_index !== undefined && c.frame_index <= frameIdx) {
          const [cx, cy] = c.crossing_position || [0, 0];
          const ageFrames = frameIdx - c.frame_index;
          ctx.save();
          ctx.strokeStyle = '#fef08a';
          ctx.lineWidth = 2;
          ctx.fillStyle = ageFrames <= 24 ? '#22d3ee' : 'rgba(34, 211, 238, 0.65)';
          ctx.beginPath();
          ctx.arc(sx(cx), sy(cy), ageFrames <= 24 ? 6 : 4, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
          ctx.font = '600 10px JetBrains Mono, monospace';
          ctx.fillStyle = '#fef08a';
          ctx.fillText(
            `CROSS #${c.track_id} ${c.direction || ''}`.trim(),
            sx(cx) + 9,
            sy(cy) - 5
          );
          ctx.restore();
        }
      }
    }
  }, [overlaysData, useAnnotatedSource, video?.width, video?.height, overlayFlags, currentTime, fps]);

  useEffect(() => {
    drawOverlayFrame();
  }, [drawOverlayFrame, currentTime]);

  useEffect(() => {
    let rafId = null;
    if (playing) {
      const loop = () => {
        if (videoRef.current) {
          setCurrentTime(videoRef.current.currentTime || 0);
        }
        drawOverlayFrame();
        rafId = window.requestAnimationFrame(loop);
      };
      rafId = window.requestAnimationFrame(loop);
    }
    return () => {
      if (rafId !== null) window.cancelAnimationFrame(rafId);
    };
  }, [playing, drawOverlayFrame]);

  const togglePlay = () => {
    const vid = videoRef.current;
    if (!vid) return;
    if (vid.paused) {
      vid.play().catch(() => {});
    } else {
      vid.pause();
    }
  };

  const handleSeek = (nextSec) => {
    const clamped = Math.max(0, Math.min(effectiveDuration || 0, Number(nextSec)));
    setCurrentTime(clamped);
    if (videoRef.current) {
      videoRef.current.currentTime = clamped;
    }
  };

  const toggleMute = () => {
    const next = !muted;
    setMuted(next);
    if (videoRef.current) videoRef.current.muted = next;
  };

  const handleVolumeChange = (nextVol) => {
    const val = Math.max(0, Math.min(1, Number(nextVol)));
    setVolume(val);
    if (videoRef.current) {
      videoRef.current.volume = val;
      if (val > 0 && muted) {
        setMuted(false);
        videoRef.current.muted = false;
      }
    }
  };

  const handleSpeedChange = (nextRate) => {
    const val = Number(nextRate) || 1;
    setPlaybackRate(val);
    if (videoRef.current) videoRef.current.playbackRate = val;
  };

  const toggleFullscreen = () => {
    const el = containerRef.current;
    if (!el) return;
    if (document.fullscreenElement) {
      document.exitFullscreen?.().catch(() => {});
    } else {
      el.requestFullscreen?.().catch(() => {});
    }
  };

  return (
    <div ref={containerRef} className={styles.playerCard} data-testid="finite-video-player">
      <div className={styles.playerStatusBar}>
        <span className={styles.statusChip}>
          <span>{video?.display_name || 'No Video'}</span>
        </span>
        <span className={`${styles.statusChip} mono`} data-testid="preview-status-label">
          {previewStatus.label}
        </span>
        <span className={`${styles.statusChip} mono`}>
          {video ? `${video.resolution} · ${Number(video.fps).toFixed(2)} fps · F#${currentFrameIndex}` : 'Idle'}
        </span>
      </div>

      <div className={styles.stageBox}>
        {activeSrc && !mediaError ? (
          <>
            <video
              key={activeSrc}
              ref={videoRef}
              src={activeSrc}
              className={styles.videoEl}
              preload="metadata"
              playsInline
              muted={muted}
              onLoadedMetadata={(e) => {
                const d = e.currentTarget.duration;
                if (Number.isFinite(d) && d > 0) setDuration(d);
                if (pendingSeekRef.current !== null && Number.isFinite(pendingSeekRef.current)) {
                  const target = Math.max(0, Math.min(Number.isFinite(d) ? d : pendingSeekRef.current, pendingSeekRef.current));
                  e.currentTarget.currentTime = target;
                  setCurrentTime(target);
                  pendingSeekRef.current = null;
                }
                e.currentTarget.volume = volume;
                e.currentTarget.playbackRate = playbackRate;
                drawOverlayFrame();
              }}
              onLoadedData={drawOverlayFrame}
              onSeeked={() => {
                if (videoRef.current) {
                  setCurrentTime(videoRef.current.currentTime || 0);
                }
                drawOverlayFrame();
              }}
              onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime || 0)}
              onPlay={() => setPlaying(true)}
              onPause={() => setPlaying(false)}
              onEnded={() => setPlaying(false)}
              onError={() =>
                setMediaError('Browser failed to load video stream. Verify backend storage and codec.')
              }
            />
            <canvas ref={canvasRef} className={styles.overlayCanvas} />
          </>
        ) : (
          <div className={styles.emptyStage}>
            <Film size={28} />
            <strong>{mediaError ? 'Playback Error' : 'No Test Video Selected'}</strong>
            <span style={{ fontSize: '0.78rem', color: '#94a3b8' }}>
              {mediaError || 'Select or upload a finite MP4 video from the library to preview.'}
            </span>
          </div>
        )}
      </div>

      <div className={styles.timelineRow}>
        <input
          type="range"
          min={0}
          max={effectiveDuration > 0 ? effectiveDuration : 1}
          step={0.05}
          value={Math.min(currentTime, effectiveDuration > 0 ? effectiveDuration : 1)}
          onChange={(e) => handleSeek(e.target.value)}
          disabled={!activeSrc || effectiveDuration <= 0}
          aria-label="Seek video timeline"
          className={styles.seekSlider}
        />
        <span className={styles.timeReadout} data-testid="video-time-display">
          {formatHmsTime(currentTime)} / {formatHmsTime(effectiveDuration)}
        </span>
      </div>

      <div className={styles.controlsRow}>
        <div className={styles.controlCluster}>
          <button
            type="button"
            className={ui.btnPrimary}
            onClick={togglePlay}
            disabled={!activeSrc}
            style={{ height: '31px', padding: '0 0.78rem' }}
          >
            {playing ? <Pause size={13} /> : <Play size={13} />}
            <span>{playing ? 'Pause' : 'Play'}</span>
          </button>
          <button
            type="button"
            className={ui.btnSecondary}
            onClick={() => handleSeek(0)}
            disabled={!activeSrc}
            style={{ height: '31px', padding: '0 0.65rem' }}
            title="Reset to 00:00:00"
          >
            <RotateCcw size={13} />
          </button>
          <button
            type="button"
            className={ui.btnSecondary}
            onClick={toggleMute}
            disabled={!activeSrc}
            style={{ height: '31px', padding: '0 0.65rem' }}
            aria-label={muted ? 'Unmute video' : 'Mute video'}
          >
            {muted ? <VolumeX size={13} /> : <Volume2 size={13} />}
          </button>
          <input
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={muted ? 0 : volume}
            onChange={(e) => handleVolumeChange(e.target.value)}
            aria-label="Volume"
            className={styles.volumeSlider}
          />
          <select
            className={styles.speedSelect}
            value={playbackRate}
            onChange={(e) => handleSpeedChange(e.target.value)}
            aria-label="Playback speed"
          >
            <option value={0.25}>0.25x</option>
            <option value={0.5}>0.5x</option>
            <option value={1}>1.0x</option>
            <option value={1.5}>1.5x</option>
            <option value={2}>2.0x</option>
          </select>
        </div>

        <div className={styles.controlCluster}>
          {annotatedVideoUrl ? (
            <div style={{ display: 'inline-flex', gap: '0.28rem', alignItems: 'center' }} role="group" aria-label="Video stream mode">
              <button
                type="button"
                className={!useAnnotatedSource ? ui.btnPrimary : ui.btnSecondary}
                onClick={() => switchSourceMode(false)}
                style={{ height: '31px', fontSize: '0.73rem', padding: '0 0.65rem' }}
              >
                <span>Original Video</span>
              </button>
              <button
                type="button"
                className={useAnnotatedSource ? ui.btnPrimary : ui.btnSecondary}
                onClick={() => switchSourceMode(true)}
                style={{ height: '31px', fontSize: '0.73rem', padding: '0 0.65rem' }}
              >
                <span>Annotated Output</span>
              </button>
            </div>
          ) : null}
          <button
            type="button"
            className={ui.btnSecondary}
            onClick={toggleFullscreen}
            style={{ height: '31px', padding: '0 0.65rem' }}
            aria-label="Toggle fullscreen"
          >
            <Maximize2 size={13} />
          </button>
        </div>
      </div>

      {overlaysData && !useAnnotatedSource ? (
        <div className={styles.overlayToggleBar} role="group" aria-label="Detection overlay controls">
          <span
            style={{
              fontSize: '0.71rem',
              fontWeight: 600,
              color: 'var(--text-secondary)',
              alignSelf: 'center',
              marginRight: '0.25rem',
            }}
          >
            Overlays:
          </span>
          {OVERLAY_CONTROL_DEFS.map((ctrl) => {
            const active = Boolean(overlayFlags[ctrl.key]);
            return (
              <button
                key={ctrl.key}
                type="button"
                aria-pressed={active}
                onClick={() =>
                  setOverlayFlags((prev) => ({ ...prev, [ctrl.key]: !prev[ctrl.key] }))
                }
                className={`${styles.toggleChip} ${active ? styles.toggleChipActive : ''}`}
              >
                {ctrl.label}
              </button>
            );
          })}
        </div>
      ) : null}
    </div>
  );
}
