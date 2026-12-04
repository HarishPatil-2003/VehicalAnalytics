import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import {
  Activity,
  Cpu,
  Film,
  Play,
  RefreshCw,
  RotateCcw,
  SlidersHorizontal,
  Square,
  Upload,
  Video,
} from 'lucide-react';
import {
  cancelAnalysisJob,
  evaluateAnalysisRun,
  fetchAnalysisJobs,
  fetchAnnotationSchema,
  fetchJobOverlays,
  fetchJobProgress,
  fetchJobResults,
  fetchRunComparison,
  fetchVideoAnnotations,
  fetchVideos,
  resolveBackendAssetUrl,
  startVideoAnalysis,
  uploadVideoAnnotation,
  uploadVideoFile,
} from '../api/analyticsApi.js';
import { createApiHttpClient } from '../api/httpClient.js';
import { RunComparisonPanel } from '../components/runs/RunComparisonPanel.jsx';
import { Panel } from '../components/ui/Panel.jsx';
import { EmptyState, ErrorBanner, LoadingSkeleton } from '../components/ui/StateNotice.jsx';
import { RunStatusBadge, StatusBadge } from '../components/ui/StatusBadge.jsx';
import ui from '../components/ui/ui.module.css';
import { FiniteVideoPlayer } from '../components/video/FiniteVideoPlayer.jsx';
import { VideoTestLabEvaluation } from '../components/video/VideoTestLabEvaluation.jsx';
import { VideoTestLabResults } from '../components/video/VideoTestLabResults.jsx';
import { usePreferences } from '../context/PreferencesContext.jsx';
import {
  formatBytes,
  formatHmsTime,
  formatNumber,
  formatTimestamp,
} from '../utils/formatters.js';

export function VideoTestLabPage({ globalTick = 0 }) {
  const { defaultCameraId, effectiveApiBaseUrl, timestampMode } = usePreferences();
  const [searchParams] = useSearchParams();
  const client = useMemo(() => createApiHttpClient(effectiveApiBaseUrl), [effectiveApiBaseUrl]);

  const [libraryData, setLibraryData] = useState(null);
  const [jobsList, setJobsList] = useState([]);
  const [loadingLib, setLoadingLib] = useState(true);
  const [libError, setLibError] = useState(null);

  const [selectedVideoId, setSelectedVideoId] = useState(null);
  const [activeRunId, setActiveRunId] = useState(null);
  const [activeJob, setActiveJob] = useState(null);
  const [resultsData, setResultsData] = useState(null);
  const [overlaysData, setOverlaysData] = useState(null);

  const [uploadFile, setUploadFile] = useState(null);
  const [uploadDisplayName, setUploadDisplayName] = useState('');
  const [uploadPercent, setUploadPercent] = useState(0);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState(null);

  const [device, setDevice] = useState('CPU');
  const [confidenceThreshold, setConfidenceThreshold] = useState(0.25);
  const [iouThreshold, setIouThreshold] = useState(0.45);
  const [sortMaxAge, setSortMaxAge] = useState(15);
  const [sortMinHits, setSortMinHits] = useState(3);
  const [sortIouThreshold, setSortIouThreshold] = useState(0.3);
  const [crossingHysteresis, setCrossingHysteresis] = useState(8.0);
  const [lineId, setLineId] = useState('line-1');
  const [lineStartX, setLineStartX] = useState(0);
  const [lineStartY, setLineStartY] = useState(216);
  const [lineEndX, setLineEndX] = useState(768);
  const [lineEndY, setLineEndY] = useState(216);
  const [saveAnnotatedVideo, setSaveAnnotatedVideo] = useState(true);
  const [launching, setLaunching] = useState(false);
  const [launchError, setLaunchError] = useState(null);

  const [annotations, setAnnotations] = useState([]);
  const [annotationSchema, setAnnotationSchema] = useState(null);
  const [uploadingGt, setUploadingGt] = useState(false);
  const [evaluating, setEvaluating] = useState(false);
  const [evalError, setEvalError] = useState(null);

  const [compareIds, setCompareIds] = useState([]);
  const [compareData, setCompareData] = useState(null);
  const [compareLoading, setCompareLoading] = useState(false);
  const [compareError, setCompareError] = useState(null);

  const fileInputRef = useRef(null);
  const videos = libraryData?.items || [];
  const selectedVideo = useMemo(
    () => videos.find((v) => v.id === selectedVideoId) || videos[0] || null,
    [videos, selectedVideoId]
  );

  const refreshLibraryAndJobs = useCallback(async () => {
    try {
      const [libRes, jobsRes, schemaRes] = await Promise.all([
        fetchVideos(client),
        fetchAnalysisJobs(client, { limit: 40, offset: 0 }),
        fetchAnnotationSchema(client).catch(() => ({ data: null })),
      ]);
      setLibraryData(libRes.data);
      const loadedJobs = jobsRes.data?.items || [];
      setJobsList(loadedJobs);
      if (schemaRes.data) setAnnotationSchema(schemaRes.data);
      setLibError(null);

      const paramRunId = Number(searchParams.get('run_id') || 0);
      if (!selectedVideoId && libRes.data?.items?.length > 0) {
        if (paramRunId > 0) {
          const matchedJob = loadedJobs.find((j) => j.run_id === paramRunId);
          if (matchedJob) {
            setSelectedVideoId(matchedJob.video_id);
            setActiveRunId(matchedJob.run_id);
          } else {
            setSelectedVideoId(libRes.data.items[0].id);
          }
        } else {
          setSelectedVideoId(libRes.data.items[0].id);
        }
      }
      if (!activeRunId && paramRunId > 0) {
        setActiveRunId(paramRunId);
      } else if (!activeRunId && loadedJobs.length > 0) {
        setActiveRunId(loadedJobs[0].run_id);
      }
    } catch (err) {
      setLibError(err);
    } finally {
      setLoadingLib(false);
    }
  }, [client, searchParams, selectedVideoId, activeRunId]);

  useEffect(() => {
    refreshLibraryAndJobs();
  }, [refreshLibraryAndJobs, globalTick]);

  // Center virtual line whenever user switches to another video resolution cleanly
  useEffect(() => {
    if (!selectedVideo) return;
    setLineStartX(0);
    setLineEndX(selectedVideo.width || 768);
    const midY = Math.max(1, Math.round((selectedVideo.height || 432) / 2));
    setLineStartY(midY);
    setLineEndY(midY);
    fetchVideoAnnotations(client, selectedVideo.id)
      .then((res) => setAnnotations(res.data || []))
      .catch(() => setAnnotations([]));

    // Sync active run preview to the selected video cleanly
    if (activeJob?.video_id !== selectedVideo.id) {
      if (selectedVideo.latest_run_id) {
        setActiveRunId(selectedVideo.latest_run_id);
      } else {
        setActiveRunId(null);
        setActiveJob(null);
        setResultsData(null);
        setOverlaysData(null);
      }
    }
  }, [client, selectedVideo?.id]);

  // Load selected job progress, completed results & overlays
  const loadRunArtifacts = useCallback(
    async (runId) => {
      if (!runId) return;
      try {
        const progRes = await fetchJobProgress(client, runId);
        const job = progRes.data;
        setActiveJob(job);
        if (job && ['completed', 'cancelled', 'failed'].includes(job.status)) {
          const resData = await fetchJobResults(client, runId).then((r) => r.data);
          setResultsData(resData);
          if (job.has_overlay_telemetry) {
            const ov = await fetchJobOverlays(client, runId).then((r) => r.data).catch(() => null);
            setOverlaysData(ov);
          } else {
            setOverlaysData(null);
          }
        }
      } catch {
        // Ignore transient poll errors on inactive views
      }
    },
    [client]
  );

  useEffect(() => {
    if (activeRunId) {
      loadRunArtifacts(activeRunId);
    }
  }, [activeRunId, loadRunArtifacts]);

  // Fast 1s polling ONLY while active job is queued or running (stops cleanly at terminal state)
  useEffect(() => {
    if (!activeRunId) return undefined;
    const status = activeJob?.status;
    if (status && status !== 'queued' && status !== 'running') {
      return undefined;
    }
    const timer = setInterval(async () => {
      try {
        const progRes = await fetchJobProgress(client, activeRunId);
        const job = progRes.data;
        setActiveJob(job);
        if (job && !['queued', 'running'].includes(job.status)) {
          await Promise.all([loadRunArtifacts(activeRunId), refreshLibraryAndJobs()]);
        }
      } catch {
        // retry next tick
      }
    }, 1000);
    return () => clearInterval(timer);
  }, [client, activeRunId, activeJob?.status, loadRunArtifacts, refreshLibraryAndJobs]);

  const handleUploadSubmit = async (e) => {
    e.preventDefault();
    setUploadError(null);
    if (!uploadFile) {
      setUploadError({ code: 'NO_FILE', message: 'Choose a valid .mp4 video file first.' });
      return;
    }
    setUploading(true);
    setUploadPercent(0);
    try {
      const res = await uploadVideoFile(client, {
        file: uploadFile,
        displayName: uploadDisplayName,
        onUploadProgress: (evt) => {
          if (evt.total) {
            setUploadPercent(Math.round((evt.loaded * 100) / evt.total));
          }
        },
      });
      const created = res.data;
      setUploadFile(null);
      setUploadDisplayName('');
      if (fileInputRef.current) fileInputRef.current.value = '';
      await refreshLibraryAndJobs();
      if (created?.id) setSelectedVideoId(created.id);
    } catch (err) {
      setUploadError(err);
    } finally {
      setUploading(false);
    }
  };

  const handleStartAnalysis = async () => {
    if (!selectedVideo) return;
    setLaunchError(null);
    setLaunching(true);
    setResultsData(null);
    setOverlaysData(null);
    try {
      const res = await startVideoAnalysis(client, selectedVideo.id, {
        device,
        confidence_threshold: Number(confidenceThreshold),
        iou_threshold: Number(iouThreshold),
        sort_max_age: Number(sortMaxAge),
        sort_min_hits: Number(sortMinHits),
        sort_iou_threshold: Number(sortIouThreshold),
        crossing_hysteresis: Number(crossingHysteresis),
        line_id: lineId.trim() || 'line-1',
        line_start_x: Number(lineStartX),
        line_start_y: Number(lineStartY),
        line_end_x: Number(lineEndX),
        line_end_y: Number(lineEndY),
        camera_id: defaultCameraId ? `${defaultCameraId}` : undefined,
        save_annotated_video: Boolean(saveAnnotatedVideo),
      });
      const job = res.data;
      setActiveJob(job);
      setActiveRunId(job.run_id);
      await refreshLibraryAndJobs();
    } catch (err) {
      setLaunchError(err);
    } finally {
      setLaunching(false);
    }
  };

  const handleCancelJob = async () => {
    if (!activeJob?.run_id) return;
    try {
      const res = await cancelAnalysisJob(client, activeJob.run_id);
      setActiveJob(res.data);
      await refreshLibraryAndJobs();
    } catch (err) {
      setLaunchError(err);
    }
  };

  const handleUploadAnnotation = async (payload) => {
    if (!selectedVideo) return;
    setUploadingGt(true);
    setEvalError(null);
    try {
      await uploadVideoAnnotation(client, selectedVideo.id, payload);
      const listRes = await fetchVideoAnnotations(client, selectedVideo.id);
      setAnnotations(listRes.data || []);
      await refreshLibraryAndJobs();
      if (activeRunId) await loadRunArtifacts(activeRunId);
    } catch (err) {
      setEvalError(err);
    } finally {
      setUploadingGt(false);
    }
  };

  const handleEvaluateRun = async (evalReq) => {
    if (!activeRunId) return;
    setEvaluating(true);
    setEvalError(null);
    try {
      await evaluateAnalysisRun(client, activeRunId, evalReq);
      await loadRunArtifacts(activeRunId);
      if (compareIds.includes(activeRunId) && compareIds.length >= 2) {
        const cmpRes = await fetchRunComparison(client, compareIds);
        setCompareData(cmpRes.data);
      }
    } catch (err) {
      setEvalError(err);
    } finally {
      setEvaluating(false);
    }
  };

  const toggleCompareRun = async (runId) => {
    const next = compareIds.includes(runId)
      ? compareIds.filter((id) => id !== runId)
      : [...compareIds, runId];
    setCompareIds(next);
    if (next.length >= 2) {
      setCompareLoading(true);
      setCompareError(null);
      try {
        const res = await fetchRunComparison(client, next);
        setCompareData(res.data);
      } catch (err) {
        setCompareError(err);
      } finally {
        setCompareLoading(false);
      }
    } else {
      setCompareData(null);
    }
  };

  const applyRunConfig = (job) => {
    const cfg = job?.effective_config || {};
    if (job?.video_id) setSelectedVideoId(job.video_id);
    if (cfg.device) setDevice(cfg.device);
    if (cfg.confidence_threshold !== undefined) setConfidenceThreshold(cfg.confidence_threshold);
    if (cfg.iou_threshold !== undefined) setIouThreshold(cfg.iou_threshold);
    if (cfg.sort_max_age !== undefined) setSortMaxAge(cfg.sort_max_age);
    if (cfg.sort_min_hits !== undefined) setSortMinHits(cfg.sort_min_hits);
    if (cfg.sort_iou_threshold !== undefined) setSortIouThreshold(cfg.sort_iou_threshold);
    if (cfg.crossing_hysteresis !== undefined) setCrossingHysteresis(cfg.crossing_hysteresis);
    if (cfg.line_id) setLineId(cfg.line_id);
    if (Array.isArray(cfg.line_start)) {
      setLineStartX(cfg.line_start[0]);
      setLineStartY(cfg.line_start[1]);
    }
    if (Array.isArray(cfg.line_end)) {
      setLineEndX(cfg.line_end[0]);
      setLineEndY(cfg.line_end[1]);
    }
  };

  const streamUrl = selectedVideo ? resolveBackendAssetUrl(effectiveApiBaseUrl, selectedVideo.stream_url) : '';
  const annotatedVideoUrl =
    activeJob?.video_id === selectedVideo?.id && activeJob?.annotated_video_url
      ? resolveBackendAssetUrl(effectiveApiBaseUrl, activeJob.annotated_video_url)
      : '';
  const activeOverlays =
    overlaysData && selectedVideo && overlaysData.video_id === selectedVideo.id
      ? overlaysData
      : null;

  const isJobActive = activeJob?.status === 'queued' || activeJob?.status === 'running';
  const availableDevices = libraryData?.available_openvino_devices?.length
    ? libraryData.available_openvino_devices
    : ['CPU'];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.95rem' }}>
      {libError ? <ErrorBanner error={libError} onRetry={refreshLibraryAndJobs} /> : null}

      {/* Sections 1 & 2: Video Library & Multi-Video Upload */}
      <div className={ui.grid2Asymmetric}>
        <Panel
          title="1. Video Library"
          subtitle="Select a built-in or uploaded MP4 video source for preview and pipeline evaluation"
          icon={Film}
          noBodyPadding
          action={
            <button type="button" className={ui.btnSecondary} style={{ height: '30px' }} onClick={refreshLibraryAndJobs}>
              <RefreshCw size={13} />
              <span>Refresh</span>
            </button>
          }
        >
          {loadingLib && !libraryData ? (
            <div style={{ padding: '0.9rem' }}>
              <LoadingSkeleton rows={4} height={26} />
            </div>
          ) : videos.length === 0 ? (
            <EmptyState title="No registered videos" message="Upload an H.264 MP4 test video to begin." />
          ) : (
            <div className={ui.tableWrap}>
              <table className={ui.table}>
                <thead>
                  <tr>
                    <th>Video</th>
                    <th>Spec</th>
                    <th>Duration</th>
                    <th>Ground Truth</th>
                    <th>Runs</th>
                    <th>Select</th>
                  </tr>
                </thead>
                <tbody>
                  {videos.map((v) => {
                    const isSelected = selectedVideo?.id === v.id;
                    return (
                      <tr
                        key={v.id}
                        className={ui.clickableRow}
                        onClick={() => setSelectedVideoId(v.id)}
                        style={
                          isSelected
                            ? {
                                backgroundColor: 'var(--accent-primary-soft)',
                                outline: '1px solid var(--border-focus)',
                              }
                            : undefined
                        }
                      >
                        <td>
                          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.12rem' }}>
                            <strong style={{ color: 'var(--text-primary)' }}>{v.display_name}</strong>
                            <span className="mono" style={{ fontSize: '0.71rem', color: 'var(--text-muted)' }}>
                              {v.original_filename} · {formatBytes(v.file_size_bytes)} · {v.storage_scope}
                            </span>
                          </div>
                        </td>
                        <td className="mono tabular" style={{ fontSize: '0.74rem' }}>
                          {v.resolution} · {v.video_codec.toUpperCase()} · {Number(v.fps).toFixed(2)} fps ({v.total_frames}f)
                        </td>
                        <td className="mono tabular">{formatHmsTime(v.duration_seconds)}</td>
                        <td>
                          <StatusBadge variant={v.has_ground_truth ? 'success' : 'neutral'}>
                            {v.has_ground_truth ? `GT Ready (${v.annotation_count})` : 'No GT'}
                          </StatusBadge>
                        </td>
                        <td className="mono tabular">{v.runs_count}</td>
                        <td>
                          <button
                            type="button"
                            className={isSelected ? ui.btnPrimary : ui.btnSecondary}
                            style={{ height: '27px', padding: '0 0.65rem', fontSize: '0.73rem' }}
                            onClick={(e) => {
                              e.stopPropagation();
                              setSelectedVideoId(v.id);
                            }}
                          >
                            <span>{isSelected ? 'Selected' : 'Select'}</span>
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </Panel>

        <Panel
          title="2. Upload Test Video"
          subtitle={`MP4 / MOV / MKV / AVI / WEBM up to ${libraryData?.max_upload_size_mb ?? 250} MB · verified & normalized for H.264 playback`}
          icon={Upload}
        >
          <form onSubmit={handleUploadSubmit} style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
            {uploadError ? <ErrorBanner error={uploadError} /> : null}
            <div className={ui.fieldGroup}>
              <label className={ui.fieldLabel} htmlFor="upload-display-name">Display Name (Optional)</label>
              <input
                id="upload-display-name"
                className={ui.inputControl}
                placeholder="e.g. Intersection Morning Clip"
                value={uploadDisplayName}
                onChange={(e) => setUploadDisplayName(e.target.value)}
              />
            </div>
            <div className={ui.fieldGroup}>
              <label className={ui.fieldLabel} htmlFor="upload-video-file">Video File (.mp4, .mov, .mkv, .avi, .webm)</label>
              <input
                ref={fileInputRef}
                id="upload-video-file"
                type="file"
                accept=".mp4,.m4v,.mov,.mkv,.avi,.webm,video/*"
                onChange={(e) => {
                  setUploadFile(e.target.files?.[0] || null);
                  setUploadError(null);
                }}
                style={{ fontSize: '0.8rem' }}
              />
            </div>
            {uploading ? (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.28rem' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.73rem' }}>
                  <span>Uploading & probing video...</span>
                  <span className="mono tabular">{uploadPercent}%</span>
                </div>
                <div style={{ height: '7px', borderRadius: '999px', background: 'var(--bg-input)', overflow: 'hidden' }}>
                  <div style={{ width: `${uploadPercent}%`, height: '100%', background: 'var(--accent-primary)' }} />
                </div>
              </div>
            ) : null}
            <button type="submit" className={ui.btnPrimary} disabled={uploading || !uploadFile}>
              <Upload size={14} />
              <span>{uploading ? 'Validating & Saving...' : 'Upload & Register Video'}</span>
            </button>
          </form>
        </Panel>
      </div>

      {/* Sections 3 & 4: Finite Video Preview (+ Overlays) & Pipeline Analysis Configuration */}
      <div className={ui.gridLiveSplit}>
        <Panel
          title="3. Video Preview & Detection Overlays"
          subtitle={
            selectedVideo
              ? `${selectedVideo.display_name} · ${selectedVideo.resolution} · ${selectedVideo.video_codec.toUpperCase()} · ${formatHmsTime(selectedVideo.duration_seconds)}`
              : 'Select a video from the library'
          }
          icon={Video}
          action={
            activeJob?.run_id && activeJob?.video_id === selectedVideo?.id ? (
              <RunStatusBadge status={activeJob.status} />
            ) : null
          }
        >
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.8rem' }}>
            <FiniteVideoPlayer
              video={selectedVideo}
              streamUrl={streamUrl}
              annotatedVideoUrl={annotatedVideoUrl}
              overlaysData={activeOverlays}
              jobStatus={activeJob?.video_id === selectedVideo?.id ? activeJob?.status : null}
            />
            {selectedVideo ? (
              <div className={ui.kvGrid}>
                <div className={ui.kvItem}>
                  <span className={ui.kvLabel}>Codec / Container</span>
                  <span className={`${ui.kvVal} mono`}>
                    {selectedVideo.video_codec.toUpperCase()} ({selectedVideo.container_format})
                  </span>
                </div>
                <div className={ui.kvItem}>
                  <span className={ui.kvLabel}>Resolution / FPS</span>
                  <span className={`${ui.kvVal} mono tabular`}>
                    {selectedVideo.resolution} @ {Number(selectedVideo.fps).toFixed(2)} fps ({selectedVideo.total_frames} frames)
                  </span>
                </div>
                <div className={ui.kvItem}>
                  <span className={ui.kvLabel}>Duration / Size</span>
                  <span className={`${ui.kvVal} mono tabular`}>
                    {formatHmsTime(selectedVideo.duration_seconds)} · {formatBytes(selectedVideo.file_size_bytes)}
                  </span>
                </div>
                <div className={ui.kvItem}>
                  <span className={ui.kvLabel}>Eligibility</span>
                  <span className={ui.kvVal}>
                    {selectedVideo.is_eligible ? 'Eligible (H.264 Validated)' : selectedVideo.ineligibility_reason}
                  </span>
                </div>
              </div>
            ) : null}
          </div>
        </Panel>

        <Panel
          title="4. Analysis Configuration"
          subtitle="Runs existing YOLO26s + SORT + LineCounter + YOLO11n-seg + MobileNetV3"
          icon={SlidersHorizontal}
        >
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.72rem' }}>
            {launchError ? <ErrorBanner error={launchError} /> : null}

            <div className={ui.grid2}>
              <div className={ui.fieldGroup}>
                <label className={ui.fieldLabel} htmlFor="cfg-device">OpenVINO Device</label>
                <select
                  id="cfg-device"
                  className={ui.selectControl}
                  value={device}
                  onChange={(e) => setDevice(e.target.value)}
                >
                  {availableDevices.map((d) => (
                    <option key={d} value={d}>{d}</option>
                  ))}
                </select>
              </div>
              <div className={ui.fieldGroup}>
                <label className={ui.fieldLabel} htmlFor="cfg-line-id">Counting Line ID</label>
                <input
                  id="cfg-line-id"
                  className={ui.inputControl}
                  value={lineId}
                  onChange={(e) => setLineId(e.target.value)}
                />
              </div>
            </div>

            <div className={ui.grid2}>
              <div className={ui.fieldGroup}>
                <label className={ui.fieldLabel} htmlFor="cfg-conf">Detection Conf (0..1]</label>
                <input
                  id="cfg-conf"
                  type="number"
                  min="0.05"
                  max="1"
                  step="0.05"
                  className={ui.inputControl}
                  value={confidenceThreshold}
                  onChange={(e) => setConfidenceThreshold(e.target.value)}
                />
              </div>
              <div className={ui.fieldGroup}>
                <label className={ui.fieldLabel} htmlFor="cfg-iou">NMS IoU (0..1]</label>
                <input
                  id="cfg-iou"
                  type="number"
                  min="0.1"
                  max="1"
                  step="0.05"
                  className={ui.inputControl}
                  value={iouThreshold}
                  onChange={(e) => setIouThreshold(e.target.value)}
                />
              </div>
            </div>

            <div className={ui.grid2}>
              <div className={ui.fieldGroup}>
                <label className={ui.fieldLabel} htmlFor="cfg-max-age">SORT Max Age</label>
                <input
                  id="cfg-max-age"
                  type="number"
                  min="1"
                  max="120"
                  className={ui.inputControl}
                  value={sortMaxAge}
                  onChange={(e) => setSortMaxAge(e.target.value)}
                />
              </div>
              <div className={ui.fieldGroup}>
                <label className={ui.fieldLabel} htmlFor="cfg-min-hits">SORT Min Hits</label>
                <input
                  id="cfg-min-hits"
                  type="number"
                  min="1"
                  max="30"
                  className={ui.inputControl}
                  value={sortMinHits}
                  onChange={(e) => setSortMinHits(e.target.value)}
                />
              </div>
            </div>

            <div className={ui.grid2}>
              <div className={ui.fieldGroup}>
                <label className={ui.fieldLabel} htmlFor="cfg-sort-iou">SORT IoU Threshold</label>
                <input
                  id="cfg-sort-iou"
                  type="number"
                  min="0.05"
                  max="1"
                  step="0.05"
                  className={ui.inputControl}
                  value={sortIouThreshold}
                  onChange={(e) => setSortIouThreshold(e.target.value)}
                />
              </div>
              <div className={ui.fieldGroup}>
                <label className={ui.fieldLabel} htmlFor="cfg-hyst">Crossing Hysteresis</label>
                <input
                  id="cfg-hyst"
                  type="number"
                  min="0"
                  max="100"
                  step="1"
                  className={ui.inputControl}
                  value={crossingHysteresis}
                  onChange={(e) => setCrossingHysteresis(e.target.value)}
                />
              </div>
            </div>

            <div className={ui.grid2}>
              <div className={ui.fieldGroup}>
                <label className={ui.fieldLabel} htmlFor="cfg-lsx">Line Start (X, Y)</label>
                <div style={{ display: 'flex', gap: '0.35rem' }}>
                  <input id="cfg-lsx" type="number" className={ui.inputControl} value={lineStartX} onChange={(e) => setLineStartX(e.target.value)} />
                  <input aria-label="Line Start Y" type="number" className={ui.inputControl} value={lineStartY} onChange={(e) => setLineStartY(e.target.value)} />
                </div>
              </div>
              <div className={ui.fieldGroup}>
                <label className={ui.fieldLabel} htmlFor="cfg-lex">Line End (X, Y)</label>
                <div style={{ display: 'flex', gap: '0.35rem' }}>
                  <input id="cfg-lex" type="number" className={ui.inputControl} value={lineEndX} onChange={(e) => setLineEndX(e.target.value)} />
                  <input aria-label="Line End Y" type="number" className={ui.inputControl} value={lineEndY} onChange={(e) => setLineEndY(e.target.value)} />
                </div>
              </div>
            </div>

            <label style={{ display: 'flex', alignItems: 'center', gap: '0.45rem', fontSize: '0.78rem', cursor: 'pointer' }}>
              <input
                type="checkbox"
                checked={saveAnnotatedVideo}
                onChange={(e) => setSaveAnnotatedVideo(e.target.checked)}
              />
              <span>Generate run-scoped annotated MP4 video (source untouched)</span>
            </label>

            <button
              type="button"
              className={ui.btnPrimary}
              disabled={!selectedVideo || !selectedVideo.is_eligible || launching}
              onClick={handleStartAnalysis}
            >
              <Play size={14} />
              <span>{launching ? 'Starting Pipeline Job...' : 'Run Full CV Pipeline'}</span>
            </button>
          </div>
        </Panel>
      </div>

      {/* Section 5: Processing Progress */}
      <Panel
        title="5. Processing Progress"
        subtitle={
          activeJob
            ? `Run #${activeJob.run_id} · Video #${activeJob.video_id} (${activeJob.video_name || 'selected video'})`
            : 'No active or recent Test Lab job selected'
        }
        icon={Activity}
        action={
          activeJob ? (
            <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'center' }}>
              <RunStatusBadge status={activeJob.status} />
              {isJobActive ? (
                <button type="button" className={ui.btnSecondary} style={{ height: '30px' }} onClick={handleCancelJob}>
                  <Square size={12} />
                  <span>Cancel Run</span>
                </button>
              ) : null}
            </div>
          ) : null
        }
      >
        {!activeJob ? (
          <EmptyState
            title="Ready for pipeline analysis"
            message="Configure detection parameters above and click Run Full CV Pipeline to track frame progress."
          />
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.79rem' }}>
              <span className="mono tabular">
                Frames: <strong>{formatNumber(activeJob.processed_frames)}</strong> /{' '}
                {formatNumber(activeJob.total_frames)} (Current index #{activeJob.current_frame})
              </span>
              <span className="mono tabular">
                <strong>{Number(activeJob.completed_percentage || 0).toFixed(1)}%</strong>
              </span>
            </div>
            <div style={{ height: '10px', borderRadius: '999px', background: 'var(--bg-input)', boxShadow: 'var(--neu-inset)', overflow: 'hidden' }}>
              <div
                style={{
                  width: `${Math.min(100, Number(activeJob.completed_percentage || 0))}%`,
                  height: '100%',
                  background:
                    activeJob.status === 'failed'
                      ? 'var(--status-danger)'
                      : activeJob.status === 'cancelled'
                        ? 'var(--text-muted)'
                        : 'var(--accent-primary)',
                  transition: 'width 240ms ease',
                }}
              />
            </div>

            <div className={ui.grid4}>
              <div className={ui.kvItem}>
                <span className={ui.kvLabel}>Processing FPS</span>
                <span className={`${ui.kvVal} mono tabular`}>
                  {Number(activeJob.processing_fps || 0).toFixed(2)} fps
                </span>
              </div>
              <div className={ui.kvItem}>
                <span className={ui.kvLabel}>Elapsed Time</span>
                <span className={`${ui.kvVal} mono tabular`}>
                  {Number(activeJob.elapsed_seconds || 0).toFixed(1)}s
                </span>
              </div>
              <div className={ui.kvItem}>
                <span className={ui.kvLabel}>Estimated Remaining</span>
                <span className={`${ui.kvVal} mono tabular`}>
                  {activeJob.status === 'completed'
                    ? '0.0s'
                    : activeJob.eta_seconds !== null && activeJob.eta_seconds !== undefined
                      ? `${Number(activeJob.eta_seconds).toFixed(1)}s`
                      : 'Pending stable rate'}
                </span>
              </div>
              <div className={ui.kvItem}>
                <span className={ui.kvLabel}>Crossings Generated</span>
                <span className={`${ui.kvVal} mono tabular`}>
                  {formatNumber(activeJob.crossing_events_generated)}
                </span>
              </div>
            </div>

            {activeJob.last_error ? (
              <div className={ui.errorBanner}>
                <div className={ui.errorTextWrap}>
                  <div className={ui.errorTitle}>Run Notice</div>
                  <div className={ui.errorSub}>{activeJob.last_error}</div>
                </div>
              </div>
            ) : null}
          </div>
        )}
      </Panel>

      {/* Section 6: Detection, Tracking, Crossing & Color Results */}
      <VideoTestLabResults
        resultsData={resultsData}
        effectiveApiBaseUrl={effectiveApiBaseUrl}
        timestampMode={timestampMode}
      />

      {/* Section 7: Labelled Ground-Truth Accuracy Evaluation */}
      <VideoTestLabEvaluation
        selectedVideo={selectedVideo}
        selectedRunId={activeJob?.run_id}
        runStatus={activeJob?.status}
        annotations={annotations}
        annotationSchema={annotationSchema}
        evaluation={resultsData?.evaluation}
        evaluating={evaluating}
        uploadingGt={uploadingGt}
        error={evalError}
        onUploadAnnotation={handleUploadAnnotation}
        onEvaluate={handleEvaluateRun}
      />

      {/* Section 8: Run History & Multi-Run Comparison */}
      <Panel
        title="8. Video Test Lab Run History & Comparison"
        subtitle="Select a run to inspect its results & overlays, re-run its settings, or check 2+ runs to compare"
        icon={Cpu}
        noBodyPadding
      >
        {jobsList.length === 0 ? (
          <EmptyState
            title="No Test Lab runs executed yet"
            message="Start a video analysis job above to record isolated PostgreSQL run results."
          />
        ) : (
          <div className={ui.tableWrap}>
            <table className={ui.table}>
              <thead>
                <tr>
                  <th>Compare</th>
                  <th>Run</th>
                  <th>Video</th>
                  <th>Status</th>
                  <th>Device / Line</th>
                  <th>Frames / FPS</th>
                  <th>Crossings</th>
                  <th>Started</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {jobsList.map((j) => {
                  const isActive = j.run_id === activeRunId;
                  const checked = compareIds.includes(j.run_id);
                  return (
                    <tr
                      key={j.job_uuid}
                      className={ui.clickableRow}
                      onClick={() => {
                        setActiveRunId(j.run_id);
                        setSelectedVideoId(j.video_id);
                      }}
                      style={isActive ? { backgroundColor: 'var(--accent-primary-soft)' } : undefined}
                    >
                      <td onClick={(e) => e.stopPropagation()}>
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => toggleCompareRun(j.run_id)}
                          aria-label={`Compare run ${j.run_id}`}
                        />
                      </td>
                      <td className="mono tabular"><strong>#{j.run_id}</strong></td>
                      <td>{j.video_name || `Video #${j.video_id}`}</td>
                      <td><RunStatusBadge status={j.status} /></td>
                      <td className="mono" style={{ fontSize: '0.73rem' }}>
                        {j.effective_config?.device || 'CPU'} · {j.effective_config?.line_id || 'line-1'}
                      </td>
                      <td className="mono tabular">
                        {formatNumber(j.processed_frames)}/{formatNumber(j.total_frames)} ({Number(j.processing_fps || 0).toFixed(1)} fps)
                      </td>
                      <td className="mono tabular">{formatNumber(j.crossing_events_generated)}</td>
                      <td className="mono tabular" style={{ fontSize: '0.73rem' }}>
                        {formatTimestamp(j.created_at, timestampMode)}
                      </td>
                      <td onClick={(e) => e.stopPropagation()}>
                        <div style={{ display: 'flex', gap: '0.35rem' }}>
                          <button
                            type="button"
                            className={ui.btnSecondary}
                            style={{ height: '26px', padding: '0 0.5rem', fontSize: '0.72rem' }}
                            onClick={() => {
                              setActiveRunId(j.run_id);
                              setSelectedVideoId(j.video_id);
                            }}
                          >
                            <span>Inspect</span>
                          </button>
                          <button
                            type="button"
                            className={ui.btnSecondary}
                            style={{ height: '26px', padding: '0 0.5rem', fontSize: '0.72rem' }}
                            onClick={() => applyRunConfig(j)}
                            title="Load this run's configuration to re-run"
                          >
                            <RotateCcw size={11} />
                            <span>Re-run</span>
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Panel>

      {compareIds.length >= 2 || compareData ? (
        <RunComparisonPanel
          comparisonData={compareData}
          loading={compareLoading}
          error={compareError}
          onClear={() => {
            setCompareIds([]);
            setCompareData(null);
          }}
        />
      ) : null}
    </div>
  );
}
