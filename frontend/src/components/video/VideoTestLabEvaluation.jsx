import { useState } from 'react';
import { CheckCircle2, FileCheck2, ShieldAlert, Upload } from 'lucide-react';
import { Panel } from '../ui/Panel.jsx';
import { ErrorBanner } from '../ui/StateNotice.jsx';
import { StatusBadge } from '../ui/StatusBadge.jsx';
import ui from '../ui/ui.module.css';

function pct(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return '—';
  return `${(Number(val) * 100).toFixed(1)}%`;
}

export function VideoTestLabEvaluation({
  selectedVideo,
  selectedRunId,
  runStatus,
  annotations = [],
  annotationSchema = null,
  evaluation,
  evaluating,
  uploadingGt,
  error,
  onUploadAnnotation,
  onEvaluate,
}) {
  const [gtName, setGtName] = useState('Ground Truth Validation Set');
  const [gtText, setGtText] = useState('');
  const [parseError, setParseError] = useState(null);
  const [iouThreshold, setIouThreshold] = useState(0.5);
  const [frameTolerance, setFrameTolerance] = useState(10);

  const handleJsonFilePick = async (event) => {
    const file = event.target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      setGtText(text);
      const parsed = JSON.parse(text);
      if (parsed.name) setGtName(String(parsed.name));
      setParseError(null);
    } catch {
      setParseError('Selected annotation file is not valid JSON.');
    }
  };

  const handleSubmitGt = async (e) => {
    e.preventDefault();
    setParseError(null);
    if (!gtText.trim()) {
      setParseError('Paste or upload ground-truth JSON matching schema v1.0.');
      return;
    }
    try {
      const parsed = JSON.parse(gtText);
      const payload = {
        name: parsed.name || gtName || 'Ground Truth Validation Set',
        schema_version: parsed.schema_version || '1.0',
        frames: Array.isArray(parsed.frames) ? parsed.frames : [],
        crossings: Array.isArray(parsed.crossings) ? parsed.crossings : [],
      };
      await onUploadAnnotation(payload);
      setGtText('');
    } catch (err) {
      setParseError(err?.message || 'Invalid JSON format.');
    }
  };

  const isEvaluated = Boolean(evaluation?.evaluated);
  const det = evaluation?.detection;
  const trk = evaluation?.tracking;
  const col = evaluation?.color;
  const cross = evaluation?.crossing;

  return (
    <Panel
      title="7. Model Accuracy Evaluation (Ground-Truth Validated)"
      subtitle="Strict separation between operational throughput and genuine labelled ground-truth accuracy"
      icon={FileCheck2}
      action={
        selectedRunId && runStatus === 'completed' ? (
          <button
            type="button"
            className={ui.btnPrimary}
            disabled={evaluating || annotations.length === 0}
            onClick={() =>
              onEvaluate({
                iou_threshold: Number(iouThreshold),
                crossing_frame_tolerance: Number(frameTolerance),
              })
            }
          >
            <CheckCircle2 size={14} />
            <span>{evaluating ? 'Evaluating...' : 'Run Evaluation'}</span>
          </button>
        ) : null
      }
    >
      <div style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem' }}>
        {error ? <ErrorBanner error={error} /> : null}
        {parseError ? (
          <div className={ui.errorBanner} role="alert">
            <div className={ui.errorTextWrap}>
              <div className={ui.errorTitle}>Annotation Input Error</div>
              <div className={ui.errorSub}>{parseError}</div>
            </div>
          </div>
        ) : null}

        {!isEvaluated ? (
          <div className={ui.staleBanner} data-testid="accuracy-unavailable-banner">
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <ShieldAlert size={16} />
              <strong>
                {annotations.length > 0 && selectedRunId
                  ? evaluation?.reason ||
                    'Ground-truth annotations are registered for this video. Click "Run Evaluation" on the completed run.'
                  : 'Accuracy not evaluated — ground-truth annotations unavailable.'}
              </strong>
            </div>
            <span style={{ fontSize: '0.75rem' }}>
              Operational metrics (FPS, detections, tracks, crossings) do not establish model accuracy without annotations.
            </span>
          </div>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem' }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '0.5rem' }}>
              <StatusBadge variant="success">
                Evaluated against "{evaluation.annotation?.name}" (IoU ≥ {evaluation.iou_threshold ?? iouThreshold})
              </StatusBadge>
              <span className="mono" style={{ fontSize: '0.73rem', color: 'var(--text-secondary)' }}>
                {evaluation.annotation?.annotated_frames ?? 0} GT frames · {evaluation.annotation?.annotated_objects ?? 0} objects ·{' '}
                {evaluation.annotation?.annotated_crossings ?? 0} crossings
              </span>
            </div>

            <div className={ui.grid4}>
              <div className={ui.kvItem}>
                <span className={ui.kvLabel}>Detection Metrics</span>
                {det ? (
                  <>
                    <span className={`${ui.kvVal} mono tabular`}>
                      P {pct(det.precision)} · R {pct(det.recall)} · F1 {pct(det.f1_score)}
                    </span>
                    <span style={{ fontSize: '0.71rem', color: 'var(--text-secondary)' }}>
                      mAP@0.5: {pct(det.map_50)} · mAP@0.5:0.95: {pct(det.map_50_95)}
                    </span>
                  </>
                ) : (
                  <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>No bbox labels</span>
                )}
              </div>

              <div className={ui.kvItem}>
                <span className={ui.kvLabel}>Tracking (CLEAR MOT)</span>
                {trk ? (
                  <>
                    <span className={`${ui.kvVal} mono tabular`}>
                      MOTA {pct(trk.mota)} · IDF1 {pct(trk.idf1)}
                    </span>
                    <span style={{ fontSize: '0.71rem', color: 'var(--text-secondary)' }}>
                      ID Switches: {trk.id_switches} · Frag: {trk.track_fragmentation}
                    </span>
                  </>
                ) : (
                  <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>No track_id labels</span>
                )}
              </div>

              <div className={ui.kvItem}>
                <span className={ui.kvLabel}>Color Classification</span>
                {col ? (
                  <>
                    <span className={`${ui.kvVal} mono tabular`}>
                      Acc {pct(col.accuracy)} · Macro-F1 {pct(col.macro_f1)}
                    </span>
                    <span style={{ fontSize: '0.71rem', color: 'var(--text-secondary)' }}>
                      Unknown rate: {pct(col.unknown_prediction_rate)} ({col.matched_samples} matched)
                    </span>
                  </>
                ) : (
                  <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>No color labels</span>
                )}
              </div>

              <div className={ui.kvItem}>
                <span className={ui.kvLabel}>Line Crossings</span>
                {cross ? (
                  <>
                    <span className={`${ui.kvVal} mono tabular`}>
                      TP {cross.tp} · FP {cross.fp} · FN {cross.fn}
                    </span>
                    <span style={{ fontSize: '0.71rem', color: 'var(--text-secondary)' }}>
                      P {pct(cross.precision)} · R {pct(cross.recall)} · Dir Acc {pct(cross.direction_accuracy)}
                    </span>
                  </>
                ) : (
                  <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>No crossing labels</span>
                )}
              </div>
            </div>

            {col?.confusion_matrix ? (
              <details className={ui.disclosure}>
                <summary>
                  <span>Color Confusion Matrix & Per-Class Breakdown</span>
                  <span className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                    {col.matched_samples} samples
                  </span>
                </summary>
                <div className={ui.disclosureBody}>
                  <div className={ui.tableWrap}>
                    <table className={ui.table}>
                      <thead>
                        <tr>
                          <th>GT \ Pred</th>
                          {col.confusion_matrix.pred_labels.map((pl) => (
                            <th key={pl}>{pl}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {col.confusion_matrix.gt_labels.map((gl, rowIdx) => (
                          <tr key={gl}>
                            <td><strong>{gl}</strong></td>
                            {col.confusion_matrix.matrix[rowIdx].map((cnt, colIdx) => (
                              <td key={colIdx} className="mono tabular">{cnt}</td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </details>
            ) : null}
          </div>
        )}

        <details className={ui.disclosure}>
          <summary>
            <span>
              Register / Inspect Ground-Truth Annotations ({annotations.length} attached to{' '}
              {selectedVideo?.display_name || 'selected video'})
            </span>
            <span className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
              JSON Schema v1.0
            </span>
          </summary>
          <div className={ui.disclosureBody}>
            <form onSubmit={handleSubmitGt} style={{ display: 'flex', flexDirection: 'column', gap: '0.7rem' }}>
              <div className={ui.grid3}>
                <div className={ui.fieldGroup}>
                  <label className={ui.fieldLabel} htmlFor="gt-name">Annotation Set Name</label>
                  <input
                    id="gt-name"
                    className={ui.inputControl}
                    value={gtName}
                    onChange={(e) => setGtName(e.target.value)}
                  />
                </div>
                <div className={ui.fieldGroup}>
                  <label className={ui.fieldLabel} htmlFor="gt-iou">Evaluation IoU Threshold</label>
                  <input
                    id="gt-iou"
                    type="number"
                    min="0.1"
                    max="0.95"
                    step="0.05"
                    className={ui.inputControl}
                    value={iouThreshold}
                    onChange={(e) => setIouThreshold(e.target.value)}
                  />
                </div>
                <div className={ui.fieldGroup}>
                  <label className={ui.fieldLabel} htmlFor="gt-tol">Crossing Tolerance (Frames)</label>
                  <input
                    id="gt-tol"
                    type="number"
                    min="0"
                    max="120"
                    step="1"
                    className={ui.inputControl}
                    value={frameTolerance}
                    onChange={(e) => setFrameTolerance(e.target.value)}
                  />
                </div>
              </div>

              <div className={ui.fieldGroup}>
                <label className={ui.fieldLabel} htmlFor="gt-file">Load JSON Ground Truth File</label>
                <input
                  id="gt-file"
                  type="file"
                  accept=".json,application/json"
                  onChange={handleJsonFilePick}
                  style={{ fontSize: '0.79rem' }}
                />
              </div>

              <div className={ui.fieldGroup}>
                <label className={ui.fieldLabel} htmlFor="gt-json">Ground-Truth JSON Payload</label>
                <textarea
                  id="gt-json"
                  rows={5}
                  className={ui.inputControl}
                  style={{ height: 'auto', padding: '0.55rem', fontFamily: 'var(--font-mono)', fontSize: '0.74rem' }}
                  placeholder={
                    annotationSchema?.example
                      ? JSON.stringify(annotationSchema.example, null, 2)
                      : '{"schema_version":"1.0","frames":[],"crossings":[]}'
                  }
                  value={gtText}
                  onChange={(e) => setGtText(e.target.value)}
                />
              </div>

              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.5rem' }}>
                <span style={{ fontSize: '0.72rem', color: 'var(--text-secondary)' }}>
                  {annotationSchema?.matching_rules?.crossing ||
                    'Supports per-frame bboxes, optional track_id/color labels, and crossing events.'}
                </span>
                <button
                  type="submit"
                  className={ui.btnSecondary}
                  disabled={!selectedVideo || uploadingGt}
                >
                  <Upload size={13} />
                  <span>{uploadingGt ? 'Saving GT...' : 'Save Ground-Truth JSON'}</span>
                </button>
              </div>
            </form>
          </div>
        </details>
      </div>
    </Panel>
  );
}
