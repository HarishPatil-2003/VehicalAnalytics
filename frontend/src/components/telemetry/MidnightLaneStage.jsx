import { getColorHex, normalizeVehicleColor } from '../../utils/formatters.js';
import styles from './telemetry.module.css';

/**
 * Lightweight CSS 3D isometric virtual counting lane visual.
 * Stays static when the pipeline and live stream are idle; reflects real crossing metadata.
 */
export function MidnightLaneStage({
  totalCrossings = 0,
  aToB = 0,
  bToA = 0,
  latestEvent = null,
  streamLive = false,
  activeRuns = 0,
}) {
  const isActive = Boolean(streamLive || Number(activeRuns) > 0);
  const bodyColor = normalizeVehicleColor(latestEvent?.vehicle_color);
  const carPaint = bodyColor === 'Unknown' ? '#403DA8' : getColorHex(bodyColor);
  const isReverse = latestEvent?.direction === 'B_TO_A';

  return (
    <div
      className={styles.laneStage}
      data-live={isActive ? 'true' : 'false'}
      aria-label="Virtual counting line telemetry stage"
    >
      <div className={styles.lanePlane} aria-hidden="true">
        <div
          className={styles.virtualLine3d}
          style={!isActive ? { animation: 'none', opacity: 0.72 } : undefined}
        />

        <span className={styles.laneArrowAB}>
          A→B {aToB}
        </span>
        <span className={styles.laneArrowBA}>
          B→A {bToA}
        </span>

        <div
          className={styles.vehicleNode3d}
          style={
            !isActive
              ? {
                  animation: 'none',
                  transform: `translate(-50%, -50%) translateZ(16px) ${isReverse ? 'rotate(180deg)' : ''}`,
                }
              : {
                  transform: `translate(-50%, -50%) translateZ(16px) ${isReverse ? 'rotate(180deg)' : ''}`,
                }
          }
        >
          <svg
            viewBox="0 0 120 62"
            width="88"
            height="46"
            role="img"
            aria-label="Vehicle silhouette"
            style={{ filter: 'drop-shadow(0 6px 10px rgba(0, 0, 0, 0.5))' }}
          >
            <ellipse cx="60" cy="51" rx="46" ry="7" fill="rgba(0,0,0,0.42)" />
            <path
              d="M18 35 L24 22 L42 14 L76 14 L94 23 L103 28 L104 39 L17 39 Z"
              fill={carPaint}
              stroke="#0c131d"
              strokeWidth="2"
            />
            <path
              d="M44 17 L73 17 L86 24 L37 24 Z"
              fill="#0b1522"
              stroke="rgba(0,213,255,0.45)"
              strokeWidth="1.2"
            />
            <circle cx="33" cy="40" r="8" fill="#0e1621" stroke="#9eadbf" strokeWidth="2.5" />
            <circle cx="87" cy="40" r="8" fill="#0e1621" stroke="#9eadbf" strokeWidth="2.5" />
            <rect x="97" y="29" width="6" height="4" rx="1.5" fill="#00d5ff" />
            <rect x="17" y="30" width="4" height="4" rx="1" fill="#ff5864" />
          </svg>
        </div>
      </div>

      <div className={styles.stageCaption}>
        <span>
          <span
            className="mono"
            style={{ color: isActive ? 'var(--status-success)' : 'var(--text-muted)' }}
          >
            {isActive ? '● ACTIVE LANE' : '○ STANDBY'}
          </span>
          {' · '}
          {latestEvent
            ? `Last: ${latestEvent.vehicle_class} (${bodyColor})`
            : `${totalCrossings} logged`}
        </span>
        <span className="mono" style={{ color: 'var(--accent-primary)' }}>
          {latestEvent?.line_id || 'line-1'}
        </span>
      </div>
    </div>
  );
}
