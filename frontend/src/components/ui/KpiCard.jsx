import { AnimatedNumber } from './AnimatedNumber.jsx';
import styles from './ui.module.css';

const TONE_MAP = {
  indigo: styles.toneIndigo,
  blue: styles.toneBlue,
  mint: styles.toneMint,
  amber: styles.toneAmber,
  rose: styles.toneRose,
  neutral: styles.toneNeutral,
};

function inferToneFromAccent(accentColor) {
  const s = String(accentColor || '').toLowerCase();
  if (s.includes('success') || s.includes('mint') || s.includes('249b76')) return 'mint';
  if (s.includes('danger') || s.includes('rose') || s.includes('e76c75')) return 'rose';
  if (s.includes('warning') || s.includes('amber') || s.includes('e8a94a')) return 'amber';
  if (s.includes('info') || s.includes('blue')) return 'blue';
  if (s.includes('border') || s.includes('neutral')) return 'neutral';
  return 'indigo';
}

function MiniSparkline({ points = [], tone = 'indigo' }) {
  if (!Array.isArray(points) || points.length < 2) return null;
  const nums = points.map((v) => Number(v) || 0);
  const max = Math.max(...nums);
  const min = Math.min(...nums);
  const span = max - min || 1;
  const width = 72;
  const height = 24;
  const stepX = width / (nums.length - 1);

  const coords = nums.map((n, i) => {
    const x = Number((i * stepX).toFixed(1));
    const y = Number((height - 3 - ((n - min) / span) * (height - 6)).toFixed(1));
    return `${x},${y}`;
  });

  const strokeColor =
    tone === 'mint'
      ? 'var(--status-success)'
      : tone === 'amber'
        ? 'var(--status-warning)'
        : tone === 'rose'
          ? 'var(--status-danger)'
          : 'var(--accent-primary)';

  return (
    <svg
      className={styles.kpiSparkWrap}
      viewBox={`0 0 ${width} ${height}`}
      aria-hidden="true"
    >
      <polyline
        fill="none"
        stroke={strokeColor}
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
        points={coords.join(' ')}
      />
    </svg>
  );
}

export function KpiCard({
  label,
  value,
  subtitle,
  icon: Icon,
  tone,
  accentColor,
  sparklineData = null,
}) {
  const isPureNumber = typeof value === 'number' && Number.isFinite(value);
  const resolvedTone = tone || inferToneFromAccent(accentColor);
  const iconToneClass = TONE_MAP[resolvedTone] || styles.toneIndigo;

  return (
    <article className={styles.kpiCard}>
      <div className={styles.kpiTop}>
        <span className={styles.kpiLabel}>{label}</span>
        {Icon ? (
          <span className={`${styles.kpiIconBox} ${iconToneClass}`} aria-hidden="true">
            <Icon size={16} strokeWidth={2} />
          </span>
        ) : null}
      </div>
      <div className={styles.kpiMainRow}>
        <div className={styles.kpiValue}>
          {isPureNumber ? <AnimatedNumber value={value} /> : value}
        </div>
        <MiniSparkline points={sparklineData} tone={resolvedTone} />
      </div>
      {subtitle ? <div className={styles.kpiSub}>{subtitle}</div> : null}
    </article>
  );
}
