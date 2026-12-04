import { useEffect, useRef, useState } from 'react';
import { formatNumber } from '../../utils/formatters.js';

/**
 * Smoothly transitions displayed numeric counters on actual data updates.
 * Honors `prefers-reduced-motion` and avoids any continuous idle ticks.
 */
export function AnimatedNumber({ value, formatter = formatNumber }) {
  const hasNumeric = value !== null && value !== undefined && Number.isFinite(Number(value));
  const target = hasNumeric ? Number(value) : null;
  const [displayValue, setDisplayValue] = useState(target);
  const prevRef = useRef(target);

  useEffect(() => {
    if (target === null) {
      prevRef.current = null;
      setDisplayValue(null);
      return undefined;
    }

    const prefersReduced =
      typeof window !== 'undefined' &&
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    const startValue = prevRef.current ?? target;
    if (prefersReduced || startValue === target || typeof window === 'undefined') {
      prevRef.current = target;
      setDisplayValue(target);
      return undefined;
    }

    let frameId = 0;
    const durationMs = 340;
    const startedAt = performance.now();

    const step = (now) => {
      const progress = Math.min(1, (now - startedAt) / durationMs);
      const eased = 1 - Math.pow(1 - progress, 3);
      const next = Math.round(startValue + (target - startValue) * eased);
      setDisplayValue(next);
      if (progress < 1) {
        frameId = window.requestAnimationFrame(step);
      } else {
        prevRef.current = target;
        setDisplayValue(target);
      }
    };

    frameId = window.requestAnimationFrame(step);
    return () => {
      prevRef.current = target;
      window.cancelAnimationFrame(frameId);
    };
  }, [target]);

  if (displayValue === null) {
    return <span>—</span>;
  }

  return <span className="tabular">{formatter(displayValue)}</span>;
}
