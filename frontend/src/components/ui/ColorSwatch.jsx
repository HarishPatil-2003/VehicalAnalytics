import { getColorHex, normalizeVehicleColor } from '../../utils/formatters.js';
import styles from './ui.module.css';

export function ColorSwatch({ color }) {
  const normalized = normalizeVehicleColor(color);
  const hex = getColorHex(normalized);
  const isUnknown = normalized === 'Unknown';

  return (
    <span
      className={`${styles.swatchChip} ${isUnknown ? styles.swatchUnknown : ''}`}
      title={
        isUnknown
          ? 'Unknown (insufficient or quality-gated painted body mask)'
          : `Classified body color: ${normalized}`
      }
    >
      <span
        className={styles.swatchCircle}
        style={
          isUnknown
            ? { backgroundColor: 'transparent', borderStyle: 'dashed' }
            : { backgroundColor: hex }
        }
        aria-hidden="true"
      />
      <span>{normalized}</span>
    </span>
  );
}
