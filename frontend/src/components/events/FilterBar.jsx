import { RotateCcw } from 'lucide-react';
import styles from '../ui/ui.module.css';

const VEHICLE_CLASSES = ['Car', 'Motorcycle', 'Bus', 'Truck'];
const VEHICLE_COLORS = [
  'White',
  'Black',
  'Red',
  'Blue',
  'Grey',
  'Brown',
  'Green',
  'Orange',
  'Pink',
  'Purple',
  'Yellow',
  'Unknown',
];

export function FilterBar({
  filters,
  onChange,
  onReset,
  showClassFilter = true,
  showColorFilter = true,
  showDirectionFilter = true,
  showDateFilters = false,
  showRunIdFilter = false,
}) {
  const handleField = (key, value) => {
    onChange({ ...filters, [key]: value });
  };

  return (
    <div className={styles.filterBar} role="search" aria-label="Analytics filters">
      <div className={styles.fieldGroup}>
        <label htmlFor="flt-camera" className={styles.fieldLabel}>
          Camera ID
        </label>
        <input
          id="flt-camera"
          className={styles.inputControl}
          placeholder="All (e.g. camera-001)"
          value={filters.camera_id || ''}
          onChange={(e) => handleField('camera_id', e.target.value)}
        />
      </div>

      <div className={styles.fieldGroup}>
        <label htmlFor="flt-line" className={styles.fieldLabel}>
          Line ID
        </label>
        <input
          id="flt-line"
          className={styles.inputControl}
          placeholder="All (e.g. line-1)"
          value={filters.line_id || ''}
          onChange={(e) => handleField('line_id', e.target.value)}
        />
      </div>

      {showClassFilter ? (
        <div className={styles.fieldGroup}>
          <label htmlFor="flt-class" className={styles.fieldLabel}>
            Vehicle Class
          </label>
          <select
            id="flt-class"
            className={styles.selectControl}
            value={filters.vehicle_class || ''}
            onChange={(e) => handleField('vehicle_class', e.target.value)}
          >
            <option value="">All Classes</option>
            {VEHICLE_CLASSES.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        </div>
      ) : null}

      {showColorFilter ? (
        <div className={styles.fieldGroup}>
          <label htmlFor="flt-color" className={styles.fieldLabel}>
            Body Color
          </label>
          <select
            id="flt-color"
            className={styles.selectControl}
            value={filters.vehicle_color || ''}
            onChange={(e) => handleField('vehicle_color', e.target.value)}
          >
            <option value="">All Colors</option>
            {VEHICLE_COLORS.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        </div>
      ) : null}

      {showDirectionFilter ? (
        <div className={styles.fieldGroup}>
          <label htmlFor="flt-dir" className={styles.fieldLabel}>
            Direction
          </label>
          <select
            id="flt-dir"
            className={styles.selectControl}
            value={filters.direction || ''}
            onChange={(e) => handleField('direction', e.target.value)}
          >
            <option value="">All Directions</option>
            <option value="A_TO_B">A → B</option>
            <option value="B_TO_A">B → A</option>
          </select>
        </div>
      ) : null}

      {showRunIdFilter ? (
        <div className={styles.fieldGroup} style={{ maxWidth: '125px' }}>
          <label htmlFor="flt-run" className={styles.fieldLabel}>
            Run ID
          </label>
          <input
            id="flt-run"
            type="number"
            min="1"
            className={styles.inputControl}
            placeholder="Any"
            value={filters.run_id || ''}
            onChange={(e) => handleField('run_id', e.target.value)}
          />
        </div>
      ) : null}

      {showDateFilters ? (
        <>
          <div className={styles.fieldGroup}>
            <label htmlFor="flt-start" className={styles.fieldLabel}>
              Start Time (Local)
            </label>
            <input
              id="flt-start"
              type="datetime-local"
              className={styles.inputControl}
              value={filters.start_local || ''}
              onChange={(e) => handleField('start_local', e.target.value)}
            />
          </div>
          <div className={styles.fieldGroup}>
            <label htmlFor="flt-end" className={styles.fieldLabel}>
              End Time (Local)
            </label>
            <input
              id="flt-end"
              type="datetime-local"
              className={styles.inputControl}
              value={filters.end_local || ''}
              onChange={(e) => handleField('end_local', e.target.value)}
            />
          </div>
        </>
      ) : null}

      <button type="button" className={styles.btnSecondary} onClick={onReset}>
        <RotateCcw size={14} />
        <span>Reset</span>
      </button>
    </div>
  );
}
