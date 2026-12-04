import styles from './ui.module.css';

export function Panel({
  title,
  subtitle,
  icon: Icon,
  action,
  children,
  noBodyPadding = false,
  className = '',
}) {
  return (
    <section className={`${styles.panel} ${className}`.trim()}>
      {(title || action) && (
        <header className={styles.panelHeader}>
          <div className={styles.panelTitleGroup}>
            {title && (
              <h2 className={styles.panelTitle}>
                {Icon ? <Icon size={15} aria-hidden="true" /> : null}
                <span>{title}</span>
              </h2>
            )}
            {subtitle ? <p className={styles.panelSubtitle}>{subtitle}</p> : null}
          </div>
          {action ? <div>{action}</div> : null}
        </header>
      )}
      <div className={noBodyPadding ? undefined : styles.panelBody}>{children}</div>
    </section>
  );
}
