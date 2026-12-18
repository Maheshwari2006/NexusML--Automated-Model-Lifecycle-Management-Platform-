import React from 'react'

export function Panel({ title, note, actions, children, className = '' }) {
  return (
    <section className={`panel ${className}`}>
      {(title || actions) && (
        <header className="panel-head">
          <div>
            {title && <h2>{title}</h2>}
            {note && <p className="muted">{note}</p>}
          </div>
          {actions && <div className="panel-actions">{actions}</div>}
        </header>
      )}
      {children}
    </section>
  )
}

export function Stat({ label, value, hint, tone }) {
  return (
    <div className={`stat ${tone ? `tone-${tone}` : ''}`}>
      <span className="stat-label">{label}</span>
      <strong className="stat-value">{value}</strong>
      {hint && <span className="stat-hint">{hint}</span>}
    </div>
  )
}

const BADGE_TONE = {
  active: 'good', approved: 'good', stable: 'good', low: 'good', ok: 'good', passed: 'good',
  candidate: 'info', medium: 'warn', warning: 'warn', degraded: 'warn', insufficient_data: 'muted', archived: 'muted',
  rejected: 'bad', drift: 'bad', drift_detected: 'bad', high: 'bad', failed: 'bad',
}

export function Badge({ value, label }) {
  const text = label || String(value).replace(/_/g, ' ')
  return <span className={`badge badge-${BADGE_TONE[value] || 'muted'}`}>{text}</span>
}

export function Button({ children, variant = 'primary', busy = false, ...rest }) {
  return (
    <button className={`btn btn-${variant}`} disabled={busy || rest.disabled} {...rest}>
      {busy ? 'Working…' : children}
    </button>
  )
}

export function Notice({ tone = 'error', children }) {
  if (!children) return null
  return (
    <div className={`notice notice-${tone}`} role={tone === 'error' ? 'alert' : 'status'}>
      {children}
    </div>
  )
}

export function Loading({ children = 'Loading…' }) {
  return <p className="muted">{children}</p>
}

export function Empty({ title, children }) {
  return (
    <div className="empty">
      <strong>{title}</strong>
      {children && <p className="muted">{children}</p>}
    </div>
  )
}

export function Field({ label, hint, children }) {
  return (
    <label className="field">
      <span>{label}</span>
      {children}
      {hint && <small className="muted">{hint}</small>}
    </label>
  )
}

export function ConfusionMatrix({ cm }) {
  if (!cm) return null
  return (
    <table className="matrix" aria-label="Confusion matrix">
      <thead>
        <tr>
          <th />
          <th>Predicted stays</th>
          <th>Predicted leaves</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th>Actually stayed</th>
          <td className="cell-good">{cm.tn}</td>
          <td className="cell-bad">{cm.fp}</td>
        </tr>
        <tr>
          <th>Actually left</th>
          <td className="cell-bad">{cm.fn}</td>
          <td className="cell-good">{cm.tp}</td>
        </tr>
      </tbody>
    </table>
  )
}
