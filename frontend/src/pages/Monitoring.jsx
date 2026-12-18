import React, { useState } from 'react'
import { api } from '../api.js'
import { useLoad } from '../hooks.js'
import { Badge, Button, Loading, Notice, Panel, Stat } from '../components/ui.jsx'
import { HorizontalBars } from '../components/charts.jsx'
import { statusColor } from '../theme.js'
import { num, pct, when } from '../format.js'

const DRIFT_TEXT = {
  stable: 'Live inputs look like the training data.',
  warning: 'Some inputs are moving away from the training data. Keep an eye on them.',
  drift_detected: 'Live inputs differ clearly from the training data. Consider retraining.',
  insufficient_data: 'Not enough predictions yet for a reliable drift check.',
  unavailable: 'The active model has no reference data to compare against.',
}

export default function Monitoring({ refreshKey }) {
  const summary = useLoad(api.summary, refreshKey)
  const drift = useLoad(api.drift, refreshKey)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  const downloadReport = async () => {
    setBusy(true)
    setError('')
    try {
      const { blob, filename } = await api.report()
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = filename
      document.body.appendChild(a)
      a.click()
      a.remove()
      URL.revokeObjectURL(url)
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  const s = summary.data
  const d = drift.data
  const features = d && d.features ? d.features : []

  return (
    <>
      <div className="page-head">
        <h1>Monitoring</h1>
        <p className="muted">Traffic, prediction behaviour and data drift for the active model.</p>
      </div>
      <Notice>{summary.error || drift.error}</Notice>
      {(summary.loading || drift.loading) && !s && <Loading />}

      {s && (
        <div className="stats">
          <Stat label="Total predictions" value={s.total_predictions} hint={`${s.predictions_last_24h} in the last 24 hours`} />
          <Stat label="Predicted to leave" value={pct(s.predicted_attrition_rate)} hint="Share of logged predictions" />
          <Stat label="Average response time" value={s.average_latency_ms === null ? '–' : `${s.average_latency_ms} ms`} hint={`Last prediction ${when(s.last_prediction_at)}`} />
          <Stat label="Outcomes recorded" value={s.feedback_labels} hint="Real results used for retraining" />
        </div>
      )}

      {d && (
        <Panel
          title="Data drift"
          note={DRIFT_TEXT[d.status]}
          actions={<Badge value={d.status} />}
        >
          {d.status === 'insufficient_data' && (
            <p className="muted">{d.samples} of {d.required_samples} predictions logged. Drift is only reported once enough real traffic exists, to avoid false alarms.</p>
          )}
          {features.length > 0 && (
            <>
              <HorizontalBars
                labels={features.map((f) => f.feature)}
                values={features.map((f) => f.psi)}
                barColors={features.map((f) => statusColor[f.status])}
                xTitle="Population stability index (higher means more change)"
                guides={[{ label: 'Warning', value: d.thresholds.warning }, { label: 'Drift', value: d.thresholds.drift }]}
              />
              <div className="table-wrap">
                <table className="table compact">
                  <thead><tr><th>Feature</th><th>PSI</th><th>Status</th><th>Training mean</th><th>Live mean</th></tr></thead>
                  <tbody>
                    {features.map((f) => (
                      <tr key={f.feature}>
                        <td>{f.feature}</td>
                        <td>{num(f.psi)}</td>
                        <td><Badge value={f.status} /></td>
                        <td>{f.reference_mean !== undefined ? num(f.reference_mean, 1) : '–'}</td>
                        <td>{f.live_mean !== undefined && f.live_mean !== null ? num(f.live_mean, 1) : '–'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </Panel>
      )}

      <Panel title="Monitoring report" note="A JSON file with activity, drift results, the active model’s scores and recent predictions. A copy is also saved on the server.">
        <Button onClick={downloadReport} busy={busy}>Generate and download report</Button>
        <Notice>{error}</Notice>
      </Panel>

      {s && Object.keys(s.predictions_by_version).length > 0 && (
        <Panel title="Predictions by model version">
          <table className="table compact">
            <thead><tr><th>Version</th><th>Predictions</th></tr></thead>
            <tbody>
              {Object.entries(s.predictions_by_version).map(([v, n]) => <tr key={v}><td>{v}</td><td>{n}</td></tr>)}
            </tbody>
          </table>
        </Panel>
      )}
    </>
  )
}
