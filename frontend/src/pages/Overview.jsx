import React from 'react'
import { api } from '../api.js'
import { useLoad } from '../hooks.js'
import { Badge, Button, ConfusionMatrix, Loading, Notice, Panel, Stat } from '../components/ui.jsx'
import { GroupedBars } from '../components/charts.jsx'
import { colors } from '../theme.js'
import { pct, when } from '../format.js'

const METRICS = ['accuracy', 'precision', 'recall', 'f1']
const LABELS = ['Accuracy', 'Precision', 'Recall', 'F1']

export default function Overview({ refreshKey, goTo }) {
  const versions = useLoad(api.versions, refreshKey)
  const summary = useLoad(api.summary, refreshKey)
  const approval = useLoad(api.approval, refreshKey)

  const error = versions.error || summary.error || approval.error
  const active = versions.data && versions.data.versions.find((v) => v.version === versions.data.active)
  const candidate = approval.data && approval.data.latest_candidate

  const datasets = []
  if (active && active.metrics_val) {
    datasets.push({ label: 'Validation', data: METRICS.map((m) => active.metrics_val[m]), backgroundColor: colors.tealSoft, borderRadius: 3 })
  }
  if (active && active.metrics_test) {
    datasets.push({ label: 'Final test set', data: METRICS.map((m) => active.metrics_test[m]), backgroundColor: colors.teal, borderRadius: 3 })
  }
  const cm = active && (active.metrics_test || active.metrics_val) && (active.metrics_test || active.metrics_val).confusion_matrix

  return (
    <>
      <div className="page-head">
        <h1>Employee attrition prediction</h1>
        <p className="muted">
          Predict who is likely to leave, then watch the model, retrain it when the data moves, and approve new versions
          before they serve traffic.
        </p>
      </div>
      <Notice>{error}</Notice>
      <div className="stats">
        <Stat label="Predictions served" value={summary.data ? summary.data.total_predictions : '–'}
          hint={summary.data ? `${summary.data.predictions_last_24h} in the last 24 hours` : ''} />
        <Stat label="Active model" value={versions.data && versions.data.active ? versions.data.active : '–'}
          hint={active ? `Created ${when(active.created_at)}` : ''} />
        <Stat label="Data drift" value={summary.data ? <Badge value={summary.data.drift_status} /> : '–'}
          hint="Live inputs compared with training data" />
        <Stat label="Candidate model" value={candidate ? candidate.version : 'None'}
          hint={candidate ? `Status: ${candidate.status}` : 'Nothing waiting for review'} />
      </div>

      <div className="grid-2">
        <Panel title="Active model quality" note="Scores for the class “employee leaves”. The final test set is never used to train or choose models.">
          {versions.loading && <Loading />}
          {datasets.length > 0 && <GroupedBars labels={LABELS} datasets={datasets} />}
          {active && active.metrics_val && (
            <table className="table compact">
              <thead><tr><th>Metric</th><th>Validation</th><th>Final test</th></tr></thead>
              <tbody>
                {METRICS.map((m, i) => (
                  <tr key={m}>
                    <td>{LABELS[i]}</td>
                    <td>{pct(active.metrics_val[m])}</td>
                    <td>{active.metrics_test ? pct(active.metrics_test[m]) : '–'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </Panel>
        <Panel title="Where the model is right and wrong" note={active && active.metrics_test ? 'Final test set' : 'Validation set'}>
          {cm ? <ConfusionMatrix cm={cm} /> : <Loading />}
          {summary.data && summary.data.average_probability !== null && (
            <p className="muted spaced">
              Across live predictions the model flags {pct(summary.data.predicted_attrition_rate)} of employees as likely
              to leave, with an average probability of {pct(summary.data.average_probability)}.
            </p>
          )}
        </Panel>
      </div>

      <Panel title="What you can do here">
        <div className="steps">
          <div><strong>Predict</strong><p className="muted">Score one employee and see the probability and risk level.</p><Button variant="quiet" onClick={() => goTo('predict')}>Open predict</Button></div>
          <div><strong>Watch</strong><p className="muted">Check traffic and data drift, and download a report.</p><Button variant="quiet" onClick={() => goTo('monitoring')}>Open monitoring</Button></div>
          <div><strong>Retrain and approve</strong><p className="muted">Train a candidate, compare it with the active model, and promote it only if it passes.</p><Button variant="quiet" onClick={() => goTo('lifecycle')}>Open lifecycle</Button></div>
          <div><strong>Roll back</strong><p className="muted">Return to an earlier version if something goes wrong.</p><Button variant="quiet" onClick={() => goTo('models')}>Open versions</Button></div>
        </div>
      </Panel>
    </>
  )
}
