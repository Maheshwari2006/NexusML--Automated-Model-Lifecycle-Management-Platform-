import React, { useState } from 'react'
import { api } from '../api.js'
import { useLoad } from '../hooks.js'
import { Badge, Button, Empty, Field, Loading, Notice, Panel } from '../components/ui.jsx'
import { num, signed, when } from '../format.js'

const METRICS = ['accuracy', 'precision', 'recall', 'f1']

function Comparison({ report }) {
  const c = report.validation_comparison
  return (
    <table className="table compact">
      <thead><tr><th>Validation metric</th><th>Active {report.active_version}</th><th>Candidate {report.candidate_version}</th><th>Change</th></tr></thead>
      <tbody>
        {METRICS.map((m) => (
          <tr key={m}>
            <td>{m === 'f1' ? 'F1' : m[0].toUpperCase() + m.slice(1)}</td>
            <td>{num(c.active[m])}</td>
            <td>{num(c.candidate[m])}</td>
            <td className={c.delta[m] < 0 ? 'neg' : c.delta[m] > 0 ? 'pos' : ''}>{signed(c.delta[m])}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

export default function Lifecycle({ refreshKey, refresh }) {
  const approval = useLoad(api.approval, refreshKey)
  const latest = useLoad(api.retrainLatest, refreshKey, { emptyOn404: true })
  const evalReport = useLoad(api.evaluationReport, refreshKey, { emptyOn404: true })

  const [params, setParams] = useState({ n_estimators: 300, min_samples_leaf: 2, max_depth: '' })
  const [flags, setFlags] = useState({ only_if_drift: false, auto_evaluate: false, auto_promote: false })
  const [busy, setBusy] = useState('')
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')

  const run = async (name, fn, success) => {
    setBusy(name)
    setError('')
    setMessage('')
    try {
      const res = await fn()
      setMessage(typeof success === 'function' ? success(res) : success)
      refresh()
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy('')
    }
  }

  const retrain = () => {
    const body = { n_estimators: Number(params.n_estimators), min_samples_leaf: Number(params.min_samples_leaf), ...flags }
    if (params.max_depth !== '') body.max_depth = Number(params.max_depth)
    return run('retrain', () => api.retrain(body), (r) =>
      r.status === 'skipped' ? r.reason : `Candidate ${r.candidate_version} trained. Status: ${r.status.replace(/_/g, ' ')}.`)
  }

  const a = approval.data
  const candidate = a && a.latest_candidate
  const report = evalReport.data
  const retrainReport = latest.data
  const canPromote = candidate && candidate.status === 'approved'

  return (
    <>
      <div className="page-head">
        <h1>Retrain and approve</h1>
        <p className="muted">
          Train a candidate, check it against thresholds and the active model, then promote it only if it passes.
          The active model never changes until you promote an approved candidate.
        </p>
      </div>
      <Notice tone="success">{message}</Notice>
      <Notice>{error || approval.error}</Notice>

      <div className="grid-2">
        <Panel title="1. Retrain" note="Trains on the training split plus any recorded real outcomes.">
          <div className="form-grid">
            <Field label="Trees"><input type="number" min="10" max="1000" value={params.n_estimators} onChange={(e) => setParams({ ...params, n_estimators: e.target.value })} /></Field>
            <Field label="Min samples per leaf"><input type="number" min="1" max="50" value={params.min_samples_leaf} onChange={(e) => setParams({ ...params, min_samples_leaf: e.target.value })} /></Field>
            <Field label="Max depth" hint="Leave empty for no limit"><input type="number" min="1" max="50" value={params.max_depth} onChange={(e) => setParams({ ...params, max_depth: e.target.value })} /></Field>
          </div>
          <div className="checks">
            <label><input type="checkbox" checked={flags.only_if_drift} onChange={(e) => setFlags({ ...flags, only_if_drift: e.target.checked })} /> Only if drift is detected</label>
            <label><input type="checkbox" checked={flags.auto_evaluate} onChange={(e) => setFlags({ ...flags, auto_evaluate: e.target.checked })} /> Evaluate right after training</label>
            <label><input type="checkbox" checked={flags.auto_promote} onChange={(e) => setFlags({ ...flags, auto_promote: e.target.checked })} /> Promote automatically if approved</label>
          </div>
          <Button onClick={retrain} busy={busy === 'retrain'}>Train candidate</Button>
        </Panel>

        <Panel title="Latest retraining run">
          {latest.loading && <Loading />}
          {!latest.loading && !retrainReport && <Empty title="No retraining yet">Train a candidate to compare it with the active model.</Empty>}
          {retrainReport && (
            <>
              <p className="muted">
                {retrainReport.candidate_version} trained {when(retrainReport.created_at)} on {retrainReport.data.base_train_rows} rows
                plus {retrainReport.data.feedback_rows_added} recorded outcomes. The {retrainReport.data.test_rows_untouched}-row test set was not touched.
              </p>
              <Comparison report={retrainReport} />
            </>
          )}
        </Panel>
      </div>

      <Panel
        title="2. Evaluate and approve"
        note="A candidate is approved only if it meets every threshold, beats the active model on the primary metric, and does not regress elsewhere."
        actions={candidate && <Badge value={candidate.status} label={`${candidate.version} ${candidate.status}`} />}
      >
        {a && (
          <div className="thresholds">
            <span>Min accuracy <strong>{a.thresholds.min_accuracy}</strong></span>
            <span>Min precision <strong>{a.thresholds.min_precision}</strong></span>
            <span>Min recall <strong>{a.thresholds.min_recall}</strong></span>
            <span>Min F1 <strong>{a.thresholds.min_f1}</strong></span>
            <span>Primary metric <strong>{a.thresholds.primary_metric}</strong></span>
            <span>Max regression <strong>{a.thresholds.max_metric_regression}</strong></span>
          </div>
        )}
        <div className="row spaced">
          <Button onClick={() => run('evaluate', () => api.evaluate({}), (r) => `${r.version} was ${r.decision}.`)} busy={busy === 'evaluate'} disabled={!candidate}>
            Evaluate latest candidate
          </Button>
          <Button variant="secondary" disabled={!canPromote} busy={busy === 'promote'}
            onClick={() => run('promote', () => api.promote({ version: candidate.version }), (r) => `${r.promoted} is now active. ${r.previous_active} is kept for rollback.`)}>
            Promote {candidate ? candidate.version : ''}
          </Button>
        </div>
        {!candidate && <p className="muted">There is no candidate yet. Train one first.</p>}

        {report && (
          <div className="decision">
            <div className="decision-head">
              <strong>{report.version}</strong>
              <Badge value={report.decision} />
              <span className="muted">decided {when(report.decided_at)} by {report.decided_by}</span>
            </div>
            <ul className="checklist">
              {report.checks.map((c) => (
                <li key={c.name} className={c.passed ? 'ok' : 'no'}>
                  <Badge value={c.passed ? 'passed' : 'failed'} />
                  <span>{c.detail}{c.actual !== undefined && <em> Got {c.actual}, needs {c.required}.</em>}</span>
                </li>
              ))}
            </ul>
            <p className="muted">
              Final test set scores (reporting only, not used for the decision): candidate F1 {num(report.final_test_reporting_only.candidate.f1)}
              {report.final_test_reporting_only.active ? `, active F1 ${num(report.final_test_reporting_only.active.f1)}` : ''}.
            </p>
          </div>
        )}
      </Panel>

      <Panel title="Approval history" note="Every decision is recorded.">
        {a && a.history.length === 0 && <p className="muted">No candidate has been evaluated yet.</p>}
        {a && a.history.length > 0 && (
          <div className="table-wrap">
            <table className="table">
              <thead><tr><th>Version</th><th>Decision</th><th>When</th><th>By</th><th>Reasons</th></tr></thead>
              <tbody>
                {a.history.map((h) => (
                  <tr key={h.version}>
                    <td><strong>{h.version}</strong></td>
                    <td><Badge value={h.decision} /></td>
                    <td>{when(h.decided_at)}</td>
                    <td>{h.decided_by}</td>
                    <td>{h.reasons.length ? h.reasons.join('; ') : 'All checks passed'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>
    </>
  )
}
