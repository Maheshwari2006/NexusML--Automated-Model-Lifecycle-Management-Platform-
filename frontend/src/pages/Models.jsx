import React, { useState } from 'react'
import { api } from '../api.js'
import { useLoad } from '../hooks.js'
import { Badge, Button, Empty, Field, Loading, Notice, Panel } from '../components/ui.jsx'
import { Lines } from '../components/charts.jsx'
import { colors } from '../theme.js'
import { num, when } from '../format.js'

export default function Models({ refreshKey, refresh }) {
  const { data, error, loading } = useLoad(api.versions, refreshKey)
  const [target, setTarget] = useState('')
  const [reason, setReason] = useState('')
  const [confirming, setConfirming] = useState(false)
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState('')
  const [actionError, setActionError] = useState('')

  const versions = data ? data.versions : []
  const ordered = [...versions].sort((a, b) => a.number - b.number)
  const wasActive = new Set(data ? data.activation_history.map((h) => h.version) : [])
  const rollbackTargets = versions.filter((v) => wasActive.has(v.version) && v.version !== (data && data.active))

  const doRollback = async () => {
    setBusy(true)
    setActionError('')
    setMessage('')
    try {
      const res = await api.rollback({ target_version: target || null, reason })
      setMessage(`Rolled back. ${res.active} is now serving predictions.`)
      setConfirming(false)
      setReason('')
      refresh()
    } catch (err) {
      setActionError(err.message)
      setConfirming(false)
    } finally {
      setBusy(false)
    }
  }

  return (
    <>
      <div className="page-head">
        <h1>Model versions</h1>
        <p className="muted">Every trained model is kept. Only one version is active at a time.</p>
      </div>
      <Notice>{error}</Notice>
      {loading && <Loading />}
      {data && versions.length === 0 && <Empty title="No models yet">Start the server once to train the first model.</Empty>}

      {versions.length > 0 && (
        <>
          <Panel title="Lineage" note="Oldest on the left. The active version is outlined.">
            <ol className="lineage">
              {ordered.map((v) => (
                <li key={v.version} className={v.version === data.active ? 'is-active' : ''}>
                  <strong>{v.version}</strong>
                  <Badge value={v.status} />
                  <span className="muted">F1 {num(v.metrics_val && v.metrics_val.f1)}</span>
                </li>
              ))}
            </ol>
          </Panel>

          <div className="grid-2">
            <Panel title="Quality across versions" note="Validation scores">
              <Lines
                labels={ordered.map((v) => v.version)}
                datasets={[
                  { label: 'F1', data: ordered.map((v) => v.metrics_val && v.metrics_val.f1), borderColor: colors.teal, backgroundColor: colors.teal, tension: 0.2 },
                  { label: 'Recall', data: ordered.map((v) => v.metrics_val && v.metrics_val.recall), borderColor: colors.amber, backgroundColor: colors.amber, tension: 0.2 },
                  { label: 'Precision', data: ordered.map((v) => v.metrics_val && v.metrics_val.precision), borderColor: colors.green, backgroundColor: colors.green, tension: 0.2 },
                ]}
              />
            </Panel>

            <Panel title="Roll back" note="Switch serving back to a version that was active before.">
              {rollbackTargets.length === 0 ? (
                <p className="muted">There is no earlier version to return to yet.</p>
              ) : (
                <div className="stack">
                  <Field label="Roll back to">
                    <select value={target} onChange={(e) => { setTarget(e.target.value); setConfirming(false) }}>
                      <option value="">Previously active version</option>
                      {rollbackTargets.map((v) => <option key={v.version} value={v.version}>{v.version}</option>)}
                    </select>
                  </Field>
                  <Field label="Reason (optional)">
                    <input type="text" maxLength={300} value={reason} onChange={(e) => setReason(e.target.value)} />
                  </Field>
                  {!confirming ? (
                    <Button variant="secondary" onClick={() => setConfirming(true)}>Roll back…</Button>
                  ) : (
                    <div className="row">
                      <Button variant="danger" busy={busy} onClick={doRollback}>Confirm roll back</Button>
                      <Button variant="quiet" onClick={() => setConfirming(false)}>Cancel</Button>
                    </div>
                  )}
                </div>
              )}
              <Notice tone="success">{message}</Notice>
              <Notice>{actionError}</Notice>
            </Panel>
          </div>

          <Panel title="Version history">
            <div className="table-wrap">
              <table className="table">
                <thead>
                  <tr><th>Version</th><th>Status</th><th>Source</th><th>Created</th><th>Val F1</th><th>Test F1</th><th>Training rows</th><th>Trees</th></tr>
                </thead>
                <tbody>
                  {versions.map((v) => (
                    <tr key={v.version}>
                      <td><strong>{v.version}</strong></td>
                      <td><Badge value={v.status} /></td>
                      <td>{v.source}</td>
                      <td>{when(v.created_at)}</td>
                      <td>{num(v.metrics_val && v.metrics_val.f1)}</td>
                      <td>{num(v.metrics_test && v.metrics_test.f1)}</td>
                      <td>{v.trained_rows}</td>
                      <td>{v.params && v.params.n_estimators}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Panel>

          <Panel title="Recent registry events">
            <ul className="events">
              {[...data.events].reverse().slice(0, 12).map((e, i) => (
                <li key={i}>
                  <span className="muted">{when(e.at)}</span>
                  <span><strong>{e.version || ''}</strong> {e.type}{e.detail ? `: ${e.detail}` : ''}</span>
                </li>
              ))}
            </ul>
          </Panel>
        </>
      )}
    </>
  )
}
