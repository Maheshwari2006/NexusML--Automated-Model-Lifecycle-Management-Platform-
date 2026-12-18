import React, { useState } from 'react'
import { api } from '../api.js'
import { Badge, Button, Field, Notice, Panel } from '../components/ui.jsx'
import { pct } from '../format.js'

const NUMBER_FIELDS = [
  { name: 'Age', label: 'Age', min: 18, max: 65 },
  { name: 'MonthlyIncome', label: 'Monthly income', min: 1000, max: 30000, hint: 'Same currency as the training data' },
  { name: 'DistanceFromHome', label: 'Distance from home (km)', min: 1, max: 50 },
  { name: 'TotalWorkingYears', label: 'Total working years', min: 0, max: 45 },
  { name: 'YearsAtCompany', label: 'Years at company', min: 0, max: 40 },
  { name: 'NumCompaniesWorked', label: 'Companies worked for', min: 0, max: 10 },
  { name: 'JobSatisfaction', label: 'Job satisfaction (1 low, 4 high)', min: 1, max: 4 },
  { name: 'WorkLifeBalance', label: 'Work-life balance (1 poor, 4 excellent)', min: 1, max: 4 },
]
const SELECT_FIELDS = [
  { name: 'Department', label: 'Department', options: ['Sales', 'Research & Development', 'Human Resources'] },
  { name: 'BusinessTravel', label: 'Business travel', options: ['Non-Travel', 'Travel_Rarely', 'Travel_Frequently'] },
  { name: 'MaritalStatus', label: 'Marital status', options: ['Single', 'Married', 'Divorced'] },
  { name: 'OverTime', label: 'Works overtime', options: ['No', 'Yes'] },
]
const START = {
  Age: 34, MonthlyIncome: 6500, DistanceFromHome: 8, TotalWorkingYears: 10, YearsAtCompany: 5, NumCompaniesWorked: 2,
  JobSatisfaction: 3, WorkLifeBalance: 3, Department: 'Research & Development', BusinessTravel: 'Travel_Rarely',
  MaritalStatus: 'Married', OverTime: 'No',
}

export default function Predict({ refresh }) {
  const [form, setForm] = useState(START)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)
  const [fbMessage, setFbMessage] = useState('')
  const [fbError, setFbError] = useState('')

  const set = (name, value) => setForm((f) => ({ ...f, [name]: value }))

  const submit = async (e) => {
    e.preventDefault()
    setBusy(true)
    setError('')
    setFbMessage('')
    setFbError('')
    const payload = { ...form }
    NUMBER_FIELDS.forEach((f) => {
      payload[f.name] = Number(form[f.name])
    })
    try {
      setResult(await api.predict(payload))
      refresh()
    } catch (err) {
      setResult(null)
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  const sendFeedback = async (outcome) => {
    setFbError('')
    setFbMessage('')
    try {
      await api.feedback({ prediction_id: result.prediction_id, actual_attrition: outcome })
      setFbMessage('Saved. This outcome will be used in the next retraining run.')
      refresh()
    } catch (err) {
      setFbError(err.message)
    }
  }

  return (
    <>
      <div className="page-head">
        <h1>Predict attrition</h1>
        <p className="muted">Enter an employee’s details. Every prediction is logged for monitoring.</p>
      </div>
      <div className="grid-predict">
        <Panel title="Employee details">
          <form onSubmit={submit} className="form-grid">
            {NUMBER_FIELDS.map((f) => (
              <Field key={f.name} label={f.label} hint={f.hint}>
                <input type="number" required min={f.min} max={f.max} step="1" value={form[f.name]}
                  onChange={(e) => set(f.name, e.target.value)} />
              </Field>
            ))}
            {SELECT_FIELDS.map((f) => (
              <Field key={f.name} label={f.label}>
                <select value={form[f.name]} onChange={(e) => set(f.name, e.target.value)}>
                  {f.options.map((o) => <option key={o} value={o}>{o.replace(/_/g, ' ')}</option>)}
                </select>
              </Field>
            ))}
            <div className="form-actions">
              <Button type="submit" busy={busy}>Predict attrition</Button>
            </div>
          </form>
          <Notice>{error}</Notice>
        </Panel>

        <Panel title="Result">
          {!result && <p className="muted">The prediction will appear here.</p>}
          {result && (
            <div className="result">
              <div className="result-head">
                <Badge value={result.risk_level} label={`${result.risk_level} risk`} />
                <strong>{result.prediction === 'Yes' ? 'Likely to leave' : 'Likely to stay'}</strong>
              </div>
              <div className="meter" role="img" aria-label={`Probability of leaving ${pct(result.attrition_probability)}`}>
                <div className={`meter-fill meter-${result.risk_level}`} style={{ width: `${Math.round(result.attrition_probability * 100)}%` }} />
              </div>
              <p className="result-number">{pct(result.attrition_probability)} chance of leaving</p>
              <p className="muted">Scored by model {result.model_version}, prediction #{result.prediction_id}</p>

              <div className="feedback">
                <strong>What actually happened?</strong>
                <p className="muted">Recording the real outcome improves future retraining. Needs the admin key.</p>
                <div className="row">
                  <Button variant="secondary" onClick={() => sendFeedback('No')}>Employee stayed</Button>
                  <Button variant="secondary" onClick={() => sendFeedback('Yes')}>Employee left</Button>
                </div>
                <Notice tone="success">{fbMessage}</Notice>
                <Notice>{fbError}</Notice>
              </div>
            </div>
          )}
        </Panel>
      </div>
    </>
  )
}
