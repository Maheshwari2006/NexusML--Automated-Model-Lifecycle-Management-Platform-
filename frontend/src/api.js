// Single place for network calls. The admin key lives in memory only (never localStorage).
let adminKey = ''

export const setAdminKey = (key) => {
  adminKey = key.trim()
}
export const hasAdminKey = () => adminKey.length > 0

export class ApiError extends Error {
  constructor(message, status) {
    super(message)
    this.status = status
  }
}

function describe(data, status) {
  if (!data) return `Request failed (${status}).`
  if (Array.isArray(data.errors) && data.errors.length) {
    return data.errors.map((e) => `${e.field}: ${e.message}`).join('; ')
  }
  return typeof data.detail === 'string' ? data.detail : `Request failed (${status}).`
}

async function request(path, { method = 'GET', body, admin = false, blob = false } = {}) {
  const headers = {}
  if (body !== undefined) headers['Content-Type'] = 'application/json'
  if (admin) {
    if (!adminKey) throw new ApiError('Enter the admin key (top right) to run this action.', 401)
    headers['X-API-Key'] = adminKey
  }
  let res
  try {
    res = await fetch(path, { method, headers, body: body !== undefined ? JSON.stringify(body) : undefined })
  } catch {
    throw new ApiError('Cannot reach the API. Is the server running?', 0)
  }
  if (!res.ok) {
    let data = null
    try {
      data = await res.json()
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(describe(data, res.status), res.status)
  }
  if (blob) {
    const disposition = res.headers.get('content-disposition') || ''
    const match = /filename="?([^";]+)"?/.exec(disposition)
    return { blob: await res.blob(), filename: match ? match[1] : 'report.json' }
  }
  return res.json()
}

export const api = {
  health: () => request('/health'),
  predict: (payload) => request('/predict', { method: 'POST', body: payload }),
  feedback: (payload) => request('/feedback', { method: 'POST', body: payload, admin: true }),
  versions: () => request('/models/versions'),
  rollback: (body) => request('/models/rollback', { method: 'POST', body, admin: true }),
  promote: (body) => request('/models/promote', { method: 'POST', body, admin: true }),
  summary: () => request('/monitoring/summary'),
  drift: () => request('/monitoring/drift'),
  report: () => request('/monitoring/report', { method: 'POST', blob: true }),
  retrain: (body) => request('/retraining/run', { method: 'POST', body, admin: true }),
  retrainLatest: () => request('/retraining/latest'),
  evaluate: (body) => request('/evaluation/run', { method: 'POST', body, admin: true }),
  evaluationReport: () => request('/evaluation/report'),
  approval: () => request('/evaluation/approval'),
}
