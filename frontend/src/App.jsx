import React, { useState } from 'react'
import AdminKey from './components/AdminKey.jsx'
import Overview from './pages/Overview.jsx'
import Predict from './pages/Predict.jsx'
import Models from './pages/Models.jsx'
import Monitoring from './pages/Monitoring.jsx'
import Lifecycle from './pages/Lifecycle.jsx'
import { Badge } from './components/ui.jsx'
import { useLoad } from './hooks.js'
import { api } from './api.js'

const PAGES = [
  { id: 'overview', label: 'Overview', Component: Overview },
  { id: 'predict', label: 'Predict', Component: Predict },
  { id: 'models', label: 'Model versions', Component: Models },
  { id: 'monitoring', label: 'Monitoring', Component: Monitoring },
  { id: 'lifecycle', label: 'Retrain and approve', Component: Lifecycle },
]

export default function App() {
  const [page, setPage] = useState('overview')
  const [refreshKey, setRefreshKey] = useState(0)
  const refresh = () => setRefreshKey((k) => k + 1)
  const health = useLoad(api.health, refreshKey)
  const Current = PAGES.find((p) => p.id === page).Component

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true">N</span>
          <div>
            <strong>NexusML</strong>
            <small>Model lifecycle</small>
          </div>
        </div>
        <nav aria-label="Sections">
          {PAGES.map((p) => (
            <button key={p.id} className={`nav-item ${page === p.id ? 'is-current' : ''}`} onClick={() => setPage(p.id)}
              aria-current={page === p.id ? 'page' : undefined}>
              {p.label}
            </button>
          ))}
        </nav>
        <div className="sidebar-foot">
          <a href="/docs" target="_blank" rel="noreferrer">API documentation</a>
        </div>
      </aside>
      <div className="main">
        <header className="topbar">
          <div className="topbar-status">
            {health.error && <Badge value="failed" label="API unreachable" />}
            {health.data && (
              <>
                <Badge value={health.data.status} label={health.data.status === 'ok' ? 'API healthy' : 'No active model'} />
                {health.data.active_model && <span className="muted">Serving {health.data.active_model}</span>}
                {!health.data.admin_enabled && <span className="muted">Admin actions are disabled on the server</span>}
              </>
            )}
          </div>
          <AdminKey onChange={refresh} />
        </header>
        <main className="content">
          <Current refreshKey={refreshKey} refresh={refresh} goTo={setPage} />
        </main>
      </div>
    </div>
  )
}
