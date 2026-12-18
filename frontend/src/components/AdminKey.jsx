import React, { useState } from 'react'
import { hasAdminKey, setAdminKey } from '../api.js'

export default function AdminKey({ onChange }) {
  const [open, setOpen] = useState(false)
  const [value, setValue] = useState('')
  const unlocked = hasAdminKey()

  const save = (e) => {
    e.preventDefault()
    setAdminKey(value)
    setValue('')
    setOpen(false)
    onChange()
  }
  const clear = () => {
    setAdminKey('')
    onChange()
  }

  return (
    <div className="adminkey">
      {unlocked ? (
        <button className="btn btn-quiet" onClick={clear}>Clear admin key</button>
      ) : (
        <button className="btn btn-quiet" onClick={() => setOpen(true)}>Enter admin key</button>
      )}
      {open && (
        <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label="Admin key">
          <form className="modal" onSubmit={save}>
            <h2>Admin key</h2>
            <p className="muted">
              Retraining, evaluation, promotion, rollback and feedback need the server's ADMIN_API_KEY. It is kept in
              this tab's memory only and is gone when you reload.
            </p>
            <input
              type="password"
              autoFocus
              autoComplete="off"
              value={value}
              onChange={(e) => setValue(e.target.value)}
              placeholder="ADMIN_API_KEY"
              aria-label="Admin key"
            />
            <div className="row">
              <button type="submit" className="btn btn-primary" disabled={!value.trim()}>Use this key</button>
              <button type="button" className="btn btn-quiet" onClick={() => setOpen(false)}>Cancel</button>
            </div>
          </form>
        </div>
      )}
    </div>
  )
}
