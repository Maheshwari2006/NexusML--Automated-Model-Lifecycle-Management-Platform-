import { useCallback, useEffect, useState } from 'react'

// Loads data on mount and whenever `refreshKey` changes. A 404 can be treated as "nothing yet".
export function useLoad(loader, refreshKey = 0, { emptyOn404 = false } = {}) {
  const [state, setState] = useState({ data: null, error: null, loading: true })
  const [nonce, setNonce] = useState(0)
  const reload = useCallback(() => setNonce((n) => n + 1), [])

  useEffect(() => {
    let cancelled = false
    setState((s) => ({ ...s, loading: true }))
    loader()
      .then((data) => !cancelled && setState({ data, error: null, loading: false }))
      .catch((err) => {
        if (cancelled) return
        if (emptyOn404 && err.status === 404) setState({ data: null, error: null, loading: false })
        else setState({ data: null, error: err.message, loading: false })
      })
    return () => {
      cancelled = true
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [refreshKey, nonce])

  return { ...state, reload }
}
