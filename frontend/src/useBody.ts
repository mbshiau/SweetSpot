import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api, type BodyStatus, type ServeResult } from './api'
import type { BodySource } from './body'

/**
 * The realistic bodies for the serve on screen and the reference serve it is compared with: whether they are
 * built, building one, and where to load them from.
 */
export function useBody(analysisId: string, serve: ServeResult | null, refId: string | null, refServe: ServeResult | null) {
  const [available, setAvailable] = useState<boolean | null>(null)
  const [own, setOwn] = useState<{ key: string; status: BodyStatus } | null>(null)
  const [ref, setRef] = useState<{ key: string; status: BodyStatus } | null>(null)
  const [error, setError] = useState<string | null>(null)
  // Serves this page has already asked to build, so a failure is not retried in a loop.
  const requested = useRef(new Set<string>())
  // Goes up to check the body again (when its detailed analysis starts or ends).
  const [refreshes, setRefreshes] = useState(0)

  useEffect(() => {
    api.bodyAvailable().then((r) => setAvailable(r.available), () => setAvailable(false))
  }, [])

  const ownKey = serve ? `${analysisId}:${serve.number}` : null
  const ownStatus = own?.key === ownKey ? own.status : null
  const running = ownStatus?.status === 'queued' || ownStatus?.status === 'running'

  // Load the status, and keep polling while a body is being built.
  useEffect(() => {
    if (!serve || !ownKey) return
    let cancelled = false
    let timer = 0
    const poll = () =>
      api.getBody(analysisId, serve.number).then((status) => {
        if (cancelled) return
        setOwn({ key: ownKey, status })
        if (status.status === 'queued' || status.status === 'running') timer = window.setTimeout(poll, 1000)
        // HMR 2.0 takes a minute or more per serve: check back now and then for the improved body.
        else if (status.improving) timer = window.setTimeout(poll, 5000)
      }, () => {})
    void poll()
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [analysisId, serve, ownKey, running, refreshes])

  const refKey = refId && refServe ? `${refId}:${refServe.number}` : null
  useEffect(() => {
    if (!refId || !refServe || !refKey) return
    let cancelled = false
    api.getReferenceBody(refId, refServe.number).then((status) => !cancelled && setRef({ key: refKey, status }), () => {})
    return () => {
      cancelled = true
    }
  }, [refId, refServe, refKey])
  const refStatus = ref?.key === refKey ? ref.status : null

  const start = (id: string, number: number, key: string) => {
    requested.current.add(key)
    api.buildBody(id, number).then(
      (status) => setOwn({ key, status }),
      (e: Error) => setError(e.message),
    )
  }
  const build = () => {
    if (!serve || !ownKey) return
    setError(null)
    start(analysisId, serve.number, ownKey)
  }

  // Build the body on its own when a serve has none yet (analyses made before bodies were built automatically).
  const missing = available === true && ownStatus?.status === 'missing'
  const serveNumber = serve?.number
  useEffect(() => {
    if (missing && ownKey && serveNumber !== undefined && !requested.current.has(ownKey)) {
      start(analysisId, serveNumber, ownKey)
    }
  }, [missing, ownKey, serveNumber, analysisId])

  const ownMeta = ownStatus?.status === 'ready' ? ownStatus.meta : undefined
  const refMeta = refStatus?.status === 'ready' ? refStatus.meta : undefined
  const sources = useMemo<{ own: BodySource | null; ref: BodySource | null }>(() => ({
    own: ownMeta && serve ? { url: api.bodyDataUrl(analysisId, serve.number, ownMeta), meta: ownMeta } : null,
    ref: refMeta && refId && refServe ? { url: api.referenceBodyDataUrl(refId, refServe.number, refMeta), meta: refMeta } : null,
  }), [ownMeta, refMeta, analysisId, serve, refId, refServe])

  const refresh = useCallback(() => setRefreshes((n) => n + 1), [])
  return { available, own: ownStatus, ref: refStatus, build, error, sources, refresh }
}
