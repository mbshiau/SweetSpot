import { useCallback, useEffect, useState } from 'react'
import { api, type ServeDetail } from './api'

/**
 * Where each serve's detailed analysis (the HMR body, then racket tracking) stands, polled while any is queued or
 * running, and a way to start one.
 */
export function useServeDetail(analysisId: string) {
  const [serves, setServes] = useState<{ id: string; list: ServeDetail[] } | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [tick, setTick] = useState(0)

  useEffect(() => {
    let live = true
    let timer = 0
    const poll = () =>
      api.getServesDetail(analysisId).then((r) => {
        if (!live) return
        setServes({ id: analysisId, list: r.serves })
        if (r.serves.some((s) => s.state === 'queued' || s.state === 'running')) timer = window.setTimeout(poll, 4000)
      }, () => {})
    void poll()
    return () => {
      live = false
      window.clearTimeout(timer)
    }
  }, [analysisId, tick])

  const analyze = useCallback((number: number) => {
    setError(null)
    api.analyzeServe(analysisId, number).then(() => setTick((n) => n + 1), (e: Error) => setError(e.message))
  }, [analysisId])

  const list = serves?.id === analysisId ? serves.list : []
  return { byNumber: new Map(list.map((s) => [s.number, s])), analyze, error }
}
