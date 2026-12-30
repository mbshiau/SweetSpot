import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api, STAGE_LABELS, type AnalysisSummary } from '../api'
import { Badge, Card, ConfidenceBadge, ProgressBar } from '../components/ui'
import { buttonPrimary, formatDate } from '../format'
import { PlayerSettings } from '../components/PlayerSettings'

export function Dashboard() {
  const [analyses, setAnalyses] = useState<AnalysisSummary[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [confirming, setConfirming] = useState<string | null>(null)

  useEffect(() => {
    let timer: number | undefined
    let cancelled = false
    const load = async () => {
      try {
        const rows = await api.listAnalyses()
        if (cancelled) return
        setAnalyses(rows)
        setError(null)
        if (rows.some((a) => a.status === 'queued' || a.status === 'processing')) timer = window.setTimeout(load, 1500)
      } catch (e) {
        if (!cancelled) setError((e as Error).message)
      }
    }
    void load()
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [])

  const remove = async (id: string) => {
    await api.deleteAnalysis(id)
    setAnalyses((rows) => rows?.filter((a) => a.id !== id) ?? null)
    setConfirming(null)
  }

  const completed = analyses?.filter((a) => a.status === 'completed') ?? []
  const servesAnalysed = completed.reduce((n, a) => n + (a.serve_count ?? 0), 0)

  return (
    <div className="space-y-8">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold text-fg">Welcome back</h1>
          <p className="mt-1 text-muted">Upload a new serve or revisit an earlier analysis.</p>
        </div>
        <Link to="/upload" className={buttonPrimary}>Upload a serve</Link>
      </div>

      <div className="grid gap-4 sm:grid-cols-3">
        <Stat label="Analyses" value={completed.length} />
        <Stat label="Serves analysed" value={servesAnalysed} />
        <Stat
          label="Suitable recordings"
          value={completed.length ? `${completed.filter((a) => a.suitability === 'suitable').length}/${completed.length}` : '–'}
        />
      </div>

      <PlayerSettings />

      <Card title="Recent analyses">
        {error && (
          <p className="text-sm text-low">
            {error} Start the backend with <code className="font-mono text-soft">uvicorn app.main:app</code>.
          </p>
        )}
        {!error && analyses === null && <p className="text-sm text-muted">Loading…</p>}
        {analyses?.length === 0 && (
          <div className="py-10 text-center">
            <p className="text-fg">No analyses yet</p>
            <p className="mt-1 text-sm text-muted">Upload a short clip of your serve to get started.</p>
            <Link to="/upload" className={`${buttonPrimary} mt-5`}>Upload a serve</Link>
          </div>
        )}
        {analyses && analyses.length > 0 && (
          <ul className="divide-y divide-line">
            {analyses.map((a) => (
              <li key={a.id} className="flex flex-wrap items-center gap-4 py-3">
                <Link to={`/analysis/${a.id}`} className="min-w-0 flex-1">
                  <div className="truncate font-medium text-fg hover:text-accent-fg">{a.video.original_filename}</div>
                  <div className="mt-0.5 text-xs text-muted">
                    {formatDate(a.created_at)} · {a.video.duration_s.toFixed(1)}s · {Math.round(a.video.fps)} fps
                    {a.segment && ` · segment ${a.segment[0].toFixed(1)}–${a.segment[1].toFixed(1)}s`}
                  </div>
                </Link>
                <div className="flex items-center gap-2">
                  {a.status === 'completed' && (
                    <>
                      <span className="text-xs text-muted">
                        {a.serve_count === 0 ? 'No serve found' : `${a.serve_count} serve${a.serve_count === 1 ? '' : 's'}`}
                      </span>
                      {a.suitability && <Badge level={a.suitability} />}
                      {a.confidence && <ConfidenceBadge level={a.confidence} short />}
                    </>
                  )}
                  {(a.status === 'queued' || a.status === 'processing') && (
                    <div className="w-40">
                      <div className="mb-1 text-xs text-muted">{STAGE_LABELS[a.stage] ?? a.stage}</div>
                      <ProgressBar value={a.progress} />
                    </div>
                  )}
                  {a.status === 'failed' && <Badge level="low">Failed</Badge>}
                </div>
                {confirming === a.id ? (
                  <span className="flex gap-1 text-xs">
                    <button onClick={() => remove(a.id)} className="rounded px-2 py-1 text-low hover:bg-low/10">Delete</button>
                    <button onClick={() => setConfirming(null)} className="rounded px-2 py-1 text-muted hover:bg-fg/5">Cancel</button>
                  </span>
                ) : (
                  <button onClick={() => setConfirming(a.id)} className="rounded px-2 py-1 text-xs text-muted hover:text-low" title="Delete analysis">
                    Delete
                  </button>
                )}
              </li>
            ))}
          </ul>
        )}
      </Card>

      <div className="grid gap-4 md:grid-cols-2">
        <Card title="Progress over time" aside={<span className="text-xs text-muted">Coming in a later phase</span>}>
          <p className="text-sm text-muted">
            Tracking measurements across sessions, and flagging changes caused by different recording conditions, is
            planned for Phase 6. Your analyses are already saved for it.
          </p>
        </Card>
        <Card title="Professional comparison" aside={<span className="text-xs text-muted">Coming in a later phase</span>}>
          <p className="text-sm text-muted">
            Side-by-side comparison with professional reference serves, aligned phase by phase, is planned for Phase 5.
          </p>
        </Card>
      </div>
    </div>
  )
}

function Stat({ label, value }: { label: string; value: number | string }) {
  return (
    <div className="rounded-xl border border-line bg-panel px-5 py-4">
      <div className="text-xs uppercase tracking-wider text-muted">{label}</div>
      <div className="mt-1 font-mono text-2xl font-semibold text-fg">{value}</div>
    </div>
  )
}
