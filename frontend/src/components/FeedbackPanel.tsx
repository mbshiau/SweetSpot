import { useEffect, useState } from 'react'
import { api, type Feedback, type FeedbackEvidence, type FeedbackObservation } from '../api'
import { buttonPrimary, buttonSecondary, formatTime } from '../format'
import { unitDecimals } from '../measurement'
import { Card } from './ui'

const POLL_MS = 2000

const TYPES: Record<FeedbackObservation['type'], { label: string; style: string }> = {
  strength: { label: 'Strength', style: 'text-high bg-high/10 ring-high/30' },
  improvement: { label: 'To work on', style: 'text-accent-fg bg-accent/10 ring-accent/30' },
  consistency: { label: 'Consistency', style: 'text-moderate bg-moderate/10 ring-moderate/30' },
  recording: { label: 'Recording tip', style: 'text-muted bg-fg/5 ring-fg/10' },
}

function AiTag() {
  return <span className="rounded bg-ai/15 px-1.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-ai">AI</span>
}

/** Coaching written by Claude from the validated measurements, kept visually apart from measured data. */
export function FeedbackPanel({ analysisId, onShowEvidence }: {
  analysisId: string
  onShowEvidence: (serve: number, metricKey: string) => void
}) {
  const [feedback, setFeedback] = useState<Feedback | null | undefined>(undefined)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false
    api.getFeedback(analysisId).then(
      (f) => !cancelled && setFeedback(f),
      (e: Error) => !cancelled && setError(e.message),
    )
    return () => {
      cancelled = true
    }
  }, [analysisId])

  const generating = feedback?.status === 'generating'
  useEffect(() => {
    if (!generating) return
    const timer = setInterval(() => {
      api.getFeedback(analysisId).then(setFeedback, (e: Error) => setError(e.message))
    }, POLL_MS)
    return () => clearInterval(timer)
  }, [analysisId, generating])

  const generate = () => {
    setError(null)
    api.generateFeedback(analysisId).then(setFeedback, (e: Error) => setError(e.message))
  }

  const content = feedback?.status === 'completed' ? feedback.content : null
  return (
    <Card
      title={<span className="flex items-center gap-2"><AiTag />Coaching feedback</span>}
      aside={content && (
        <button onClick={generate} className="text-xs text-muted hover:text-fg">Regenerate</button>
      )}
      className="border-ai/30"
    >
      {feedback === undefined && !error && <p className="text-sm text-muted">Loading…</p>}

      {feedback === null && (
        <div className="flex flex-wrap items-center justify-between gap-4">
          <p className="max-w-2xl text-sm text-soft">
            Get a few plain-language coaching points based on the measurements above, each linked to the
            serve and moment it comes from. Measurements this camera angle cannot judge are left out.
          </p>
          <button onClick={generate} className={buttonPrimary}>Generate feedback</button>
        </div>
      )}

      {generating && (
        <p className="flex items-center gap-2 text-sm text-soft">
          <span className="size-2 animate-pulse rounded-full bg-ai" />
          Writing feedback from your measurements. This usually takes under a minute.
        </p>
      )}

      {feedback?.status === 'failed' && (
        <div className="flex flex-wrap items-center justify-between gap-4">
          <p className="text-sm text-low">{feedback.error}</p>
          <button onClick={generate} className={buttonSecondary}>Try again</button>
        </div>
      )}

      {error && <p className="text-sm text-low">{error}</p>}

      {content && (
        <div className="space-y-5">
          {content.summary && <p className="text-sm leading-relaxed text-fg">{content.summary}</p>}
          <ol className="grid gap-4 lg:grid-cols-2">
            {content.observations.map((o) => (
              <Observation key={o.title} item={o} onShowEvidence={onShowEvidence} />
            ))}
          </ol>
          {content.limitations.length > 0 && (
            <div className="rounded-lg bg-panel-2 px-4 py-3">
              <p className="text-xs font-semibold uppercase tracking-wider text-muted">What this can't tell you</p>
              <ul className="mt-2 list-disc space-y-1 pl-4 text-xs text-muted">
                {content.limitations.map((l) => <li key={l}>{l}</li>)}
              </ul>
            </div>
          )}
          <p className="text-xs text-muted">
            Written by AI ({content.model}) from SweetSpot's measurements, not from the video itself. Treat it as
            guidance, not a substitute for a coach.
          </p>
        </div>
      )}
    </Card>
  )
}

function Observation({ item, onShowEvidence }: {
  item: FeedbackObservation
  onShowEvidence: (serve: number, metricKey: string) => void
}) {
  const type = TYPES[item.type]
  return (
    <li className="flex flex-col gap-3 rounded-lg border border-line border-l-2 border-l-ai/60 bg-panel-2/50 p-4">
      <div className="flex flex-wrap items-center gap-2">
        <span className={`rounded-full px-2 py-0.5 text-xs font-medium ring-1 ${type.style}`}>{type.label}</span>
        {item.certainty === 'tentative' && (
          <span className="text-xs text-moderate" title="Based on limited or uncertain measurements">Tentative</span>
        )}
      </div>
      <h3 className="text-sm font-semibold text-fg">{item.title}</h3>
      <p className="text-sm text-soft">{item.observation}</p>
      <dl className="space-y-2 text-sm">
        <div>
          <dt className="text-xs font-semibold text-muted">Why it matters</dt>
          <dd className="text-soft">{item.why_it_matters}</dd>
        </div>
        <div>
          <dt className="text-xs font-semibold text-muted">Try this</dt>
          <dd className="text-soft">{item.suggestion}</dd>
        </div>
        {item.drill && (
          <div>
            <dt className="text-xs font-semibold text-muted">Drill</dt>
            <dd className="text-soft">{item.drill}</dd>
          </div>
        )}
      </dl>
      {item.evidence.length > 0 && (
        <div className="mt-auto flex flex-wrap gap-2 border-t border-line pt-3">
          {item.evidence.map((e) => (
            <EvidenceChip key={`${e.serve}-${e.metric_key}`} evidence={e} onShow={onShowEvidence} />
          ))}
        </div>
      )}
    </li>
  )
}

function EvidenceChip({ evidence: e, onShow }: {
  evidence: FeedbackEvidence
  onShow: (serve: number, metricKey: string) => void
}) {
  return (
    <button
      onClick={() => onShow(e.serve, e.metric_key)}
      className="rounded-md border border-line bg-panel px-2 py-1 text-left text-xs text-soft transition hover:border-accent/50 hover:text-fg"
      title="Show this measurement on the video"
    >
      <span className="text-muted">Serve {e.serve} · </span>
      {e.label} <span className="font-mono text-fg">{e.value.toFixed(unitDecimals(e.unit))}{e.unit}</span>
      <span className="font-mono text-accent-fg"> · {formatTime(e.time)}</span>
    </button>
  )
}
