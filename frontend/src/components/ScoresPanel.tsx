import { useEffect, useState } from 'react'
import { api, type ScoreCategory, type Scores, type ServeResult } from '../api'
import { formatTime } from '../format'
import { Card, ConfidenceBadge } from './ui'

/** The score scale's colour steps: below the first score it is red, above the last green. */
const STEPS: [number, string][] = [
  [35, 'var(--color-low)'],
  [58, 'var(--color-score-mid)'],
  [72, 'var(--color-score-lime)'],
  [85, 'var(--color-high)'],
]

/** Colour for a 0-100 score, blended between the steps in OKLCH so the colours between stay bright. */
function scoreColour(score: number): string {
  if (score <= STEPS[0][0]) return STEPS[0][1]
  const i = STEPS.findIndex(([at]) => score < at)
  if (i === -1) return STEPS[STEPS.length - 1][1]
  const [[a, from], [b, to]] = [STEPS[i - 1], STEPS[i]]
  return `color-mix(in oklch, ${to} ${Math.round(((score - a) / (b - a)) * 100)}%, ${from})`
}

const format = (value: number, unit: string) => (unit === '°' ? `${value.toFixed(0)}°` : `${value.toFixed(2)} ${unit}`)

/**
 * The serve's technique, six parts measured in 3D and each scored against Carlos Alcaraz. `bodyKey` names the fitted
 * body the scores are measured on (empty while it is being built): they are fetched again when it changes.
 */
export function ScoresPanel({ analysisId, serve, bodyKey, onSeek }: {
  analysisId: string
  serve: ServeResult
  bodyKey: string
  onSeek: (t: number) => void
}) {
  const key = `${analysisId}:${serve.number}:${bodyKey}`
  const [scores, setScores] = useState<{ key: string; value: Scores | null } | null>(null)
  const [open, setOpen] = useState<string | null>(null)
  useEffect(() => {
    let live = true
    api.getScores(analysisId, serve.number).then(
      (value) => live && setScores({ key, value }),
      () => live && setScores({ key, value: null }),
    )
    return () => {
      live = false
    }
  }, [analysisId, serve.number, key])
  const data = scores?.key === key ? scores.value : null
  if (!data) return null
  if (data.pending) {
    return (
      <Card title="Technique">
        <p className="text-sm text-soft">Measuring your serve in 3D… the scores appear once your 3D body is built.</p>
      </Card>
    )
  }

  return (
    <Card
      title={
        <span className="flex items-baseline gap-3">
          Technique
          {data.overall !== null && (
            <span className="text-base tabular-nums" style={{ color: scoreColour(data.overall) }}>
              {data.overall}
              <span className="text-xs font-normal text-muted"> / 100</span>
            </span>
          )}
        </span>
      }
      aside={<span className="text-xs text-muted">Against {data.reference.name} · measured in 3D</span>}
    >
      <ul className="divide-y divide-line">
        {data.categories.map((c) => (
          <CategoryRow
            key={c.key}
            category={c}
            refName={data.reference.name}
            open={open === c.key}
            onToggle={() => setOpen(open === c.key ? null : c.key)}
            onSeek={onSeek}
          />
        ))}
      </ul>

    </Card>
  )
}

function CategoryRow({ category: c, refName, open, onToggle, onSeek }: {
  category: ScoreCategory
  refName: string
  open: boolean
  onToggle: () => void
  onSeek: (t: number) => void
}) {
  const last = refName.split(' ').slice(-1)[0]
  const focus = c.items.find((i) => i.key === c.focus)
  return (
    <li className="py-1">
      <button
        onClick={onToggle}
        aria-expanded={open}
        className="grid w-full grid-cols-[1fr_8rem_2.5rem_1rem] items-center gap-4 rounded-md py-2 text-left hover:bg-fg/[0.02]"
      >
        <span className="text-sm text-fg">
          {c.label}
          {c.confidence && c.confidence !== 'high' && <span className="ml-2 align-middle"><ConfidenceBadge level={c.confidence} short /></span>}
        </span>
        <span className="h-1.5 overflow-hidden rounded-full bg-fg/5">
          {c.score !== null && (
            <span className="block h-full rounded-full" style={{ width: `${c.score}%`, background: scoreColour(c.score) }} />
          )}
        </span>
        <span
          className={`text-right text-base font-semibold tabular-nums ${c.score === null ? 'text-muted' : ''}`}
          style={c.score === null ? undefined : { color: scoreColour(c.score) }}
        >
          {c.score ?? '–'}
        </span>
        <svg viewBox="0 0 16 16" className={`size-4 text-muted transition-transform ${open ? 'rotate-180' : ''}`} fill="none" stroke="currentColor" strokeWidth={1.75}>
          <path d="m4 6 4 4 4-4" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </button>
      {open && (
        <div className="mb-3 space-y-4 rounded-lg bg-panel-2 p-4 text-sm">
          {c.note && <p className="text-xs text-muted">{c.note}</p>}
          {c.items.length > 0 && (
            <section>
              <h4 className="mb-1.5 text-xs font-semibold uppercase tracking-wider text-muted">Your serve</h4>
              <ul className="space-y-1.5 text-xs">
                {c.items.map((i) => (
                  <li key={i.key}>
                    <button onClick={() => onSeek(i.time)} className="flex w-full items-baseline justify-between gap-3 text-left hover:text-accent-fg">
                      <span className="text-fg">
                        {i.label}
                        <span className="ml-1 font-mono text-[10px] text-muted">{formatTime(i.time)}</span>
                      </span>
                      <span className="whitespace-nowrap font-mono tabular-nums text-soft">
                        You {format(i.value, i.unit)} <span className="text-muted">· {last} {format(i.ref_value, i.unit)}</span>
                      </span>
                    </button>
                    {i.detail && <p className="mt-0.5 text-[11px] text-muted">{i.detail}</p>}
                  </li>
                ))}
              </ul>
              {focus && c.items.length > 1 && (
                <p className="mt-2 text-xs text-soft">
                  Biggest gap: <span className="font-medium text-fg">{focus.label.toLowerCase()}</span>.
                </p>
              )}
            </section>
          )}
          <section>
            <h4 className="mb-1.5 text-xs font-semibold uppercase tracking-wider text-muted">How it's measured</h4>
            <p className="text-soft">{c.how}</p>
          </section>
          <section>
            <h4 className="mb-1.5 text-xs font-semibold uppercase tracking-wider text-muted">How to improve</h4>
            <ul className="space-y-1.5">
              {c.improve.map((tip) => (
                <li key={tip} className="flex gap-2 text-soft">
                  <span className="mt-2 size-1 shrink-0 rounded-full bg-accent" />
                  {tip}
                </li>
              ))}
            </ul>
          </section>
        </div>
      )}
    </li>
  )
}
