import { useEffect, useState } from 'react'
import { api, type Level, type ScoreCategory, type Scores, type ServeResult } from '../api'
import { capitalize, formatTime } from '../format'
import { Badge, Card } from './ui'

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

/** A confidence flag on a score row; hovering it says why, and opening the row says so too. */
function ConfidenceFlag({ level, reason }: { level: Level; reason?: string | null }) {
  return (
    <span className="group relative ml-2 inline-block align-middle">
      <Badge level={level}>
        {level === 'low' ? 'Rough' : capitalize(level)}
        {reason && (
          <svg viewBox="0 0 16 16" className="size-3 opacity-70" fill="none" stroke="currentColor" strokeWidth={1.5} aria-hidden>
            <circle cx="8" cy="8" r="6.25" />
            <path d="M8 7.25v3.5M8 5.1v.01" strokeLinecap="round" />
          </svg>
        )}
      </Badge>
      {reason && (
        <span
          role="tooltip"
          className="pointer-events-none absolute left-0 top-full z-20 mt-1.5 w-64 rounded-lg border border-line bg-panel px-3 py-2 text-xs font-normal leading-relaxed text-soft opacity-0 shadow-lg transition-opacity group-hover:opacity-100"
        >
          {reason}
        </span>
      )}
    </span>
  )
}

function format(value: number, unit: string): string {
  if (unit === '°' || unit === '°/s') return `${value.toFixed(0)}${unit}`
  if (unit === 'km/h') return `${value.toFixed(0)} km/h`
  if (unit === '×') return `${value.toFixed(1)}×`
  return `${value.toFixed(unit === 'TL/s' ? 1 : 2)} ${unit}`
}

/** A card title with its score out of 100. */
function ScoredTitle({ title, score }: { title: string; score: number | null }) {
  return (
    <span className="flex items-baseline gap-3">
      {title}
      {score !== null && (
        <span className="whitespace-nowrap text-base tabular-nums" style={{ color: scoreColour(score) }}>
          {score}
          <span className="text-xs font-normal text-muted"> / 100</span>
        </span>
      )}
    </span>
  )
}

/** A score's bar and number, as a row's right-hand side. */
function ScoreBar({ score }: { score: number | null }) {
  return (
    <>
      <span className="h-1.5 overflow-hidden rounded-full bg-fg/5">
        {score !== null && <span className="block h-full rounded-full" style={{ width: `${score}%`, background: scoreColour(score) }} />}
      </span>
      <span
        className={`text-right text-base font-semibold tabular-nums ${score === null ? 'text-muted' : ''}`}
        style={score === null ? undefined : { color: scoreColour(score) }}
      >
        {score ?? '–'}
      </span>
    </>
  )
}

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
    let timer = 0
    const load = () =>
      api.getScores(analysisId, serve.number).then(
        (value) => {
          if (!live) return
          setScores({ key, value })
          // The racket is found in the background (a few minutes): check back until it is.
          if (value && !value.pending && value.power?.racket_status === 'pending') timer = window.setTimeout(load, 10000)
        },
        () => live && setScores({ key, value: null }),
      )
    void load()
    return () => {
      live = false
      window.clearTimeout(timer)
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

  const row = (c: ScoreCategory) => (
    <CategoryRow
      key={c.key}
      category={c}
      refName={data.reference.name}
      open={open === c.key}
      onToggle={() => setOpen(open === c.key ? null : c.key)}
      onSeek={onSeek}
    />
  )
  const power = data.power
  return (
    <>
      <Card
        title={<ScoredTitle title="Technique" score={data.overall} />}
        aside={<span className="whitespace-nowrap text-xs text-muted">vs {data.reference.name}</span>}
      >
        <ul className="divide-y divide-line">
          {data.categories.map(row)}
        </ul>
      </Card>
      {power && (
        <Card
          title={<ScoredTitle title="Power" score={power.overall} />}
          aside={<span className="whitespace-nowrap text-xs text-muted">vs {data.reference.name}</span>}
        >
          <ul className="divide-y divide-line">
            <li className="py-1">
              <div className="grid grid-cols-[1fr_5rem_2rem_1rem] items-center gap-3 py-2">
                <span className="text-sm font-medium text-fg">{power.chain.label}</span>
                <ScoreBar score={power.chain.score} />
              </div>
              <ul className="mb-1 ml-1 border-l-2 border-line pl-4">{power.chain.children.map(row)}</ul>
            </li>
            {row(power.hand)}
            {row(power.racket)}
          </ul>
        </Card>
      )}
    </>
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
        className="grid w-full grid-cols-[1fr_5rem_2rem_1rem] items-center gap-3 rounded-md py-2 text-left hover:bg-fg/[0.02]"
      >
        <span className="text-sm text-fg">
          {c.label}
          {c.confidence && c.confidence !== 'high' && <ConfidenceFlag level={c.confidence} reason={c.confidence_reason} />}
          {c.score === null && c.note && <span className="mt-0.5 block text-xs text-muted">{c.note}</span>}
        </span>
        <ScoreBar score={c.score} />
        <svg viewBox="0 0 16 16" className={`size-4 text-muted transition-transform ${open ? 'rotate-180' : ''}`} fill="none" stroke="currentColor" strokeWidth={1.75}>
          <path d="m4 6 4 4 4-4" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </button>
      {open && (
        <div className="mb-3 space-y-4 rounded-lg bg-panel-2 p-4 text-sm">
          {c.confidence && c.confidence !== 'high' && c.confidence_reason && (
            <p className={`rounded-md px-3 py-2 text-xs ring-1 ${c.confidence === 'low' ? 'bg-low/10 text-low ring-low/20' : 'bg-moderate/10 text-moderate ring-moderate/20'}`}>
              {c.confidence_reason}
            </p>
          )}
          {c.items.length > 0 && (
            <section>
              <h4 className="mb-1.5 text-xs font-semibold uppercase tracking-wider text-muted">Your serve</h4>
              <ul className="space-y-1.5 text-xs">
                {c.items.map((i) => (
                  <li key={i.key}>
                    <button onClick={() => onSeek(i.time)} className="flex w-full flex-wrap items-baseline justify-between gap-x-3 gap-y-0.5 text-left hover:text-accent-fg">
                      <span className="text-fg">
                        {i.label}
                        <span className="ml-1 font-mono text-[10px] text-muted">{formatTime(i.time)}</span>
                      </span>
                      <span className="whitespace-nowrap font-mono tabular-nums text-soft">
                        You {format(i.value, i.unit)} <span className="text-muted">· {i.ref_name ?? last} {format(i.ref_value, i.unit)}</span>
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
