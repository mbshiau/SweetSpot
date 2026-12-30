import { useEffect, useState } from 'react'
import { api, type Groundstroke, type StrokeMetric } from '../api'
import { formatTime } from '../format'
import { usePlayer } from '../usePlayer'
import { BackhandPicker } from './PlayerSettings'
import { Badge, Card } from './ui'

function formatValue({ value, unit }: StrokeMetric): string {
  if (unit === '°') return `${value.toFixed(0)}°`
  // Torso lengths: two decimals for small values (a contact height near the hips), else one.
  return `${value.toFixed(Math.abs(value) < 1 ? 2 : 1)} ${unit}`
}

/** The forehands and backhands found in the video: each one's measurements, and a way to remove a stroke that is
 *  not a groundstroke (a volley, a scramble). Measured, not scored: there are no professional references yet. */
export function GroundstrokesPanel({ analysisId, strokes, time, onSeek }: {
  analysisId: string
  strokes: Groundstroke[]
  time: number
  onSeek: (t: number) => void
}) {
  const { player, error: playerError, chooseBackhand } = usePlayer()
  const [removed, setRemoved] = useState<number[]>([])
  const [open, setOpen] = useState<number | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    api.getRemovedStrokes(analysisId).then(setRemoved, (e: Error) => setError(e.message))
  }, [analysisId])

  const setStrokeRemoved = (number: number, remove: boolean) => {
    setError(null)
    api.setStrokeRemoved(analysisId, number, remove).then(setRemoved, (e: Error) => setError(e.message))
    if (remove && open === number) setOpen(null)
  }

  const kept = strokes.filter((s) => !removed.includes(s.number))
  const gone = strokes.filter((s) => removed.includes(s.number))
  const backhand = player?.backhand ?? null
  const needsBackhand = player !== null && backhand === null && kept.some((s) => s.kind === 'backhand')
  const counts = (['forehand', 'backhand'] as const)
    .map((kind) => [kind, kept.filter((s) => s.kind === kind).length] as const)
    .filter(([, n]) => n > 0)
    .map(([kind, n]) => `${n} ${kind}${n === 1 ? '' : 's'}`)
    .join(', ')

  return (
    <Card title="Forehands & backhands" aside={<span className="text-xs text-muted">{counts || 'None left'}</span>}>
      <p className="text-xs leading-relaxed text-muted">
        Measured, not scored yet. Volleys and shots on the run aren't analysed: remove any that slipped in.
      </p>

      {needsBackhand && (
        <div className="mt-4 rounded-lg border border-moderate/30 bg-moderate/10 p-3">
          <p className="text-sm font-medium text-fg">Which backhand do you hit?</p>
          <p className="mt-0.5 text-xs text-soft">
            Backhands are measured once you choose: one- and two-handed backhands are measured differently.
          </p>
          <div className="mt-2.5">
            <BackhandPicker value={null} onChange={chooseBackhand} />
          </div>
        </div>
      )}

      <ul className="mt-4 space-y-2">
        {kept.map((stroke) => {
          const isOpen = open === stroke.number
          const playing = time >= stroke.start_time && time <= stroke.end_time
          return (
            <li key={stroke.number} className={`rounded-lg border ${playing ? 'border-accent/60' : 'border-line'} bg-panel-2`}>
              <button
                onClick={() => {
                  setOpen(isOpen ? null : stroke.number)
                  if (!isOpen) onSeek(stroke.start_time)
                }}
                aria-expanded={isOpen}
                className="flex w-full items-center justify-between gap-3 px-3 py-2.5 text-left"
              >
                <span className="text-sm font-medium text-fg">
                  {stroke.label} {stroke.number}
                  <span className="ml-2 font-normal text-muted">{formatTime(stroke.contact_time)}</span>
                </span>
                <span className="flex items-center gap-2">
                  {stroke.confidence.level === 'low' && <Badge level="low">Rough</Badge>}
                  <span className={`text-muted transition ${isOpen ? 'rotate-180' : ''}`} aria-hidden>▾</span>
                </span>
              </button>
              {isOpen && (
                <div className="border-t border-line px-3 py-3">
                  {stroke.confidence.level === 'low' && (
                    <p className="mb-3 text-xs text-soft">
                      Your body was hard to follow through this stroke, so treat these numbers as rough.
                    </p>
                  )}
                  {stroke.kind === 'backhand' && backhand === null ? (
                    <p className="text-xs text-soft">Choose your backhand above to see this stroke's measurements.</p>
                  ) : (
                    <Measurements metrics={stroke.metrics.filter((m) => m.backhand === null || m.backhand === backhand)} onSeek={onSeek} />
                  )}
                  <button
                    onClick={() => setStrokeRemoved(stroke.number, true)}
                    className="mt-3 text-xs text-muted underline-offset-2 hover:text-fg hover:underline"
                  >
                    Not a groundstroke? Remove it
                  </button>
                </div>
              )}
            </li>
          )
        })}
      </ul>
      {kept.length === 0 && <p className="mt-4 text-sm text-soft">Every stroke found here has been removed.</p>}

      {gone.length > 0 && (
        <div className="mt-4 border-t border-line pt-3">
          <p className="text-xs uppercase tracking-wider text-muted">Removed</p>
          <ul className="mt-2 space-y-1">
            {gone.map((stroke) => (
              <li key={stroke.number} className="flex items-center justify-between text-xs text-muted">
                <span>{stroke.label} {stroke.number} · {formatTime(stroke.contact_time)}</span>
                <button onClick={() => setStrokeRemoved(stroke.number, false)} className="hover:text-fg hover:underline">
                  Put back
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}
      {(error || playerError) && <p className="mt-3 text-xs text-low">{error || playerError}</p>}
    </Card>
  )
}

function Measurements({ metrics, onSeek }: { metrics: StrokeMetric[]; onSeek: (t: number) => void }) {
  return (
    <dl className="space-y-2.5">
      {metrics.map((m) => (
        <div key={m.key}>
          <div className="flex items-baseline justify-between gap-3">
            <dt className="text-sm text-soft">
              <button onClick={() => onSeek(m.time)} className="hover:text-fg hover:underline" title="Show this moment">
                {m.label}
              </button>
              {m.confidence.level === 'low' && <span className="ml-2"><Badge level="low">Rough</Badge></span>}
            </dt>
            <dd className="whitespace-nowrap font-mono text-sm text-fg">{formatValue(m)}</dd>
          </div>
          <p className="mt-0.5 text-xs leading-relaxed text-muted">{m.description}</p>
        </div>
      ))}
    </dl>
  )
}
