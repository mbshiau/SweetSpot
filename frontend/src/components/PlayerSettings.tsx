import { useEffect, useState } from 'react'
import { api, type Player } from '../api'
import { Card } from './ui'

const BACKHANDS: { value: 'one' | 'two'; label: string }[] = [
  { value: 'one', label: 'One-handed' },
  { value: 'two', label: 'Two-handed' },
]

/** The player's settings: their backhand, which has no default (it changes how backhands are measured). */
export function PlayerSettings() {
  const [player, setPlayer] = useState<Player | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    api.getPlayer().then(setPlayer, (e: Error) => setError(e.message))
  }, [])

  const choose = (backhand: 'one' | 'two') => {
    setError(null)
    api.setPlayer({ ...player, backhand }).then(setPlayer, (e: Error) => setError(e.message))
  }

  const backhand = player?.backhand ?? null
  return (
    <Card title="Your game">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <p className="text-sm font-medium text-fg">Your backhand</p>
          <p className="mt-0.5 text-xs text-muted">
            {backhand
              ? 'Backhands are measured as ' + (backhand === 'one' ? 'one-handed' : 'two-handed') + ' strokes.'
              : 'Not set yet. Choose one so your backhands can be measured: the two are measured differently.'}
          </p>
        </div>
        <div role="radiogroup" aria-label="Your backhand" className="inline-flex rounded-lg border border-line bg-panel-2 p-0.5">
          {BACKHANDS.map((b) => (
            <button
              key={b.value}
              role="radio"
              aria-checked={backhand === b.value}
              disabled={!player}
              onClick={() => choose(b.value)}
              className={`rounded-md px-3 py-1.5 text-sm font-medium transition ${
                backhand === b.value ? 'bg-accent text-on-accent' : 'text-soft hover:text-fg'
              }`}
            >
              {b.label}
            </button>
          ))}
        </div>
      </div>
      {error && <p className="mt-2 text-xs text-low">{error}</p>}
    </Card>
  )
}
