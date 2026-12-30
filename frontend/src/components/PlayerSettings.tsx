import { usePlayer } from '../usePlayer'
import { Card } from './ui'

const BACKHANDS: { value: 'one' | 'two'; label: string }[] = [
  { value: 'one', label: 'One-handed' },
  { value: 'two', label: 'Two-handed' },
]

/** One-handed or two-handed, with neither picked until the player picks. */
export function BackhandPicker({ value, disabled, onChange }: {
  value: 'one' | 'two' | null
  disabled?: boolean
  onChange: (backhand: 'one' | 'two') => void
}) {
  return (
    <div role="radiogroup" aria-label="Your backhand" className="inline-flex shrink-0 rounded-lg border border-line bg-panel-2 p-0.5">
      {BACKHANDS.map((b) => (
        <button
          key={b.value}
          role="radio"
          aria-checked={value === b.value}
          disabled={disabled}
          onClick={() => onChange(b.value)}
          className={`rounded-md px-3 py-1.5 text-sm font-medium transition ${
            value === b.value ? 'bg-accent text-on-accent' : 'text-soft hover:text-fg'
          }`}
        >
          {b.label}
        </button>
      ))}
    </div>
  )
}

/** The player's settings: their backhand, which has no default (it changes how backhands are measured). */
export function PlayerSettings() {
  const { player, error, chooseBackhand } = usePlayer()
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
        <BackhandPicker value={backhand} disabled={!player} onChange={chooseBackhand} />
      </div>
      {error && <p className="mt-2 text-xs text-low">{error}</p>}
    </Card>
  )
}
