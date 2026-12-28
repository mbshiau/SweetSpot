import { useState } from 'react'
import { api, type Analysis } from '../api'
import { buttonPrimary, buttonSecondary } from '../format'

/** Marks this analysis as a reference serve, or shows and edits it when it already is one. */
export function ReferenceControl({ analysis, onChange }: { analysis: Analysis; onChange: () => void }) {
  const [name, setName] = useState<string | null>(null)
  const [current, setCurrent] = useState(analysis.reference_name)
  const [error, setError] = useState<string | null>(null)
  if (!analysis.result?.serves.length) return null

  const save = () => {
    if (!name?.trim()) return
    api.setReference(analysis.id, name.trim()).then(
      (r) => {
        setCurrent(r.name)
        setName(null)
        onChange()
      },
      (e: Error) => setError(e.message),
    )
  }
  const remove = () =>
    api.removeReference(analysis.id).then(() => {
      setCurrent(null)
      onChange()
    }, (e: Error) => setError(e.message))

  if (name !== null) {
    return (
      <form onSubmit={(e) => (e.preventDefault(), save())} className="flex items-center gap-2">
        <input
          autoFocus
          value={name}
          onChange={(e) => setName(e.target.value)}
          placeholder="Player name, e.g. Alcaraz"
          maxLength={80}
          className="w-48 rounded-lg border border-line bg-panel-2 px-3 py-2 text-sm text-fg"
        />
        <button type="submit" className={buttonPrimary} disabled={!name.trim()}>Save</button>
        <button type="button" onClick={() => setName(null)} className={buttonSecondary}>Cancel</button>
        {error && <span className="text-xs text-low">{error}</span>}
      </form>
    )
  }
  if (current) {
    return (
      <span className="flex items-center gap-2 text-sm">
        <span className="rounded-full bg-moderate/15 px-2.5 py-1 text-xs font-medium text-moderate">Pro reference: {current}</span>
        <button onClick={() => setName(current)} className="text-xs text-muted hover:text-fg">Rename</button>
        <button onClick={remove} className="text-xs text-muted hover:text-fg">Remove</button>
      </span>
    )
  }
  return <button onClick={() => setName('')} className={buttonSecondary}>Use as pro reference</button>
}
