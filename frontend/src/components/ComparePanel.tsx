import { useState } from 'react'
import { api, type Analysis, type Metric, type ServeResult } from '../api'
import type { useComparison } from '../useComparison'
import { buttonPrimary, buttonSecondary } from '../format'
import { unitDecimals } from '../measurement'
import { Card } from './ui'

type Comparison = ReturnType<typeof useComparison>

export function ComparePanel({ analysis, serve, comparison: c }: {
  analysis: Analysis
  serve: ServeResult
  comparison: Comparison
}) {
  const choices = c.references.filter((r) => r.analysis_id !== analysis.id)
  const pros = choices.filter((r) => r.builtin)
  const mine = choices.filter((r) => !r.builtin)
  const ownView = analysis.result?.quality.camera_view.label
  const refView = c.refAnalysis?.result?.quality.camera_view.label

  return (
    <Card title="Compare with a pro" aside={<span className="text-xs text-muted">Shown in Full 3D and Overlay</span>}>
      {choices.length === 0 ? (
        <p className="text-sm text-soft">
          No pro serves are available yet. You can add your own: upload a clip of a serve, open its analysis
          and choose <strong>Use as pro reference</strong>.
        </p>
      ) : (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center gap-2">
            <select
              value={c.referenceId ?? ''}
              onChange={(e) => c.choose(e.target.value || null)}
              className="rounded-lg border border-line bg-panel-2 px-3 py-2 text-sm text-fg"
            >
              <option value="">Choose a pro…</option>
              {pros.length > 0 && (
                <optgroup label="Pros">
                  {pros.map((r) => <option key={r.id} value={r.id}>{r.name}</option>)}
                </optgroup>
              )}
              {mine.length > 0 && (
                <optgroup label="Your references">
                  {mine.map((r) => <option key={r.id} value={r.id}>{r.name}</option>)}
                </optgroup>
              )}
            </select>
            {c.refAnalysis && (c.refAnalysis.result?.serves.length ?? 0) > 1 &&
              c.refAnalysis.result!.serves.map((s, i) => (
                <button
                  key={s.number}
                  onClick={() => c.setRefServeIndex(i)}
                  className={i === c.refServeIndex ? buttonPrimary : buttonSecondary}
                >
                  Their serve {s.number}
                </button>
              ))}
          </div>

          {c.spec && c.refServe && (
            <>
              <p className="text-xs text-muted">
                Your serve {serve.number} against {c.reference!.name}'s serve {c.refServe.number}, lined up phase by
                phase and turned to face the same way{c.spec.mirror ? ', mirrored because you hit with the other hand' : ''}.
              </p>
              {ownView && refView && ownView !== refView && (
                <p className="rounded-lg border border-moderate/30 bg-moderate/10 px-3 py-2 text-xs text-moderate">
                  The two clips were filmed from different angles ({ownView} and {refView}), so angles measured in 2D
                  are not directly comparable. Compare the 3D figures, and treat differences in the table as rough.
                </p>
              )}
              <MetricComparison own={serve} reference={c.refServe} name={c.reference!.name} />
              {c.reference!.source && <p className="text-xs text-muted">Source: {c.reference!.source}</p>}
            </>
          )}
        </div>
      )}
    </Card>
  )
}

function MetricComparison({ own, reference, name }: { own: ServeResult; reference: ServeResult; name: string }) {
  const theirs = new Map(reference.metrics.map((m) => [m.key, m]))
  const rows = own.metrics.filter((m) => theirs.has(m.key))
  const show = (m: Metric) => `${m.value.toFixed(unitDecimals(m.unit))}${m.unit}${m.reliable ? '' : ' ?'}`
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr className="text-left text-xs text-muted">
            <th className="py-1.5 pr-4 font-medium">Measurement</th>
            <th className="py-1.5 pr-4 text-right font-medium">You</th>
            <th className="py-1.5 pr-4 text-right font-medium">{name}</th>
            <th className="py-1.5 text-right font-medium">Difference</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((m) => {
            const r = theirs.get(m.key)!
            const diff = m.value - r.value
            return (
              <tr key={m.key} className="border-t border-line">
                <td className="py-1.5 pr-4 text-soft">{m.label}</td>
                <td className="py-1.5 pr-4 text-right font-mono text-fg">{show(m)}</td>
                <td className="py-1.5 pr-4 text-right font-mono text-fg">{show(r)}</td>
                <td className="py-1.5 text-right font-mono text-muted">
                  {diff > 0 ? '+' : ''}{diff.toFixed(unitDecimals(m.unit))}{m.unit}
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
      <p className="mt-2 text-xs text-muted">? marks a low-confidence value. Pros differ in build and style, so a difference is a prompt to look at the 3D view, not a target.</p>
    </div>
  )
}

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
