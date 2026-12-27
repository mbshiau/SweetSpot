import type { BodyStatus, ServeResult } from '../api'
import { buttonPrimary, buttonSecondary } from '../format'
import type { useBody } from '../useBody'
import { Card } from './ui'

/** Building the realistic 3D body for the serve on screen. */
export function BodyPanel({ serve, body, refName }: {
  serve: ServeResult
  body: ReturnType<typeof useBody>
  refName: string | null
}) {
  if (body.available === null) return null
  return (
    <Card title="Realistic 3D body" aside={<span className="text-xs text-muted">Shown in Full 3D and Overlay</span>}>
      {!body.available ? (
        <p className="text-sm text-soft">
          The realistic body needs the SMPL body model, which is not installed. Download it from smpl.is.tue.mpg.de
          (free registration) and put the male model (basicmodel_m_…pkl) at <code className="font-mono text-xs">backend/models/smpl/SMPL_MALE.pkl</code>.
          Until then the 3D view uses the simple figure.
        </p>
      ) : (
        <div className="space-y-2 text-sm">
          <OwnBody serve={serve} status={body.own} onBuild={body.build} error={body.error} />
          {refName && (
            <p className="text-xs text-muted">
              {refName}: {body.ref?.status === 'ready' ? 'realistic body.' : 'simple figure (no realistic body built for this serve).'}
            </p>
          )}
        </div>
      )}
    </Card>
  )
}

function OwnBody({ serve, status, onBuild, error }: {
  serve: ServeResult
  status: BodyStatus | null
  onBuild: () => void
  error: string | null
}) {
  if (!status) return <p className="text-muted">Checking…</p>
  if (status.status === 'queued' || status.status === 'running') {
    const pct = Math.round((status.progress ?? 0) * 100)
    return (
      <div className="space-y-1.5">
        <p className="text-soft">Building the body for serve {serve.number}… {pct}%</p>
        <div className="h-1.5 overflow-hidden rounded-full bg-fg/10">
          <div className="h-full rounded-full bg-accent transition-all" style={{ width: `${pct}%` }} />
        </div>
      </div>
    )
  }
  if (status.status === 'ready') {
    return (
      <div className="flex flex-wrap items-center gap-3">
        <p className="text-soft">
          Serve {serve.number} has a realistic body
          {status.meta && <span className="text-muted"> (fits the tracked joints to within {status.meta.error_cm} cm, typically)</span>}.
          {status.meta?.hmr && <span className="text-muted"> Its joint rotations are read from the video with HMR 2.0.</span>}
        </p>
        {status.improving ? (
          <p className="flex items-center gap-2 text-xs text-muted">
            <span className="size-2 animate-pulse rounded-full bg-accent" />
            Improving it from the video with HMR 2.0. This takes a minute or more, and the 3D view updates by itself.
          </p>
        ) : (
          <button onClick={onBuild} className={buttonSecondary}>Rebuild</button>
        )}
      </div>
    )
  }
  return (
    <div className="flex flex-wrap items-center gap-3">
      <button onClick={onBuild} className={buttonPrimary}>Build 3D body for serve {serve.number}</button>
      <span className="text-xs text-muted">Takes a few seconds. New analyses build it automatically.</span>
      {status.status === 'failed' && <span className="text-xs text-low">Building failed: {status.error}</span>}
      {error && <span className="text-xs text-low">{error}</span>}
    </div>
  )
}
