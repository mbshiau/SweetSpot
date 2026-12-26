import type { ReactNode } from 'react'
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { Metric, Phase, Quality, ServeResult } from '../api'
import { Badge, Card, ConfidenceBadge, QualityValue } from './ui'
import { formatTime } from '../format'
import { unitDecimals } from '../measurement'

const UNIT_NAMES: Record<string, string> = {
  'TL/s': 'torso lengths per second',
  TL: 'torso lengths',
  '×': 'times your head height in the stance',
}
import { CHART_COLOURS, useTheme } from '../theme'

export function QualityPanel({ quality }: { quality: Quality }) {
  const rows: { label: string; value: ReactNode }[] = [
    { label: 'Camera angle', value: <span className="font-medium text-fg">{quality.camera_view.name}</span> },
    { label: 'Player visibility', value: <QualityValue level={quality.player_visibility.level} /> },
    { label: 'Joint tracking', value: <QualityValue level={quality.joint_tracking.level} /> },
    { label: 'Racket visibility', value: <QualityValue level={quality.racket_visibility.level} /> },
    { label: 'Framing', value: <QualityValue level={quality.framing.level} /> },
    { label: 'Frame rate', value: <span className="font-mono text-xs text-fg">{quality.frame_rate.fps.toFixed(0)} fps</span> },
    { label: 'Resolution', value: <span className="font-mono text-xs text-fg">{quality.resolution.width}×{quality.resolution.height}</span> },
    { label: 'Lighting', value: <QualityValue level={quality.lighting.level} /> },
    { label: 'Sharpness', value: <QualityValue level={quality.sharpness.level} /> },
  ]
  return (
    <Card title="Recording quality" aside={<Badge level={quality.suitability.level} />}>
      <p className="mb-4 text-sm text-soft">{quality.suitability.summary}</p>
      <dl className="divide-y divide-line text-sm">
        {rows.map(({ label, value }) => (
          <div key={label} className="flex items-center justify-between py-2">
            <dt className="text-muted">{label}</dt>
            <dd>{value}</dd>
          </div>
        ))}
      </dl>
      {quality.recommendations.length > 0 && (
        <div className="mt-4 rounded-lg border border-line bg-panel-2 p-3">
          <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-muted">To record better footage</h3>
          <ul className="space-y-1.5 text-sm">
            {quality.recommendations.map((r) => (
              <li key={r} className="flex gap-2">
                <span className="mt-1.5 size-1 shrink-0 rounded-full bg-accent" />
                {r}
              </li>
            ))}
          </ul>
        </div>
      )}
    </Card>
  )
}

export function PhaseStrip({ phases, current, onSeek }: { phases: Phase[]; current: number; onSeek: (t: number) => void }) {
  const active = [...phases].reverse().find((p) => current >= p.time - 0.01)
  return (
    <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 xl:grid-cols-8">
      {phases.map((p, i) => (
        <button
          key={p.key}
          onClick={() => onSeek(p.time)}
          title={p.description}
          className={`rounded-lg border px-3 py-2 text-left transition ${
            active?.key === p.key ? 'border-accent/60 bg-accent/10' : 'border-line bg-panel hover:border-muted/40'
          }`}
        >
          <div className="flex items-center justify-between">
            <span className="font-mono text-[10px] text-muted">{i + 1}</span>
            <span
              className={`size-1.5 rounded-full ${
                p.confidence.level === 'high' ? 'bg-high' : p.confidence.level === 'moderate' ? 'bg-moderate' : 'bg-low'
              }`}
              title={`${p.confidence.level} confidence`}
            />
          </div>
          <div className="mt-1 text-xs font-semibold text-fg">{p.label}</div>
          <div className="font-mono text-[11px] text-muted">{formatTime(p.time)}</div>
        </button>
      ))}
    </div>
  )
}

const PHASE_ORDER = ['trophy', 'acceleration', 'contact', 'follow_through']

export function MetricsPanel({ serve, onSeek, focused = null, onFocus }: {
  serve: ServeResult
  onSeek: (t: number) => void
  focused?: string | null
  onFocus?: (metric: Metric) => void
}) {
  const isPower = (m: Metric) => m.unit === 'TL/s' || m.unit === 'TL'
  const angles = serve.metrics.filter((m) => m.unit !== 's' && !isPower(m))
  const power = serve.metrics.filter(isPower)
  const timing = serve.metrics.filter((m) => m.unit === 's')
  angles.sort((a, b) => PHASE_ORDER.indexOf(a.phase) - PHASE_ORDER.indexOf(b.phase))
  return (
    <Card
      title="Technique breakdown"
      aside={<span className="text-xs text-muted">Measured from 2D pose tracking</span>}
    >
      <div className="grid gap-3 md:grid-cols-2">
        {angles.map((m) => (
          <MetricCard key={m.key} metric={m} onSeek={onSeek} active={focused === m.key} onFocus={onFocus} />
        ))}
      </div>
      {power.length > 0 && (
        <>
          <h3 className="mb-1 mt-6 text-xs font-semibold uppercase tracking-wider text-muted">Power</h3>
          <p className="mb-2 text-xs text-muted">
            In torso lengths (TL), so the numbers don't depend on how far you stood from the camera.
          </p>
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {power.map((m) => (
              <MetricCard key={m.key} metric={m} onSeek={onSeek} compact active={focused === m.key} onFocus={onFocus} />
            ))}
          </div>
        </>
      )}
      {timing.length > 0 && (
        <>
          <h3 className="mb-2 mt-6 text-xs font-semibold uppercase tracking-wider text-muted">Timing</h3>
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {timing.map((m) => (
              <MetricCard key={m.key} metric={m} onSeek={onSeek} compact active={focused === m.key} onFocus={onFocus} />
            ))}
          </div>
        </>
      )}
    </Card>
  )
}

function MetricCard({ metric, onSeek, compact = false, active = false, onFocus }: {
  metric: Metric
  onSeek: (t: number) => void
  compact?: boolean
  active?: boolean
  onFocus?: (metric: Metric) => void
}) {
  const value = metric.value.toFixed(unitDecimals(metric.unit))
  return (
    <div
      className={`rounded-lg border bg-panel-2 p-4 ${active ? 'border-accent-fg ring-1 ring-accent-fg' : 'border-line'} ${metric.reliable ? '' : 'opacity-80'}`}
    >
      <div className="flex items-start justify-between gap-2">
        <div className="text-sm font-medium text-fg">{metric.label}</div>
        {!compact && <ConfidenceBadge level={metric.confidence.level} short />}
      </div>
      <div className="mt-2 flex items-baseline gap-2">
        {metric.reliable ? (
          <span className="font-mono text-2xl font-semibold text-fg">
            {value}
            <span className="ml-0.5 text-base text-muted" title={UNIT_NAMES[metric.unit]}>{metric.unit}</span>
          </span>
        ) : (
          <span className="font-mono text-2xl font-semibold text-muted" title="Low confidence: shown as a rough estimate only">
            ~{value}
            <span className="ml-0.5 text-base">{metric.unit}</span>
          </span>
        )}
        <button onClick={() => onSeek(metric.time)} className="ml-auto font-mono text-xs text-accent-dim hover:text-accent-fg">
          {formatTime(metric.time)}
        </button>
      </div>
      {compact && (
        <div className="mt-1">
          <ConfidenceBadge level={metric.confidence.level} short />
        </div>
      )}
      {!compact && <p className="mt-2 text-xs leading-relaxed text-muted">{metric.description}</p>}
      {metric.note && <p className="mt-2 text-xs leading-relaxed text-moderate/90">{metric.note}</p>}
      {!metric.reliable && (
        <p className="mt-2 text-xs leading-relaxed text-low/90">Not reliable enough to draw conclusions from.</p>
      )}
      {onFocus && metric.geometry && (
        <button
          onClick={() => onFocus(metric)}
          className={`mt-3 flex items-center gap-1.5 text-xs font-medium ${active ? 'text-accent-fg' : 'text-muted hover:text-fg'}`}
        >
          <svg viewBox="0 0 16 16" className="size-3.5" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden>
            <circle cx="8" cy="8" r="5.5" />
            <circle cx="8" cy="8" r="1.5" fill="currentColor" />
          </svg>
          {active ? 'Showing on video' : 'Show on video'}
        </button>
      )}
    </div>
  )
}

export function MotionChart({ serve, time, onSeek }: { serve: ServeResult; time: number; onSeek: (t: number) => void }) {
  const data = serve.series.time.map((t, i) => ({
    t,
    elbow: serve.series.hitting_elbow_angle[i],
    knee: serve.series.knee_flexion[i],
  }))
  const c = CHART_COLOURS[useTheme().theme]
  const marks = serve.phases.filter((p) => ['trophy', 'racket_drop', 'contact'].includes(p.key))
  return (
    <Card
      title="Joint angles over time"
      aside={
        <div className="flex gap-4 text-xs">
          <span className="flex items-center gap-1.5 text-soft"><span className="h-0.5 w-3" style={{ background: c.line1 }} />Hitting elbow</span>
          <span className="flex items-center gap-1.5 text-soft"><span className="h-0.5 w-3 bg-chart-2" />Knee bend</span>
        </div>
      }
    >
      <div className="h-64">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart
            data={data}
            margin={{ top: 8, right: 8, bottom: 0, left: -16 }}
            onClick={(state) => {
              const label = (state as { activeLabel?: number | string } | null)?.activeLabel
              if (label !== undefined) onSeek(Number(label))
            }}
          >
            <CartesianGrid stroke={c.grid} strokeDasharray="3 3" vertical={false} />
            <XAxis
              dataKey="t"
              type="number"
              domain={['dataMin', 'dataMax']}
              tickFormatter={(t: number) => `${t.toFixed(1)}s`}
              stroke={c.axis}
              fontSize={11}
              tickLine={false}
            />
            <YAxis stroke={c.axis} fontSize={11} tickLine={false} axisLine={false} unit="°" domain={[0, 180]} />
            <Tooltip
              contentStyle={{ background: c.panel, border: `1px solid ${c.grid}`, borderRadius: 8, fontSize: 12, color: c.axis }}
              labelFormatter={(t) => formatTime(Number(t))}
              formatter={(v, name) => [`${Number(v).toFixed(0)}°`, name === 'elbow' ? 'Hitting elbow' : 'Knee bend']}
            />
            {marks.map((p, i) => (
              <ReferenceLine
                key={p.key}
                x={p.time}
                stroke={c.marker}
                // Phases can be a few frames apart, so alternate label sides to keep them readable.
                label={{
                  value: p.label,
                  fill: c.axis,
                  fontSize: 10,
                  position: i % 2 === 0 ? 'insideTopRight' : 'insideTopLeft',
                  dy: i === 2 ? 14 : 0,
                }}
              />
            ))}
            <ReferenceLine x={time} stroke={c.cursor} strokeOpacity={0.6} />
            <Line type="monotone" dataKey="elbow" stroke={c.line1} strokeWidth={2} dot={false} connectNulls isAnimationActive={false} />
            <Line type="monotone" dataKey="knee" stroke={c.line2} strokeWidth={2} dot={false} connectNulls isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <p className="mt-2 text-xs text-muted">
        Angles are projected onto the camera image. Compare recordings only when they were filmed from a similar angle.
      </p>
    </Card>
  )
}

export function ComingSoon({ title, phase, children, tone = 'default' }: {
  title: string
  phase: string
  children: ReactNode
  tone?: 'default' | 'ai'
}) {
  return (
    <Card
      title={
        <span className="flex items-center gap-2">
          {tone === 'ai' && <span className="rounded bg-ai/15 px-1.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-ai">AI</span>}
          {title}
        </span>
      }
      aside={<span className="text-xs text-muted">{phase}</span>}
    >
      <p className="text-sm text-muted">{children}</p>
    </Card>
  )
}
