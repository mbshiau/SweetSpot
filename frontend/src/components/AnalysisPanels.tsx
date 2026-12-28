import type { Phase, Quality } from '../api'
import { Card } from './ui'
import { formatTime } from '../format'

type QualityIssue = { label: string; detail: string; severe: boolean }

/** What about the recording held the analysis back, worst first; empty when nothing did. */
function qualityIssues(q: Quality): QualityIssue[] {
  const issues: QualityIssue[] = []
  const add = (level: string, label: string, fair: string, poor: string) => {
    if (level === 'poor' || level === 'low') issues.push({ label, detail: poor, severe: true })
    else if (level === 'fair' || level === 'moderate') issues.push({ label, detail: fair, severe: false })
  }
  if (!['side', 'oblique'].includes(q.camera_view.label)) {
    issues.push({ label: 'Camera angle', detail: `Filmed from the ${q.camera_view.name.toLowerCase()}: a side or angled view measures the serve best.`, severe: false })
  }
  add(q.player_visibility.level, 'Player visibility', 'You are partly hidden in some frames.', 'You are hidden or out of frame in much of the video.')
  add(q.joint_tracking.level, 'Joint tracking', 'Some joints were hard to follow.', 'Many joints could not be followed reliably.')
  add(
    q.framing.level,
    'Framing',
    'You are small in the frame.',
    q.framing.cut_off ? 'Part of your body leaves the frame.' : 'You are very small in the frame.',
  )
  add(q.frame_rate.level, 'Frame rate', `${q.frame_rate.fps.toFixed(0)} fps blurs the fastest part of the swing.`, `${q.frame_rate.fps.toFixed(0)} fps is too few frames to catch the swing.`)
  add(q.resolution.level, 'Resolution', `${q.resolution.width}×${q.resolution.height} is on the low side.`, `${q.resolution.width}×${q.resolution.height} is too low for fine detail.`)
  add(q.lighting.level, 'Lighting', 'The video is a little dark or bright.', 'The video is too dark or too bright.')
  add(q.sharpness.level, 'Sharpness', 'The video is slightly blurry.', 'The video is blurry.')
  return issues.sort((x, y) => Number(y.severe) - Number(x.severe))
}

/** Shown only when the recording was bad: what was wrong with it (worst first) and how to film better. */
export function QualityFlag({ quality }: { quality: Quality }) {
  const issues = qualityIssues(quality)
  // Front-on phone video at 30 fps (only fair) is the usual case and analyses well: flag only real problems.
  if (quality.suitability.level !== 'unsuitable' && !issues.some((i) => i.severe)) return null
  const bad = quality.suitability.level === 'unsuitable'
  return (
    <div className={`rounded-xl border px-4 py-3 ${bad ? 'border-low/40 bg-low/10' : 'border-moderate/40 bg-moderate/10'}`}>
      <p className={`text-sm font-semibold ${bad ? 'text-low' : 'text-moderate'}`}>
        {bad ? 'This recording is too poor to trust the measurements' : 'Recording problems make some measurements less reliable'}
      </p>
      {issues.length > 0 && (
        <ul className="mt-2 flex flex-wrap gap-2">
          {issues.map((i) => (
            <li
              key={i.label}
              title={i.detail}
              className={`rounded-full border px-2.5 py-1 text-xs ${
                i.severe ? 'border-low/40 bg-low/10 text-low' : 'border-moderate/40 bg-moderate/10 text-moderate'
              }`}
            >
              <span className="font-semibold">{i.label}</span> <span className="text-soft">· {i.detail}</span>
            </li>
          ))}
        </ul>
      )}
      {quality.recommendations.length > 0 && (
        <p className="mt-2 text-sm text-soft">
          <span className="font-medium text-fg">Next time: </span>
          {quality.recommendations.join(' ')}
        </p>
      )}
    </div>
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
