import type { ReactNode } from 'react'
import { Link } from 'react-router-dom'
import type { Level, QualityLevel } from '../api'
import { capitalize } from '../format'

export function Logo({ className = '' }: { className?: string }) {
  return (
    <Link to="/" className={`flex items-center gap-2 font-semibold tracking-tight text-white ${className}`}>
      <svg viewBox="0 0 32 32" className="size-6" aria-hidden>
        <circle cx="16" cy="16" r="14" fill="var(--color-accent)" />
        <path
          d="M5 8c6 3 6 13 0 16M27 8c-6 3-6 13 0 16"
          fill="none"
          stroke="var(--color-ink)"
          strokeWidth="2"
          strokeLinecap="round"
        />
      </svg>
      SweetSpot
    </Link>
  )
}

export function Card({ title, aside, children, className = '' }: {
  title?: ReactNode
  aside?: ReactNode
  children: ReactNode
  className?: string
}) {
  return (
    <section className={`rounded-xl border border-line bg-panel ${className}`}>
      {(title || aside) && (
        <header className="flex items-center justify-between gap-3 border-b border-line px-5 py-3">
          <h2 className="text-sm font-semibold tracking-wide text-white">{title}</h2>
          {aside}
        </header>
      )}
      <div className="p-5">{children}</div>
    </section>
  )
}

const LEVEL_STYLES: Record<string, string> = {
  high: 'text-high bg-high/10 ring-high/30',
  good: 'text-high bg-high/10 ring-high/30',
  suitable: 'text-high bg-high/10 ring-high/30',
  moderate: 'text-moderate bg-moderate/10 ring-moderate/30',
  fair: 'text-moderate bg-moderate/10 ring-moderate/30',
  limited: 'text-moderate bg-moderate/10 ring-moderate/30',
  low: 'text-low bg-low/10 ring-low/30',
  poor: 'text-low bg-low/10 ring-low/30',
  unsuitable: 'text-low bg-low/10 ring-low/30',
}

const LEVEL_TEXT: Record<string, string> = {
  high: 'High confidence',
  moderate: 'Moderate confidence',
  low: 'Low confidence',
  not_assessed: 'Not assessed',
}

export function Badge({ level, children }: { level: string; children?: ReactNode }) {
  const style = LEVEL_STYLES[level] ?? 'text-muted bg-white/5 ring-white/10'
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full px-2 py-0.5 text-xs font-medium ring-1 ${style}`}>
      <span className="size-1.5 rounded-full bg-current" />
      {children ?? LEVEL_TEXT[level] ?? capitalize(level)}
    </span>
  )
}

export function ConfidenceBadge({ level, short = false }: { level: Level; short?: boolean }) {
  return <Badge level={level}>{short ? capitalize(level) : undefined}</Badge>
}

export function QualityValue({ level }: { level: QualityLevel | Level }) {
  return <Badge level={level}>{level === 'not_assessed' ? 'Not assessed' : capitalize(level)}</Badge>
}

export function ProgressBar({ value }: { value: number }) {
  return (
    <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/5">
      <div
        className="h-full rounded-full bg-accent transition-[width] duration-500"
        style={{ width: `${Math.round(Math.min(1, Math.max(0, value)) * 100)}%` }}
      />
    </div>
  )
}
