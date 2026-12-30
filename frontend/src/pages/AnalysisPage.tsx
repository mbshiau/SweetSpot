import { useEffect, useMemo, useRef, useState, type RefObject } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { api, STAGE_LABELS, type Analysis, type BodyStatus, type PoseData, type ServeDetail, type ServeResult } from '../api'
import { PhaseStrip, QualityFlag } from '../components/AnalysisPanels'
import { Card, ProgressBar } from '../components/ui'
import { ScoresPanel } from '../components/ScoresPanel'
import { buttonPrimary, buttonSecondary, formatTime } from '../format'
import { VideoPlayer, type PlayerHandle } from '../components/VideoPlayer'
import { useComparison } from '../useComparison'
import { useBody } from '../useBody'
import { GroundstrokesPanel } from '../components/GroundstrokesPanel'
import { useServeDetail } from '../useServeDetail'

// Landmark indices of each arm, for highlighting the hitting arm in the overlay.
const ARM = { right: [12, 14, 16], left: [11, 13, 15] }

export function AnalysisPage() {
  const { id = '' } = useParams()
  return <AnalysisView key={id} id={id} />
}

function AnalysisView({ id }: { id: string }) {
  const [analysis, setAnalysis] = useState<Analysis | null>(null)
  const [pose, setPose] = useState<PoseData | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [serveIndex, setServeIndex] = useState(0)
  const [time, setTime] = useState(0)
  const player = useRef<PlayerHandle>(null)

  useEffect(() => {
    let timer: number | undefined
    let cancelled = false
    const load = async () => {
      try {
        const a = await api.getAnalysis(id)
        if (cancelled) return
        setAnalysis(a)
        if (a.status === 'completed') setPose(await api.getPose(id))
        else if (a.status !== 'failed') timer = window.setTimeout(load, 1000)
      } catch (e) {
        if (!cancelled) setError((e as Error).message)
      }
    }
    void load()
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [id])

  if (error) return <p className="text-low">{error}</p>
  if (!analysis) return <p className="text-muted">Loading…</p>

  if (analysis.status === 'queued' || analysis.status === 'processing') {
    return <Processing analysis={analysis} />
  }
  if (analysis.status === 'failed' || !analysis.result) {
    return (
      <Card title="The analysis could not be completed">
        <p className="text-sm text-soft">{analysis.error ?? 'Unknown error.'}</p>
        <Link to="/upload" className={`${buttonPrimary} mt-4`}>Upload another video</Link>
      </Card>
    )
  }

  return (
    <Results
      analysis={analysis}
      pose={pose}
      serveIndex={serveIndex}
      setServeIndex={setServeIndex}
      time={time}
      setTime={setTime}
      player={player}
    />
  )
}

function Processing({ analysis }: { analysis: Analysis }) {
  const stages = ['preparing', 'tracking', 'analyzing', 'rendering', 'body']
  const current = stages.indexOf(analysis.stage)
  return (
    <div className="mx-auto max-w-xl py-16">
      <Card title={analysis.video.original_filename}>
        <p className="text-sm text-muted">
          Analysing your serve. This usually takes under a minute for a short clip, and you can leave this page in
          the meantime.
        </p>
        <div className="my-5">
          <ProgressBar value={analysis.progress} />
        </div>
        <ol className="space-y-2 text-sm">
          {stages.map((stage, i) => (
            <li key={stage} className={i < current ? 'text-high' : i === current ? 'text-fg' : 'text-muted'}>
              {i < current ? '✓' : i === current ? '›' : '·'} {STAGE_LABELS[stage]}
            </li>
          ))}
        </ol>
      </Card>
    </div>
  )
}

function Results({ analysis, pose, serveIndex, setServeIndex, time, setTime, player }: {
  analysis: Analysis
  pose: PoseData | null
  serveIndex: number
  setServeIndex: (i: number) => void
  time: number
  setTime: (t: number) => void
  player: RefObject<PlayerHandle | null>
}) {
  const result = analysis.result!
  const serve = result.serves[serveIndex] ?? null
  const groundstrokes = result.groundstrokes ?? []
  const seek = (t: number) => player.current?.seek(t)
  const highlight = useMemo(() => (result.handedness ? ARM[result.handedness.side] : []), [result.handedness])
  const comparison = useComparison(analysis, serve)
  const body = useBody(analysis.id, serve, comparison.reference?.id ?? null, comparison.refServe)
  const detail = useServeDetail(analysis.id)
  // When the serve on screen starts or finishes its detailed analysis, load its body (and so its scores) again.
  const currentDetail = serve ? detail.byNumber.get(serve.number)?.state : undefined
  const { refresh: refreshBody } = body
  useEffect(() => {
    if (currentDetail) refreshBody()
  }, [currentDetail, refreshBody])

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <Link to="/dashboard" className="text-xs text-muted hover:text-fg">← Dashboard</Link>
          <h1 className="mt-1 text-2xl font-semibold text-fg">
            {groundstrokes.length === 0 ? 'Serve analysis' : result.serves.length === 0 ? 'Groundstroke analysis' : 'Analysis'}
          </h1>
          <p className="mt-1 text-sm text-muted">
            {analysis.video.original_filename}
            {result.handedness && ` · ${result.handedness.side}-handed`}
            {analysis.segment && ` · segment ${formatTime(analysis.segment[0])}–${formatTime(analysis.segment[1])}`}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <a href={api.overlayUrl(analysis.id)} className={buttonSecondary} download>
            Download annotated video
          </a>
        </div>
      </div>

      {analysis.segment && <SegmentNotice analysis={analysis} />}

      {result.warnings.map((w) => (
        <p key={w} className="rounded-lg border border-moderate/30 bg-moderate/10 px-4 py-3 text-sm text-moderate">{w}</p>
      ))}

      <QualityFlag quality={result.quality} />
      {serve && !serve.phase_order_consistent && (
        <p className="rounded-lg border border-moderate/30 bg-moderate/10 px-4 py-3 text-sm text-moderate">
          The detected phases are out of their usual order, so phase timings are uncertain.
        </p>
      )}

      {/* The video and its serve on the left; on wide screens, the scores beside it. */}
      <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_400px] xl:items-start">
        <div className="space-y-4">
          <VideoPlayer
            ref={player}
            src={api.videoUrl(analysis.id)}
            pose={pose}
            phases={serve?.phases ?? []}
            window={serve ? [serve.start_time, serve.end_time] : null}
            highlight={highlight}
            onTimeChange={setTime}
            pose3dUrl={api.pose3dUrl(analysis.id)}
            compare={comparison.spec}
            compareRequest={comparison.picked}
            bodies={body.sources}
            bodyNote={bodyNote(body.own)}
          />
          {(result.serves.length > 1 || result.serves.some((s) => {
            const state = detail.byNumber.get(s.number)?.state
            return state && state !== 'done' && state !== 'unavailable'
          })) && (
            <ServeCards
              src={api.videoUrl(analysis.id)}
              serves={result.serves}
              current={serveIndex}
              onPick={(i) => {
                setServeIndex(i)
                seek(result.serves[i].start_time)
              }}
              detail={detail.byNumber}
              onAnalyze={detail.analyze}
            />
          )}
          {detail.error && <p className="text-xs text-low">{detail.error}</p>}
          {serve && <PhaseStrip phases={serve.phases} current={time} onSeek={seek} />}
        </div>

        {serve || groundstrokes.length > 0 ? (
          <div className="space-y-4">
            {serve && (
              <ScoresPanel
                analysisId={analysis.id}
                serve={serve}
                bodyKey={body.sources.own ? `${body.sources.own.meta.version ?? 0}-${body.sources.own.meta.hmr ? 'hmr' : ''}` : ''}
                onSeek={seek}
              />
            )}
            {groundstrokes.length > 0 && (
              <GroundstrokesPanel analysisId={analysis.id} strokes={groundstrokes} time={time} onSeek={seek} />
            )}
          </div>
        ) : (
          <Card title="No serve or groundstroke detected">
            <p className="text-sm text-soft">
              {analysis.segment ? (
                <>There is no serve, forehand or backhand in the analysed part of this video, so nothing was measured. Analyse the whole video instead.</>
              ) : (
                <>
                  SweetSpot could not find a serve, forehand or backhand in this video. Check that whole strokes,
                  from the backswing (or the toss) to the follow-through, are in the video and that you are fully in
                  frame, then upload it again.
                </>
              )}
            </p>
          </Card>
        )}
      </div>

      {/* AI coaching feedback (components/FeedbackPanel.tsx) is built but switched off for now. */}
    </div>
  )
}

/** What is happening to the player's realistic body, for the 3D view; nothing once it is final. */
function bodyNote(status: BodyStatus | null): string | null {
  if (!status) return null
  if (status.status === 'queued' || status.status === 'running') {
    return `Building your 3D body… ${Math.round((status.progress ?? 0) * 100)}%`
  }
  if (status.status === 'ready' && status.improving) return 'Refining your 3D body from the video (HMR 2.0)… it updates by itself'
  if (status.status === 'failed') return 'Your 3D body could not be built: showing the simple figure'
  return null
}

/** One card per serve in the video, each showing its contact frame; picking one plays that serve. */
function ServeCards({ src, serves, current, onPick, detail, onAnalyze }: {
  src: string
  serves: ServeResult[]
  current: number
  onPick: (index: number) => void
  detail: Map<number, ServeDetail>
  onAnalyze: (number: number) => void
}) {
  return (
    <div className="flex snap-x gap-3 overflow-x-auto pb-1">
      {serves.map((s, i) => (
        <div key={s.number} className="w-44 shrink-0 snap-start">
        <button
          onClick={() => onPick(i)}
          className={`w-full rounded-xl border-2 bg-panel p-2 text-left transition-colors ${
            i === current ? 'border-accent' : 'border-transparent hover:border-line'
          }`}
        >
          <div className="relative aspect-video overflow-hidden rounded-lg bg-black">
            {/* The frame at contact, from the video itself (a media fragment, so only that frame loads). */}
            <video src={`${src}#t=${s.contact_time}`} className="size-full object-cover" preload="metadata" muted playsInline tabIndex={-1} />
            <span className="absolute inset-0 grid place-items-center">
              <svg viewBox="0 0 24 24" className="size-8 text-white drop-shadow" fill="none" stroke="currentColor" strokeWidth={2} strokeLinejoin="round">
                <path d="M7 4.5v15l12-7.5Z" />
              </svg>
            </span>
          </div>
          <div className="mt-2 flex items-baseline justify-between">
            <span className="text-sm font-semibold text-fg">Serve {s.number}</span>
            <span className="font-mono text-xs text-muted">{formatTime(s.contact_time)}</span>
          </div>
          <DetailBar detail={detail.get(s.number)} />
        </button>
        <AnalyzeServe detail={detail.get(s.number)} onAnalyze={() => onAnalyze(s.number)} />
        </div>
      ))}
    </div>
  )
}

/**
 * Along the bottom of a serve card: how far its detailed analysis has got. Two parts, the 3D body (most of the
 * time) then the racket; each is empty while waiting, has a highlight sliding across while under way, and fills
 * when done.
 */
function DetailBar({ detail }: { detail: ServeDetail | undefined }) {
  if (!detail || !['queued', 'running', 'done'].includes(detail.state)) return null
  const done = detail.state === 'done'
  const parts = [
    { key: 'body', grow: 'flex-[3]' },
    { key: 'racket', grow: 'flex-1' },
  ].map((p) => {
    const reached = done || (detail.step === 'racket' && p.key === 'body')
    const active = detail.state === 'running' && detail.step === p.key
    return { ...p, reached, active }
  })
  const label = done
    ? 'Analyzed: the detailed 3D body and racket tracking are done'
    : detail.state === 'queued'
      ? `Queued: waiting for the serves before it (${detail.step === 'racket' ? 'racket tracking' : 'detailed 3D body'})`
      : detail.step === 'racket'
        ? 'Analyzing: tracking the racket'
        : 'Analyzing: building the detailed 3D body'
  return (
    <div className="mt-2 flex gap-1" title={label} role="progressbar" aria-label={label}>
      {parts.map((p) => (
        <span key={p.key} className={`relative h-1 overflow-hidden rounded-full ${p.grow} ${p.reached ? 'bg-high' : 'bg-fg/10'}`}>
          {p.active && <span className="progress-slide absolute inset-y-0 left-0 w-2/5 rounded-full bg-accent" />}
        </span>
      ))}
    </div>
  )
}

/** Under a serve card, when its detailed analysis has not run or failed: a button to start it. */
function AnalyzeServe({ detail, onAnalyze }: { detail: ServeDetail | undefined; onAnalyze: () => void }) {
  if (!detail || (detail.state !== 'idle' && detail.state !== 'failed')) return null
  const base = 'mt-1.5 flex w-full items-center justify-center gap-1.5 rounded-lg px-2 py-1.5 text-xs font-medium'
  return (
    <div>
      <button
        onClick={onAnalyze}
        className={`${base} border border-line bg-panel-2 text-soft transition hover:border-muted/50 hover:text-fg`}
        title="Build the detailed 3D body (HMR 2.0) and track the racket. About a minute or two."
      >
        {detail.state === 'failed' ? 'Retry analysis' : 'Analyze serve'}
      </button>
      {detail.state === 'failed' && (
        <p className="mt-1 line-clamp-2 text-[11px] text-low" title={detail.error ?? undefined}>
          Failed{detail.error ? `: ${detail.error}` : ''}
        </p>
      )}
    </div>
  )
}

function useReanalyze(analysis: Analysis) {
  const navigate = useNavigate()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const run = async (segment?: [number, number]) => {
    setBusy(true)
    setError(null)
    try {
      const next = await api.reanalyze(analysis.id, segment)
      navigate(`/analysis/${next.id}`)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  return { run, busy, error }
}

function SegmentNotice({ analysis }: { analysis: Analysis }) {
  const { run, busy, error } = useReanalyze(analysis)
  const [start, end] = analysis.segment!
  return (
    <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-chart-2/40 bg-chart-2/10 px-4 py-3">
      <p className="text-sm text-fg">
        This analysis only covers{' '}
        <span className="font-mono">{formatTime(start)}–{formatTime(end)}</span> ({(end - start).toFixed(1)} s) of
        the video.
        {error && <span className="ml-2 text-low">{error}</span>}
      </p>
      <button className={buttonSecondary} disabled={busy} onClick={() => run()}>
        {busy ? 'Starting…' : 'Analyse whole video'}
      </button>
    </div>
  )
}
