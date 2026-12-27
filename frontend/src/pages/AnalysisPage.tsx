import { useEffect, useMemo, useRef, useState, type RefObject } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { api, STAGE_LABELS, type Analysis, type Metric, type PoseData, type ServeResult } from '../api'
import { MetricsPanel, MotionChart, PhaseStrip, QualityPanel } from '../components/AnalysisPanels'
import { Badge, Card, ConfidenceBadge, ProgressBar } from '../components/ui'
import { buttonPrimary, buttonSecondary, formatTime } from '../format'
import { VideoPlayer, type PlayerHandle } from '../components/VideoPlayer'
import { ComparePanel, ReferenceControl } from '../components/ComparePanel'
import { useComparison } from '../useComparison'
import { useBody } from '../useBody'
import { BodyPanel } from '../components/BodyPanel'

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
  const seek = (t: number) => player.current?.seek(t)
  const highlight = useMemo(() => (result.handedness ? ARM[result.handedness.side] : []), [result.handedness])
  const [selection, setSelection] = useState<[number | null, number | null]>(analysis.segment ?? [null, null])
  const [focusKey, setFocusKey] = useState<string | null>(null)
  const focus = serve?.metrics.find((m) => m.key === focusKey) ?? null
  const comparison = useComparison(analysis, serve)
  const body = useBody(analysis.id, serve, comparison.reference?.id ?? null, comparison.refServe)
  const showMetric = (metric: Metric) => {
    setFocusKey(metric.key)
    const g = metric.geometry
    const frame = g?.kind === 'duration' ? g.from_frame : metric.frame
    const t = pose ? pose.times[frame] + 0.25 / pose.fps : metric.time
    player.current?.show(t)
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <Link to="/dashboard" className="text-xs text-muted hover:text-fg">← Dashboard</Link>
          <h1 className="mt-1 text-2xl font-semibold text-fg">Serve analysis</h1>
          <p className="mt-1 text-sm text-muted">
            {analysis.video.original_filename}
            {result.handedness && ` · ${result.handedness.side}-handed`}
            {analysis.segment && ` · segment ${formatTime(analysis.segment[0])}–${formatTime(analysis.segment[1])}`}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <ReferenceControl analysis={analysis} onChange={comparison.reload} />
          <a href={api.overlayUrl(analysis.id)} className={buttonSecondary} download>
            Download annotated video
          </a>
        </div>
      </div>

      {analysis.segment && <SegmentNotice analysis={analysis} />}

      {result.warnings.map((w) => (
        <p key={w} className="rounded-lg border border-moderate/30 bg-moderate/10 px-4 py-3 text-sm text-moderate">{w}</p>
      ))}

      <div className="grid gap-6 xl:grid-cols-[1fr_380px]">
        <div className="space-y-4">
          <VideoPlayer
            ref={player}
            src={api.videoUrl(analysis.id)}
            pose={pose}
            phases={serve?.phases ?? []}
            window={serve ? [serve.start_time, serve.end_time] : null}
            selection={selection}
            focus={focus}
            onClearFocus={() => setFocusKey(null)}
            highlight={highlight}
            onTimeChange={setTime}
            pose3dUrl={api.pose3dUrl(analysis.id)}
            compare={comparison.spec}
            compareRequest={comparison.picked}
            bodies={body.sources}
          />
          {result.serves.length > 1 && (
            <ServeCards
              src={api.videoUrl(analysis.id)}
              serves={result.serves}
              current={serveIndex}
              onPick={(i) => {
                setServeIndex(i)
                seek(result.serves[i].start_time)
              }}
            />
          )}
          {serve && <PhaseStrip phases={serve.phases} current={time} onSeek={seek} />}
        </div>
        <div className="space-y-4">
          {serve && (
            <Card title="Overall" aside={<ConfidenceBadge level={serve.confidence.level} />}>
              <p className="text-sm text-soft">
                Serve {serve.number} of {result.serves.length}, contact at{' '}
                <button onClick={() => seek(serve.contact_time)} className="font-mono text-accent-fg hover:underline">
                  {formatTime(serve.contact_time)}
                </button>
                .
              </p>
              {!serve.phase_order_consistent && (
                <p className="mt-2 text-xs text-moderate">
                  The detected phases are out of their usual order, so phase timings are uncertain.
                </p>
              )}
            </Card>
          )}
          <QualityPanel quality={result.quality} />
          <SegmentPicker analysis={analysis} player={player} selection={selection} onChange={setSelection} />
        </div>
      </div>

      {serve ? (
        <>
          <MetricsPanel serve={serve} onSeek={seek} focused={focusKey} onFocus={showMetric} />
          <MotionChart serve={serve} time={time} onSeek={seek} />
        </>
      ) : (
        <Card title="No serve detected">
          <p className="text-sm text-soft">
            {analysis.segment ? (
              <>
                There is no serve in the selected segment, so nothing was measured. Mark a segment that covers a
                whole serve, from the toss to the follow-through, or analyse the whole video.
              </>
            ) : (
              <>
                SweetSpot could not find a serve in this video automatically. Use <strong>Analyse a segment</strong>{' '}
                to mark where the serve starts and ends, then run the analysis again.
              </>
            )}
          </p>
        </Card>
      )}

      {/* AI coaching feedback (components/FeedbackPanel.tsx) is built but switched off for now. */}
      {serve && <BodyPanel serve={serve} body={body} refName={comparison.spec ? comparison.reference?.name ?? null : null} />}
      {serve && <ComparePanel analysis={analysis} serve={serve} comparison={comparison} />}
    </div>
  )
}

/** One card per serve in the video, each showing its contact frame; picking one plays that serve. */
function ServeCards({ src, serves, current, onPick }: {
  src: string
  serves: ServeResult[]
  current: number
  onPick: (index: number) => void
}) {
  return (
    <div className="flex snap-x gap-3 overflow-x-auto pb-1">
      {serves.map((s, i) => (
        <button
          key={s.number}
          onClick={() => onPick(i)}
          className={`w-44 shrink-0 snap-start rounded-xl border-2 bg-panel p-2 text-left transition-colors ${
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
        </button>
      ))}
    </div>
  )
}

// A serve takes roughly 2-4 seconds from the toss to the follow-through.
const SHORT_SEGMENT_S = 2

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
        the video, marked in blue on the timeline.
        {error && <span className="ml-2 text-low">{error}</span>}
      </p>
      <button className={buttonSecondary} disabled={busy} onClick={() => run()}>
        {busy ? 'Starting…' : 'Analyse whole video'}
      </button>
    </div>
  )
}

function SegmentPicker({ analysis, player, selection, onChange }: {
  analysis: Analysis
  player: RefObject<PlayerHandle | null>
  selection: [number | null, number | null]
  onChange: (selection: [number | null, number | null]) => void
}) {
  const { run, busy, error } = useReanalyze(analysis)
  const [start, end] = selection
  const length = start !== null && end !== null ? end - start : null
  const valid = length !== null && length >= 0.5
  const now = () => player.current?.currentTime() ?? 0

  return (
    <Card title="Analyse a segment" aside={<Badge level="unknown">Manual</Badge>}>
      <p className="mb-3 text-xs text-muted">
        If the serve was missed or another movement was picked up, pause the video just before the toss and mark
        the start, then pause after the follow-through and mark the end. The selection shows in blue on the
        timeline.
      </p>
      <div className="grid grid-cols-2 gap-2">
        <button className={buttonSecondary} onClick={() => onChange([now(), end])}>
          Start {start !== null && <span className="font-mono text-xs text-accent-fg">{formatTime(start)}</span>}
        </button>
        <button className={buttonSecondary} onClick={() => onChange([start, now()])}>
          End {end !== null && <span className="font-mono text-xs text-accent-fg">{formatTime(end)}</span>}
        </button>
      </div>
      {length !== null && !valid && (
        <p className="mt-2 text-xs text-moderate">The end must be at least half a second after the start.</p>
      )}
      {valid && length < SHORT_SEGMENT_S && (
        <p className="mt-2 text-xs text-moderate">
          This selection is only {length.toFixed(1)} s long. A serve usually takes 2–4 seconds from the toss to the
          follow-through, so it may not contain a whole serve.
        </p>
      )}
      <button className={`${buttonPrimary} mt-3 w-full`} disabled={!valid || busy} onClick={() => run([start!, end!])}>
        {busy ? 'Starting…' : 'Re-run analysis on segment'}
      </button>
      {(start !== null || end !== null) && (
        <button className="mt-2 w-full text-xs text-muted hover:text-fg" onClick={() => onChange([null, null])}>
          Clear selection
        </button>
      )}
      {analysis.segment && (
        <button className={`${buttonSecondary} mt-2 w-full`} disabled={busy} onClick={() => run()}>
          Analyse whole video instead
        </button>
      )}
      {error && <p className="mt-2 text-xs text-low">{error}</p>}
    </Card>
  )
}
