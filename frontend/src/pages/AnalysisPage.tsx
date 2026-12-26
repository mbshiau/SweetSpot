import { useEffect, useMemo, useRef, useState, type RefObject } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { api, STAGE_LABELS, type Analysis, type PoseData } from '../api'
import { ComingSoon, MetricsPanel, MotionChart, PhaseStrip, QualityPanel } from '../components/AnalysisPanels'
import { Badge, Card, ConfidenceBadge, ProgressBar } from '../components/ui'
import { buttonPrimary, buttonSecondary, formatTime } from '../format'
import { VideoPlayer, type PlayerHandle } from '../components/VideoPlayer'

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
  const stages = ['preparing', 'tracking', 'analyzing', 'rendering']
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
          {result.serves.length > 1 &&
            result.serves.map((s, i) => (
              <button
                key={s.number}
                onClick={() => {
                  setServeIndex(i)
                  seek(s.start_time)
                }}
                className={i === serveIndex ? buttonPrimary : buttonSecondary}
              >
                Serve {s.number}
              </button>
            ))}
          <a href={api.overlayUrl(analysis.id)} className={buttonSecondary} download>
            Download annotated video
          </a>
        </div>
      </div>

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
            highlight={highlight}
            onTimeChange={setTime}
          />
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
          <SegmentPicker analysis={analysis} player={player} />
        </div>
      </div>

      {serve ? (
        <>
          <MetricsPanel serve={serve} onSeek={seek} />
          <MotionChart serve={serve} time={time} onSeek={seek} />
        </>
      ) : (
        <Card title="No serve detected">
          <p className="text-sm text-soft">
            SweetSpot could not find a serve in this video automatically. Use <strong>Analyse a segment</strong> to
            mark where the serve starts and ends, then run the analysis again.
          </p>
        </Card>
      )}

      <div className="grid gap-4 md:grid-cols-2">
        <ComingSoon title="Technique feedback" phase="Phase 4" tone="ai">
          Plain-language observations generated from the measurements above, with timestamps and clear limits.
          They are kept visually separate from measured data.
        </ComingSoon>
        <ComingSoon title="Professional comparison" phase="Phase 5">
          Side-by-side playback against a professional reference serve, aligned phase by phase.
        </ComingSoon>
      </div>
    </div>
  )
}

function SegmentPicker({ analysis, player }: { analysis: Analysis; player: RefObject<PlayerHandle | null> }) {
  const navigate = useNavigate()
  const [start, setStart] = useState<number | null>(analysis.segment?.[0] ?? null)
  const [end, setEnd] = useState<number | null>(analysis.segment?.[1] ?? null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const valid = start !== null && end !== null && end - start >= 0.5

  const run = async () => {
    if (!valid) return
    setBusy(true)
    setError(null)
    try {
      const next = await api.reanalyze(analysis.id, start!, end!)
      navigate(`/analysis/${next.id}`)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <Card title="Analyse a segment" aside={<Badge level="unknown">Manual</Badge>}>
      <p className="mb-3 text-xs text-muted">
        If the serve was missed or another movement was picked up, pause the video at the start and end of the
        serve and mark them here.
      </p>
      <div className="grid grid-cols-2 gap-2">
        <button className={buttonSecondary} onClick={() => setStart(player.current?.currentTime() ?? 0)}>
          Start {start !== null && <span className="font-mono text-xs text-accent-fg">{formatTime(start)}</span>}
        </button>
        <button className={buttonSecondary} onClick={() => setEnd(player.current?.currentTime() ?? 0)}>
          End {end !== null && <span className="font-mono text-xs text-accent-fg">{formatTime(end)}</span>}
        </button>
      </div>
      {start !== null && end !== null && !valid && (
        <p className="mt-2 text-xs text-moderate">The end must be at least half a second after the start.</p>
      )}
      <button className={`${buttonPrimary} mt-3 w-full`} disabled={!valid || busy} onClick={run}>
        {busy ? 'Starting…' : 'Re-run analysis on segment'}
      </button>
      {error && <p className="mt-2 text-xs text-low">{error}</p>}
    </Card>
  )
}
