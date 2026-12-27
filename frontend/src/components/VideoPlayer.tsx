import { lazy, Suspense, useCallback, useEffect, useImperativeHandle, useRef, useState, type ReactNode, type Ref } from 'react'
import type { Metric, Phase, PoseData } from '../api'
import { drawPose, frameAt } from '../pose'
import { formatTime } from '../format'
import { drawMeasurement, formatMetric, metricFrames } from '../measurement'
import type { CompareSpec } from './Pose3DView'
import type { BodySource } from '../body'

// three.js is large, so the 3D view loads only when it is first opened.
const Pose3DView = lazy(() => import('./Pose3DView').then((m) => ({ default: m.Pose3DView })))

type Mode = 'video' | '3d' | 'overlay'

const MODES: { mode: Mode; label: string; icon: ReactNode }[] = [
  { mode: 'video', label: 'Video', icon: <path d="m16 13 5.2 3.5a.5.5 0 0 0 .8-.4V7.9a.5.5 0 0 0-.8-.4L16 11M4 6h10a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2Z" /> },
  { mode: '3d', label: 'Full 3D', icon: <path d="M21 8a2 2 0 0 0-1-1.7l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.7l7 4a2 2 0 0 0 2 0l7-4a2 2 0 0 0 1-1.7ZM3.3 7 12 12l8.7-5M12 22V12" /> },
  { mode: 'overlay', label: 'Overlay', icon: <path d="M12.8 2.2a2 2 0 0 0-1.6 0L2.6 6.1a1 1 0 0 0 0 1.8l8.6 3.9a2 2 0 0 0 1.6 0l8.6-3.9a1 1 0 0 0 0-1.8ZM2 12l9.2 4.2a2 2 0 0 0 1.6 0L22 12M2 17l9.2 4.2a2 2 0 0 0 1.6 0L22 17" /> },
]

export type PlayerHandle = {
  seek: (time: number) => void
  currentTime: () => number
  /** Pauses on the given time and scrolls the player into view. */
  show: (time: number) => void
}

type Props = {
  src: string
  pose: PoseData | null
  phases: Phase[]
  window?: [number, number] | null
  /** A user-selected segment to mark on the timeline; either end may still be unset. */
  selection?: [number | null, number | null]
  /** A metric to explain on the video: drawn on the frame(s) it was measured on. */
  focus?: Metric | null
  onClearFocus?: () => void
  highlight?: number[]
  onTimeChange?: (time: number) => void
  /** 3D pose data for the 3D view; the view is offered when given. */
  pose3dUrl?: string
  /** A reference serve to show next to the player in the 3D view. */
  compare?: CompareSpec | null
  /** Changes when the user picks a reference: opens the 3D view next to the video. */
  compareRequest?: number
  bodies?: { own: BodySource | null; ref: BodySource | null }
  ref?: Ref<PlayerHandle>
}

const SPEEDS = [0.1, 0.25, 0.5, 1]

type VideoWithFrameCallback = HTMLVideoElement & {
  requestVideoFrameCallback?: (cb: (now: number, meta: { mediaTime: number }) => void) => number
  cancelVideoFrameCallback?: (handle: number) => void
}

export function VideoPlayer({ src, pose, phases, window: serveWindow, selection, focus = null, onClearFocus, highlight = [], onTimeChange, pose3dUrl, compare = null, compareRequest = 0, bodies, ref }: Props) {
  const videoRef = useRef<VideoWithFrameCallback>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const wrapRef = useRef<HTMLDivElement>(null)
  const [playing, setPlaying] = useState(false)
  const [time, setTime] = useState(0)
  const [duration, setDuration] = useState(0)
  const [speed, setSpeed] = useState(0.25)
  const [showSkeleton, setShowSkeleton] = useState(true)
  // Whether the current frame is one the focused metric was measured on (drawn on the canvas when it is).
  const [onMeasuredFrame, setOnMeasuredFrame] = useState(false)
  const [mode, setMode] = useState<Mode>('video')
  // Picking a comparison opens the 3D view next to the video.
  const [lastRequest, setLastRequest] = useState(compareRequest)
  if (compareRequest !== lastRequest) {
    setLastRequest(compareRequest)
    if (mode === 'video') setMode('overlay')
  }

  const fps = pose?.fps ?? 30
  // "serve": the player plays and shows only the serve (its window); "all": the whole video.
  const [scope, setScope] = useState<'serve' | 'all'>('serve')
  const clipped = scope === 'serve' && !!serveWindow
  const range: [number, number] = clipped ? serveWindow! : [0, duration]
  const rangeRef = useRef<[number, number] | null>(null)
  const windowStart = clipped ? serveWindow![0] : null
  const windowEnd = clipped ? serveWindow![1] : null

  const draw = useCallback(
    (mediaTime: number) => {
      const video = videoRef.current
      const canvas = canvasRef.current
      if (!video || !canvas) return
      const rect = canvas.getBoundingClientRect()
      const dpr = window.devicePixelRatio || 1
      if (canvas.width !== Math.round(rect.width * dpr) || canvas.height !== Math.round(rect.height * dpr)) {
        canvas.width = Math.round(rect.width * dpr)
        canvas.height = Math.round(rect.height * dpr)
      }
      const ctx = canvas.getContext('2d')
      if (!ctx) return
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      ctx.clearRect(0, 0, rect.width, rect.height)
      if (!pose || !video.videoWidth) return
      const frame = frameAt(pose, mediaTime)
      if (!showSkeleton && !focus) return

      // The video is letterboxed (object-contain); find the area it actually occupies.
      const aspect = video.videoWidth / video.videoHeight
      let width = rect.width
      let height = width / aspect
      if (height > rect.height) {
        height = rect.height
        width = height * aspect
      }
      const box = { x: (rect.width - width) / 2, y: (rect.height - height) / 2, width, height }
      const measured = focus ? metricFrames(focus).includes(frame) : false
      if (showSkeleton) drawPose(ctx, pose.frames[frame], box, highlight, measured)
      if (focus && measured) drawMeasurement(ctx, pose, frame, focus, box)
      setOnMeasuredFrame(measured)
    },
    [pose, showSkeleton, highlight, focus],
  )

  // While only the serve is shown, playback stops at the end of the serve.
  const holdInServe = useCallback((video: HTMLVideoElement, t: number) => {
    const r = rangeRef.current
    if (r && !video.paused && t >= r[1]) {
      video.pause()
      video.currentTime = r[1]
    }
  }, [])

  // Redraw on every presented video frame when supported, otherwise on animation frames.
  useEffect(() => {
    const video = videoRef.current
    if (!video) return
    let handle = 0
    let raf = 0
    if (video.requestVideoFrameCallback) {
      const tick = (_: number, meta: { mediaTime: number }) => {
        holdInServe(video, meta.mediaTime)
        draw(meta.mediaTime)
        handle = video.requestVideoFrameCallback!(tick)
      }
      handle = video.requestVideoFrameCallback(tick)
    } else {
      const loop = () => {
        holdInServe(video, video.currentTime)
        draw(video.currentTime)
        raf = requestAnimationFrame(loop)
      }
      raf = requestAnimationFrame(loop)
    }
    const redraw = () => draw(video.currentTime)
    video.addEventListener('seeked', redraw)
    window.addEventListener('resize', redraw)
    redraw()
    return () => {
      if (handle && video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(handle)
      cancelAnimationFrame(raf)
      video.removeEventListener('seeked', redraw)
      window.removeEventListener('resize', redraw)
    }
  }, [draw, holdInServe])

  useEffect(() => {
    if (videoRef.current) videoRef.current.playbackRate = speed
  }, [speed])

  const seek = useCallback((t: number) => {
    const video = videoRef.current
    if (!video) return
    const r = rangeRef.current
    if (r) t = Math.max(r[0], Math.min(r[1], t))
    video.currentTime = Math.max(0, Math.min(t, video.duration || t))
  }, [])

  // Showing only the serve (or another serve): start at its beginning when the playhead is outside it.
  useEffect(() => {
    rangeRef.current = windowStart === null || windowEnd === null ? null : [windowStart, windowEnd]
    const video = videoRef.current
    if (!video || windowStart === null || windowEnd === null) return
    if (video.currentTime < windowStart || video.currentTime > windowEnd) video.currentTime = windowStart
  }, [windowStart, windowEnd])

  useImperativeHandle(
    ref,
    () => ({
      seek,
      currentTime: () => videoRef.current?.currentTime ?? 0,
      show: (t: number) => {
        videoRef.current?.pause()
        seek(t)
        wrapRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
      },
    }),
    [seek],
  )

  const toggle = () => {
    const video = videoRef.current
    if (!video) return
    if (video.paused) {
      // At the end of the serve, play it again from the start.
      const r = rangeRef.current
      if (r && video.currentTime >= r[1] - 0.5 / fps) video.currentTime = r[0]
      void video.play()
    } else video.pause()
  }

  const step = (frames: number) => {
    videoRef.current?.pause()
    seek((videoRef.current?.currentTime ?? 0) + frames / fps)
  }

  const currentPhase = [...phases].reverse().find((p) => time >= p.time - 0.5 / fps)
  const showPhase = currentPhase && serveWindow && time <= serveWindow[1] && time >= serveWindow[0]

  return (
    <div className="overflow-hidden rounded-xl border border-line bg-black">
      <div ref={wrapRef} className="relative flex aspect-video max-h-[70vh] w-full bg-black">
        <div className="relative h-full w-full">
        <video
          ref={videoRef}
          src={src}
          className="absolute inset-0 size-full object-contain"
          playsInline
          muted
          preload="auto"
          onClick={toggle}
          onPlay={() => setPlaying(true)}
          onPause={() => setPlaying(false)}
          onLoadedMetadata={(e) => {
            setDuration(e.currentTarget.duration)
            e.currentTarget.playbackRate = speed
          }}
          onTimeUpdate={(e) => {
            setTime(e.currentTarget.currentTime)
            onTimeChange?.(e.currentTarget.currentTime)
          }}
          onSeeked={(e) => {
            setTime(e.currentTarget.currentTime)
            onTimeChange?.(e.currentTarget.currentTime)
          }}
        />
        <canvas ref={canvasRef} className="pointer-events-none absolute inset-0 size-full" />
        {focus && pose && (
          <MeasurementChip
            metric={focus}
            pose={pose}
            onFrame={onMeasuredFrame}
            onSeek={seek}
            onClose={onClearFocus}
          />
        )}
        {showPhase && (
          <div className="pointer-events-none absolute left-3 top-3 rounded-md bg-black/70 px-2.5 py-1 text-xs font-semibold text-accent backdrop-blur">
            {currentPhase.label}
          </div>
        )}
        </div>
        {pose3dUrl && mode !== 'video' && (
          <div className="absolute inset-0 z-10">
            <Suspense fallback={<div className="p-6 text-sm text-muted">Loading 3D view…</div>}>
              <Pose3DView url={pose3dUrl} video={videoRef} phases={phases} compare={compare} bodies={bodies} layout={mode === 'overlay' ? 'overlay' : 'side'} />
            </Suspense>
            {showPhase && (
              <div className="pointer-events-none absolute left-3 top-3 rounded-md bg-black/70 px-2.5 py-1 text-xs font-semibold text-accent backdrop-blur">
                {currentPhase.label}
              </div>
            )}
          </div>
        )}
        {pose3dUrl && (
          <div className="absolute left-1/2 top-3 z-20 flex -translate-x-1/2 gap-1 rounded-2xl border border-white/10 bg-black/80 p-1 backdrop-blur">
            {MODES.map(({ mode: m, label, icon }) => (
              <button
                key={m}
                onClick={() => setMode(m)}
                className={`flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-semibold transition-colors ${
                  m === mode ? 'bg-white/90 text-neutral-900' : 'text-white/70 hover:text-white'
                }`}
              >
                <svg viewBox="0 0 24 24" className="size-4" fill="none" stroke="currentColor" strokeWidth={2} strokeLinecap="round" strokeLinejoin="round">
                  {icon}
                </svg>
                {label}
              </button>
            ))}
          </div>
        )}
      </div>

      <div className="space-y-3 border-t border-line bg-panel px-4 py-3">
        <Timeline
          range={range}
          time={time}
          phases={phases}
          window={serveWindow}
          selection={selection}
          span={focus?.geometry?.kind === 'duration' && pose ? [pose.times[focus.geometry.from_frame], pose.times[focus.geometry.to_frame]] : null}
          onSeek={seek}
        />
        <div className="flex flex-wrap items-center gap-2 text-sm">
          <button onClick={toggle} className="rounded-md bg-fg/5 px-3 py-1.5 font-medium text-fg hover:bg-fg/10">
            {playing ? 'Pause' : 'Play'}
          </button>
          <button onClick={() => step(-1)} className="rounded-md px-2 py-1.5 text-muted hover:bg-fg/5 hover:text-fg" title="Previous frame">
            ◀ frame
          </button>
          <button onClick={() => step(1)} className="rounded-md px-2 py-1.5 text-muted hover:bg-fg/5 hover:text-fg" title="Next frame">
            frame ▶
          </button>
          <span className="ml-1 font-mono text-xs text-muted" title={clipped ? `${formatTime(time)} in the whole video` : undefined}>
            {formatTime(Math.max(0, time - range[0]))} / {formatTime(Math.max(0, range[1] - range[0]))}
          </span>
          <div className="ml-auto flex items-center gap-1">
            {serveWindow && (
              <div className="mr-3 flex rounded-full border border-line p-0.5 text-xs" title="Play only the serve, or the whole video">
                {(['serve', 'all'] as const).map((s) => (
                  <button
                    key={s}
                    onClick={() => setScope(s)}
                    className={`rounded-full px-2.5 py-0.5 font-medium ${s === scope ? 'bg-fg/10 text-fg' : 'text-muted hover:text-fg'}`}
                  >
                    {s === 'serve' ? 'Serve' : 'All'}
                  </button>
                ))}
              </div>
            )}
            {SPEEDS.map((s) => (
              <button
                key={s}
                onClick={() => setSpeed(s)}
                className={`rounded-md px-2 py-1 font-mono text-xs ${s === speed ? 'bg-accent text-on-accent' : 'text-muted hover:bg-fg/5 hover:text-fg'}`}
              >
                {s}×
              </button>
            ))}
            <label className="ml-3 flex cursor-pointer items-center gap-2 text-xs text-muted">
              <input
                type="checkbox"
                checked={showSkeleton}
                onChange={(e) => setShowSkeleton(e.target.checked)}
                className="accent-[var(--color-accent)]"
              />
              Skeleton
            </label>
          </div>
        </div>
      </div>
    </div>
  )
}

function Timeline({ range, time, phases, window: serveWindow, selection, span, onSeek }: {
  /** The stretch of the video the timeline spans (s). */
  range: [number, number]
  time: number
  phases: Phase[]
  window?: [number, number] | null
  selection?: [number | null, number | null]
  span?: [number, number] | null
  onSeek: (t: number) => void
}) {
  const [from, to] = range
  const duration = to - from
  const inside = (t: number) => t >= from - 1e-3 && t <= to + 1e-3
  const pct = (t: number) => (duration > 0 ? `${((Math.max(from, Math.min(to, t)) - from) / duration) * 100}%` : '0%')
  const width = (a: number, b: number) =>
    duration > 0 ? `${(Math.max(0, Math.min(to, b) - Math.max(from, a)) / duration) * 100}%` : '0%'
  const [selStart, selEnd] = selection ?? [null, null]
  return (
    <div
      className="relative h-8 cursor-pointer select-none"
      onClick={(e) => {
        const rect = e.currentTarget.getBoundingClientRect()
        onSeek(from + ((e.clientX - rect.left) / rect.width) * duration)
      }}
    >
      <div className="absolute inset-x-0 top-1/2 h-1 -translate-y-1/2 rounded-full bg-fg/10" />
      {duration > 0 && span && (
        <div
          className="pointer-events-none absolute top-1/2 h-2.5 -translate-y-1/2 rounded-full border-2 border-accent bg-accent/25"
          style={{ left: pct(span[0]), width: width(span[0], span[1]) }}
          title="Measured duration"
        />
      )}
      {duration > 0 && selStart !== null && selEnd !== null && selEnd > selStart && (
        <div
          className="pointer-events-none absolute inset-y-0 rounded-sm border-x-2 border-chart-2 bg-chart-2/15"
          style={{ left: pct(selStart), width: width(selStart, selEnd) }}
          title="Selected segment"
        />
      )}
      {duration > 0 &&
        [selStart, selEnd].map(
          (t, i) =>
            t !== null &&
            inside(t) &&
            !(selStart !== null && selEnd !== null && selEnd > selStart) && (
              <div key={i} className="pointer-events-none absolute inset-y-0 w-0.5 bg-chart-2" style={{ left: pct(t) }} />
            ),
        )}
      {serveWindow && duration > 0 && (
        <div
          className="absolute top-1/2 h-1 -translate-y-1/2 rounded-full bg-accent/30"
          style={{ left: pct(serveWindow[0]), width: width(serveWindow[0], serveWindow[1]) }}
        />
      )}
      {duration > 0 &&
        phases.filter((p) => inside(p.time)).map((p) => (
          <button
            key={p.key}
            title={`${p.label} · ${formatTime(p.time)}`}
            onClick={(e) => {
              e.stopPropagation()
              onSeek(p.time)
            }}
            className="group absolute top-1/2 -translate-x-1/2 -translate-y-1/2"
            style={{ left: pct(p.time) }}
          >
            <span
              className={`block size-2.5 rounded-full ring-2 ring-panel ${
                p.confidence.level === 'low' ? 'bg-low' : p.confidence.level === 'moderate' ? 'bg-moderate' : 'bg-accent'
              }`}
            />
          </button>
        ))}
      <div className="pointer-events-none absolute inset-y-0 w-px bg-fg" style={{ left: pct(time) }} />
    </div>
  )
}

function MeasurementChip({ metric, pose, onFrame, onSeek, onClose }: {
  metric: Metric
  pose: PoseData
  onFrame: boolean
  onSeek: (t: number) => void
  onClose?: () => void
}) {
  const frames = metricFrames(metric)
  const jump = (frame: number) => onSeek(pose.times[frame] + 0.25 / pose.fps)
  return (
    <div className="absolute right-3 top-3 max-w-[70%] rounded-lg bg-black/75 px-3 py-2 text-xs text-white backdrop-blur">
      <div className="flex items-start gap-3">
        <div>
          <div className="font-semibold">
            {metric.label} <span className="font-mono text-accent">{formatMetric(metric)}</span>
          </div>
          <div className="mt-0.5 font-mono text-[11px] text-white/70">
            {frames.length === 1
              ? `Measured on frame ${frames[0]} · ${formatTime(pose.times[frames[0]])}`
              : `From frame ${frames[0]} (${formatTime(pose.times[frames[0]])}) to frame ${frames[1]} (${formatTime(pose.times[frames[1]])})`}
          </div>
        </div>
        {onClose && (
          <button onClick={onClose} className="-mr-1 rounded px-1 text-white/60 hover:text-white" title="Stop showing this measurement">
            ✕
          </button>
        )}
      </div>
      {(!onFrame || frames.length > 1) && (
        <div className="mt-1.5 flex gap-2">
          {frames.length === 1 ? (
            <button onClick={() => jump(frames[0])} className="rounded bg-accent px-2 py-0.5 font-semibold text-black">
              Go to measured frame
            </button>
          ) : (
            <>
              <button onClick={() => jump(frames[0])} className="rounded bg-accent px-2 py-0.5 font-semibold text-black">
                Start
              </button>
              <button onClick={() => jump(frames[1])} className="rounded bg-accent px-2 py-0.5 font-semibold text-black">
                End
              </button>
            </>
          )}
        </div>
      )}
    </div>
  )
}
