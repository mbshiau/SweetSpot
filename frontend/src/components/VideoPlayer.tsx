import { lazy, Suspense, useCallback, useEffect, useImperativeHandle, useRef, useState, type Ref } from 'react'
import type { Metric, Phase, PoseData } from '../api'
import { drawPose, frameAt } from '../pose'
import { formatTime } from '../format'
import { drawMeasurement, formatMetric, metricFrames } from '../measurement'

// three.js is large, so the 3D view loads only when it is first opened.
const Pose3DView = lazy(() => import('./Pose3DView').then((m) => ({ default: m.Pose3DView })))

type Mode = 'video' | 'split' | '3d'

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
  ref?: Ref<PlayerHandle>
}

const SPEEDS = [0.1, 0.25, 0.5, 1]

type VideoWithFrameCallback = HTMLVideoElement & {
  requestVideoFrameCallback?: (cb: (now: number, meta: { mediaTime: number }) => void) => number
  cancelVideoFrameCallback?: (handle: number) => void
}

export function VideoPlayer({ src, pose, phases, window: serveWindow, selection, focus = null, onClearFocus, highlight = [], onTimeChange, pose3dUrl, ref }: Props) {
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

  const fps = pose?.fps ?? 30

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

  // Redraw on every presented video frame when supported, otherwise on animation frames.
  useEffect(() => {
    const video = videoRef.current
    if (!video) return
    let handle = 0
    let raf = 0
    if (video.requestVideoFrameCallback) {
      const tick = (_: number, meta: { mediaTime: number }) => {
        draw(meta.mediaTime)
        handle = video.requestVideoFrameCallback!(tick)
      }
      handle = video.requestVideoFrameCallback(tick)
    } else {
      const loop = () => {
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
  }, [draw])

  useEffect(() => {
    if (videoRef.current) videoRef.current.playbackRate = speed
  }, [speed])

  const seek = useCallback((t: number) => {
    const video = videoRef.current
    if (!video) return
    video.currentTime = Math.max(0, Math.min(t, video.duration || t))
  }, [])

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
    if (video.paused) void video.play()
    else video.pause()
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
        <div className={`relative h-full ${mode === 'split' ? 'w-1/2' : 'w-full'}`}>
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
          <div className={mode === 'split' ? 'relative h-full w-1/2 border-l border-line' : 'absolute inset-0 z-10'}>
            <Suspense fallback={<div className="p-6 text-sm text-muted">Loading 3D view…</div>}>
              <Pose3DView url={pose3dUrl} video={videoRef} highlight={highlight} />
            </Suspense>
            {mode === '3d' && showPhase && (
              <div className="pointer-events-none absolute left-3 top-3 rounded-md bg-black/70 px-2.5 py-1 text-xs font-semibold text-accent backdrop-blur">
                {currentPhase.label}
              </div>
            )}
          </div>
        )}
      </div>

      <div className="space-y-3 border-t border-line bg-panel px-4 py-3">
        <Timeline
          duration={duration}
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
          <span className="ml-1 font-mono text-xs text-muted">
            {formatTime(time)} / {formatTime(duration)}
          </span>
          {pose3dUrl && (
            <div className="ml-2 flex rounded-md bg-fg/5 p-0.5 text-xs">
              {(['video', 'split', '3d'] as Mode[]).map((m) => (
                <button
                  key={m}
                  onClick={() => setMode(m)}
                  className={`rounded px-2 py-1 font-medium ${m === mode ? 'bg-panel text-fg shadow-sm' : 'text-muted hover:text-fg'}`}
                >
                  {m === 'video' ? 'Video' : m === 'split' ? 'Split' : '3D'}
                </button>
              ))}
            </div>
          )}
          <div className="ml-auto flex items-center gap-1">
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

function Timeline({ duration, time, phases, window: serveWindow, selection, span, onSeek }: {
  duration: number
  time: number
  phases: Phase[]
  window?: [number, number] | null
  selection?: [number | null, number | null]
  span?: [number, number] | null
  onSeek: (t: number) => void
}) {
  const pct = (t: number) => (duration ? `${(t / duration) * 100}%` : '0%')
  const [selStart, selEnd] = selection ?? [null, null]
  return (
    <div
      className="relative h-8 cursor-pointer select-none"
      onClick={(e) => {
        const rect = e.currentTarget.getBoundingClientRect()
        onSeek(((e.clientX - rect.left) / rect.width) * duration)
      }}
    >
      <div className="absolute inset-x-0 top-1/2 h-1 -translate-y-1/2 rounded-full bg-fg/10" />
      {duration > 0 && span && (
        <div
          className="pointer-events-none absolute top-1/2 h-2.5 -translate-y-1/2 rounded-full border-2 border-accent bg-accent/25"
          style={{ left: pct(span[0]), width: pct(span[1] - span[0]) }}
          title="Measured duration"
        />
      )}
      {duration > 0 && selStart !== null && selEnd !== null && selEnd > selStart && (
        <div
          className="pointer-events-none absolute inset-y-0 rounded-sm border-x-2 border-chart-2 bg-chart-2/15"
          style={{ left: pct(selStart), width: pct(selEnd - selStart) }}
          title="Selected segment"
        />
      )}
      {duration > 0 &&
        [selStart, selEnd].map(
          (t, i) =>
            t !== null &&
            !(selStart !== null && selEnd !== null && selEnd > selStart) && (
              <div key={i} className="pointer-events-none absolute inset-y-0 w-0.5 bg-chart-2" style={{ left: pct(t) }} />
            ),
        )}
      {serveWindow && duration > 0 && (
        <div
          className="absolute top-1/2 h-1 -translate-y-1/2 rounded-full bg-accent/30"
          style={{ left: pct(serveWindow[0]), width: pct(serveWindow[1] - serveWindow[0]) }}
        />
      )}
      {duration > 0 &&
        phases.map((p) => (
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
