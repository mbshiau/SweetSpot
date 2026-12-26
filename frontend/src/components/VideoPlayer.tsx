import { useCallback, useEffect, useImperativeHandle, useRef, useState, type Ref } from 'react'
import type { Phase, PoseData } from '../api'
import { drawPose, frameAt } from '../pose'
import { formatTime } from '../format'

export type PlayerHandle = { seek: (time: number) => void; currentTime: () => number }

type Props = {
  src: string
  pose: PoseData | null
  phases: Phase[]
  window?: [number, number] | null
  highlight?: number[]
  onTimeChange?: (time: number) => void
  ref?: Ref<PlayerHandle>
}

const SPEEDS = [0.1, 0.25, 0.5, 1]

type VideoWithFrameCallback = HTMLVideoElement & {
  requestVideoFrameCallback?: (cb: (now: number, meta: { mediaTime: number }) => void) => number
  cancelVideoFrameCallback?: (handle: number) => void
}

export function VideoPlayer({ src, pose, phases, window: serveWindow, highlight = [], onTimeChange, ref }: Props) {
  const videoRef = useRef<VideoWithFrameCallback>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const wrapRef = useRef<HTMLDivElement>(null)
  const [playing, setPlaying] = useState(false)
  const [time, setTime] = useState(0)
  const [duration, setDuration] = useState(0)
  const [speed, setSpeed] = useState(0.25)
  const [showSkeleton, setShowSkeleton] = useState(true)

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
      if (!pose || !showSkeleton || !video.videoWidth) return

      // The video is letterboxed (object-contain); find the area it actually occupies.
      const aspect = video.videoWidth / video.videoHeight
      let width = rect.width
      let height = width / aspect
      if (height > rect.height) {
        height = rect.height
        width = height * aspect
      }
      const box = { x: (rect.width - width) / 2, y: (rect.height - height) / 2, width, height }
      drawPose(ctx, pose.frames[frameAt(pose, mediaTime)], box, highlight)
    },
    [pose, showSkeleton, highlight],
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

  useImperativeHandle(ref, () => ({ seek, currentTime: () => videoRef.current?.currentTime ?? 0 }), [seek])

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
      <div ref={wrapRef} className="relative aspect-video max-h-[70vh] w-full bg-black">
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
        {showPhase && (
          <div className="pointer-events-none absolute left-3 top-3 rounded-md bg-black/70 px-2.5 py-1 text-xs font-semibold text-accent backdrop-blur">
            {currentPhase.label}
          </div>
        )}
      </div>

      <div className="space-y-3 border-t border-line bg-panel px-4 py-3">
        <Timeline duration={duration} time={time} phases={phases} window={serveWindow} onSeek={seek} />
        <div className="flex flex-wrap items-center gap-2 text-sm">
          <button onClick={toggle} className="rounded-md bg-white/5 px-3 py-1.5 font-medium text-white hover:bg-white/10">
            {playing ? 'Pause' : 'Play'}
          </button>
          <button onClick={() => step(-1)} className="rounded-md px-2 py-1.5 text-muted hover:bg-white/5 hover:text-white" title="Previous frame">
            ◀ frame
          </button>
          <button onClick={() => step(1)} className="rounded-md px-2 py-1.5 text-muted hover:bg-white/5 hover:text-white" title="Next frame">
            frame ▶
          </button>
          <span className="ml-1 font-mono text-xs text-muted">
            {formatTime(time)} / {formatTime(duration)}
          </span>
          <div className="ml-auto flex items-center gap-1">
            {SPEEDS.map((s) => (
              <button
                key={s}
                onClick={() => setSpeed(s)}
                className={`rounded-md px-2 py-1 font-mono text-xs ${s === speed ? 'bg-accent text-ink' : 'text-muted hover:bg-white/5 hover:text-white'}`}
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

function Timeline({ duration, time, phases, window: serveWindow, onSeek }: {
  duration: number
  time: number
  phases: Phase[]
  window?: [number, number] | null
  onSeek: (t: number) => void
}) {
  const pct = (t: number) => (duration ? `${(t / duration) * 100}%` : '0%')
  return (
    <div
      className="relative h-8 cursor-pointer select-none"
      onClick={(e) => {
        const rect = e.currentTarget.getBoundingClientRect()
        onSeek(((e.clientX - rect.left) / rect.width) * duration)
      }}
    >
      <div className="absolute inset-x-0 top-1/2 h-1 -translate-y-1/2 rounded-full bg-white/10" />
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
      <div className="pointer-events-none absolute inset-y-0 w-px bg-white" style={{ left: pct(time) }} />
    </div>
  )
}
