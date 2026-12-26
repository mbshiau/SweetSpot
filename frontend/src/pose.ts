import type { PoseData } from './api'

// Same skeleton as the backend overlay (MediaPipe BlazePose landmark indices).
export const SKELETON: [number, number][] = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24],
  [23, 25], [25, 27], [24, 26], [26, 28], [27, 29], [29, 31], [27, 31], [28, 30], [30, 32], [28, 32],
]
const POINTS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]

const HIGH = '#7ddc6a'
const MODERATE = '#f2b544'
const LOW = '#f06a5d'

function colour(visibility: number): string {
  return visibility >= 0.75 ? HIGH : visibility >= 0.5 ? MODERATE : LOW
}

/** Index of the pose frame closest to a playback time. */
export function frameAt(pose: PoseData, time: number): number {
  const { times } = pose
  let lo = 0
  let hi = times.length - 1
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if (times[mid] < time) lo = mid + 1
    else hi = mid
  }
  if (lo > 0 && Math.abs(times[lo - 1] - time) < Math.abs(times[lo] - time)) lo -= 1
  return lo
}

/** Draws the skeleton for one frame onto a canvas that covers the displayed video area. */
export function drawPose(
  ctx: CanvasRenderingContext2D,
  keypoints: number[][] | null,
  box: { x: number; y: number; width: number; height: number },
  highlight: number[] = [],
  dim = false,
) {
  if (!keypoints) return
  const alpha = dim ? 0.35 : 1
  const scale = Math.max(1.5, box.width / 320)
  const at = (i: number) => [box.x + keypoints[i][0] * box.width, box.y + keypoints[i][1] * box.height]

  ctx.lineCap = 'round'
  for (const [a, b] of SKELETON) {
    const [x1, y1] = at(a)
    const [x2, y2] = at(b)
    ctx.strokeStyle = colour(Math.min(keypoints[a][2], keypoints[b][2]))
    ctx.lineWidth = scale * 1.6
    ctx.globalAlpha = 0.9 * alpha
    ctx.beginPath()
    ctx.moveTo(x1, y1)
    ctx.lineTo(x2, y2)
    ctx.stroke()
  }
  ctx.globalAlpha = alpha
  for (const i of POINTS) {
    const [x, y] = at(i)
    const emphasised = highlight.includes(i)
    ctx.fillStyle = colour(keypoints[i][2])
    ctx.strokeStyle = emphasised ? '#ffffff' : '#0a0d12'
    ctx.lineWidth = emphasised ? 2 : 1
    ctx.beginPath()
    ctx.arc(x, y, scale * (emphasised ? 3.2 : 2.2), 0, Math.PI * 2)
    ctx.fill()
    ctx.stroke()
  }
  ctx.globalAlpha = 1
}
