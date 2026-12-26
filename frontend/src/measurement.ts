import type { GeometryPoint, Metric, PoseData } from './api'

// Drawn over the video, so fixed colours that read on any footage rather than the page theme.
const ACCENT = '#c8f04a'
const REFERENCE = '#ffffff'
const HALO = 'rgba(0, 0, 0, 0.75)'

type Box = { x: number; y: number; width: number; height: number }
type Vec = [number, number]

/** Formats a metric value the way the metric cards do. */
export function formatMetric(metric: Metric): string {
  return `${metric.value.toFixed(unitDecimals(metric.unit))}${metric.unit === 'TL/s' || metric.unit === 'TL' ? ' ' : ''}${metric.unit}`
}

export function unitDecimals(unit: string): number {
  if (unit === '×' || unit === 's' || unit === 'TL') return 2
  return unit === 'TL/s' ? 1 : 0
}

/** The frames a metric was measured on: one frame, or the two ends of a duration. */
export function metricFrames(metric: Metric): number[] {
  const g = metric.geometry
  return g?.kind === 'duration' ? [g.from_frame, g.to_frame] : [metric.frame]
}

/**
 * Draws how a metric was calculated on the given frame: rings around the joints used, the lines between them,
 * the angle (with its reference line where there is one) and the measured value. Returns false when the frame
 * is not one the metric was measured on, so the caller can say where it was measured instead.
 */
export function drawMeasurement(ctx: CanvasRenderingContext2D, pose: PoseData, frame: number, metric: Metric, box: Box) {
  const g = metric.geometry
  const keypoints = pose.frames[frame]
  if (!g || !keypoints || !metricFrames(metric).includes(frame)) return false

  const at = (point: GeometryPoint, kp = keypoints): Vec => {
    const xs = point.map((i) => kp[i][0])
    const ys = point.map((i) => kp[i][1])
    return [box.x + avg(xs) * box.width, box.y + avg(ys) * box.height]
  }
  // Size the drawing to the player on screen (torso length), so it stays readable for a small distant player
  // without covering the joints of a close one. Labels keep a minimum size.
  const torso = len(sub(at([11, 12]), at([23, 24])))
  const scale = Math.min(1.6, Math.max(0.55, torso / 110))

  const rings = (indices: number[]) => {
    for (const i of indices) ring(ctx, at([i]), 9 * scale, scale)
  }

  switch (g.kind) {
    case 'angle': {
      const [a, v, b] = g.points.map((p) => at(p))
      line(ctx, v, a, ACCENT, 3 * scale)
      line(ctx, v, b, ACCENT, 3 * scale)
      rings(metric.landmarks ?? g.points.flat())
      arcWithLabel(ctx, v, a, b, formatMetric(metric), scale)
      break
    }
    case 'two_lines': {
      // The angle between two lines that may not share a point (the upper arm and the torso): draw both, then
      // the torso's direction again from the joint where the angle is read, so the arc has two visible rays.
      const [[a1, a2], [b1, b2]] = g.lines.map(([p, q]) => [at(p), at(q)] as [Vec, Vec])
      line(ctx, a1, a2, ACCENT, 3 * scale)
      line(ctx, b1, b2, REFERENCE, 2 * scale, [6 * scale, 5 * scale])
      dot(ctx, b1, 4 * scale)
      dot(ctx, b2, 4 * scale)
      const dir = unit(sub(b2, b1))
      const ray = add(a1, mul(dir, Math.max(len(sub(a2, a1)), 40 * scale)))
      line(ctx, a1, ray, REFERENCE, 2 * scale, [6 * scale, 5 * scale])
      rings([g.lines[0][0][0], g.lines[0][1][0]])
      arcWithLabel(ctx, a1, a2, ray, formatMetric(metric), scale)
      break
    }
    case 'line_vs_reference': {
      const [p, q] = g.line.map((pt) => at(pt))
      const length = Math.max(len(sub(q, p)), 40 * scale)
      const towards = g.reference === 'vertical' ? ([0, -1] as Vec) : ([Math.sign(q[0] - p[0]) || 1, 0] as Vec)
      const ref = add(p, mul(towards, length))
      line(ctx, p, ref, REFERENCE, 2 * scale, [6 * scale, 5 * scale])
      line(ctx, p, q, ACCENT, 3 * scale)
      for (const pt of g.line) {
        if (pt.length === 1) ring(ctx, at(pt), 9 * scale, scale)
        else dot(ctx, at(pt), 4 * scale)
      }
      arcWithLabel(ctx, p, q, ref, formatMetric(metric), scale)
      break
    }
    case 'height': {
      // Hand height above the feet at contact, in units of the head height measured in the starting stance.
      const base = at(g.base)
      const top = at(g.top)
      const refFrame = pose.frames[g.reference_frame]
      rings([...g.top, ...g.base])
      line(ctx, [base[0], base[1]], [base[0], top[1]], ACCENT, 3 * scale)
      line(ctx, [base[0] - 10 * scale, top[1]], [top[0], top[1]], ACCENT, 2 * scale, [4 * scale, 4 * scale])
      if (refFrame) {
        const head = at(g.base, refFrame)[1] - at(g.reference_top, refFrame)[1]
        const y = base[1] - head
        line(ctx, [base[0] - 16 * scale, y], [base[0] + 16 * scale, y], REFERENCE, 2 * scale)
        label(ctx, [base[0] + 22 * scale, y], '1× head height (stance)', scale, REFERENCE, 'left')
      }
      label(ctx, [base[0] + 14 * scale, (base[1] + top[1]) / 2], formatMetric(metric), scale, ACCENT, 'left')
      break
    }
    case 'path': {
      // The joint's track through the movement, with the moment of the measurement marked.
      const track: Vec[] = []
      for (let f = g.from_frame; f <= g.to_frame; f++) {
        const kp = pose.frames[f]
        if (kp) track.push(at(g.point, kp))
      }
      for (let i = 1; i < track.length; i++) line(ctx, track[i - 1], track[i], ACCENT, 2 * scale, [4 * scale, 4 * scale])
      for (const p of track) dot(ctx, p, 2.5 * scale)
      const peak = at(g.point)
      if (g.point.length === 1) ring(ctx, peak, 9 * scale, scale)
      else dot(ctx, peak, 6 * scale)
      label(ctx, [peak[0] + 14 * scale, peak[1]], `${metric.label} ${formatMetric(metric)}`, scale, ACCENT, 'left')
      break
    }
    case 'duration': {
      rings(metric.landmarks ?? [])
      const which = frame === g.from_frame ? 'Starts here' : 'Ends here'
      label(ctx, [box.x + box.width / 2, box.y + box.height - 28 * scale], `${which} · ${metric.label} ${formatMetric(metric)}`, scale, ACCENT, 'center')
      break
    }
  }
  return true
}

function avg(values: number[]) {
  return values.reduce((a, b) => a + b, 0) / values.length
}
const sub = (a: Vec, b: Vec): Vec => [a[0] - b[0], a[1] - b[1]]
const add = (a: Vec, b: Vec): Vec => [a[0] + b[0], a[1] + b[1]]
const mul = (a: Vec, k: number): Vec => [a[0] * k, a[1] * k]
const len = (a: Vec) => Math.hypot(a[0], a[1])
const unit = (a: Vec): Vec => {
  const l = len(a) || 1
  return [a[0] / l, a[1] / l]
}

function line(ctx: CanvasRenderingContext2D, a: Vec, b: Vec, colour: string, width: number, dash: number[] = []) {
  ctx.save()
  ctx.lineCap = 'round'
  ctx.setLineDash(dash)
  ctx.strokeStyle = HALO
  ctx.lineWidth = width + 3
  ctx.beginPath()
  ctx.moveTo(...a)
  ctx.lineTo(...b)
  ctx.stroke()
  ctx.strokeStyle = colour
  ctx.lineWidth = width
  ctx.stroke()
  ctx.restore()
}

function ring(ctx: CanvasRenderingContext2D, p: Vec, radius: number, scale: number) {
  ctx.save()
  ctx.strokeStyle = HALO
  ctx.lineWidth = 5 * scale
  ctx.beginPath()
  ctx.arc(p[0], p[1], radius, 0, Math.PI * 2)
  ctx.stroke()
  ctx.strokeStyle = ACCENT
  ctx.lineWidth = 2.5 * scale
  ctx.stroke()
  ctx.restore()
}

function dot(ctx: CanvasRenderingContext2D, p: Vec, radius: number) {
  ctx.save()
  ctx.fillStyle = REFERENCE
  ctx.strokeStyle = HALO
  ctx.lineWidth = 2
  ctx.beginPath()
  ctx.arc(p[0], p[1], radius, 0, Math.PI * 2)
  ctx.fill()
  ctx.stroke()
  ctx.restore()
}

/** Arc at the vertex between the rays towards a and b (the smaller angle), with the value just outside it. */
function arcWithLabel(ctx: CanvasRenderingContext2D, v: Vec, a: Vec, b: Vec, text: string, scale: number) {
  const angleA = Math.atan2(a[1] - v[1], a[0] - v[0])
  const angleB = Math.atan2(b[1] - v[1], b[0] - v[0])
  let delta = angleB - angleA
  while (delta > Math.PI) delta -= 2 * Math.PI
  while (delta < -Math.PI) delta += 2 * Math.PI
  const radius = Math.max(16 * scale, Math.min(40 * scale, 0.4 * Math.min(len(sub(a, v)), len(sub(b, v)))))
  ctx.save()
  ctx.fillStyle = 'rgba(200, 240, 74, 0.22)'
  ctx.beginPath()
  ctx.moveTo(...v)
  ctx.arc(v[0], v[1], radius, angleA, angleA + delta, delta < 0)
  ctx.closePath()
  ctx.fill()
  ctx.strokeStyle = ACCENT
  ctx.lineWidth = 2 * scale
  ctx.beginPath()
  ctx.arc(v[0], v[1], radius, angleA, angleA + delta, delta < 0)
  ctx.stroke()
  ctx.restore()
  const mid = angleA + delta / 2
  const labelAt: Vec = [v[0] + Math.cos(mid) * (radius + 22 * scale), v[1] + Math.sin(mid) * (radius + 22 * scale)]
  label(ctx, labelAt, text, scale, ACCENT, 'center')
}

function label(ctx: CanvasRenderingContext2D, p: Vec, text: string, scale: number, colour: string, align: CanvasTextAlign) {
  ctx.save()
  const size = Math.round(Math.max(12, 13 * scale))
  ctx.font = `600 ${size}px ui-monospace, SFMono-Regular, Menlo, monospace`
  ctx.textAlign = align
  ctx.textBaseline = 'middle'
  const width = ctx.measureText(text).width
  const padX = Math.max(5, 6 * scale)
  const left = align === 'center' ? p[0] - width / 2 : align === 'left' ? p[0] : p[0] - width
  ctx.fillStyle = HALO
  ctx.beginPath()
  ctx.roundRect(left - padX, p[1] - size * 0.8, width + padX * 2, size * 1.6, 4 * scale)
  ctx.fill()
  ctx.fillStyle = colour
  ctx.fillText(text, p[0], p[1])
  ctx.restore()
}
