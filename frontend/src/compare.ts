import type { Phase } from './api'

/**
 * Maps a moment in your serve to the same moment in a reference serve, phase by phase: halfway from your
 * trophy position to your racket drop maps to halfway between theirs. Before the first and after the last
 * phase both clips run at real speed.
 */
export function alignTime(t: number, own: Phase[], ref: Phase[]): number {
  const refByKey = new Map(ref.map((p) => [p.key, p.time]))
  // Phases in order on both sides; a phase out of order (or at the same moment as the one before, as when a
  // clip ends at the follow-through) is skipped rather than throwing the rest away.
  const pairs: (readonly [number, number])[] = []
  for (const p of own) {
    const u = refByKey.get(p.key)
    if (u === undefined) continue
    const last = pairs[pairs.length - 1]
    if (!last || (p.time > last[0] && u > last[1])) pairs.push([p.time, u])
  }
  if (pairs.length === 0) return t
  if (t <= pairs[0][0]) return pairs[0][1] + (t - pairs[0][0])
  const last = pairs[pairs.length - 1]
  if (t >= last[0]) return last[1] + (t - last[0])
  for (let i = 1; i < pairs.length; i++) {
    const [a0, b0] = pairs[i - 1]
    const [a1, b1] = pairs[i]
    if (t <= a1) return b0 + ((t - a0) / (a1 - a0)) * (b1 - b0)
  }
  return t
}

/** The landmark on the other side of the body (MediaPipe numbering), for mirroring a left-handed player. */
export function mirrorIndex(j: number): number {
  if (j >= 1 && j <= 6) return j <= 3 ? j + 3 : j - 3
  if (j >= 7) return j % 2 === 1 ? j + 1 : j - 1
  return j
}

/** 3D pose frames as stored in pose3d.json: per frame 33 × [x, y (down), z, visibility], or null. */
type Frames = (number[][] | null)[]

const SAMPLE_HZ = 30

/**
 * Lines a reference serve up with yours by the motion itself rather than by the detected phases alone: the
 * best frame-to-frame match (dynamic time warping) on how high each hand is, how bent the knees are and how high
 * the hips are, with contact matched exactly. Covers your serve from its first to its last phase; returns null
 * when either serve lacks the data.
 */
export function motionAlignment(
  own: { frames: Frames; fps: number; phases: Phase[]; hitting: 'left' | 'right' },
  ref: { frames: Frames; fps: number; phases: Phase[]; hitting: 'left' | 'right' },
): ((t: number) => number) | null {
  // Only the phases both serves have: a pro clip that ends after contact covers less of the serve than yours.
  const shared = (phases: Phase[], other: Phase[]) => phases.filter((p) => other.some((q) => q.key === p.key))
  const span = (phases: Phase[]) => {
    const times = phases.map((p) => p.time)
    const contact = phases.find((p) => p.key === 'contact')?.time
    return times.length && contact !== undefined ? { from: Math.min(...times), to: Math.max(...times), contact } : null
  }
  const a = span(shared(own.phases, ref.phases))
  const b = span(shared(ref.phases, own.phases))
  if (!a || !b) return null
  // Every phase both serves have, in order on both sides: each is matched exactly, and the motion is matched
  // only between them, so a stretch where the two serves move differently cannot pull a phase out of place
  // (your trophy position onto their racket drop, say).
  const refTime = new Map(ref.phases.map((p) => [p.key, p.time]))
  const anchors: [number, number][] = []
  for (const p of [...own.phases].sort((x, y) => x.time - y.time)) {
    const u = refTime.get(p.key)
    if (u === undefined) continue
    const last = anchors[anchors.length - 1]
    if (!last || (p.time > last[0] && u > last[1])) anchors.push([p.time, u])
  }

  const sample = (s: typeof own, from: number, to: number) => {
    const out: { t: number; f: number[] }[] = []
    for (let t = from; t <= to + 1e-9; t += 1 / SAMPLE_HZ) {
      const f = features(s.frames[Math.round(t * s.fps)], s.hitting)
      if (f) out.push({ t, f })
    }
    return out
  }
  if (anchors.length < 2) return null
  const pieces: [number, number][] = []
  for (let k = 1; k < anchors.length; k++) {
    const [ownFrom, refFrom] = anchors[k - 1]
    const [ownTo, refTo] = anchors[k]
    const x = sample(own, ownFrom, ownTo)
    const y = sample(ref, refFrom, refTo)
    if (x.length < 2 || y.length < 2) {
      // Too short to match the motion (or untracked): straight from one phase to the next.
      pieces.push([ownFrom, refFrom], [ownTo, refTo])
      continue
    }
    for (const [i, j] of warp(x.map((p) => p.f), y.map((p) => p.f))) pieces.push([x[i].t, y[j].t])
  }
  // One reference time per own time (the average where several matched), kept increasing, lightly smoothed.
  const byOwn = new Map<number, number[]>()
  for (const [t, u] of pieces) byOwn.set(t, [...(byOwn.get(t) ?? []), u])
  const ts = [...byOwn.keys()].sort((p, q) => p - q)
  let us = ts.map((t) => byOwn.get(t)!.reduce((s, u) => s + u, 0) / byOwn.get(t)!.length)
  us = us.map((_, i) => {
    const near = us.slice(Math.max(0, i - 2), i + 3)
    return near.reduce((s, u) => s + u, 0) / near.length
  })
  for (let i = 1; i < us.length; i++) us[i] = Math.max(us[i], us[i - 1])
  // Every phase exactly on its phase, and the moments between two phases between them too (the smoothing above
  // blends a little across a phase).
  us = us.map((u, i) => {
    const t = ts[i]
    const k = anchors.findIndex(([v]) => v >= t - 0.5 / SAMPLE_HZ)
    if (k < 0) return u
    if (Math.abs(anchors[k][0] - t) < 0.5 / SAMPLE_HZ) return anchors[k][1]
    return k === 0 ? Math.min(u, anchors[0][1]) : Math.min(Math.max(u, anchors[k - 1][1]), anchors[k][1])
  })
  for (let i = 1; i < us.length; i++) us[i] = Math.max(us[i], us[i - 1])

  return (t: number) => {
    if (t <= ts[0]) return us[0] + (t - ts[0])
    if (t >= ts[ts.length - 1]) return us[us.length - 1] + (t - ts[ts.length - 1])
    let i = 1
    while (ts[i] < t) i++
    const w = (t - ts[i - 1]) / (ts[i] - ts[i - 1])
    return us[i - 1] + w * (us[i] - us[i - 1])
  }
}

/** Per-frame motion features, in torso lengths so players of different sizes compare. */
function features(kp: number[][] | null | undefined, hitting: 'left' | 'right'): number[] | null {
  if (!kp) return null
  const [hw, tw] = hitting === 'right' ? [16, 15] : [15, 16]
  const mid = (i: number, j: number) => kp[i].map((v, k) => (v + kp[j][k]) / 2)
  const dist = (p: number[], q: number[]) => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2])
  const shoulders = mid(11, 12)
  const hips = mid(23, 24)
  const ankles = mid(27, 28)
  const torso = dist(shoulders, hips)
  if (!(torso > 0.05)) return null
  const leg = (h: number, k: number, a: number) => dist(kp[h], kp[a]) / (dist(kp[h], kp[k]) + dist(kp[k], kp[a]))
  // y points down in the stored data, so "higher" is a smaller y.
  return [
    (shoulders[1] - kp[hw][1]) / torso,
    (shoulders[1] - kp[tw][1]) / torso,
    2 * ((leg(23, 25, 27) + leg(24, 26, 28)) / 2),
    (ankles[1] - hips[1]) / torso,
  ]
}

/** Dynamic time warping: the matched index pairs (i, j) with the lowest total difference, ends to ends. */
function warp(x: number[][], y: number[][]): [number, number][] {
  const n = x.length
  const m = y.length
  const cost = (i: number, j: number) => x[i].reduce((s, v, k) => s + (v - y[j][k]) ** 2, 0)
  const acc = Array.from({ length: n }, () => new Float64Array(m).fill(Infinity))
  acc[0][0] = cost(0, 0)
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < m; j++) {
      if (i === 0 && j === 0) continue
      const best = Math.min(i > 0 ? acc[i - 1][j] : Infinity, j > 0 ? acc[i][j - 1] : Infinity,
        i > 0 && j > 0 ? acc[i - 1][j - 1] : Infinity)
      acc[i][j] = cost(i, j) + best
    }
  }
  const path: [number, number][] = [[n - 1, m - 1]]
  let i = n - 1
  let j = m - 1
  while (i > 0 || j > 0) {
    const options: [number, number][] = []
    if (i > 0 && j > 0) options.push([i - 1, j - 1])
    if (i > 0) options.push([i - 1, j])
    if (j > 0) options.push([i, j - 1])
    ;[i, j] = options.reduce((p, q) => (acc[q[0]][q[1]] < acc[p[0]][p[1]] ? q : p))
    path.push([i, j])
  }
  return path.reverse()
}
