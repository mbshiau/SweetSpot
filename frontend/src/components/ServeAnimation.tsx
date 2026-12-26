import { useEffect, useRef, useState } from 'react'
import { formatTime } from '../format'

type Joint = 'head' | 'ls' | 'rs' | 'le' | 'lw' | 're' | 'rw' | 'lh' | 'rh' | 'lk' | 'rk' | 'la' | 'ra' | 'ball'
type Pose = Record<Joint, [number, number]>

// A right-handed server seen from the side, facing the court on the right. "l" is the tossing arm, "r" the
// hitting arm. Pinpoint stance: the left foot is the front foot, and the right (back) foot slides up to meet
// it during the toss. Both legs drive up together, and the right leg kicks back after contact.
// Body angles follow published serve kinematics: about 65 deg of front-knee bend and 25 deg of trunk lean at
// trophy (Frontiers in Sports and Active Living, 2024 meta-analysis), with the hips pushed toward the court. Everything moves forward (to the right): the toss, the swing and the ball.
// Times are in seconds of real serve time; the animation plays them in slow motion.
const KEYFRAMES: { t: number; label: string; pose: Pose }[] = [
  {
    t: 0, label: 'Starting position',
    pose: {
      head: [205, 70], ls: [196, 120], rs: [214, 122], le: [216, 170], lw: [240, 198], re: [226, 172], rw: [246, 204],
      lh: [198, 230], rh: [214, 232], lk: [224, 300], rk: [208, 301], la: [226, 370], ra: [194, 372], ball: [244, 194],
    },
  },
  {
    t: 0.35, label: 'Ball toss',
    pose: {
      head: [184, 88], ls: [197, 134], rs: [185, 140], le: [215, 85], lw: [233, 36], re: [168, 186], rw: [140, 200],
      lh: [214, 242], rh: [206, 244], lk: [244, 304], rk: [234, 306], la: [226, 370], ra: [212, 372], ball: [236, 28],
    },
  },
  {
    t: 0.7, label: 'Trophy position',
    pose: {
      head: [160, 104], ls: [181, 147], rs: [165, 157], le: [199, 98], lw: [216, 49], re: [116, 141], rw: [126, 90],
      lh: [223, 249], rh: [216, 251], lk: [264, 308], rk: [254, 310], la: [228, 370], ra: [220, 372], ball: [248, -40],
    },
  },
  {
    t: 0.9, label: 'Racket drop',
    pose: {
      head: [184, 84], ls: [198, 128], rs: [186, 138], le: [210, 176], lw: [230, 196], re: [196, 87], rw: [160, 124],
      lh: [224, 236], rh: [216, 238], lk: [248, 302], rk: [240, 304], la: [228, 370], ra: [220, 372], ball: [254, -70],
    },
  },
  {
    t: 1.0, label: 'Acceleration',
    pose: {
      head: [226, 70], ls: [228, 116], rs: [216, 122], le: [226, 164], lw: [238, 186], re: [229, 72], rw: [245, 23],
      lh: [226, 226], rh: [218, 228], lk: [238, 296], rk: [230, 298], la: [230, 364], ra: [222, 366], ball: [259, -66],
    },
  },
  {
    t: 1.08, label: 'Contact',
    pose: {
      head: [258, 64], ls: [250, 118], rs: [244, 104], le: [244, 164], lw: [236, 196], re: [254, 53], rw: [264, 2],
      lh: [232, 216], rh: [224, 218], lk: [240, 284], rk: [228, 288], la: [240, 352], ra: [226, 358], ball: [264, -50],
    },
  },
  {
    t: 1.45, label: 'Follow-through',
    pose: {
      head: [314, 104], ls: [288, 156], rs: [294, 146], le: [300, 196], lw: [300, 234], re: [288, 196], rw: [254, 228],
      lh: [250, 240], rh: [242, 242], lk: [264, 306], rk: [222, 292], la: [272, 372], ra: [200, 330], ball: [640, 60],
    },
  },
  {
    t: 1.9, label: 'Recovery',
    pose: {
      head: [304, 74], ls: [292, 124], rs: [302, 126], le: [304, 170], lw: [330, 194], re: [318, 172], rw: [336, 196],
      lh: [276, 230], rh: [288, 232], lk: [272, 300], rk: [292, 300], la: [268, 372], ra: [298, 370], ball: [700, 90],
    },
  },
]

// The camera films the player's right side, so the right limbs are nearest and the left limbs are partly
// hidden behind the body. Far-side limbs are drawn first and dimmed, as in a side-view skeleton.
const FAR_BONES: [Joint, Joint][] = [['ls', 'le'], ['le', 'lw'], ['lh', 'lk'], ['lk', 'la']]
const BODY_BONES: [Joint, Joint][] = [['ls', 'rs'], ['ls', 'lh'], ['rs', 'rh'], ['lh', 'rh']]
const NEAR_BONES: [Joint, Joint][] = [['rs', 're'], ['re', 'rw'], ['rh', 'rk'], ['rk', 'ra']]
const FAR_JOINTS: Joint[] = ['le', 'lw', 'lk', 'la']
const NEAR_JOINTS: Joint[] = ['ls', 'lh', 'rs', 'rh', 're', 'rw', 'rk', 'ra']
const FAR_OPACITY = 0.38

// Racket held in the hitting hand, continuing the line of the forearm.
const HANDLE = 30
const HEAD_RADIUS = 26

function racket(pose: Pose) {
  const [ex, ey] = pose.re
  const [wx, wy] = pose.rw
  const length = Math.hypot(wx - ex, wy - ey) || 1
  const dx = (wx - ex) / length
  const dy = (wy - ey) / length
  const throat: [number, number] = [wx + dx * HANDLE, wy + dy * HANDLE]
  const head: [number, number] = [wx + dx * (HANDLE + HEAD_RADIUS), wy + dy * (HANDLE + HEAD_RADIUS)]
  return { throat, head, rotation: (Math.atan2(dy, dx) * 180) / Math.PI }
}

// The ball meets the strings at contact.
for (const k of KEYFRAMES) if (k.label === 'Contact') k.pose.ball = racket(k.pose).head

const SERVE_END = KEYFRAMES[KEYFRAMES.length - 1].t
const HOLD = 0.6 // pause on the recovery pose
const RESET = 0.5 // glide back to the start
const CYCLE = SERVE_END + HOLD + RESET
const SLOW_MOTION = 0.45
const TROPHY = 0.7

// A halo in the panel colour keeps labels readable where they cross a bone.
const LABEL = { paintOrder: 'stroke', stroke: 'var(--color-panel)', strokeWidth: 4, strokeLinejoin: 'round' } as const

const ease = (x: number) => x * x * (3 - 2 * x)

function poseAt(t: number): { pose: Pose; phase: number; ballVisible: boolean } {
  if (t >= SERVE_END) {
    const last = KEYFRAMES[KEYFRAMES.length - 1].pose
    if (t < SERVE_END + HOLD) return { pose: last, phase: KEYFRAMES.length - 1, ballVisible: false }
    const w = ease((t - SERVE_END - HOLD) / RESET)
    return { pose: mix(last, KEYFRAMES[0].pose, w), phase: 0, ballVisible: w > 0.6 }
  }
  let i = 0
  while (i < KEYFRAMES.length - 2 && t >= KEYFRAMES[i + 1].t) i++
  const a = KEYFRAMES[i]
  const b = KEYFRAMES[i + 1]
  const raw = Math.min(1, (t - a.t) / (b.t - a.t))
  const pose = mix(a.pose, b.pose, ease(raw))
  if (a.label === 'Contact') {
    // Off the racket the ball leaves at full speed, forward and down toward the service box, so it moves
    // in a straight line at constant speed instead of easing in like the body.
    pose.ball = [a.pose.ball[0] + (b.pose.ball[0] - a.pose.ball[0]) * raw, a.pose.ball[1] + (b.pose.ball[1] - a.pose.ball[1]) * raw]
  }
  return { pose, phase: i, ballVisible: t < 1.35 }
}

function mix(a: Pose, b: Pose, w: number): Pose {
  const out = {} as Pose
  for (const k of Object.keys(a) as Joint[]) {
    out[k] = [a[k][0] + (b[k][0] - a[k][0]) * w, a[k][1] + (b[k][1] - a[k][1]) * w]
  }
  return out
}

function angle(a: [number, number], b: [number, number], c: [number, number]): number {
  const v1 = [a[0] - b[0], a[1] - b[1]]
  const v2 = [c[0] - b[0], c[1] - b[1]]
  const cos = (v1[0] * v2[0] + v1[1] * v2[1]) / (Math.hypot(v1[0], v1[1]) * Math.hypot(v2[0], v2[1]))
  return (Math.acos(Math.max(-1, Math.min(1, cos))) * 180) / Math.PI
}

/** A looping, slow-motion serve drawn as a tracked skeleton, for the landing page. */
export function ServeAnimation() {
  const [t, setT] = useState(TROPHY)
  const start = useRef<number | null>(null)

  useEffect(() => {
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return
    let frame = 0
    const tick = (now: number) => {
      if (start.current === null) start.current = now
      setT((((now - start.current) / 1000) * SLOW_MOTION) % CYCLE)
      frame = requestAnimationFrame(tick)
    }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [])

  const { pose, phase, ballVisible } = poseAt(t)
  const elbow = angle(pose.rs, pose.re, pose.rw)
  const kneeBend = 180 - Math.min(angle(pose.lh, pose.lk, pose.la), angle(pose.rh, pose.rk, pose.ra))
  const bentKnee = angle(pose.lh, pose.lk, pose.la) < angle(pose.rh, pose.rk, pose.ra) ? pose.lk : pose.rk

  return (
    <div className="relative overflow-hidden rounded-2xl border border-line bg-gradient-to-b from-panel-2 to-panel p-6">
      <div className="mb-3 flex items-center justify-between text-xs">
        <span className="rounded-md bg-black/50 px-2 py-1 font-semibold text-accent">{KEYFRAMES[phase].label}</span>
        <span className="flex items-center gap-2 font-mono text-muted">
          <span className="rounded bg-fg/5 px-1.5 py-0.5">{SLOW_MOTION}×</span>
          {formatTime(t > SERVE_END + HOLD ? 0 : Math.min(t, SERVE_END))}
        </span>
      </div>
      <svg viewBox="0 -100 420 500" className="mx-auto h-72 w-full" aria-label="Animated skeleton performing a tennis serve">
        <defs>
          <linearGradient id="court" x1="0" x2="0" y1="0" y2="1">
            <stop offset="0" style={{ stopColor: 'var(--color-line)', stopOpacity: 0 }} />
            <stop offset="1" style={{ stopColor: 'var(--color-line)' }} />
          </linearGradient>
        </defs>
        <rect x="0" y="300" width="420" height="100" fill="url(#court)" />
        <line x1="0" y1="378" x2="420" y2="378" style={{ stroke: 'var(--color-line)' }} strokeWidth="2" />
        {ballVisible && <circle cx={pose.ball[0]} cy={pose.ball[1]} r="8" style={{ fill: 'var(--color-accent)' }} />}

        <g opacity={FAR_OPACITY}>
          {FAR_BONES.map(([a, b]) => (
            <Bone key={a + b} from={pose[a]} to={pose[b]} />
          ))}
          {FAR_JOINTS.map((k) => (
            <Dot key={k} at={pose[k]} />
          ))}
        </g>
        {BODY_BONES.map(([a, b]) => (
          <Bone key={a + b} from={pose[a]} to={pose[b]} />
        ))}
        <circle cx={pose.head[0]} cy={pose.head[1]} r="16" fill="none" style={{ stroke: 'var(--color-high)' }} strokeWidth="4" />
        {/* Nose: shows which way the player faces. */}
        <circle cx={pose.head[0] + 19} cy={pose.head[1] + 2} r="4.5" style={{ fill: 'var(--color-high)', stroke: 'var(--color-panel)' }} strokeWidth="2" />
        <Racket pose={pose} />
        {NEAR_BONES.map(([a, b]) => (
          <Bone key={a + b} from={pose[a]} to={pose[b]} />
        ))}
        {NEAR_JOINTS.map((k) => (
          <Dot key={k} at={pose[k]} highlight={k === 're'} />
        ))}

        <text x={pose.re[0] + 18} y={pose.re[1] + 4} className="font-mono" style={{ ...LABEL, fill: 'var(--color-moderate)' }} fontSize="13">
          elbow {elbow.toFixed(0)}°
        </text>
        <text x={bentKnee[0] + 24} y={bentKnee[1] + 4} className="font-mono" style={{ ...LABEL, fill: 'var(--color-chart-2)' }} fontSize="13">
          knee bend {Math.max(0, kneeBend).toFixed(0)}°
        </text>
      </svg>
      <div className="mt-2 grid grid-cols-8 gap-1">
        {KEYFRAMES.map((k, i) => (
          <div key={k.label} title={k.label} className={`h-1 rounded-full transition-colors ${i <= phase ? 'bg-accent' : 'bg-fg/10'}`} />
        ))}
      </div>
    </div>
  )
}

function Bone({ from, to }: { from: [number, number]; to: [number, number] }) {
  return (
    <line
      x1={from[0]} y1={from[1]} x2={to[0]} y2={to[1]}
      style={{ stroke: 'var(--color-high)' }} strokeWidth="5" strokeLinecap="round"
    />
  )
}

function Dot({ at, highlight = false }: { at: [number, number]; highlight?: boolean }) {
  return (
    <circle
      cx={at[0]} cy={at[1]} r={highlight ? 7 : 6}
      style={{ fill: 'var(--color-high)', stroke: highlight ? 'var(--color-moderate)' : 'var(--color-panel)' }}
      strokeWidth="2"
    />
  )
}

function Racket({ pose }: { pose: Pose }) {
  const { throat, head, rotation } = racket(pose)
  return (
    <g style={{ stroke: 'var(--color-muted)' }} fill="none">
      <line x1={pose.rw[0]} y1={pose.rw[1]} x2={throat[0]} y2={throat[1]} strokeWidth="4" strokeLinecap="round" />
      <ellipse
        cx={head[0]} cy={head[1]} rx={HEAD_RADIUS} ry={17}
        transform={`rotate(${rotation} ${head[0]} ${head[1]})`}
        strokeWidth="3"
        style={{ fill: 'color-mix(in srgb, var(--color-muted) 12%, transparent)' }}
      />
    </g>
  )
}
