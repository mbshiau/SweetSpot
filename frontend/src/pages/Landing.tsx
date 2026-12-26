import { Link } from 'react-router-dom'
import { ThemeToggle } from '../components/ThemeToggle'
import { Logo } from '../components/ui'
import { buttonPrimary, buttonSecondary } from '../format'

const STEPS = [
  ['Record', 'Film a serve on your phone from the side or a diagonal angle, with your whole body in view.'],
  ['Check', 'SweetSpot rates the camera angle, visibility and lighting, and tells you what the footage can support.'],
  ['Track', 'A pose model follows 33 body landmarks through every frame and draws your skeleton on the video.'],
  ['Break down', 'The serve is split into eight phases, with joint angles and timing, each with a confidence level.'],
]

export function Landing() {
  return (
    <div className="min-h-screen">
      <header className="mx-auto flex max-w-6xl items-center justify-between px-6 py-5">
        <Logo />
        <div className="flex items-center gap-4">
          <Link to="/dashboard" className="text-sm text-muted hover:text-fg">Dashboard</Link>
          <ThemeToggle />
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-6">
        <section className="grid items-center gap-12 py-16 lg:grid-cols-[1.1fr_1fr]">
          <div>
            <p className="mb-4 font-mono text-xs uppercase tracking-[0.2em] text-accent-fg">Serve analysis</p>
            <h1 className="text-4xl font-semibold leading-tight tracking-tight text-fg sm:text-5xl">
              Up Your Game in 3 Steps
            </h1>
            <p className="mt-5 max-w-xl text-lg leading-relaxed text-muted">
              Upload an ordinary phone recording of your serve. SweetSpot tracks your body frame by frame, splits the
              motion into phases and measures your technique. It also tells you how far each number can be trusted.
            </p>
            <div className="mt-8 flex flex-wrap gap-3">
              <Link to="/upload" className={`${buttonPrimary} px-5 py-3 text-base`}>Analyze your technique</Link>
              <Link to="/dashboard" className={`${buttonSecondary} px-5 py-3 text-base`}>View past analyses</Link>
            </div>
          </div>
          <HeroVisual />
        </section>

        <section className="border-t border-line py-14">
          <h2 className="mb-8 text-sm font-semibold uppercase tracking-wider text-muted">How it works</h2>
          <ol className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {STEPS.map(([title, text], i) => (
              <li key={title} className="rounded-xl border border-line bg-panel p-5">
                <span className="font-mono text-xs text-accent-fg">0{i + 1}</span>
                <h3 className="mt-2 font-semibold text-fg">{title}</h3>
                <p className="mt-2 text-sm leading-relaxed text-muted">{text}</p>
              </li>
            ))}
          </ol>
        </section>

        <section className="grid gap-6 border-t border-line py-14 md:grid-cols-2">
          <div>
            <h2 className="text-xl font-semibold text-fg">Measurements you can trust</h2>
            <p className="mt-3 leading-relaxed text-muted">
              A phone camera sees your body in 2D, and some angles hide what matters. SweetSpot never presents a shaky
              measurement as fact. Every value carries a high, moderate or low confidence rating, based on how well
              the joints were tracked and whether the camera angle suits that measurement.
            </p>
          </div>
          <div className="space-y-2 rounded-xl border border-line bg-panel p-5 font-mono text-sm">
            {[
              ['Hitting elbow at contact', '168°', 'high'],
              ['Maximum knee bend', '41°', 'moderate'],
              ['Shoulder tilt at trophy', '~22°', 'low'],
            ].map(([label, value, level]) => (
              <div key={label} className="flex items-center justify-between rounded-lg bg-panel-2 px-4 py-3">
                <span className="font-sans text-soft">{label}</span>
                <span className="flex items-center gap-3">
                  <span className={level === 'low' ? 'text-muted' : 'text-fg'}>{value}</span>
                  <span
                    className={`size-2 rounded-full ${level === 'high' ? 'bg-high' : level === 'moderate' ? 'bg-moderate' : 'bg-low'}`}
                  />
                </span>
              </div>
            ))}
            <p className="pt-1 font-sans text-xs text-muted">Example values for illustration.</p>
          </div>
        </section>
      </main>

      <footer className="border-t border-line py-8 text-center text-xs text-muted">
        SweetSpot is in early development. Measurements are estimates from 2D video, not a medical or coaching assessment.
      </footer>
    </div>
  )
}

/** A stylised skeleton at the trophy position, drawn in SVG. */
function HeroVisual() {
  const p = {
    head: [205, 70], ls: [190, 120], rs: [222, 122], le: [168, 60], lw: [176, 10],
    re: [262, 112], rw: [252, 58], lh: [196, 230], rh: [218, 232],
    lk: [222, 300], rk: [244, 296], la: [196, 372], ra: [224, 370],
  } as const
  const bones: [keyof typeof p, keyof typeof p][] = [
    ['ls', 'rs'], ['ls', 'le'], ['le', 'lw'], ['rs', 're'], ['re', 'rw'], ['ls', 'lh'], ['rs', 'rh'],
    ['lh', 'rh'], ['lh', 'lk'], ['lk', 'la'], ['rh', 'rk'], ['rk', 'ra'],
  ]
  return (
    <div className="relative overflow-hidden rounded-2xl border border-line bg-gradient-to-b from-panel-2 to-panel p-6">
      <div className="mb-3 flex items-center justify-between text-xs">
        <span className="rounded-md bg-black/50 px-2 py-1 font-semibold text-accent">Trophy position</span>
        <span className="font-mono text-muted">0:01.10</span>
      </div>
      <svg viewBox="0 0 420 400" className="mx-auto h-72 w-full">
        <defs>
          <linearGradient id="court" x1="0" x2="0" y1="0" y2="1">
            <stop offset="0" style={{ stopColor: 'var(--color-line)', stopOpacity: 0 }} />
            <stop offset="1" style={{ stopColor: 'var(--color-line)' }} />
          </linearGradient>
        </defs>
        <rect x="0" y="300" width="420" height="100" fill="url(#court)" />
        <line x1="0" y1="378" x2="420" y2="378" style={{ stroke: 'var(--color-line)' }} strokeWidth="2" />
        <circle cx="180" cy="-6" r="8" style={{ fill: 'var(--color-accent)' }} opacity="0.9" />
        {bones.map(([a, b]) => (
          <line key={a + b} x1={p[a][0]} y1={p[a][1]} x2={p[b][0]} y2={p[b][1]} style={{ stroke: 'var(--color-high)' }} strokeWidth="5" strokeLinecap="round" />
        ))}
        {Object.entries(p).map(([k, [x, y]]) => (
          <circle key={k} cx={x} cy={y} r={k === 'head' ? 16 : 6} style={{ fill: k === 'head' ? 'none' : 'var(--color-high)', stroke: k === 'head' ? 'var(--color-high)' : 'var(--color-panel)' }} strokeWidth={k === 'head' ? 4 : 2} />
        ))}
        <path d="M 262 112 m -26 4 a 26 26 0 0 1 2 -30" fill="none" style={{ stroke: 'var(--color-moderate)' }} strokeWidth="2" />
        <text x="290" y="96" style={{ fill: 'var(--color-moderate)' }} fontSize="13" fontFamily="ui-monospace">elbow 94°</text>
        <path d="M 244 296 m -22 -14 a 26 26 0 0 0 -4 30" fill="none" style={{ stroke: 'var(--color-chart-2)' }} strokeWidth="2" />
        <text x="262" y="322" style={{ fill: 'var(--color-chart-2)' }} fontSize="13" fontFamily="ui-monospace">knee bend 38°</text>
      </svg>
      <div className="mt-2 grid grid-cols-8 gap-1">
        {Array.from({ length: 8 }, (_, i) => (
          <div key={i} className={`h-1 rounded-full ${i <= 2 ? 'bg-accent' : 'bg-fg/10'}`} />
        ))}
      </div>
    </div>
  )
}
