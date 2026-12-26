import { Link } from 'react-router-dom'
import { ServeAnimation } from '../components/ServeAnimation'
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
              <Link to="/upload" className={`${buttonPrimary} px-5 py-3 text-base`}>Analyze</Link>
              <Link to="/dashboard" className={`${buttonSecondary} px-5 py-3 text-base`}>My Analyses</Link>
            </div>
          </div>
          <ServeAnimation />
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
