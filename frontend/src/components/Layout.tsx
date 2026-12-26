import { NavLink, Outlet } from 'react-router-dom'
import { Logo } from './ui'
import { buttonPrimary } from '../format'

const linkClass = ({ isActive }: { isActive: boolean }) =>
  `rounded-md px-3 py-1.5 text-sm transition ${isActive ? 'bg-white/5 text-white' : 'text-muted hover:text-white'}`

export function Layout() {
  return (
    <div className="min-h-screen">
      <header className="sticky top-0 z-20 border-b border-line bg-ink/85 backdrop-blur">
        <div className="mx-auto flex max-w-7xl items-center gap-6 px-6 py-3">
          <Logo />
          <nav className="flex gap-1">
            <NavLink to="/dashboard" className={linkClass}>Dashboard</NavLink>
          </nav>
          <NavLink to="/upload" className={`${buttonPrimary} ml-auto`}>Upload serve</NavLink>
        </div>
      </header>
      <main className="mx-auto max-w-7xl px-6 py-8">
        <Outlet />
      </main>
    </div>
  )
}
