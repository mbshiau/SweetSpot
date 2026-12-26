import { createContext, useContext } from 'react'

export type Theme = 'light' | 'dark'

export const STORAGE_KEY = 'sweetspot-theme'

/** The saved choice, or the operating system's preference when nothing is saved. */
export function initialTheme(): Theme {
  const saved = localStorage.getItem(STORAGE_KEY)
  if (saved === 'light' || saved === 'dark') return saved
  return window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark'
}

export const ThemeContext = createContext<{ theme: Theme; toggle: () => void }>({
  theme: 'dark',
  toggle: () => {},
})

export const useTheme = () => useContext(ThemeContext)

/** Colours for SVG charts, which need literal values rather than CSS classes. */
export const CHART_COLOURS = {
  dark: { grid: '#232c38', axis: '#8a96a6', marker: '#3a4656', cursor: '#ffffff', panel: '#11161d', line1: '#c8f04a', line2: '#5fb4ff' },
  light: { grid: '#dce2ea', axis: '#5f6b7a', marker: '#b8c2ce', cursor: '#0b1017', panel: '#ffffff', line1: '#6b9a00', line2: '#1f7fd1' },
} as const
