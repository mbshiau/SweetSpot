import { useEffect, useState } from 'react'
import { api, type Player } from './api'

/** The player's settings, loaded and saved. The backhand starts unset: there is no default. */
export function usePlayer() {
  const [player, setPlayer] = useState<Player | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    api.getPlayer().then(setPlayer, (e: Error) => setError(e.message))
  }, [])

  const chooseBackhand = (backhand: 'one' | 'two') => {
    setError(null)
    api.setPlayer({ ...player, backhand }).then(setPlayer, (e: Error) => setError(e.message))
  }
  return { player, error, chooseBackhand }
}
