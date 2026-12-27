import { useEffect, useMemo, useState } from 'react'
import { api, type Analysis, type Reference, type ReferenceDetail, type ServeResult } from './api'
import type { CompareSpec } from './components/Pose3DView'

/** Which of a reference's serves to show first: its chosen one, if it has one, else the first. */
function firstServe(ref: Reference | undefined): number {
  return ref?.default_serve && ref.default_serve <= ref.serve_count ? ref.default_serve - 1 : 0
}

/** State for comparing this analysis with a reference serve: which one, which of its serves, and the layout. */
export function useComparison(analysis: Analysis, serve: ServeResult | null) {
  const [references, setReferences] = useState<Reference[]>([])
  const [referenceId, setReferenceId] = useState<string | null>(null)
  const [refAnalysis, setRefAnalysis] = useState<ReferenceDetail | null>(null)
  // Which of the reference's serves; null for its default one.
  const [chosenServe, setRefServeIndex] = useState<number | null>(null)
  // Goes up each time you pick a reference yourself, so the player can open the 3D view.
  const [picked, setPicked] = useState(0)

  const reload = () => api.listReferences().then(setReferences, () => setReferences([]))
  useEffect(() => {
    // Open on the first built-in pro, so the comparison is there without choosing anything.
    api.listReferences().then((refs) => {
      setReferences(refs)
      const first = refs.find((r) => r.builtin && r.analysis_id !== analysis.id)
      if (first) setReferenceId((id) => id ?? first.id)
    }, () => setReferences([]))
  }, [analysis.id])

  useEffect(() => {
    if (!referenceId) return
    let cancelled = false
    api.getReference(referenceId).then((a) => !cancelled && setRefAnalysis(a), () => !cancelled && setRefAnalysis(null))
    return () => {
      cancelled = true
    }
  }, [referenceId])

  const reference = references.find((r) => r.id === referenceId) ?? null
  const refServeIndex = chosenServe ?? firstServe(reference ?? undefined)
  const loaded = refAnalysis?.id === referenceId ? refAnalysis : null
  const refServe = loaded?.result?.serves[refServeIndex] ?? null
  const ownSide = analysis.result?.handedness?.side
  const refSide = loaded?.result?.handedness?.side

  const spec = useMemo<CompareSpec | null>(() => {
    if (!reference || !serve || !refServe) return null
    return {
      url: api.referencePose3dUrl(reference.id),
      name: reference.name,
      ownPhases: serve.phases,
      refPhases: refServe.phases,
      mirror: !!ownSide && !!refSide && ownSide !== refSide,
      ownHand: ownSide ?? 'right',
      refHand: refSide ?? 'right',
    }
  }, [reference, serve, refServe, ownSide, refSide])

  const choose = (id: string | null) => {
    setReferenceId(id)
    setRefServeIndex(null)
    if (id) setPicked((n) => n + 1)
  }

  return {
    references, reload, reference, referenceId, choose, refAnalysis: loaded, refServe, refServeIndex,
    setRefServeIndex, spec, picked,
  }
}

