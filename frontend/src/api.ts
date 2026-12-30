export type Level = 'high' | 'moderate' | 'low'

/** The player's own settings: what the video can't reliably tell. Unset until the player chooses. */
export type Player = { backhand: 'one' | 'two' | null }

/** Where a serve's detailed analysis (the HMR body, then racket tracking) stands. */
export type ServeDetail = {
  number: number
  state: 'unavailable' | 'idle' | 'queued' | 'running' | 'done' | 'failed'
  /** While queued or running: which part is waiting or under way, the 3D body first, then the racket. */
  step: 'body' | 'racket' | null
  error: string | null
}
export type Confidence = { score: number; level: Level }
export type QualityLevel = 'good' | 'fair' | 'poor' | 'unknown' | 'not_assessed'

export type Video = {
  id: string
  original_filename: string
  stroke_type: string
  created_at: string
  duration_s: number
  fps: number
  width: number
  height: number
  size_bytes: number
}

export type Phase = {
  key: string
  label: string
  description: string
  frame: number
  time: number
  confidence: Confidence
}

/** A body point: one landmark index, or two whose midpoint is used. */
export type GeometryPoint = number[]

/** How a measurement was computed, so it can be drawn on the frame it was taken from. */
export type Geometry =
  | { kind: 'angle'; points: [GeometryPoint, GeometryPoint, GeometryPoint] }
  | { kind: 'two_lines'; lines: [[GeometryPoint, GeometryPoint], [GeometryPoint, GeometryPoint]] }
  | { kind: 'line_vs_reference'; reference: 'vertical' | 'horizontal'; line: [GeometryPoint, GeometryPoint] }
  | { kind: 'height'; base: GeometryPoint; top: GeometryPoint; reference_frame: number; reference_top: GeometryPoint }
  | { kind: 'path'; point: GeometryPoint; from_frame: number; to_frame: number; peak_frame: number }
  | { kind: 'duration'; from_frame: number; to_frame: number; from_phase: string; to_phase: string }

export type Metric = {
  key: string
  label: string
  value: number
  unit: string
  frame: number
  time: number
  phase: string
  confidence: Confidence
  reliable: boolean
  description: string
  note: string | null
  landmarks?: number[]
  geometry?: Geometry | null
}

export type ServeResult = {
  number: number
  start_time: number
  end_time: number
  contact_time: number
  phase_order_consistent: boolean
  phases: Phase[]
  metrics: Metric[]
  series: {
    time: number[]
    hitting_elbow_angle: (number | null)[]
    knee_flexion: (number | null)[]
    hitting_wrist_height: (number | null)[]
  }
  confidence: Confidence
}

export type Quality = {
  camera_view: { label: string; name: string; confidence: number; shoulder_ratio: number | null }
  detection_rate: number
  player_visibility: { level: QualityLevel; score: number }
  joint_tracking: { level: Level; score: number }
  racket_visibility: { level: QualityLevel; note: string }
  framing: { level: QualityLevel; player_height_fraction: number | null; cut_off: boolean }
  resolution: { level: QualityLevel; width: number; height: number }
  frame_rate: { level: QualityLevel; fps: number }
  lighting: { level: QualityLevel; brightness: number | null }
  sharpness: { level: QualityLevel; score: number | null }
  suitability: { level: 'suitable' | 'limited' | 'unsuitable'; summary: string }
  recommendations: string[]
}

/** One 3D measurement scored against the reference pro (see backend app/coaching/scores.py). */
export type ScoreItem = {
  key: string
  label: string
  unit: string
  value: number
  ref_value: number
  /** Who the reference value is from, when not the reference player (racket measures: research on elite serves). */
  ref_name?: string | null
  better: 'more' | 'less' | 'match'
  /** When it was measured (seconds into the video). */
  time: number
  score: number
  /** For a range: where it went from and to. */
  detail: string | null
}

export type ScoreCategory = {
  key: string
  label: string
  score: number | null
  confidence: Level | null
  /** Why the confidence is below high, in a sentence or two. */
  confidence_reason?: string | null
  items: ScoreItem[]
  /** The measurement that most holds the score down, when one does. */
  focus: string | null
  /** How it is measured, for the player. */
  how: string
  /** Cues and drills to improve it. */
  improve: string[]
  note: string | null
}

export type Scores =
  | { pending: true }
  | {
    pending?: false
    reference: { name: string; serves: number }
    /** Measured on the fitted 3D body, or (where bodies cannot be built) the 3D pose. */
    source: 'body' | 'pose'
    overall: number | null
    categories: ScoreCategory[]
    /** How fast the speed chain moves, from the fitted body only. */
    power: PowerScores | null
  }

export type PowerScores = {
  overall: number | null
  /** The links of the speed chain from the ground up, and their combined score. */
  chain: { key: string; label: string; score: number | null; children: ScoreCategory[] }
  hand: ScoreCategory
  /** Racket speed, from the racket found in slow-motion video. */
  racket: ScoreCategory
  /** Where finding the racket stands: "pending" while it is being found. */
  racket_status: 'ready' | 'pending' | 'slow_video' | 'failed' | 'unavailable'
  /** The chain's weakest link. */
  weakest: string | null
}

export type AnalysisResult = {
  pipeline_version: string
  stroke_type: string
  video: { fps: number; width: number; height: number; duration: number; frame_count: number }
  segment: [number, number] | null
  detection_rate: number
  quality: Quality
  handedness: { side: 'left' | 'right'; confidence: Confidence } | null
  serves: ServeResult[]
  /** Missing on analyses made before groundstrokes were looked for. */
  groundstrokes?: Groundstroke[]
  warnings: string[]
}

/** A forehand or backhand: measured, not scored (there are no professional references for them yet). */
export type Groundstroke = {
  number: number
  kind: 'forehand' | 'backhand'
  label: string
  start_time: number
  contact_time: number
  end_time: number
  confidence: Confidence
  metrics: StrokeMetric[]
}

export type StrokeMetric = {
  key: string
  label: string
  value: number
  unit: string
  time: number
  confidence: Confidence
  description: string
  /** Measured only for this kind of backhand; null for every stroke. */
  backhand: 'one' | 'two' | null
}

export type AnalysisSummary = {
  id: string
  video: Video
  status: 'queued' | 'processing' | 'completed' | 'failed'
  stage: string
  progress: number
  error: string | null
  created_at: string
  completed_at: string | null
  segment: [number, number] | null
  serve_count: number | null
  suitability: string | null
  confidence: Level | null
  /** Set when this analysis is a reference serve (such as a professional) to compare against. */
  reference_name: string | null
}

export type Reference = {
  /** Built-in pros: "pro-…". Your own references: the analysis id. */
  id: string
  analysis_id: string | null
  /** Ships with the app (rather than marked by you). */
  builtin: boolean
  source: string | null
  name: string
  serve_count: number
  camera_view: string | null
  handedness: 'left' | 'right' | null
  created_at: string | null
  /** For a pro with several serves, the one to compare with first (numbered from 1). */
  default_serve?: number | null
}

/** Timing of a realistic body built for one serve. */
export type BodyMeta = {
  serve: number
  /** Pose-data frame of the first stored body frame; bodies store every `step`-th frame. */
  first_frame: number
  step: number
  fps: number
  n_frames: number
  n_vertices: number
  /** Median distance between the body's joints and the tracked joints. */
  error_cm: number
  /** The fitting it was built with (raised when the fitting changes). */
  version?: number
  /** Built from joint rotations read from the video with HMR 2.0. */
  hmr?: boolean
}

export type BodyStatus = {
  status: 'missing' | 'queued' | 'running' | 'ready' | 'failed'
  progress?: number
  error?: string
  meta?: BodyMeta
  /** HMR 2.0 is still reading this serve from the video: an improved body replaces this one when it is done. */
  improving?: boolean
}

export type ReferenceDetail = Reference & { result: Pick<AnalysisResult, 'serves' | 'handedness' | 'quality'> }

export type Analysis = AnalysisSummary & { result: AnalysisResult | null }

/** Per-frame keypoints: 33 landmarks of [x, y, visibility] in normalized image coordinates, or null. */
export type PoseData = {
  fps: number
  width: number
  height: number
  times: number[]
  frames: (number[][] | null)[]
}

export type FeedbackEvidence = {
  serve: number
  metric_key: string
  label: string
  value: number
  unit: string
  time: number
  confidence: Level
}

export type FeedbackObservation = {
  type: 'strength' | 'improvement' | 'consistency' | 'recording'
  title: string
  observation: string
  why_it_matters: string
  suggestion: string
  drill: string
  certainty: 'measured' | 'tentative'
  evidence: FeedbackEvidence[]
}

export type Feedback = {
  analysis_id: string
  status: 'generating' | 'completed' | 'failed'
  error: string | null
  created_at: string
  content: {
    summary: string
    observations: FeedbackObservation[]
    limitations: string[]
    model: string
  } | null
}

async function request<T>(path: string, init?: RequestInit, options?: { notFound?: T }): Promise<T> {
  const response = await fetch(path, init)
  if (response.status === 404 && options && 'notFound' in options) return options.notFound as T
  if (!response.ok) {
    let message = `Request failed (${response.status})`
    try {
      const body = await response.json()
      if (typeof body.detail === 'string') message = body.detail
      else if (Array.isArray(body.detail)) message = body.detail.map((d: { msg: string }) => d.msg).join(' ')
    } catch {
      /* keep the generic message */
    }
    throw new Error(message)
  }
  return (response.status === 204 ? undefined : await response.json()) as T
}

// Serves analysed before the recovery phase was dropped still list it: leave it out.
function withoutRecovery<T extends { result: { serves: ServeResult[] } | null }>(item: T): T {
  if (!item.result) return item
  const serves = item.result.serves.map((s) => ({ ...s, phases: s.phases.filter((p) => p.key !== 'recovery') }))
  return { ...item, result: { ...item.result, serves } }
}

const bodyVersion = (meta: BodyMeta) => `?v=${meta.version ?? 0}${meta.hmr ? '-hmr' : ''}`

export const api = {
  listAnalyses: () => request<AnalysisSummary[]>('/api/analyses'),
  getAnalysis: (id: string) => request<Analysis>(`/api/analyses/${id}`).then(withoutRecovery),
  getPose: (id: string) => request<PoseData>(`/api/analyses/${id}/pose`),
  deleteAnalysis: (id: string) => request<void>(`/api/analyses/${id}`, { method: 'DELETE' }),
  /** Analyse the same video again: only the given segment (in seconds), or the whole video when omitted. */
  reanalyze: (id: string, segment?: [number, number]) =>
    request<Analysis>(`/api/analyses/${id}/reanalyze`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(segment ? { start_s: segment[0], end_s: segment[1] } : {}),
    }),
  /** Resolves to null when no feedback has been generated yet. */
  getFeedback: (id: string) => request<Feedback | null>(`/api/analyses/${id}/feedback`, undefined, { notFound: null }),
  generateFeedback: (id: string) => request<Feedback>(`/api/analyses/${id}/feedback`, { method: 'POST' }),
  bodyAvailable: () => request<{ available: boolean }>('/api/body'),
  getScores: (id: string, serve: number) =>
    request<Scores | null>(`/api/analyses/${id}/serves/${serve}/scores`, undefined, { notFound: null }),
  getPlayer: () => request<Player>('/api/player'),
  setPlayer: (player: Player) =>
    request<Player>('/api/player', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(player),
    }),
  getRemovedStrokes: (id: string) => request<number[]>(`/api/analyses/${id}/strokes/removed`),
  setStrokeRemoved: (id: string, number: number, removed: boolean) =>
    request<number[]>(`/api/analyses/${id}/strokes/${number}/removed`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ removed }),
    }),
  getServesDetail: (id: string) => request<{ serves: ServeDetail[] }>(`/api/analyses/${id}/serves/detail`),
  analyzeServe: (id: string, serve: number) =>
    request<ServeDetail>(`/api/analyses/${id}/serves/${serve}/analyze`, { method: 'POST' }),
  getBody: (id: string, serve: number) => request<BodyStatus>(`/api/analyses/${id}/serves/${serve}/body`),
  buildBody: (id: string, serve: number) =>
    request<BodyStatus>(`/api/analyses/${id}/serves/${serve}/body`, { method: 'POST' }),
  // A body rebuilt with a newer fit, or improved with HMR 2.0, gets its own address, so the browser loads it
  // rather than an earlier one it kept.
  bodyDataUrl: (id: string, serve: number, meta: BodyMeta) => `/api/analyses/${id}/serves/${serve}/body.bin${bodyVersion(meta)}`,
  getReferenceBody: (id: string, serve: number) => request<BodyStatus>(`/api/references/${id}/serves/${serve}/body`),
  referenceBodyDataUrl: (id: string, serve: number, meta: BodyMeta) =>
    `/api/references/${id}/serves/${serve}/body.bin${bodyVersion(meta)}`,
  listReferences: () => request<Reference[]>('/api/references'),
  getReference: (id: string) => request<ReferenceDetail>(`/api/references/${id}`).then(withoutRecovery),
  referencePose3dUrl: (id: string) => `/api/references/${id}/pose3d`,
  pose3dUrl: (id: string) => `/api/analyses/${id}/pose3d`,
  videoUrl: (id: string) => `/api/analyses/${id}/video`,
  overlayUrl: (id: string) => `/api/analyses/${id}/overlay`,

  /** Upload with progress reporting (fetch cannot report upload progress, XMLHttpRequest can). */
  upload(file: File, onProgress: (fraction: number) => void): Promise<Analysis> {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest()
      const form = new FormData()
      form.append('file', file)
      form.append('stroke_type', 'serve')
      xhr.open('POST', '/api/videos')
      xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total)
      xhr.onload = () => {
        let body: { detail?: unknown } = {}
        try {
          body = JSON.parse(xhr.responseText)
        } catch {
          /* non-JSON error */
        }
        if (xhr.status >= 200 && xhr.status < 300) resolve(body as Analysis)
        else reject(new Error(typeof body.detail === 'string' ? body.detail : `Upload failed (${xhr.status})`))
      }
      xhr.onerror = () => reject(new Error('Could not reach the SweetSpot server. Is the backend running?'))
      xhr.send(form)
    })
  },
}

export const STAGE_LABELS: Record<string, string> = {
  queued: 'Waiting in queue',
  preparing: 'Preparing video',
  tracking: 'Tracking your body',
  analyzing: 'Analysing the serve',
  rendering: 'Rendering skeleton overlay',
  body: 'Building your 3D body',
  saving: 'Saving results',
  completed: 'Done',
  failed: 'Failed',
}
