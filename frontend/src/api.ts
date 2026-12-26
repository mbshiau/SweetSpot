export type Level = 'high' | 'moderate' | 'low'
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

export type AnalysisResult = {
  pipeline_version: string
  stroke_type: string
  video: { fps: number; width: number; height: number; duration: number; frame_count: number }
  segment: [number, number] | null
  detection_rate: number
  quality: Quality
  handedness: { side: 'left' | 'right'; confidence: Confidence } | null
  serves: ServeResult[]
  warnings: string[]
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
}

export type Analysis = AnalysisSummary & { result: AnalysisResult | null }

/** Per-frame keypoints: 33 landmarks of [x, y, visibility] in normalized image coordinates, or null. */
export type PoseData = {
  fps: number
  width: number
  height: number
  times: number[]
  frames: (number[][] | null)[]
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init)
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

export const api = {
  listAnalyses: () => request<AnalysisSummary[]>('/api/analyses'),
  getAnalysis: (id: string) => request<Analysis>(`/api/analyses/${id}`),
  getPose: (id: string) => request<PoseData>(`/api/analyses/${id}/pose`),
  deleteAnalysis: (id: string) => request<void>(`/api/analyses/${id}`, { method: 'DELETE' }),
  reanalyze: (id: string, start_s: number, end_s: number) =>
    request<Analysis>(`/api/analyses/${id}/reanalyze`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ start_s, end_s }),
    }),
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
  saving: 'Saving results',
  completed: 'Done',
  failed: 'Failed',
}
