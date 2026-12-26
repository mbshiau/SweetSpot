import { useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { api } from '../api'
import { Card, ProgressBar } from '../components/ui'
import { buttonPrimary, buttonSecondary } from '../format'

const MAX_MB = 500
const TIPS = [
  ['Angle', 'Film from the side or a side-diagonal (about 45°). Avoid filming straight from the front or back.'],
  ['Framing', 'Keep your whole body in view, with space above your head for the toss and contact.'],
  ['Distance', 'Stand so you fill roughly half of the frame height. Too far away and joints become hard to track.'],
  ['Stability', 'Rest the phone on a tripod, bag or fence so the camera does not move.'],
  ['Frame rate', 'Use 60 fps or slow motion if your phone offers it. The swing is over in a fraction of a second.'],
  ['Length', 'Trim the clip to one or a few serves. Each video can be up to 2 minutes long.'],
]

export function Upload() {
  const navigate = useNavigate()
  const inputRef = useRef<HTMLInputElement>(null)
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState<string | null>(null)
  const [dragging, setDragging] = useState(false)
  const [progress, setProgress] = useState<number | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => () => {
    if (preview) URL.revokeObjectURL(preview)
  }, [preview])

  const choose = (candidate: File | undefined) => {
    setError(null)
    if (!candidate) return
    const extension = candidate.name.toLowerCase().split('.').pop()
    if (!['mp4', 'mov'].includes(extension ?? '')) {
      setError('Unsupported file type. Choose an MP4 or MOV video.')
      return
    }
    if (candidate.size > MAX_MB * 1024 * 1024) {
      setError(`This video is larger than ${MAX_MB} MB. Trim it to the serve and try again.`)
      return
    }
    setFile(candidate)
    setPreview(URL.createObjectURL(candidate))
  }

  const submit = async () => {
    if (!file) return
    setError(null)
    setProgress(0)
    try {
      const analysis = await api.upload(file, setProgress)
      navigate(`/analysis/${analysis.id}`)
    } catch (e) {
      setError((e as Error).message)
      setProgress(null)
    }
  }

  const uploading = progress !== null

  return (
    <div className="grid gap-6 lg:grid-cols-[1fr_360px]">
      <div className="space-y-4">
        <div>
          <h1 className="text-2xl font-semibold text-fg">Upload a serve</h1>
          <p className="mt-1 text-muted">MP4 or MOV, up to {MAX_MB} MB and 2 minutes.</p>
        </div>

        {!file ? (
          <div
            onDragOver={(e) => {
              e.preventDefault()
              setDragging(true)
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault()
              setDragging(false)
              choose(e.dataTransfer.files[0])
            }}
            onClick={() => inputRef.current?.click()}
            className={`flex cursor-pointer items-center justify-center gap-3 rounded-xl border border-dashed px-6 py-10 transition ${
              dragging ? 'border-accent bg-accent/5' : 'border-line hover:border-muted/50 hover:bg-panel'
            }`}
          >
            <svg viewBox="0 0 24 24" className="size-5 shrink-0 text-muted" fill="none" stroke="currentColor" strokeWidth="1.5">
              <path d="M12 16V4m0 0l-4 4m4-4l4 4M4 16v2a2 2 0 002 2h12a2 2 0 002-2v-2" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            <p className="text-sm text-muted">
              <span className="font-medium text-soft">Drag your video here</span> or click to choose a file
            </p>
          </div>
        ) : (
          <div className="overflow-hidden rounded-xl border border-line bg-black">
            <video src={preview ?? undefined} className="aspect-video w-full object-contain" controls playsInline muted />
            <div className="flex flex-wrap items-center gap-3 border-t border-line bg-panel px-4 py-3">
              <div className="min-w-0 flex-1">
                <div className="truncate text-sm font-medium text-fg">{file.name}</div>
                <div className="text-xs text-muted">{(file.size / 1024 / 1024).toFixed(1)} MB</div>
              </div>
              {!uploading && (
                <button
                  className={buttonSecondary}
                  onClick={() => {
                    setFile(null)
                    setPreview(null)
                  }}
                >
                  Choose another
                </button>
              )}
              <button className={buttonPrimary} onClick={submit} disabled={uploading}>
                {uploading ? 'Uploading…' : 'Analyze serve'}
              </button>
            </div>
            {uploading && (
              <div className="border-t border-line bg-panel px-4 pb-4">
                <div className="mb-1 flex justify-between pt-3 text-xs text-muted">
                  <span>{progress! < 1 ? 'Uploading' : 'Checking the video'}</span>
                  <span className="font-mono">{Math.round(progress! * 100)}%</span>
                </div>
                <ProgressBar value={progress!} />
              </div>
            )}
          </div>
        )}
        <input
          ref={inputRef}
          type="file"
          accept="video/mp4,video/quicktime,.mp4,.mov"
          className="hidden"
          onChange={(e) => choose(e.target.files?.[0])}
        />

        <div className="grid gap-3 sm:grid-cols-2">
          <label className="rounded-xl border border-line bg-panel p-4">
            <span className="text-xs uppercase tracking-wider text-muted">Stroke type</span>
            <select disabled className="mt-2 block w-full rounded-md border border-line bg-panel-2 px-3 py-2 text-sm text-fg">
              <option>Serve</option>
            </select>
            <span className="mt-1 block text-xs text-muted">Forehand and backhand analysis come later.</span>
          </label>
          <label className="rounded-xl border border-line bg-panel p-4">
            <span className="text-xs uppercase tracking-wider text-muted">Reference player</span>
            <select disabled className="mt-2 block w-full rounded-md border border-line bg-panel-2 px-3 py-2 text-sm text-fg">
              <option>None</option>
            </select>
            <span className="mt-1 block text-xs text-muted">Professional comparison arrives in Phase 5.</span>
          </label>
        </div>

        {error && <p className="rounded-lg border border-low/30 bg-low/10 px-4 py-3 text-sm text-low">{error}</p>}
      </div>

      <Card title="Recording tips">
        <ul className="space-y-4">
          {TIPS.map(([title, text]) => (
            <li key={title}>
              <div className="text-sm font-medium text-fg">{title}</div>
              <p className="mt-0.5 text-sm leading-relaxed text-muted">{text}</p>
            </li>
          ))}
        </ul>
      </Card>
    </div>
  )
}
