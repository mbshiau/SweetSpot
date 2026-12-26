import { useEffect, useRef, useState, type RefObject } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { createMannequin } from '../mannequin'

export type Pose3D = {
  fps: number
  times: number[]
  floor_y: number
  /** Per frame: 33 × [x, y, z, visibility] in metres (y down, z away from the camera), or null. */
  frames: (number[][] | null)[]
}

const VIEWS = {
  camera: { label: 'Camera', position: [0, 0.2, 4.2] },
  left: { label: 'Left', position: [-4.2, 0.2, 0] },
  right: { label: 'Right', position: [4.2, 0.2, 0] },
  above: { label: 'Above', position: [0, 4.5, 0.01] },
} as const
type View = keyof typeof VIEWS

const toScene = (p: number[]) => new THREE.Vector3(p[0], -p[1], -p[2])

/**
 * The player's pose in 3D, following the video's current time. MediaPipe's 3D estimate from a single camera:
 * the shape of the pose is plausible, but depth (toward and away from the camera) is the least certain part.
 */
export function Pose3DView({ url, video, highlight = [] }: {
  url: string
  video: RefObject<HTMLVideoElement | null>
  highlight?: number[]
}) {
  const mountRef = useRef<HTMLDivElement>(null)
  const viewRef = useRef<(view: View) => void>(() => {})
  const [data, setData] = useState<Pose3D | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false
    fetch(url)
      .then(async (r) => {
        if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail ?? 'Could not load the 3D pose.')
        return r.json() as Promise<Pose3D>
      })
      .then((d) => !cancelled && setData(d), (e: Error) => !cancelled && setError(e.message))
    return () => {
      cancelled = true
    }
  }, [url])

  useEffect(() => {
    const mount = mountRef.current
    if (!data || !mount) return

    const styles = getComputedStyle(document.documentElement)
    const colour = (name: string, fallback: string) => styles.getPropertyValue(name).trim() || fallback
    const scene = new THREE.Scene()
    scene.background = new THREE.Color(colour('--color-panel-2', '#161c25'))

    const camera = new THREE.PerspectiveCamera(35, 1, 0.05, 50)
    const renderer = new THREE.WebGLRenderer({ antialias: true })
    renderer.setPixelRatio(window.devicePixelRatio)
    mount.appendChild(renderer.domElement)
    const controls = new OrbitControls(camera, renderer.domElement)
    controls.enableDamping = true
    controls.target.set(0, 0, 0)

    scene.add(new THREE.HemisphereLight(0xffffff, 0x334155, 1.8))
    const key = new THREE.DirectionalLight(0xffffff, 1.5)
    key.position.set(2, 4, 3)
    scene.add(key)
    const rim = new THREE.DirectionalLight(0xffffff, 0.8)
    rim.position.set(-3, 2, -3)
    scene.add(rim)

    const floorY = -data.floor_y
    const floor = new THREE.Mesh(
      new THREE.CircleGeometry(2.2, 64),
      new THREE.MeshStandardMaterial({ color: colour('--color-chart-2', '#5fb4ff'), transparent: true, opacity: 0.18 }),
    )
    floor.rotation.x = -Math.PI / 2
    floor.position.y = floorY
    scene.add(floor)
    const grid = new THREE.GridHelper(4.4, 22, 0x64748b, 0x334155)
    grid.position.y = floorY + 0.001
    scene.add(grid)

    // A soft, matte finish like a clay figure; the hitting arm keeps the app's accent colour.
    const bodyMaterial = new THREE.MeshStandardMaterial({ color: colour('--color-ai', '#9b8cff'), roughness: 0.75 })
    const armMaterial = new THREE.MeshStandardMaterial({ color: colour('--color-accent', '#c8f04a'), roughness: 0.7 })
    const unsureMaterial = new THREE.MeshStandardMaterial({ color: 0x94a3b8, transparent: true, opacity: 0.45 })
    const figure = createMannequin({ body: bodyMaterial, accent: armMaterial, unsure: unsureMaterial, accentJoints: highlight })
    scene.add(figure.group)

    let shown = -1
    const pose = (frame: number) => {
      const kp = data.frames[frame]
      figure.group.visible = !!kp
      if (kp) {
        figure.update(kp.map(toScene), kp.map((k) => k[3]))
        // Keep the player centred: follow the hips across the court (not up and down, so jumps stay visible).
        const hips = toScene(kp[23]).add(toScene(kp[24])).multiplyScalar(0.5)
        follow.set(hips.x, 0, hips.z)
      }
    }
    const follow = new THREE.Vector3()

    const setView = (view: View) => {
      const [x, y, z] = VIEWS[view].position
      camera.position.set(x, y, z).add(controls.target)
      controls.update()
    }
    viewRef.current = setView
    setView('camera')

    const frameAt = (t: number) => {
      const i = Math.round(t * data.fps)
      return Math.max(0, Math.min(data.frames.length - 1, i))
    }
    const resize = () => {
      const { clientWidth: w, clientHeight: h } = mount
      if (!w || !h) return
      renderer.setSize(w, h, false)
      renderer.domElement.style.width = '100%'
      renderer.domElement.style.height = '100%'
      camera.aspect = w / h
      // In a narrow pane keep the horizontal field of view instead of the vertical one, so the player fits.
      const fov = 35
      camera.fov = camera.aspect >= 1 ? fov : (2 * Math.atan(Math.tan((fov * Math.PI) / 360) / camera.aspect) * 180) / Math.PI
      camera.updateProjectionMatrix()
    }
    const observer = new ResizeObserver(resize)
    observer.observe(mount)
    resize()

    let raf = 0
    const loop = () => {
      const frame = frameAt(video.current?.currentTime ?? 0)
      if (frame !== shown) {
        pose(frame)
        shown = frame
      }
      // Ease the view toward the player so it does not jerk with every step.
      const step = follow.clone().sub(controls.target).multiplyScalar(0.12)
      controls.target.add(step)
      camera.position.add(step)
      controls.update()
      renderer.render(scene, camera)
      raf = requestAnimationFrame(loop)
    }
    loop()

    return () => {
      cancelAnimationFrame(raf)
      observer.disconnect()
      controls.dispose()
      renderer.dispose()
      figure.dispose()
      for (const m of [bodyMaterial, armMaterial, unsureMaterial]) m.dispose()
      mount.removeChild(renderer.domElement)
    }
  }, [data, video, highlight])

  return (
    <div className="absolute inset-0">
      <div ref={mountRef} className="absolute inset-0 cursor-grab active:cursor-grabbing" />
      {!data && (
        <div className="absolute inset-0 flex items-center justify-center p-6 text-center text-sm text-muted">
          {error ?? 'Loading 3D pose…'}
        </div>
      )}
      {data && (
        <>
          <div className="absolute right-3 top-3 flex gap-1 rounded-md bg-black/50 p-1 backdrop-blur">
            {(Object.keys(VIEWS) as View[]).map((v) => (
              <button
                key={v}
                onClick={() => viewRef.current(v)}
                className="rounded px-2 py-0.5 text-xs text-white/80 hover:bg-white/15 hover:text-white"
              >
                {VIEWS[v].label}
              </button>
            ))}
          </div>
          <p className="pointer-events-none absolute bottom-2 left-3 right-3 text-[11px] text-muted">
            Drag to rotate, scroll to zoom. 3D estimated from one camera: depth is approximate.
          </p>
        </>
      )}
    </div>
  )
}
