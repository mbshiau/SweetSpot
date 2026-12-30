import { useEffect, useMemo, useRef, useState, type RefObject } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { createMannequin } from '../mannequin'
import type { Phase } from '../api'
import { alignTime, mirrorIndex, motionAlignment } from '../compare'
import { createBodyMesh, loadBody, loadFaces, type BodyData, type BodySource } from '../body'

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

const UP = new THREE.Vector3(0, 1, 0)
const toScene = (p: number[]) => new THREE.Vector3(p[0], -p[1], -p[2])

/** A reference serve (such as a professional's) shown alongside the player, aligned phase by phase. */
export type CompareSpec = {
  url: string
  name: string
  ownPhases: Phase[]
  refPhases: Phase[]
  /** Mirror the reference left to right (a left-handed reference for a right-handed player, or the reverse). */
  mirror: boolean
  ownHand: 'left' | 'right'
  refHand: 'left' | 'right'
}
export type CompareLayout = 'side' | 'overlay'

async function loadPose3D(url: string): Promise<Pose3D> {
  const r = await fetch(url)
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail ?? 'Could not load the 3D pose.')
  return r.json()
}

/** Direction the hip line points in the ground plane, in radians. */
function hipYaw(p: THREE.Vector3[]): number {
  const v = p[24].clone().sub(p[23])
  return Math.atan2(v.z, v.x)
}

function hipCentre(p: THREE.Vector3[]): THREE.Vector3 {
  const c = p[23].clone().add(p[24]).multiplyScalar(0.5)
  return c.setY(0)
}

const NO_BODIES = { own: null, ref: null }
const NO_PHASES: Phase[] = []
const BACKGROUND = '#111214'
const FLOOR = '#0b2152'
const PLAYER = '#7f8fe6'
const GOLD = '#ffc838'

/** Gold that is dim where the surface faces you and bright at its edges, like a glowing outline. */
function glowMaterial(colour: string): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    // strength dims it (1 = full), for a pose that is held rather than moving.
    uniforms: { colour: { value: new THREE.Color(colour) }, strength: { value: 1 } },
    transparent: true,
    // Added on top of what is behind it, so it glows against the dark court.
    blending: THREE.AdditiveBlending,
    vertexShader: `
      varying vec3 vNormal;
      varying vec3 vView;
      void main() {
        vec4 position = modelViewMatrix * vec4(position, 1.0);
        vNormal = normalize(normalMatrix * normal);
        vView = normalize(-position.xyz);
        gl_Position = projectionMatrix * position;
      }`,
    fragmentShader: `
      uniform vec3 colour;
      uniform float strength;
      varying vec3 vNormal;
      varying vec3 vView;
      void main() {
        float edge = pow(1.0 - abs(dot(normalize(vNormal), normalize(vView))), 2.2);
        vec3 c = mix(colour * 0.3, mix(colour, vec3(1.0, 0.98, 0.85), 0.6) * 1.6, edge);
        gl_FragColor = vec4(c * strength, (0.3 + 0.7 * edge) * strength);
      }`,
  })
}

/** A figure drawn as a depth-only pass and then a colour pass (render order `order` and `order + 1`). */
function shellFigure(scene: THREE.Scene, colour: THREE.Material, depth: THREE.Material, order: number) {
  const layers = [depth, colour].map((material, i) => {
    const m = createMannequin({ body: material, accent: material, unsure: material })
    m.group.traverse((o) => {
      o.renderOrder = order + i
    })
    scene.add(m.group)
    return m
  })
  const group = {
    set visible(v: boolean) {
      layers.forEach((l) => (l.group.visible = v))
    },
  }
  return {
    group,
    update: (points: THREE.Vector3[], visibility: number[]) => layers.forEach((l) => l.update(points, visibility)),
    dispose: () => layers.forEach((l) => l.dispose()),
  }
}

/** Landmarks at a fractional frame, blended between the two nearest tracked frames (or the nearer one alone). */
function blendFrames(frames: (number[][] | null)[], f: number): number[][] | null {
  const i0 = Math.floor(f)
  const i1 = Math.min(frames.length - 1, i0 + 1)
  const a = frames[i0]
  const b = frames[i1]
  const t = f - i0
  if (!a || !b || t < 1e-3) return t < 0.5 ? a ?? b : b ?? a
  return a.map((p, j) => p.map((v, k) => v + (b[j][k] - v) * t))
}

function nearestFrame(data: Pose3D, frame: number): number {
  for (let d = 0; d < 15; d++) {
    if (data.frames[frame - d]) return frame - d
    if (data.frames[frame + d]) return frame + d
  }
  return frame
}

// MediaPipe eye landmarks: their height above the floor stands in for the player's height (same for both players).
const EYES = [2, 5]
// A wider difference than this is more likely a tracking problem than two players' heights.
const MAX_HEIGHT_RATIO = 1.6

/**
 * How tall the player stands (m, floor to eyes) in the 3D pose: the median over the frames from the starting
 * position to the ball toss, when both feet are down. Null when those frames are not tracked.
 */
function standingHeight(d: Pose3D, phases: Phase[]): number | null {
  const frameOf = (key: string) => phases.find((p) => p.key === key)?.frame
  const from = frameOf('start') ?? phases[0]?.frame
  if (from === undefined) return null
  const to = Math.max(from + 1, frameOf('toss') ?? from + Math.round(0.5 * d.fps))
  const heights: number[] = []
  for (let i = Math.max(0, from); i <= Math.min(d.frames.length - 1, to); i++) {
    const f = d.frames[i]
    if (f) heights.push(d.floor_y - (f[EYES[0]][1] + f[EYES[1]][1]) / 2)
  }
  if (!heights.length) return null
  heights.sort((a, b) => a - b)
  const h = heights[Math.floor(heights.length / 2)]
  return h > 0.5 ? h : null
}

/** How tall a built body stands (m, floor to the top of the head): the median over its first frames. */
function bodyHeight(body: BodyData): number | null {
  const n = body.meta.n_vertices
  const heights: number[] = []
  // Bodies begin a little before the starting position, standing with the arms down.
  for (let f = 0; f < Math.min(5, body.meta.n_frames); f++) {
    let lo = Infinity
    let hi = -Infinity
    for (let k = f * n * 3 + 1; k < (f + 1) * n * 3; k += 3) {
      const y = body.vertices[k]
      if (y < lo) lo = y
      if (y > hi) hi = y
    }
    heights.push((hi - lo) / 1000)
  }
  heights.sort((a, b) => a - b)
  return heights.length ? heights[Math.floor(heights.length / 2)] : null
}

// The jump is looked for this close to contact (s).
const JUMP_WINDOW_S = 0.4

/**
 * How high a built body gets off the ground around contact (m): the most its lowest point rises above where it
 * was while standing at the start. Null when the body does not reach contact.
 */
function bodyJump(body: BodyData, contactTime: number | undefined): number | null {
  if (contactTime === undefined) return null
  const { n_vertices: n, n_frames: frames, first_frame: first, step, fps } = body.meta
  const lowest = (f: number) => {
    let lo = Infinity
    for (let k = f * n * 3 + 1; k < (f + 1) * n * 3; k += 3) if (body.vertices[k] < lo) lo = body.vertices[k]
    return lo / 1000
  }
  const standing = Array.from({ length: Math.min(5, frames) }, (_, f) => lowest(f)).sort((a, b) => a - b)
  if (!standing.length) return null
  const floor = standing[Math.floor(standing.length / 2)]
  let best: number | null = null
  for (let f = 0; f < frames; f++) {
    const t = (first + f * step) / fps
    if (Math.abs(t - contactTime) <= JUMP_WINDOW_S) best = Math.max(best ?? 0, lowest(f) - floor)
  }
  return best
}

const cm = (m: number) => `${Math.round(m * 100)} cm`

/**
 * The player's pose in 3D, following the video's current time. MediaPipe's 3D estimate from a single camera:
 * the shape of the pose is plausible, but depth (toward and away from the camera) is the least certain part.
 */
export function Pose3DView({ url, video, phases = NO_PHASES, compare = null, layout = 'side', bodies = NO_BODIES, bodyNote = null }: {
  url: string
  video: RefObject<HTMLVideoElement | null>
  /** The serve's phases: the 3D view shows the serve from its first phase (starting position) to its last (follow-through). */
  phases?: Phase[]
  /** Keep the same object while the comparison is unchanged: a new one rebuilds the scene. */
  compare?: CompareSpec | null
  layout?: CompareLayout
  /** Realistic bodies for your serve and the reference serve, where built; elsewhere the simple figure shows. */
  bodies?: { own: BodySource | null; ref: BodySource | null }
  /** What is happening to the player's realistic body while it is not final: being built or improved. */
  bodyNote?: string | null
}) {
  const mountRef = useRef<HTMLDivElement>(null)
  const viewRef = useRef<(view: View) => void>(() => {})
  const [data, setData] = useState<Pose3D | null>(null)
  const [error, setError] = useState<string | null>(null)
  // Without WebGL there is nothing to draw with: say so rather than let three.js throw and blank the page.
  const [webgl, setWebgl] = useState(supportsWebGL)
  const [outside, setOutside] = useState(false)
  const [refEnded, setRefEnded] = useState(false)
  // The serve's span as a string, so a new but equal list of phases does not rebuild the scene.
  const phaseTimes = phases.map((p) => p.time).join(',')

  const [refState, setRefState] = useState<{ url: string; data?: Pose3D; error?: string } | null>(null)
  const layoutRef = useRef(layout)
  useEffect(() => {
    layoutRef.current = layout
  }, [layout])
  // Show the reference at your height (scaled as a whole, so his angles and proportions stay his own).
  const [sameHeight, setSameHeight] = useState(true)
  const sameHeightRef = useRef(sameHeight)
  useEffect(() => {
    sameHeightRef.current = sameHeight
  }, [sameHeight])
  const [heightRatio, setHeightRatio] = useState<number | null>(null)


  useEffect(() => {
    let cancelled = false
    loadPose3D(url).then((d) => !cancelled && setData(d), (e: Error) => !cancelled && setError(e.message))
    return () => {
      cancelled = true
    }
  }, [url])

  const refUrl = compare?.url
  useEffect(() => {
    if (!refUrl) return
    let cancelled = false
    loadPose3D(refUrl).then(
      (d) => !cancelled && setRefState({ url: refUrl, data: d }),
      (e: Error) => !cancelled && setRefState({ url: refUrl, error: e.message }),
    )
    return () => {
      cancelled = true
    }
  }, [refUrl])
  const [loadedBodies, setLoadedBodies] = useState<{
    key: string; faces: Uint16Array; own: BodyData | null; ref: BodyData | null
  } | null>(null)
  const bodyKey = `${bodies.own?.url ?? ''}|${bodies.ref?.url ?? ''}`
  useEffect(() => {
    if (!bodies.own && !bodies.ref) return
    let cancelled = false
    Promise.all([
      loadFaces(),
      bodies.own ? loadBody(bodies.own) : null,
      bodies.ref ? loadBody(bodies.ref) : null,
    ]).then(([faces, own, ref]) => !cancelled && setLoadedBodies({ key: bodyKey, faces, own, ref }), () => {})
    return () => {
      cancelled = true
    }
  }, [bodies, bodyKey])
  const meshes = bodyKey !== '|' && loadedBodies?.key === bodyKey ? loadedBodies : null

  // How high each body gets off the ground around contact (m), where its realistic body is shown.
  const ownContact = phases.find((p) => p.key === 'contact')?.time
  const refContact = compare?.refPhases.find((p) => p.key === 'contact')?.time
  const jumps = useMemo(() => ({
    own: meshes?.own ? bodyJump(meshes.own, ownContact) : null,
    ref: meshes?.ref ? bodyJump(meshes.ref, refContact) : null,
  }), [meshes, ownContact, refContact])

  const current = compare && refState?.url === compare.url ? refState : null
  const reference = current?.data ?? null
  const refError = current?.error ?? null

  useEffect(() => {
    const mount = mountRef.current
    if (!data || !mount || !webgl) return

    let renderer: THREE.WebGLRenderer
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true })
    } catch (e) {
      console.error('3D view: could not start WebGL', e)
      // WebGL failing here (after the check at mount said it works) is only found out by trying.
      // oxlint-disable-next-line react/set-state-in-effect
      setWebgl(false)
      return
    }
    const scene = new THREE.Scene()
    scene.background = new THREE.Color(BACKGROUND)

    const camera = new THREE.PerspectiveCamera(35, 1, 0.05, 50)
    renderer.setPixelRatio(window.devicePixelRatio)
    mount.appendChild(renderer.domElement)
    const controls = new OrbitControls(camera, renderer.domElement)
    controls.enableDamping = true
    controls.target.set(0, 0, 0)

    // The player is drawn in a second pass over the floor and the reference, so you always show through the
    // reference's glow, even where it stands in front of you.
    const playerScene = new THREE.Scene()
    renderer.autoClear = false
    playerScene.add(new THREE.HemisphereLight(0xffffff, 0x334155, 1.8))
    const key = new THREE.DirectionalLight(0xffffff, 1.5)
    key.position.set(2, 4, 3)
    playerScene.add(key)
    const rim = new THREE.DirectionalLight(0xffffff, 0.8)
    rim.position.set(-3, 2, -3)
    playerScene.add(rim)

    const floorY = -data.floor_y
    // A wide court-blue floor that fades into the dark background in the distance.
    scene.fog = new THREE.Fog(BACKGROUND, 6, 14)
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(40, 40), new THREE.MeshBasicMaterial({ color: FLOOR }))
    floor.rotation.x = -Math.PI / 2
    floor.position.y = floorY
    scene.add(floor)
    const grid = new THREE.GridHelper(12, 24, 0x1e3a78, 0x15306a)
    grid.position.y = floorY + 0.001
    scene.add(grid)

    // You: a see-through blue figure. The reference: a glowing gold outline. Each figure first writes only its
    // depth, then draws its colour, so it shows as one clean shell instead of overlapping see-through parts.
    const playerMaterial = new THREE.MeshStandardMaterial({
      color: PLAYER, roughness: 0.55, emissive: PLAYER, emissiveIntensity: 0.3, transparent: true, opacity: 0.7,
    })
    const refMaterial = glowMaterial(GOLD)
    const depthMaterial = new THREE.MeshBasicMaterial({ colorWrite: false })
    // The reference draws first, so it shows faintly through you where it is behind you.
    const figure = shellFigure(playerScene, playerMaterial, depthMaterial, 1)
    const refFigure = reference && compare ? shellFigure(scene, refMaterial, depthMaterial, 1) : null
    const ownMesh = meshes?.own ? createBodyMesh(playerScene, meshes.own, meshes.faces, playerMaterial, depthMaterial, 3) : null
    const refMesh = meshes?.ref && reference && compare
      ? createBodyMesh(scene, meshes.ref, meshes.faces, refMaterial, depthMaterial, 3)
      : null
    const refMatrix = new THREE.Matrix4()
    const refPoints = (kp: number[][]) => {
      const pts = kp.map(toScene)
      return compare!.mirror ? pts.map((_, j) => pts[mirrorIndex(j)].clone().setX(-pts[mirrorIndex(j)].x)) : pts
    }
    const startOf = (phases: Phase[], d: Pose3D) =>
      nearestFrame(d, phases.find((p) => p.key === 'start')?.frame ?? phases[0]?.frame ?? 0)
    let align: { turn: number; from: THREE.Vector3; to: THREE.Vector3; lift: number } | null = null
    if (reference && compare) {
      const own = data.frames[startOf(compare.ownPhases, data)]
      const ref = reference.frames[startOf(compare.refPhases, reference)]
      if (own && ref) {
        const ownPts = own.map(toScene)
        const refPts = refPoints(ref)
        align = {
          turn: hipYaw(refPts) - hipYaw(ownPts),
          from: hipCentre(refPts),
          to: hipCentre(ownPts),
          lift: reference.floor_y - data.floor_y,
        }
      }
    }
    // Your standing height over his: the reference is scaled by this, about the floor under his hips. Measured
    // on the realistic bodies where both are shown (their size is fitted), else on the tracked joints.
    const bothBodies = meshes?.own && meshes?.ref
    const ownHeight = bothBodies ? bodyHeight(meshes.own!) : compare ? standingHeight(data, compare.ownPhases) : null
    const refHeight = bothBodies ? bodyHeight(meshes.ref!)
      : reference && compare ? standingHeight(reference, compare.refPhases) : null
    const ratio = ownHeight && refHeight ? ownHeight / refHeight : null
    const heightScale = ratio && ratio < MAX_HEIGHT_RATIO && ratio > 1 / MAX_HEIGHT_RATIO ? ratio : 1
    setHeightRatio(heightScale === 1 ? null : heightScale)
    const scaleAbout = new THREE.Matrix4()

    // Line the reference up with you by the motion itself (falling back to the phases where that is not possible).
    const motion = reference && compare
      ? motionAlignment(
        { frames: data.frames, fps: data.fps, phases: compare.ownPhases, hitting: compare.ownHand },
        { frames: reference.frames, fps: reference.fps, phases: compare.refPhases, hitting: compare.refHand },
      )
      : null
    const times = phaseTimes ? phaseTimes.split(',').map(Number) : []
    const serveFrom = times.length ? Math.min(...times) : -Infinity
    const serveTo = times.length ? Math.max(...times) : Infinity
    // Unknown until the first frame is shown: a scene rebuilt (when the bodies arrive, say) sets both from its own
    // first frame rather than keep what the scene before it showed.
    let wasOutside: boolean | null = null
    let wasEnded: boolean | null = null
    // How far the reference's serve goes: its last phase, or further where its body was built further (up to
    // the end of its clip or a camera cut).
    const refEnd = (() => {
      if (!reference || !compare) return null
      const last = compare.refPhases.length ? Math.max(...compare.refPhases.map((p) => p.time)) : null
      const meta = meshes?.ref?.meta
      const bodyEnd = meta ? (meta.first_frame + meta.step * (meta.n_frames - 1)) / reference.fps : null
      if (last === null) return bodyEnd
      return bodyEnd === null ? last : Math.max(last, bodyEnd)
    })()
    // Both serves end together: after the last phase both have, the rest of the reference's clip is played over
    // the rest of yours (a little faster or slower than real time), so he reaches his last pose as you reach yours
    // rather than standing still or being cut off.
    // (The last shared phase before your end: when it is your last phase too, his clip would otherwise stop there.)
    const lastShared = compare
      ? [...compare.ownPhases]
        .sort((a, b) => b.time - a.time)
        .find((p) => p.time < serveTo - 0.5 / data.fps && compare.refPhases.some((q) => q.key === p.key))
      : undefined
    const refLast = lastShared && compare?.refPhases.find((q) => q.key === lastShared.key)?.time
    const toEnd = (t: number, matched: number) => {
      if (!lastShared || refLast === undefined || refEnd === null || !Number.isFinite(serveTo)) return matched
      if (t <= lastShared.time || serveTo <= lastShared.time || refEnd <= refLast) return matched
      return refLast + ((t - lastShared.time) / (serveTo - lastShared.time)) * (refEnd - refLast)
    }

    let shown = -1
    let shownLayout = layoutRef.current
    const pose = (time: number) => {
      // Only the serve itself, from the starting position to the follow-through.
      const out = time < serveFrom - 0.5 / data.fps || time > serveTo + 0.5 / data.fps
      if (out !== wasOutside) {
        wasOutside = out
        setOutside(out)
      }
      if (out) {
        figure.group.visible = false
        ownMesh?.hide()
        if (refFigure) refFigure.group.visible = false
        refMesh?.hide()
        return
      }
      time = Math.max(serveFrom, Math.min(serveTo, time))
      const frame = Math.max(0, Math.min(data.frames.length - 1, time * data.fps))
      const kp = blendFrames(data.frames, frame)
      // The realistic body where one is built for this moment, the simple figure everywhere else.
      const meshShown = !!kp && !!ownMesh?.setFrame(frame)
      figure.group.visible = !!kp && !meshShown
      if (kp) {
        if (!meshShown) figure.update(kp.map(toScene), kp.map((k) => k[3]))
        // Keep the player centred: follow the hips across the court (not up and down, so jumps stay visible).
        const hips = toScene(kp[23]).add(toScene(kp[24])).multiplyScalar(0.5)
        follow.set(hips.x, 0, hips.z)
      }
      if (refFigure && reference && compare && align) {
        const matched = toEnd(time, motion ? motion(time) : alignTime(time, compare.ownPhases, compare.refPhases))
        const refTimes = compare.refPhases.map((p) => p.time)
        const inRefServe = !refTimes.length || matched >= Math.min(...refTimes) - 0.5 / reference.fps
        // A pro clip often ends soon after contact (the camera cuts away), before your serve does: then his last
        // pose is held, dimmed, rather than him vanishing.
        const ended = refEnd !== null && matched > refEnd + 0.5 / reference.fps
        const refTime = refEnd !== null ? Math.min(matched, refEnd) : matched
        const refFrame = Math.max(0, Math.min(reference.frames.length - 1, refTime * reference.fps))
        if (ended !== wasEnded) {
          wasEnded = ended
          setRefEnded(ended)
          refMaterial.uniforms.strength.value = ended ? 0.4 : 1
        }
        const rk = inRefServe ? blendFrames(reference.frames, refFrame) : null
        refFigure.group.visible = !!rk
        refMesh?.hide()
        if (rk) {
          const side = layoutRef.current === 'side' ? 1.1 : 0
          const pts = refPoints(rk).map((p) =>
            p.sub(align!.from).applyAxisAngle(UP, align!.turn).add(align!.to).add(new THREE.Vector3(0, align!.lift, 0)),
          )
          // Keep the reference's hips on yours (or beside them) across the court in every frame, so the
          // comparison is of body positions; a pro clip is often filmed with a moving camera, which would make
          // them drift. Not up and down: each player stands on the floor, so each jump shows at its own height.
          const shift = kp
            ? hipCentre(kp.map(toScene)).sub(hipCentre(pts)).add(new THREE.Vector3(side, 0, 0))
            : new THREE.Vector3()
          shift.y = align.from.y - align.to.y
          pts.forEach((q) => q.add(shift))
          // At your height: scaled about the floor under his hips, so his feet stay on the floor and a jump
          // shows in proportion to his height.
          const s = sameHeightRef.current ? heightScale : 1
          const anchor = hipCentre(pts).setY(floorY)
          if (s !== 1) pts.forEach((q) => q.sub(anchor).multiplyScalar(s).add(anchor))
          scaleAbout
            .makeTranslation(anchor.x, anchor.y, anchor.z)
            .multiply(new THREE.Matrix4().makeScale(s, s, s))
            .multiply(new THREE.Matrix4().makeTranslation(-anchor.x, -anchor.y, -anchor.z))
          // The same placement as one matrix for the body mesh: mirror, then turn about the start position,
          // then move onto the player.
          const offset = align.to.clone().add(new THREE.Vector3(0, align.lift, 0)).add(shift)
          refMatrix
            .makeTranslation(offset.x, offset.y, offset.z)
            .multiply(new THREE.Matrix4().makeRotationY(align.turn))
            .multiply(new THREE.Matrix4().makeTranslation(-align.from.x, -align.from.y, -align.from.z))
            .multiply(new THREE.Matrix4().makeScale(compare.mirror ? -1 : 1, 1, 1))
            .premultiply(scaleAbout)
          const refMeshShown = !!refMesh?.setFrame(refFrame, refMatrix)
          refFigure.group.visible = !refMeshShown
          if (!refMeshShown) refFigure.update(pts, rk.map(() => 1))
          if (side) follow.x += side / 2
        }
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

    // A smooth clock. While a video plays (slowly especially), its currentTime only moves when a new video
    // frame is shown, so between those moments the time is carried forward at the playback rate.
    let clockMedia = -1
    let clockWall = 0
    const smoothTime = () => {
      const v = video.current
      if (!v) return 0
      const now = performance.now()
      if (v.currentTime !== clockMedia) {
        clockMedia = v.currentTime
        clockWall = now
      }
      if (v.paused || v.seeking) return v.currentTime
      const ahead = ((now - clockWall) / 1000) * v.playbackRate
      return clockMedia + Math.min(ahead, 1.5 / data.fps)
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
      const time = smoothTime()
      if (time !== shown || layoutRef.current !== shownLayout) {
        pose(time)
        shown = time
        shownLayout = layoutRef.current
      }
      // Ease the view toward the player so it does not jerk with every step.
      const step = follow.clone().sub(controls.target).multiplyScalar(0.12)
      controls.target.add(step)
      camera.position.add(step)
      controls.update()
      renderer.clear()
      renderer.render(scene, camera)
      renderer.clearDepth()
      renderer.render(playerScene, camera)
      raf = requestAnimationFrame(loop)
    }
    loop()

    return () => {
      cancelAnimationFrame(raf)
      observer.disconnect()
      controls.dispose()
      renderer.dispose()
      figure.dispose()
      refFigure?.dispose()
      ownMesh?.dispose()
      refMesh?.dispose()
      for (const m of [playerMaterial, refMaterial, depthMaterial]) m.dispose()
      mount.removeChild(renderer.domElement)
    }
  }, [data, video, reference, compare, meshes, phaseTimes, webgl])

  if (!webgl) {
    return (
      <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 bg-[#111214] p-6 text-center text-sm text-white/70">
        <p className="font-medium text-white">Your browser can't show 3D right now</p>
        <p className="max-w-sm">
          WebGL, which draws the 3D view, is turned off or unavailable. Quit your browser completely and reopen
          it; if that doesn't help, check that hardware (graphics) acceleration is on in its settings.
        </p>
      </div>
    )
  }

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
          <div className="absolute bottom-7 right-3 flex gap-1 rounded-md bg-black/50 p-1 backdrop-blur">
            {compare && reference && heightRatio && (
              <button
                onClick={() => setSameHeight((v) => !v)}
                title={`Scale ${compare.name} to your standing height (×${heightRatio.toFixed(2)}). His angles stay the same; his jump shows in proportion to his height.`}
                className={`mr-1 rounded px-2 py-0.5 text-xs ${sameHeight ? 'bg-white/90 text-neutral-900' : 'text-white/80 hover:bg-white/15 hover:text-white'}`}
              >
                Same height
              </button>
            )}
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
          {compare && (
            <div className="pointer-events-none absolute left-3 top-11 space-y-1 rounded-md bg-black/50 px-2.5 py-1.5 text-xs text-white backdrop-blur">
              <div className="flex items-center gap-2">
                <span className="size-2.5 rounded-full" style={{ background: PLAYER }} />You
                {jumps.own !== null && <span className="text-white/60">· {cm(jumps.own)} off the ground</span>}
              </div>
              <div className="flex items-center gap-2">
                <span className="size-2.5 rounded-full" style={{ background: GOLD, boxShadow: `0 0 6px ${GOLD}` }} />
                {reference ? compare.name : refError ?? 'Loading…'}
                {reference && refEnded && <span className="text-white/50">(clip ended: last pose held)</span>}
                {compare.mirror && <span className="text-white/60">(mirrored)</span>}
                {reference && heightRatio && sameHeight && <span className="text-white/60">(at your height)</span>}
                {reference && jumps.ref !== null && (
                  <span className="text-white/60">· {cm(jumps.ref * (sameHeight && heightRatio ? heightRatio : 1))} off the ground</span>
                )}
              </div>
            </div>
          )}
          {outside && phases.length > 0 && (
            <div className="pointer-events-none absolute inset-0 flex items-center justify-center p-6">
              <p className="max-w-xs rounded-lg bg-black/60 px-4 py-3 text-center text-sm text-white/80 backdrop-blur">
                The 3D view covers the serve itself, from the starting position to the follow-through. Move into the serve to see it.
              </p>
            </div>
          )}
          {bodyNote && (
            <p className="pointer-events-none absolute bottom-8 left-3 flex items-center gap-2 rounded-full bg-black/50 px-3 py-1 text-[11px] text-white/80 backdrop-blur">
              <span className="size-1.5 animate-pulse rounded-full bg-accent" />
              {bodyNote}
            </p>
          )}
          <p className="pointer-events-none absolute bottom-2 left-3 right-3 text-[11px] text-muted">
            Drag to rotate, scroll to zoom. 3D estimated from one camera: depth is approximate.
          </p>
        </>
      )}
    </div>
  )
}

/** Whether this browser can draw with WebGL (it can be off, or switched off by the browser after a GPU crash). */
function supportsWebGL(): boolean {
  try {
    const canvas = document.createElement('canvas')
    const gl = canvas.getContext('webgl2') ?? canvas.getContext('webgl')
    gl?.getExtension('WEBGL_lose_context')?.loseContext()
    return gl !== null
  } catch {
    return false
  }
}
