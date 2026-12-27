import * as THREE from 'three'
import type { BodyMeta } from './api'

/** A realistic body (SMPL mesh) built for one serve: vertex positions for every stored frame. */
export type BodyData = { meta: BodyMeta; vertices: Int16Array }
export type BodySource = { url: string; meta: BodyMeta }

let facesPromise: Promise<Uint16Array> | null = null

/** The mesh triangles (the same for every body), fetched once. */
export function loadFaces(): Promise<Uint16Array> {
  facesPromise ??= fetch('/api/body/faces').then(async (r) => {
    if (!r.ok) throw new Error('The body model is not installed.')
    return new Uint16Array(await r.arrayBuffer())
  })
  facesPromise.catch(() => (facesPromise = null))
  return facesPromise
}

export async function loadBody(source: BodySource): Promise<BodyData> {
  const r = await fetch(source.url)
  if (!r.ok) throw new Error('Could not load the 3D body.')
  return { meta: source.meta, vertices: new Int16Array(await r.arrayBuffer()) }
}

/**
 * A body mesh drawn like the simple figures: a depth-only pass, then its colour (render orders `order` and
 * `order + 1`). Its placement (including a mirror) is set with `matrix`.
 */
export function createBodyMesh(scene: THREE.Scene, body: BodyData, faces: Uint16Array,
  colour: THREE.Material, depth: THREE.Material, order: number) {
  const { n_vertices: n, n_frames: frames, first_frame: first, step } = body.meta
  const geometry = new THREE.BufferGeometry()
  const positions = new Float32Array(n * 3)
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3))
  geometry.setIndex(new THREE.BufferAttribute(faces, 1))
  const meshes = [depth, colour].map((material, i) => {
    const m = new THREE.Mesh(geometry, material)
    m.renderOrder = order + i
    m.matrixAutoUpdate = false
    m.frustumCulled = false
    scene.add(m)
    return m
  })

  return {
    /** Show pose-data frame `frame` (fractional frames blend the two nearest); false if outside the body's range. */
    setFrame(frame: number, matrix?: THREE.Matrix4): boolean {
      const f = (frame - first) / step
      const visible = f >= 0 && f <= frames - 1
      meshes.forEach((m) => (m.visible = visible))
      if (!visible) return false
      const i0 = Math.floor(f)
      const i1 = Math.min(frames - 1, i0 + 1)
      const t = f - i0
      const a = i0 * n * 3
      const b = i1 * n * 3
      const v = body.vertices
      for (let k = 0; k < n * 3; k++) positions[k] = (v[a + k] * (1 - t) + v[b + k] * t) / 1000
      geometry.attributes.position.needsUpdate = true
      geometry.computeVertexNormals()
      for (const m of meshes) {
        if (matrix) m.matrix.copy(matrix)
        else m.matrix.identity()
        m.matrixWorldNeedsUpdate = true
      }
      return true
    },
    hide() {
      meshes.forEach((m) => (m.visible = false))
    },
    dispose() {
      meshes.forEach((m) => scene.remove(m))
      geometry.dispose()
    },
  }
}
