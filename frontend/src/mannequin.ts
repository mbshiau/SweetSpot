import * as THREE from 'three'

/**
 * A smooth, generic human figure posed from 3D joints (MediaPipe's 33 landmarks, already in scene coordinates).
 *
 * Built from simple shapes so it needs no model file: tapered limbs whose ends match the joint spheres (so the
 * joints blend instead of showing seams), a lathed torso that is wider at the chest and hips than at the waist,
 * and ellipsoids for the head, hands and feet. The proportions are the same for everyone; only the pose and the
 * limb lengths come from the video.
 */

// [from, to, radius at `from`, radius at `to`] in metres.
const SEGMENTS: [number, number, number, number][] = [
  [11, 13, 0.056, 0.043], [13, 15, 0.042, 0.03], // left arm
  [12, 14, 0.056, 0.043], [14, 16, 0.042, 0.03], // right arm
  [23, 25, 0.092, 0.06], [25, 27, 0.058, 0.036], // left leg
  [24, 26, 0.092, 0.06], [26, 28, 0.058, 0.036], // right leg
]

// Torso outline from below the hips (0) to the base of the neck (1), as a fraction of its half-width.
const TORSO_PROFILE: [number, number][] = [
  [0.0, 0.45], [0.04, 0.7], [0.12, 0.82], [0.22, 0.84], [0.36, 0.76], [0.5, 0.74], [0.64, 0.82],
  [0.76, 0.9], [0.84, 0.9], [0.9, 0.8], [0.95, 0.6], [0.985, 0.38], [1.0, 0.2],
]
// The torso shape reaches this far below the hip joints and above the shoulder joints, in torso lengths.
const BELOW_HIPS = 0.2
const ABOVE_SHOULDERS = 0.1

const UP = new THREE.Vector3(0, 1, 0)

export type Mannequin = {
  group: THREE.Group
  /** Pose the figure; `points[j]` is landmark j in scene coordinates, `visibility[j]` its 0-1 visibility. */
  update: (points: THREE.Vector3[], visibility: number[]) => void
  dispose: () => void
}

export function createMannequin({ body, accent, unsure, accentJoints = [] }: {
  body: THREE.Material
  accent: THREE.Material
  unsure: THREE.Material
  /** Landmarks to draw in the accent material (the hitting arm). */
  accentJoints?: number[]
}): Mannequin {
  const group = new THREE.Group()
  const geometries: THREE.BufferGeometry[] = []
  const keep = <G extends THREE.BufferGeometry>(g: G) => (geometries.push(g), g)
  const sphere = keep(new THREE.SphereGeometry(1, 32, 20))
  const isAccent = (a: number, b: number) => accentJoints.includes(a) && accentJoints.includes(b)

  const mesh = (geometry: THREE.BufferGeometry, material: THREE.Material) => {
    const m = new THREE.Mesh(geometry, material)
    group.add(m)
    return m
  }

  // Each limb segment: an open tapered tube of unit length, plus a sphere at its far joint.
  const limbs = SEGMENTS.map(([a, b, ra, rb]) => {
    const material = isAccent(a, b) ? accent : body
    // CylinderGeometry's radiusTop is at +y, which is oriented toward `b`.
    const tube = mesh(keep(new THREE.CylinderGeometry(rb, ra, 1, 28, 1, true)), material)
    const joint = mesh(sphere, material)
    joint.scale.setScalar(rb)
    return { a, b, tube, joint, material }
  })
  const shoulderBalls = [11, 12].map((j) => {
    const m = mesh(sphere, accentJoints.includes(j) ? accent : body)
    m.scale.setScalar(0.06)
    return m
  })

  const torso = mesh(
    keep(new THREE.LatheGeometry(TORSO_PROFILE.map(([y, r]) => new THREE.Vector2(r, y)), 40)),
    body,
  )
  const neck = mesh(keep(new THREE.CylinderGeometry(0.048, 0.056, 1, 24, 1, true)), body)
  const head = mesh(sphere, body)
  const hands = [15, 16].map((j) => mesh(sphere, accentJoints.includes(j) ? accent : body))
  const feet = [27, 28].map(() => mesh(sphere, body))

  const place = (m: THREE.Object3D, from: THREE.Vector3, to: THREE.Vector3) => {
    const dir = to.clone().sub(from)
    m.position.copy(from).add(to).multiplyScalar(0.5)
    m.quaternion.setFromUnitVectors(UP, dir.clone().normalize())
    return dir.length()
  }
  const basis = new THREE.Matrix4()

  const update = (p: THREE.Vector3[], visibility: number[]) => {
    for (const { a, b, tube, joint, material } of limbs) {
      tube.scale.set(1, place(tube, p[a], p[b]), 1)
      joint.position.copy(p[b])
      const sure = Math.min(visibility[a], visibility[b]) >= 0.3
      tube.material = sure ? material : unsure
    }
    shoulderBalls.forEach((m, i) => m.position.copy(p[11 + i]))

    // Torso frame: y from the hips to the shoulders, x across the body, z front to back.
    const shoulders = p[11].clone().add(p[12]).multiplyScalar(0.5)
    const hips = p[23].clone().add(p[24]).multiplyScalar(0.5)
    const y = shoulders.clone().sub(hips)
    const length = y.length()
    y.normalize()
    const x = p[12].clone().sub(p[11]).add(p[24].clone().sub(p[23]))
    x.sub(y.clone().multiplyScalar(x.dot(y))).normalize()
    const z = new THREE.Vector3().crossVectors(x, y)
    basis.makeBasis(x, y, z)
    // Wide enough to cover the shoulder joints and the tops of the thighs.
    const halfWidth = Math.max(p[11].distanceTo(p[12]) / 2 + 0.035, (p[23].distanceTo(p[24]) / 2 + 0.085) / 0.84)
    torso.quaternion.setFromRotationMatrix(basis)
    torso.position.copy(hips).addScaledVector(y, -BELOW_HIPS * length)
    torso.scale.set(halfWidth, length * (1 + BELOW_HIPS + ABOVE_SHOULDERS), 0.135)

    // Head: centred between the ears, tilted with the line from the shoulders to the ears.
    const ears = p[7].clone().add(p[8]).multiplyScalar(0.5)
    const headUp = ears.clone().sub(shoulders).normalize()
    const centre = ears.clone().addScaledVector(headUp, 0.035)
    head.position.copy(centre)
    head.quaternion.setFromUnitVectors(UP, headUp)
    head.scale.set(0.085, 0.112, 0.098)
    const neckBase = shoulders.clone().addScaledVector(y, 0.02)
    const neckTop = centre.clone().addScaledVector(headUp, -0.07)
    neck.scale.set(1, place(neck, neckBase, neckTop), 1)

    // Hands: flattened ellipsoids from the wrist toward the knuckles (index landmark).
    hands.forEach((m, i) => {
      const wrist = p[15 + i]
      const knuckles = p[19 + i]
      const reach = place(m, wrist, wrist.clone().add(knuckles.clone().sub(wrist).multiplyScalar(1.6)))
      m.scale.set(0.038, Math.max(0.06, reach / 2), 0.018)
    })
    // Feet: elongated ellipsoids from the heel to the toes.
    feet.forEach((m, i) => {
      const heel = p[29 + i]
      const toes = p[31 + i]
      const length = place(m, heel, toes)
      m.position.y += 0.015
      m.scale.set(0.042, Math.max(0.08, length / 2 + 0.02), 0.035)
    })
  }

  return {
    group,
    update,
    dispose: () => geometries.forEach((g) => g.dispose()),
  }
}
