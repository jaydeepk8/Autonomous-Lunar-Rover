import * as THREE from 'three'
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js'
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js'
import { partFragment, partVertex } from './shaders.js'

export const WHEEL = 0.25       // m
export const CAMERA = 1.52      // m
const TRACK = 0.76              // m, middle of the wheel from the middle of the rover
const BASE = 0.68               // m, axle from the middle
const WIDE = 0.26               // m

const PAINT = {
  body: { paint: [0.62, 0.61, 0.59], metal: 0, gloss: 0.35, dusty: true },
  white: { paint: [0.80, 0.80, 0.78], metal: 0, gloss: 0.25 },
  dark: { paint: [0.045, 0.046, 0.05], metal: 0.2, gloss: 0.5 },
  metal: { paint: [0.60, 0.60, 0.61], metal: 1, gloss: 0.62, dusty: true },
  foil: { paint: [1.0, 0.70, 0.29], metal: 1, gloss: 0.72, foil: true },
  cells: { paint: [0.012, 0.022, 0.075], metal: 0.1, gloss: 0.86, cells: '9.0, 6.0' },
  glass: { paint: [0.01, 0.012, 0.02], metal: 0.3, gloss: 0.96 },
  lamp: { paint: [0.9, 0.96, 1.0], metal: 0, gloss: 0.6 },
}

const put = (g, x, y, z, rx = 0, ry = 0, rz = 0) => {
  const n = g.index ? g.toNonIndexed() : g
  return n.applyMatrix4(new THREE.Matrix4().compose(new THREE.Vector3(x, y, z), new THREE.Quaternion().setFromEuler(new THREE.Euler(rx, ry, rz)), new THREE.Vector3(1, 1, 1)))
}
const box = (w, h, d, r = 0.012) => new RoundedBoxGeometry(w, h, d, 2, Math.min(r, w / 2.1, h / 2.1, d / 2.1))
const rod = (r, l, n = 14, r2 = r) => new THREE.CylinderGeometry(r2, r, l, n)

function body() {
  const p = { body: [], white: [], dark: [], metal: [], foil: [], cells: [], glass: [], lamp: [] }

  p.foil.push(put(box(1.06, 0.40, 1.22, 0.05), 0, 0.68, 0))
  p.body.push(put(box(1.12, 0.05, 1.28, 0.02), 0, 0.90, 0), put(box(1.10, 0.04, 1.26, 0.015), 0, 0.475, 0))
  for (const x of [-0.545, 0.545]) for (const z of [-0.615, 0.615]) p.body.push(put(box(0.05, 0.44, 0.05), x, 0.69, z))
  p.white.push(put(box(0.92, 0.035, 0.66, 0.01), 0, 0.94, -0.20))
  for (let i = 0; i < 9; i++) p.white.push(put(box(0.90, 0.02, 0.012, 0.003), 0, 0.965, -0.48 + i * 0.07))

  const panel = (w, h, x, y, z, ry, tilt) => {
    const at = new THREE.Matrix4().compose(new THREE.Vector3(x, y, z), new THREE.Quaternion().setFromEuler(new THREE.Euler(tilt, ry, 0, 'YXZ')), new THREE.Vector3(1, 1, 1))
    const go = (g) => (g.index ? g.toNonIndexed() : g).applyMatrix4(at)
    p.cells.push(go(new THREE.PlaneGeometry(w, h).translate(0, 0, 0.018)))
    p.body.push(go(box(w + 0.03, h + 0.03, 0.022, 0.006)))
    p.metal.push(go(box(0.03, h * 0.9, 0.03, 0.004).translate(-w * 0.3, 0, -0.025)), go(box(0.03, h * 0.9, 0.03, 0.004).translate(w * 0.3, 0, -0.025)))
  }
  panel(1.16, 0.62, 0.64, 0.95, -0.02, Math.PI / 2, -0.16)
  panel(1.16, 0.62, -0.64, 0.95, -0.02, -Math.PI / 2, -0.16)
  panel(1.0, 0.62, 0, 0.95, -0.73, Math.PI, -0.16)

  const m = 0.40
  p.body.push(put(box(0.17, 0.07, 0.17, 0.02), 0, 0.95, m))
  p.metal.push(put(rod(0.032, 0.44), 0, 1.17, m), put(rod(0.05, 0.07), 0, 1.40, m))
  p.white.push(put(box(0.56, 0.11, 0.13, 0.025), 0, CAMERA, m + 0.02))
  p.foil.push(put(box(0.20, 0.10, 0.10, 0.02), 0, CAMERA - 0.005, m - 0.08))
  for (const x of [-0.2, 0.2]) {
    p.dark.push(put(rod(0.043, 0.07, 24), x, CAMERA, m + 0.11, Math.PI / 2))
    p.metal.push(put(new THREE.TorusGeometry(0.042, 0.006, 8, 28), x, CAMERA, m + 0.146))
    p.glass.push(put(new THREE.SphereGeometry(0.034, 20, 10, 0, 6.2832, 0, 1.1), x, CAMERA, m + 0.128, Math.PI / 2))
  }
  p.metal.push(put(box(0.64, 0.02, 0.03, 0.005), 0, CAMERA - 0.095, m + 0.05))
  for (const x of [-0.27, 0.27]) {
    p.dark.push(put(rod(0.036, 0.06, 20, 0.046), x, CAMERA - 0.12, m + 0.09, Math.PI / 2))
    p.lamp.push(put(new THREE.CircleGeometry(0.037, 24), x, CAMERA - 0.12, m + 0.1215))
  }

  p.dark.push(put(box(0.34, 0.17, 0.10, 0.02), 0.22, 0.70, 0.655))
  p.white.push(put(box(0.24, 0.24, 0.12, 0.02), -0.28, 0.70, 0.66))
  p.glass.push(put(rod(0.04, 0.02, 20), -0.28, 0.73, 0.725, Math.PI / 2))
  for (const x of [-0.46, 0.46]) p.dark.push(put(rod(0.024, 0.06, 14), x, 0.83, 0.66, Math.PI / 2))
  for (const x of [-0.46, 0.46]) p.glass.push(put(rod(0.019, 0.012, 14), x, 0.83, 0.688, Math.PI / 2))

  const d = [-0.36, 1.30, -0.38]
  p.metal.push(put(rod(0.018, 0.36), d[0], 1.11, d[2]), put(box(0.07, 0.07, 0.07, 0.01), d[0], 1.29, d[2]))
  const curve = Array.from({ length: 12 }, (_, i) => new THREE.Vector2(0.004 + 0.017 * i, 0.0021 * i * i * 0.38))
  p.white.push(put(new THREE.LatheGeometry(curve, 40), d[0], d[1] + 0.05, d[2], 0.95, 0.3))
  const inner = new THREE.LatheGeometry(curve.map((v) => new THREE.Vector2(v.x, v.y + 0.004)).reverse(), 40)
  p.white.push(put(inner, d[0], d[1] + 0.05, d[2], 0.95, 0.3))
  p.metal.push(put(rod(0.007, 0.13, 8), d[0] + 0.016, d[1] + 0.088, d[2] + 0.052, 0.95, 0.3))
  p.metal.push(put(rod(0.006, 0.55, 8, 0.003), 0.42, 1.22, -0.48))
  p.dark.push(put(rod(0.014, 0.05, 8), 0.42, 0.97, -0.48))
  return p
}

function wheel() {
  const p = { metal: [], dark: [] }
  const side = (g) => g.rotateZ(Math.PI / 2)
  p.metal.push(side(new THREE.CylinderGeometry(WHEEL - 0.018, WHEEL - 0.018, WIDE, 64, 1, true)).toNonIndexed())
  p.dark.push(side(new THREE.CylinderGeometry(WHEEL - 0.026, WHEEL - 0.026, WIDE, 64, 1, true).scale(-1, 1, 1)).toNonIndexed())
  for (const x of [-WIDE / 2, WIDE / 2]) p.metal.push(put(new THREE.TorusGeometry(WHEEL - 0.020, 0.008, 8, 64), x, 0, 0, 0, Math.PI / 2))
  for (let i = 0; i < 30; i++) {
    const a = (i / 30) * Math.PI * 2
    p.metal.push(put(box(WIDE, 0.022, 0.007, 0.002), 0, Math.cos(a) * (WHEEL - 0.010), Math.sin(a) * (WHEEL - 0.010), a))
  }
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * Math.PI * 2
    p.metal.push(put(box(0.05, WHEEL - 0.07, 0.014, 0.004), 0.03, Math.cos(a) * (WHEEL * 0.52), Math.sin(a) * (WHEEL * 0.52), a))
  }
  p.metal.push(side(rod(0.062, 0.13, 28)).toNonIndexed())
  p.dark.push(side(rod(0.046, 0.15, 24)).toNonIndexed())
  return p
}

const clean = (list) => mergeGeometries(list.map((g) => {
  const n = g.index ? g.toNonIndexed() : g
  for (const name of Object.keys(n.attributes)) if (!['position', 'normal', 'uv'].includes(name)) n.deleteAttribute(name)
  n.groups = []
  return n
}))

export class Rover {
  constructor(ground) {
    this.ground = ground
    this.materials = {}
    for (const [name, c] of Object.entries(PAINT)) {
      const defines = {}
      if (c.foil) defines.FOIL = ''
      if (c.cells) defines.CELLS = c.cells
      if (c.dusty) defines.DUSTY = ''
      this.materials[name] = ground.dress(partVertex, partFragment, {
        paint: { value: new THREE.Color(...c.paint) }, metal: { value: c.metal }, gloss: { value: c.gloss }, glow: { value: 0 },
      }, defines, name === 'cells' ? { side: THREE.DoubleSide } : {})
    }
    this.group = new THREE.Group()
    this.hull = new THREE.Group()
    this.group.add(this.hull)
    for (const [name, list] of Object.entries(body())) this.hull.add(new THREE.Mesh(clean(list), this.materials[name]))

    const parts = Object.entries(wheel()).map(([name, list]) => [clean(list), this.materials[name]])
    const arm = clean([box(0.05, 0.07, 1, 0.012)])
    const hub = clean([rod(0.034, 0.2, 18)])
    this.wheels = []
    for (const z of [BASE, -BASE]) {
      for (const x of [TRACK, -TRACK]) {
        const turn = new THREE.Group()
        parts.forEach(([g, m]) => turn.add(new THREE.Mesh(g, m)))
        if (x < 0) turn.scale.x = -1
        const link = [0, 1].map(() => new THREE.Mesh(arm, this.materials.metal))
        const post = new THREE.Mesh(hub, this.materials.dark)
        this.group.add(turn, ...link, post)
        this.wheels.push({ x, z, turn, link, post })
      }
    }
    this.group.traverse((o) => { o.frustumCulled = false })
    this.up = new THREE.Vector3(0, 1, 0)
    this.spot = new THREE.Vector3()
    this.look = new THREE.Vector3()
    this.y = null
  }

  pose(x, z, heading, rolled, dt) {
    const { ground, group } = this
    const s = Math.sin(heading)
    const c = Math.cos(heading)
    const R = ground.site.moon_radius
    const fall = (x * x + z * z) / (2 * R)
    const h = this.wheels.map((w) => {
      const wx = x + c * w.x + s * w.z
      const wz = z - s * w.x + c * w.z
      let top = -Infinity
      for (const k of [-0.12, 0, 0.12]) top = Math.max(top, ground.height(wx + s * k, wz + c * k) - Math.abs(k) * 0.25)
      return top - fall
    })
    const [fr, fl, br, bl] = h
    const front = (fr + fl) / 2
    const rear = (br + bl) / 2
    const pitch = Math.atan2(front - rear, 2 * BASE)
    const roll = Math.atan2((fr + br - fl - bl) / 2, 2 * TRACK)
    const y = (fr + fl + br + bl) / 4
    const k = this.y === null || Math.abs(y - this.y) > 1 || !dt ? 1 : 1 - Math.exp(-dt * 14)
    this.y = this.y === null ? y : this.y + (y - this.y) * k
    this.pitch = (this.pitch ?? pitch) + (pitch - (this.pitch ?? pitch)) * k
    this.roll = (this.roll ?? roll) + (roll - (this.roll ?? roll)) * k
    group.position.set(x, this.y, z)
    group.rotation.set(-this.pitch, heading, this.roll, 'YXZ')
    group.updateMatrixWorld(true)

    const inv = group.matrixWorld.clone().invert()
    const v = new THREE.Vector3()
    this.wheels.forEach((w, i) => {
      v.set(x + c * w.x + s * w.z, h[i], z - s * w.x + c * w.z).applyMatrix4(inv)
      const up = THREE.MathUtils.clamp(v.y, -0.2, 0.2) + WHEEL - 0.012
      w.turn.position.set(w.x, up, w.z)
      w.turn.rotation.x = rolled / WHEEL
      const side = Math.sign(w.x)
      const inX = w.x - side * (WIDE / 2 + 0.055)
      w.post.position.set(inX + side * 0.02, up, w.z)
      w.post.rotation.z = Math.PI / 2
      w.link.forEach((l, j) => {
        const from = new THREE.Vector3(side * 0.50, 0.54 + j * 0.13, w.z * 0.42)
        const to = new THREE.Vector3(inX, up + j * 0.07, w.z)
        l.position.copy(from).add(to).multiplyScalar(0.5)
        l.scale.z = from.distanceTo(to)
        l.lookAt(this.group.localToWorld(to.clone()))
      })
    })
    this.up.set(0, 1, 0).applyQuaternion(group.quaternion)
    this.look.set(0, -0.10, 1).normalize().applyQuaternion(group.quaternion)
    this.spot.set(0, CAMERA - 0.12, 0.56).applyMatrix4(group.matrixWorld)
    this.eye = this.eye ?? new THREE.Vector3()
    this.eye.set(0, CAMERA + 0.02, 0.62).applyMatrix4(group.matrixWorld)
  }

  lamps(on) {
    this.materials.lamp.uniforms.glow.value = on * 14
    const { lampAt, lampWay, lampOn } = this.ground.shared
    lampAt.value.copy(this.spot)
    lampWay.value.copy(this.look)
    lampOn.value = on
  }

  dispose() {
    this.group.traverse((o) => o.geometry?.dispose())
    this.ground.forget(Object.values(this.materials))
  }
}
