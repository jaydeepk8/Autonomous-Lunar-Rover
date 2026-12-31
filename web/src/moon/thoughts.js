import * as THREE from 'three'
import { lineFragment, lineVertex, ringFragment, ringVertex } from './shaders.js'

const HIT = 7
const CAUTION = 3
const RINGS = 900
const NEAR = 30         // m
const WIDE = 0.16       // m
const FADE = 0.5        // s
const BIG = 4         // m, a new path further away than this is shown as a change

export class Thoughts {
  constructor(ground, pack, rocks) {
    this.ground = ground
    this.rocks = rocks
    this.marks = pack.arrays.marks.data
    this.count = pack.arrays.marks.shape[0]
    this.real = pack.real_rocks
    this.rock = pack.arrays.rocks.data
    this.tags = new Uint8Array(pack.arrays.rocks.shape[0])
    this.born = new Float32Array(this.tags.length).fill(-10)
    this.clock = 0
    this.next = 0
    this.plans = pack.arrays.plans.data
    this.planCount = pack.arrays.plans.shape[0]
    this.points = pack.arrays.plan_points.data
    this.squares = pack.arrays.squares.data
    this.squareCount = pack.arrays.squares.shape[0]
    this.plan = -1
    this.squareNext = 0
    this.group = new THREE.Group()
    this.makeRings()
    this.now = this.makeLine()
    this.old = this.makeLine()
    this.old.age = FADE
    this.last = new THREE.Vector3(Infinity, 0, 0)
    this.steep = this.marksTexture().slice()
  }

  marksTexture() {
    return this.ground.shared.marks.value.image.data
  }

  find(list, n, step, hour) {
    let a = -1
    let b = n
    while (b - a > 1) {
      const m = (a + b) >> 1
      if (list[m * step] <= hour) a = m
      else b = m
    }
    return a
  }

  makeRings() {
    const g = new THREE.InstancedBufferGeometry()
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-1, 0, -1, 1, 0, -1, -1, 0, 1, 1, 0, 1]), 3))
    g.setIndex([0, 2, 1, 1, 2, 3])
    for (const [name, w] of [['at', 3], ['lean', 2], ['kind', 3]]) {
      g.setAttribute(name, new THREE.InstancedBufferAttribute(new Float32Array(RINGS * w), w).setUsage(THREE.DynamicDrawUsage))
    }
    g.instanceCount = 0
    this.ringMaterial = new THREE.ShaderMaterial({
      vertexShader: ringVertex, fragmentShader: ringFragment, uniforms: { moonRadius: this.ground.shared.moonRadius, rover: this.ground.shared.rover, roverWay: this.ground.shared.roverWay, clock: { value: 0 } },
      transparent: true, depthWrite: false, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -3, polygonOffsetUnits: -8,
    })
    this.rings = new THREE.Mesh(g, this.ringMaterial)
    this.rings.frustumCulled = false
    this.rings.renderOrder = 2
    this.group.add(this.rings)
  }

  makeLine() {
    const material = new THREE.ShaderMaterial({
      vertexShader: lineVertex, fragmentShader: lineFragment, transparent: true, depthWrite: false, side: THREE.DoubleSide,
      uniforms: { moonRadius: this.ground.shared.moonRadius, from: { value: 0 }, power: { value: 1 } },
      polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -10,
    })
    const mesh = new THREE.Mesh(new THREE.BufferGeometry(), material)
    mesh.frustumCulled = false
    mesh.visible = false
    mesh.renderOrder = 3
    this.group.add(mesh)
    return { mesh, material, xy: [], metres: [], age: 0 }
  }

  drawLine(line, i) {
    const from = this.plans[3 * i + 1]
    const n = this.plans[3 * i + 2]
    const raw = []
    for (let k = 0; k < n; k++) raw.push([this.points[2 * (from + k)], -this.points[2 * (from + k) + 1]])
    const xy = raw.map((p, k) => {
      const a = raw[Math.max(k - 1, 0)]
      const b = raw[Math.min(k + 1, n - 1)]
      return [(a[0] + 2 * p[0] + b[0]) / 4, (a[1] + 2 * p[1] + b[1]) / 4]
    })
    const fine = []
    for (let k = 0; k < xy.length - 1; k++) {
      const parts = Math.max(Math.ceil(Math.hypot(xy[k + 1][0] - xy[k][0], xy[k + 1][1] - xy[k][1]) / 0.5), 1)
      for (let j = 0; j < parts; j++) fine.push([xy[k][0] + ((xy[k + 1][0] - xy[k][0]) * j) / parts, xy[k][1] + ((xy[k + 1][1] - xy[k][1]) * j) / parts])
    }
    if (xy.length) fine.push(xy.at(-1))
    line.xy = fine
    line.metres = [0]
    for (let k = 1; k < fine.length; k++) line.metres.push(line.metres[k - 1] + Math.hypot(fine[k][0] - fine[k - 1][0], fine[k][1] - fine[k - 1][1]))
    line.mesh.visible = fine.length > 1
    if (fine.length < 2) return
    const position = new Float32Array(6 * fine.length)
    const along = new Float32Array(2 * fine.length)
    const side = new Float32Array(2 * fine.length)
    const index = []
    fine.forEach(([x, z], k) => {
      const a = fine[Math.max(k - 1, 0)]
      const b = fine[Math.min(k + 1, fine.length - 1)]
      const d = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1
      const nx = -(b[1] - a[1]) / d
      const nz = (b[0] - a[0]) / d
      for (const s of [-1, 1]) {
        const v = 2 * k + (s > 0 ? 1 : 0)
        const px = x + nx * s * WIDE
        const pz = z + nz * s * WIDE
        position.set([px, this.ground.height(px, pz) + 0.03, pz], 3 * v)
        along[v] = line.metres[k]
        side[v] = s
      }
      if (k) index.push(2 * k - 2, 2 * k - 1, 2 * k, 2 * k, 2 * k - 1, 2 * k + 1)
    })
    const g = new THREE.BufferGeometry()
    g.setAttribute('position', new THREE.BufferAttribute(position, 3))
    g.setAttribute('along', new THREE.BufferAttribute(along, 1))
    g.setAttribute('side', new THREE.BufferAttribute(side, 1))
    g.setIndex(index)
    line.mesh.geometry.dispose()
    line.mesh.geometry = g
  }

  moved(a, b, v) {
    const read = (i) => {
      const out = []
      for (let k = this.plans[3 * i + 1]; k < this.plans[3 * i + 1] + this.plans[3 * i + 2]; k++) out.push([this.points[2 * k], -this.points[2 * k + 1]])
      return out
    }
    const old = read(a)
    let most = 0
    for (const [x, z] of read(b)) {
      if (Math.hypot(x - v.x, z - v.z) > 25) continue
      most = Math.max(most, Math.min(...old.map((p) => Math.hypot(p[0] - x, p[1] - z))))
    }
    return most
  }

  passed(line, x, z) {
    let best = Infinity
    let at = 0
    line.xy.forEach((p, k) => {
      const d = Math.hypot(p[0] - x, p[1] - z)
      if (d < best) {
        best = d
        at = line.metres[k]
      }
    })
    return at
  }

  move(v, dt) {
    this.clock += dt || 0
    this.ringMaterial.uniforms.clock.value = this.clock
    this.ground.shared.roverWay.value.set(Math.sin(v.way), Math.cos(v.way))
    const last = this.find(this.marks, this.count, 3, v.hour + 1e-6) + 1
    if (last < this.next) {
      this.tags.fill(0)
      this.next = 0
    }
    if (last !== this.next) {
      const fresh = dt && last - this.next < 400
      for (; this.next < last; this.next++) {
        const i = this.marks[3 * this.next + 1]
        const tag = this.marks[3 * this.next + 2]
        if (tag !== this.tags[i]) this.born[i] = fresh ? this.clock : -10
        this.tags[i] = tag
      }
      this.rocks.tag(this.tags)
      this.last.set(Infinity, 0, 0)
    }

    const plan = this.find(this.plans, this.planCount, 3, v.hour + 1e-6)
    if (plan !== this.plan) {
      const jump = plan < this.plan || plan > this.plan + 3 || !dt
      if (!jump && this.plan >= 0 && this.moved(this.plan, plan, v) > BIG) {
        this.drawLine(this.old, this.plan)
        this.old.age = 0
        this.old.material.uniforms.from.value = this.passed(this.old, v.x, v.z) + 1.3
      } else if (jump) this.old.age = FADE
      this.plan = plan
      if (plan >= 0) this.drawLine(this.now, plan)
      else this.now.mesh.visible = false
    }
    this.now.material.uniforms.from.value = this.passed(this.now, v.x, v.z) + 1.3
    this.old.age = Math.min(this.old.age + (dt || 0), FADE)
    this.old.material.uniforms.power.value = 1 - this.old.age / FADE
    this.old.mesh.visible = this.old.age < FADE

    const square = this.find(this.squares, this.squareCount, 3, v.hour + 1e-6) + 1
    if (square !== this.squareNext) this.drawSquares(square)
  }

  drawSquares(n) {
    const data = this.marksTexture()
    data.set(this.steep)
    for (let i = 0; i < n; i++) data[4 * this.squares[3 * i + 1] + 2] = this.squares[3 * i + 2] === 3 ? 255 : 0
    this.ground.shared.marks.value.needsUpdate = true
    this.squareNext = n
  }

  update(v, on, near) {
    const { shared } = this.ground
    this.group.visible = on && near
    shared.showRocky.value = on && !near ? 1 : 0
    this.rocks.material.uniforms.showTags.value = on ? 1 : 0
    if (!this.group.visible) return
    if (Math.hypot(this.last.x - v.x, this.last.z - v.z) < 1) return
    this.last.set(v.x, 0, v.z)
    const { at, lean, kind } = this.rings.geometry.attributes
    const { ground } = this
    let n = 0
    for (let i = 0; i < this.tags.length && n < RINGS; i++) {
      const tag = this.tags[i]
      if (tag <= CAUTION) continue
      const x = this.rock[4 * i]
      const z = -this.rock[4 * i + 1]
      if (Math.hypot(x - v.x, z - v.z) > (tag === HIT ? 2 : 1) * NEAR) continue
      at.setXYZ(n, x, ground.height(x, z) + 0.03, z)
      lean.setXY(n, (ground.height(x + 0.4, z) - ground.height(x - 0.4, z)) / 0.8, (ground.height(x, z + 0.4) - ground.height(x, z - 0.4)) / 0.8)
      kind.setXYZ(n, tag, i < this.real ? this.rock[4 * i + 2] / 2 + 0.13 : 0.17, this.born[i])
      n++
    }
    this.rings.geometry.instanceCount = n
    for (const a of [at, lean, kind]) {
      a.clearUpdateRanges()
      a.addUpdateRange(0, n * a.itemSize)
      a.needsUpdate = true
    }
  }

  dispose() {
    const { shared } = this.ground
    shared.showRocky.value = 0
    this.marksTexture().set(this.steep)
    shared.marks.value.needsUpdate = true
    this.rings.geometry.dispose()
    this.ringMaterial.dispose()
    for (const l of [this.now, this.old]) {
      l.mesh.geometry.dispose()
      l.material.dispose()
    }
  }
}
