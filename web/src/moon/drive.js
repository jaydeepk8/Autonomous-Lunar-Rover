import * as THREE from 'three'
import { Patch } from './patch.js'
import { Rocks } from './rocks.js'
import { Rover } from './rover.js'
import { Shadows } from './shadows.js'
import { printFragment, printVertex } from './shaders.js'

const DRIVING = 0
const REAL = 20            // times real speed while driving at 1x
const TURN = 0.7           // m
const PRINT = 0.24         // m
const TRACK = 0.76         // m

const turnBy = (a, b) => ((((b - a) % 6.28318530718) + 9.42477796077) % 6.28318530718) - 3.14159265359

export class Drive {
  constructor(ground, pack, level) {
    this.ground = ground
    this.pack = pack
    this.patch = new Patch(ground, pack.tile)
    ground.patch = this.patch
    this.rocks = new Rocks(ground, level)
    this.rover = new Rover(ground)
    this.shadows = new Shadows(ground, level)
    this.group = new THREE.Group()
    this.prints = new THREE.Group()
    this.printMaterial = ground.dress(printVertex, printFragment, { done: { value: 0 } }, {}, {
      transparent: true, depthWrite: false, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -4,
    })
    this.group.add(this.patch.group, this.rocks.group, this.rover.group, this.prints)
    this.rows = []
    this.printed = 0
    this.rest = []
    for (const part of pack.parts ?? [pack.arrays]) this.finish(this.grow(part))
    this.now = this.at(0)
  }

  finish(steps) {
    while (!steps.next().done);
  }

  * grow(part) {
    const old = this.rocks.n
    const changed = yield* this.patch.add(part)
    if (old) this.rocks.settle(this.patch, changed, old)
    this.rocks.add(part.rocks, this.pack.real_rocks ?? part.rocks.shape[0])
    yield
    this.readTrack(part.track)
    if (part.target) this.goal = this.pack.goal = this.seconds
    this.prints.add(this.makePrints())
    this.rest = part.rest ?? []
  }

  line() {
    const out = Array.from({ length: this.n }, (_, i) => [this.x[i], this.z[i], this.show[i]])
    return out.concat(this.rest.map(([x, z]) => [x, z, Infinity]))
  }

  readTrack(track) {
    const k = track.shape[1]
    this.rows.push(track.data)
    const n = this.rows.reduce((s, v) => s + v.length, 0) / k
    if (this.rows.length > 1) {
      const all = new Float32Array(n * k)
      this.rows.reduce((at, v) => { all.set(v, at); return at + v.length }, 0)
      this.rows = [all]
    }
    const [data] = this.rows
    const rows = this.pack.columns
    const col = (name) => rows.indexOf(name)
    const read = (name, sign = 1) => Float64Array.from({ length: n }, (_, i) => sign * data[i * k + col(name)])
    this.n = n
    this.hour = read('hour')
    this.x = read('x')
    this.z = read('y', -1)
    this.battery = read('battery')
    this.state = read('state')
    this.lamps = read('headlights')
    this.lit = read('sunlit')
    this.way = new Float64Array(n)
    this.metres = new Float64Array(n)
    this.show = new Float64Array(n)
    for (let i = 1; i < n; i++) this.metres[i] = this.metres[i - 1] + Math.hypot(this.x[i] - this.x[i - 1], this.z[i] - this.z[i - 1])

    let j0 = 0
    let j1 = 0
    let heading = null
    for (let i = 0; i < n; i++) {
      while (j0 < i && this.metres[i] - this.metres[j0 + 1] > 0.9) j0++
      while (j1 < n - 1 && this.metres[j1] - this.metres[i] < 0.9) j1++
      const dx = this.x[j1] - this.x[j0]
      const dz = this.z[j1] - this.z[j0]
      if (Math.hypot(dx, dz) > 0.35) {
        const want = Math.atan2(dx, dz)
        if (heading === null) heading = want
        else heading += turnBy(heading, want) * (1 - Math.exp(-(this.metres[i] - this.metres[i - 1]) / TURN))
      }
      this.way[i] = heading ?? 0
    }
    const first = this.way.findIndex((v) => v !== 0)
    for (let i = 0; i < first; i++) this.way[i] = this.way[first]

    for (let i = 1; i < n;) {
      if (this.state[i] === DRIVING) {
        const dt = Math.max(this.hour[i] - this.hour[i - 1], 0) * 3600
        const real = (this.metres[i] - this.metres[i - 1]) / 0.11
        this.show[i] = this.show[i - 1] + Math.min(dt, real) / REAL + (dt > real + 1 ? 1.5 : 0)
        i++
        continue
      }
      let e = i
      while (e < n - 1 && this.state[e + 1] === this.state[i]) e++
      const start = this.hour[i - 1]
      const long = Math.max(this.hour[e] - start, 1e-6)
      const seconds = Math.min(2 + long * 0.7, 9)
      for (let m = i; m <= e; m++) this.show[m] = this.show[i - 1] + (seconds * (this.hour[m] - start)) / long
      i = e + 1
    }
    this.seconds = this.show[n - 1]
    const reached = this.pack.log.find((e) => e.event === 'target')
    this.goal = this.pack.live ? this.pack.goal ?? null : reached ? this.secondsAt(reached.t) : null
    this.scale = this.metres[n - 1] > 0 ? this.pack.out.driven / this.metres[n - 1] : 1
  }

  find(list, v) {
    let a = 0
    let b = this.n - 1
    while (b - a > 1) {
      const m = (a + b) >> 1
      if (list[m] <= v) a = m
      else b = m
    }
    return a
  }

  secondsAt(hour) {
    const i = this.find(this.hour, hour)
    const j = Math.min(i + 1, this.n - 1)
    const f = this.hour[j] > this.hour[i] ? (hour - this.hour[i]) / (this.hour[j] - this.hour[i]) : 0
    return this.show[i] + (this.show[j] - this.show[i]) * Math.min(Math.max(f, 0), 1)
  }

  at(seconds) {
    const s = Math.min(Math.max(seconds, 0), this.seconds)
    const i = this.find(this.show, s)
    const j = Math.min(i + 1, this.n - 1)
    const f = this.show[j] > this.show[i] ? (s - this.show[i]) / (this.show[j] - this.show[i]) : 0
    const mix = (a) => a[i] + (a[j] - a[i]) * f
    return {
      seconds: s, hour: mix(this.hour), x: mix(this.x), z: mix(this.z), way: this.way[i] + turnBy(this.way[i], this.way[j]) * f,
      battery: mix(this.battery), metres: mix(this.metres), driven: mix(this.metres) * this.scale, state: this.state[j], lit: this.lit[j] > 0,
      lamps: this.state[j] === DRIVING && this.lamps[j] > 0,
    }
  }

  makePrints() {
    const { ground } = this
    const keep = [this.printed]
    for (let i = this.printed + 1; i < this.n; i++) if (this.metres[i] - this.metres[keep.at(-1)] > 0.24) keep.push(i)
    const pts = []
    keep.forEach((i, q) => {
      const next = keep[q + 1]
      if (next === undefined) return
      const parts = Math.max(Math.round((this.metres[next] - this.metres[i]) / 0.25), 1)
      for (let p = 0; p < parts; p++) {
        const f = p / parts
        pts.push([this.x[i] + (this.x[next] - this.x[i]) * f, this.z[i] + (this.z[next] - this.z[i]) * f,
          this.way[i] + turnBy(this.way[i], this.way[next]) * f, this.metres[i] + (this.metres[next] - this.metres[i]) * f])
      }
    })
    const end = keep.at(-1)
    this.printed = end
    while (pts.length < 2) pts.push([this.x[end], this.z[end], this.way[end], this.metres[end]])
    if (pts.length > 2 || keep.length > 1) pts.push([this.x[end], this.z[end], this.way[end], this.metres[end]])
    const n = pts.length
    const position = new Float32Array(n * 6 * 3)
    const slope = new Float32Array(n * 6 * 2)
    const way = new Float32Array(n * 6 * 2)
    const along = new Float32Array(n * 6)
    const side = new Float32Array(n * 6)
    const index = []
    pts.forEach(([x, z, a, m], i) => {
      const s = Math.sin(a)
      const c = Math.cos(a)
      let v = i * 6
      for (const w of [-TRACK, TRACK]) {
        for (const e of [-1, 0, 1]) {
          const o = w + (e * PRINT) / 2
          const px = x + c * o
          const pz = z - s * o
          position.set([px, ground.height(px, pz) + 0.012, pz], 3 * v)
          slope[2 * v] = (ground.height(px + 0.3, pz) - ground.height(px - 0.3, pz)) / 0.6
          slope[2 * v + 1] = (ground.height(px, pz + 0.3) - ground.height(px, pz - 0.3)) / 0.6
          way.set([s, c], 2 * v)
          along[v] = m
          side[v] = e
          v++
        }
      }
      if (i === n - 1) return
      for (const q of [0, 1, 3, 4]) {
        const k = i * 6 + q
        index.push(k, k + 6, k + 1, k + 1, k + 6, k + 7)
      }
    })
    const g = new THREE.BufferGeometry()
    g.setAttribute('position', new THREE.BufferAttribute(position, 3))
    g.setAttribute('slope', new THREE.BufferAttribute(slope, 2))
    g.setAttribute('way', new THREE.BufferAttribute(way, 2))
    g.setAttribute('along', new THREE.BufferAttribute(along, 1))
    g.setAttribute('side', new THREE.BufferAttribute(side, 1))
    g.setIndex(index)
    const m = new THREE.Mesh(g, this.printMaterial)
    m.frustumCulled = false
    m.renderOrder = 1
    return m
  }

  move(seconds, dt, light, first) {
    this.now = this.at(seconds)
    const v = this.now
    this.rover.pose(v.x, v.z, v.way, v.metres, dt)
    this.rover.lamps(v.lamps ? 1 : 0)
    this.printMaterial.uniforms.done.value = v.metres
    this.ground.shared.rover.value.set(v.x, v.z, 160, 1)
    const { dusk } = this.ground.shared
    dusk.value += (1 - light.smooth(v.x, v.z, light.at(first + v.hour)) - dusk.value) * (dt ? 1 - Math.exp(-dt * 1.5) : 1)
    return v
  }

  update(renderer, camera, way, near) {
    const { ground } = this
    const far = camera.position.distanceTo(this.rover.group.position)
    const on = near || far < 1400
    this.patch.show(on)
    this.rocks.group.visible = on
    this.prints.visible = on
    if (!on) {
      ground.shared.sunDepthOn.value = 0
      return
    }
    this.patch.update(camera)
    this.rocks.update(camera)
    const wide = THREE.MathUtils.clamp(far * 1.6, 16, 70)
    const middle = this.rover.group.position.clone()
    this.shadows.render(renderer, way, middle, wide, this.rover, this.rocks, this.now.lamps)
  }

  dispose() {
    this.ground.patch = null
    this.ground.shared.lampOn.value = 0
    this.ground.shared.dusk.value = 0
    this.ground.shared.rover.value.w = 0
    this.patch.dispose()
    this.rocks.dispose(this.ground)
    this.rover.dispose()
    this.shadows.dispose()
    this.prints.children.forEach((m) => m.geometry.dispose())
    this.ground.forget([this.printMaterial])
  }
}
