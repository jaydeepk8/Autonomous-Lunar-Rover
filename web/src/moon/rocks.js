import * as THREE from 'three'
import { mergeVertices } from 'three/addons/utils/BufferGeometryUtils.js'
import { rockFragment, rockVertex } from './shaders.js'

const KINDS = 5
const MOST = { low: 1500, medium: 5000, high: 11000 }

function dice(seed) {
  let s = seed
  return () => {
    s = (s * 16807) % 2147483647
    return s / 2147483647
  }
}

function boulder(seed, detail) {
  const random = dice(seed * 7919 + 13)
  const g = mergeVertices(new THREE.IcosahedronGeometry(1, detail).deleteAttribute('uv').deleteAttribute('normal'))
  const p = g.attributes.position
  const cuts = Array.from({ length: 11 }, () => {
    const n = new THREE.Vector3(random() - 0.5, random() - 0.5, random() - 0.5).normalize()
    return [n, 0.62 + 0.30 * random()]
  })
  const waves = Array.from({ length: 6 }, () => [new THREE.Vector3(random() - 0.5, random() - 0.5, random() - 0.5).multiplyScalar(7), random() * 6.3])
  const v = new THREE.Vector3()
  for (let i = 0; i < p.count; i++) {
    v.fromBufferAttribute(p, i).normalize()
    let r = 1
    for (const [n, d] of cuts) {
      const c = v.dot(n)
      if (c > 0.05) r = Math.min(r, d / c)
    }
    for (const [w, a] of waves) r += 0.022 * Math.sin(v.dot(w) + a)
    v.multiplyScalar(r)
    p.setXYZ(i, v.x, v.y, v.z)
  }
  g.computeBoundingBox()
  const { min, max } = g.boundingBox
  g.translate(-(min.x + max.x) / 2, -(min.y + max.y) / 2, -(min.z + max.z) / 2)
  g.scale(2 / (max.x - min.x), 1 / (max.y - min.y), 2 / (max.z - min.z))
  g.computeVertexNormals()
  return g
}

export class Rocks {
  constructor(ground, level) {
    this.ground = ground
    this.most = MOST[level]
    this.n = 0
    this.at = new Float32Array(0)
    this.size = new Float32Array(0)
    this.turn = new Float32Array(0)
    this.kind = new Uint8Array(0)
    this.random = dice(4711)
    this.material = ground.dress(rockVertex, rockFragment)
    this.group = new THREE.Group()
    this.sets = []
    for (const near of [true, false]) {
      for (let k = 0; k < KINDS; k++) {
        const g = new THREE.InstancedBufferGeometry()
        const base = boulder(k + 1, near ? (level === 'low' ? 3 : 5) : 1)
        g.setIndex(base.index)
        g.setAttribute('position', base.attributes.position)
        g.setAttribute('normal', base.attributes.normal)
        const room = near ? 260 : Math.ceil(this.most / 2)
        for (const [name, w] of [['at', 3], ['size', 3], ['turn', 4]]) {
          g.setAttribute(name, new THREE.InstancedBufferAttribute(new Float32Array(room * w), w).setUsage(THREE.DynamicDrawUsage))
        }
        g.instanceCount = 0
        const m = new THREE.Mesh(g, this.material)
        m.frustumCulled = false
        this.group.add(m)
        this.sets.push({ g, room, near, n: 0 })
      }
    }
    this.last = new THREE.Vector3(Infinity, 0, 0)
  }

  add({ data }, n) {
    const { random } = this
    const all = this.n + n
    if (all > this.kind.length) {
      const room = Math.max(all, this.n ? 2 * this.n : 0)
      for (const [name, w] of [['at', 3], ['size', 3], ['turn', 4], ['kind', 1]]) {
        const old = this[name]
        this[name] = new old.constructor(room * w)
        this[name].set(old)
      }
    }
    const q = new THREE.Quaternion()
    const e = new THREE.Euler()
    for (let j = 0; j < n; j++) {
      const i = this.n + j
      const [x, y, D, h] = data.subarray(4 * j, 4 * j + 4)
      const tall = Math.max(h, 0.03)
      this.at.set([x, this.ground.height(x, -y) + tall * 0.38, -y], 3 * i)
      this.size.set([D, tall * 1.24, random() * 50], 3 * i)
      e.set((random() - 0.5) * 0.25, random() * 6.283, (random() - 0.5) * 0.25)
      q.setFromEuler(e).toArray(this.turn, 4 * i)
      this.kind[i] = Math.floor(random() * KINDS)
    }
    this.n = all
    this.last.setX(Infinity)
  }

  settle(patch, changed, n) {
    for (let i = 0; i < n; i++) {
      const [x, , z] = this.at.subarray(3 * i, 3 * i + 3)
      if (changed.has(patch.tileAt(x, z))) this.at[3 * i + 1] = this.ground.height(x, z) + (this.size[3 * i + 1] / 1.24) * 0.38
    }
  }

  update(camera) {
    const c = camera.position
    const moved = this.last.distanceTo(c)
    if (moved < 1.5) return false
    this.last.copy(c)
    const { at, size, turn, kind } = this
    const far = new Float32Array(this.n)
    for (let i = 0; i < this.n; i++) far[i] = Math.hypot(at[3 * i] - c.x, at[3 * i + 1] - c.y, at[3 * i + 2] - c.z)
    let reach = 1.18
    let count
    do {
      reach *= 0.85
      count = 0
      for (let i = 0; i < this.n; i++) if (far[i] < (size[3 * i] * 450 + 25) * reach) count++
    } while (count > this.most)
    this.sets.forEach((s) => { s.n = 0 })
    for (let i = 0; i < this.n; i++) {
      const D = size[3 * i]
      if (far[i] >= (D * 450 + 25) * reach) continue
      const s = this.sets[(far[i] < D * 24 + 3 ? 0 : KINDS) + kind[i]]
      const set = s.n < s.room ? s : this.sets[KINDS + kind[i]]
      if (set.n >= set.room) continue
      const j = set.n++
      const a = set.g.attributes
      a.at.array.set(at.subarray(3 * i, 3 * i + 3), 3 * j)
      a.size.array.set(size.subarray(3 * i, 3 * i + 3), 3 * j)
      a.turn.array.set(turn.subarray(4 * i, 4 * i + 4), 4 * j)
    }
    for (const s of this.sets) {
      s.g.instanceCount = s.n
      for (const name of ['at', 'size', 'turn']) {
        const a = s.g.attributes[name]
        a.clearUpdateRanges()
        a.addUpdateRange(0, s.n * a.itemSize)
        a.needsUpdate = true
      }
    }
    return true
  }

  dispose(ground) {
    this.sets.forEach((s) => s.g.dispose())
    ground.forget([this.material])
  }
}
