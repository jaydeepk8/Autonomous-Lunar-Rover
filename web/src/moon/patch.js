import * as THREE from 'three'

const BLEND = 8     // m
const N = 81
const LODS = [1, 2, 4, 8]
const FAR = [45, 110, 260]

function indexes() {
  const wide = N + 2
  const id = (r, c) => (r + 1) * wide + c + 1
  return LODS.map((k) => {
    const out = []
    const steps = [-1]
    for (let i = 0; i < N; i += k) steps.push(i)
    steps.push(N)
    for (let i = 0; i < steps.length - 1; i++) {
      for (let j = 0; j < steps.length - 1; j++) {
        const a = id(steps[i], steps[j])
        const b = id(steps[i], steps[j + 1])
        const c = id(steps[i + 1], steps[j])
        const d = id(steps[i + 1], steps[j + 1])
        out.push(a, c, b, b, c, d)
      }
    }
    return new THREE.BufferAttribute(new Uint16Array(out), 1)
  })
}

export class Patch {
  constructor(ground, tile) {
    this.ground = ground
    Object.assign(this, tile)
    this.corner = []
    this.raw = []
    this.heights = []
    this.meshes = []
    this.x0 = this.z0 = this.w = this.h = 0
    this.index = new Int32Array(0)
    this.material = ground.tileMaterial()
    this.group = new THREE.Group()
    this.lods = indexes()
    this.cover = null
  }

  * add({ tiles: { data, shape: [n] }, tile_at: { data: at } }) {
    const { size } = this
    const old = this.corner.length
    for (let i = 0; i < n; i++) {
      this.corner.push([at[3 * i], -(at[3 * i + 1] + size)])
      this.raw.push([data.subarray(i * N * N, (i + 1) * N * N), at[3 * i + 2]])
    }
    if (!n) return new Set()
    this.lay()
    const changed = new Set()
    for (let i = old; i < old + n; i++) {
      const [x, z] = this.corner[i]
      for (let a = -1; a <= 1; a++) {
        for (let b = -1; b <= 1; b++) {
          const k = this.tileAt(x + size * (0.5 + b), z + size * (0.5 + a))
          if (k >= 0) changed.add(k)
        }
      }
    }
    const fresh = new Map()
    for (const i of changed) {
      fresh.set(i, this.blend(...this.corner[i], ...this.raw[i]))
      yield
    }
    const made = []
    for (const i of changed) {
      made.push([i, this.mesh(...this.corner[i], fresh.get(i), fresh)])
      yield
    }
    for (const [i, m] of made) {
      const gone = this.meshes[i]
      if (gone) {
        this.group.remove(gone)
        gone.geometry.dispose()
      }
      this.heights[i] = fresh.get(i)
      this.meshes[i] = m
      this.group.add(m)
    }
    this.cover?.map.dispose()
    this.cover = { map: this.coverTexture(), at: [this.x0, this.z0, 1 / (this.w * size), 1 / (this.h * size)] }
    return changed
  }

  lay() {
    const { corner, size } = this
    const xs = corner.map((c) => c[0])
    const zs = corner.map((c) => c[1])
    this.x0 = Math.min(...xs)
    this.z0 = Math.min(...zs)
    this.w = Math.round((Math.max(...xs) - this.x0) / size) + 1
    this.h = Math.round((Math.max(...zs) - this.z0) / size) + 1
    this.index = new Int32Array(this.w * this.h).fill(-1)
    corner.forEach(([x, z], i) => { this.index[this.slot(x + size / 2, z + size / 2)] = i })
  }

  slot(x, z) {
    const c = Math.floor((x - this.x0) / this.size)
    const r = Math.floor((z - this.z0) / this.size)
    return c < 0 || r < 0 || c >= this.w || r >= this.h ? -1 : r * this.w + c
  }

  tileAt(x, z) {
    const s = this.slot(x, z)
    return s < 0 ? -1 : this.index[s]
  }

  blend(x, z, raw, low) {
    const { size, step, unit } = this
    const holes = []
    for (let a = -1; a <= 1; a++) {
      for (let b = -1; b <= 1; b++) if ((a || b) && this.tileAt(x + size * (0.5 + b), z + size * (0.5 + a)) < 0) holes.push([a, b])
    }
    const out = new Float32Array(N * N)
    for (let r = 0; r < N; r++) {
      for (let c = 0; c < N; c++) {
        let d = Infinity
        for (const [a, b] of holes) {
          const dz = a < 0 ? r * step : a > 0 ? size - r * step : 0
          const dx = b < 0 ? c * step : b > 0 ? size - c * step : 0
          d = Math.min(d, Math.hypot(dx, dz))
        }
        const t = Math.min(d / BLEND, 1)
        const k = t * t * (3 - 2 * t)
        const h = low + raw[r * N + c] * unit
        out[r * N + c] = k >= 1 ? h : k * h + (1 - k) * this.ground.plain(x + c * step, z + r * step)
      }
    }
    return out
  }

  mesh(x, z, h, fresh) {
    const wide = N + 2
    const position = new Float32Array(3 * wide * wide)
    const slope = new Float32Array(2 * wide * wide)
    const { step, size } = this
    let lo = Infinity
    let hi = -Infinity
    const read = (r, c) => (r >= 0 && c >= 0 && r < N && c < N ? h[r * N + c] : this.height(x + c * step, z + r * step, fresh) ?? this.ground.plain(x + c * step, z + r * step))
    for (let r = -1; r <= N; r++) {
      for (let c = -1; c <= N; c++) {
        const k = (r + 1) * wide + c + 1
        const a = Math.min(Math.max(r, 0), N - 1)
        const b = Math.min(Math.max(c, 0), N - 1)
        const y = h[a * N + b]
        const skirt = a !== r || b !== c
        position[3 * k] = b * step
        position[3 * k + 1] = skirt ? y - 0.6 : y
        position[3 * k + 2] = a * step
        slope[2 * k] = (read(a, b + 1) - read(a, b - 1)) / (2 * step)
        slope[2 * k + 1] = (read(a + 1, b) - read(a - 1, b)) / (2 * step)
        lo = Math.min(lo, y)
        hi = Math.max(hi, y)
      }
    }
    const g = new THREE.BufferGeometry()
    g.setAttribute('position', new THREE.BufferAttribute(position, 3))
    g.setAttribute('slope', new THREE.BufferAttribute(slope, 2))
    g.setIndex(this.lods[0])
    const fall = (x * x + z * z) / (2 * this.ground.site.moon_radius)
    g.boundingSphere = new THREE.Sphere(new THREE.Vector3(size / 2, (lo + hi) / 2 - fall, size / 2), Math.hypot(size * 0.71, (hi - lo) / 2 + 3))
    const m = new THREE.Mesh(g, this.material)
    m.position.set(x, 0, z)
    m.updateMatrixWorld()
    m.matrixAutoUpdate = false
    return m
  }

  coverTexture() {
    const out = new Uint8Array(this.w * this.h)
    this.index.forEach((v, i) => { out[i] = v < 0 ? 0 : 255 })
    const t = new THREE.DataTexture(out, this.w, this.h, THREE.RedFormat)
    t.unpackAlignment = 1
    t.needsUpdate = true
    return t
  }

  height(x, z, fresh) {
    const i = this.tileAt(x, z)
    if (i < 0) return undefined
    const h = fresh?.get(i) ?? this.heights[i]
    if (!h) return undefined
    const c = Math.min(Math.max((x - this.corner[i][0]) / this.step, 0), N - 1.0001)
    const r = Math.min(Math.max((z - this.corner[i][1]) / this.step, 0), N - 1.0001)
    const a = Math.floor(r)
    const b = Math.floor(c)
    const u = r - a
    const v = c - b
    const k = a * N + b
    return (1 - u) * ((1 - v) * h[k] + v * h[k + 1]) + u * ((1 - v) * h[k + N] + v * h[k + N + 1])
  }

  show(on) {
    const { cover, coverAt, coverOn } = this.ground.shared
    this.group.visible = on
    coverOn.value = on && this.cover ? 1 : 0
    if (!this.cover) return
    cover.value = this.cover.map
    coverAt.value.set(...this.cover.at)
  }

  update(camera) {
    for (const m of this.group.children) {
      const d = m.geometry.boundingSphere
      const far = Math.hypot(m.position.x + d.center.x - camera.position.x, d.center.y - camera.position.y, m.position.z + d.center.z - camera.position.z) - 28
      const k = FAR.findIndex((v) => far < v)
      const lod = this.lods[k < 0 ? 3 : k]
      if (m.geometry.index !== lod) m.geometry.setIndex(lod)
    }
  }

  dispose() {
    this.group.children.forEach((m) => m.geometry.dispose())
    this.cover?.map.dispose()
    this.ground.forget([this.material])
    this.ground.shared.coverOn.value = 0
  }
}
