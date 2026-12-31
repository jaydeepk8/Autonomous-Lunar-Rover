import * as THREE from 'three'
import { groundFragment, groundVertex, slopeFragment, slopeVertex, tileVertex } from './shaders.js'

const SEGMENTS = 64
const MOST_TILES = 1400

function halve(a, w, h) {
  const W = w >> 1
  const H = h >> 1
  const out = new Float32Array(W * H)
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      const i = 2 * r * w + 2 * c
      out[r * W + c] = (a[i] + a[i + 1] + a[i + w] + a[i + w + 1]) / 4
    }
  }
  return { data: out, width: W, height: H }
}

function heightTexture({ data, shape: [h, w] }, byHand) {
  const t = new THREE.DataTexture(data, w, h, THREE.RedFormat, THREE.FloatType)
  const levels = [{ data, width: w, height: h }]
  while (Math.min(levels.at(-1).width, levels.at(-1).height) >= 16) {
    const last = levels.at(-1)
    levels.push(halve(last.data, last.width, last.height))
  }
  t.mipmaps = levels
  t.generateMipmaps = false
  t.magFilter = byHand ? THREE.NearestFilter : THREE.LinearFilter
  t.minFilter = byHand ? THREE.NearestMipmapNearestFilter : THREE.LinearMipmapLinearFilter
  t.needsUpdate = true
  return t
}

function slopeTexture(renderer, map, w, h, cell) {
  const target = new THREE.WebGLRenderTarget(w, h, {
    type: THREE.HalfFloatType, format: THREE.RGFormat, depthBuffer: false, generateMipmaps: true,
    minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter,
    anisotropy: Math.min(renderer.capabilities.getMaxAnisotropy(), 8),
  })
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({
    vertexShader: slopeVertex, fragmentShader: slopeFragment, uniforms: { map: { value: map }, cell: { value: cell } },
    depthTest: false, depthWrite: false,
  }))
  quad.frustumCulled = false
  const scene = new THREE.Scene()
  scene.add(quad)
  renderer.setRenderTarget(target)
  renderer.render(scene, new THREE.Camera())
  renderer.setRenderTarget(null)
  quad.geometry.dispose()
  quad.material.dispose()
  return target.texture
}

function horizonTexture({ data, shape: [n, h, w] }, { low, step }) {
  const half = new Uint16Array(65536)
  for (let i = 0; i < 65536; i++) half[i] = THREE.DataUtils.toHalfFloat(low + step * i)
  const out = new Uint16Array(data.length)
  for (let i = 0; i < data.length; i++) out[i] = half[data[i]]
  const t = new THREE.DataArrayTexture(out, w, h, n)
  t.format = THREE.RedFormat
  t.type = THREE.HalfFloatType
  t.magFilter = t.minFilter = THREE.LinearFilter
  t.needsUpdate = true
  return t
}

export function marksTexture(never, drivable, [h, w]) {
  const out = new Uint8Array(4 * w * h)
  for (let i = 0; i < w * h; i++) {
    out[4 * i] = never[i] * 255
    out[4 * i + 1] = (1 - drivable[i]) * 255
  }
  const t = new THREE.DataTexture(out, w, h, THREE.RGBAFormat)
  t.magFilter = t.minFilter = THREE.LinearFilter
  t.needsUpdate = true
  return t
}

function tileGeometry() {
  const n = SEGMENTS + 3
  const position = new Float32Array(3 * n * n)
  const skirt = new Float32Array(n * n)
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const i = r * n + c
      position[3 * i] = Math.min(Math.max(c - 1, 0), SEGMENTS) / SEGMENTS
      position[3 * i + 2] = Math.min(Math.max(r - 1, 0), SEGMENTS) / SEGMENTS
      skirt[i] = r === 0 || c === 0 || r === n - 1 || c === n - 1 ? 1 : 0
    }
  }
  const index = []
  for (let r = 0; r < n - 1; r++) {
    for (let c = 0; c < n - 1; c++) {
      const i = r * n + c
      index.push(i, i + n, i + 1, i + 1, i + n, i + n + 1)
    }
  }
  const g = new THREE.InstancedBufferGeometry()
  g.setAttribute('position', new THREE.BufferAttribute(position, 3))
  g.setAttribute('skirt', new THREE.BufferAttribute(skirt, 1))
  g.setIndex(index)
  g.setAttribute('tile', new THREE.InstancedBufferAttribute(new Float32Array(4 * MOST_TILES), 4).setUsage(THREE.DynamicDrawUsage))
  g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), Infinity)
  return g
}

const place = (at, w, h) => new THREE.Vector4(at.x0 - at.step / 2, -at.y0 - at.step / 2, 1 / (w * at.step), 1 / (h * at.step))

class Tiles {
  constructor({ data, shape: [h, w] }, at, material, depth, radius) {
    this.data = data
    this.w = w
    this.h = h
    this.at = at
    this.depth = depth
    this.radius = radius
    this.left = at.x0 - at.step / 2
    this.top = -at.y0 - at.step / 2
    this.size = Math.max(w, h) * at.step
    this.ranges = this.findRanges()
    this.mesh = new THREE.Mesh(tileGeometry(), material)
    this.mesh.frustumCulled = false
    this.box = new THREE.Box3()
  }

  findRanges() {
    const n = 1 << this.depth
    const lo = new Float32Array(n * n).fill(Infinity)
    const hi = new Float32Array(n * n).fill(-Infinity)
    const k = n / (this.size / this.at.step)
    for (let r = 0; r < this.h; r++) {
      const a = Math.min(Math.floor(r * k), n - 1) * n
      for (let c = 0; c < this.w; c++) {
        const i = a + Math.min(Math.floor(c * k), n - 1)
        const z = this.data[r * this.w + c]
        if (z < lo[i]) lo[i] = z
        if (z > hi[i]) hi[i] = z
      }
    }
    const out = [{ n, lo, hi }]
    while (out[0].n > 1) {
      const last = out[0]
      const m = last.n >> 1
      const next = { n: m, lo: new Float32Array(m * m), hi: new Float32Array(m * m) }
      for (let r = 0; r < m; r++) {
        for (let c = 0; c < m; c++) {
          const i = 2 * r * last.n + 2 * c
          const four = [i, i + 1, i + last.n, i + last.n + 1]
          next.lo[r * m + c] = Math.min(...four.map((v) => last.lo[v]))
          next.hi[r * m + c] = Math.max(...four.map((v) => last.hi[v]))
        }
      }
      out.unshift(next)
    }
    return out
  }

  update(camera, frustum, detail) {
    const { box } = this
    const list = this.mesh.geometry.attributes.tile
    let n = 0
    const visit = (level, r, c) => {
      const { n: m, lo, hi } = this.ranges[level]
      const size = this.size / m
      const x = this.left + c * size
      const z = this.top + r * size
      const low = lo[r * m + c]
      if (low === Infinity) return
      const fall = (x * x + z * z) / (2 * this.radius)
      box.min.set(x, low - fall - size * 0.05 - 60, z)
      box.max.set(x + size, hi[r * m + c] - fall + 30, z + size)
      if (!frustum.intersectsBox(box)) return
      if (level < this.depth && box.distanceToPoint(camera.position) < size * detail) {
        visit(level + 1, 2 * r, 2 * c)
        visit(level + 1, 2 * r, 2 * c + 1)
        visit(level + 1, 2 * r + 1, 2 * c)
        visit(level + 1, 2 * r + 1, 2 * c + 1)
        return
      }
      if (n >= MOST_TILES) return
      list.setXYZW(n++, x, z, size, Math.max(Math.log2(size / SEGMENTS / this.at.step), 0))
    }
    visit(0, 0, 0)
    list.needsUpdate = true
    this.mesh.geometry.instanceCount = n
    this.mesh.visible = n > 0
    return n
  }

  height(x, z) {
    const c = Math.min(Math.max((x - this.at.x0) / this.at.step, 0), this.w - 1.001)
    const r = Math.min(Math.max((z + this.at.y0) / this.at.step, 0), this.h - 1.001)
    const i = Math.floor(r)
    const j = Math.floor(c)
    const u = r - i
    const v = c - j
    const k = i * this.w + j
    const d = this.data
    return (1 - u) * ((1 - v) * d[k] + v * d[k + 1]) + u * ((1 - v) * d[k + this.w] + v * d[k + this.w + 1])
  }
}

export function levelDefines(level) {
  const out = { SHADOW_STEPS: level.shadows, SHADOW_GROW: Math.pow(85, 1 / Math.max(level.shadows, 1)).toFixed(4) }
  if (level.fine) out.FINE = ''
  return out
}

export class Ground {
  constructor(renderer, site, light, level, byHand) {
    const { height, around, horizon, around_horizon: wide, drivable } = site.arrays
    this.site = site
    this.half = (site.cells[1] * site.cell) / 2
    this.shared = {
      mapMiddle: { value: new THREE.Vector2(...site.middle) }, moonRadius: { value: site.moon_radius },
      disc: { value: site.disc }, sun: { value: new THREE.Vector2() }, sunPower: { value: 1.75 }, bright: { value: 0 },
      showNever: { value: 0 }, showSteep: { value: 0 }, showPlaces: { value: 0 }, edge: { value: this.half - 1 },
      marks: { value: marksTexture(light.never, drivable.data, drivable.shape) },
      cover: { value: null }, coverAt: { value: new THREE.Vector4() }, coverOn: { value: 0 },
      sunDepth: { value: null }, sunView: { value: new THREE.Matrix4() }, sunDepthOn: { value: 0 },
      lampDepth: { value: null }, lampView: { value: new THREE.Matrix4() }, lampDepthOn: { value: 0 },
      lampAt: { value: new THREE.Vector3() }, lampWay: { value: new THREE.Vector3(0, 0, 1) }, lampOn: { value: 0 },
      rover: { value: new THREE.Vector4(0, 0, 160, 0) }, dusk: { value: 0 },
    }
    const material = (map, at, tops, topsAt, extra = {}) => {
      const [h, w] = map.shape
      const [n, H, W] = tops.shape
      const heightMap = heightTexture(map, byHand)
      return new THREE.ShaderMaterial({
        vertexShader: groundVertex, fragmentShader: groundFragment, defines: { ...levelDefines(level), SHADOW_FROM: '6.0', ...(byHand && { BY_HAND: '' }), ...extra },
        uniforms: {
          ...this.shared, heightMap: { value: heightMap }, heightAt: { value: place(at, w, h) },
          slopeMap: { value: slopeTexture(renderer, heightMap, w, h, at.step) },
          horizonMap: { value: horizonTexture(tops, topsAt) }, horizonAt: { value: place(topsAt, W, H) },
          horizonLayers: { value: n },
        },
      })
    }
    const near = { ...site.horizon, step: site.horizon.step }
    const here = material(height, site.height, horizon, near)
    here.uniforms.horizonAt.value = place({ x0: site.x0, y0: site.y0, step: site.cell }, site.cells[1], site.cells[0])
    const w = wide.shape
    const there = material(around, site.around, wide, { ...site.around_horizon, step: site.around_horizon.scale }, { AROUND: '', SHADOW_FROM: '50.0' })
    there.uniforms.horizonAt.value = place(site.around_horizon, w[2], w[1])
    this.here = new Tiles(height, site.height, here, 6, site.moon_radius)
    this.there = new Tiles(around, site.around, there, 6, site.moon_radius)
    this.group = new THREE.Group()
    this.group.add(this.here.mesh, this.there.mesh)
    this.detail = level.detail
    this.level = level
    this.byHand = byHand
    this.near = []
    this.patch = null
    this.frustum = new THREE.Frustum()
    this.matrix = new THREE.Matrix4()
  }

  setLevel(level) {
    this.detail = level.detail
    this.level = level
    for (const material of [this.here.mesh.material, this.there.mesh.material, ...this.near]) {
      delete material.defines.FINE
      Object.assign(material.defines, levelDefines(level))
      material.needsUpdate = true
    }
  }

  dress(vertexShader, fragmentShader, uniforms = {}, defines = {}, more = {}) {
    const m = new THREE.ShaderMaterial({
      vertexShader, fragmentShader, ...more,
      uniforms: { ...this.here.mesh.material.uniforms, ...uniforms },
      defines: { ...levelDefines(this.level), SHADOW_FROM: '6.0', ...(this.byHand && { BY_HAND: '' }), ...defines },
    })
    this.near.push(m)
    return m
  }

  tileMaterial() {
    return this.dress(tileVertex, groundFragment, {}, { TILE: '' })
  }

  forget(list) {
    this.near = this.near.filter((m) => !list.includes(m))
    list.forEach((m) => m.dispose())
  }

  update(camera) {
    const { detail } = this
    this.matrix.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse)
    this.frustum.setFromProjectionMatrix(this.matrix)
    this.tiles = this.here.update(camera, this.frustum, detail) + this.there.update(camera, this.frustum, detail * 0.8)
  }

  inside(x, z) {
    return Math.abs(x) < this.half && Math.abs(z) < this.half
  }

  height(x, z) {
    return this.patch?.height(x, z) ?? this.plain(x, z)
  }

  plain(x, z) {
    return (this.inside(x, z) ? this.here : this.there).height(x, z)
  }

  y(x, z) {
    return this.height(x, z) - (x * x + z * z) / (2 * this.site.moon_radius)
  }

  slope(x, z) {
    const d = 5
    const a = (this.height(x + d, z) - this.height(x - d, z)) / (2 * d)
    const b = (this.height(x, z + d) - this.height(x, z - d)) / (2 * d)
    return (Math.atan(Math.hypot(a, b)) * 180) / Math.PI
  }

  hit(origin, way, far = 60000) {
    let t = 0
    let last = 0
    for (let i = 0; i < 900 && t < far; i++) {
      const gap = origin.y + way.y * t - this.y(origin.x + way.x * t, origin.z + way.z * t)
      if (gap < 0) {
        let a = last
        let b = t
        for (let k = 0; k < 18; k++) {
          const m = (a + b) / 2
          if (origin.y + way.y * m < this.y(origin.x + way.x * m, origin.z + way.z * m)) b = m
          else a = m
        }
        return origin.clone().addScaledVector(way, b)
      }
      last = t
      t += Math.max(gap * 0.4, 0.4 + t * 0.004)
    }
    return null
  }
}
