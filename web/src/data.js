const KINDS = { f4: Float32Array, u2: Uint16Array, u1: Uint8Array }

async function bytes(url, onPart) {
  const res = await fetch(url)
  if (!res.ok || (res.headers.get('content-type') || '').includes('text/html')) throw new Error(url)
  const total = Number(res.headers.get('content-length')) || 0
  if (!total || !res.body) return res.arrayBuffer()
  const out = new Uint8Array(total)
  const reader = res.body.getReader()
  let n = 0
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    if (n + value.length > total) return (await fetch(url)).arrayBuffer()
    out.set(value, n)
    n += value.length
    onPart?.(n / total)
  }
  return out.buffer
}

async function json(url) {
  const res = await fetch(url)
  if (!res.ok || (res.headers.get('content-type') || '').includes('text/html')) throw new Error(url)
  return res.json()
}

export function unpack(list, buffer, from) {
  const arrays = {}
  for (const [key, a] of Object.entries(list)) {
    const size = a.shape.reduce((x, y) => x * y, 1)
    arrays[key] = { data: new KINDS[a.type](buffer, from + a.offset, size), shape: a.shape }
  }
  return arrays
}

export function cellAt(site, i) {
  const r = Math.floor(i / site.cells[1])
  return { x: site.x0 + (i % site.cells[1]) * site.cell, z: -(site.y0 - r * site.cell) }
}

export async function loadPack(name, onPart) {
  const [info, buffer] = await Promise.all([json(`/data/${name}.json`), bytes(`/data/${name}.bin`, onPart)])
  return { ...info, arrays: unpack(info.arrays, buffer, 0) }
}

export async function loadSite(fine, onPart) {
  const part = [0, 0]
  const step = (i) => (v) => {
    part[i] = v
    onPart?.(fine ? 0.5 * part[0] + 0.5 * part[1] : part[0])
  }
  const [site, ground] = await Promise.all([loadPack('site', step(0)), fine ? loadPack('ground', step(1)) : null])
  if (ground) {
    site.height = ground.height_at
    site.around = ground.around_at
    site.arrays.height = ground.arrays.height
    site.arrays.around = ground.arrays.around
  }
  return site
}

export async function loadTrips() {
  const cards = await json('/data/trips.json')
  return Promise.all(cards.map(async (c) => {
    const name = `trip_${String(c.trip).padStart(2, '0')}`
    return { ...c, name, info: await json(`/data/${name}.json`) }
  }))
}

const RAD = Math.PI / 180

export class Sunlight {
  constructor(site) {
    this.site = site
    this.sun = site.arrays.sun.data
    this.hours = this.sun.length / 2 - 1
    this.H = site.arrays.horizon.data
    ;[this.n, this.rows, this.cols] = site.arrays.horizon.shape
    this.never = this.findNever()
  }

  at(hour) {
    const h = ((hour % this.site.month) + this.site.month) % this.site.month
    const i = Math.min(Math.floor(h), this.hours - 1)
    const f = h - i
    const [e0, a0, e1, a1] = this.sun.subarray(2 * i, 2 * i + 4)
    const turn = ((a1 - a0 + 540) % 360) - 180
    return { height: e0 + (e1 - e0) * f, way: (((a0 + turn * f) % 360) + 360) % 360 }
  }

  tilt(r, c, way) {
    const { site } = this
    const x = site.middle[0] + site.x0 + c * site.cell
    const y = site.middle[1] + site.y0 - r * site.cell
    return (x * Math.sin(way * RAD) - y * Math.cos(way * RAD)) / site.moon_radius / RAD
  }

  share(r, c, sun) {
    const { low, step } = this.site.horizon
    const x = (sun.way / 360) * this.n
    const k = Math.floor(x) % this.n
    const f = x - Math.floor(x)
    const size = this.rows * this.cols
    const i = r * this.cols + c
    const top = low + step * ((1 - f) * this.H[k * size + i] + f * this.H[((k + 1) % this.n) * size + i])
    const d = this.site.disc
    return Math.min(Math.max((sun.height + this.tilt(r, c, sun.way) + d - top) / (2 * d), 0), 1)
  }

  smooth(x, z, sun) {
    const { site } = this
    const c = Math.min(Math.max((x - site.x0) / site.cell, 0), this.cols - 1.001)
    const r = Math.min(Math.max((z + site.y0) / site.cell, 0), this.rows - 1.001)
    const [i, j] = [Math.floor(r), Math.floor(c)]
    const [u, v] = [r - i, c - j]
    const w = [(1 - u) * (1 - v), (1 - u) * v, u * (1 - v), u * v]
    return [[i, j], [i, j + 1], [i + 1, j], [i + 1, j + 1]].reduce((s, [a, b], k) => s + w[k] * this.share(a, b, sun), 0)
  }

  lit(hour, skip = 1) {
    const sun = this.at(hour)
    let n = 0
    let all = 0
    for (let r = skip >> 1; r < this.rows; r += skip) {
      for (let c = skip >> 1; c < this.cols; c += skip) {
        n += this.share(r, c, sun) > 0
        all++
      }
    }
    return n / all
  }

  opening() {
    let best = 0
    let most = -1
    for (let h = 0; h < this.site.month; h += 6) {
      const side = Math.abs(Math.sin(this.at(h).way * RAD))
      const v = side > 0.8 ? this.lit(h, 5) : -1
      if (v > most) [most, best] = [v, h]
    }
    return best
  }

  month(step = 3) {
    const out = []
    for (let h = 0; h <= this.site.month; h += step) out.push(this.lit(h, 5))
    return out
  }

  findNever() {
    const size = this.rows * this.cols
    const out = new Uint8Array(size).fill(1)
    const { low, step } = this.site.horizon
    for (let k = 0; k < this.n; k++) {
      const way = (360 * k) / this.n
      for (let r = 0; r < this.rows; r++) {
        for (let c = 0; c < this.cols; c++) {
          const i = r * this.cols + c
          if (out[i] && this.sun[0] + this.tilt(r, c, way) + this.site.disc > low + step * this.H[k * size + i]) out[i] = 0
        }
      }
    }
    return out
  }
}
