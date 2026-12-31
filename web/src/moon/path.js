import * as THREE from 'three'
import { Line2 } from 'three/addons/lines/Line2.js'
import { LineGeometry } from 'three/addons/lines/LineGeometry.js'
import { LineMaterial } from 'three/addons/lines/LineMaterial.js'

const GOLD = new THREE.Color(1.35, 0.72, 0.16)
const STEP = 6     // m between points

export class Path {
  constructor(ground) {
    this.ground = ground
    this.group = new THREE.Group()
    this.lines = [
      this.material({ transparent: true, opacity: 0.22, depthTest: false, linewidth: 2 }),
      this.material({ linewidth: 3 }),
    ].map((m, i) => {
      const l = new Line2(new LineGeometry(), m)
      l.frustumCulled = false
      l.renderOrder = 2 + i
      l.visible = false
      this.group.add(l)
      return l
    })
  }

  material(more) {
    return new LineMaterial({ color: GOLD, worldUnits: false, polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -4, ...more })
  }

  show(track) {
    const visible = Boolean(track)
    this.lines.forEach((l) => { l.visible = visible })
    if (!track) return
    const { data, shape: [n, k] } = track
    const out = []
    let last = null
    for (let i = 0; i < n; i++) {
      const x = data[i * k + 1]
      const z = -data[i * k + 2]
      if (last && i < n - 1 && Math.hypot(x - last[0], z - last[1]) < STEP) continue
      out.push(x, this.ground.y(x, z) + 1.6, z)
      last = [x, z]
    }
    if (out.length < 6) out.push(out[0] + 0.1, out[1], out[2])
    this.lines.forEach((l) => {
      l.geometry.dispose()
      l.geometry = new LineGeometry().setPositions(out)
    })
  }
}
