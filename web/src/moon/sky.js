import * as THREE from 'three'
import { earthFragment, earthVertex } from './shaders.js'

const EARTH_UP = 4.5     // deg, it moves between about -7 and 7
const EARTH_WIDE = 1.9   // deg
const SUN_WIDE = 0.53    // deg

function glowTexture() {
  const c = document.createElement('canvas')
  c.width = c.height = 512
  const g = c.getContext('2d')
  const image = g.createImageData(512, 512)
  for (let y = 0; y < 512; y++) {
    for (let x = 0; x < 512; x++) {
      const dx = (x - 255.5) / 256
      const dy = (y - 255.5) / 256
      const r = Math.hypot(dx, dy)
      const a = Math.atan2(dy, dx)
      const rays = 0.75 + 0.25 * Math.pow(Math.abs(Math.cos(a * 3)), 60)
      let v = 0.0035 / (r * r + 0.0035) + 0.05 * rays * Math.max(1 - r, 0) ** 3 / (r + 0.08)
      v *= Math.max(1 - r, 0) ** 1.5
      const i = 4 * (y * 512 + x)
      image.data[i] = image.data[i + 1] = image.data[i + 2] = Math.min(v, 1) * 255
      image.data[i + 3] = 255
    }
  }
  g.putImageData(image, 0, 0)
  const t = new THREE.CanvasTexture(c)
  t.colorSpace = THREE.NoColorSpace
  return t
}

function stars() {
  const n = 9000
  const position = new Float32Array(3 * n)
  const color = new Float32Array(3 * n)
  const size = new Float32Array(n)
  let seed = 7
  const random = () => {
    seed = (seed * 16807) % 2147483647
    return seed / 2147483647
  }
  const pole = new THREE.Vector3(0.45, 0.62, -0.64).normalize()
  const v = new THREE.Vector3()
  for (let i = 0; i < n; i++) {
    do {
      v.set(2 * random() - 1, 2 * random() - 1, 2 * random() - 1)
    } while (v.lengthSq() > 1 || v.lengthSq() < 0.01 || (i % 5 < 3 && Math.abs(v.clone().normalize().dot(pole)) > 0.04 + 0.22 * random()))
    v.normalize().toArray(position, 3 * i)
    const power = Math.min(0.10 / Math.pow(random() + 0.012, 0.62), 1.6)
    const warm = random()
    color.set([power * (0.82 + 0.25 * warm), power * 0.92, power * (1.12 - 0.3 * warm)], 3 * i)
    size[i] = 1.1 + 1.1 * power
  }
  const g = new THREE.BufferGeometry()
  g.setAttribute('position', new THREE.BufferAttribute(position, 3))
  g.setAttribute('color', new THREE.BufferAttribute(color, 3))
  g.setAttribute('size', new THREE.BufferAttribute(size, 1))
  const m = new THREE.ShaderMaterial({
    uniforms: { power: { value: 1 }, ratio: { value: 1 } }, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    vertexShader: `attribute vec3 color; attribute float size; uniform float ratio; varying vec3 vC;
      void main() { vC = color; gl_PointSize = size * ratio * 1.6;
        gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * position * 1000.0, 1.0); gl_Position.z = gl_Position.w * 0.99999; }`,
    fragmentShader: `uniform float power; varying vec3 vC;
      void main() { float d = length(gl_PointCoord - 0.5) * 2.0; gl_FragColor = vec4(vC * power * smoothstep(1.0, 0.1, d), 1.0); }`,
  })
  const p = new THREE.Points(g, m)
  p.frustumCulled = false
  p.renderOrder = -3
  return p
}

export class Sky {
  constructor() {
    this.group = new THREE.Group()
    this.stars = stars()
    this.sunWay = new THREE.Vector3()
    this.earth = new THREE.Mesh(new THREE.SphereGeometry(1, 96, 64), new THREE.ShaderMaterial({
      vertexShader: earthVertex, fragmentShader: earthFragment, uniforms: { sunWay: { value: this.sunWay } },
    }))
    const up = THREE.MathUtils.degToRad(EARTH_UP)
    this.earthWay = new THREE.Vector3(0, Math.sin(up), -Math.cos(up))
    this.earth.rotation.set(Math.PI / 2 + 0.4, 0.8, 0)
    const glare = glowTexture()
    this.disc = new THREE.Mesh(new THREE.CircleGeometry(1, 48), new THREE.MeshBasicMaterial({ color: new THREE.Color(60, 57, 52), fog: false }))
    this.glow = new THREE.Sprite(new THREE.SpriteMaterial({
      map: glare, blending: THREE.AdditiveBlending, depthTest: false, depthWrite: false, transparent: true, color: new THREE.Color(1, 0.95, 0.86),
    }))
    this.glow.renderOrder = 5
    this.group.add(this.stars, this.earth, this.disc, this.glow)
  }

  update(camera, ground, sun, bright) {
    const a = THREE.MathUtils.degToRad(sun.way)
    const e = THREE.MathUtils.degToRad(sun.height)
    this.sunWay.set(Math.sin(a) * Math.cos(e), Math.sin(e), Math.cos(a) * Math.cos(e))
    const far = camera.far * 0.9
    this.earth.position.copy(camera.position).addScaledVector(this.earthWay, far)
    this.earth.scale.setScalar(far * Math.tan(THREE.MathUtils.degToRad(EARTH_WIDE / 2)))
    this.disc.position.copy(camera.position).addScaledVector(this.sunWay, far * 0.98)
    this.disc.scale.setScalar(far * Math.tan(THREE.MathUtils.degToRad(SUN_WIDE / 2)))
    this.disc.lookAt(camera.position)
    this.glow.position.copy(camera.position).addScaledVector(this.sunWay, far * 0.5)
    this.glow.scale.setScalar(far * 0.5 * 0.62)

    let open = 1
    for (let t = 40; t < 34000 && open > 0; t *= 1.09) {
      const x = camera.position.x + this.sunWay.x * t
      const z = camera.position.z + this.sunWay.z * t
      if (Math.abs(x) > 36000 || Math.abs(z) > 36000) break
      open = Math.min(open, 0.5 + (camera.position.y + this.sunWay.y * t - ground.y(x, z)) / (t * 0.0093))
    }
    this.seen = THREE.MathUtils.clamp(open, 0, 1)
    this.glow.material.opacity = this.seen * (bright > 0.5 ? 0.55 : 0.9)
    this.stars.material.uniforms.power.value = 0.75 - 0.35 * this.seen
  }
}
