import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import {
  BloomEffect, EffectComposer, EffectPass, NoiseEffect, BlendFunction, RenderPass, SMAAEffect, ToneMappingEffect, ToneMappingMode,
  VignetteEffect,
} from 'postprocessing'
import { Ground } from './ground.js'
import { LEVELS, ORDER } from './levels.js'
import { Path } from './path.js'
import { Sky } from './sky.js'

const smooth = (t) => t * t * t * (t * (6 * t - 15) + 10)

export class Engine {
  constructor(canvas, site, light, level, onLevel) {
    this.light = light
    this.level = level
    this.onLevel = onLevel
    const renderer = new THREE.WebGLRenderer({ canvas, powerPreference: 'high-performance', antialias: false, stencil: false, depth: false })
    const { extensions } = renderer
    if (!extensions.has('EXT_color_buffer_float') && !extensions.has('EXT_color_buffer_half_float')) {
      throw new Error('This graphics chip is too old to draw the ground.')
    }
    const byHand = !extensions.has('OES_texture_float_linear')
    renderer.toneMapping = THREE.NoToneMapping
    renderer.toneMappingExposure = 1
    this.renderer = renderer
    this.shrink = 1
    this.scene = new THREE.Scene()
    this.scene.background = new THREE.Color(0, 0, 0)
    this.camera = new THREE.PerspectiveCamera(38, 1, 5, 90000)
    this.ground = new Ground(renderer, site, light, LEVELS[level], byHand)
    this.sky = new Sky()
    this.path = new Path(this.ground)
    this.scene.add(this.ground.group, this.sky.group, this.path.group)

    const controls = new OrbitControls(this.camera, canvas)
    controls.enableDamping = true
    controls.dampingFactor = 0.07
    controls.screenSpacePanning = false
    controls.zoomToCursor = true
    controls.minDistance = 60
    controls.maxDistance = 30000
    controls.maxPolarAngle = Math.PI * 0.497
    controls.rotateSpeed = 0.55
    controls.addEventListener('change', () => this.wake())
    controls.addEventListener('start', () => { this.trip = null })
    this.controls = controls

    this.makeComposer()

    this.hour = 0
    this.bright = this.brightWant = 0
    this.awake = 10
    this.labels = []
    this.clock = performance.now()
    this.slow = 0
    this.resize()
    this.watch = new ResizeObserver(() => this.resize())
    this.watch.observe(canvas.parentElement)
    this.view('low', 0)
    this.frame = this.frame.bind(this)
    this.running = requestAnimationFrame(this.frame)
  }

  makeComposer() {
    const level = LEVELS[this.level]
    this.composer?.dispose()
    const composer = new EffectComposer(this.renderer, { frameBufferType: THREE.HalfFloatType, multisampling: level.samples })
    composer.addPass(new RenderPass(this.scene, this.camera))
    const effects = [new ToneMappingEffect({ mode: ToneMappingMode.ACES_FILMIC }), new VignetteEffect({ offset: 0.28, darkness: 0.55 })]
    if (level.glow) {
      const grain = new NoiseEffect({ blendFunction: BlendFunction.OVERLAY, premultiply: false })
      grain.blendMode.opacity.value = 0.07
      effects.unshift(new BloomEffect({ mipmapBlur: true, intensity: 0.75, luminanceThreshold: 1.05, luminanceSmoothing: 0.35, radius: 0.72 }))
      effects.push(grain)
    }
    composer.addPass(new EffectPass(this.camera, ...effects))
    if (level.glow) composer.addPass(new EffectPass(this.camera, new SMAAEffect()))
    this.composer = composer
  }

  setLevel(name) {
    if (name === this.level) return
    this.level = name
    this.shrink = 1
    this.slow = 0
    this.ground.setLevel(LEVELS[name])
    this.makeComposer()
    this.resize()
  }

  wake() {
    this.awake = 4
  }

  resize() {
    const box = this.renderer.domElement.parentElement.getBoundingClientRect()
    this.wide = Math.max(box.width, 1)
    this.high = Math.max(box.height, 1)
    const { ratio, pixels } = LEVELS[this.level]
    const most = Math.sqrt(pixels / (this.wide * this.high))
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, ratio, most) * (this.sharp ? 1 : this.shrink))
    this.composer.setSize(this.wide, this.high)
    this.camera.aspect = this.wide / this.high
    this.camera.updateProjectionMatrix()
    const size = this.renderer.getDrawingBufferSize(new THREE.Vector2())
    this.path.lines.forEach((l) => l.material.resolution.set(this.wide, this.high))
    this.sky.stars.material.uniforms.ratio.value = size.y / 1000
    this.wake()
  }

  setHour(hour) {
    this.hour = hour
    this.wake()
  }

  setLook({ bright, never, steep }) {
    this.brightWant = bright ? 1 : 0
    this.ground.shared.showNever.value = never ? 1 : 0
    this.ground.shared.showSteep.value = steep ? 1 : 0
    this.wake()
  }

  showPath(track) {
    this.path.show(track)
    this.wake()
  }

  fly(to, eye, seconds = 2.6) {
    const target = new THREE.Vector3(to[0], this.ground.y(to[0], to[1]), to[1])
    const place = new THREE.Vector3(...eye).add(target)
    place.y = Math.max(place.y, this.ground.y(place.x, place.z) + 25)
    if (seconds <= 0 || matchMedia('(prefers-reduced-motion: reduce)').matches) {
      this.camera.position.copy(place)
      this.controls.target.copy(target)
      this.controls.update()
      this.trip = null
    } else {
      this.trip = { t: 0, seconds, from: this.camera.position.clone(), look: this.controls.target.clone(), place, target }
    }
    this.wake()
  }

  view(name, seconds) {
    const sun = this.light.at(this.hour)
    const a = (sun.way * Math.PI) / 180
    if (name === 'top') this.fly([0, 0], [0, 23500, 60], seconds)
    else if (name === 'whole') this.fly([0, 600], [Math.sin(a + 2.0) * 15500, 9800, Math.cos(a + 2.0) * 15500], seconds)
    else {
      const to = this.highest()
      this.fly(to, [900, 620, 4300], seconds)
    }
  }

  highest() {
    const { site } = this.ground
    const sun = this.light.at(this.hour)
    let best = [0, 0]
    let top = -Infinity
    const [rows, cols] = site.cells
    for (let r = Math.round(rows * 0.22); r < rows * 0.78; r += 4) {
      for (let c = Math.round(cols * 0.22); c < cols * 0.78; c += 4) {
        const x = site.x0 + c * site.cell
        const z = -(site.y0 - r * site.cell)
        const h = this.ground.height(x, z)
        if (h > top && this.light.share(r, c, sun) > 0.5) {
          top = h
          best = [x, z]
        }
      }
    }
    return best
  }

  pick(x, y) {
    const v = new THREE.Vector2((x / this.wide) * 2 - 1, 1 - (y / this.high) * 2)
    const ray = new THREE.Raycaster()
    ray.setFromCamera(v, this.camera)
    const p = this.ground.hit(ray.ray.origin, ray.ray.direction)
    if (!p || !this.ground.inside(p.x, p.z)) return null
    const { site } = this.ground
    const c = Math.min(Math.max(Math.round((p.x - site.x0) / site.cell), 0), site.cells[1] - 1)
    const r = Math.min(Math.max(Math.round((p.z + site.y0) / site.cell), 0), site.cells[0] - 1)
    return {
      height: this.ground.height(p.x, p.z), slope: this.ground.slope(p.x, p.z),
      lit: this.light.share(r, c, this.light.at(this.hour)) > 0, never: this.light.never[r * site.cells[1] + c] === 1,
    }
  }

  setLabels(list) {
    this.labels = list
    this.wake()
  }

  moveLabels() {
    const v = new THREE.Vector3()
    for (const { x, z, el } of this.labels) {
      if (!el) continue
      const y = this.ground.y(x, z) + 3
      v.set(x, y, z)
      const far = v.distanceTo(this.camera.position)
      const way = v.clone().sub(this.camera.position).normalize()
      const block = this.ground.hit(this.camera.position, way, far * 0.985)
      v.project(this.camera)
      const out = v.z > 1 || Math.abs(v.x) > 1.05 || Math.abs(v.y) > 1.05
      el.style.visibility = out ? 'hidden' : 'visible'
      el.style.opacity = block && block.distanceTo(this.camera.position) < far * 0.97 ? 0.35 : 1
      el.style.transform = `translate(${((v.x + 1) / 2) * this.wide}px, ${((1 - v.y) / 2) * this.high}px)`
    }
  }

  frame(now) {
    this.running = requestAnimationFrame(this.frame)
    const dt = Math.min((now - this.clock) / 1000, 0.1)
    this.clock = now
    if (this.trip) {
      const m = this.trip
      m.t = Math.min(m.t + dt / m.seconds, 1)
      const s = smooth(m.t)
      this.camera.position.lerpVectors(m.from, m.place, s)
      this.controls.target.lerpVectors(m.look, m.target, s)
      if (m.t >= 1) this.trip = null
      this.wake()
    }
    this.controls.update()
    if (Math.abs(this.brightWant - this.bright) > 0.002) {
      this.bright += (this.brightWant - this.bright) * Math.min(dt * 6, 1)
      this.wake()
    } else this.bright = this.brightWant
    if (this.awake <= 0) {
      if (this.shrink < 1 && !this.sharp && now - this.moved > 350) this.still()
      return
    }
    if (this.sharp) {
      this.sharp = false
      this.resize()
    }
    this.awake--
    this.moved = now
    this.draw()
    this.keepFast(dt)
  }

  draw() {
    const { camera, ground, controls } = this
    const floor = ground.y(controls.target.x, controls.target.z)
    if (!this.trip) {
      const lift = (floor - controls.target.y) * 0.25
      controls.target.y += lift
      camera.position.y += lift
      if (Math.abs(lift) > 0.05) this.wake()
    }
    const low = ground.y(camera.position.x, camera.position.z) + 6
    if (camera.position.y < low) camera.position.y = low
    const high = camera.position.y - ground.y(camera.position.x, camera.position.z)
    camera.near = THREE.MathUtils.clamp(high * 0.12, 0.6, 400)
    camera.updateProjectionMatrix()
    camera.updateMatrixWorld()

    const sun = this.light.at(this.hour)
    ground.shared.sun.value.set(sun.height, sun.way)
    ground.shared.bright.value = this.bright
    ground.update(camera)
    this.sky.update(camera, ground, sun, this.bright)
    this.moveLabels()
    this.composer.render()
  }

  still() {
    this.sharp = true
    this.resize()
    this.awake = 0
    this.draw()
    this.awake = 0
  }

  keepFast(dt) {
    this.slow = dt > 0.036 ? this.slow + (dt > 0.08 ? 3 : 1) : Math.max(this.slow - 2, 0)
    if (this.slow < 45) return
    this.slow = 0
    if (this.shrink > 0.75) {
      this.shrink *= 0.84
      this.resize()
    } else if (this.onLevel && this.level !== 'low') this.onLevel(ORDER[ORDER.indexOf(this.level) - 1])
    else if (this.shrink > 0.5) {
      this.shrink *= 0.84
      this.resize()
    }
  }

  dispose() {
    cancelAnimationFrame(this.running)
    this.watch.disconnect()
    this.controls.dispose()
    this.scene.traverse((o) => {
      o.geometry?.dispose()
      for (const u of Object.values(o.material?.uniforms ?? {})) u.value?.isTexture && u.value.dispose()
      o.material?.dispose()
    })
    this.composer.dispose()
    this.renderer.dispose()
  }
}
