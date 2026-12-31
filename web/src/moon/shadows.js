import * as THREE from 'three'
import { rockVertex } from './shaders.js'

const SIZE = { low: 1024, medium: 2048, high: 3072 }

function depthTarget(w, h) {
  const t = new THREE.WebGLRenderTarget(w, h, { depthBuffer: true, generateMipmaps: false, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter })
  t.depthTexture = new THREE.DepthTexture(w, h, THREE.UnsignedIntType)
  t.depthTexture.minFilter = t.depthTexture.magFilter = THREE.NearestFilter
  return t
}

export class Shadows {
  constructor(ground, level) {
    this.ground = ground
    const n = SIZE[level]
    this.sun = depthTarget(n, n / 2)
    this.lamp = level === 'low' ? null : depthTarget(1024, 1024)
    this.sunEye = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1)
    this.lampEye = new THREE.PerspectiveCamera(86, 1, 0.25, 60)
    this.plain = new THREE.MeshBasicMaterial({ colorWrite: false, side: THREE.DoubleSide })
    this.rock = new THREE.ShaderMaterial({
      vertexShader: rockVertex, fragmentShader: 'void main() { gl_FragColor = vec4(1.0); }', colorWrite: false, side: THREE.DoubleSide,
      uniforms: { moonRadius: ground.shared.moonRadius },
    })
    this.scene = new THREE.Scene()
    ground.shared.sunDepth.value = this.sun.depthTexture
    ground.shared.lampDepth.value = this.lamp?.depthTexture ?? null
  }

  render(renderer, way, middle, wide, rover, rocks, lamps) {
    const { shared } = this.ground
    const lit = way.y > 0
    const swap = []
    const change = (o, m) => o.traverse((v) => {
      if (!v.isMesh) return
      swap.push([v, v.material])
      v.material = m
    })
    change(rocks.group, this.rock)
    change(rover.group, this.plain)
    const homes = [rocks.group.parent, rover.group.parent]
    this.scene.add(rocks.group, rover.group)
    if (lit) {
      const e = this.sunEye
      e.left = -wide
      e.right = wide
      e.top = wide / 2
      e.bottom = -wide / 2
      e.near = 0
      e.far = 420
      e.position.copy(middle).addScaledVector(way, 260)
      e.lookAt(middle)
      e.updateProjectionMatrix()
      e.updateMatrixWorld()
      renderer.setRenderTarget(this.sun)
      renderer.clear()
      renderer.render(this.scene, e)
      shared.sunView.value.multiplyMatrices(e.projectionMatrix, e.matrixWorldInverse)
    }
    shared.sunDepthOn.value = lit ? 1 : 0
    if (lamps && this.lamp) {
      const e = this.lampEye
      e.position.copy(rover.spot)
      e.lookAt(rover.spot.clone().add(rover.look))
      e.updateMatrixWorld()
      rover.group.visible = false
      renderer.setRenderTarget(this.lamp)
      renderer.clear()
      renderer.render(this.scene, e)
      rover.group.visible = true
      shared.lampView.value.multiplyMatrices(e.projectionMatrix, e.matrixWorldInverse)
    }
    shared.lampDepthOn.value = lamps && this.lamp ? 1 : 0
    renderer.setRenderTarget(null)
    homes[0].add(rocks.group)
    homes[1].add(rover.group)
    swap.forEach(([o, m]) => { o.material = m })
  }

  dispose() {
    const { shared } = this.ground
    shared.sunDepthOn.value = shared.lampDepthOn.value = 0
    shared.sunDepth.value = shared.lampDepth.value = null
    this.sun.depthTexture.dispose()
    this.sun.dispose()
    this.lamp?.depthTexture.dispose()
    this.lamp?.dispose()
    this.plain.dispose()
    this.rock.dispose()
  }
}
