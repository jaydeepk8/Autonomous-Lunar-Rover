export const LEVELS = {
  low: { name: 'Low', ratio: 1, pixels: 1.1e6, detail: 1.3, shadows: 0, fine: false, samples: 0, glow: false, ground: false },
  medium: { name: 'Medium', ratio: 1.25, pixels: 2.4e6, detail: 1.8, shadows: 14, fine: true, samples: 0, glow: true, ground: true },
  high: { name: 'High', ratio: 2, pixels: 5.2e6, detail: 2.4, shadows: 32, fine: true, samples: 4, glow: true, ground: true },
}
export const ORDER = ['low', 'medium', 'high']

const KEY = 'graphics'

export function savedLevel() {
  try {
    const v = localStorage.getItem(KEY)
    return v in LEVELS ? v : 'auto'
  } catch {
    return 'auto'
  }
}

export function saveLevel(v) {
  try {
    localStorage.setItem(KEY, v)
  } catch {
    // private window
  }
}

export function findLevel() {
  const c = document.createElement('canvas')
  const gl = c.getContext('webgl2')
  if (!gl) return null
  const ext = gl.getExtension('WEBGL_debug_renderer_info')
  const name = String(gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER) || '').toLowerCase()
  const small = gl.getParameter(gl.MAX_TEXTURE_SIZE) < 4096
  gl.getExtension('WEBGL_lose_context')?.loseContext()
  const phone = /android|iphone|ipad|mobile/i.test(navigator.userAgent) || (navigator.maxTouchPoints > 2 && /mac/i.test(navigator.platform))
  if (small || phone || /swiftshader|llvmpipe|basic render|software|mali|adreno|powervr/.test(name)) return 'low'
  if (/rtx|radeon rx|radeon pro|quadro|apple m\d|arc\W+[ab]\d|gtx 1[0-9]{3}/.test(name)) return 'high'
  if (/geforce|nvidia|radeon|iris|arc|apple/.test(name)) return 'medium'
  return (navigator.hardwareConcurrency || 4) >= 8 ? 'medium' : 'low'
}
