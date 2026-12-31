export const slopeVertex = /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}`

export const slopeFragment = /* glsl */ `
precision highp float;
uniform highp sampler2D map;
uniform float cell;
varying vec2 vUv;
float z(vec2 d) {
  ivec2 n = textureSize(map, 0);
  return texelFetch(map, clamp(ivec2(vUv * vec2(n)) + ivec2(d), ivec2(0), n - 1), 0).r;
}
void main() {
  float a = z(vec2(-1, -1)), b = z(vec2(0, -1)), c = z(vec2(1, -1));
  float d = z(vec2(-1, 0)), f = z(vec2(1, 0));
  float g = z(vec2(-1, 1)), h = z(vec2(0, 1)), i = z(vec2(1, 1));
  gl_FragColor = vec4((c + 2.0 * f + i - a - 2.0 * d - g), (g + 2.0 * h + i - a - 2.0 * b - c), 0.0, 8.0 * cell) / (8.0 * cell);
}`

const heights = /* glsl */ `
uniform highp sampler2D heightMap;
uniform vec4 heightAt;
float heightOf(vec2 uv, float level) {
#ifdef BY_HAND
  int k = int(level + 0.5);
  ivec2 n = textureSize(heightMap, k);
  vec2 q = clamp(uv * vec2(n) - 0.5, vec2(0.0), vec2(n) - 1.001);
  ivec2 i = ivec2(q);
  vec2 f = q - vec2(i);
  ivec2 m = n - 1;
  return mix(mix(texelFetch(heightMap, i, k).r, texelFetch(heightMap, min(i + ivec2(1, 0), m), k).r, f.x),
             mix(texelFetch(heightMap, min(i + ivec2(0, 1), m), k).r, texelFetch(heightMap, min(i + 1, m), k).r, f.x), f.y);
#else
  return textureLod(heightMap, uv, level).r;
#endif
}`

export const groundVertex = /* glsl */ `
precision highp float;
${heights}
attribute float skirt;
attribute vec4 tile;
uniform float moonRadius;
varying vec3 vPos;
varying vec2 vMap;
void main() {
  vec2 p = tile.xy + position.xz * tile.z;
  vec2 uv = (p - heightAt.xy) * heightAt.zw;
  float h = heightOf(uv, tile.w);
  h -= dot(p, p) / (2.0 * moonRadius) + skirt * (tile.z * 0.04 + 8.0);
  vPos = vec3(p.x, h, p.y);
  vMap = uv;
  gl_Position = projectionMatrix * viewMatrix * vec4(vPos, 1.0);
}`

const noise = /* glsl */ `
vec3 hash3(vec2 p) {
  uvec2 q = uvec2(ivec2(p)) * uvec2(1597334673u, 3812015801u);
  uint n = (q.x ^ q.y) * 1597334673u;
  uvec3 k = uvec3(n, n * 16807u, n * 48271u);
  k ^= k >> 16u;
  return vec3(k * uvec3(2654435761u)) / 4294967295.0;
}
vec3 bumps(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  vec2 du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
  float a = hash3(i).x, b = hash3(i + vec2(1, 0)).x, c = hash3(i + vec2(0, 1)).x, d = hash3(i + vec2(1, 1)).x;
  float k = a - b - c + d;
  return vec3(a + (b - a) * u.x + (c - a) * u.y + k * u.x * u.y,
              du * vec2(b - a + k * u.y, c - a + k * u.x));
}
vec2 pits(vec2 p, float size, float seed) {
  vec2 q = p / size + seed * vec2(17.3, 9.1);
  vec2 cell = floor(q);
  vec3 h = hash3(cell + seed * 101.0);
  if (h.z > 0.55) return vec2(0.0);
  float r = mix(0.10, 0.44, h.x * h.x);
  vec2 at = (fract(h.xy * 7.13 + h.z) - 0.5) * (1.0 - 2.0 * r);
  vec2 d = fract(q) - 0.5 - at;
  float s = length(d) / r;
  if (s > 1.9) return vec2(0.0);
  float fresh = 0.04 + 0.15 * h.y * h.y;
  float wall = s < 1.0 ? 4.0 * fresh * s * smoothstep(1.0, 0.82, s) : 0.0;
  float rim = -1.5 * fresh * smoothstep(0.9, 1.08, s) * smoothstep(1.9, 1.1, s);
  return d / max(length(d), 1e-4) * (wall + rim);
}`

export const groundFragment = /* glsl */ `
precision highp float;
precision highp sampler2DArray;
uniform sampler2D slopeMap;
uniform sampler2DArray horizonMap;
uniform vec4 horizonAt;
uniform float horizonLayers;
uniform vec2 mapMiddle;
uniform float moonRadius;
uniform float disc;
uniform vec2 sun;
uniform float sunPower;
uniform float bright;
uniform float showNever;
uniform float showSteep;
uniform sampler2D marks;
uniform float edge;
varying vec3 vPos;
varying vec2 vMap;
${heights}
${noise}

float topAt(vec2 uv) {
  float x = sun.y / 360.0 * horizonLayers;
  float k = floor(x);
  float a = texture(horizonMap, vec3(uv, mod(k, horizonLayers))).r;
  float b = texture(horizonMap, vec3(uv, mod(k + 1.0, horizonLayers))).r;
  return mix(a, b, x - k);
}

#if SHADOW_STEPS > 0
float nearShadow(vec3 at, vec3 L, float far) {
  float open = 1.0;
  float t = SHADOW_FROM;
  float rise = L.y / length(L.xz);
  vec2 way = normalize(L.xz);
  float lift = SHADOW_FROM * 0.05 + far * 0.0012;
  for (int i = 0; i < SHADOW_STEPS; i++) {
    vec2 p = at.xz + way * t;
    float h = heightOf((p - heightAt.xy) * heightAt.zw, t < 15.0 * SHADOW_FROM ? 0.0 : 1.0);
    float gap = at.y + lift + rise * t - h;
    open = min(open, 0.5 + gap / (t * 0.0091 + 0.5));
    if (open <= 0.0) return 0.0;
    t *= SHADOW_GROW;
  }
  return smoothstep(0.0, 1.0, clamp(open, 0.0, 1.0));
}
#endif

void main() {
  vec2 p = vPos.xz;
#ifdef AROUND
  if (abs(p.x) < edge && abs(p.y) < edge) discard;
#endif
  vec3 toEye = cameraPosition - vPos;
  float far = length(toEye);
  vec3 V = toEye / far;
  vec2 slope = texture(slopeMap, vMap).rg;
  float pixel = max(length(dFdx(p)), length(dFdy(p)));
  float rough = 0.055;
  vec2 fine = vec2(0.0);
  float spots = 0.0;
#ifndef AROUND
  float near = smoothstep(9.0, 1.5, pixel);
  if (near > 0.0) {
    float w;
    w = smoothstep(7.0, 2.0, pixel);
    fine += w * (0.85 * pits(p, 27.0, 1.0) + 0.8 * pits(p + 9.7, 19.0, 2.0));
#ifdef FINE
    w = smoothstep(3.0, 0.8, pixel);
    if (w > 0.0) fine += w * (pits(p, 9.0, 3.0) + pits(p + 3.1, 6.3, 4.0) + 0.05 * bumps(p / 5.0).yz);
    w = smoothstep(0.9, 0.25, pixel);
    if (w > 0.0) fine += w * (pits(p, 2.9, 5.0) + pits(p + 1.3, 1.9, 6.0) + 0.07 * bumps(p / 1.3).yz);
    w = smoothstep(0.22, 0.06, pixel);
    if (w > 0.0) fine += w * (pits(p, 0.8, 7.0) + 0.10 * bumps(p / 0.31).yz + 0.10 * bumps(p / 0.11).yz);
#endif
    fine *= near;
  }
#endif
  slope += fine;
  vec3 N = normalize(vec3(-slope.x, 1.0, -slope.y));

  float a = radians(sun.y);
  vec2 onMap = vec2(mapMiddle.x + p.x, mapMiddle.y - p.y);
  float e = sun.x + degrees((onMap.x * sin(a) - onMap.y * cos(a)) / moonRadius);
  float er = radians(e);
  vec3 L = vec3(sin(a) * cos(er), sin(er), cos(a) * cos(er));
  vec2 huv = (p - horizonAt.xy) * horizonAt.zw;
  float open = smoothstep(0.0, 1.0, clamp((e + disc - topAt(huv)) / (2.0 * disc), 0.0, 1.0));
#if SHADOW_STEPS > 0
  if (open > 0.0) open *= nearShadow(vec3(p.x, heightOf(vMap, 0.0), p.y), L, far);
#endif

  float nl = dot(N, L);
  float mu0 = 0.5 * (nl + sqrt(nl * nl + rough * rough));
  float mu = max(dot(N, V), 0.06);
  float g = acos(clamp(dot(L, V), -1.0, 1.0));
  float surge = 1.0 + 0.55 * exp(-g * 7.0) + 0.25 * (1.0 - g / 3.14159);
  float shade = mix(mu0, 0.95 * mu0 / (mu0 + mu), 0.55) * surge;

  float tone = 0.5 * bumps(p / 2100.0).x + 0.3 * bumps(p / 640.0 + 7.0).x + 0.2 * bumps(p / 170.0 + 3.0).x;
  float steep = length(slope);
  vec3 dust = vec3(0.560, 0.535, 0.500) * (0.80 + 0.36 * tone);
  dust *= 1.0 + 0.35 * smoothstep(0.25, 0.75, steep);
  if (pixel < 1.2) dust *= 1.0 + 0.16 * (bumps(p / 0.23).x - 0.5) * smoothstep(1.2, 0.2, pixel);

  vec3 light = vec3(1.0, 0.965, 0.91) * sunPower * shade * open;
  vec3 back = normalize(vec3(-L.x, 0.55, -L.z));
  float fill = 0.30 * N.y * N.y + 0.70 * pow(max(dot(N, back) * 0.5 + 0.5, 0.0), 3.0);
  light += vec3(0.054, 0.058, 0.066) * fill * (1.0 - 0.6 * bright);
  vec3 key = normalize(vec3(-0.62, 0.62, -0.48));
  light += bright * (vec3(0.29, 0.33, 0.40) * pow(max(dot(N, key), 0.0), 1.35) + vec3(0.018, 0.021, 0.028));
  vec3 color = dust * light;

#ifndef AROUND
  vec2 tag = texture(marks, huv).rg;
  float line = fwidth(tag.x) * 0.9 + 0.02;
  float never = smoothstep(0.5 - line, 0.5 + line, tag.x);
  float rim = never * (1.0 - smoothstep(0.5 + line, 0.5 + line * 3.0, tag.x));
  color = mix(color, color * vec3(0.62, 0.82, 1.38) + vec3(0.004, 0.014, 0.042), showNever * never);
  color += showNever * rim * vec3(0.05, 0.15, 0.40);
  float cannot = smoothstep(0.5 - fwidth(tag.y), 0.5 + fwidth(tag.y), tag.y);
  float stripe = smoothstep(0.35, 0.5, abs(fract((p.x + p.y) / max(pixel * 11.0, 1.0)) - 0.5) * 2.0);
  color = mix(color, color * vec3(1.25, 0.62, 0.45) + vec3(0.050, 0.011, 0.004) * (0.5 + stripe), showSteep * cannot * 0.85);
#endif
  gl_FragColor = vec4(color, 1.0);
}`

export const earthVertex = /* glsl */ `
varying vec3 vN;
varying vec3 vP;
void main() {
  vN = normalize(mat3(modelMatrix) * normal);
  vec4 w = modelMatrix * vec4(position, 1.0);
  vP = w.xyz;
  gl_Position = projectionMatrix * viewMatrix * w;
}`

export const earthFragment = /* glsl */ `
precision highp float;
uniform vec3 sunWay;
varying vec3 vN;
varying vec3 vP;
float h(vec3 p) { p = fract(p * 0.3183 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float n(vec3 x) {
  vec3 i = floor(x), f = fract(x);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(h(i), h(i + vec3(1,0,0)), f.x), mix(h(i + vec3(0,1,0)), h(i + vec3(1,1,0)), f.x), f.y),
             mix(mix(h(i + vec3(0,0,1)), h(i + vec3(1,0,1)), f.x), mix(h(i + vec3(0,1,1)), h(i + vec3(1,1,1)), f.x), f.y), f.z);
}
float fbm(vec3 p) { float s = 0.0, a = 0.5; for (int i = 0; i < 6; i++) { s += a * n(p); p = p * 2.03 + 1.7; a *= 0.5; } return s; }
void main() {
  vec3 N = normalize(vN), V = normalize(cameraPosition - vP);
  float land = smoothstep(0.50, 0.55, fbm(N * 2.1 + 4.0));
  vec3 color = mix(vec3(0.012, 0.045, 0.13), mix(vec3(0.07, 0.11, 0.035), vec3(0.24, 0.17, 0.09), n(N * 5.0)), land);
  color = mix(color, vec3(0.75), smoothstep(0.80, 0.9, abs(N.y)));
  float cloud = smoothstep(0.47, 0.72, fbm(N * vec3(3.0, 6.0, 3.0) + fbm(N * 4.0) * 1.6));
  color = mix(color, vec3(0.86), cloud * 0.9);
  float day = smoothstep(-0.08, 0.22, dot(N, sunWay)) * max(dot(N, sunWay) + 0.1, 0.0);
  float rim = pow(1.0 - max(dot(N, V), 0.0), 2.6);
  gl_FragColor = vec4((color + vec3(0.12, 0.30, 0.75) * rim * 1.2) * day * 1.6, 1.0);
}`
