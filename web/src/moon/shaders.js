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
varying float vFlat;
void main() {
  vec2 p = tile.xy + position.xz * tile.z;
  vec2 uv = (p - heightAt.xy) * heightAt.zw;
  float h = heightOf(uv, tile.w);
  vFlat = h;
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
  vec2 b = smoothstep(vec2(0.5), vec2(0.40), abs(fract(q) - 0.5));
  return d / max(length(d), 1e-4) * (wall + rim) * b.x * b.y;
}`

const light = /* glsl */ `
precision highp sampler2DArray;
uniform sampler2DArray horizonMap;
uniform vec4 horizonAt;
uniform float horizonLayers;
uniform vec2 mapMiddle;
uniform float moonRadius;
uniform float disc;
uniform vec2 sun;
uniform float sunPower;
uniform float bright;
uniform highp sampler2D sunDepth;
uniform mat4 sunView;
uniform float sunDepthOn;
uniform highp sampler2D lampDepth;
uniform mat4 lampView;
uniform float lampDepthOn;
uniform vec3 lampAt;
uniform vec3 lampWay;
uniform float lampOn;
uniform vec4 rover;
uniform float dusk;

const vec3 SUN = vec3(1.0, 0.965, 0.91);
const vec3 LAMP = vec3(0.90, 0.96, 1.0);

float topAt(vec2 uv) {
  float x = sun.y / 360.0 * horizonLayers;
  float k = floor(x);
  float a = texture(horizonMap, vec3(uv, mod(k, horizonLayers))).r;
  float b = texture(horizonMap, vec3(uv, mod(k + 1.0, horizonLayers))).r;
  return mix(a, b, x - k);
}

vec3 sunWay(vec2 p, out float e) {
  float a = radians(sun.y);
  e = sun.x + degrees(((mapMiddle.x + p.x) * sin(a) - (mapMiddle.y - p.y) * cos(a)) / moonRadius);
  float r = radians(e);
  return vec3(sin(a) * cos(r), sin(r), cos(a) * cos(r));
}

float sunShare(vec2 p, float e) {
  return smoothstep(0.0, 1.0, clamp((e + disc - topAt((p - horizonAt.xy) * horizonAt.zw)) / (2.0 * disc), 0.0, 1.0));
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
    open = min(open, 0.5 + (at.y + lift + rise * t - h) / (t * 0.0091 + 0.5));
    if (open <= 0.0) break;
    t *= SHADOW_GROW;
  }
  return max(smoothstep(0.0, 1.0, clamp(open, 0.0, 1.0)), rover.w * smoothstep(rover.z, rover.z * 0.4, distance(at.xz, rover.xy)));
}
#endif

float clearOf(highp sampler2D map, vec3 q, float bias) {
  vec2 d = 1.0 / vec2(textureSize(map, 0));
  float s = 0.0;
  for (int i = -1; i <= 1; i++)
    for (int j = -1; j <= 1; j++) s += step(q.z - bias, textureLod(map, q.xy + vec2(i, j) * d * 1.1, 0.0).r);
  return s / 9.0;
}

float sunClear(vec3 p) {
  if (sunDepthOn < 0.5) return 1.0;
  vec3 q = (sunView * vec4(p, 1.0)).xyz * 0.5 + 0.5;
  if (any(lessThan(q, vec3(0.002))) || any(greaterThan(q, vec3(0.998)))) return 1.0;
  vec2 rim = smoothstep(0.5, 0.42, abs(q.xy - 0.5));
  return mix(1.0, clearOf(sunDepth, q, 0.0004), rim.x * rim.y);
}

float lampLight(vec3 p, vec3 N) {
  if (lampOn < 0.01) return 0.0;
  vec3 d = p - lampAt;
  float r = length(d);
  d /= r;
  float cone = smoothstep(0.72, 0.96, dot(d, lampWay));
  float e = lampOn * cone * max(dot(N, -d) * 0.85 + 0.15, 0.0) * 2.4 / (1.0 + 0.085 * r * r);
  if (e < 0.001 || lampDepthOn < 0.5) return e;
  vec4 c = lampView * vec4(p, 1.0);
  vec3 q = c.xyz / c.w * 0.5 + 0.5;
  if (c.w <= 0.0 || any(lessThan(q.xy, vec2(0.0))) || any(greaterThan(q.xy, vec2(1.0)))) return e;
  return e * clearOf(lampDepth, q, 0.00035 + 0.0006 / r);
}

vec3 dustLight(vec3 pos, vec3 N, vec3 V, vec3 L, float open, float rough) {
  float nl = dot(N, L);
  float mu0 = 0.5 * (nl + sqrt(nl * nl + rough * rough));
  float mu = max(dot(N, V), 0.06);
  float g = acos(clamp(dot(L, V), -1.0, 1.0));
  float surge = 1.0 + 0.55 * exp(-g * 7.0) + 0.25 * (1.0 - g / 3.14159);
  vec3 sum = SUN * sunPower * open * surge * mix(mu0, 0.95 * mu0 / (mu0 + mu), 0.55);
  vec3 back = normalize(vec3(-L.x, 0.55, -L.z));
  float fill = 0.30 * N.y * N.y + 0.70 * pow(max(dot(N, back) * 0.5 + 0.5, 0.0), 3.0);
  sum += vec3(0.054, 0.058, 0.066) * fill * (1.0 - 0.6 * bright) * (1.0 + 0.8 * dusk);
  vec3 key = normalize(vec3(-0.62, 0.62, -0.48));
  sum += bright * (vec3(0.29, 0.33, 0.40) * pow(max(dot(N, key), 0.0), 1.35) + vec3(0.018, 0.021, 0.028));
  return sum + LAMP * lampLight(pos, N);
}

vec3 dustTone(vec2 p) {
  float tone = 0.5 * bumps(p / 2100.0).x + 0.3 * bumps(p / 640.0 + 7.0).x + 0.2 * bumps(p / 170.0 + 3.0).x;
  return vec3(0.560, 0.535, 0.500) * (0.80 + 0.36 * tone);
}`

export const groundFragment = /* glsl */ `
precision highp float;
#ifdef TILE
varying vec2 vSlope;
#else
uniform sampler2D slopeMap;
#endif
uniform float showNever;
uniform float showSteep;
uniform float showPlaces;
uniform sampler2D marks;
uniform float edge;
uniform highp sampler2D cover;
uniform vec4 coverAt;
uniform float coverOn;
varying vec3 vPos;
varying vec2 vMap;
varying float vFlat;
${heights}
${noise}
${light}

void main() {
  vec2 p = vPos.xz;
#ifdef AROUND
  if (abs(p.x) < edge && abs(p.y) < edge) discard;
#elif !defined(TILE)
  if (coverOn > 0.5) {
    vec2 c = (p - coverAt.xy) * coverAt.zw;
    if (all(greaterThan(c, vec2(0.0))) && all(lessThan(c, vec2(1.0))) && texelFetch(cover, ivec2(c * vec2(textureSize(cover, 0))), 0).r > 0.5) discard;
  }
#endif
  vec3 toEye = cameraPosition - vPos;
  float far = length(toEye);
  vec3 V = toEye / far;
#ifdef TILE
  vec2 slope = vSlope;
#else
  vec2 slope = texture(slopeMap, vMap).rg;
#endif
  float pixel = max(length(dFdx(p)), length(dFdy(p)));
  vec2 fine = vec2(0.0);
#ifndef AROUND
  float w;
#ifndef TILE
  float near = smoothstep(9.0, 1.5, pixel);
  if (near > 0.0) {
    w = smoothstep(7.0, 2.0, pixel);
    fine += w * (0.85 * pits(p, 27.0, 1.0) + 0.8 * pits(p + 9.7, 19.0, 2.0));
#ifdef FINE
    w = smoothstep(3.0, 0.8, pixel);
    if (w > 0.0) fine += w * (pits(p, 9.0, 3.0) + pits(p + 3.1, 6.3, 4.0) + 0.05 * bumps(p / 5.0).yz);
    w = smoothstep(0.9, 0.25, pixel);
    if (w > 0.0) fine += w * (pits(p, 2.9, 5.0) + pits(p + 1.3, 1.9, 6.0));
#endif
    fine *= near;
  }
#endif
  w = smoothstep(0.9, 0.25, pixel);
  if (w > 0.0) fine += w * 0.07 * bumps(p / 1.3).yz;
  w = smoothstep(0.22, 0.05, pixel);
  if (w > 0.0) fine += w * (0.8 * pits(p, 0.8, 7.0) + 0.09 * bumps(p / 0.31).yz + 0.09 * bumps(p / 0.11).yz);
#ifdef FINE
  w = smoothstep(0.04, 0.008, pixel);
  if (w > 0.0) fine += w * (0.7 * pits(p, 0.17, 8.0) + 0.14 * bumps(p / 0.037).yz + 0.13 * bumps(p / 0.013).yz);
#endif
#endif
  slope += fine;
  vec3 N = normalize(vec3(-slope.x, 1.0, -slope.y));

  float e;
  vec3 L = sunWay(p, e);
  float open = sunShare(p, e);
#if SHADOW_STEPS > 0
  if (open > 0.0) open *= nearShadow(vec3(p.x, vFlat, p.y), L, far);
#endif
#ifndef AROUND
  if (open > 0.0) open *= sunClear(vPos);
#endif

  vec3 dust = dustTone(p) * (1.0 + 0.35 * smoothstep(0.25, 0.75, length(slope)));
  if (pixel < 1.2) dust *= 1.0 + 0.16 * (bumps(p / 0.23).x - 0.5) * smoothstep(1.2, 0.2, pixel);
  if (pixel < 0.03) dust *= 1.0 + 0.22 * (bumps(p / 0.019).x - 0.5) * smoothstep(0.03, 0.006, pixel);
  vec3 color = dust * dustLight(vPos, N, V, L, open, 0.055);

#ifndef AROUND
  vec3 tag = texture(marks, (p - horizonAt.xy) * horizonAt.zw).rgb;
  float line = fwidth(tag.x) * 0.9 + 0.02;
  float never = smoothstep(0.5 - line, 0.5 + line, tag.x);
  float rim = never * (1.0 - smoothstep(0.5 + line, 0.5 + line * 3.0, tag.x));
  color = mix(color, color * vec3(0.62, 0.82, 1.38) + vec3(0.004, 0.014, 0.042), showNever * never);
  color += showNever * rim * vec3(0.05, 0.15, 0.40);
  float cannot = smoothstep(0.5 - fwidth(tag.y), 0.5 + fwidth(tag.y), tag.y);
  float stripe = smoothstep(0.35, 0.5, abs(fract((p.x + p.y) / max(pixel * 11.0, 1.0)) - 0.5) * 2.0);
  color = mix(color, color * vec3(1.25, 0.62, 0.45) + vec3(0.050, 0.011, 0.004) * (0.5 + stripe), showSteep * cannot * 0.85);
  float can = smoothstep(0.5 - fwidth(tag.z), 0.5 + fwidth(tag.z), tag.z);
  color = mix(color, mix(color * 0.30, color * vec3(1.32, 1.12, 0.80), can), showPlaces);
#else
  color *= 1.0 - 0.7 * showPlaces;
#endif
  gl_FragColor = vec4(color, 1.0);
}`

export const tileVertex = /* glsl */ `
precision highp float;
attribute vec2 slope;
uniform float moonRadius;
varying vec3 vPos;
varying vec2 vMap;
varying vec2 vSlope;
varying float vFlat;
void main() {
  vec4 w = modelMatrix * vec4(position, 1.0);
  vFlat = w.y;
  w.y -= dot(w.xz, w.xz) / (2.0 * moonRadius);
  vPos = w.xyz;
  vMap = vec2(0.0);
  vSlope = slope;
  gl_Position = projectionMatrix * viewMatrix * w;
}`

export const rockVertex = /* glsl */ `
precision highp float;
attribute vec3 at;
attribute vec3 size;
attribute vec4 turn;
varying vec3 vPos;
varying vec3 vN;
varying vec3 vLocal;
varying float vFlat;
uniform float moonRadius;
vec3 spin(vec3 v) { return v + 2.0 * cross(turn.xyz, cross(turn.xyz, v) + turn.w * v); }
void main() {
  vec3 q = spin(position);
  vec3 p = q * size.xyx * vec3(0.5, 1.0, 0.5);
  vN = normalize(spin(normal) / (size.xyx * vec3(0.5, 1.0, 0.5)));
  vLocal = position + size.z;
  vPos = at + p;
  vFlat = vPos.y;
  vPos.y -= dot(at.xz, at.xz) / (2.0 * moonRadius);
  gl_Position = projectionMatrix * viewMatrix * vec4(vPos, 1.0);
}`

export const rockFragment = /* glsl */ `
precision highp float;
varying vec3 vPos;
varying vec3 vN;
varying vec3 vLocal;
varying float vFlat;
${heights}
${noise}
${light}
void main() {
  vec3 toEye = cameraPosition - vPos;
  float far = length(toEye);
  vec3 V = toEye / far;
  vec3 N = normalize(vN);
  vec3 q = vLocal * 3.1;
  vec3 a = abs(N);
  float s = smoothstep(60.0, 8.0, far);
  vec3 b1 = a.x > a.y && a.x > a.z ? vec3(0.0, bumps(q.yz).yz) : a.y > a.z ? bumps(q.xz).yxz * vec3(1.0, 0.0, 1.0) : vec3(bumps(q.xy).yz, 0.0);
  vec3 r = vLocal * 13.0;
  vec3 b2 = a.x > a.y && a.x > a.z ? vec3(0.0, bumps(r.yz).yz) : a.y > a.z ? bumps(r.xz).yxz * vec3(1.0, 0.0, 1.0) : vec3(bumps(r.xy).yz, 0.0);
  N = normalize(N - s * (0.16 * b1 + 0.10 * b2));
  float e;
  vec3 L = sunWay(vPos.xz, e);
  float open = sunShare(vPos.xz, e);
#if SHADOW_STEPS > 0
  if (open > 0.0) open *= nearShadow(vec3(vPos.x, vFlat, vPos.z), L, far);
#endif
  if (open > 0.0) open *= sunClear(vPos + N * 0.02);
  vec3 stone = vec3(0.60, 0.58, 0.55) * (0.78 + 0.40 * bumps(q.xz + q.y).x);
  gl_FragColor = vec4(stone * dustLight(vPos, N, V, L, open, 0.09), 1.0);
}`

export const partVertex = /* glsl */ `
precision highp float;
varying vec3 vPos;
varying vec3 vN;
varying vec3 vLocal;
varying vec3 vFace;
varying vec2 vUv;
void main() {
  vec4 w = modelMatrix * vec4(position, 1.0);
  vPos = w.xyz;
  vLocal = position;
  vFace = normal;
  vUv = uv;
  vN = normalize(mat3(modelMatrix) * normal);
  gl_Position = projectionMatrix * viewMatrix * w;
}`

export const partFragment = /* glsl */ `
precision highp float;
uniform vec3 paint;
uniform float metal;
uniform float gloss;
uniform float glow;
varying vec3 vPos;
varying vec3 vN;
varying vec3 vLocal;
varying vec3 vFace;
varying vec2 vUv;
${heights}
${noise}
${light}

vec3 shine(vec3 N, vec3 V, vec3 L, vec3 F0, float a) {
  vec3 H = normalize(V + L);
  float nl = max(dot(N, L), 0.0), nv = max(dot(N, V), 0.02), nh = max(dot(N, H), 0.0);
  float a2 = a * a;
  float d = nh * nh * (a2 - 1.0) + 1.0;
  float D = a2 / (3.14159 * d * d);
  float k = a * 0.5;
  float G = 1.0 / ((nl * (1.0 - k) + k) * (nv * (1.0 - k) + k) * 4.0);
  vec3 F = F0 + (1.0 - F0) * pow(1.0 - max(dot(H, V), 0.0), 5.0);
  return D * G * F * nl;
}

void main() {
  vec3 V = normalize(cameraPosition - vPos);
  vec3 N = normalize(vN);
  vec3 color = paint;
  float a = 1.0 - gloss;
  float m = metal;
  vec3 f = abs(vFace);
  vec2 q = f.x > 0.6 ? vLocal.zy : f.y > 0.6 ? vLocal.xz : vLocal.xy;
#ifdef FOIL
  vec2 c = 0.55 * bumps(q * 9.0).yz + 0.45 * bumps(q * 23.0 + 5.0).yz + 0.2 * bumps(q * 61.0).yz;
  vec3 T = normalize(cross(N, abs(N.y) < 0.9 ? vec3(0, 1, 0) : vec3(1, 0, 0)));
  N = normalize(N + 0.20 * (T * c.x + cross(N, T) * c.y));
#endif
#ifdef CELLS
  vec2 g = vUv * vec2(CELLS);
  vec2 d = abs(fract(g) - 0.5);
  vec2 aa = fwidth(g) + 0.012;
  float gap = max(smoothstep(0.485 - aa.x, 0.485, d.x), smoothstep(0.485 - aa.y, 0.485, d.y));
  float wire = smoothstep(0.06 + aa.x * 2.0, 0.0, abs(abs(fract(g.x) - 0.5) - 0.2)) * 0.5;
  color = mix(paint * (0.85 + 0.3 * hash3(floor(g)).x), vec3(0.34), max(gap * 0.8, wire * 0.4));
#endif
#ifdef DUSTY
  float low = smoothstep(0.55, -0.25, vLocal.y) * (0.45 + 0.55 * bumps(q * 14.0).x);
  color = mix(color, vec3(0.36, 0.345, 0.325), 0.7 * low);
  a = mix(a, 0.95, low);
  m *= 1.0 - low;
#endif
  float e;
  vec3 L = sunWay(vPos.xz, e);
  float open = sunShare(vPos.xz, e);
#if SHADOW_STEPS > 0
  if (open > 0.0) open *= nearShadow(vec3(vPos.x, vPos.y + dot(vPos.xz, vPos.xz) / (2.0 * moonRadius), vPos.z), L, 10.0);
#endif
  float direct = open * sunClear(vPos + N * 0.03);
  vec3 F0 = mix(vec3(0.045), color, m);
  vec3 matte = color * (1.0 - m);
  float r2 = max(a * a, 0.02);
  vec3 sum = SUN * sunPower * direct * (0.62 * matte * max(dot(N, L), 0.0) + 0.45 * shine(N, V, L, F0, r2));
  vec3 soil = vec3(0.50, 0.48, 0.45) * (SUN * sunPower * 0.16 * open + vec3(0.085, 0.090, 0.104) + bright * vec3(0.20, 0.22, 0.26) + LAMP * lampOn * 0.10);
  vec3 sky = vec3(0.030, 0.033, 0.040) + bright * vec3(0.16, 0.18, 0.21);
  vec3 R = reflect(-V, N);
  sum += matte * mix(soil, sky, 0.5 + 0.5 * N.y) * 1.1;
  float edgeOn = pow(1.0 - max(dot(N, V), 0.0), 5.0);
  vec3 W = normalize(vec3(-L.x * 0.8 + 0.3, 0.75, -L.z * 0.8 + 0.2));
  sum += vec3(0.17, 0.18, 0.21) * (0.35 + 0.65 * dusk) * (matte * pow(max(dot(N, W) * 0.6 + 0.4, 0.0), 2.0) + 0.5 * shine(N, V, W, F0, max(r2, 0.10)));
  vec3 B = normalize(lampWay * 1.0 + vec3(0.0, -0.55, 0.0));
  sum += LAMP * lampOn * 0.22 * (matte * max(dot(N, B), 0.0) + 0.35 * shine(N, V, B, F0, max(r2, 0.2)));
  sum += (F0 + (1.0 - F0) * edgeOn * (1.0 - a)) * mix(soil * 1.5, sky, smoothstep(-0.25 - a, 0.25 + a, R.y));
  vec3 key = normalize(vec3(-0.62, 0.62, -0.48));
  sum += bright * vec3(0.34, 0.38, 0.45) * (matte * max(dot(N, key), 0.0) + 0.4 * shine(N, V, key, F0, max(r2, 0.12)));
  gl_FragColor = vec4(sum + paint * glow, 1.0);
}`

export const printVertex = /* glsl */ `
precision highp float;
attribute float along;
attribute vec2 way;
attribute vec2 slope;
attribute float side;
uniform float moonRadius;
varying vec3 vPos;
varying vec2 vSlope;
varying float vAlong;
varying float vSide;
varying float vFlat;
varying vec2 vWay;
void main() {
  vWay = way;
  vPos = position;
  vFlat = position.y;
  vPos.y -= dot(position.xz, position.xz) / (2.0 * moonRadius);
  vSlope = slope;
  vAlong = along;
  vSide = side;
  gl_Position = projectionMatrix * viewMatrix * vec4(vPos, 1.0);
}`

export const printFragment = /* glsl */ `
precision highp float;
uniform float done;
varying vec2 vWay;
varying vec3 vPos;
varying vec2 vSlope;
varying float vAlong;
varying float vSide;
varying float vFlat;
${heights}
${noise}
${light}
void main() {
  if (vAlong > done) discard;
  vec3 toEye = cameraPosition - vPos;
  float far = length(toEye);
  vec3 V = toEye / far;
  float pixel = max(fwidth(vAlong), 1e-4);
  float bar = sin(vAlong * 6.28318 / 0.0524);
  float sharp = smoothstep(0.016, 0.006, pixel);
  vec2 slope = vSlope + vWay * bar * 0.26 * sharp + 0.10 * bumps(vPos.xz / 0.05).yz * sharp;
  vec3 N = normalize(vec3(-slope.x, 1.0, -slope.y));
  float e;
  vec3 L = sunWay(vPos.xz, e);
  float open = sunShare(vPos.xz, e);
#if SHADOW_STEPS > 0
  if (open > 0.0) open *= nearShadow(vec3(vPos.x, vFlat, vPos.z), L, far);
#endif
  if (open > 0.0) open *= sunClear(vPos);
  vec3 color = dustTone(vPos.xz) * 0.70 * dustLight(vPos, N, V, L, open, 0.05);
  float soft = smoothstep(1.0, 0.78 + 0.1 * bumps(vPos.xz / 0.07).x, abs(vSide));
  gl_FragColor = vec4(color, soft * 0.85 * smoothstep(260.0, 120.0, far));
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
