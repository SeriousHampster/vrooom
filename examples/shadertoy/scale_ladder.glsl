// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Complexity-Scaled Procedural Shader Ladder (TIER 1..5)
// Designed to benchmark shader compilation time, peak compile RSS, JIT code
// footprint, and steady-state FPS from tiny (~200 SPV insts) up to huge
// (~60,000+ SPV insts) without dead-code elimination folding away stages.
//
// Compile with -DTIER=1|2|3|4|5 (default: 2).

#ifndef TIER
#define TIER 2
#endif

const float SL_TAU = 6.28318530718;

vec3 slPalette(float t) {
    return 0.5 + 0.5 * cos(SL_TAU * (vec3(1.0, 1.0, 1.0) * t + vec3(0.0, 0.33, 0.67)));
}

mat2 slRot(float a) {
    float c = cos(a);
    float s = sin(a);
    return mat2(c, -s, s, c);
}

#if TIER == 1

// ---------------------------------------------------------------------------
// TIER 1 (Tiny, ~200-350 SPV insts): Analytical sphere + trig plasma backdrop
// ---------------------------------------------------------------------------
void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = (fragCoord - 0.5 * iResolution.xy) / iResolution.y;
    float t = iTime;
    float wave = sin(uv.x * 5.0 + t) * cos(uv.y * 5.0 - t * 0.7);
    vec3 bg = slPalette(0.15 * wave + 0.25 * length(uv) + 0.1 * t) * 0.45;

    float r2 = dot(uv, uv);
    vec3 col = bg;
    if (r2 < 0.16) {
        float z = sqrt(0.16 - r2);
        vec3 n = normalize(vec3(uv, z));
        vec3 l = normalize(vec3(0.6 * cos(t), 0.7, 0.5 + 0.3 * sin(t)));
        float diff = max(dot(n, l), 0.0);
        float spec = pow(max(dot(reflect(-l, n), vec3(0.0, 0.0, 1.0)), 0.0), 32.0);
        col = slPalette(0.4 + 0.3 * n.y + 0.1 * t) * (0.18 + 0.85 * diff) + vec3(spec * 0.7);
    }
    fragColor = vec4(pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2)), 1.0);
}

#elif TIER == 2

// ---------------------------------------------------------------------------
// TIER 2 (Small, ~1,200-2,000 SPV insts): 3-primitive smooth-CSG raymarch
// ---------------------------------------------------------------------------
float smin2(float a, float b, float k) {
    float h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}

float sdTorus2(vec3 p, vec2 t) {
    vec2 q = vec2(length(p.xz) - t.x, p.y);
    return length(q) - t.y;
}

float mapT2(vec3 p, float time) {
    vec3 q = p;
    q.xz = slRot(time * 0.45) * q.xz;
    q.xy = slRot(time * 0.31) * q.xy;
    float d0 = sdTorus2(q, vec2(0.85, 0.24));
    float d1 = length(q - vec3(0.55 * sin(time), 0.35 * cos(time * 1.2), 0.0)) - 0.38;
    float d2 = length(q + vec3(0.55 * cos(time * 0.8), 0.0, 0.45 * sin(time))) - 0.32;
    float obj = smin2(smin2(d0, d1, 0.28), d2, 0.28);
    float floorD = p.y + 1.15 + 0.08 * sin(p.x * 2.2 + time) * cos(p.z * 2.2 - time);
    return min(obj, floorD);
}

vec3 normT2(vec3 p, float time) {
    const float e = 0.002;
    vec2 k = vec2(1.0, -1.0);
    return normalize(
        k.xyy * mapT2(p + k.xyy * e, time) +
        k.yyx * mapT2(p + k.yyx * e, time) +
        k.yxy * mapT2(p + k.yxy * e, time) +
        k.xxx * mapT2(p + k.xxx * e, time)
    );
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = (fragCoord - 0.5 * iResolution.xy) / iResolution.y;
    float time = iTime;
    vec3 ro = vec3(0.0, 0.35, 3.2);
    vec3 rd = normalize(vec3(uv, -1.55));
    float t = 0.0;
    float hit = -1.0;
    for (int i = 0; i < 48; i++) {
        float d = mapT2(ro + rd * t, time);
        if (d < 0.0015) {
            hit = t;
            break;
        }
        t += d * 0.9;
        if (t > 18.0) break;
    }
    vec3 col = mix(vec3(0.06, 0.09, 0.16), vec3(0.18, 0.26, 0.42), clamp(uv.y + 0.5, 0.0, 1.0));
    if (hit > 0.0) {
        vec3 p = ro + rd * hit;
        vec3 n = normT2(p, time);
        vec3 l = normalize(vec3(0.7, 0.9, 0.5));
        float diff = max(dot(n, l), 0.0);
        float spec = pow(max(dot(reflect(-l, n), -rd), 0.0), 40.0);
        float fres = pow(1.0 - max(dot(n, -rd), 0.0), 3.0);
        vec3 mat = slPalette(0.15 * p.x + 0.2 * p.y + 0.1 * time);
        col = mat * (0.18 + 0.88 * diff) + vec3(0.85, 0.90, 1.0) * (0.45 * spec + 0.25 * fres);
        col = mix(vec3(0.08, 0.11, 0.18), col, exp(-0.04 * hit * hit));
    }
    fragColor = vec4(pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2)), 1.0);
}

#elif TIER == 3

// ---------------------------------------------------------------------------
// TIER 3 (Medium, ~5,000-7,500 SPV insts): Helper-heavy 16-primitive CSG
// scene with shadows, AO, and 2-bounce reflections (stresses call inlining).
// ---------------------------------------------------------------------------
float smin3(float a, float b, float k) {
    float h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}

float sdBox3(vec3 p, vec3 b) {
    vec3 q = abs(p) - b;
    return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0);
}

float sdOct3(vec3 p, float s) {
    p = abs(p);
    return (p.x + p.y + p.z - s) * 0.57735027;
}

float sdTorus3(vec3 p, vec2 t) {
    vec2 q = vec2(length(p.xz) - t.x, p.y);
    return length(q) - t.y;
}

float sdClusterA(vec3 p, float time) {
    vec3 q = p;
    q.xz = slRot(time * 0.4) * q.xz;
    float d = sdTorus3(q, vec2(1.05, 0.19));
    d = smin3(d, length(q - vec3(0.85, 0.25 * sin(time), 0.0)) - 0.30, 0.22);
    d = smin3(d, length(q + vec3(0.85, -0.25 * cos(time), 0.0)) - 0.30, 0.22);
    d = smin3(d, sdBox3(q - vec3(0.0, 0.45 * sin(time * 0.7), 0.85), vec3(0.24)) - 0.04, 0.18);
    d = smin3(d, sdOct3(q + vec3(0.0, 0.35 * cos(time * 0.9), 0.85), 0.36), 0.18);
    return d;
}

float sdClusterB(vec3 p, float time) {
    vec3 q = p;
    q.xy = slRot(-time * 0.55) * q.xy;
    q.yz = slRot(time * 0.35) * q.yz;
    float d = sdTorus3(q.yxz, vec2(0.75, 0.14));
    d = smin3(d, length(q - vec3(0.0, 0.75, 0.0)) - 0.24, 0.16);
    d = smin3(d, length(q + vec3(0.0, 0.75, 0.0)) - 0.24, 0.16);
    d = smin3(d, sdBox3(q - vec3(0.65, 0.0, 0.0), vec3(0.18, 0.32, 0.18)) - 0.03, 0.14);
    d = smin3(d, sdBox3(q + vec3(0.65, 0.0, 0.0), vec3(0.18, 0.32, 0.18)) - 0.03, 0.14);
    return d;
}

float sdPillars(vec3 p, float time) {
    vec3 q = p;
    q.xz = mod(q.xz + 2.5, 5.0) - 2.5;
    float p1 = sdBox3(q - vec3(1.8, 0.0, 1.8), vec3(0.22, 1.8, 0.22)) - 0.04;
    float p2 = length(q - vec3(-1.8, -0.35 + 0.2 * sin(time + p.x), 1.8)) - 0.34;
    float p3 = sdOct3(q - vec3(1.8, -0.35 + 0.2 * cos(time + p.z), -1.8), 0.42);
    float ring = sdTorus3(q - vec3(-1.8, -0.65, -1.8), vec2(0.42, 0.09));
    return min(min(p1, p2), min(p3, ring));
}

vec2 mapT3(vec3 p, float time) {
    float ca = sdClusterA(p, time);
    float cb = sdClusterB(p, time);
    float core = smin3(ca, cb, 0.20);
    float pil = sdPillars(p, time);
    float flr = p.y + 1.35 + 0.06 * sin(p.x * 1.8 + time) * cos(p.z * 1.8 - time);
    vec2 res = vec2(core, 1.0 + clamp(ca - cb, -0.5, 0.5));
    if (pil < res.x) res = vec2(pil, 2.0);
    if (flr < res.x) res = vec2(flr, 3.0);
    return res;
}

vec3 normT3(vec3 p, float time) {
    const float e = 0.0018;
    vec2 k = vec2(1.0, -1.0);
    return normalize(
        k.xyy * mapT3(p + k.xyy * e, time).x +
        k.yyx * mapT3(p + k.yyx * e, time).x +
        k.yxy * mapT3(p + k.yxy * e, time).x +
        k.xxx * mapT3(p + k.xxx * e, time).x
    );
}

float shadowT3(vec3 ro, vec3 rd, float time) {
    float res = 1.0;
    float t = 0.08;
    for (int i = 0; i < 18; i++) {
        float h = mapT3(ro + rd * t, time).x;
        res = min(res, clamp(8.0 * h / t, 0.0, 1.0));
        if (res < 0.02) return 0.0;
        t += clamp(h, 0.05, 0.6);
        if (t > 12.0) break;
    }
    return res;
}

float aoT3(vec3 pos, vec3 n, float time) {
    float occ = 0.0;
    float sca = 1.0;
    for (int i = 1; i <= 4; i++) {
        float h = 0.06 + 0.14 * float(i);
        float d = mapT3(pos + n * h, time).x;
        occ += (h - d) * sca;
        sca *= 0.68;
    }
    return clamp(1.0 - 1.6 * occ, 0.15, 1.0);
}

vec3 shadeHitT3(vec3 pos, vec3 n, vec3 rd, float matId, float time) {
    vec3 l1 = normalize(vec3(0.65, 0.85, 0.45));
    vec3 l2 = normalize(vec3(-0.7, 0.4, -0.5));
    float sh = shadowT3(pos + n * 0.02, l1, time);
    float ao = aoT3(pos, n, time);
    float d1 = max(dot(n, l1), 0.0) * sh;
    float d2 = max(dot(n, l2), 0.0);
    float sp1 = pow(max(dot(reflect(-l1, n), -rd), 0.0), 48.0) * sh;
    float sp2 = pow(max(dot(reflect(-l2, n), -rd), 0.0), 24.0);
    vec3 albedo = (matId > 2.5)
        ? mix(vec3(0.12, 0.15, 0.22), vec3(0.28, 0.34, 0.44), smoothstep(-0.1, 0.1, sin(pos.x * 3.0) * sin(pos.z * 3.0)))
        : slPalette(0.28 * matId + 0.12 * pos.y + 0.08 * time);
    return albedo * (0.14 * ao + 0.95 * d1 + 0.32 * d2 * ao)
         + vec3(1.1, 0.95, 0.85) * sp1 * 0.65
         + vec3(0.45, 0.72, 1.1) * sp2 * 0.30;
}

vec2 traceT3(vec3 ro, vec3 rd, float time, int maxSteps) {
    float t = 0.02;
    for (int i = 0; i < 48; i++) {
        if (i >= maxSteps) break;
        vec2 h = mapT3(ro + rd * t, time);
        if (h.x < 0.0015) return vec2(t, h.y);
        t += h.x * 0.85;
        if (t > 22.0) break;
    }
    return vec2(-1.0, 0.0);
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = (fragCoord - 0.5 * iResolution.xy) / iResolution.y;
    float time = iTime;
    vec3 ro = vec3(3.4 * sin(time * 0.25), 0.55 + 0.2 * sin(time * 0.4), 3.4 * cos(time * 0.25));
    vec3 fw = normalize(-ro);
    vec3 rt = normalize(cross(fw, vec3(0.0, 1.0, 0.0)));
    vec3 up = cross(rt, fw);
    vec3 rd = normalize(uv.x * rt + uv.y * up + 1.55 * fw);

    vec3 bg = mix(vec3(0.04, 0.07, 0.14), vec3(0.15, 0.24, 0.42), clamp(rd.y + 0.45, 0.0, 1.0));
    vec3 col = bg;
    vec2 h0 = traceT3(ro, rd, time, 48);
    if (h0.x > 0.0) {
        vec3 p0 = ro + rd * h0.x;
        vec3 n0 = normT3(p0, time);
        col = shadeHitT3(p0, n0, rd, h0.y, time);

        // Bounce 1 reflection.
        vec3 rd1 = reflect(rd, n0);
        float fres0 = 0.12 + 0.65 * pow(1.0 - max(dot(n0, -rd), 0.0), 4.0);
        vec2 h1 = traceT3(p0 + n0 * 0.03, rd1, time, 28);
        vec3 rcol = bg;
        if (h1.x > 0.0) {
            vec3 p1 = p0 + n0 * 0.03 + rd1 * h1.x;
            vec3 n1 = normT3(p1, time);
            rcol = shadeHitT3(p1, n1, rd1, h1.y, time);

            // Bounce 2 reflection.
            vec3 rd2 = reflect(rd1, n1);
            vec2 h2 = traceT3(p1 + n1 * 0.03, rd2, time, 16);
            if (h2.x > 0.0) {
                vec3 p2 = p1 + n1 * 0.03 + rd2 * h2.x;
                vec3 n2 = normT3(p2, time);
                rcol = mix(rcol, shadeHitT3(p2, n2, rd2, h2.y, time), 0.35);
            }
        }
        col = mix(col, rcol, fres0);
        col = mix(bg, col, exp(-0.015 * h0.x * h0.x));
    }
    fragColor = vec4(pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2)), 1.0);
}

#else

// ---------------------------------------------------------------------------
// TIER 4 (~18,000-25,000 SPV insts) & TIER 5 (~55,000-70,000+ SPV insts)
// Deep unrolled procedural spectral-field + multi-branch material evaluator
// with unique constants per stage so neither spirv-opt nor Cranelift DCE can
// collapse stages, while producing a crisp deterministic interference crystal.
// ---------------------------------------------------------------------------
#if TIER >= 5
const float SL_INV_STAGES = 1.0 / 432.0;
#else
const float SL_INV_STAGES = 1.0 / 144.0;
#endif

#define SL_STAGE1(K) \
    { \
        float _ph = float(K) * 0.1731 + time * (0.25 + 0.003 * float(K)); \
        float _ca = cos(_ph); \
        float _sa = sin(_ph); \
        vec2 _rp = vec2(_ca * p.x - _sa * p.y, _sa * p.x + _ca * p.y); \
        float _w = sin(_rp.x * (2.3 + 0.041 * float(K)) + acc.z) \
                 * cos(_rp.y * (2.1 + 0.037 * float(K)) - acc.w); \
        float _orb = length(_rp - 0.34 * vec2(sin(_ph * 1.3), cos(_ph * 1.7))) \
                   - (0.11 + 0.035 * _w); \
        if (_orb < minD) { \
            minD = _orb; \
            hitK = float(K); \
        } \
        float _g = exp(-abs(_orb) * 26.0) * (10.5 * SL_INV_STAGES); \
        acc.xy += _rp * (_w * 0.014); \
        acc.z = acc.z * 0.96 + _w * 0.14 + _g * 0.35; \
        acc.w = acc.w * 0.96 + (_ca * _w - _sa * _orb) * 0.10; \
        p = mix(p, vec2(_rp.x * 0.996 + _w * 0.011, _rp.y * 0.996 - _w * 0.011), 0.16); \
        glow += (0.5 + 0.5 * cos(vec3(0.0, 2.094, 4.188) + float(K) * 0.21 + acc.z)) * _g; \
    }

#define SL_STAGE4(B) \
    SL_STAGE1((B) + 0) SL_STAGE1((B) + 1) SL_STAGE1((B) + 2) SL_STAGE1((B) + 3)

#define SL_STAGE16(B) \
    SL_STAGE4((B) + 0) SL_STAGE4((B) + 4) SL_STAGE4((B) + 8) SL_STAGE4((B) + 12)

#define SL_STAGE64(B) \
    SL_STAGE16((B) + 0) SL_STAGE16((B) + 16) SL_STAGE16((B) + 32) SL_STAGE16((B) + 48)

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = (fragCoord - 0.5 * iResolution.xy) / iResolution.y;
    float time = iTime;
    vec2 p = uv;
    vec4 acc = vec4(uv, 0.25 * sin(time), 0.25 * cos(time));
    vec3 glow = vec3(0.0);
    float minD = 1e6;
    float hitK = 0.0;

    // 144 stages for TIER 4 (~20K SPV insts); 432 stages for TIER 5 (~60K+ SPV insts).
    SL_STAGE64(0)
    SL_STAGE64(64)
    SL_STAGE16(128)
#if TIER >= 5
    SL_STAGE64(144)
    SL_STAGE64(208)
    SL_STAGE64(272)
    SL_STAGE64(336)
    SL_STAGE16(400)
    SL_STAGE16(416)
#endif

    // Final PBR-like crystal shading from accumulated field.
    vec3 n = normalize(vec3((acc.x - p.x) * 1.8, (acc.y - p.y) * 1.8, 0.35 + 0.25 * abs(acc.z)));
    vec3 l1 = normalize(vec3(0.65, 0.72, 0.55));
    vec3 l2 = normalize(vec3(-0.60, -0.45, 0.65));
    float diff = 0.65 * max(dot(n, l1), 0.0) + 0.35 * max(dot(n, l2), 0.0);
    float spec = pow(max(dot(reflect(-l1, n), vec3(0.0, 0.0, 1.0)), 0.0), 42.0);
    vec3 base = slPalette(hitK * 0.031 + acc.z * 0.45 + acc.w * 0.32 + time * 0.08);
    float inside = smoothstep(0.015, -0.025, minD);
    float contour = exp(-abs(minD) * 42.0);
    vec3 bg = vec3(0.015, 0.020, 0.045) + 0.06 * slPalette(0.45 + 0.3 * length(uv) + acc.w * 0.2);
    vec3 col = mix(bg, base * (0.14 + 0.92 * diff), inside)
             + base * contour * 0.65
             + glow * (0.95 / (1.0 + 0.55 * length(glow)))
             + vec3(0.95, 0.90, 1.0) * spec * (0.15 + 0.65 * inside);
    col = clamp((col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14), 0.0, 1.0);
    col *= 1.0 - 0.22 * dot(uv, uv);
    fragColor = vec4(pow(col, vec3(1.0 / 2.2)), 1.0);
}

#endif
