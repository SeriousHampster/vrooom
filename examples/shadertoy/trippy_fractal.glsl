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
// Showcase 2: Psychedelic 3D Kaleidoscopic Crystal Cathedral Tunnel
// Domain-warped twisting tunnel, 6-fold polar kaleidoscope symmetry, exact
// Lipschitz octahedral/Menger IFS crystal arches, volumetric neon glow rings,
// orbit-trap spectral palette, tetrahedron SDF normals, and chromatic
// iridescence reflections.

const float PI = 3.14159265359;
const float TAU = 6.28318530718;

mat2 rot2(float a) {
    float c = cos(a);
    float s = sin(a);
    return mat2(c, -s, s, c);
}

vec3 spectralPalette(float t) {
    vec3 a = vec3(0.50, 0.45, 0.55);
    vec3 b = vec3(0.50, 0.48, 0.45);
    vec3 c = vec3(1.00, 1.00, 1.00);
    vec3 d = vec3(0.00, 0.33, 0.67);
    return a + b * cos(TAU * (c * t + d));
}

vec2 tunnelCenter(float z) {
    return vec2(
        sin(z * 0.24) * 0.85 + cos(z * 0.11) * 0.35,
        cos(z * 0.21) * 0.72 - sin(z * 0.09) * 0.30
    );
}

float sdBox(vec3 p, vec3 b) {
    vec3 q = abs(p) - b;
    return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0);
}

// Returns vec3(signed_distance, orbit_trap_metric, glow_energy_dist).
vec3 mapCathedral(vec3 p, float time) {
    vec2 center = tunnelCenter(p.z);
    vec3 q = p;
    q.xy -= center;

    // Hypnotic twist down the cathedral tunnel axis.
    q.xy = rot2(p.z * 0.18 + sin(time * 0.42) * 0.35) * q.xy;

    // 6-fold polar kaleidoscope mirror symmetry.
    float ang = atan(q.y, q.x);
    float rad = length(q.xy);
    float sector = TAU / 6.0;
    ang = mod(ang + 0.5 * sector, sector) - 0.5 * sector;
    ang = abs(ang);
    vec3 kp = vec3(cos(ang) * rad, sin(ang) * rad, mod(q.z + 2.0, 4.0) - 2.0);

    // Smooth open corridor in the center so the camera flies unobstructed.
    float corridor = 0.82 - rad;

    // Exact-Lipschitz 5-iteration octahedral + Menger IFS crystal ribs.
    vec3 z = kp - vec3(1.45, 0.0, 0.0);
    float scale = 1.0;
    float trapMin = 1e6;
    float trapAxis = 1e6;
    mat2 rXY = rot2(0.44 + 0.10 * sin(time * 0.37));
    mat2 rXZ = rot2(0.36 + 0.09 * cos(time * 0.29));

    for (int i = 0; i < 5; i++) {
        z = abs(z);
        if (z.x < z.y) z.xy = z.yx;
        if (z.x < z.z) z.xz = z.zx;
        if (z.y < z.z) z.yz = z.zy;

        z.xy = rXY * z.xy;
        z.xz = rXZ * z.xz;

        const float k = 1.85;
        z = z * k - vec3(1.18, 0.42 + 0.08 * sin(time * 0.55), 0.28);
        scale *= k;

        trapMin = min(trapMin, length(z));
        trapAxis = min(trapAxis, min(abs(z.x), abs(z.z)));
    }

    float fractalDist = sdBox(z, vec3(0.88, 0.52, 0.62)) / scale;
    float ribs = max(fractalDist, corridor);

    // Neon glowing energy halo rings & helical crystal filaments lining the tunnel.
    vec3 rp = kp;
    rp.xy = rot2(rp.z * 0.85 - time * 0.9) * rp.xy;
    float ring = length(vec2(rad - 0.98, kp.z)) - 0.032;
    float filament = length(vec2(rp.x - 1.02, rp.y - 0.26)) - 0.022;
    float neonDist = min(ring, filament);

    float d = min(ribs, neonDist);
    float trap = clamp(0.32 * trapMin + 0.95 * trapAxis, 0.0, 3.0);
    return vec3(d, trap, neonDist);
}

vec3 calcNormal(vec3 p, float time) {
    const float e = 0.002;
    vec2 k = vec2(1.0, -1.0);
    return normalize(
        k.xyy * mapCathedral(p + k.xyy * e, time).x +
        k.yyx * mapCathedral(p + k.yyx * e, time).x +
        k.yxy * mapCathedral(p + k.yxy * e, time).x +
        k.xxx * mapCathedral(p + k.xxx * e, time).x
    );
}

vec3 acesTonemap(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = (fragCoord - 0.5 * iResolution.xy) / iResolution.y;
    float time = iTime;

    float camZ = time * 1.95;
    vec3 ro = vec3(tunnelCenter(camZ), camZ);
    vec3 ta = vec3(tunnelCenter(camZ + 2.6), camZ + 2.6);

    vec3 fw = normalize(ta - ro);
    vec3 rt = normalize(cross(fw, vec3(0.0, 1.0, 0.0)));
    vec3 up = cross(rt, fw);

    // Gentle camera roll + wide psychedelic lens.
    vec2 ruv = rot2(0.28 * sin(time * 0.40)) * uv;
    float radial = dot(ruv, ruv);
    vec3 rd = normalize(ruv.x * rt + ruv.y * up + (1.12 - 0.14 * radial) * fw);

    float t = 0.08;
    float hitDist = -1.0;
    float hitTrap = 0.0;
    float hitNeon = 1.0;
    vec3 glow = vec3(0.0);
    float stepsUsed = 0.0;

    for (int i = 0; i < 84; i++) {
        vec3 p = ro + rd * t;
        vec3 res = mapCathedral(p, time);
        float d = res.x;
        float trap = res.y;
        float neonD = res.z;

        // Crisp volumetric neon glow strictly around energy rings & filaments.
        vec3 neonCol = spectralPalette(0.15 + p.z * 0.11 - time * 0.22 + 0.25 * trap);
        glow += neonCol * (0.0028 / (0.014 + neonD * neonD * 22.0)) / (1.0 + 0.09 * t * t);

        if (d < 0.0014 * (1.0 + 0.35 * t)) {
            hitDist = t;
            hitTrap = trap;
            hitNeon = neonD;
            stepsUsed = float(i) / 84.0;
            break;
        }
        t += clamp(d * 0.78, 0.015, 0.55);
        if (t > 28.0) break;
    }

    vec3 bgCol = vec3(0.012, 0.010, 0.032)
               + spectralPalette(0.62 + 0.08 * sin(time * 0.35) + 0.18 * length(uv)) * 0.045;
    vec3 col = bgCol;

    if (hitDist > 0.0) {
        vec3 pos = ro + rd * hitDist;
        vec3 n = calcNormal(pos, time);
        vec3 viewDir = -rd;

        vec3 lightPos1 = vec3(tunnelCenter(camZ + 2.8), camZ + 2.8);
        vec3 lightPos2 = vec3(tunnelCenter(camZ + 7.5), camZ + 7.5);
        vec3 l1 = normalize(lightPos1 - pos);
        vec3 l2 = normalize(lightPos2 - pos);
        float a1 = 1.0 / (1.0 + 0.16 * dot(lightPos1 - pos, lightPos1 - pos));
        float a2 = 1.0 / (1.0 + 0.06 * dot(lightPos2 - pos, lightPos2 - pos));

        float diff = max(dot(n, l1), 0.0) * a1 + 0.75 * max(dot(n, l2), 0.0) * a2;
        float fresnel = pow(clamp(1.0 - max(dot(n, viewDir), 0.0), 0.0, 1.0), 3.2);
        float spec = pow(max(dot(n, normalize(l1 + viewDir)), 0.0), 56.0) * a1;

        // Iridescent chromatic-aberration reflections sampled from nearby crystal folds.
        vec3 refl = reflect(rd, n);
        float rEnv = mapCathedral(pos + refl * 0.42 + vec3(0.035, 0.0, 0.0), time).y;
        float gEnv = mapCathedral(pos + refl * 0.42, time).y;
        float bEnv = mapCathedral(pos + refl * 0.42 - vec3(0.035, 0.0, 0.0), time).y;
        vec3 chromaRefl = vec3(
            spectralPalette(rEnv * 0.42 + time * 0.20).r,
            spectralPalette(gEnv * 0.42 + time * 0.20).g,
            spectralPalette(bEnv * 0.42 + time * 0.20).b
        );

        vec3 crystalCol = spectralPalette(hitTrap * 0.52 + pos.z * 0.08 + 0.28 * fresnel - time * 0.14);
        float ao = clamp(1.0 - 0.78 * stepsUsed, 0.14, 1.0);

        // Dark obsidian-crystal base with vivid iridescent Fresnel edges and neon filaments.
        col = crystalCol * (0.06 + 0.95 * diff) * ao
            + chromaRefl * (0.08 + 0.85 * fresnel) * ao
            + vec3(1.3, 1.15, 1.55) * spec * 1.1;

        if (hitNeon < 0.008) {
            col += spectralPalette(0.15 + pos.z * 0.11 - time * 0.22) * 1.9;
        }

        float fog = exp(-0.009 * hitDist * hitDist - 0.045 * hitDist);
        col = mix(bgCol, col, clamp(fog, 0.0, 1.0));
    }

    col += glow * 0.95;
    col = acesTonemap(col * 1.12);
    col = pow(col, vec3(1.0 / 2.2));
    col *= 1.0 - 0.30 * dot(uv, uv);

    fragColor = vec4(col, 1.0);
}
