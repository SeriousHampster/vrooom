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
// Showcase 1: Procedural Alpine Terrain Vista
// Animated alpine mountain ridges, glacial lake reflections, volumetric sunlit
// clouds, Rayleigh/Mie sky, soft shadows, terrain AO, and ACES tonemapping.
// Compatible with Shadertoy mainImage() and scripts/run_shadertoy*.sh.

const float WATER_LEVEL = 1.15;
const float MAX_DIST = 115.0;
const mat2 ROT2 = mat2(0.80, -0.60, 0.60, 0.80);

float hash21(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

float valueNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbmLo(vec2 p) {
    float sum = 0.0;
    float amp = 0.5;
    for (int i = 0; i < 4; i++) {
        float n = valueNoise(p);
        float ridge = 1.0 - abs(n * 2.0 - 1.0);
        sum += amp * mix(n, ridge * ridge, 0.62);
        p = ROT2 * p * 2.03 + vec2(13.7, 7.3);
        amp *= 0.49;
    }
    return sum;
}

float fbmHi(vec2 p) {
    float sum = 0.0;
    float amp = 0.5;
    for (int i = 0; i < 9; i++) {
        float n = valueNoise(p);
        float ridge = 1.0 - abs(n * 2.0 - 1.0);
        sum += amp * mix(n, ridge * ridge, 0.62);
        p = ROT2 * p * 2.03 + vec2(13.7, 7.3);
        amp *= 0.49;
    }
    return sum;
}

float cloudFbm(vec2 p) {
    float sum = 0.0;
    float amp = 0.52;
    for (int i = 0; i < 5; i++) {
        sum += amp * valueNoise(p);
        p = ROT2 * p * 2.07 + vec2(5.1, -9.4);
        amp *= 0.50;
    }
    return sum;
}

float valleyEnvelope(vec2 p) {
    float meander = sin(p.y * 0.055) * 4.5 + cos(p.y * 0.023) * 2.5;
    float distValley = abs(p.x - meander);
    return smoothstep(1.8, 13.5, distValley);
}

float terrainLo(vec2 p) {
    float base = fbmLo(p * 0.065);
    float env = valleyEnvelope(p);
    float peaks = pow(max(base, 0.0), 1.35) * (1.8 + 8.8 * env);
    float foothills = fbmLo(p * 0.19 + vec2(4.2, -2.7)) * 1.15 * (0.35 + 0.65 * env);
    return peaks + foothills - 0.15;
}

float terrainHi(vec2 p) {
    float base = fbmHi(p * 0.065);
    float env = valleyEnvelope(p);
    float peaks = pow(max(base, 0.0), 1.35) * (1.8 + 8.8 * env);
    float foothills = fbmLo(p * 0.19 + vec2(4.2, -2.7)) * 1.15 * (0.35 + 0.65 * env);
    float scree = (valueNoise(p * 2.4) - 0.5) * 0.07;
    return peaks + foothills - 0.15 + scree;
}

vec3 calcTerrainNormal(vec2 p, float t) {
    float eps = max(0.02, 0.0022 * t);
    float hL = terrainHi(p - vec2(eps, 0.0));
    float hR = terrainHi(p + vec2(eps, 0.0));
    float hD = terrainHi(p - vec2(0.0, eps));
    float hU = terrainHi(p + vec2(0.0, eps));
    return normalize(vec3(hL - hR, 2.0 * eps, hD - hU));
}

float marchTerrain(vec3 ro, vec3 rd, float tMin, float tMax) {
    float t = tMin;
    float prevH = 0.0;
    float prevT = tMin;
    for (int i = 0; i < 92; i++) {
        vec3 p = ro + rd * t;
        float h = p.y - terrainLo(p.xz);
        if (h < 0.003 * t) {
            float lo = prevT;
            float hi = t;
            for (int b = 0; b < 5; b++) {
                float mid = 0.5 * (lo + hi);
                vec3 pm = ro + rd * mid;
                if (pm.y - terrainLo(pm.xz) < 0.0) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            return 0.5 * (lo + hi);
        }
        prevH = h;
        prevT = t;
        t += max(0.08, h * 0.42);
        if (t > tMax) break;
    }
    return (prevH < 0.0) ? tMax : -1.0;
}

float softShadow(vec3 ro, vec3 rd) {
    float res = 1.0;
    float t = 0.25;
    for (int i = 0; i < 24; i++) {
        vec3 p = ro + rd * t;
        float h = p.y - terrainLo(p.xz);
        res = min(res, clamp(6.5 * h / t, 0.0, 1.0));
        if (res < 0.02) return 0.0;
        t += clamp(h * 0.65, 0.25, 3.2);
        if (t > 42.0) break;
    }
    return smoothstep(0.0, 1.0, res);
}

float terrainAO(vec3 pos, vec3 n) {
    float ao = 0.0;
    float sca = 1.0;
    for (int i = 1; i <= 5; i++) {
        float dist = 0.22 * float(i) * float(i);
        vec3 p = pos + n * dist;
        float h = p.y - terrainLo(p.xz);
        ao += (dist - h) * sca;
        sca *= 0.60;
    }
    return clamp(1.0 - 0.32 * ao, 0.15, 1.0);
}

vec3 renderSky(vec3 rd, vec3 sunDir, float time) {
    float elev = clamp(rd.y, 0.0, 1.0);
    vec3 zenith = vec3(0.05, 0.17, 0.48);
    vec3 horizon = vec3(0.52, 0.68, 0.88);
    vec3 sky = mix(horizon, zenith, pow(elev, 0.42));

    // Warm golden scattering around the sun.
    float sunDot = max(dot(rd, sunDir), 0.0);
    vec3 mie = vec3(1.0, 0.64, 0.30) * (0.24 * pow(sunDot, 7.0) + 0.55 * pow(sunDot, 48.0));
    float sunDisk = smoothstep(0.9985, 0.9996, sunDot);
    sky += mie + vec3(2.8, 2.3, 1.7) * sunDisk;

    // Horizon warm glow.
    sky += vec3(0.28, 0.17, 0.08) * pow(1.0 - elev, 7.0) * (0.4 + 0.6 * pow(sunDot, 3.0));

    // Raymarched volumetric cloud slab between y = 10 and y = 16.
    if (rd.y > 0.02) {
        float t0 = 10.0 / rd.y;
        float t1 = 16.0 / rd.y;
        float dt = (t1 - t0) / 14.0;
        float trans = 1.0;
        vec3 cloudCol = vec3(0.0);
        float phase = 0.35 + 0.65 * pow(sunDot, 6.0);
        vec2 wind = vec2(time * 0.22, time * 0.08);
        for (int i = 0; i < 14; i++) {
            float tc = t0 + (float(i) + 0.5) * dt;
            if (tc > 180.0 || trans < 0.04) break;
            vec3 cp = rd * tc;
            float hFrac = clamp((cp.y - 10.0) / 6.0, 0.0, 1.0);
            float verticalProfile = 4.0 * hFrac * (1.0 - hFrac);
            float n = cloudFbm(cp.xz * 0.036 + wind);
            float dens = max(0.0, n - 0.45) * verticalProfile * 2.4;
            if (dens > 0.001) {
                float sunSample = cloudFbm((cp.xz + sunDir.xz * 3.8) * 0.036 + wind);
                float light = exp(-max(0.0, sunSample - 0.42) * 3.8);
                vec3 cLit = mix(vec3(0.32, 0.42, 0.62), vec3(1.22, 1.02, 0.84) * (0.7 + 0.6 * phase), light);
                float alpha = 1.0 - exp(-dens * dt * 0.32);
                cloudCol += trans * alpha * cLit;
                trans *= (1.0 - alpha);
            }
        }
        float cloudFade = smoothstep(0.02, 0.16, rd.y);
        sky = mix(sky, cloudCol + sky * trans, cloudFade);
    }
    return sky;
}

vec3 shadeTerrain(vec3 pos, vec3 n, vec3 rd, vec3 sunDir, float t, float shadow, float ao) {
    float slope = n.y;
    float h = pos.y;
    float detail = valueNoise(pos.xz * 1.4);

    // Granite rock, alpine moss/pine belt, scree, and high snowfields.
    vec3 rockDark = vec3(0.18, 0.17, 0.16);
    vec3 rockLight = vec3(0.37, 0.34, 0.30);
    vec3 strata = mix(rockDark, rockLight, 0.5 + 0.5 * sin(h * 3.2 + detail * 2.0));
    vec3 meadow = mix(vec3(0.13, 0.21, 0.09), vec3(0.22, 0.27, 0.12), detail);
    vec3 snow = vec3(0.86, 0.90, 0.96);

    float meadowMask = smoothstep(3.4, 1.9, h) * smoothstep(0.68, 0.88, slope);
    vec3 albedo = mix(strata, meadow, meadowMask);
    float snowLine = 3.2 + 0.65 * sin(pos.x * 0.12) + 0.5 * detail;
    float snowMask = smoothstep(snowLine, snowLine + 1.1, h) * smoothstep(0.54, 0.80, slope);
    albedo = mix(albedo, snow, snowMask);

    // Wet dark shoreline near lake level.
    float shoreWet = smoothstep(WATER_LEVEL + 0.32, WATER_LEVEL + 0.02, h);
    albedo *= mix(1.0, 0.48, shoreWet);

    float ndl = max(dot(n, sunDir), 0.0);
    float skyFill = 0.5 + 0.5 * n.y;
    float backBounce = max(dot(n, normalize(vec3(-sunDir.x, 0.2, -sunDir.z))), 0.0);

    vec3 sunCol = vec3(1.55, 1.26, 0.96);
    vec3 skyCol = vec3(0.32, 0.48, 0.78);
    vec3 bounceCol = vec3(0.24, 0.20, 0.16);

    vec3 lin = sunCol * (ndl * shadow)
             + skyCol * (skyFill * 0.55 * ao)
             + bounceCol * (backBounce * 0.25 * ao);

    // Specular glints on snow & wet rock.
    vec3 halfVec = normalize(sunDir - rd);
    float specPow = mix(24.0, 96.0, max(snowMask, shoreWet));
    float spec = pow(max(dot(n, halfVec), 0.0), specPow) * ndl * shadow;
    vec3 col = albedo * lin + sunCol * spec * mix(0.06, 0.38, max(snowMask, shoreWet));

    // Aerial perspective haze.
    float fogAmt = 1.0 - exp(-0.00014 * t * t - 0.0042 * t);
    vec3 fogCol = mix(vec3(0.48, 0.64, 0.84), vec3(0.95, 0.78, 0.58), pow(max(dot(rd, sunDir), 0.0), 5.0));
    return mix(col, fogCol, clamp(fogAmt, 0.0, 0.92));
}

vec3 calcWaterNormal(vec2 p, float time, float dist) {
    float fade = 1.0 / (1.0 + 0.045 * dist);
    vec2 p1 = p * 1.45 + vec2(time * 0.35, -time * 0.24);
    vec2 p2 = p * 3.10 + vec2(-time * 0.28, time * 0.41);
    float eps = 0.03;
    float h0 = fbmLo(p1) * 0.045 + valueNoise(p2) * 0.018;
    float hx = fbmLo(p1 + vec2(eps, 0.0)) * 0.045 + valueNoise(p2 + vec2(eps, 0.0)) * 0.018;
    float hz = fbmLo(p1 + vec2(0.0, eps)) * 0.045 + valueNoise(p2 + vec2(0.0, eps)) * 0.018;
    return normalize(vec3((h0 - hx) * fade, eps, (h0 - hz) * fade));
}

vec3 acesTonemap(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = (fragCoord - 0.5 * iResolution.xy) / iResolution.y;
    float time = iTime;

    // Sweeping camera flying gently down the glacial alpine valley.
    float flyZ = time * 1.65;
    float camX = sin(flyZ * 0.055) * 4.0 + cos(flyZ * 0.023) * 2.0;
    vec3 ro = vec3(camX, max(WATER_LEVEL + 2.6, terrainLo(vec2(camX, flyZ)) + 1.8), flyZ);
    float lookZ = flyZ + 9.0;
    float lookX = sin(lookZ * 0.055) * 4.0 + cos(lookZ * 0.023) * 2.0;
    vec3 ta = vec3(lookX, WATER_LEVEL + 3.05, lookZ);

    vec3 cw = normalize(ta - ro);
    vec3 cu = normalize(cross(cw, vec3(0.0, 1.0, 0.0)));
    vec3 cv = cross(cu, cw);
    vec3 rd = normalize(uv.x * cu + uv.y * cv + 1.45 * cw);

    vec3 sunDir = normalize(vec3(0.48, 0.28, 0.83));

    float tTerr = marchTerrain(ro, rd, 0.15, MAX_DIST);
    float tWater = (rd.y < -0.0005) ? (WATER_LEVEL - ro.y) / rd.y : -1.0;
    bool hitWater = (tWater > 0.0 && tWater < MAX_DIST && (tTerr < 0.0 || tWater < tTerr));

    vec3 col;
    if (hitWater) {
        vec3 wPos = ro + rd * tWater;
        vec3 wn = calcWaterNormal(wPos.xz, time, tWater);
        float fresnel = 0.02 + 0.98 * pow(clamp(1.0 - max(dot(-rd, wn), 0.0), 0.0, 1.0), 5.0);

        // Reflection: reflected sky + simplified terrain reflection.
        vec3 reflDir = reflect(rd, wn);
        reflDir.y = max(reflDir.y, 0.01);
        vec3 reflCol = renderSky(reflDir, sunDir, time);
        float tRefl = marchTerrain(wPos + vec3(0.0, 0.08, 0.0), reflDir, 0.35, 55.0);
        if (tRefl > 0.0) {
            vec3 rPos = wPos + reflDir * tRefl;
            vec3 rn = calcTerrainNormal(rPos.xz, tRefl);
            reflCol = shadeTerrain(rPos, rn, reflDir, sunDir, tRefl, 0.7, 0.8);
        }

        // Beer-Lambert water depth absorption + shoreline foam.
        float bedH = terrainLo(wPos.xz);
        float waterDepth = max(WATER_LEVEL - bedH, 0.0);
        vec3 deepCol = vec3(0.02, 0.09, 0.14);
        vec3 shallowCol = vec3(0.11, 0.28, 0.29);
        vec3 waterBody = mix(shallowCol, deepCol, 1.0 - exp(-waterDepth * 1.4));

        // Sun sparkle on water ripples.
        vec3 halfW = normalize(sunDir - rd);
        float sparkle = pow(max(dot(wn, halfW), 0.0), 180.0) * 2.4;

        col = mix(waterBody, reflCol, clamp(fresnel, 0.0, 1.0)) + vec3(1.4, 1.15, 0.85) * sparkle;

        float foamNoise = valueNoise(wPos.xz * 4.5 + vec2(time * 0.4, -time * 0.3));
        float foam = smoothstep(0.24, 0.02, waterDepth) * smoothstep(0.35, 0.72, foamNoise);
        col = mix(col, vec3(0.84, 0.90, 0.94), foam * 0.75);

        float fogAmt = 1.0 - exp(-0.00014 * tWater * tWater - 0.0042 * tWater);
        vec3 fogCol = mix(vec3(0.48, 0.64, 0.84), vec3(0.95, 0.78, 0.58), pow(max(dot(rd, sunDir), 0.0), 5.0));
        col = mix(col, fogCol, clamp(fogAmt, 0.0, 0.92));
    } else if (tTerr > 0.0) {
        vec3 pos = ro + rd * tTerr;
        vec3 n = calcTerrainNormal(pos.xz, tTerr);
        float sh = softShadow(pos + n * 0.06, sunDir);
        float ao = terrainAO(pos, n);
        col = shadeTerrain(pos, n, rd, sunDir, tTerr, sh, ao);
    } else {
        col = renderSky(rd, sunDir, time);
    }

    // Subtle filmic exposure, ACES tonemap, gamma, and gentle vignette.
    col = acesTonemap(col * 1.08);
    col = pow(col, vec3(1.0 / 2.2));
    vec2 q = fragCoord / iResolution.xy;
    col *= 0.86 + 0.14 * pow(16.0 * q.x * q.y * (1.0 - q.x) * (1.0 - q.y), 0.25);

    fragColor = vec4(col, 1.0);
}
