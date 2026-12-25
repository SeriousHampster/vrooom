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

// VROOOM vs. Lavapipe Vulkan 1.3 Offscreen Microbenchmark Suite
//
// Measures two benchmark families across an offscreen WxW (default 1024x1024)
// RGBA8_UNORM + D32_SFLOAT render target using Vulkan 1.3 dynamic rendering:
//   1. Fillrate (fullscreen quad overdraw):
//      solid, alpha-blend, heavy fragment ALU, 2D bilinear, 2D 10-mip trilinear,
//      Aquarium-like (2x mipmapped textures + specular/rim + blend), and
//      depth Hi-Z front-to-back vs. back-to-front.
//   2. Geometry vs. Fragment Balance (tessellated grids):
//      degenerate-stitched TRIANGLE_STRIP sweeping 4x4 (256px) down to 768x768
//      (1.3px sub-2x2 microtriangles), heavy Aquarium-style VS, indexed
//      TRIANGLE_LIST (vertex reuse), and 50%-frustum + 50%-backface culled mesh.
//
// Build:
//   gcc -O2 -Wall -Wextra -Werror tests/bench_suite.c -lvulkan -lm -o /tmp/vrooom_bench_suite
//
// Usage:
//   /tmp/vrooom_bench_suite [--filter <substr>] [--iters <N>] [--warmup <N>]
//                           [--size <W>] [--spv-dir <dir>] [--json] [--list]
#define _DEFAULT_SOURCE
#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

static const float BENCH_PI = 3.14159265358979323846f;

#define VK_CHECK(call)                                                         \
    do {                                                                       \
        VkResult _res = (call);                                                \
        if (_res != VK_SUCCESS) {                                              \
            fprintf(stderr, "ERROR: %s returned VkResult %d at %s:%d\n",       \
                    #call, (int)_res, __FILE__, __LINE__);                     \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

// ============================================================================
// Embedded GLSL 450 Shaders (compiled via glslangValidator --target-env vulkan1.3)
// ============================================================================
typedef struct {
    const char* name;
    const char* ext;
    const char* src;
} EmbeddedShader;

static const EmbeddedShader kShaders[] = {
    {
        "bench_basic",
        "vert",
        "#version 450\n"
        "layout(location = 0) in vec3 inPos;\n"
        "layout(location = 1) in vec2 inUv;\n"
        "layout(location = 2) in vec4 inCol;\n"
        "layout(location = 0) out vec2 vUv;\n"
        "layout(location = 1) out vec4 vCol;\n"
        "void main() {\n"
        "    gl_Position = vec4(inPos, 1.0);\n"
        "    vUv = inUv;\n"
        "    vCol = inCol;\n"
        "}\n",
    },
    {
        "bench_heavy",
        "vert",
        "#version 450\n"
        "layout(std140, set = 0, binding = 0) uniform HeavyVsUbo {\n"
        "    mat4 mvp;\n"
        "    mat4 normalMat;\n"
        "    vec4 waveParams;\n"
        "    vec4 lightDir;\n"
        "};\n"
        "layout(location = 0) in vec3 inPos;\n"
        "layout(location = 1) in vec2 inUv;\n"
        "layout(location = 2) in vec4 inNormalPhase;\n"
        "layout(location = 0) out vec2 vUv;\n"
        "layout(location = 1) out vec4 vCol;\n"
        "void main() {\n"
        "    float phase = inPos.x * waveParams.y + waveParams.x + inNormalPhase.w;\n"
        "    float s = sin(phase);\n"
        "    float c = cos(phase);\n"
        "    vec3 displaced = vec3(\n"
        "        inPos.x,\n"
        "        inPos.y + s * waveParams.z * 0.25,\n"
        "        inPos.z + c * waveParams.z\n"
        "    );\n"
        "    vec3 nLocal = normalize(inNormalPhase.xyz + vec3(-c * 0.15, s * 0.15, 0.0));\n"
        "    vec3 nWorld = normalize((normalMat * vec4(nLocal, 0.0)).xyz);\n"
        "    vec3 lDir = normalize(lightDir.xyz);\n"
        "    float ndl = max(dot(nWorld, lDir), 0.0);\n"
        "    vec3 h = normalize(lDir + vec3(0.0, 0.0, 1.0));\n"
        "    float spec = pow(max(dot(nWorld, h), 0.0001), 16.0);\n"
        "    vec3 base = vec3(0.25 + 0.65 * inUv.x, 0.20 + 0.65 * inUv.y, 0.45 + 0.35 * s);\n"
        "    vec3 lit = base * (0.20 + 0.75 * ndl) + vec3(spec * 0.30);\n"
        "    gl_Position = mvp * vec4(displaced, 1.0);\n"
        "    vUv = inUv;\n"
        "    vCol = vec4(clamp(lit, 0.0, 1.0), 1.0);\n"
        "}\n",
    },
    {
        "bench_solid",
        "frag",
        "#version 450\n"
        "layout(location = 0) in vec2 vUv;\n"
        "layout(location = 1) in vec4 vCol;\n"
        "layout(location = 0) out vec4 outColor;\n"
        "void main() {\n"
        "    outColor = vCol;\n"
        "}\n",
    },
    {
        "bench_depth",
        "frag",
        "#version 450\n"
        "layout(location = 0) in vec2 vUv;\n"
        "layout(location = 1) in vec4 vCol;\n"
        "layout(location = 0) out vec4 outColor;\n"
        "void main() {\n"
        "    float w = 0.5 + 0.5 * sin(vUv.x * 12.56637 + vCol.r * 6.28318)\n"
        "                        * cos(vUv.y * 12.56637 + vCol.g * 6.28318);\n"
        "    vec3 c = mix(vCol.rgb * 0.4, vCol.rgb, w);\n"
        "    outColor = vec4(clamp(c, 0.0, 1.0), 1.0);\n"
        "}\n",
    },
    {
        "bench_alu",
        "frag",
        "#version 450\n"
        "layout(location = 0) in vec2 vUv;\n"
        "layout(location = 1) in vec4 vCol;\n"
        "layout(location = 0) out vec4 outColor;\n"
        "void main() {\n"
        "    vec2 p = vUv * 6.2831853 + vCol.rg * 3.1415926;\n"
        "    float sx = sin(p.x);\n"
        "    float cy = cos(p.y);\n"
        "    float sxy = sin(p.x + p.y);\n"
        "    float cxy = cos(p.x - p.y);\n"
        "    vec3 n = normalize(vec3(sx * 0.45 + cxy * 0.25, cy * 0.45 - sxy * 0.25, 1.0));\n"
        "    vec3 viewDir = normalize(vec3(vUv.x - 0.5, vUv.y - 0.5, 1.2));\n"
        "    vec3 acc = vCol.rgb * 0.12;\n"
        "    for (int i = 0; i < 4; ++i) {\n"
        "        float fi = float(i) * 1.5707963 + vCol.b * 2.0;\n"
        "        vec3 lpos = vec3(cos(fi) * 1.4, sin(fi) * 1.4, 1.1 + 0.2 * float(i));\n"
        "        vec3 ldir = normalize(lpos - vec3(vUv - 0.5, 0.0));\n"
        "        vec3 h = normalize(ldir + viewDir);\n"
        "        float ndl = max(dot(n, ldir), 0.0);\n"
        "        float ndh = max(dot(n, h), 0.0001);\n"
        "        float spec = pow(ndh, 16.0 + 4.0 * float(i));\n"
        "        vec3 lcol = vec3(0.5 + 0.5 * sin(fi), 0.5 + 0.5 * cos(fi), 0.7);\n"
        "        acc += lcol * (vCol.rgb * ndl * 0.35 + vec3(spec * 0.22));\n"
        "    }\n"
        "    outColor = vec4(clamp(acc, 0.0, 1.0), 1.0);\n"
        "}\n",
    },
    {
        "bench_tex2d",
        "frag",
        "#version 450\n"
        "layout(set = 0, binding = 0) uniform sampler2D uTex;\n"
        "layout(location = 0) in vec2 vUv;\n"
        "layout(location = 1) in vec4 vCol;\n"
        "layout(location = 0) out vec4 outColor;\n"
        "void main() {\n"
        "    vec4 t = texture(uTex, vUv);\n"
        "    outColor = vec4(t.rgb * vCol.rgb, 1.0);\n"
        "}\n",
    },
    {
        "bench_aquarium",
        "frag",
        "#version 450\n"
        "layout(set = 0, binding = 0) uniform sampler2D uDiffuse;\n"
        "layout(set = 0, binding = 1) uniform sampler2D uNormalMap;\n"
        "layout(location = 0) in vec2 vUv;\n"
        "layout(location = 1) in vec4 vCol;\n"
        "layout(location = 0) out vec4 outColor;\n"
        "void main() {\n"
        "    vec4 diffTex = texture(uDiffuse, vUv);\n"
        "    vec3 nMap = texture(uNormalMap, vUv).xyz * 2.0 - 1.0;\n"
        "    vec3 n = normalize(nMap + vec3(0.0, 0.0, 0.5));\n"
        "    vec3 l = normalize(vec3(0.45, 0.65, 0.85));\n"
        "    vec3 v = normalize(vec3(0.5 - fract(vUv.x), 0.5 - fract(vUv.y), 1.4));\n"
        "    vec3 h = normalize(l + v);\n"
        "    float ndl = max(dot(n, l), 0.0);\n"
        "    float spec = pow(max(dot(n, h), 0.0001), 24.0) * 0.55;\n"
        "    float rim = pow(1.0 - max(dot(n, v), 0.0), 3.0) * 0.25;\n"
        "    vec3 base = diffTex.rgb * vCol.rgb;\n"
        "    vec3 lit = base * (0.22 + 0.78 * ndl) + vec3(0.85, 0.95, 1.0) * (spec + rim);\n"
        "    float a = clamp(diffTex.a * vCol.a, 0.15, 0.55);\n"
        "    outColor = vec4(clamp(lit, 0.0, 1.0), a);\n"
        "}\n",
    },
    {
        "bench_gouraud",
        "vert",
        "#version 450\n"
        "layout(location = 0) in vec3 inPos;\n"
        "layout(location = 1) in vec2 inUv;\n"
        "layout(location = 2) in vec4 inCol;\n"
        "layout(location = 0) out vec2 vUv;\n"
        "layout(location = 1) out vec4 vCol;\n"
        "void main() {\n"
        "    vec3 n = normalize(vec3(inPos.x * 0.6 + sin(inUv.x * 6.2831853) * 0.3,\n"
        "                            inPos.y * 0.6 + cos(inUv.y * 6.2831853) * 0.3, 1.0));\n"
        "    vec3 l1 = normalize(vec3(0.45, 0.65, 0.80));\n"
        "    vec3 l2 = normalize(vec3(-0.60, 0.35, 0.70));\n"
        "    float d1 = max(dot(n, l1), 0.0);\n"
        "    float d2 = max(dot(n, l2), 0.0);\n"
        "    vec3 h = normalize(l1 + vec3(0.0, 0.0, 1.0));\n"
        "    float spec = pow(max(dot(n, h), 0.0001), 16.0);\n"
        "    vec3 lit = inCol.rgb * (0.18 + 0.68 * d1 + 0.25 * d2) + vec3(spec * 0.35);\n"
        "    gl_Position = vec4(inPos, 1.0);\n"
        "    vUv = inUv;\n"
        "    vCol = vec4(clamp(lit, 0.0, 1.0), inCol.a);\n"
        "}\n",
    },
    {
        "bench_tex_cube",
        "frag",
        "#version 450\n"
        "layout(set = 0, binding = 0) uniform samplerCube uCube;\n"
        "layout(location = 0) in vec2 vUv;\n"
        "layout(location = 1) in vec4 vCol;\n"
        "layout(location = 0) out vec4 outColor;\n"
        "void main() {\n"
        "    float phi = (vUv.x - 0.5) * 6.2831853 + vCol.r * 3.1415926;\n"
        "    float theta = (vUv.y - 0.5) * 3.1415926;\n"
        "    float ct = cos(theta);\n"
        "    vec3 dir = vec3(ct * cos(phi), sin(theta), ct * sin(phi));\n"
        "    vec4 t = texture(uCube, dir);\n"
        "    outColor = vec4(t.rgb * vCol.rgb, 1.0);\n"
        "}\n",
    },
    {
        "bench_blur_gauss9",
        "frag",
        "#version 450\n"
        "layout(set = 0, binding = 0) uniform sampler2D uTex;\n"
        "layout(location = 0) in vec2 vUv;\n"
        "layout(location = 1) in vec4 vCol;\n"
        "layout(location = 0) out vec4 outColor;\n"
        "void main() {\n"
        "    const vec2 stepUv = vec2(1.0 / 512.0, 1.0 / 512.0);\n"
        "    vec3 c = texture(uTex, vUv).rgb * 0.227027;\n"
        "    c += texture(uTex, vUv + vec2( 1.0,  0.0) * stepUv).rgb * 0.1216216;\n"
        "    c += texture(uTex, vUv + vec2(-1.0,  0.0) * stepUv).rgb * 0.1216216;\n"
        "    c += texture(uTex, vUv + vec2( 0.0,  1.0) * stepUv).rgb * 0.1216216;\n"
        "    c += texture(uTex, vUv + vec2( 0.0, -1.0) * stepUv).rgb * 0.1216216;\n"
        "    c += texture(uTex, vUv + vec2( 1.0,  1.0) * stepUv).rgb * 0.0716216;\n"
        "    c += texture(uTex, vUv + vec2(-1.0,  1.0) * stepUv).rgb * 0.0716216;\n"
        "    c += texture(uTex, vUv + vec2( 1.0, -1.0) * stepUv).rgb * 0.0716216;\n"
        "    c += texture(uTex, vUv + vec2(-1.0, -1.0) * stepUv).rgb * 0.0716216;\n"
        "    outColor = vec4(clamp(c * vCol.rgb, 0.0, 1.0), 1.0);\n"
        "}\n",
    },
    {
        "bench_conv_sobel",
        "frag",
        "#version 450\n"
        "layout(set = 0, binding = 0) uniform sampler2D uTex;\n"
        "layout(location = 0) in vec2 vUv;\n"
        "layout(location = 1) in vec4 vCol;\n"
        "layout(location = 0) out vec4 outColor;\n"
        "float luma(vec3 rgb) { return dot(rgb, vec3(0.299, 0.587, 0.114)); }\n"
        "void main() {\n"
        "    const vec2 d = vec2(1.0 / 512.0, 1.0 / 512.0);\n"
        "    float tl = luma(texture(uTex, vUv + vec2(-d.x, -d.y)).rgb);\n"
        "    float tc = luma(texture(uTex, vUv + vec2( 0.0, -d.y)).rgb);\n"
        "    float tr = luma(texture(uTex, vUv + vec2( d.x, -d.y)).rgb);\n"
        "    float ml = luma(texture(uTex, vUv + vec2(-d.x,  0.0)).rgb);\n"
        "    vec3  mc = texture(uTex, vUv).rgb;\n"
        "    float mr = luma(texture(uTex, vUv + vec2( d.x,  0.0)).rgb);\n"
        "    float bl = luma(texture(uTex, vUv + vec2(-d.x,  d.y)).rgb);\n"
        "    float bc = luma(texture(uTex, vUv + vec2( 0.0,  d.y)).rgb);\n"
        "    float br = luma(texture(uTex, vUv + vec2( d.x,  d.y)).rgb);\n"
        "    float gx = -tl - 2.0 * ml - bl + tr + 2.0 * mr + br;\n"
        "    float gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;\n"
        "    float edge = clamp(sqrt(gx * gx + gy * gy), 0.0, 1.0);\n"
        "    vec3 res = mix(mc * 0.25, vCol.rgb, edge);\n"
        "    outColor = vec4(clamp(res, 0.0, 1.0), 1.0);\n"
        "}\n",
    },
    {
        "bench_conv_box5x5",
        "frag",
        "#version 450\n"
        "layout(set = 0, binding = 0) uniform sampler2D uTex;\n"
        "layout(location = 0) in vec2 vUv;\n"
        "layout(location = 1) in vec4 vCol;\n"
        "layout(location = 0) out vec4 outColor;\n"
        "void main() {\n"
        "    const vec2 d = vec2(1.0 / 512.0, 1.0 / 512.0);\n"
        "    vec3 acc = vec3(0.0);\n"
        "    for (int j = -2; j <= 2; ++j) {\n"
        "        for (int i = -2; i <= 2; ++i) {\n"
        "            acc += texture(uTex, vUv + vec2(float(i), float(j)) * d).rgb;\n"
        "        }\n"
        "    }\n"
        "    vec3 avg = acc * (1.0 / 25.0);\n"
        "    outColor = vec4(clamp(avg * vCol.rgb, 0.0, 1.0), 1.0);\n"
        "}\n",
    },
    {
        "bench_phong1",
        "frag",
        "#version 450\n"
        "layout(location = 0) in vec2 vUv;\n"
        "layout(location = 1) in vec4 vCol;\n"
        "layout(location = 0) out vec4 outColor;\n"
        "void main() {\n"
        "    vec2 p = vUv * 6.2831853;\n"
        "    vec3 n = normalize(vec3(sin(p.x) * 0.45, cos(p.y) * 0.45, 1.0));\n"
        "    vec3 l = normalize(vec3(0.50, 0.60, 0.80));\n"
        "    vec3 v = normalize(vec3(0.5 - vUv.x, 0.5 - vUv.y, 1.35));\n"
        "    vec3 h = normalize(l + v);\n"
        "    float ndl = max(dot(n, l), 0.0);\n"
        "    float spec = pow(max(dot(n, h), 0.0001), 32.0);\n"
        "    vec3 lit = vCol.rgb * (0.18 + 0.78 * ndl) + vec3(0.95, 0.92, 0.88) * (spec * 0.55);\n"
        "    outColor = vec4(clamp(lit, 0.0, 1.0), 1.0);\n"
        "}\n",
    },
    {
        "bench_phong_tex",
        "frag",
        "#version 450\n"
        "layout(set = 0, binding = 0) uniform sampler2D uDiffuse;\n"
        "layout(set = 0, binding = 1) uniform sampler2D uNormalMap;\n"
        "layout(location = 0) in vec2 vUv;\n"
        "layout(location = 1) in vec4 vCol;\n"
        "layout(location = 0) out vec4 outColor;\n"
        "void main() {\n"
        "    vec3 albedo = texture(uDiffuse, vUv * 2.0).rgb * vCol.rgb;\n"
        "    vec3 nMap = texture(uNormalMap, vUv * 2.0).xyz * 2.0 - 1.0;\n"
        "    vec3 n = normalize(nMap + vec3(0.0, 0.0, 0.6));\n"
        "    vec3 l = normalize(vec3(0.45, 0.60, 0.85));\n"
        "    vec3 v = normalize(vec3(0.5 - vUv.x, 0.5 - vUv.y, 1.25));\n"
        "    vec3 h = normalize(l + v);\n"
        "    float ndl = max(dot(n, l), 0.0);\n"
        "    float spec = pow(max(dot(n, h), 0.0001), 28.0) * 0.45;\n"
        "    vec3 lit = albedo * (0.20 + 0.80 * ndl) + vec3(0.95, 0.97, 1.0) * spec;\n"
        "    outColor = vec4(clamp(lit, 0.0, 1.0), 1.0);\n"
        "}\n",
    },
    {
        "bench_pbr_ggx",
        "frag",
        "#version 450\n"
        "layout(set = 0, binding = 0) uniform sampler2D uAlbedo;\n"
        "layout(set = 0, binding = 1) uniform sampler2D uNormalMap;\n"
        "layout(location = 0) in vec2 vUv;\n"
        "layout(location = 1) in vec4 vCol;\n"
        "layout(location = 0) out vec4 outColor;\n"
        "const float PI = 3.14159265359;\n"
        "float D_GGX(float ndh, float a2) {\n"
        "    float denom = ndh * ndh * (a2 - 1.0) + 1.0;\n"
        "    return a2 / (PI * denom * denom + 1e-5);\n"
        "}\n"
        "float G_Schlick(float ndx, float k) {\n"
        "    return ndx / (ndx * (1.0 - k) + k + 1e-5);\n"
        "}\n"
        "vec3 F_Schlick(float cosTheta, vec3 F0) {\n"
        "    float x = clamp(1.0 - cosTheta, 0.0, 1.0);\n"
        "    float x2 = x * x;\n"
        "    return F0 + (1.0 - F0) * (x2 * x2 * x);\n"
        "}\n"
        "vec3 evalLight(vec3 N, vec3 V, vec3 L, vec3 lCol, vec3 albedo, vec3 F0, float metallic, float a2, float k) {\n"
        "    vec3 H = normalize(V + L);\n"
        "    float ndl = max(dot(N, L), 0.0);\n"
        "    float ndv = max(dot(N, V), 0.001);\n"
        "    float ndh = max(dot(N, H), 0.0);\n"
        "    float hdv = max(dot(H, V), 0.0);\n"
        "    float D = D_GGX(ndh, a2);\n"
        "    float G = G_Schlick(ndv, k) * G_Schlick(ndl, k);\n"
        "    vec3 F = F_Schlick(hdv, F0);\n"
        "    vec3 spec = (D * G * F) / (4.0 * ndv * ndl + 0.001);\n"
        "    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);\n"
        "    return (kD * albedo / PI + spec) * lCol * ndl;\n"
        "}\n"
        "void main() {\n"
        "    vec4 texA = texture(uAlbedo, vUv);\n"
        "    vec3 nMap = texture(uNormalMap, vUv).xyz * 2.0 - 1.0;\n"
        "    vec3 N = normalize(nMap + vec3(0.0, 0.0, 0.55));\n"
        "    vec3 V = normalize(vec3(0.5 - fract(vUv.x), 0.5 - fract(vUv.y), 1.35));\n"
        "    vec3 albedo = texA.rgb * vCol.rgb;\n"
        "    float roughness = clamp(0.18 + 0.72 * texA.a, 0.08, 0.95);\n"
        "    float metallic = clamp(vCol.r * 0.85, 0.0, 0.95);\n"
        "    float a = roughness * roughness;\n"
        "    float a2 = a * a;\n"
        "    float r1 = roughness + 1.0;\n"
        "    float k = (r1 * r1) * 0.125;\n"
        "    vec3 F0 = mix(vec3(0.04), albedo, metallic);\n"
        "    vec3 L1 = normalize(vec3(0.55, 0.70, 0.85));\n"
        "    vec3 L2 = normalize(vec3(-0.65, 0.35, 0.65));\n"
        "    vec3 Lo = evalLight(N, V, L1, vec3(2.4, 2.2, 1.9), albedo, F0, metallic, a2, k);\n"
        "    Lo += evalLight(N, V, L2, vec3(1.1, 1.4, 2.0), albedo, F0, metallic, a2, k);\n"
        "    vec3 ambient = mix(vec3(0.08, 0.10, 0.14), vec3(0.20, 0.24, 0.28), N.y * 0.5 + 0.5) * albedo;\n"
        "    vec3 c = ambient + Lo;\n"
        "    // ACES filmic tone map + approximate gamma\n"
        "    c = (c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14);\n"
        "    c = pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2));\n"
        "    outColor = vec4(c, 1.0);\n"
        "}\n",
    },
};

enum {
    SH_BASIC_VERT = 0,
    SH_HEAVY_VERT = 1,
    SH_SOLID_FRAG = 2,
    SH_DEPTH_FRAG = 3,
    SH_ALU_FRAG = 4,
    SH_TEX2D_FRAG = 5,
    SH_AQUARIUM_FRAG = 6,
    SH_GOURAUD_VERT = 7,
    SH_TEX_CUBE_FRAG = 8,
    SH_BLUR_GAUSS9_FRAG = 9,
    SH_CONV_SOBEL_FRAG = 10,
    SH_CONV_BOX5X5_FRAG = 11,
    SH_PHONG1_FRAG = 12,
    SH_PHONG_TEX_FRAG = 13,
    SH_PBR_GGX_FRAG = 14,
    SH_COUNT = 15,
};

// ============================================================================
// Core Vulkan Objects & Helpers
// ============================================================================
typedef struct {
    float pos[3];
    float uv[2];
    float col[4];
} BenchVert;

typedef struct {
    float mvp[16];
    float normal_mat[16];
    float wave_params[4];
    float light_dir[4];
} HeavyVsUbo;

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    void* mapped;
    VkDeviceSize size;
} HostBuf;

typedef struct {
    VkImage img;
    VkDeviceMemory mem;
    VkImageView view;
    uint32_t w, h, mips;
    VkFormat fmt;
} ImgObj;

typedef struct {
    VkInstance inst;
    VkPhysicalDevice phys;
    VkPhysicalDeviceProperties props;
    VkPhysicalDeviceMemoryProperties mem_props;
    uint32_t queue_family;
    VkDevice dev;
    VkQueue queue;
    VkCommandPool pool;
    VkFence fence;

    uint32_t size;
    ImgObj color_rt;
    ImgObj depth_rt;
    HostBuf readback_buf;

    // Shared textures & samplers
    ImgObj tex_bilinear;     // 512x512, 1 mip, RGBA8_UNORM
    ImgObj tex_srgb;         // 512x512, 1 mip, RGBA8_SRGB
    ImgObj tex_cube;         // 256x256x6, 1 mip, CUBE RGBA8_UNORM
    ImgObj tex_diffuse_mip;  // 512x512, 10 mips
    ImgObj tex_normal_mip;   // 512x512, 10 mips
    VkSampler samp_nearest;
    VkSampler samp_bilinear;
    VkSampler samp_bilinear_clamp;
    VkSampler samp_trilinear;

    // Shared heavy VS UBO
    HostBuf heavy_ubo;

    // Descriptor layouts, pool, sets
    VkDescriptorPool desc_pool;
    VkDescriptorSetLayout dsl_empty;
    VkDescriptorSetLayout dsl_tex1;
    VkDescriptorSetLayout dsl_tex2;
    VkDescriptorSetLayout dsl_ubo_vs;
    VkDescriptorSet ds_tex_nearest;
    VkDescriptorSet ds_tex_bilinear;
    VkDescriptorSet ds_tex_bilinear_clamp;
    VkDescriptorSet ds_tex_trilinear;
    VkDescriptorSet ds_tex_srgb;
    VkDescriptorSet ds_tex_cube;
    VkDescriptorSet ds_aquarium;
    VkDescriptorSet ds_heavy_vs;

    VkPipelineLayout pl_empty;
    VkPipelineLayout pl_tex1;
    VkPipelineLayout pl_tex2;
    VkPipelineLayout pl_ubo_vs;

    // Shaders
    char spv_dir[512];
    bool owns_spv_dir;
    VkShaderModule shaders[SH_COUNT];
} BenchCtx;

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint32_t find_memory_type(const BenchCtx* c, uint32_t type_bits,
                                 VkMemoryPropertyFlags required) {
    for (uint32_t i = 0; i < c->mem_props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) &&
            (c->mem_props.memoryTypes[i].propertyFlags & required) == required) {
            return i;
        }
    }
    // Fallback to any compatible memory type if exact flags weren't found.
    for (uint32_t i = 0; i < c->mem_props.memoryTypeCount; ++i) {
        if (type_bits & (1u << i)) {
            return i;
        }
    }
    fprintf(stderr, "ERROR: no suitable Vulkan memory type (bits=0x%x, req=0x%x)\n",
            type_bits, required);
    exit(1);
}

static HostBuf create_host_buf(const BenchCtx* c, VkDeviceSize size,
                               VkBufferUsageFlags usage) {
    HostBuf hb;
    memset(&hb, 0, sizeof(hb));
    hb.size = size;
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VK_CHECK(vkCreateBuffer(c->dev, &bci, NULL, &hb.buf));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->dev, hb.buf, &req);
    uint32_t mem_idx = find_memory_type(
        c, req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = mem_idx,
    };
    VK_CHECK(vkAllocateMemory(c->dev, &mai, NULL, &hb.mem));
    VK_CHECK(vkBindBufferMemory(c->dev, hb.buf, hb.mem, 0));
    VK_CHECK(vkMapMemory(c->dev, hb.mem, 0, size, 0, &hb.mapped));
    return hb;
}

static void destroy_host_buf(const BenchCtx* c, HostBuf* hb) {
    if (hb->mapped) {
        vkUnmapMemory(c->dev, hb->mem);
        hb->mapped = NULL;
    }
    if (hb->buf) {
        vkDestroyBuffer(c->dev, hb->buf, NULL);
        hb->buf = VK_NULL_HANDLE;
    }
    if (hb->mem) {
        vkFreeMemory(c->dev, hb->mem, NULL);
        hb->mem = VK_NULL_HANDLE;
    }
}

static ImgObj create_img_2d(const BenchCtx* c, uint32_t w, uint32_t h,
                            uint32_t mips, VkFormat fmt,
                            VkImageUsageFlags usage,
                            VkImageAspectFlags aspect) {
    ImgObj o;
    memset(&o, 0, sizeof(o));
    o.w = w;
    o.h = h;
    o.mips = mips;
    o.fmt = fmt;

    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = fmt,
        .extent = {.width = w, .height = h, .depth = 1},
        .mipLevels = mips,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VK_CHECK(vkCreateImage(c->dev, &ici, NULL, &o.img));
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(c->dev, o.img, &req);
    uint32_t mem_idx =
        find_memory_type(c, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = mem_idx,
    };
    VK_CHECK(vkAllocateMemory(c->dev, &mai, NULL, &o.mem));
    VK_CHECK(vkBindImageMemory(c->dev, o.img, o.mem, 0));

    VkImageViewCreateInfo vci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = o.img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = fmt,
        .subresourceRange = {
            .aspectMask = aspect,
            .baseMipLevel = 0,
            .levelCount = mips,
            .baseArrayLayer = 0,
            .layerCount = 1,
        },
    };
    VK_CHECK(vkCreateImageView(c->dev, &vci, NULL, &o.view));
    return o;
}

static void destroy_img(const BenchCtx* c, ImgObj* o) {
    if (o->view) {
        vkDestroyImageView(c->dev, o->view, NULL);
        o->view = VK_NULL_HANDLE;
    }
    if (o->img) {
        vkDestroyImage(c->dev, o->img, NULL);
        o->img = VK_NULL_HANDLE;
    }
    if (o->mem) {
        vkFreeMemory(c->dev, o->mem, NULL);
        o->mem = VK_NULL_HANDLE;
    }
}

static VkCommandBuffer alloc_cb(const BenchCtx* c) {
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VK_CHECK(vkAllocateCommandBuffers(c->dev, &ai, &cb));
    return cb;
}

static void submit_and_wait(const BenchCtx* c, VkCommandBuffer cb) {
    VK_CHECK(vkResetFences(c->dev, 1, &c->fence));
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cb,
    };
    VK_CHECK(vkQueueSubmit(c->queue, 1, &si, c->fence));
    VK_CHECK(vkWaitForFences(c->dev, 1, &c->fence, VK_TRUE, UINT64_MAX));
}

static void cmd_transition_image(VkCommandBuffer cb, VkImage img,
                                 VkImageAspectFlags aspect, uint32_t mip_levels,
                                 VkImageLayout old_layout,
                                 VkImageLayout new_layout,
                                 VkAccessFlags src_access,
                                 VkAccessFlags dst_access,
                                 VkPipelineStageFlags src_stage,
                                 VkPipelineStageFlags dst_stage) {
    VkImageMemoryBarrier barrier = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = src_access,
        .dstAccessMask = dst_access,
        .oldLayout = old_layout,
        .newLayout = new_layout,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = img,
        .subresourceRange = {
            .aspectMask = aspect,
            .baseMipLevel = 0,
            .levelCount = mip_levels,
            .baseArrayLayer = 0,
            .layerCount = 1,
        },
    };
    vkCmdPipelineBarrier(cb, src_stage, dst_stage, 0, 0, NULL, 0, NULL, 1, &barrier);
}

// ============================================================================
// Shader Compilation via glslangValidator
// ============================================================================
static void compile_and_load_shaders(BenchCtx* c) {
    for (int i = 0; i < SH_COUNT; ++i) {
        const EmbeddedShader* sh = &kShaders[i];
        char glsl_path[768];
        char spv_path[768];
        int n1 = snprintf(glsl_path, sizeof(glsl_path), "%s/%s.%s",
                          c->spv_dir, sh->name, sh->ext);
        int n2 = snprintf(spv_path, sizeof(spv_path), "%s/%s.%s.spv",
                          c->spv_dir, sh->name, sh->ext);
        if (n1 < 0 || (size_t)n1 >= sizeof(glsl_path) ||
            n2 < 0 || (size_t)n2 >= sizeof(spv_path)) {
            fprintf(stderr, "ERROR: shader path too long\n");
            exit(1);
        }

        struct stat st;
        if (stat(spv_path, &st) != 0 || st.st_size <= 0) {
            FILE* fg = fopen(glsl_path, "wb");
            if (!fg) {
                fprintf(stderr, "ERROR: failed to write %s: %s\n",
                        glsl_path, strerror(errno));
                exit(1);
            }
            size_t slen = strlen(sh->src);
            if (fwrite(sh->src, 1, slen, fg) != slen) {
                fprintf(stderr, "ERROR: short write to %s\n", glsl_path);
                fclose(fg);
                exit(1);
            }
            fclose(fg);

            pid_t pid = fork();
            if (pid < 0) {
                fprintf(stderr, "ERROR: fork failed: %s\n", strerror(errno));
                exit(1);
            }
            if (pid == 0) {
                char* argv_exec[] = {
                    (char*)"glslangValidator",
                    (char*)"--quiet",
                    (char*)"--target-env",
                    (char*)"vulkan1.3",
                    (char*)"-V",
                    (char*)"-o",
                    spv_path,
                    glsl_path,
                    NULL,
                };
                // Redirect stdout of glslangValidator to stderr so --json stays clean.
                (void)dup2(STDERR_FILENO, STDOUT_FILENO);
                execvp("glslangValidator", argv_exec);
                fprintf(stderr, "ERROR: failed to exec glslangValidator: %s\n",
                        strerror(errno));
                _exit(127);
            }
            int status = 0;
            if (waitpid(pid, &status, 0) < 0 || !WIFEXITED(status) ||
                WEXITSTATUS(status) != 0) {
                fprintf(stderr, "ERROR: glslangValidator failed on %s\n", glsl_path);
                exit(1);
            }
        }

        FILE* fs = fopen(spv_path, "rb");
        if (!fs) {
            fprintf(stderr, "ERROR: failed to open SPIR-V %s\n", spv_path);
            exit(1);
        }
        if (fseek(fs, 0, SEEK_END) != 0) {
            fprintf(stderr, "ERROR: fseek failed on %s\n", spv_path);
            fclose(fs);
            exit(1);
        }
        long sz = ftell(fs);
        if (sz <= 0 || (sz % 4) != 0) {
            fprintf(stderr, "ERROR: invalid SPIR-V size %ld in %s\n", sz, spv_path);
            fclose(fs);
            exit(1);
        }
        rewind(fs);
        uint32_t* code = (uint32_t*)malloc((size_t)sz);
        if (!code) {
            fprintf(stderr, "ERROR: OOM allocating SPIR-V buffer\n");
            fclose(fs);
            exit(1);
        }
        if (fread(code, 1, (size_t)sz, fs) != (size_t)sz) {
            fprintf(stderr, "ERROR: short read on %s\n", spv_path);
            free(code);
            fclose(fs);
            exit(1);
        }
        fclose(fs);

        VkShaderModuleCreateInfo smci = {
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = (size_t)sz,
            .pCode = code,
        };
        VK_CHECK(vkCreateShaderModule(c->dev, &smci, NULL, &c->shaders[i]));
        free(code);
    }
}

static void cleanup_spv_dir(const BenchCtx* c) {
    if (!c->owns_spv_dir) {
        return;
    }
    for (int i = 0; i < SH_COUNT; ++i) {
        char p[768];
        int n = snprintf(p, sizeof(p), "%s/%s.%s", c->spv_dir, kShaders[i].name,
                         kShaders[i].ext);
        if (n > 0 && (size_t)n < sizeof(p)) {
            unlink(p);
        }
        n = snprintf(p, sizeof(p), "%s/%s.%s.spv", c->spv_dir, kShaders[i].name,
                     kShaders[i].ext);
        if (n > 0 && (size_t)n < sizeof(p)) {
            unlink(p);
        }
    }
    rmdir(c->spv_dir);
}

// ============================================================================
// Procedural Texture + Mipmap Generation & Upload
// ============================================================================
static uint8_t clamp_u8(float v) {
    if (v <= 0.0f) return 0;
    if (v >= 1.0f) return 255;
    return (uint8_t)(v * 255.0f + 0.5f);
}

static void upload_texture_with_mips(const BenchCtx* c, const ImgObj* img,
                                     const uint8_t* mip0, bool is_normal_map) {
    // Compute total staging bytes across all mip levels.
    size_t total_bytes = 0;
    uint32_t mw = img->w, mh = img->h;
    for (uint32_t m = 0; m < img->mips; ++m) {
        total_bytes += (size_t)mw * (size_t)mh * 4u;
        mw = mw > 1 ? mw / 2 : 1;
        mh = mh > 1 ? mh / 2 : 1;
    }

    HostBuf staging = create_host_buf(c, (VkDeviceSize)total_bytes,
                                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    uint8_t* dst_base = (uint8_t*)staging.mapped;
    VkBufferImageCopy regions[16];
    if (img->mips > 16) {
        fprintf(stderr, "ERROR: too many mip levels (%u)\n", img->mips);
        exit(1);
    }

    size_t offset = 0;
    uint32_t prev_w = img->w, prev_h = img->h;
    const uint8_t* prev_ptr = NULL;
    mw = img->w;
    mh = img->h;

    for (uint32_t m = 0; m < img->mips; ++m) {
        uint8_t* cur = dst_base + offset;
        if (m == 0) {
            memcpy(cur, mip0, (size_t)mw * (size_t)mh * 4u);
        } else {
            for (uint32_t y = 0; y < mh; ++y) {
                uint32_t sy0 = y * 2;
                uint32_t sy1 = (sy0 + 1 < prev_h) ? (sy0 + 1) : sy0;
                for (uint32_t x = 0; x < mw; ++x) {
                    uint32_t sx0 = x * 2;
                    uint32_t sx1 = (sx0 + 1 < prev_w) ? (sx0 + 1) : sx0;
                    const uint8_t* p00 = prev_ptr + ((size_t)sy0 * prev_w + sx0) * 4u;
                    const uint8_t* p10 = prev_ptr + ((size_t)sy0 * prev_w + sx1) * 4u;
                    const uint8_t* p01 = prev_ptr + ((size_t)sy1 * prev_w + sx0) * 4u;
                    const uint8_t* p11 = prev_ptr + ((size_t)sy1 * prev_w + sx1) * 4u;
                    uint8_t* out = cur + ((size_t)y * mw + x) * 4u;
                    if (is_normal_map) {
                        float nx = ((p00[0] + p10[0] + p01[0] + p11[0]) * 0.25f / 255.0f) * 2.0f - 1.0f;
                        float ny = ((p00[1] + p10[1] + p01[1] + p11[1]) * 0.25f / 255.0f) * 2.0f - 1.0f;
                        float nz = ((p00[2] + p10[2] + p01[2] + p11[2]) * 0.25f / 255.0f) * 2.0f - 1.0f;
                        float len = sqrtf(nx * nx + ny * ny + nz * nz);
                        if (len < 1e-5f) {
                            nx = 0.0f; ny = 0.0f; nz = 1.0f;
                        } else {
                            nx /= len; ny /= len; nz /= len;
                        }
                        out[0] = clamp_u8(nx * 0.5f + 0.5f);
                        out[1] = clamp_u8(ny * 0.5f + 0.5f);
                        out[2] = clamp_u8(nz * 0.5f + 0.5f);
                        out[3] = 255;
                    } else {
                        for (int ch = 0; ch < 4; ++ch) {
                            out[ch] = (uint8_t)((p00[ch] + p10[ch] + p01[ch] + p11[ch] + 2) >> 2);
                        }
                    }
                }
            }
        }

        regions[m] = (VkBufferImageCopy){
            .bufferOffset = (VkDeviceSize)offset,
            .bufferRowLength = 0,
            .bufferImageHeight = 0,
            .imageSubresource = {
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .mipLevel = m,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
            .imageOffset = {.x = 0, .y = 0, .z = 0},
            .imageExtent = {.width = mw, .height = mh, .depth = 1},
        };

        prev_ptr = cur;
        prev_w = mw;
        prev_h = mh;
        offset += (size_t)mw * (size_t)mh * 4u;
        mw = mw > 1 ? mw / 2 : 1;
        mh = mh > 1 ? mh / 2 : 1;
    }

    VkCommandBuffer cb = alloc_cb(c);
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    cmd_transition_image(
        cb, img->img, VK_IMAGE_ASPECT_COLOR_BIT, img->mips,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        0, VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    vkCmdCopyBufferToImage(cb, staging.buf, img->img,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           img->mips, regions);
    cmd_transition_image(
        cb, img->img, VK_IMAGE_ASPECT_COLOR_BIT, img->mips,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    VK_CHECK(vkEndCommandBuffer(cb));
    submit_and_wait(c, cb);
    vkFreeCommandBuffers(c->dev, c->pool, 1, &cb);
    destroy_host_buf(c, &staging);
}

static void init_shared_textures(BenchCtx* c) {
    const uint32_t TW = 512, TH = 512, MIPS = 10; // 512..1 = 10 mip levels (>= 8)
    uint8_t* diff_px = (uint8_t*)malloc((size_t)TW * TH * 4u);
    uint8_t* norm_px = (uint8_t*)malloc((size_t)TW * TH * 4u);
    if (!diff_px || !norm_px) {
        fprintf(stderr, "ERROR: OOM allocating procedural textures\n");
        exit(1);
    }

    for (uint32_t y = 0; y < TH; ++y) {
        float v = ((float)y + 0.5f) / (float)TH;
        for (uint32_t x = 0; x < TW; ++x) {
            float u = ((float)x + 0.5f) / (float)TW;
            // High-frequency colorful caustic + scale pattern
            int chk = (((x >> 4) + (y >> 4)) & 1);
            float w1 = 0.5f + 0.5f * sinf(u * 16.0f * BENCH_PI) * cosf(v * 16.0f * BENCH_PI);
            float w2 = 0.5f + 0.5f * sinf((u + v) * 24.0f * BENCH_PI);
            float r = (chk ? 0.85f : 0.22f) * (0.55f + 0.45f * w1);
            float g = (0.30f + 0.65f * w2) * (0.60f + 0.40f * v);
            float b = (chk ? 0.30f : 0.90f) * (0.55f + 0.45f * u);
            float a = 0.45f + 0.50f * w1;
            size_t idx = ((size_t)y * TW + x) * 4u;
            diff_px[idx + 0] = clamp_u8(r);
            diff_px[idx + 1] = clamp_u8(g);
            diff_px[idx + 2] = clamp_u8(b);
            diff_px[idx + 3] = clamp_u8(a);

            // Analytical heightfield gradient -> tangent-space normal
            float dhdu = cosf(u * 16.0f * BENCH_PI) * cosf(v * 16.0f * BENCH_PI) * 0.55f +
                         cosf((u + v) * 32.0f * BENCH_PI) * 0.25f;
            float dhdv = -sinf(u * 16.0f * BENCH_PI) * sinf(v * 16.0f * BENCH_PI) * 0.55f +
                         cosf((u + v) * 32.0f * BENCH_PI) * 0.25f;
            float nx = -dhdu;
            float ny = -dhdv;
            float nz = 1.0f;
            float inv = 1.0f / sqrtf(nx * nx + ny * ny + nz * nz);
            norm_px[idx + 0] = clamp_u8(nx * inv * 0.5f + 0.5f);
            norm_px[idx + 1] = clamp_u8(ny * inv * 0.5f + 0.5f);
            norm_px[idx + 2] = clamp_u8(nz * inv * 0.5f + 0.5f);
            norm_px[idx + 3] = 255;
        }
    }

    c->tex_bilinear = create_img_2d(
        c, TW, TH, 1, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);
    c->tex_srgb = create_img_2d(
        c, TW, TH, 1, VK_FORMAT_R8G8B8A8_SRGB,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);
    c->tex_diffuse_mip = create_img_2d(
        c, TW, TH, MIPS, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);
    c->tex_normal_mip = create_img_2d(
        c, TW, TH, MIPS, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);

    upload_texture_with_mips(c, &c->tex_bilinear, diff_px, false);
    upload_texture_with_mips(c, &c->tex_srgb, diff_px, false);
    upload_texture_with_mips(c, &c->tex_diffuse_mip, diff_px, false);
    upload_texture_with_mips(c, &c->tex_normal_mip, norm_px, true);

    free(diff_px);
    free(norm_px);

    // 256x256x6 cubemap environment texture
    {
        const uint32_t CW = 256;
        ImgObj cube;
        memset(&cube, 0, sizeof(cube));
        cube.w = CW;
        cube.h = CW;
        cube.mips = 1;
        cube.fmt = VK_FORMAT_R8G8B8A8_UNORM;
        VkImageCreateInfo ici = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = cube.fmt,
            .extent = {.width = CW, .height = CW, .depth = 1},
            .mipLevels = 1,
            .arrayLayers = 6,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        };
        VK_CHECK(vkCreateImage(c->dev, &ici, NULL, &cube.img));
        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(c->dev, cube.img, &req);
        uint32_t mem_idx =
            find_memory_type(c, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkMemoryAllocateInfo mai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = req.size,
            .memoryTypeIndex = mem_idx,
        };
        VK_CHECK(vkAllocateMemory(c->dev, &mai, NULL, &cube.mem));
        VK_CHECK(vkBindImageMemory(c->dev, cube.img, cube.mem, 0));
        VkImageViewCreateInfo vci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = cube.img,
            .viewType = VK_IMAGE_VIEW_TYPE_CUBE,
            .format = cube.fmt,
            .subresourceRange = {
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = 6,
            },
        };
        VK_CHECK(vkCreateImageView(c->dev, &vci, NULL, &cube.view));
        c->tex_cube = cube;

        size_t face_bytes = (size_t)CW * (size_t)CW * 4u;
        HostBuf stg = create_host_buf(c, (VkDeviceSize)(face_bytes * 6u),
                                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        uint8_t* dst = (uint8_t*)stg.mapped;
        for (uint32_t f = 0; f < 6; ++f) {
            uint8_t* fp = dst + (size_t)f * face_bytes;
            for (uint32_t y = 0; y < CW; ++y) {
                float v = ((float)y + 0.5f) / (float)CW;
                for (uint32_t x = 0; x < CW; ++x) {
                    float u = ((float)x + 0.5f) / (float)CW;
                    float w = 0.5f + 0.5f * sinf((u + 0.15f * (float)f) * 10.0f * BENCH_PI) *
                                            cosf((v + 0.20f * (float)f) * 10.0f * BENCH_PI);
                    size_t idx = ((size_t)y * CW + x) * 4u;
                    fp[idx + 0] = clamp_u8(0.20f + 0.55f * u + 0.25f * ((f & 1u) ? w : (1.0f - w)));
                    fp[idx + 1] = clamp_u8(0.20f + 0.55f * v + 0.25f * (((f >> 1) & 1u) ? w : 0.4f));
                    fp[idx + 2] = clamp_u8(0.25f + 0.50f * w + 0.20f * ((float)f / 5.0f));
                    fp[idx + 3] = 255;
                }
            }
        }
        VkCommandBuffer cb = alloc_cb(c);
        VkCommandBufferBeginInfo bi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));
        VkImageMemoryBarrier b1 = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = 0,
            .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = cube.img,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 6},
        };
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &b1);
        VkBufferImageCopy region = {
            .bufferOffset = 0,
            .bufferRowLength = 0,
            .bufferImageHeight = 0,
            .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 6},
            .imageOffset = {0, 0, 0},
            .imageExtent = {CW, CW, 1},
        };
        vkCmdCopyBufferToImage(cb, stg.buf, cube.img,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        VkImageMemoryBarrier b2 = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = cube.img,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 6},
        };
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, NULL, 0, NULL, 1, &b2);
        VK_CHECK(vkEndCommandBuffer(cb));
        submit_and_wait(c, cb);
        vkFreeCommandBuffers(c->dev, c->pool, 1, &cb);
        destroy_host_buf(c, &stg);
    }

    VkSamplerCreateInfo sci_near = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_NEAREST,
        .minFilter = VK_FILTER_NEAREST,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .minLod = 0.0f,
        .maxLod = 0.0f,
    };
    VK_CHECK(vkCreateSampler(c->dev, &sci_near, NULL, &c->samp_nearest));

    VkSamplerCreateInfo sci_bi = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .minLod = 0.0f,
        .maxLod = 0.0f,
    };
    VK_CHECK(vkCreateSampler(c->dev, &sci_bi, NULL, &c->samp_bilinear));

    VkSamplerCreateInfo sci_bi_clamp = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .minLod = 0.0f,
        .maxLod = 0.0f,
    };
    VK_CHECK(vkCreateSampler(c->dev, &sci_bi_clamp, NULL, &c->samp_bilinear_clamp));

    VkSamplerCreateInfo sci_tri = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .minLod = 0.0f,
        .maxLod = (float)MIPS,
    };
    VK_CHECK(vkCreateSampler(c->dev, &sci_tri, NULL, &c->samp_trilinear));
}

static void init_heavy_vs_ubo(BenchCtx* c) {
    c->heavy_ubo = create_host_buf(c, sizeof(HeavyVsUbo),
                                   VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    HeavyVsUbo* u = (HeavyVsUbo*)c->heavy_ubo.mapped;
    memset(u, 0, sizeof(*u));
    // Column-major MVP: subtle scale + slight tilt keeping [-1,1]x[-1,1] in clip space
    float s = 0.985f;
    u->mvp[0] = s;      u->mvp[4] = 0.008f; u->mvp[8]  = 0.0f;  u->mvp[12] = 0.0f;
    u->mvp[1] = -0.008f; u->mvp[5] = s;     u->mvp[9]  = 0.0f;  u->mvp[13] = 0.0f;
    u->mvp[2] = 0.0f;   u->mvp[6] = 0.0f;   u->mvp[10] = 0.90f; u->mvp[14] = 0.05f;
    u->mvp[3] = 0.0f;   u->mvp[7] = 0.0f;   u->mvp[11] = 0.0f;  u->mvp[15] = 1.0f;

    // Column-major 3D rotation for normal matrix (rotY(0.35) * rotX(0.25))
    float cy = cosf(0.35f), sy = sinf(0.35f);
    float cx = cosf(0.25f), sx = sinf(0.25f);
    u->normal_mat[0] = cy;        u->normal_mat[4] = sy * sx; u->normal_mat[8]  = sy * cx;
    u->normal_mat[1] = 0.0f;      u->normal_mat[5] = cx;      u->normal_mat[9]  = -sx;
    u->normal_mat[2] = -sy;       u->normal_mat[6] = cy * sx; u->normal_mat[10] = cy * cx;
    u->normal_mat[15] = 1.0f;

    u->wave_params[0] = 1.25f;
    u->wave_params[1] = 6.2831853f;
    u->wave_params[2] = 0.015f;
    u->wave_params[3] = 0.0f;

    u->light_dir[0] = 0.40f;
    u->light_dir[1] = 0.50f;
    u->light_dir[2] = 0.7681146f;
    u->light_dir[3] = 0.0f;
}

static void init_descriptors_and_layouts(BenchCtx* c) {
    VkDescriptorSetLayoutCreateInfo empty_ci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
    };
    VK_CHECK(vkCreateDescriptorSetLayout(c->dev, &empty_ci, NULL, &c->dsl_empty));

    VkDescriptorSetLayoutBinding b_tex1 = {
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
    };
    VkDescriptorSetLayoutCreateInfo dsl_tex1_ci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = &b_tex1,
    };
    VK_CHECK(vkCreateDescriptorSetLayout(c->dev, &dsl_tex1_ci, NULL, &c->dsl_tex1));

    VkDescriptorSetLayoutBinding b_tex2[2] = {
        {
            .binding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        },
        {
            .binding = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        },
    };
    VkDescriptorSetLayoutCreateInfo dsl_tex2_ci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 2,
        .pBindings = b_tex2,
    };
    VK_CHECK(vkCreateDescriptorSetLayout(c->dev, &dsl_tex2_ci, NULL, &c->dsl_tex2));

    VkDescriptorSetLayoutBinding b_ubo = {
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
    };
    VkDescriptorSetLayoutCreateInfo dsl_ubo_ci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = &b_ubo,
    };
    VK_CHECK(vkCreateDescriptorSetLayout(c->dev, &dsl_ubo_ci, NULL, &c->dsl_ubo_vs));

    VkPipelineLayoutCreateInfo pl_empty_ci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
    };
    VK_CHECK(vkCreatePipelineLayout(c->dev, &pl_empty_ci, NULL, &c->pl_empty));

    VkPipelineLayoutCreateInfo pl_tex1_ci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &c->dsl_tex1,
    };
    VK_CHECK(vkCreatePipelineLayout(c->dev, &pl_tex1_ci, NULL, &c->pl_tex1));

    VkPipelineLayoutCreateInfo pl_tex2_ci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &c->dsl_tex2,
    };
    VK_CHECK(vkCreatePipelineLayout(c->dev, &pl_tex2_ci, NULL, &c->pl_tex2));

    VkPipelineLayoutCreateInfo pl_ubo_ci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &c->dsl_ubo_vs,
    };
    VK_CHECK(vkCreatePipelineLayout(c->dev, &pl_ubo_ci, NULL, &c->pl_ubo_vs));

    VkDescriptorPoolSize sizes[2] = {
        {.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 16},
        {.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 4},
    };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 16,
        .poolSizeCount = 2,
        .pPoolSizes = sizes,
    };
    VK_CHECK(vkCreateDescriptorPool(c->dev, &dpci, NULL, &c->desc_pool));

    VkDescriptorSetLayout layouts[8] = {
        c->dsl_tex1, c->dsl_tex1, c->dsl_tex1, c->dsl_tex1,
        c->dsl_tex1, c->dsl_tex1, c->dsl_tex2, c->dsl_ubo_vs,
    };
    VkDescriptorSet sets[8] = {0};
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = c->desc_pool,
        .descriptorSetCount = 8,
        .pSetLayouts = layouts,
    };
    VK_CHECK(vkAllocateDescriptorSets(c->dev, &dsai, sets));
    c->ds_tex_nearest        = sets[0];
    c->ds_tex_bilinear       = sets[1];
    c->ds_tex_bilinear_clamp = sets[2];
    c->ds_tex_trilinear      = sets[3];
    c->ds_tex_srgb           = sets[4];
    c->ds_tex_cube           = sets[5];
    c->ds_aquarium           = sets[6];
    c->ds_heavy_vs           = sets[7];

    VkDescriptorImageInfo ii_near = {
        .sampler = c->samp_nearest,
        .imageView = c->tex_bilinear.view,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    VkDescriptorImageInfo ii_bi = {
        .sampler = c->samp_bilinear,
        .imageView = c->tex_bilinear.view,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    VkDescriptorImageInfo ii_bi_clamp = {
        .sampler = c->samp_bilinear_clamp,
        .imageView = c->tex_bilinear.view,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    VkDescriptorImageInfo ii_tri = {
        .sampler = c->samp_trilinear,
        .imageView = c->tex_diffuse_mip.view,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    VkDescriptorImageInfo ii_srgb = {
        .sampler = c->samp_bilinear,
        .imageView = c->tex_srgb.view,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    VkDescriptorImageInfo ii_cube = {
        .sampler = c->samp_bilinear_clamp,
        .imageView = c->tex_cube.view,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    VkDescriptorImageInfo ii_norm = {
        .sampler = c->samp_trilinear,
        .imageView = c->tex_normal_mip.view,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    VkDescriptorBufferInfo bi_ubo = {
        .buffer = c->heavy_ubo.buf,
        .offset = 0,
        .range = sizeof(HeavyVsUbo),
    };

    VkWriteDescriptorSet writes[9] = {
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = c->ds_tex_nearest,
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo = &ii_near,
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = c->ds_tex_bilinear,
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo = &ii_bi,
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = c->ds_tex_bilinear_clamp,
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo = &ii_bi_clamp,
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = c->ds_tex_trilinear,
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo = &ii_tri,
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = c->ds_tex_srgb,
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo = &ii_srgb,
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = c->ds_tex_cube,
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo = &ii_cube,
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = c->ds_aquarium,
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo = &ii_tri,
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = c->ds_aquarium,
            .dstBinding = 1,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo = &ii_norm,
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = c->ds_heavy_vs,
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            .pBufferInfo = &bi_ubo,
        },
    };
    vkUpdateDescriptorSets(c->dev, 9, writes, 0, NULL);
}

// ============================================================================
// Pipeline Creation Helper
// ============================================================================
typedef struct {
    int vs_idx;
    int fs_idx;
    VkPipelineLayout layout;
    VkPrimitiveTopology topology;
    VkCullModeFlags cull_mode;
    bool blend_enable;
    bool depth_test;
    bool depth_write;
    VkCompareOp depth_op;
} PipeDesc;

static VkPipeline create_gfx_pipeline(const BenchCtx* c, const PipeDesc* d) {
    VkPipelineShaderStageCreateInfo stages[2] = {
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = c->shaders[d->vs_idx],
            .pName = "main",
        },
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
            .module = c->shaders[d->fs_idx],
            .pName = "main",
        },
    };

    VkVertexInputBindingDescription vbind = {
        .binding = 0,
        .stride = sizeof(BenchVert),
        .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
    };
    VkVertexInputAttributeDescription vattrs[3] = {
        {
            .location = 0,
            .binding = 0,
            .format = VK_FORMAT_R32G32B32_SFLOAT,
            .offset = offsetof(BenchVert, pos),
        },
        {
            .location = 1,
            .binding = 0,
            .format = VK_FORMAT_R32G32_SFLOAT,
            .offset = offsetof(BenchVert, uv),
        },
        {
            .location = 2,
            .binding = 0,
            .format = VK_FORMAT_R32G32B32A32_SFLOAT,
            .offset = offsetof(BenchVert, col),
        },
    };
    VkPipelineVertexInputStateCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1,
        .pVertexBindingDescriptions = &vbind,
        .vertexAttributeDescriptionCount = 3,
        .pVertexAttributeDescriptions = vattrs,
    };

    VkPipelineInputAssemblyStateCreateInfo ia = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = d->topology,
        .primitiveRestartEnable = VK_FALSE,
    };

    VkViewport vp = {
        .x = 0.0f,
        .y = 0.0f,
        .width = (float)c->size,
        .height = (float)c->size,
        .minDepth = 0.0f,
        .maxDepth = 1.0f,
    };
    VkRect2D sc = {
        .offset = {.x = 0, .y = 0},
        .extent = {.width = c->size, .height = c->size},
    };
    VkPipelineViewportStateCreateInfo vps = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .pViewports = &vp,
        .scissorCount = 1,
        .pScissors = &sc,
    };

    VkPipelineRasterizationStateCreateInfo rs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .depthClampEnable = VK_FALSE,
        .rasterizerDiscardEnable = VK_FALSE,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = d->cull_mode,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .depthBiasEnable = VK_FALSE,
        .lineWidth = 1.0f,
    };

    VkPipelineMultisampleStateCreateInfo ms = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };

    VkPipelineDepthStencilStateCreateInfo ds = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = d->depth_test ? VK_TRUE : VK_FALSE,
        .depthWriteEnable = d->depth_write ? VK_TRUE : VK_FALSE,
        .depthCompareOp = d->depth_op,
        .depthBoundsTestEnable = VK_FALSE,
        .stencilTestEnable = VK_FALSE,
    };

    VkPipelineColorBlendAttachmentState cba = {
        .blendEnable = d->blend_enable ? VK_TRUE : VK_FALSE,
        .srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA,
        .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        .colorBlendOp = VK_BLEND_OP_ADD,
        .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
        .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        .alphaBlendOp = VK_BLEND_OP_ADD,
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
    };
    VkPipelineColorBlendStateCreateInfo cbs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .logicOpEnable = VK_FALSE,
        .attachmentCount = 1,
        .pAttachments = &cba,
    };

    VkFormat color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
    VkPipelineRenderingCreateInfo prci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = 1,
        .pColorAttachmentFormats = &color_fmt,
        .depthAttachmentFormat = VK_FORMAT_D32_SFLOAT,
    };

    VkGraphicsPipelineCreateInfo gpci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &prci,
        .stageCount = 2,
        .pStages = stages,
        .pVertexInputState = &vi,
        .pInputAssemblyState = &ia,
        .pViewportState = &vps,
        .pRasterizationState = &rs,
        .pMultisampleState = &ms,
        .pDepthStencilState = &ds,
        .pColorBlendState = &cbs,
        .layout = d->layout,
    };

    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateGraphicsPipelines(c->dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipe));
    return pipe;
}

// ============================================================================
// Geometry Builders
// ============================================================================
typedef enum {
    QUAD_MODE_SOLID = 0,
    QUAD_MODE_GOURAUD,
    QUAD_MODE_BLEND,
    QUAD_MODE_ALU,
    QUAD_MODE_TEX_NEAREST,
    QUAD_MODE_TEX_BILINEAR,
    QUAD_MODE_TEX_BILINEAR_CLAMP,
    QUAD_MODE_TEX_TRILINEAR,
    QUAD_MODE_TEX_SRGB,
    QUAD_MODE_TEX_CUBE,
    QUAD_MODE_BLUR_GAUSS9,
    QUAD_MODE_CONV_SOBEL,
    QUAD_MODE_CONV_BOX5X5,
    QUAD_MODE_PHONG1,
    QUAD_MODE_PBR_GGX,
    QUAD_MODE_AQUARIUM,
    QUAD_MODE_DEPTH_F2B,
    QUAD_MODE_DEPTH_B2F,
} QuadMode;

static HostBuf build_fullscreen_quads(const BenchCtx* c, uint32_t num_quads,
                                      QuadMode mode, uint32_t* out_verts) {
    uint32_t vcount = num_quads * 6u;
    HostBuf vbo = create_host_buf(c, (VkDeviceSize)vcount * sizeof(BenchVert),
                                  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    BenchVert* v = (BenchVert*)vbo.mapped;

    static const float corners[4][2] = {
        {-1.0f, -1.0f}, // 0: top-left
        {-1.0f,  1.0f}, // 1: bottom-left
        { 1.0f, -1.0f}, // 2: top-right
        { 1.0f,  1.0f}, // 3: bottom-right
    };
    static const float base_uv[4][2] = {
        {0.0f, 0.0f},
        {0.0f, 1.0f},
        {1.0f, 0.0f},
        {1.0f, 1.0f},
    };
    // Two CCW triangles: (0, 1, 2) and (2, 1, 3)
    static const uint32_t tri_idx[6] = {0, 1, 2, 2, 1, 3};

    for (uint32_t q = 0; q < num_quads; ++q) {
        uint32_t layer = q;
        if (mode == QUAD_MODE_DEPTH_B2F) {
            layer = (num_quads - 1u) - q;
        }
        float t = (num_quads > 1u) ? ((float)layer / (float)(num_quads - 1u)) : 0.0f;
        float z = 0.5f;
        float uv_scale = 1.0f;
        float uv_off_x = 0.0f, uv_off_y = 0.0f;

        if (mode == QUAD_MODE_DEPTH_F2B || mode == QUAD_MODE_DEPTH_B2F) {
            z = 0.05f + 0.90f * t;
        } else if (mode == QUAD_MODE_TEX_NEAREST || mode == QUAD_MODE_TEX_BILINEAR ||
                   mode == QUAD_MODE_TEX_SRGB) {
            uv_scale = 1.5f + 0.025f * (float)q;
            uv_off_x = 0.017f * (float)q;
            uv_off_y = 0.023f * (float)q;
        } else if (mode == QUAD_MODE_TEX_BILINEAR_CLAMP) {
            // Span [-0.15, 1.15] so borders exercise CLAMP_TO_EDGE while interior filters linearly
            uv_scale = 1.30f;
            uv_off_x = -0.15f + 0.002f * (float)q;
            uv_off_y = -0.15f + 0.002f * (float)q;
        } else if (mode == QUAD_MODE_BLUR_GAUSS9 || mode == QUAD_MODE_CONV_SOBEL ||
                   mode == QUAD_MODE_CONV_BOX5X5) {
            uv_scale = 1.0f;
            uv_off_x = 0.007f * (float)q;
            uv_off_y = 0.011f * (float)q;
        } else if (mode == QUAD_MODE_TEX_TRILINEAR) {
            // Animated UV scale sweeping LOD ~0.2..6.2 across all 10 mip levels
            float sweep = 3.6f + 3.0f * sinf((float)q * (2.0f * BENCH_PI / 32.0f));
            uv_scale = 1.5f * powf(2.0f, sweep);
            uv_off_x = 0.031f * (float)q;
            uv_off_y = 0.047f * (float)q;
        } else if (mode == QUAD_MODE_AQUARIUM || mode == QUAD_MODE_PBR_GGX) {
            float sweep = 2.2f + 1.8f * sinf((float)q * (2.0f * BENCH_PI / 16.0f));
            uv_scale = 1.5f * powf(2.0f, sweep);
            uv_off_x = 0.041f * (float)q;
            uv_off_y = 0.029f * (float)q;
        }

        BenchVert quad_v[4];
        for (int k = 0; k < 4; ++k) {
            float u = base_uv[k][0];
            float vv = base_uv[k][1];
            quad_v[k].pos[0] = corners[k][0];
            quad_v[k].pos[1] = corners[k][1];
            quad_v[k].pos[2] = z;
            quad_v[k].uv[0] = u * uv_scale + uv_off_x;
            quad_v[k].uv[1] = vv * uv_scale + uv_off_y;

            if (mode == QUAD_MODE_BLEND) {
                quad_v[k].col[0] = 0.15f + 0.70f * u * (0.4f + 0.6f * t);
                quad_v[k].col[1] = 0.15f + 0.70f * vv * (1.0f - 0.5f * t);
                quad_v[k].col[2] = 0.25f + 0.65f * (0.5f + 0.5f * sinf(t * 6.2831853f));
                quad_v[k].col[3] = 0.08f;
            } else if (mode == QUAD_MODE_AQUARIUM) {
                quad_v[k].col[0] = 0.65f + 0.35f * u;
                quad_v[k].col[1] = 0.65f + 0.35f * vv;
                quad_v[k].col[2] = 0.75f + 0.25f * sinf(t * 6.2831853f);
                quad_v[k].col[3] = 0.48f;
            } else if (mode == QUAD_MODE_TEX_NEAREST || mode == QUAD_MODE_TEX_BILINEAR ||
                       mode == QUAD_MODE_TEX_BILINEAR_CLAMP || mode == QUAD_MODE_TEX_TRILINEAR ||
                       mode == QUAD_MODE_TEX_SRGB || mode == QUAD_MODE_TEX_CUBE ||
                       mode == QUAD_MODE_BLUR_GAUSS9 || mode == QUAD_MODE_CONV_SOBEL ||
                       mode == QUAD_MODE_CONV_BOX5X5 || mode == QUAD_MODE_PBR_GGX) {
                quad_v[k].col[0] = 0.75f + 0.25f * u;
                quad_v[k].col[1] = 0.75f + 0.25f * vv;
                quad_v[k].col[2] = 0.80f + 0.20f * t;
                quad_v[k].col[3] = 1.0f;
            } else {
                // Solid, ALU, Depth F2B/B2F (for Depth, depends only on layer so F2B == B2F!)
                quad_v[k].col[0] = 0.20f + 0.60f * u + 0.18f * t;
                quad_v[k].col[1] = 0.20f + 0.60f * vv + 0.15f * sinf((float)layer * 0.3f);
                quad_v[k].col[2] = 0.85f - 0.55f * t;
                quad_v[k].col[3] = 1.0f;
            }
        }

        for (int i = 0; i < 6; ++i) {
            v[q * 6u + (uint32_t)i] = quad_v[tri_idx[i]];
        }
    }

    *out_verts = vcount;
    return vbo;
}

static BenchVert make_grid_vert(uint32_t r, uint32_t c_col, uint32_t grid,
                                float x_min, float x_max, bool heavy_vs) {
    float u = (float)c_col / (float)grid;
    float vv = (float)r / (float)grid;
    BenchVert vert;
    vert.pos[0] = x_min + (x_max - x_min) * u;
    vert.pos[1] = -1.0f + 2.0f * vv;
    vert.pos[2] = 0.5f;
    vert.uv[0] = u;
    vert.uv[1] = vv;
    if (heavy_vs) {
        // Store unit surface normal in col.xyz + wave phase in col.w
        vert.col[0] = 0.0f;
        vert.col[1] = 0.0f;
        vert.col[2] = 1.0f;
        vert.col[3] = u * BENCH_PI + vv * 2.0f;
    } else {
        vert.col[0] = 0.15f + 0.80f * u;
        vert.col[1] = 0.15f + 0.80f * vv;
        vert.col[2] = 0.50f + 0.45f * sinf(u * 2.0f * BENCH_PI) * cosf(vv * 2.0f * BENCH_PI);
        vert.col[3] = 1.0f;
    }
    return vert;
}

// Single degenerate-stitched TRIANGLE_STRIP covering [-1, 1] x [-1, 1] with GxG cells (2*G*G real tris).
static HostBuf build_grid_strip(const BenchCtx* c, uint32_t grid, bool heavy_vs,
                                uint32_t* out_verts) {
    // Each row emits 2*(G+1) vertices (even count -> winding parity preserved across rows).
    // Between rows, emit 2 degenerate stitch vertices: repeat row end, repeat next row start.
    uint64_t count64 = (uint64_t)grid * 2u * (uint64_t)(grid + 1u) +
                       (uint64_t)(grid - 1u) * 2u;
    uint32_t count = (uint32_t)count64;
    HostBuf vbo = create_host_buf(c, (VkDeviceSize)count * sizeof(BenchVert),
                                  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    BenchVert* dst = (BenchVert*)vbo.mapped;
    uint32_t w = 0;

    for (uint32_t r = 0; r < grid; ++r) {
        if (r > 0) {
            // Degenerate stitch preserving even vertex offset -> consistent CCW winding
            dst[w++] = make_grid_vert(r, grid, grid, -1.0f, 1.0f, heavy_vs);
            dst[w++] = make_grid_vert(r, 0, grid, -1.0f, 1.0f, heavy_vs);
        }
        for (uint32_t col = 0; col <= grid; ++col) {
            dst[w++] = make_grid_vert(r, col, grid, -1.0f, 1.0f, heavy_vs);
            dst[w++] = make_grid_vert(r + 1u, col, grid, -1.0f, 1.0f, heavy_vs);
        }
    }
    *out_verts = w;
    return vbo;
}

// Indexed TRIANGLE_LIST covering a GxG grid with (G+1)^2 shared vertices.
// When culled50 is true: x spans [-1, +3] (50% off-screen right frustum) and
// alternating cells have CW winding (50% backface culled).
static void build_grid_indexed(const BenchCtx* c, uint32_t grid, bool culled50,
                               HostBuf* out_vbo, HostBuf* out_ibo,
                               uint32_t* out_unique_verts,
                               uint32_t* out_index_count) {
    uint32_t stride = grid + 1u;
    uint32_t unique_verts = stride * stride;
    uint32_t index_count = grid * grid * 6u;
    float x_max = culled50 ? 3.0f : 1.0f;

    *out_vbo = create_host_buf(c, (VkDeviceSize)unique_verts * sizeof(BenchVert),
                               VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    *out_ibo = create_host_buf(c, (VkDeviceSize)index_count * sizeof(uint32_t),
                               VK_BUFFER_USAGE_INDEX_BUFFER_BIT);

    BenchVert* v = (BenchVert*)out_vbo->mapped;
    for (uint32_t r = 0; r <= grid; ++r) {
        for (uint32_t col = 0; col <= grid; ++col) {
            v[r * stride + col] = make_grid_vert(r, col, grid, -1.0f, x_max, false);
        }
    }

    uint32_t* idx = (uint32_t*)out_ibo->mapped;
    uint32_t k = 0;
    for (uint32_t r = 0; r < grid; ++r) {
        for (uint32_t col = 0; col < grid; ++col) {
            uint32_t i00 = r * stride + col;
            uint32_t i10 = (r + 1u) * stride + col;
            uint32_t i01 = r * stride + (col + 1u);
            uint32_t i11 = (r + 1u) * stride + (col + 1u);
            bool flip_backface = culled50 && (((r + col) & 1u) != 0u);
            if (!flip_backface) {
                // CCW front-facing
                idx[k++] = i00; idx[k++] = i10; idx[k++] = i01;
                idx[k++] = i01; idx[k++] = i10; idx[k++] = i11;
            } else {
                // CW back-facing (culled by VK_CULL_MODE_BACK_BIT)
                idx[k++] = i00; idx[k++] = i01; idx[k++] = i10;
                idx[k++] = i01; idx[k++] = i11; idx[k++] = i10;
            }
        }
    }

    *out_unique_verts = unique_verts;
    *out_index_count = index_count;
}

// ============================================================================
// Readback, Checksum & Statistics
// ============================================================================
typedef struct {
    uint32_t checksum;
    uint64_t nonzero_pixels;
    double avg_rgba[4];
} ReadbackStats;

static ReadbackStats readback_and_hash(const BenchCtx* c) {
    VkCommandBuffer cb = alloc_cb(c);
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    cmd_transition_image(
        cb, c->color_rt.img, VK_IMAGE_ASPECT_COLOR_BIT, 1,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkBufferImageCopy reg = {
        .imageSubresource = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .mipLevel = 0,
            .baseArrayLayer = 0,
            .layerCount = 1,
        },
        .imageExtent = {.width = c->size, .height = c->size, .depth = 1},
    };
    vkCmdCopyImageToBuffer(cb, c->color_rt.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           c->readback_buf.buf, 1, &reg);
    VK_CHECK(vkEndCommandBuffer(cb));
    submit_and_wait(c, cb);
    vkFreeCommandBuffers(c->dev, c->pool, 1, &cb);

    const uint8_t* px = (const uint8_t*)c->readback_buf.mapped;
    uint64_t npix = (uint64_t)c->size * (uint64_t)c->size;
    uint32_t h = 2166136261u; // FNV-1a 32-bit
    uint64_t nonzero = 0;
    uint64_t sum[4] = {0, 0, 0, 0};

    for (uint64_t i = 0; i < npix; ++i) {
        uint8_t r = px[i * 4u + 0u];
        uint8_t g = px[i * 4u + 1u];
        uint8_t b = px[i * 4u + 2u];
        uint8_t a = px[i * 4u + 3u];
        h ^= r; h *= 16777619u;
        h ^= g; h *= 16777619u;
        h ^= b; h *= 16777619u;
        h ^= a; h *= 16777619u;
        if ((r | g | b | a) != 0) {
            nonzero++;
        }
        sum[0] += r;
        sum[1] += g;
        sum[2] += b;
        sum[3] += a;
    }

    ReadbackStats st;
    st.checksum = h;
    st.nonzero_pixels = nonzero;
    for (int ch = 0; ch < 4; ++ch) {
        st.avg_rgba[ch] = (double)sum[ch] / (double)npix;
    }
    return st;
}

static int cmp_double(const void* a, const void* b) {
    double da = *(const double*)a;
    double db = *(const double*)b;
    return (da > db) - (da < db);
}

// ============================================================================
// Benchmark Definitions & Runner
// ============================================================================
typedef enum {
    BENCH_FILL = 0,
    BENCH_STRIP,
    BENCH_INDEXED,
} BenchKind;

typedef enum {
    GRID_SH_SOLID = 0,
    GRID_SH_HEAVY_VS,
    GRID_SH_GOURAUD,
    GRID_SH_PHONG_TEX,
} GridShaderMode;

typedef struct {
    const char* name;
    const char* family;
    BenchKind kind;
    // Fill params
    uint32_t quad_count;
    QuadMode quad_mode;
    // Grid params
    uint32_t grid;
    GridShaderMode grid_shader;
    bool culled50;
} BenchSpec;

static const BenchSpec kBenchmarks[] = {
    // Family 1: Fillrate — Solid, Gouraud, Blend, Hi-Z Depth
    {"fill_solid_64",                "fillrate",   BENCH_FILL,    64, QUAD_MODE_SOLID,              0, GRID_SH_SOLID,     false},
    {"fill_gouraud_64",              "fillrate",   BENCH_FILL,    64, QUAD_MODE_GOURAUD,            0, GRID_SH_SOLID,     false},
    {"fill_blend_64",                "fillrate",   BENCH_FILL,    64, QUAD_MODE_BLEND,              0, GRID_SH_SOLID,     false},
    {"fill_depth_hiz_front2back_64", "fillrate",   BENCH_FILL,    64, QUAD_MODE_DEPTH_F2B,          0, GRID_SH_SOLID,     false},
    {"fill_depth_back2front_64",     "fillrate",   BENCH_FILL,    64, QUAD_MODE_DEPTH_B2F,          0, GRID_SH_SOLID,     false},

    // Family 2: Texture Modes & Image Filters / Convolution
    {"fill_tex2d_nearest_64",        "tex_filter", BENCH_FILL,    64, QUAD_MODE_TEX_NEAREST,        0, GRID_SH_SOLID,     false},
    {"fill_tex2d_bilinear_64",       "tex_filter", BENCH_FILL,    64, QUAD_MODE_TEX_BILINEAR,       0, GRID_SH_SOLID,     false},
    {"fill_tex2d_bilinear_clamp_64", "tex_filter", BENCH_FILL,    64, QUAD_MODE_TEX_BILINEAR_CLAMP, 0, GRID_SH_SOLID,     false},
    {"fill_tex2d_trilinear_64",      "tex_filter", BENCH_FILL,    64, QUAD_MODE_TEX_TRILINEAR,      0, GRID_SH_SOLID,     false},
    {"fill_tex_srgb_64",             "tex_filter", BENCH_FILL,    64, QUAD_MODE_TEX_SRGB,           0, GRID_SH_SOLID,     false},
    {"fill_tex_cubemap_64",          "tex_filter", BENCH_FILL,    64, QUAD_MODE_TEX_CUBE,           0, GRID_SH_SOLID,     false},
    {"fill_blur_gauss9_32",          "tex_filter", BENCH_FILL,    32, QUAD_MODE_BLUR_GAUSS9,        0, GRID_SH_SOLID,     false},
    {"fill_conv3x3_sobel_32",        "tex_filter", BENCH_FILL,    32, QUAD_MODE_CONV_SOBEL,         0, GRID_SH_SOLID,     false},
    {"fill_conv5x5_box_16",          "tex_filter", BENCH_FILL,    16, QUAD_MODE_CONV_BOX5X5,        0, GRID_SH_SOLID,     false},

    // Family 3: Lighting & Increasing Fragment Shader Complexity
    {"fill_phong_1light_32",         "lighting",   BENCH_FILL,    32, QUAD_MODE_PHONG1,             0, GRID_SH_SOLID,     false},
    {"fill_aquarium_like_32",        "lighting",   BENCH_FILL,    32, QUAD_MODE_AQUARIUM,           0, GRID_SH_SOLID,     false},
    {"fill_alu_64",                  "lighting",   BENCH_FILL,    64, QUAD_MODE_ALU,                0, GRID_SH_SOLID,     false},
    {"fill_pbr_ggx_16",              "lighting",   BENCH_FILL,    16, QUAD_MODE_PBR_GGX,            0, GRID_SH_SOLID,     false},

    // Family 4: Geometry vs. Fragment Balance — Triangle Sizes & Richer Shaders
    {"strip_g4_256px",               "geometry",   BENCH_STRIP,    0, QUAD_MODE_SOLID,              4, GRID_SH_SOLID,     false},
    {"strip_g16_64px",               "geometry",   BENCH_STRIP,    0, QUAD_MODE_SOLID,             16, GRID_SH_SOLID,     false},
    {"strip_g64_16px",               "geometry",   BENCH_STRIP,    0, QUAD_MODE_SOLID,             64, GRID_SH_SOLID,     false},
    {"strip_g128_8px",               "geometry",   BENCH_STRIP,    0, QUAD_MODE_SOLID,            128, GRID_SH_SOLID,     false},
    {"strip_g256_4px",               "geometry",   BENCH_STRIP,    0, QUAD_MODE_SOLID,            256, GRID_SH_SOLID,     false},
    {"strip_g512_2px",               "geometry",   BENCH_STRIP,    0, QUAD_MODE_SOLID,            512, GRID_SH_SOLID,     false},
    {"strip_g768_1p3px",             "geometry",   BENCH_STRIP,    0, QUAD_MODE_SOLID,            768, GRID_SH_SOLID,     false},
    {"strip_g512_2px_heavy_vs",      "geometry",   BENCH_STRIP,    0, QUAD_MODE_SOLID,            512, GRID_SH_HEAVY_VS,  false},
    {"strip_g64_16px_gouraud",       "geometry",   BENCH_STRIP,    0, QUAD_MODE_SOLID,             64, GRID_SH_GOURAUD,   false},
    {"strip_g256_4px_gouraud",       "geometry",   BENCH_STRIP,    0, QUAD_MODE_SOLID,            256, GRID_SH_GOURAUD,   false},
    {"strip_g512_2px_gouraud",       "geometry",   BENCH_STRIP,    0, QUAD_MODE_SOLID,            512, GRID_SH_GOURAUD,   false},
    {"strip_g64_16px_phong_tex",     "geometry",   BENCH_STRIP,    0, QUAD_MODE_SOLID,             64, GRID_SH_PHONG_TEX, false},
    {"strip_g256_4px_phong_tex",     "geometry",   BENCH_STRIP,    0, QUAD_MODE_SOLID,            256, GRID_SH_PHONG_TEX, false},
    {"strip_g512_2px_phong_tex",     "geometry",   BENCH_STRIP,    0, QUAD_MODE_SOLID,            512, GRID_SH_PHONG_TEX, false},
    {"indexed_g256_4px",             "geometry",   BENCH_INDEXED,  0, QUAD_MODE_SOLID,            256, GRID_SH_SOLID,     false},
    {"indexed_g512_2px",             "geometry",   BENCH_INDEXED,  0, QUAD_MODE_SOLID,            512, GRID_SH_SOLID,     false},
    {"indexed_g512_2px_culled50",    "geometry",   BENCH_INDEXED,  0, QUAD_MODE_SOLID,            512, GRID_SH_SOLID,     true },
    {"indexed_g256_4px_phong_tex",   "geometry",   BENCH_INDEXED,  0, QUAD_MODE_SOLID,            256, GRID_SH_PHONG_TEX, false},
    {"indexed_g512_2px_phong_tex",   "geometry",   BENCH_INDEXED,  0, QUAD_MODE_SOLID,            512, GRID_SH_PHONG_TEX, false},
};

static const size_t kNumBenchmarks = sizeof(kBenchmarks) / sizeof(kBenchmarks[0]);

typedef struct {
    const BenchSpec* spec;
    double median_ms;
    double mean_ms;
    double min_ms;
    double max_ms;
    double mpix_s;
    double mtris_s;
    double mverts_s;
    uint64_t shaded_pixels;
    uint64_t tris;
    uint64_t verts;
    uint64_t unique_verts;
    ReadbackStats rb;
} BenchResult;

static BenchResult run_one_bench(const BenchCtx* c, const BenchSpec* spec,
                                 uint32_t warmup, uint32_t iters) {
    PipeDesc pd;
    memset(&pd, 0, sizeof(pd));
    pd.vs_idx = SH_BASIC_VERT;
    pd.fs_idx = SH_SOLID_FRAG;
    pd.layout = c->pl_empty;
    pd.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    pd.cull_mode = VK_CULL_MODE_BACK_BIT;
    pd.blend_enable = false;
    pd.depth_test = false;
    pd.depth_write = false;
    pd.depth_op = VK_COMPARE_OP_LESS;

    VkDescriptorSet bind_ds = VK_NULL_HANDLE;
    HostBuf vbo;
    HostBuf ibo;
    memset(&vbo, 0, sizeof(vbo));
    memset(&ibo, 0, sizeof(ibo));
    bool is_indexed = false;
    uint32_t draw_count = 0;
    uint64_t tris = 0;
    uint64_t verts = 0;
    uint64_t unique_verts = 0;
    uint64_t shaded_pixels = 0;
    uint64_t viewport_px = (uint64_t)c->size * (uint64_t)c->size;

    if (spec->kind == BENCH_FILL) {
        pd.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        switch (spec->quad_mode) {
            case QUAD_MODE_SOLID:
                pd.fs_idx = SH_SOLID_FRAG;
                break;
            case QUAD_MODE_GOURAUD:
                pd.vs_idx = SH_GOURAUD_VERT;
                pd.fs_idx = SH_SOLID_FRAG;
                break;
            case QUAD_MODE_BLEND:
                pd.fs_idx = SH_SOLID_FRAG;
                pd.blend_enable = true;
                break;
            case QUAD_MODE_ALU:
                pd.fs_idx = SH_ALU_FRAG;
                break;
            case QUAD_MODE_TEX_NEAREST:
                pd.fs_idx = SH_TEX2D_FRAG;
                pd.layout = c->pl_tex1;
                bind_ds = c->ds_tex_nearest;
                break;
            case QUAD_MODE_TEX_BILINEAR:
                pd.fs_idx = SH_TEX2D_FRAG;
                pd.layout = c->pl_tex1;
                bind_ds = c->ds_tex_bilinear;
                break;
            case QUAD_MODE_TEX_BILINEAR_CLAMP:
                pd.fs_idx = SH_TEX2D_FRAG;
                pd.layout = c->pl_tex1;
                bind_ds = c->ds_tex_bilinear_clamp;
                break;
            case QUAD_MODE_TEX_TRILINEAR:
                pd.fs_idx = SH_TEX2D_FRAG;
                pd.layout = c->pl_tex1;
                bind_ds = c->ds_tex_trilinear;
                break;
            case QUAD_MODE_TEX_SRGB:
                pd.fs_idx = SH_TEX2D_FRAG;
                pd.layout = c->pl_tex1;
                bind_ds = c->ds_tex_srgb;
                break;
            case QUAD_MODE_TEX_CUBE:
                pd.fs_idx = SH_TEX_CUBE_FRAG;
                pd.layout = c->pl_tex1;
                bind_ds = c->ds_tex_cube;
                break;
            case QUAD_MODE_BLUR_GAUSS9:
                pd.fs_idx = SH_BLUR_GAUSS9_FRAG;
                pd.layout = c->pl_tex1;
                bind_ds = c->ds_tex_bilinear;
                break;
            case QUAD_MODE_CONV_SOBEL:
                pd.fs_idx = SH_CONV_SOBEL_FRAG;
                pd.layout = c->pl_tex1;
                bind_ds = c->ds_tex_bilinear;
                break;
            case QUAD_MODE_CONV_BOX5X5:
                pd.fs_idx = SH_CONV_BOX5X5_FRAG;
                pd.layout = c->pl_tex1;
                bind_ds = c->ds_tex_bilinear;
                break;
            case QUAD_MODE_PHONG1:
                pd.fs_idx = SH_PHONG1_FRAG;
                break;
            case QUAD_MODE_PBR_GGX:
                pd.fs_idx = SH_PBR_GGX_FRAG;
                pd.layout = c->pl_tex2;
                bind_ds = c->ds_aquarium;
                break;
            case QUAD_MODE_AQUARIUM:
                pd.fs_idx = SH_AQUARIUM_FRAG;
                pd.layout = c->pl_tex2;
                pd.blend_enable = true;
                bind_ds = c->ds_aquarium;
                break;
            case QUAD_MODE_DEPTH_F2B:
            case QUAD_MODE_DEPTH_B2F:
                pd.fs_idx = SH_DEPTH_FRAG;
                pd.depth_test = true;
                pd.depth_write = true;
                pd.depth_op = VK_COMPARE_OP_LESS;
                break;
        }
        vbo = build_fullscreen_quads(c, spec->quad_count, spec->quad_mode, &draw_count);
        tris = (uint64_t)spec->quad_count * 2u;
        verts = draw_count;
        unique_verts = draw_count;
        shaded_pixels = (uint64_t)spec->quad_count * viewport_px;
    } else if (spec->kind == BENCH_STRIP) {
        pd.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
        pd.depth_test = true;
        pd.depth_write = true;
        pd.depth_op = VK_COMPARE_OP_LESS_OR_EQUAL;
        bool is_heavy = (spec->grid_shader == GRID_SH_HEAVY_VS);
        if (spec->grid_shader == GRID_SH_HEAVY_VS) {
            pd.vs_idx = SH_HEAVY_VERT;
            pd.layout = c->pl_ubo_vs;
            bind_ds = c->ds_heavy_vs;
        } else if (spec->grid_shader == GRID_SH_GOURAUD) {
            pd.vs_idx = SH_GOURAUD_VERT;
        } else if (spec->grid_shader == GRID_SH_PHONG_TEX) {
            pd.vs_idx = SH_GOURAUD_VERT;
            pd.fs_idx = SH_PHONG_TEX_FRAG;
            pd.layout = c->pl_tex2;
            bind_ds = c->ds_aquarium;
        }
        vbo = build_grid_strip(c, spec->grid, is_heavy, &draw_count);
        tris = (uint64_t)spec->grid * (uint64_t)spec->grid * 2u;
        verts = draw_count;
        unique_verts = draw_count;
        shaded_pixels = viewport_px;
    } else {
        is_indexed = true;
        pd.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        pd.depth_test = true;
        pd.depth_write = true;
        pd.depth_op = VK_COMPARE_OP_LESS_OR_EQUAL;
        if (spec->grid_shader == GRID_SH_GOURAUD) {
            pd.vs_idx = SH_GOURAUD_VERT;
        } else if (spec->grid_shader == GRID_SH_PHONG_TEX) {
            pd.vs_idx = SH_GOURAUD_VERT;
            pd.fs_idx = SH_PHONG_TEX_FRAG;
            pd.layout = c->pl_tex2;
            bind_ds = c->ds_aquarium;
        }
        uint32_t uverts = 0;
        build_grid_indexed(c, spec->grid, spec->culled50, &vbo, &ibo,
                           &uverts, &draw_count);
        tris = (uint64_t)spec->grid * (uint64_t)spec->grid * 2u;
        verts = draw_count;
        unique_verts = uverts;
        shaded_pixels = spec->culled50 ? (viewport_px / 2u) : viewport_px;
    }

    VkPipeline pipe = create_gfx_pipeline(c, &pd);

    // Pre-record a reusable command buffer so timing excludes CPU recording overhead.
    VkCommandBuffer cb = alloc_cb(c);
    VkCommandBufferBeginInfo cbbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = 0,
    };
    VK_CHECK(vkBeginCommandBuffer(cb, &cbbi));

    cmd_transition_image(
        cb, c->color_rt.img, VK_IMAGE_ASPECT_COLOR_BIT, 1,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
    cmd_transition_image(
        cb, c->depth_rt.img, VK_IMAGE_ASPECT_DEPTH_BIT, 1,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        0, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
               VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT);

    VkRenderingAttachmentInfo color_att = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = c->color_rt.view,
        .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue = {.color = {.float32 = {0.0f, 0.0f, 0.0f, 0.0f}}},
    };
    VkRenderingAttachmentInfo depth_att = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = c->depth_rt.view,
        .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue = {.depthStencil = {.depth = 1.0f, .stencil = 0}},
    };
    VkRenderingInfo ri = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = {
            .offset = {.x = 0, .y = 0},
            .extent = {.width = c->size, .height = c->size},
        },
        .layerCount = 1,
        .colorAttachmentCount = 1,
        .pColorAttachments = &color_att,
        .pDepthAttachment = &depth_att,
    };

    vkCmdBeginRendering(cb, &ri);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    if (bind_ds != VK_NULL_HANDLE) {
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pd.layout,
                                0, 1, &bind_ds, 0, NULL);
    }
    VkDeviceSize vb_off = 0;
    vkCmdBindVertexBuffers(cb, 0, 1, &vbo.buf, &vb_off);
    if (is_indexed) {
        vkCmdBindIndexBuffer(cb, ibo.buf, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cb, draw_count, 1, 0, 0, 0);
    } else {
        vkCmdDraw(cb, draw_count, 1, 0, 0);
    }
    vkCmdEndRendering(cb);
    VK_CHECK(vkEndCommandBuffer(cb));

    // Warmup iteration(s)
    for (uint32_t w = 0; w < warmup; ++w) {
        submit_and_wait(c, cb);
    }

    // Timed iterations
    double* samples_ms = (double*)malloc((size_t)iters * sizeof(double));
    if (!samples_ms) {
        fprintf(stderr, "ERROR: OOM allocating timing samples\n");
        exit(1);
    }
    double sum_ms = 0.0;
    for (uint32_t it = 0; it < iters; ++it) {
        double t0 = now_sec();
        submit_and_wait(c, cb);
        double t1 = now_sec();
        double dt_ms = (t1 - t0) * 1000.0;
        samples_ms[it] = dt_ms;
        sum_ms += dt_ms;
    }

    qsort(samples_ms, (size_t)iters, sizeof(double), cmp_double);
    double median_ms = (iters & 1u)
                           ? samples_ms[iters / 2u]
                           : 0.5 * (samples_ms[iters / 2u - 1u] + samples_ms[iters / 2u]);
    double min_ms = samples_ms[0];
    double max_ms = samples_ms[iters - 1u];
    double mean_ms = sum_ms / (double)iters;
    free(samples_ms);

    // Readback & verify checksum outside the timing loop
    ReadbackStats rb = readback_and_hash(c);

    // Clean up per-benchmark resources
    vkFreeCommandBuffers(c->dev, c->pool, 1, &cb);
    vkDestroyPipeline(c->dev, pipe, NULL);
    destroy_host_buf(c, &vbo);
    if (is_indexed) {
        destroy_host_buf(c, &ibo);
    }

    double sec = median_ms * 1e-3;
    if (sec < 1e-9) {
        sec = 1e-9;
    }
    BenchResult r;
    r.spec = spec;
    r.median_ms = median_ms;
    r.mean_ms = mean_ms;
    r.min_ms = min_ms;
    r.max_ms = max_ms;
    r.mpix_s = ((double)shaded_pixels / 1e6) / sec;
    r.mtris_s = ((double)tris / 1e6) / sec;
    r.mverts_s = ((double)verts / 1e6) / sec;
    r.shaded_pixels = shaded_pixels;
    r.tris = tris;
    r.verts = verts;
    r.unique_verts = unique_verts;
    r.rb = rb;
    return r;
}

// ============================================================================
// Context Initialization / Teardown
// ============================================================================
static void ctx_init(BenchCtx* c, uint32_t size, const char* spv_dir_arg) {
    memset(c, 0, sizeof(*c));
    c->size = size;

    if (spv_dir_arg && spv_dir_arg[0] != '\0') {
        int n = snprintf(c->spv_dir, sizeof(c->spv_dir), "%s", spv_dir_arg);
        if (n < 0 || (size_t)n >= sizeof(c->spv_dir)) {
            fprintf(stderr, "ERROR: --spv-dir path too long\n");
            exit(1);
        }
        (void)mkdir(c->spv_dir, 0755);
        c->owns_spv_dir = false;
    } else {
        int n = snprintf(c->spv_dir, sizeof(c->spv_dir), "/tmp/vrooom_bench_spv_XXXXXX");
        if (n < 0 || (size_t)n >= sizeof(c->spv_dir) || !mkdtemp(c->spv_dir)) {
            fprintf(stderr, "ERROR: mkdtemp failed: %s\n", strerror(errno));
            exit(1);
        }
        c->owns_spv_dir = true;
    }

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "vrooom_bench_suite",
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VK_CHECK(vkCreateInstance(&ici, NULL, &c->inst));

    uint32_t pd_count = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(c->inst, &pd_count, NULL));
    if (pd_count == 0) {
        fprintf(stderr, "ERROR: no Vulkan physical devices found\n");
        exit(1);
    }
    VkPhysicalDevice* pds = (VkPhysicalDevice*)malloc(pd_count * sizeof(VkPhysicalDevice));
    VK_CHECK(vkEnumeratePhysicalDevices(c->inst, &pd_count, pds));
    c->phys = pds[0];
    free(pds);

    vkGetPhysicalDeviceProperties(c->phys, &c->props);
    vkGetPhysicalDeviceMemoryProperties(c->phys, &c->mem_props);

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(c->phys, &qf_count, NULL);
    VkQueueFamilyProperties* qfs =
        (VkQueueFamilyProperties*)malloc(qf_count * sizeof(VkQueueFamilyProperties));
    vkGetPhysicalDeviceQueueFamilyProperties(c->phys, &qf_count, qfs);
    c->queue_family = UINT32_MAX;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if (qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
            c->queue_family = i;
            break;
        }
    }
    free(qfs);
    if (c->queue_family == UINT32_MAX) {
        fprintf(stderr, "ERROR: no graphics queue family found\n");
        exit(1);
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = c->queue_family,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkPhysicalDeviceDynamicRenderingFeatures drf = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES,
        .dynamicRendering = VK_TRUE,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &drf,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
    };
    VK_CHECK(vkCreateDevice(c->phys, &dci, NULL, &c->dev));
    vkGetDeviceQueue(c->dev, c->queue_family, 0, &c->queue);

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = c->queue_family,
    };
    VK_CHECK(vkCreateCommandPool(c->dev, &cpci, NULL, &c->pool));

    VkFenceCreateInfo fci = {
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
    };
    VK_CHECK(vkCreateFence(c->dev, &fci, NULL, &c->fence));

    c->color_rt = create_img_2d(
        c, size, size, 1, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);
    c->depth_rt = create_img_2d(
        c, size, size, 1, VK_FORMAT_D32_SFLOAT,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
        VK_IMAGE_ASPECT_DEPTH_BIT);
    c->readback_buf = create_host_buf(
        c, (VkDeviceSize)size * (VkDeviceSize)size * 4u,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT);

    compile_and_load_shaders(c);
    init_shared_textures(c);
    init_heavy_vs_ubo(c);
    init_descriptors_and_layouts(c);
}

static void ctx_destroy(BenchCtx* c) {
    vkDeviceWaitIdle(c->dev);
    for (int i = 0; i < SH_COUNT; ++i) {
        if (c->shaders[i]) {
            vkDestroyShaderModule(c->dev, c->shaders[i], NULL);
        }
    }
    vkDestroyDescriptorPool(c->dev, c->desc_pool, NULL);
    vkDestroyPipelineLayout(c->dev, c->pl_empty, NULL);
    vkDestroyPipelineLayout(c->dev, c->pl_tex1, NULL);
    vkDestroyPipelineLayout(c->dev, c->pl_tex2, NULL);
    vkDestroyPipelineLayout(c->dev, c->pl_ubo_vs, NULL);
    vkDestroyDescriptorSetLayout(c->dev, c->dsl_empty, NULL);
    vkDestroyDescriptorSetLayout(c->dev, c->dsl_tex1, NULL);
    vkDestroyDescriptorSetLayout(c->dev, c->dsl_tex2, NULL);
    vkDestroyDescriptorSetLayout(c->dev, c->dsl_ubo_vs, NULL);

    vkDestroySampler(c->dev, c->samp_nearest, NULL);
    vkDestroySampler(c->dev, c->samp_bilinear, NULL);
    vkDestroySampler(c->dev, c->samp_bilinear_clamp, NULL);
    vkDestroySampler(c->dev, c->samp_trilinear, NULL);
    destroy_img(c, &c->tex_bilinear);
    destroy_img(c, &c->tex_srgb);
    destroy_img(c, &c->tex_cube);
    destroy_img(c, &c->tex_diffuse_mip);
    destroy_img(c, &c->tex_normal_mip);
    destroy_host_buf(c, &c->heavy_ubo);

    destroy_host_buf(c, &c->readback_buf);
    destroy_img(c, &c->depth_rt);
    destroy_img(c, &c->color_rt);

    vkDestroyFence(c->dev, c->fence, NULL);
    vkDestroyCommandPool(c->dev, c->pool, NULL);
    vkDestroyDevice(c->dev, NULL);
    vkDestroyInstance(c->inst, NULL);
    cleanup_spv_dir(c);
}

// ============================================================================
// Output Formatting (Aligned Table & JSON)
// ============================================================================
static void print_json_escaped(const char* s) {
    putchar('"');
    for (; *s; ++s) {
        unsigned char ch = (unsigned char)*s;
        if (ch == '"') {
            fputs("\\\"", stdout);
        } else if (ch == '\\') {
            fputs("\\\\", stdout);
        } else if (ch < 0x20) {
            printf("\\u%04x", (unsigned)ch);
        } else {
            putchar((int)ch);
        }
    }
    putchar('"');
}

static void print_json(const BenchCtx* c, const BenchResult* res, size_t count,
                       uint32_t warmup, uint32_t iters) {
    printf("{\n");
    printf("  \"device\": ");
    print_json_escaped(c->props.deviceName);
    printf(",\n");
    printf("  \"size\": %u,\n", c->size);
    printf("  \"warmup\": %u,\n", warmup);
    printf("  \"iters\": %u,\n", iters);
    printf("  \"benchmarks\": [\n");
    for (size_t i = 0; i < count; ++i) {
        const BenchResult* r = &res[i];
        printf("    {\n");
        printf("      \"name\": \"%s\",\n", r->spec->name);
        printf("      \"family\": \"%s\",\n", r->spec->family);
        printf("      \"median_ms\": %.4f,\n", r->median_ms);
        printf("      \"mean_ms\": %.4f,\n", r->mean_ms);
        printf("      \"min_ms\": %.4f,\n", r->min_ms);
        printf("      \"max_ms\": %.4f,\n", r->max_ms);
        printf("      \"mpix_s\": %.3f,\n", r->mpix_s);
        printf("      \"mtris_s\": %.4f,\n", r->mtris_s);
        printf("      \"mverts_s\": %.4f,\n", r->mverts_s);
        printf("      \"shaded_pixels\": %llu,\n",
               (unsigned long long)r->shaded_pixels);
        printf("      \"tris\": %llu,\n", (unsigned long long)r->tris);
        printf("      \"verts\": %llu,\n", (unsigned long long)r->verts);
        printf("      \"unique_verts\": %llu,\n",
               (unsigned long long)r->unique_verts);
        printf("      \"checksum\": \"0x%08x\",\n", r->rb.checksum);
        printf("      \"nonzero_pixels\": %llu,\n",
               (unsigned long long)r->rb.nonzero_pixels);
        printf("      \"avg_rgba\": [%.2f, %.2f, %.2f, %.2f]\n",
               r->rb.avg_rgba[0], r->rb.avg_rgba[1],
               r->rb.avg_rgba[2], r->rb.avg_rgba[3]);
        printf("    }%s\n", (i + 1u < count) ? "," : "");
    }
    printf("  ]\n");
    printf("}\n");
}

static void print_table_header(const BenchCtx* c, uint32_t warmup, uint32_t iters) {
    printf("Device : %s\n", c->props.deviceName);
    printf("Config : %ux%u RGBA8+D32F | warmup=%u | iters=%u",
           c->size, c->size, warmup, iters);
    if (getenv("VROOOM_WAVE_WIDTH")) {
        printf(" | VROOOM_WAVE_WIDTH=%s", getenv("VROOOM_WAVE_WIDTH"));
    }
    if (getenv("VROOOM_THREADS")) {
        printf(" | VROOOM_THREADS=%s", getenv("VROOOM_THREADS"));
    }
    if (getenv("LP_NUM_THREADS")) {
        printf(" | LP_NUM_THREADS=%s", getenv("LP_NUM_THREADS"));
    }
    printf("\n\n");
    printf("%-30s | %9s | %10s | %10s | %10s | %-10s\n",
           "Benchmark", "Time (ms)", "MPix/s", "MTris/s", "MVerts/s", "Checksum");
    printf("-------------------------------+-----------+------------+------------+------------+-----------\n");
}

static void print_table_row(const BenchResult* r) {
    printf("%-30s | %9.3f | %10.2f | %10.3f | %10.3f | 0x%08x\n",
           r->spec->name, r->median_ms, r->mpix_s, r->mtris_s, r->mverts_s,
           r->rb.checksum);
    fflush(stdout);
}

static void print_usage(const char* prog) {
    printf("Usage: %s [options]\n"
           "Options:\n"
           "  --filter <substr>   Run only benchmarks whose name contains <substr>\n"
           "  --iters <N>         Timed iterations per benchmark (default: 5)\n"
           "  --warmup <N>        Warmup iterations per benchmark (default: 1)\n"
           "  --size <W>          Offscreen framebuffer size WxW (default: 1024)\n"
           "  --spv-dir <dir>     Reuse/cache compiled SPIR-V files in <dir>\n"
           "  --json              Emit machine-readable JSON output\n"
           "  --list              List available benchmarks and exit\n"
           "  -h, --help          Show this help message\n",
           prog);
}

int main(int argc, char** argv) {
    const char* filter = NULL;
    const char* spv_dir = NULL;
    uint32_t iters = 5;
    uint32_t warmup = 1;
    uint32_t size = 1024;
    bool json_mode = false;
    bool list_only = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--filter") == 0 && i + 1 < argc) {
            filter = argv[++i];
        } else if (strncmp(argv[i], "--filter=", 9) == 0) {
            filter = argv[i] + 9;
        } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iters = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strncmp(argv[i], "--iters=", 8) == 0) {
            iters = (uint32_t)strtoul(argv[i] + 8, NULL, 10);
        } else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            warmup = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strncmp(argv[i], "--warmup=", 9) == 0) {
            warmup = (uint32_t)strtoul(argv[i] + 9, NULL, 10);
        } else if (strcmp(argv[i], "--size") == 0 && i + 1 < argc) {
            size = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strncmp(argv[i], "--size=", 7) == 0) {
            size = (uint32_t)strtoul(argv[i] + 7, NULL, 10);
        } else if (strcmp(argv[i], "--spv-dir") == 0 && i + 1 < argc) {
            spv_dir = argv[++i];
        } else if (strncmp(argv[i], "--spv-dir=", 10) == 0) {
            spv_dir = argv[i] + 10;
        } else if (strcmp(argv[i], "--json") == 0) {
            json_mode = true;
        } else if (strcmp(argv[i], "--list") == 0) {
            list_only = true;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "ERROR: unknown option '%s'\n", argv[i]);
            print_usage(argv[0]);
            return 2;
        }
    }

    if (list_only) {
        for (size_t i = 0; i < kNumBenchmarks; ++i) {
            printf("%-30s (%s)\n", kBenchmarks[i].name, kBenchmarks[i].family);
        }
        return 0;
    }

    if (iters == 0) {
        fprintf(stderr, "ERROR: --iters must be >= 1\n");
        return 2;
    }
    if (size < 16 || size > 8192) {
        fprintf(stderr, "ERROR: --size must be in [16, 8192]\n");
        return 2;
    }

    BenchCtx ctx;
    ctx_init(&ctx, size, spv_dir);

    BenchResult results[sizeof(kBenchmarks) / sizeof(kBenchmarks[0])];
    size_t ran = 0;

    if (!json_mode) {
        print_table_header(&ctx, warmup, iters);
    }

    const char* prev_family = NULL;
    int bad_checksums = 0;
    for (size_t i = 0; i < kNumBenchmarks; ++i) {
        const BenchSpec* spec = &kBenchmarks[i];
        if (filter && filter[0] != '\0' && strstr(spec->name, filter) == NULL) {
            continue;
        }
        if (!json_mode && prev_family && strcmp(prev_family, spec->family) != 0) {
            printf("-------------------------------+-----------+------------+------------+------------+-----------\n");
        }
        prev_family = spec->family;

        BenchResult r = run_one_bench(&ctx, spec, warmup, iters);
        if (r.rb.nonzero_pixels == 0) {
            fprintf(stderr, "WARNING: benchmark '%s' produced an empty (all-zero) framebuffer!\n",
                    spec->name);
            bad_checksums++;
        }
        results[ran++] = r;
        if (!json_mode) {
            print_table_row(&r);
        }
    }

    if (ran == 0) {
        fprintf(stderr, "ERROR: no benchmarks matched --filter '%s'\n",
                filter ? filter : "");
        ctx_destroy(&ctx);
        return 2;
    }

    if (json_mode) {
        print_json(&ctx, results, ran, warmup, iters);
    } else {
        // Cross-check Hi-Z front2back vs back2front exact equivalence if both ran.
        const BenchResult* f2b = NULL;
        const BenchResult* b2f = NULL;
        for (size_t i = 0; i < ran; ++i) {
            if (strcmp(results[i].spec->name, "fill_depth_hiz_front2back_64") == 0) {
                f2b = &results[i];
            } else if (strcmp(results[i].spec->name, "fill_depth_back2front_64") == 0) {
                b2f = &results[i];
            }
        }
        if (f2b && b2f) {
            printf("\nHi-Z depth check: front2back=0x%08x vs back2front=0x%08x (%s, %.2fx speedup)\n",
                   f2b->rb.checksum, b2f->rb.checksum,
                   (f2b->rb.checksum == b2f->rb.checksum) ? "MATCH" : "MISMATCH!",
                   b2f->median_ms / (f2b->median_ms > 1e-9 ? f2b->median_ms : 1e-9));
        }
    }

    ctx_destroy(&ctx);
    return bad_checksums ? 1 : 0;
}
