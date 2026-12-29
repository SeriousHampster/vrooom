#!/usr/bin/env bash
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Seeds `fuzz/corpus/{fuzz_spirv_parse_validate,fuzz_jit_compile,fuzz_binary_deserializers}`
# from in-tree GLSL/SPIR-V test shaders, `examples/shadertoy/`, synthetic seeds, and any
# extra shader directories passed as arguments.

set -euo pipefail

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    echo "Usage: $(basename "$0") [extra_spv_dir ...]"
    echo "Seeds fuzz/corpus/{fuzz_spirv_parse_validate,fuzz_jit_compile,fuzz_binary_deserializers} from tests/shaders, examples/shadertoy, and optional extra directories."
    exit 0
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CORPUS_PARSE="${ROOT}/fuzz/corpus/fuzz_spirv_parse_validate"
CORPUS_JIT="${ROOT}/fuzz/corpus/fuzz_jit_compile"
CORPUS_BIN="${ROOT}/fuzz/corpus/fuzz_binary_deserializers"
mkdir -p "${CORPUS_PARSE}" "${CORPUS_JIT}" "${CORPUS_BIN}"

hash_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    else
        shasum -a 256 "$1" | awk '{print $1}'
    fi
}

parse_count=0
jit_count=0
failed_glsl=0
add_spv() {
    local src="$1"
    local hash sz dst_parse dst_jit
    sz="$(wc -c < "${src}")"
    if [[ "${sz}" -eq 0 ]]; then
        return 0
    fi
    hash="$(hash_file "${src}")"
    dst_parse="${CORPUS_PARSE}/${hash}.spv"
    dst_jit="${CORPUS_JIT}/${hash}.spv"
    [[ -e "${dst_parse}" ]] || cp "${src}" "${dst_parse}"
    parse_count=$((parse_count + 1))
    # Keep JIT fuzz seeds <= 16 KiB so ASan+verifier startup completes in seconds
    # and libFuzzer spends its budget mutating shaders rather than replaying uber-shaders.
    if [[ "${sz}" -le 16384 ]]; then
        [[ -e "${dst_jit}" ]] || cp "${src}" "${dst_jit}"
        jit_count=$((jit_count + 1))
    fi
}

# 1. Compile in-tree GLSL test shaders if glslangValidator is available.
if command -v glslangValidator >/dev/null 2>&1; then
    tmpdir="$(mktemp -d)"
    trap 'rm -rf "${tmpdir}"' EXIT
    shopt -s nullglob
    for glsl in "${ROOT}/tests/shaders/"*.{comp,vert,frag,geom}; do
        out="${tmpdir}/$(basename "${glsl}").spv"
        if glslangValidator -V --target-env vulkan1.3 "${glsl}" -o "${out}" >/dev/null 2>&1; then
            add_spv "${out}"
        else
            failed_glsl=$((failed_glsl + 1))
        fi
    done
    # 1b. Compile Shadertoy fragment examples with a minimal push-constant wrapper.
    for st_glsl in "${ROOT}/examples/shadertoy/"*.glsl; do
        base="$(basename "${st_glsl}" .glsl)"
        wrapped="${tmpdir}/st_${base}.frag"
        out="${tmpdir}/st_${base}.spv"
        {
            cat <<'WRAP'
#version 450
layout(push_constant) uniform PC {
    vec3 iResolution;
    float iTime;
    float iTimeDelta;
    int iFrame;
    float _pad0;
    float _pad1;
    vec4 iMouse;
};
layout(location = 0) out vec4 outColor;
WRAP
            cat "${st_glsl}"
            cat <<'WRAP'
void main() {
    mainImage(outColor, gl_FragCoord.xy);
}
WRAP
        } > "${wrapped}"
        if glslangValidator -V --target-env vulkan1.3 "${wrapped}" -o "${out}" >/dev/null 2>&1; then
            add_spv "${out}"
        else
            failed_glsl=$((failed_glsl + 1))
        fi
    done
    # 1c. Synthetic seeds for OpReadClockKHR (`GL_ARB_shader_clock`) and CallConv::Tail outlining.
    cat > "${tmpdir}/seed_shader_clock.comp" <<'GLSL'
#version 450
#extension GL_ARB_gpu_shader_int64 : require
#extension GL_ARB_shader_clock : require
layout(local_size_x = 4) in;
layout(set = 0, binding = 0) buffer Out { uint64_t t[]; };
void main() {
    uint64_t a = clockARB();
    uvec2 b = clock2x32ARB();
    t[gl_LocalInvocationIndex] = a ^ (uint64_t(b.x) | (uint64_t(b.y) << 32));
}
GLSL
    if glslangValidator -V --target-env vulkan1.3 "${tmpdir}/seed_shader_clock.comp" -o "${tmpdir}/seed_shader_clock.spv" >/dev/null 2>&1; then
        add_spv "${tmpdir}/seed_shader_clock.spv"
    fi
    cat > "${tmpdir}/seed_tail_outline.frag" <<'GLSL'
#version 450
layout(location = 0) out vec4 o;
vec4 helper(vec2 p, float k) {
    vec4 acc = vec4(p, k, 1.0);
    for (int i = 0; i < 6; ++i) {
        acc = sin(acc * 1.3 + float(i)) * 0.5 + acc * 0.7;
        acc += cos(acc.yzwx * 1.1) * 0.25;
    }
    return acc;
}
void main() {
    vec2 p = gl_FragCoord.xy * 0.01;
    vec4 a = helper(p, 1.0);
    vec4 b = helper(p + vec2(0.3, 0.7), 2.0);
    vec4 c = helper(p - vec2(0.2, 0.4), 3.0);
    o = (a + b + c) * 0.3333;
}
GLSL
    if glslangValidator -V --target-env vulkan1.3 "${tmpdir}/seed_tail_outline.frag" -o "${tmpdir}/seed_tail_outline.spv" >/dev/null 2>&1; then
        add_spv "${tmpdir}/seed_tail_outline.spv"
    fi
    shopt -u nullglob
else
    echo "WARNING: glslangValidator not found in PATH; skipping in-tree GLSL shader compilation." >&2
fi

# 2. Seed valid-magic headers for `fuzz_binary_deserializers` (`VROOMBC5` / `VROOMBG8`).
printf 'VROOMBC5\x00\x00\x00\x00\x00\x00\x00\x00' > "${CORPUS_BIN}/seed_vroombc5.bin"
printf 'VROOMBG8\x00\x00\x00\x00\x00\x00\x00\x00' > "${CORPUS_BIN}/seed_vroombg8.bin"

# 3. Copy prebuilt .spv seeds from in-tree tests/ and any caller-supplied directories.
for dir in "${ROOT}/tests/shaders" "$@"; do
    [[ -d "${dir}" ]] || continue
    while IFS= read -r -d '' spv; do
        add_spv "${spv}"
    done < <(find "${dir}" -maxdepth 4 -type f -name '*.spv' -print0)
done

if [[ "${parse_count}" -eq 0 ]]; then
    echo "WARNING: no SPIR-V seeds were produced (install glslangValidator or pass an extra .spv directory)." >&2
fi

echo "Seeded ${parse_count} parse seeds, ${jit_count} JIT seeds (<=16 KiB), ${failed_glsl} GLSL compile failures into fuzz/corpus/"
