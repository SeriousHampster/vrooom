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

# Single-pass offscreen Shadertoy compile-scaling & FPS benchmark suite.
# Compares VROOOM vs ToT Mesa Lavapipe across examples/shadertoy/*
# (terrain_vista, trippy_fractal, and scale_ladder TIER 1..5), running each
# shader in an isolated subprocess so cold compile time and Peak RSS are exact.
#
# Usage:
#   ./scripts/run_shadertoy_bench.sh [options]
#
# Options:
#   --driver vrooom|lavapipe|both   Drivers to benchmark (default: both)
#   --res <WxH>                     Render resolution (default: 640x360)
#   --frames <N>                    Steady-state timed frames after warmup (default: 10)
#   --time <sec>                    Starting iTime (default: 1.5)
#   --threads <N>                   Set VROOOM_THREADS / LP_NUM_THREADS
#   --wave-width 4|16|64            Set VROOOM_WAVE_WIDTH (VROOOM only)
#   --spirv-opt                     Run spirv-opt -O on compiled SPIR-V
#   --vuv                           Use VS->FS vUv varying instead of gl_FragCoord
#                                   (exercises VROOOM 3-variant fragment compilation)
#   --only <csv>                    Subset of shaders: terrain_vista,trippy_fractal,
#                                   scale_T1,scale_T2,scale_T3,scale_T4,scale_T5
#   --jit-microbench                Also run Tier-1 Rust vrooom-jit shader_compile_bench
#                                   per shader (exact exec/rodata bytes + wave MPix/s)
#   --screenshots-dir <dir>         Save rendered PNG screenshots (and parity diffs)
#   --timeout <sec>                 Per-shader subprocess timeout in seconds (default: 90)
#   --debug-icd                     Use vrooom_icd.json instead of vrooom_icd_release.json
#   --vrooom-icd <path>             Override VROOOM ICD manifest path
#   --lavapipe-icd <path>           Override Lavapipe ICD manifest path
#   -h, --help                      Show this help message
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/common_deps.sh
source "$ROOT/scripts/common_deps.sh"

DRIVER="both"
WIDTH=640
HEIGHT=360
FRAMES=10
TIME_START="1.5"
THREADS=""
WAVE_WIDTH=""
USE_SPIRV_OPT=0
USE_VUV=0
ONLY_CSV=""
RUN_JIT_MICROBENCH=0
SCREENSHOTS_DIR=""
TIMEOUT_SEC=90
DEBUG_ICD=0
VROOOM_ICD="${VROOOM_ICD:-}"
LAVAPIPE_ICD="${LAVAPIPE_ICD:-$(default_lavapipe_icd "$ROOT")}"

usage() {
    sed -n '16,45p' "$0" | sed 's/^# \{0,1\}//'
}

die() {
    echo "ERROR: $*" >&2
    exit 2
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --driver) [[ $# -ge 2 ]] || die "--driver requires an argument"; DRIVER="$2"; shift 2 ;;
        --driver=*) DRIVER="${1#*=}"; shift ;;
        --res)
            [[ $# -ge 2 ]] || die "--res requires WxH"
            [[ "$2" =~ ^([1-9][0-9]*)x([1-9][0-9]*)$ ]] || die "Invalid --res '$2'"
            WIDTH="${BASH_REMATCH[1]}"; HEIGHT="${BASH_REMATCH[2]}"; shift 2 ;;
        --res=*)
            val="${1#*=}"
            [[ "$val" =~ ^([1-9][0-9]*)x([1-9][0-9]*)$ ]] || die "Invalid --res '$val'"
            WIDTH="${BASH_REMATCH[1]}"; HEIGHT="${BASH_REMATCH[2]}"; shift ;;
        --frames) [[ $# -ge 2 ]] || die "--frames requires an argument"; FRAMES="$2"; shift 2 ;;
        --frames=*) FRAMES="${1#*=}"; shift ;;
        --time) [[ $# -ge 2 ]] || die "--time requires an argument"; TIME_START="$2"; shift 2 ;;
        --time=*) TIME_START="${1#*=}"; shift ;;
        --threads) [[ $# -ge 2 ]] || die "--threads requires an argument"; THREADS="$2"; shift 2 ;;
        --threads=*) THREADS="${1#*=}"; shift ;;
        --wave-width) [[ $# -ge 2 ]] || die "--wave-width requires an argument"; WAVE_WIDTH="$2"; shift 2 ;;
        --wave-width=*) WAVE_WIDTH="${1#*=}"; shift ;;
        --spirv-opt) USE_SPIRV_OPT=1; shift ;;
        --vuv) USE_VUV=1; shift ;;
        --only) [[ $# -ge 2 ]] || die "--only requires an argument"; ONLY_CSV="$2"; shift 2 ;;
        --only=*) ONLY_CSV="${1#*=}"; shift ;;
        --jit-microbench) RUN_JIT_MICROBENCH=1; shift ;;
        --screenshots-dir) [[ $# -ge 2 ]] || die "--screenshots-dir requires an argument"; SCREENSHOTS_DIR="$2"; shift 2 ;;
        --screenshots-dir=*) SCREENSHOTS_DIR="${1#*=}"; shift ;;
        --timeout) [[ $# -ge 2 ]] || die "--timeout requires seconds"; TIMEOUT_SEC="$2"; shift 2 ;;
        --timeout=*) TIMEOUT_SEC="${1#*=}"; shift ;;
        --debug-icd) DEBUG_ICD=1; shift ;;
        --vrooom-icd) [[ $# -ge 2 ]] || die "--vrooom-icd requires an argument"; VROOOM_ICD="$2"; shift 2 ;;
        --vrooom-icd=*) VROOOM_ICD="${1#*=}"; shift ;;
        --lavapipe-icd) [[ $# -ge 2 ]] || die "--lavapipe-icd requires an argument"; LAVAPIPE_ICD="$2"; shift 2 ;;
        --lavapipe-icd=*) LAVAPIPE_ICD="${1#*=}"; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "Unknown option: $1 (use --help)" ;;
    esac
done

case "$DRIVER" in
    vrooom|lavapipe|both) ;;
    *) die "Invalid --driver '$DRIVER' (expected vrooom|lavapipe|both)" ;;
esac

if [[ -z "$VROOOM_ICD" ]]; then
    if [[ "$DEBUG_ICD" -eq 1 ]]; then
        VROOOM_ICD="$ROOT/vrooom_icd.json"
    else
        VROOOM_ICD="$ROOT/vrooom_icd_release.json"
    fi
fi

command -v glslangValidator >/dev/null 2>&1 || die "'glslangValidator' not found in PATH"
command -v cc >/dev/null 2>&1 || die "'cc' not found in PATH"
if [[ "$USE_SPIRV_OPT" -eq 1 ]]; then
    command -v spirv-opt >/dev/null 2>&1 || die "'spirv-opt' not found in PATH"
fi
if [[ "$DRIVER" == "vrooom" || "$DRIVER" == "both" ]]; then
    [[ -f "$VROOOM_ICD" ]] || die "VROOOM ICD manifest not found: $VROOOM_ICD"
fi
if [[ "$DRIVER" == "lavapipe" || "$DRIVER" == "both" ]]; then
    require_lavapipe_icd "$LAVAPIPE_ICD" "$ROOT"
fi

WORKDIR="$(mktemp -d /tmp/vrooom_st_bench_XXXXXX)"
trap 'rm -rf "$WORKDIR"' EXIT INT TERM

if [[ -n "$SCREENSHOTS_DIR" ]]; then
    mkdir -p "$SCREENSHOTS_DIR"
    SCREENSHOTS_DIR="$(python3 -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$SCREENSHOTS_DIR")"
fi

# 1. Build tests/shadertoy_bench.c
BENCH_BIN="$WORKDIR/shadertoy_bench"
cc -O2 -Wall -Wextra -Werror "$ROOT/tests/shadertoy_bench.c" -o "$BENCH_BIN" -lvulkan -lm

# Optional: build Tier-1 Rust microbench binary once
JIT_BIN=""
if [[ "$RUN_JIT_MICROBENCH" -eq 1 ]]; then
    echo "[shadertoy_bench] Building vrooom-jit example shader_compile_bench (release)..." >&2
    cargo build --manifest-path "$ROOT/Cargo.toml" --release -p vrooom-jit --example shader_compile_bench >/dev/null
    JIT_BIN="${CARGO_TARGET_DIR:-$ROOT/target}/release/examples/shader_compile_bench"
fi

# 2. Emit fullscreen triangle vertex shader
VERT_GLSL="$WORKDIR/fullscreen.vert"
VERT_SPV="$WORKDIR/fullscreen.vert.spv"
if [[ "$USE_VUV" -eq 1 ]]; then
    cat > "$VERT_GLSL" <<'GLSL'
#version 450
layout(location = 0) out vec2 vUv;
void main() {
    vec2 uv = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
    vUv = uv;
    gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
}
GLSL
else
    cat > "$VERT_GLSL" <<'GLSL'
#version 450
void main() {
    vec2 uv = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
    gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
}
GLSL
fi
glslangValidator --target-env vulkan1.3 -V "$VERT_GLSL" -o "$VERT_SPV" >/dev/null

# 3. Compile selected fragment shaders and run isolated per-shader benchmarks
python3 - "$ROOT" "$WORKDIR" "$BENCH_BIN" "$VERT_SPV" "$DRIVER" "$WIDTH" "$HEIGHT" "$FRAMES" \
    "$TIME_START" "$THREADS" "$WAVE_WIDTH" "$USE_SPIRV_OPT" "$USE_VUV" "$ONLY_CSV" \
    "$JIT_BIN" "$SCREENSHOTS_DIR" "$VROOOM_ICD" "$LAVAPIPE_ICD" "$TIMEOUT_SEC" <<'PYEOF'
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys

(
    root, workdir, bench_bin, vert_spv, driver_mode, width_s, height_s, frames_s,
    time_start, threads, wave_width, use_opt_s, use_vuv_s, only_csv,
    jit_bin, shots_dir, vrooom_icd, lavapipe_icd, timeout_s
) = sys.argv[1:20]
timeout_sec = int(timeout_s) if int(timeout_s) > 0 else None

width = int(width_s)
height = int(height_s)
frames = int(frames_s)
use_opt = (use_opt_s == "1")
use_vuv = (use_vuv_s == "1")

all_cases = [
    ("terrain_vista", "terrain_vista.glsl", []),
    ("trippy_fractal", "trippy_fractal.glsl", []),
    ("scale_T1", "scale_ladder.glsl", ["-DTIER=1"]),
    ("scale_T2", "scale_ladder.glsl", ["-DTIER=2"]),
    ("scale_T3", "scale_ladder.glsl", ["-DTIER=3"]),
    ("scale_T4", "scale_ladder.glsl", ["-DTIER=4"]),
    ("scale_T5", "scale_ladder.glsl", ["-DTIER=5"]),
]

if only_csv:
    want = {s.strip() for s in only_csv.split(",") if s.strip()}
    cases = [c for c in all_cases if c[0] in want]
    if not cases:
        sys.exit(f"ERROR: --only '{only_csv}' matched no shaders")
else:
    cases = all_cases

wrapper_fc = """#version 450
layout(location = 0) out vec4 outColor;
layout(push_constant) uniform PC {
    vec3 iResolution;
    float iTime;
    float iTimeDelta;
    int iFrame;
    float _pad0;
    float _pad1;
    vec4 iMouse;
};
#define iFrameRate (1.0 / max(iTimeDelta, 1e-6))
__BODY__
void main() {
    vec2 fc = vec2(gl_FragCoord.x, iResolution.y - gl_FragCoord.y);
    mainImage(outColor, fc);
}
"""

wrapper_vuv = """#version 450
layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 outColor;
layout(push_constant) uniform PC {
    vec3 iResolution;
    float iTime;
    float iTimeDelta;
    int iFrame;
    float _pad0;
    float _pad1;
    vec4 iMouse;
};
#define iFrameRate (1.0 / max(iTimeDelta, 1e-6))
__BODY__
void main() {
    vec2 fc = vec2(vUv.x * iResolution.x, (1.0 - vUv.y) * iResolution.y);
    mainImage(outColor, fc);
}
"""

def spv_stats(path):
    data = open(path, "rb").read()
    words = struct.unpack(f"<{len(data)//4}I", data)
    bound = words[3]
    i = 5
    insts = 0
    blocks = 0
    while i < len(words):
        wc = words[i] >> 16
        op = words[i] & 0xFFFF
        if op == 248:
            blocks += 1
        insts += 1
        i += wc
    return insts, bound, blocks

def parse_bench_line(stdout):
    for line in stdout.splitlines():
        if line.startswith("BENCH_RESULT "):
            kv = {}
            for m in re.finditer(r'(\w+)=("[^"]*"|\S+)', line[len("BENCH_RESULT "):]):
                kv[m.group(1)] = m.group(2).strip('"')
            return kv
    return None

def run_vulkan_bench(drv, label, frag_spv, ppm_out):
    env = os.environ.copy()
    icd = vrooom_icd if drv == "vrooom" else lavapipe_icd
    env["VK_DRIVER_FILES"] = icd
    env["VK_ICD_FILENAMES"] = icd
    env.setdefault("VK_LOADER_DEBUG", "error")
    if drv == "vrooom":
        if threads:
            env["VROOOM_THREADS"] = threads
        if wave_width:
            env["VROOOM_WAVE_WIDTH"] = wave_width
    else:
        if threads:
            env["LP_NUM_THREADS"] = threads
    cmd = [
        bench_bin,
        "--vert", vert_spv,
        "--frag", frag_spv,
        "--width", str(width),
        "--height", str(height),
        "--frames", str(frames),
        "--time", time_start,
        "--label", label,
    ]
    if ppm_out:
        cmd += ["--ppm", ppm_out]
    try:
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        sys.stderr.write(f"[shadertoy_bench] {drv}/{label} TIMEOUT (>{timeout_sec}s)\n")
        return {"timeout": True}
    if r.returncode != 0:
        sys.stderr.write(f"[shadertoy_bench] {drv}/{label} FAILED (rc={r.returncode}):\n{r.stderr}\n")
        return None
    res = parse_bench_line(r.stdout)
    if not res:
        sys.stderr.write(f"[shadertoy_bench] {drv}/{label} missing BENCH_RESULT:\n{r.stdout}\n{r.stderr}\n")
    return res

def run_jit_bench(frag_spv):
    if not jit_bin:
        return None
    cmd = [jit_bin, "--res", f"{width}x{height}", "--iters", "32", "--time", time_start, "--json", frag_spv]
    if wave_width:
        cmd += ["--wave-width", wave_width]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        sys.stderr.write(f"[shadertoy_bench] jit_microbench TIMEOUT (>{timeout_sec}s)\n")
        return {"timeout": True}
    if r.returncode != 0:
        sys.stderr.write(f"[shadertoy_bench] jit_microbench FAILED:\n{r.stderr}\n")
        return None
    for line in r.stdout.splitlines():
        if line.startswith("{"):
            return json.loads(line)
    return None

def read_ppm(path):
    with open(path, "rb") as f:
        magic = f.readline().strip()
        assert magic == b"P6", f"unexpected PPM magic {magic}"
        line = f.readline()
        while line.startswith(b"#"):
            line = f.readline()
        pw, ph = map(int, line.split())
        _maxv = int(f.readline().strip())
        data = f.read()
    return pw, ph, data

def compare_ppms(p1, p2):
    w1, h1, d1 = read_ppm(p1)
    w2, h2, d2 = read_ppm(p2)
    if (w1, h1, len(d1)) != (w2, h2, len(d2)):
        return None
    n = w1 * h1
    diff_px = 0
    max_d = 0
    sum_abs = 0
    sum_sq = 0
    for i in range(0, len(d1), 3):
        dr = abs(d1[i] - d2[i])
        dg = abs(d1[i + 1] - d2[i + 1])
        db = abs(d1[i + 2] - d2[i + 2])
        m = max(dr, dg, db)
        if m:
            diff_px += 1
            if m > max_d:
                max_d = m
            sum_abs += dr + dg + db
            sum_sq += dr * dr + dg * dg + db * db
    mse = sum_sq / (n * 3.0)
    psnr = 99.9 if mse == 0.0 else 10.0 * math.log10((255.0 * 255.0) / mse)
    return {
        "diff_pct": 100.0 * diff_px / n,
        "max_diff": max_d,
        "mean_abs": sum_abs / (n * 3.0),
        "psnr": psnr,
    }

def maybe_save_png(ppm_path, png_path):
    try:
        from PIL import Image
        w, h, data = read_ppm(ppm_path)
        img = Image.frombytes("RGB", (w, h), data)
        img.save(png_path)
    except Exception:
        ppm_dest = png_path[:-4] + ".ppm" if png_path.endswith(".png") else png_path + ".ppm"
        shutil.copyfile(ppm_path, ppm_dest)

have_spv_val = shutil.which("spirv-val") is not None
drivers = ["vrooom", "lavapipe"] if driver_mode == "both" else [driver_mode]

rows = []
for name, fname, defs in cases:
    body = open(os.path.join(root, "examples", "shadertoy", fname), "r", encoding="utf-8").read()
    src = (wrapper_vuv if use_vuv else wrapper_fc).replace("__BODY__", body)
    src_path = os.path.join(workdir, f"{name}.frag")
    raw_spv = os.path.join(workdir, f"{name}.raw.spv")
    frag_spv = os.path.join(workdir, f"{name}.spv")
    with open(src_path, "w", encoding="utf-8") as f:
        f.write(src)

    r = subprocess.run(
        ["glslangValidator", "--target-env", "vulkan1.3", "-V", *defs, src_path, "-o", raw_spv],
        capture_output=True, text=True
    )
    if r.returncode != 0:
        sys.exit(f"ERROR: glslangValidator failed for {name}:\n{r.stdout}\n{r.stderr}")
    if have_spv_val:
        rv = subprocess.run(["spirv-val", "--target-env", "vulkan1.3", raw_spv], capture_output=True, text=True)
        if rv.returncode != 0:
            sys.exit(f"ERROR: spirv-val failed for {name}:\n{rv.stderr}")
    if use_opt:
        ro = subprocess.run(["spirv-opt", "-O", raw_spv, "-o", frag_spv], capture_output=True, text=True)
        if ro.returncode != 0:
            sys.exit(f"ERROR: spirv-opt failed for {name}:\n{ro.stderr}")
    else:
        frag_spv = raw_spv

    insts, bound, blocks = spv_stats(frag_spv)
    sys.stderr.write(f"[shadertoy_bench] Running {name} ({insts} SPV insts, {blocks} blocks)...\n")

    jit_res = run_jit_bench(frag_spv)
    drv_res = {}
    ppms = {}
    for drv in drivers:
        ppm = os.path.join(workdir, f"{name}_{drv}.ppm") if (shots_dir or driver_mode == "both") else None
        drv_res[drv] = run_vulkan_bench(drv, name, frag_spv, ppm)
        if ppm and os.path.isfile(ppm):
            ppms[drv] = ppm
            if shots_dir:
                maybe_save_png(ppm, os.path.join(shots_dir, f"{name}_{drv}.png"))

    parity = None
    if "vrooom" in ppms and "lavapipe" in ppms:
        parity = compare_ppms(ppms["vrooom"], ppms["lavapipe"])

    rows.append({
        "name": name,
        "insts": insts,
        "bound": bound,
        "blocks": blocks,
        "jit": jit_res,
        "drv": drv_res,
        "parity": parity,
    })

mode_tags = [
    f"res={width}x{height}",
    f"frames={frames}",
    "spirv-opt=-O" if use_opt else "spirv-opt=none",
    "input=vUv(3-var)" if use_vuv else "input=gl_FragCoord",
]
if threads:
    mode_tags.append(f"threads={threads}")
if wave_width:
    mode_tags.append(f"wave={wave_width}")

print()
print(f"### Shadertoy Compile-Scaling & FPS Benchmark ({', '.join(mode_tags)})")
print()

if driver_mode == "both":
    hdr = "| Shader | SPV Insts | Blks | VROOOM Compile (ms) | VROOOM Peak RSS (MB) | VROOOM FPS | LVP 1stFrame+Pipe (ms) | LVP Peak RSS (MB) | LVP FPS | Speedup | Pixel Parity |"
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"
    if jit_bin:
        hdr += " JIT Exec (KB) | Vars |"
        sep += "---:|---:|"
    print(hdr)
    print(sep)
    for row in rows:
        vr = row["drv"].get("vrooom")
        lv = row["drv"].get("lavapipe")
        if vr and vr.get("timeout"):
            v_cmp = f"TIMEOUT(>{timeout_sec}s)"
            v_rss = v_fps = "-"
        elif vr:
            v_cmp = f"{float(vr['compile_ms']):.1f}"
            v_rss = f"{float(vr['peak_rss_kib'])/1024.0:.1f}"
            v_fps = f"{float(vr['steady_fps']):.2f}"
        else:
            v_cmp = v_rss = v_fps = "FAIL"
        # Lavapipe compiles shaders lazily on first draw; report pipe + first_frame - steady_frame as effective compile
        if lv and lv.get("timeout"):
            l_cmp = f"TIMEOUT(>{timeout_sec}s)"
            l_rss = l_fps = "-"
        elif lv:
            l_eff = max(0.0, float(lv["compile_ms"]) + float(lv["first_frame_ms"]) - float(lv["ms_per_frame"]))
            l_cmp = f"{l_eff:.1f}"
            l_rss = f"{float(lv['peak_rss_kib'])/1024.0:.1f}"
            l_fps = f"{float(lv['steady_fps']):.2f}"
        else:
            l_cmp = l_rss = l_fps = "FAIL"
        if vr and not vr.get("timeout") and lv and not lv.get("timeout") and float(lv["steady_fps"]) > 0.0:
            spd = f"{float(vr['steady_fps'])/float(lv['steady_fps']):.2f}x"
        else:
            spd = "-"
        p = row["parity"]
        par = f"PSNR {p['psnr']:.1f} dB (max {p['max_diff']})" if p else "-"
        line = f"| {row['name']} | {row['insts']} | {row['blocks']} | {v_cmp} | {v_rss} | {v_fps} | {l_cmp} | {l_rss} | {l_fps} | {spd} | {par} |"
        if jit_bin:
            jr = row["jit"]
            if jr and jr.get("timeout"):
                line += " TIMEOUT | - |"
            elif jr:
                line += f" {jr['exec_bytes']/1024.0:.1f} | {jr['variants']} |"
            else:
                line += " FAIL | - |"
        print(line)
else:
    drv = drivers[0]
    hdr = f"| Shader | SPV Insts | Blks | {drv.upper()} Compile (ms) | 1st Frame (ms) | Peak RSS (MB) | Steady FPS | FNV-1a |"
    sep = "|---|---:|---:|---:|---:|---:|---:|---|"
    if jit_bin:
        hdr += " JIT Compile (ms) | JIT Exec (KB) | Vars |"
        sep += "---:|---:|---:|"
    print(hdr)
    print(sep)
    for row in rows:
        dr = row["drv"].get(drv)
        if dr and dr.get("timeout"):
            line = f"| {row['name']} | {row['insts']} | {row['blocks']} | TIMEOUT(>{timeout_sec}s) | - | - | - | - |"
        elif dr:
            line = (
                f"| {row['name']} | {row['insts']} | {row['blocks']} | "
                f"{float(dr['compile_ms']):.1f} | {float(dr['first_frame_ms']):.1f} | "
                f"{float(dr['peak_rss_kib'])/1024.0:.1f} | {float(dr['steady_fps']):.2f} | "
                f"{dr['fnv1a']} |"
            )
        else:
            line = f"| {row['name']} | {row['insts']} | {row['blocks']} | FAIL | FAIL | FAIL | FAIL | - |"
        if jit_bin:
            jr = row["jit"]
            if jr and jr.get("timeout"):
                line += " TIMEOUT | - | - |"
            elif jr:
                line += f" {jr['compile_ms']:.1f} | {jr['exec_bytes']/1024.0:.1f} | {jr['variants']} |"
            else:
                line += " FAIL | FAIL | - |"
        print(line)

any_fail = False
for row in rows:
    for d in drivers:
        if row["drv"].get(d) is None:
            any_fail = True
    if jit_bin and row["jit"] is None:
        any_fail = True
if any_fail:
    sys.exit(1)
PYEOF
