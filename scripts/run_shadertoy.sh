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

# Launch or benchmark Shadertoy GLSL shaders using vulkan-shadertoy-launcher
# on VROOOM and/or ToT Mesa Lavapipe.
#
# Usage:
#   ./scripts/run_shadertoy.sh [options] [-- <extra launcher args...>]
#
# Options:
#   --driver vrooom|lavapipe|both   Vulkan ICD(s) to run (default: vrooom)
#   --backend x11|wayland           Windowing backend (default: x11; --headless forces x11)
#   --shader <file.glsl>            Run a single Shadertoy mainImage() GLSL file
#   --shader-dir <dir>              Run a multi-buffer Shadertoy directory containing
#                                   main_image.glsl/Image.glsl, optional common.glsl/Common.glsl,
#                                   buf0..3.glsl/BufferA..D.glsl, and optional 1..4.png
#   --common <file.glsl>            Optional Common GLSL file (included before all passes)
#   --buf0..--buf3 <file.glsl>      Optional buffer passes (aliases: --bufa..--bufd)
#   --tex0..--tex3 <file.png>       Optional PNG textures for iTextures[0..3] (auto-mapped
#                                   to iChannelN when --bufN is not supplied)
#   --channel0..--channel3 <src>    Explicitly map iChannel0..3 to buf0..buf3, tex0..tex3,
#                                   or keyboard (default: buf0..buf3 unless --texN overrides)
#   --res <WxH>                     Window resolution (default: 1280x720)
#   --width <W> / --height <H>      Override resolution width / height individually
#   --present-mode <mode>           immediate|mailbox|fifo|fifo_relaxed
#                                   (default: fifo interactively, immediate with --frames)
#   --fps                           Print live FPS once per second to stdout
#   --frames <N>                    Benchmark mode: render N frames, print steady-state FPS, exit
#   --fixed-dt <sec>                Advance iTime by a fixed step per frame (default 0.0166667
#                                   with --frames for deterministic VROOOM vs Lavapipe runs)
#   --screenshot [path.bmp|png]     Capture screenshot (frame 0, or final frame with --frames)
#                                   and exit; optionally copy/convert output to path.bmp or .png
#   -D, --define <MACRO[=VAL]>      Pass preprocessor macro to glslangValidator (repeatable)
#   --spirv-opt                     Run spirv-opt -O on compiled custom SPIR-V shaders
#   --measure                       Measure wall time & Peak RSS (/usr/bin/time -v) + SPIR-V stats
#   --headless                      Run X11 binary under a private Xvfb display
#   --threads <N>                   Set VROOOM_THREADS (VROOOM) and LP_NUM_THREADS (Lavapipe)
#   --wave-width 4|16|64            Set VROOOM_WAVE_WIDTH (VROOOM only)
#   --stats                         Enable VROOOM_STATS=1 telemetry on VROOOM runs
#   --pause                         Start paused on frame 0
#   --reload-shaders                Reload SPIR-V shaders on window resize
#   --debug-icd                     Use vrooom_icd.json (debug) instead of vrooom_icd_release.json
#   --vrooom-icd <path>             Override VROOOM ICD manifest path
#   --lavapipe-icd <path>           Override Lavapipe ICD manifest path
#   --launcher-dir <path>           Override vulkan-shadertoy-launcher repo path
#   --verbose                       Enable VK_LOADER_DEBUG=driver,warn,error
#   --dry-run                       Print env and command without executing
#   -h, --help                      Show this help message
#
# Examples:
#   ./scripts/run_shadertoy.sh --driver vrooom --fps
#   ./scripts/run_shadertoy.sh --driver vrooom --backend wayland --shader my_shader.glsl --fps
#   ./scripts/run_shadertoy.sh --driver both --headless --shader my_shader.glsl --res 800x450 --frames 60
#   ./scripts/run_shadertoy.sh --driver both --headless --shader my_shader.glsl --frames 30 --screenshot /tmp/out.bmp
#
# Hotkeys (interactive window):
#   Space = pause/resume, P = save screenshot_N.bmp, 0 = debugdraw, 1 = 30fps lock,
#   F = toggle fullscreen/1080p (Wayland), Esc = quit.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

DRIVER="vrooom"
BACKEND="x11"
BACKEND_EXPLICIT=0
SHADER_FILE=""
SHADER_DIR=""
COMMON_FILE=""
BUF_FILES=("" "" "" "")
TEX_FILES=("" "" "" "")
CHAN_MAPS=("" "" "" "")
WIDTH=1280
HEIGHT=720
PRESENT_MODE=""
PRINT_FPS=0
MAX_FRAMES=0
FIXED_DT=""
TAKE_SCREENSHOT=0
SCREENSHOT_OUT=""
HEADLESS=0
THREADS=""
WAVE_WIDTH=""
STATS=0
MEASURE=0
USE_SPIRV_OPT=0
GLSL_DEFINES=()
PAUSE=0
RELOAD_SHADERS=0
DEBUG_ICD=0
VROOOM_ICD="${VROOOM_ICD:-}"
# shellcheck source=scripts/common_deps.sh
source "$ROOT/scripts/common_deps.sh"
LAVAPIPE_ICD="${LAVAPIPE_ICD:-$(default_lavapipe_icd "$ROOT")}"
LAUNCHER_DIR="${SHADERTOY_LAUNCHER_DIR:-$ROOT/../vulkan-shadertoy-launcher}"
VERBOSE=0
DRY_RUN=0
EXTRA_ARGS=()

usage() {
    sed -n '17,73p' "$0" | sed 's/^# \{0,1\}//'
}

die() {
    echo "ERROR: $*" >&2
    exit 2
}

require_pos_int() {
    local flag="$1" val="$2"
    [[ "$val" =~ ^[1-9][0-9]*$ ]] || die "$flag requires a positive integer (got '$val')"
}

parse_channel_src() {
    local flag="$1" val="$2"
    case "$val" in
        buf0|bufa|BufA|BufferA) echo "iChannels[0]" ;;
        buf1|bufb|BufB|BufferB) echo "iChannels[1]" ;;
        buf2|bufc|BufC|BufferC) echo "iChannels[2]" ;;
        buf3|bufd|BufD|BufferD) echo "iChannels[3]" ;;
        tex0|tex1|tex2|tex3)
            local idx="${val#tex}"
            echo "iTextures[$idx]" ;;
        keyboard|kbd|iKeyboard) echo "iKeyboard" ;;
        *) die "Invalid $flag '$val' (expected buf0..buf3|tex0..tex3|keyboard)" ;;
    esac
}

present_mode_enum() {
    case "$1" in
        immediate|0) echo 0 ;;
        mailbox|1) echo 1 ;;
        fifo|2) echo 2 ;;
        fifo_relaxed|3) echo 3 ;;
        *) die "Invalid --present-mode '$1' (expected immediate|mailbox|fifo|fifo_relaxed)" ;;
    esac
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --driver) [[ $# -ge 2 ]] || die "--driver requires an argument"; DRIVER="$2"; shift 2 ;;
        --driver=*) DRIVER="${1#*=}"; shift ;;
        --backend) [[ $# -ge 2 ]] || die "--backend requires an argument"; BACKEND="$2"; BACKEND_EXPLICIT=1; shift 2 ;;
        --backend=*) BACKEND="${1#*=}"; BACKEND_EXPLICIT=1; shift ;;
        --shader) [[ $# -ge 2 ]] || die "--shader requires an argument"; SHADER_FILE="$2"; shift 2 ;;
        --shader=*) SHADER_FILE="${1#*=}"; shift ;;
        --shader-dir) [[ $# -ge 2 ]] || die "--shader-dir requires an argument"; SHADER_DIR="$2"; shift 2 ;;
        --shader-dir=*) SHADER_DIR="${1#*=}"; shift ;;
        --common) [[ $# -ge 2 ]] || die "--common requires an argument"; COMMON_FILE="$2"; shift 2 ;;
        --common=*) COMMON_FILE="${1#*=}"; shift ;;
        --buf0|--bufa) [[ $# -ge 2 ]] || die "$1 requires an argument"; BUF_FILES[0]="$2"; shift 2 ;;
        --buf0=*|--bufa=*) BUF_FILES[0]="${1#*=}"; shift ;;
        --buf1|--bufb) [[ $# -ge 2 ]] || die "$1 requires an argument"; BUF_FILES[1]="$2"; shift 2 ;;
        --buf1=*|--bufb=*) BUF_FILES[1]="${1#*=}"; shift ;;
        --buf2|--bufc) [[ $# -ge 2 ]] || die "$1 requires an argument"; BUF_FILES[2]="$2"; shift 2 ;;
        --buf2=*|--bufc=*) BUF_FILES[2]="${1#*=}"; shift ;;
        --buf3|--bufd) [[ $# -ge 2 ]] || die "$1 requires an argument"; BUF_FILES[3]="$2"; shift 2 ;;
        --buf3=*|--bufd=*) BUF_FILES[3]="${1#*=}"; shift ;;
        --tex0) [[ $# -ge 2 ]] || die "--tex0 requires an argument"; TEX_FILES[0]="$2"; shift 2 ;;
        --tex0=*) TEX_FILES[0]="${1#*=}"; shift ;;
        --tex1) [[ $# -ge 2 ]] || die "--tex1 requires an argument"; TEX_FILES[1]="$2"; shift 2 ;;
        --tex1=*) TEX_FILES[1]="${1#*=}"; shift ;;
        --tex2) [[ $# -ge 2 ]] || die "--tex2 requires an argument"; TEX_FILES[2]="$2"; shift 2 ;;
        --tex2=*) TEX_FILES[2]="${1#*=}"; shift ;;
        --tex3) [[ $# -ge 2 ]] || die "--tex3 requires an argument"; TEX_FILES[3]="$2"; shift 2 ;;
        --tex3=*) TEX_FILES[3]="${1#*=}"; shift ;;
        --channel0) [[ $# -ge 2 ]] || die "--channel0 requires an argument"; CHAN_MAPS[0]="$2"; shift 2 ;;
        --channel0=*) CHAN_MAPS[0]="${1#*=}"; shift ;;
        --channel1) [[ $# -ge 2 ]] || die "--channel1 requires an argument"; CHAN_MAPS[1]="$2"; shift 2 ;;
        --channel1=*) CHAN_MAPS[1]="${1#*=}"; shift ;;
        --channel2) [[ $# -ge 2 ]] || die "--channel2 requires an argument"; CHAN_MAPS[2]="$2"; shift 2 ;;
        --channel2=*) CHAN_MAPS[2]="${1#*=}"; shift ;;
        --channel3) [[ $# -ge 2 ]] || die "--channel3 requires an argument"; CHAN_MAPS[3]="$2"; shift 2 ;;
        --channel3=*) CHAN_MAPS[3]="${1#*=}"; shift ;;
        --res)
            [[ $# -ge 2 ]] || die "--res requires WxH"
            [[ "$2" =~ ^([1-9][0-9]*)x([1-9][0-9]*)$ ]] || die "Invalid --res '$2' (expected WxH)"
            WIDTH="${BASH_REMATCH[1]}"; HEIGHT="${BASH_REMATCH[2]}"; shift 2 ;;
        --res=*)
            val="${1#*=}"
            [[ "$val" =~ ^([1-9][0-9]*)x([1-9][0-9]*)$ ]] || die "Invalid --res '$val' (expected WxH)"
            WIDTH="${BASH_REMATCH[1]}"; HEIGHT="${BASH_REMATCH[2]}"; shift ;;
        --width) [[ $# -ge 2 ]] || die "--width requires an argument"; WIDTH="$2"; shift 2 ;;
        --width=*) WIDTH="${1#*=}"; shift ;;
        --height) [[ $# -ge 2 ]] || die "--height requires an argument"; HEIGHT="$2"; shift 2 ;;
        --height=*) HEIGHT="${1#*=}"; shift ;;
        --present-mode) [[ $# -ge 2 ]] || die "--present-mode requires an argument"; PRESENT_MODE="$2"; shift 2 ;;
        --present-mode=*) PRESENT_MODE="${1#*=}"; shift ;;
        --fps) PRINT_FPS=1; shift ;;
        --frames) [[ $# -ge 2 ]] || die "--frames requires an argument"; MAX_FRAMES="$2"; shift 2 ;;
        --frames=*) MAX_FRAMES="${1#*=}"; shift ;;
        --fixed-dt) [[ $# -ge 2 ]] || die "--fixed-dt requires an argument"; FIXED_DT="$2"; shift 2 ;;
        --fixed-dt=*) FIXED_DT="${1#*=}"; shift ;;
        --screenshot)
            TAKE_SCREENSHOT=1
            if [[ $# -ge 2 && "$2" != -* ]]; then
                SCREENSHOT_OUT="$2"; shift 2
            else
                shift
            fi ;;
        --screenshot=*)
            TAKE_SCREENSHOT=1
            SCREENSHOT_OUT="${1#*=}"; shift ;;
        --headless) HEADLESS=1; shift ;;
        --threads) [[ $# -ge 2 ]] || die "--threads requires an argument"; THREADS="$2"; shift 2 ;;
        --threads=*) THREADS="${1#*=}"; shift ;;
        --wave-width) [[ $# -ge 2 ]] || die "--wave-width requires an argument"; WAVE_WIDTH="$2"; shift 2 ;;
        --wave-width=*) WAVE_WIDTH="${1#*=}"; shift ;;
        --stats) STATS=1; shift ;;
        --measure) MEASURE=1; STATS=1; shift ;;
        --spirv-opt) USE_SPIRV_OPT=1; shift ;;
        -D|--define) [[ $# -ge 2 ]] || die "$1 requires MACRO[=VAL]"; GLSL_DEFINES+=("-D$2"); shift 2 ;;
        -D*) GLSL_DEFINES+=("$1"); shift ;;
        --define=*) GLSL_DEFINES+=("-D${1#*=}"); shift ;;
        --pause) PAUSE=1; shift ;;
        --reload-shaders) RELOAD_SHADERS=1; shift ;;
        --debug-icd) DEBUG_ICD=1; shift ;;
        --vrooom-icd) [[ $# -ge 2 ]] || die "--vrooom-icd requires an argument"; VROOOM_ICD="$2"; shift 2 ;;
        --vrooom-icd=*) VROOOM_ICD="${1#*=}"; shift ;;
        --lavapipe-icd) [[ $# -ge 2 ]] || die "--lavapipe-icd requires an argument"; LAVAPIPE_ICD="$2"; shift 2 ;;
        --lavapipe-icd=*) LAVAPIPE_ICD="${1#*=}"; shift ;;
        --launcher-dir) [[ $# -ge 2 ]] || die "--launcher-dir requires an argument"; LAUNCHER_DIR="$2"; shift 2 ;;
        --launcher-dir=*) LAUNCHER_DIR="${1#*=}"; shift ;;
        --verbose) VERBOSE=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        --) shift; EXTRA_ARGS+=("$@"); break ;;
        *)
            # Convenience: allow passing a .glsl file directly as a positional argument
            if [[ -z "$SHADER_FILE" && "$1" == *.glsl && -f "$1" ]]; then
                SHADER_FILE="$1"; shift
            else
                die "Unknown option: $1 (use --help, or pass launcher flags after '--')"
            fi ;;
    esac
done

case "$DRIVER" in
    vrooom|lavapipe|both) ;;
    *) die "Invalid --driver '$DRIVER' (expected vrooom|lavapipe|both)" ;;
esac

if [[ "$HEADLESS" -eq 1 ]]; then
    if [[ "$BACKEND_EXPLICIT" -eq 1 && "$BACKEND" != "x11" ]]; then
        die "--headless requires --backend x11 (Xvfb)"
    fi
    BACKEND="x11"
fi

case "$BACKEND" in
    x11|wayland) ;;
    *) die "Invalid --backend '$BACKEND' (expected x11|wayland)" ;;
esac

require_pos_int "--width" "$WIDTH"
require_pos_int "--height" "$HEIGHT"
[[ -n "$THREADS" ]] && require_pos_int "--threads" "$THREADS"
if [[ "$MAX_FRAMES" != "0" ]]; then
    require_pos_int "--frames" "$MAX_FRAMES"
fi
if [[ -n "$WAVE_WIDTH" ]]; then
    case "$WAVE_WIDTH" in
        4|16|64) ;;
        *) die "Invalid --wave-width '$WAVE_WIDTH' (expected 4|16|64)" ;;
    esac
fi

if [[ -z "$PRESENT_MODE" ]]; then
    if [[ "$MAX_FRAMES" -gt 0 ]]; then
        PRESENT_MODE="immediate"
    else
        PRESENT_MODE="fifo"
    fi
fi
PRESENT_MODE_VAL="$(present_mode_enum "$PRESENT_MODE")"

if [[ "$MAX_FRAMES" -gt 0 && -z "$FIXED_DT" ]]; then
    FIXED_DT="0.0166667"
fi

if [[ -z "$VROOOM_ICD" ]]; then
    if [[ "$DEBUG_ICD" -eq 1 ]]; then
        VROOOM_ICD="$ROOT/vrooom_icd.json"
    else
        VROOOM_ICD="$ROOT/vrooom_icd_release.json"
    fi
fi

if [[ "$BACKEND" == "wayland" ]]; then
    BIN="$LAUNCHER_DIR/build_scripts/build_linux_wayland/VK_shadertoy_wayland"
else
    BIN="$LAUNCHER_DIR/build_scripts/build_linux_x11/VK_shadertoy"
fi

require_shadertoy_launcher "$LAUNCHER_DIR" "$BIN" "$ROOT"
if [[ "$DRIVER" == "vrooom" || "$DRIVER" == "both" ]]; then
    [[ -f "$VROOOM_ICD" ]] || die "VROOOM ICD manifest not found: $VROOOM_ICD"
fi
if [[ "$DRIVER" == "lavapipe" || "$DRIVER" == "both" ]]; then
    require_lavapipe_icd "$LAVAPIPE_ICD" "$ROOT"
fi
if [[ "$HEADLESS" -eq 1 ]]; then
    command -v Xvfb >/dev/null 2>&1 || die "'Xvfb' not found in PATH (required for --headless)"
fi

if [[ -n "$SCREENSHOT_OUT" ]]; then
    SCREENSHOT_OUT="$(python3 -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$SCREENSHOT_OUT")"
fi

WORKDIR="$(mktemp -d /tmp/vrooom_shadertoy_XXXXXX)"
XVFB_PID=""
cleanup() {
    if [[ -n "$XVFB_PID" ]]; then
        kill -TERM "$XVFB_PID" 2>/dev/null || true
        wait "$XVFB_PID" 2>/dev/null || true
    fi
    rm -rf "$WORKDIR"
}
trap cleanup EXIT INT TERM

# Discover files from --shader-dir if provided
if [[ -n "$SHADER_DIR" ]]; then
    [[ -d "$SHADER_DIR" ]] || die "--shader-dir not found: $SHADER_DIR"
    find_first() {
        local dir="$1"; shift
        for name in "$@"; do
            if [[ -f "$dir/$name" ]]; then
                echo "$dir/$name"
                return 0
            fi
        done
        return 1
    }
    if [[ -z "$SHADER_FILE" ]]; then
        SHADER_FILE="$(find_first "$SHADER_DIR" main_image.glsl Image.glsl image.glsl main.glsl)" \
            || die "No main_image.glsl or Image.glsl found in $SHADER_DIR"
    fi
    if [[ -z "$COMMON_FILE" ]]; then
        COMMON_FILE="$(find_first "$SHADER_DIR" common.glsl Common.glsl || true)"
    fi
    [[ -z "${BUF_FILES[0]}" ]] && BUF_FILES[0]="$(find_first "$SHADER_DIR" buf0.glsl BufferA.glsl BufA.glsl buffer_a.glsl || true)"
    [[ -z "${BUF_FILES[1]}" ]] && BUF_FILES[1]="$(find_first "$SHADER_DIR" buf1.glsl BufferB.glsl BufB.glsl buffer_b.glsl || true)"
    [[ -z "${BUF_FILES[2]}" ]] && BUF_FILES[2]="$(find_first "$SHADER_DIR" buf2.glsl BufferC.glsl BufC.glsl buffer_c.glsl || true)"
    [[ -z "${BUF_FILES[3]}" ]] && BUF_FILES[3]="$(find_first "$SHADER_DIR" buf3.glsl BufferD.glsl BufD.glsl buffer_d.glsl || true)"
    for idx in 0 1 2 3; do
        if [[ -z "${TEX_FILES[$idx]}" && -f "$SHADER_DIR/$((idx + 1)).png" ]]; then
            TEX_FILES[$idx]="$SHADER_DIR/$((idx + 1)).png"
        fi
    done
fi

CUSTOM_MODE=0
if [[ -n "$SHADER_FILE" || -n "$COMMON_FILE" ]]; then
    CUSTOM_MODE=1
fi
for idx in 0 1 2 3; do
    if [[ -n "${BUF_FILES[$idx]}" || -n "${TEX_FILES[$idx]}" || -n "${CHAN_MAPS[$idx]}" ]]; then
        CUSTOM_MODE=1
    fi
done

STAGE_DIR="$WORKDIR/run"
mkdir -p "$STAGE_DIR"

if [[ "$CUSTOM_MODE" -eq 0 ]]; then
    # Default bundled shadertoy demo
    ln -s "$LAUNCHER_DIR/launcher/shaders" "$STAGE_DIR/shaders"
    ln -s "$LAUNCHER_DIR/launcher/textures" "$STAGE_DIR/textures"
else
    command -v glslangValidator >/dev/null 2>&1 || die "'glslangValidator' not found in PATH"
    mkdir -p "$STAGE_DIR/shaders/src" "$STAGE_DIR/shaders/shadertoy" "$STAGE_DIR/shaders/spv" "$STAGE_DIR/textures"
    cp "$LAUNCHER_DIR/launcher/shaders/src/"* "$STAGE_DIR/shaders/src/"
    cp "$LAUNCHER_DIR/launcher/textures/"*.png "$STAGE_DIR/textures/"

    # Copy user textures
    for idx in 0 1 2 3; do
        if [[ -n "${TEX_FILES[$idx]}" ]]; then
            [[ -f "${TEX_FILES[$idx]}" ]] || die "Texture file not found: ${TEX_FILES[$idx]}"
            cp "${TEX_FILES[$idx]}" "$STAGE_DIR/textures/$((idx + 1)).png"
        fi
    done

    # Determine iChannel0..3 mappings
    CHAN_EXPR=("iChannels[0]" "iChannels[1]" "iChannels[2]" "iChannels[3]")
    for idx in 0 1 2 3; do
        if [[ -n "${CHAN_MAPS[$idx]}" ]]; then
            CHAN_EXPR[$idx]="$(parse_channel_src "--channel$idx" "${CHAN_MAPS[$idx]}")"
        elif [[ -n "${TEX_FILES[$idx]}" && -z "${BUF_FILES[$idx]}" ]]; then
            CHAN_EXPR[$idx]="iTextures[$idx]"
        fi
    done

    # Patch iChannel0..3 #defines in staged wrapper .frag files
    for frag in main.frag buf.frag buf1.frag buf2.frag buf3.frag; do
        python3 - "$STAGE_DIR/shaders/src/$frag" "${CHAN_EXPR[@]}" <<'PYEOF'
import re, sys
path, c0, c1, c2, c3 = sys.argv[1:6]
s = open(path, "r", encoding="utf-8").read()
for i, expr in enumerate([c0, c1, c2, c3]):
    s = re.sub(rf"^#define\s+iChannel{i}\s+.*$", f"#define iChannel{i} {expr}", s, flags=re.M)
open(path, "w", encoding="utf-8").write(s)
PYEOF
    done

    # Build staged common.glsl with Shadertoy web compatibility shims
    cat > "$STAGE_DIR/shaders/shadertoy/common.glsl" <<'GLSLEOF'
// Shadertoy compatibility shims injected by run_shadertoy.sh
#ifndef texture2D
#define texture2D texture
#endif
float iFrameRate = 1.0 / max(iTimeDelta, 1e-6);
float iChannelTime[4] = float[4](iTime, iTime, iTime, iTime);
float iSampleRate = 44100.0;
vec3 iChannelResolution[4] = vec3[4](
    vec3(textureSize(iChannel0, 0), 1.0),
    vec3(textureSize(iChannel1, 0), 1.0),
    vec3(textureSize(iChannel2, 0), 1.0),
    vec3(textureSize(iChannel3, 0), 1.0)
);
GLSLEOF
    if [[ -n "$COMMON_FILE" ]]; then
        [[ -f "$COMMON_FILE" ]] || die "Common shader file not found: $COMMON_FILE"
        printf '\n' >> "$STAGE_DIR/shaders/shadertoy/common.glsl"
        cat "$COMMON_FILE" >> "$STAGE_DIR/shaders/shadertoy/common.glsl"
    fi

    # Stage main_image.glsl
    if [[ -n "$SHADER_FILE" ]]; then
        [[ -f "$SHADER_FILE" ]] || die "Shader file not found: $SHADER_FILE"
        cp "$SHADER_FILE" "$STAGE_DIR/shaders/shadertoy/main_image.glsl"
    else
        cp "$LAUNCHER_DIR/launcher/shaders/shadertoy/main_image.glsl" "$STAGE_DIR/shaders/shadertoy/main_image.glsl"
    fi

    # Stage buf0..buf3.glsl (use minimal no-op stubs for unspecified buffers)
    for idx in 0 1 2 3; do
        if [[ -n "${BUF_FILES[$idx]}" ]]; then
            [[ -f "${BUF_FILES[$idx]}" ]] || die "Buffer shader file not found: ${BUF_FILES[$idx]}"
            cp "${BUF_FILES[$idx]}" "$STAGE_DIR/shaders/shadertoy/buf${idx}.glsl"
        else
            printf 'void mainImage(out vec4 fragColor, in vec2 fragCoord) { fragColor = vec4(0.0); }\n' \
                > "$STAGE_DIR/shaders/shadertoy/buf${idx}.glsl"
        fi
    done

    # Compile SPIR-V shaders
    echo "[run_shadertoy] Compiling SPIR-V shaders..." >&2
    if [[ "$USE_SPIRV_OPT" -eq 1 ]]; then
        command -v spirv-opt >/dev/null 2>&1 || die "'spirv-opt' not found in PATH"
    fi
    (
        cd "$STAGE_DIR/shaders"
        glslangValidator -V100 src/main.vert -o spv/main.vert.spv >/dev/null
        glslangValidator -V100 src/buf.vert  -o spv/buf.vert.spv  >/dev/null
        glslangValidator -V100 ${GLSL_DEFINES[@]+"${GLSL_DEFINES[@]}"} src/main.frag -o spv/main.frag.spv >/dev/null
        glslangValidator -V100 ${GLSL_DEFINES[@]+"${GLSL_DEFINES[@]}"} src/buf.frag  -o spv/buf.frag.spv  >/dev/null
        glslangValidator -V100 ${GLSL_DEFINES[@]+"${GLSL_DEFINES[@]}"} src/buf1.frag -o spv/buf1.frag.spv >/dev/null
        glslangValidator -V100 ${GLSL_DEFINES[@]+"${GLSL_DEFINES[@]}"} src/buf2.frag -o spv/buf2.frag.spv >/dev/null
        glslangValidator -V100 ${GLSL_DEFINES[@]+"${GLSL_DEFINES[@]}"} src/buf3.frag -o spv/buf3.frag.spv >/dev/null
        if [[ "$USE_SPIRV_OPT" -eq 1 ]]; then
            for spv in spv/main.frag.spv spv/buf.frag.spv spv/buf1.frag.spv spv/buf2.frag.spv spv/buf3.frag.spv; do
                spirv-opt -O "$spv" -o "${spv}.opt"
                mv "${spv}.opt" "$spv"
            done
        fi
    )
    if [[ "$MEASURE" -eq 1 ]]; then
        python3 - "$STAGE_DIR/shaders/spv/main.frag.spv" <<'PYEOF' >&2
import struct, sys
data = open(sys.argv[1], "rb").read()
words = struct.unpack(f"<{len(data)//4}I", data)
i, insts, blks = 5, 0, 0
while i < len(words):
    wc = words[i] >> 16
    if (words[i] & 0xFFFF) == 248: blks += 1
    insts += 1
    i += wc
print(f"[run_shadertoy] main.frag.spv: {insts} SPIR-V insts, id_bound={words[3]}, blocks={blks}")
PYEOF
    fi
fi

XVFB_DISPLAY=""
start_xvfb() {
    local disp_file="$WORKDIR/xvfb_display"
    : > "$disp_file"
    exec 3>"$disp_file"
    # Screen slightly larger than requested window to avoid WM/root clamping
    local scr_w=$(( WIDTH > 1280 ? WIDTH : 1280 ))
    local scr_h=$(( HEIGHT > 720 ? HEIGHT : 720 ))
    Xvfb -displayfd 3 -screen 0 "${scr_w}x${scr_h}x24" -nolisten tcp >/dev/null 2>&1 &
    XVFB_PID=$!
    exec 3>&-

    local waited=0
    while [[ ! -s "$disp_file" ]]; do
        if ! kill -0 "$XVFB_PID" 2>/dev/null; then
            die "Xvfb failed to start"
        fi
        waited=$((waited + 1))
        if [[ $waited -ge 100 ]]; then
            die "Timed out waiting for Xvfb display readiness"
        fi
        sleep 0.05
    done
    XVFB_DISPLAY=":$(tr -d '[:space:]' < "$disp_file")"
}

if [[ "$HEADLESS" -eq 1 && "$DRY_RUN" -eq 0 ]]; then
    start_xvfb
fi

build_launcher_args() {
    LAUNCHER_ARGS=(
        --resX "$WIDTH"
        --resY "$HEIGHT"
        --present_mode "$PRESENT_MODE_VAL"
    )
    [[ "$PRINT_FPS" -eq 1 ]] && LAUNCHER_ARGS+=(--print_fps)
    [[ "$MAX_FRAMES" -gt 0 ]] && LAUNCHER_ARGS+=(--max_frames "$MAX_FRAMES")
    [[ -n "$FIXED_DT" ]] && LAUNCHER_ARGS+=(--fixed_dt "$FIXED_DT")
    [[ "$TAKE_SCREENSHOT" -eq 1 ]] && LAUNCHER_ARGS+=(--screenshot_and_close)
    [[ "$PAUSE" -eq 1 ]] && LAUNCHER_ARGS+=(--pause)
    [[ "$RELOAD_SHADERS" -eq 1 ]] && LAUNCHER_ARGS+=(--reload_shaders)
    if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
        LAUNCHER_ARGS+=("${EXTRA_ARGS[@]}")
    fi
}

build_driver_env() {
    local drv="$1"
    local icd
    ENV_ARGS=()
    if [[ "$HEADLESS" -eq 1 ]]; then
        ENV_ARGS+=(-u WAYLAND_DISPLAY "DISPLAY=${XVFB_DISPLAY:-:<xvfb>}")
    fi
    if [[ "$drv" == "vrooom" ]]; then
        icd="$VROOOM_ICD"
        [[ -n "$THREADS" ]] && ENV_ARGS+=("VROOOM_THREADS=$THREADS")
        [[ -n "$WAVE_WIDTH" ]] && ENV_ARGS+=("VROOOM_WAVE_WIDTH=$WAVE_WIDTH")
        [[ "$STATS" -eq 1 ]] && ENV_ARGS+=("VROOOM_STATS=1")
    else
        icd="$LAVAPIPE_ICD"
        [[ -n "$THREADS" ]] && ENV_ARGS+=("LP_NUM_THREADS=$THREADS")
    fi
    local loader_debug
    if [[ "$VERBOSE" -eq 1 ]]; then
        loader_debug="${VK_LOADER_DEBUG:-driver,warn,error}"
    else
        loader_debug="${VK_LOADER_DEBUG:-warn,error}"
    fi
    ENV_ARGS+=(
        "VK_DRIVER_FILES=$icd"
        "VK_ICD_FILENAMES=$icd"
        "VK_LOADER_DEBUG=$loader_debug"
    )
    CURRENT_ICD="$icd"
}

LAST_BENCH_LINE=""
LAST_SHOT_PATH=""

run_for_driver() {
    local drv="$1"
    LAST_BENCH_LINE=""
    LAST_SHOT_PATH=""

    local run_dir="$WORKDIR/exec_${drv}"
    mkdir -p "$run_dir"
    ln -sfn "$STAGE_DIR/shaders" "$run_dir/shaders"
    ln -sfn "$STAGE_DIR/textures" "$run_dir/textures"

    build_driver_env "$drv"
    build_launcher_args

    if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "=== Driver: $drv ($CURRENT_ICD) ==="
        echo "# cwd: $run_dir"
        printf 'env '
        printf '%q ' "${ENV_ARGS[@]}" "$BIN" "${LAUNCHER_ARGS[@]}"
        echo ""
        return 0
    fi

    echo "[run_shadertoy] Driver  : $drv ($CURRENT_ICD)" >&2
    echo "[run_shadertoy] Backend : $BACKEND (${WIDTH}x${HEIGHT}, present=$PRESENT_MODE${XVFB_DISPLAY:+, Xvfb $XVFB_DISPLAY})" >&2
    if [[ -n "$SHADER_FILE" ]]; then
        echo "[run_shadertoy] Shader  : $SHADER_FILE" >&2
    else
        echo "[run_shadertoy] Shader  : <default bundled demo>" >&2
    fi

    local log_file="$WORKDIR/out_${drv}.log"
    local time_log="$WORKDIR/time_${drv}.log"
    local run_cmd=(env "${ENV_ARGS[@]}" "$BIN" "${LAUNCHER_ARGS[@]}")
    if [[ "$MEASURE" -eq 1 && -x /usr/bin/time ]]; then
        run_cmd=(/usr/bin/time -v -o "$time_log" "${run_cmd[@]}")
    fi
    if [[ "$MAX_FRAMES" -gt 0 ]]; then
        (cd "$run_dir" && "${run_cmd[@]}") 2>&1 | tee "$log_file"
        LAST_BENCH_LINE="$(grep '^\[bench\]' "$log_file" | tail -n 1 || true)"
    else
        (cd "$run_dir" && "${run_cmd[@]}")
    fi
    if [[ "$MEASURE" -eq 1 && -f "$time_log" ]]; then
        local max_rss wall_t
        max_rss="$(awk -F': ' '/Maximum resident set size/ {print $2}' "$time_log" | tail -n 1)"
        wall_t="$(awk -F': ' '/Elapsed \(wall clock\) time/ {print $2}' "$time_log" | tail -n 1)"
        echo "[run_shadertoy] [$drv] Peak RSS: ${max_rss:-?} KiB, Wall: ${wall_t:-?}" >&2
    fi

    if [[ "$TAKE_SCREENSHOT" -eq 1 && -f "$run_dir/screenshot_0.bmp" ]]; then
        local dest=""
        local want_png=0
        if [[ -n "$SCREENSHOT_OUT" ]]; then
            [[ "$SCREENSHOT_OUT" == *.png ]] && want_png=1
            if [[ "$DRIVER" == "both" ]]; then
                if [[ "$want_png" -eq 1 ]]; then
                    dest="${SCREENSHOT_OUT%.png}_${drv}.png"
                else
                    dest="${SCREENSHOT_OUT%.bmp}_${drv}.bmp"
                fi
            else
                dest="$SCREENSHOT_OUT"
            fi
        else
            dest="$PWD/screenshot_${drv}.bmp"
        fi
        mkdir -p "$(dirname "$dest")"
        if [[ "$want_png" -eq 1 ]]; then
            if ! python3 - "$run_dir/screenshot_0.bmp" "$dest" <<'PYEOF'
import sys
try:
    from PIL import Image
except ImportError:
    sys.exit(2)
Image.open(sys.argv[1]).save(sys.argv[2])
PYEOF
            then
                dest="${dest%.png}.bmp"
                cp "$run_dir/screenshot_0.bmp" "$dest"
                echo "[run_shadertoy] WARNING: python3-pil not installed; saved BMP fallback: $dest" >&2
            fi
        else
            cp "$run_dir/screenshot_0.bmp" "$dest"
        fi
        LAST_SHOT_PATH="$dest"
        echo "[run_shadertoy] Saved screenshot: $dest" >&2
    fi
}

if [[ "$DRIVER" != "both" ]]; then
    run_for_driver "$DRIVER"
    exit $?
fi

run_for_driver lavapipe
LVP_LINE="$LAST_BENCH_LINE"
LVP_SHOT="$LAST_SHOT_PATH"

echo ""
run_for_driver vrooom
VRM_LINE="$LAST_BENCH_LINE"
VRM_SHOT="$LAST_SHOT_PATH"

if [[ "$DRY_RUN" -eq 1 ]]; then
    exit 0
fi

python3 - "$WIDTH" "$HEIGHT" "$THREADS" "$WAVE_WIDTH" "$LVP_LINE" "$VRM_LINE" "$LVP_SHOT" "$VRM_SHOT" <<'PYEOF'
import os, re, struct, sys

w, h, threads, wave, lvp_line, vrm_line, lvp_shot, vrm_shot = sys.argv[1:9]
pat = re.compile(r"->\s*([\d.]+)\s+fps")

def parse_fps(s):
    m = pat.search(s)
    return float(m.group(1)) if m else None

lvp_fps = parse_fps(lvp_line)
vrm_fps = parse_fps(vrm_line)

cfg = [f"{w}x{h}"]
if threads: cfg.append(f"threads={threads}")
if wave: cfg.append(f"VROOOM_WAVE_WIDTH={wave}")

if lvp_line or vrm_line or (lvp_shot and vrm_shot):
    print()
    print("=" * 78)
    print(f"Shadertoy Comparison ({' | '.join(cfg)})")
    print("=" * 78)
    if lvp_line or vrm_line:
        print(f"Lavapipe : {lvp_line or 'FAILED'}")
        print(f"VROOOM   : {vrm_line or 'FAILED'}")
        if lvp_fps and vrm_fps and lvp_fps > 0:
            print(f"Speedup  : {vrm_fps / lvp_fps:.2f}x (VROOOM / Lavapipe; >1.00x means VROOOM is faster)")
    if lvp_shot and vrm_shot and os.path.isfile(lvp_shot) and os.path.isfile(vrm_shot):
        def read_rgb(p):
            if p.endswith(".png"):
                try:
                    from PIL import Image
                except ImportError:
                    return None
                im = Image.open(p).convert("RGB")
                return im.width, im.height, im.tobytes(), 3
            d = open(p, "rb").read()
            off = struct.unpack_from("<I", d, 10)[0]
            bw, bh = struct.unpack_from("<ii", d, 18)
            return bw, abs(bh), d[off:], 4
        r1, r2 = read_rgb(lvp_shot), read_rgb(vrm_shot)
        if r1 is None or r2 is None:
            print("Pixels   : (skipped PNG comparison; python3-pil not installed)")
        else:
            w1, h1, p1, s1 = r1
            w2, h2, p2, s2 = r2
            if (w1, h1, s1, len(p1)) == (w2, h2, s2, len(p2)):
                n = w1 * h1
                diff = 0
                max_d = 0
                sum_d = 0
                if s1 == 3:
                    for i in range(0, len(p1), 3):
                        dr = abs(p1[i] - p2[i])
                        dg = abs(p1[i+1] - p2[i+1])
                        db = abs(p1[i+2] - p2[i+2])
                        m = max(dr, dg, db)
                        if m:
                            diff += 1
                            if m > max_d: max_d = m
                            sum_d += dr + dg + db
                else:
                    for i in range(0, len(p1), 4):
                        dr = abs(p1[i+3] - p2[i+3])
                        dg = abs(p1[i+2] - p2[i+2])
                        db = abs(p1[i+1] - p2[i+1])
                        m = max(dr, dg, db)
                        if m:
                            diff += 1
                            if m > max_d: max_d = m
                            sum_d += dr + dg + db
                print(f"Pixels   : {diff}/{n} differ ({100.0*diff/n:.3f}%), max_diff={max_d}/255, mean_abs={sum_d/(n*3):.4f}/255")
    print("=" * 78)
PYEOF
