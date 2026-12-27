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

# Capture a portable Vulkan .gfxr trace from Chrome running any URL (e.g. WebGL Samples)
# on Lavapipe with VK_LAYER_VROOOM_compat masking extensions/features/MSAA to match VROOOM,
# then optimize the captured trace with gfxrecon-optimize.
#
# Usage:
#   ./scripts/capture_chrome_trace.sh --url <URL> --out <output.gfxr> [options]
#
# Options:
#   --url <URL>               Target URL to load in headless Xvfb Chrome (required)
#   --out <path.gfxr>         Destination optimized .gfxr path (required)
#   --frames <start-end>      GFXReconstruct trim frame range (default: 120-140)
#   --duration <secs>         Max seconds to run Chrome while capturing (default: 35)
#   --size <WxH>              Chrome window size (default: 1024x1024)
#   --keep-raw                Keep unoptimized raw .gfxr alongside --out
#   --lavapipe-icd <path>     Override Lavapipe ICD JSON path
#   --gfxrecon-build <dir>    Override gfxreconstruct build directory
#   -h, --help                Show this help message
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/common_deps.sh
source "$ROOT/scripts/common_deps.sh"
LAVAPIPE_ICD="${LAVAPIPE_ICD:-$(default_lavapipe_icd "$ROOT")}"
GFXRECON_BUILD="${GFXRECON_BUILD:-$ROOT/../gfxreconstruct/build}"

URL=""
OUT_PATH=""
FRAME_RANGE="120-140"
DURATION=35
WIN_SIZE="1024x1024"
KEEP_RAW=0

usage() {
    sed -n '17,33p' "$0" | sed 's/^# \{0,1\}//'
}

die() {
    echo "ERROR: $*" >&2
    exit 2
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --url)            URL="$2"; shift 2 ;;
        --url=*)          URL="${1#*=}"; shift ;;
        --out)            OUT_PATH="$2"; shift 2 ;;
        --out=*)          OUT_PATH="${1#*=}"; shift ;;
        --frames)         FRAME_RANGE="$2"; shift 2 ;;
        --frames=*)       FRAME_RANGE="${1#*=}"; shift ;;
        --duration)       DURATION="$2"; shift 2 ;;
        --duration=*)     DURATION="${1#*=}"; shift ;;
        --size)           WIN_SIZE="$2"; shift 2 ;;
        --size=*)         WIN_SIZE="${1#*=}"; shift ;;
        --keep-raw)       KEEP_RAW=1; shift ;;
        --lavapipe-icd)   LAVAPIPE_ICD="$2"; shift 2 ;;
        --gfxrecon-build) GFXRECON_BUILD="$2"; shift 2 ;;
        -h|--help)        usage; exit 0 ;;
        *)                die "Unknown argument: $1" ;;
    esac
done

[[ -n "$URL" ]] || die "--url is required"
[[ -n "$OUT_PATH" ]] || die "--out is required"
require_lavapipe_icd "$LAVAPIPE_ICD" "$ROOT"
require_gfxrecon "$GFXRECON_BUILD" "$GFXRECON_BUILD/layer" "$ROOT"
command -v Xvfb >/dev/null 2>&1 || die "Xvfb not found in PATH"

CHROME_BIN=""
for c in google-chrome google-chrome-beta google-chrome-unstable chromium chromium-browser; do
    if command -v "$c" >/dev/null 2>&1; then
        CHROME_BIN="$(command -v "$c")"
        break
    fi
done
[[ -n "$CHROME_BIN" ]] || die "Chrome/Chromium not found in PATH"

# Ensure VK_LAYER_VROOOM_compat is built in /tmp (never leave build outputs untracked in git)
COMPAT_SRC="$ROOT/tools/vrooom_compat_layer/vrooom_compat_layer.c"
COMPAT_JSON="$ROOT/tools/vrooom_compat_layer/VkLayer_vrooom_compat.json"
COMPAT_DIR="/tmp/vrooom_compat_layer_build"
mkdir -p "$COMPAT_DIR"
if [[ ! -f "$COMPAT_DIR/libVkLayer_vrooom_compat.so" || "$COMPAT_SRC" -nt "$COMPAT_DIR/libVkLayer_vrooom_compat.so" ]]; then
    echo "[capture] Building VK_LAYER_VROOOM_compat ..." >&2
    gcc -O2 -shared -fPIC -Wall -Wextra -I"$ROOT/third_party/Vulkan-Headers/include" "$COMPAT_SRC" -lpthread -o "$COMPAT_DIR/libVkLayer_vrooom_compat.so"
fi
cp -f "$COMPAT_JSON" "$COMPAT_DIR/VkLayer_vrooom_compat.json"

WORKDIR="$(mktemp -d /tmp/vrooom_cap_XXXXXX)"
PROF_DIR="$WORKDIR/profile"
RAW_PREFIX="$WORKDIR/capture.gfxr"
mkdir -p "$PROF_DIR" "$(dirname "$OUT_PATH")"

DISP_NUM=$(( 60 + ($$ % 35) ))
XVFB_PID=""
CHROME_PID=""
cleanup() {
    [[ -n "$CHROME_PID" ]] && kill -TERM "$CHROME_PID" 2>/dev/null || true
    [[ -n "$XVFB_PID" ]] && kill -TERM "$XVFB_PID" 2>/dev/null || true
    rm -rf "$WORKDIR"
}
trap cleanup EXIT

WIN_W="${WIN_SIZE%x*}"
WIN_H="${WIN_SIZE#*x}"

Xvfb ":${DISP_NUM}" -screen 0 "$((WIN_W + 64))x$((WIN_H + 128))x24" -ac >/dev/null 2>&1 &
XVFB_PID=$!
python3 -c 'import time; time.sleep(0.6)'

echo "[capture] Launching Chrome on :${DISP_NUM} -> $URL (frames=$FRAME_RANGE, max=${DURATION}s) ..." >&2
(
    cd /tmp
    export DISPLAY=":${DISP_NUM}"
    export VK_DRIVER_FILES="$LAVAPIPE_ICD"
    export VK_ICD_FILENAMES="$LAVAPIPE_ICD"
    export VK_ADD_IMPLICIT_LAYER_PATH="$COMPAT_DIR"
    export VROOOM_COMPAT_LAYER=1
    export VK_LAYER_PATH="$GFXRECON_BUILD/layer"
    export VK_INSTANCE_LAYERS="VK_LAYER_LUNARG_gfxreconstruct"
    export GFXRECON_CAPTURE_FILE="$RAW_PREFIX"
    export GFXRECON_CAPTURE_FILE_TIMESTAMP=false
    export GFXRECON_CAPTURE_FRAMES="$FRAME_RANGE"
    export GFXRECON_CAPTURE_TRIGGER_TRIMMING_QUIET=true
    export GFXRECON_LOG_LEVEL=info
    exec "$CHROME_BIN" \
        --user-data-dir="$PROF_DIR" \
        --no-first-run --no-default-browser-check \
        --disable-gpu-sandbox \
        --ozone-platform=x11 \
        --use-gl=angle --use-angle=vulkan --use-vulkan=native \
        --ignore-gpu-blocklist \
        --enable-features=Vulkan,DefaultANGLEVulkan \
        --window-size="${WIN_W},${WIN_H}" \
        --disable-background-timer-throttling \
        --disable-renderer-backgrounding \
        "$URL"
) >"$WORKDIR/chrome.log" 2>&1 &
CHROME_PID=$!

# Wait until gfxreconstruct finishes writing the trimmed frame range (or timeout).
END_FRAME="${FRAME_RANGE##*-}"
python3 - "$WORKDIR/chrome.log" "$RAW_PREFIX" "$DURATION" "$CHROME_PID" <<'PYEOF'
import os, sys, time
log_path, raw_path, dur, pid = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
t0 = time.monotonic()
done = False
while time.monotonic() - t0 < dur:
    if os.path.exists(log_path):
        txt = open(log_path, errors="ignore").read()
        if "Finished recording graphics API capture" in txt:
            done = True
            break
    try:
        os.kill(pid, 0)
    except OSError:
        break
    time.sleep(0.5)
print(f"[capture] Wait finished after {time.monotonic() - t0:.1f}s (trim_complete={done})", file=sys.stderr)
PYEOF

kill -TERM "$CHROME_PID" 2>/dev/null || true
python3 -c 'import time; time.sleep(1.0)'
kill -KILL "$CHROME_PID" 2>/dev/null || true
wait "$CHROME_PID" 2>/dev/null || true
CHROME_PID=""

# Find generated .gfxr file (GFXReconstruct appends _frames_<range>.gfxr)
RAW_FILE="$(ls -1t "$WORKDIR"/capture*.gfxr 2>/dev/null | head -n 1 || true)"
if [[ -z "$RAW_FILE" || ! -s "$RAW_FILE" ]]; then
    echo "[capture] ERROR: No non-empty .gfxr capture produced! Chrome log tail:" >&2
    tail -n 40 "$WORKDIR/chrome.log" >&2
    exit 1
fi

RAW_MB="$(du -m "$RAW_FILE" | cut -f1)"
echo "[capture] Raw trace: $RAW_FILE (${RAW_MB} MB)" >&2

if [[ "$KEEP_RAW" -eq 1 ]]; then
    cp -f "$RAW_FILE" "${OUT_PATH%.gfxr}_raw.gfxr"
fi

OPT_BIN="$GFXRECON_BUILD/tools/optimize/gfxrecon-optimize"
if [[ -x "$OPT_BIN" ]]; then
    echo "[capture] Optimizing -> $OUT_PATH ..." >&2
    "$OPT_BIN" "$RAW_FILE" "$OUT_PATH" >/dev/null
    OPT_MB="$(du -m "$OUT_PATH" | cut -f1)"
    echo "[capture] Optimized trace ready: $OUT_PATH (${OPT_MB} MB)" >&2
else
    cp -f "$RAW_FILE" "$OUT_PATH"
    echo "[capture] Copied trace to $OUT_PATH (gfxrecon-optimize not found)" >&2
fi
