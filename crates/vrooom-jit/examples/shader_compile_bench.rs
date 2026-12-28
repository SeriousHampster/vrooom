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

//! Pure-Rust Tier-1 SPIR-V -> Cranelift JIT compile & raw wave microbenchmark.
//!
//! Measures cold fragment shader compile time, peak RSS (`ru_maxrss`), exact JIT
//! executable + rodata code footprint from [`JitArenaPool::stats`], compiled
//! variant count (1 vs 3), and single-threaded raw wave execution throughput.
//!
//! Usage:
//!   cargo run --release -p vrooom-jit --example shader_compile_bench -- \
//!       [--wave-width 64] [--res 640x360] [--iters 32] [--time 1.5] [--json] <shader.spv>...

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::Path;
use std::process;
use std::time::Instant;

use vrooom_jit::{
    compile_fragment_shader_in_arena, inspect_spirv, DescriptorTable, FragmentWaveContext,
    JitArenaPool, ShaderStage, WaveWidth, FS_FLAG_SKIP_DEPTH, Z_QUAD_F32_LUT,
};
use vrooom_rast::{PixelRect, TriangleSetup};

#[repr(C)]
#[derive(Copy, Clone)]
struct ShadertoyPushConstants {
    i_resolution: [f32; 3],
    i_time: f32,
    i_time_delta: f32,
    i_frame: i32,
    _pad0: f32,
    _pad1: f32,
    i_mouse: [f32; 4],
}

fn read_ru_maxrss_kib() -> u64 {
    let mut ru = core::mem::MaybeUninit::<libc::rusage>::zeroed();
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, ru.as_mut_ptr()) };
    if rc != 0 {
        return 0;
    }
    let ru = unsafe { ru.assume_init() };
    #[cfg(target_os = "macos")]
    {
        (ru.ru_maxrss as u64) / 1024
    }
    #[cfg(not(target_os = "macos"))]
    {
        ru.ru_maxrss as u64
    }
}

fn read_vm_rss_kib() -> (u64, u64) {
    let Ok(text) = fs::read_to_string("/proc/self/status") else {
        let r = read_ru_maxrss_kib();
        return (r, r);
    };
    let mut rss = 0u64;
    let mut hwm = 0u64;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            if let Some(tok) = rest.split_whitespace().next() {
                rss = tok.parse().unwrap_or(0);
            }
        } else if let Some(rest) = line.strip_prefix("VmHWM:") {
            if let Some(tok) = rest.split_whitespace().next() {
                hwm = tok.parse().unwrap_or(0);
            }
        }
    }
    (rss, hwm.max(read_ru_maxrss_kib()))
}

fn parse_spv_file(path: &str) -> Result<Vec<u32>, String> {
    let bytes = fs::read(path).map_err(|e| format!("failed to read '{path}': {e}"))?;
    if bytes.len() < 20 || !bytes.len().is_multiple_of(4) {
        return Err(format!(
            "invalid SPIR-V byte length {} in '{path}'",
            bytes.len()
        ));
    }
    let (chunks, _) = bytes.as_chunks::<4>();
    let mut words = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        words.push(u32::from_le_bytes(*chunk));
    }
    Ok(words)
}

fn build_fullscreen_tri(width: u32, height: u32) -> TriangleSetup {
    let wf = width as f32;
    let hf = height as f32;
    let mut tri = TriangleSetup {
        x0: 0.0,
        y0: 0.0,
        z0: 0.5,
        dz10: 0.0,
        dz20: 0.0,
        q0: 1.0,
        q1: 1.0,
        q2: 1.0,
        // Vertex 0 = (0, 0), Vertex 1 = (2*W, 0), Vertex 2 = (0, 2*H)
        db1_dx: 1.0 / (2.0 * wf),
        db1_dy: 0.0,
        db2_dx: 0.0,
        db2_dy: 1.0 / (2.0 * hf),
        bbox: PixelRect {
            min_x: 0,
            min_y: 0,
            max_x: width as i32,
            max_y: height as i32,
        },
        active_varying_count: 2,
        is_front_facing: 1,
        ..TriangleSetup::default()
    };
    // Location 0 (vUv): v0=(0,0), v1=(2,0), v2=(0,2)
    tri.varyings[0] = [0.0, 2.0, 0.0];
    tri.varyings[1] = [0.0, 0.0, 2.0];
    tri
}

fn fnv1a_update(mut hash: u64, out_color: &[f32; 4 * 64], lanes: usize) -> u64 {
    for lane in 0..lanes {
        for ch in 0..3 {
            let v = out_color[ch * 64 + lane];
            let q = if v.is_nan() {
                0u8
            } else {
                (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
            };
            hash ^= q as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
    hash
}

fn usage() {
    eprintln!(
        "Usage: shader_compile_bench [--wave-width 4|16|64] [--res WxH] [--iters N] [--time T] [--json] <shader.spv>..."
    );
}

fn main() {
    let mut wave_width = WaveWidth::W64;
    let mut width = 640u32;
    let mut height = 360u32;
    let mut iters = 32usize;
    let mut time_sec = 1.5f32;
    let mut json_out = false;
    let mut spv_paths: Vec<String> = Vec::new();

    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--wave-width" => {
                i += 1;
                let v = args.get(i).map(String::as_str).unwrap_or("");
                wave_width = match v {
                    "4" => WaveWidth::W4,
                    "16" => WaveWidth::W16,
                    "64" => WaveWidth::W64,
                    _ => {
                        eprintln!("Invalid --wave-width '{v}' (expected 4|16|64)");
                        process::exit(2);
                    }
                };
            }
            "--res" => {
                i += 1;
                let v = args.get(i).map(String::as_str).unwrap_or("");
                let Some((w, h)) = v.split_once('x') else {
                    eprintln!("Invalid --res '{v}' (expected WxH)");
                    process::exit(2);
                };
                width = w.parse().unwrap_or(0);
                height = h.parse().unwrap_or(0);
                if width == 0 || height == 0 {
                    eprintln!("Invalid --res '{v}'");
                    process::exit(2);
                }
            }
            "--iters" => {
                i += 1;
                let v = args.get(i).map(String::as_str).unwrap_or("");
                iters = v.parse().unwrap_or_else(|_| {
                    eprintln!("Invalid --iters '{v}'");
                    process::exit(2);
                });
            }
            "--time" => {
                i += 1;
                let v = args.get(i).map(String::as_str).unwrap_or("");
                time_sec = v.parse().unwrap_or_else(|_| {
                    eprintln!("Invalid --time '{v}'");
                    process::exit(2);
                });
            }
            "--json" => json_out = true,
            "-h" | "--help" => {
                usage();
                return;
            }
            arg if arg.starts_with('-') => {
                eprintln!("Unknown option: {arg}");
                usage();
                process::exit(2);
            }
            path => spv_paths.push(path.to_string()),
        }
        i += 1;
    }

    if spv_paths.is_empty() {
        usage();
        process::exit(2);
    }

    let lanes = wave_width as usize;
    let exec_mask = if lanes == 64 {
        u64::MAX
    } else {
        (1u64 << lanes) - 1
    };
    let tri = build_fullscreen_tri(width, height);
    let desc_table = DescriptorTable::default();
    let push_consts = ShadertoyPushConstants {
        i_resolution: [width as f32, height as f32, 1.0],
        i_time: time_sec,
        i_time_delta: 1.0 / 60.0,
        i_frame: 90,
        _pad0: 0.0,
        _pad1: 0.0,
        i_mouse: [0.0; 4],
    };

    if !json_out {
        println!(
            "{:<22} {:>8} {:>7} {:>4} {:>10} {:>9} {:>9} {:>10} {:>9} {:>10} {:>18}",
            "shader",
            "spv_inst",
            "id_bnd",
            "vars",
            "compile_ms",
            "exec_kb",
            "ro_kb",
            "peak_rss_mb",
            "us/wave",
            "MPix/s",
            "fnv1a"
        );
    }

    for path in &spv_paths {
        let words = match parse_spv_file(path) {
            Ok(w) => w,
            Err(e) => {
                eprintln!("ERROR: {e}");
                process::exit(1);
            }
        };
        let summary = match inspect_spirv(&words, ShaderStage::Fragment, wave_width) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("ERROR: inspect_spirv({path}): {e:?}");
                process::exit(1);
            }
        };

        let arena = JitArenaPool::new();
        let empty_spec: HashMap<u32, u64> = HashMap::new();
        let (rss_before_kib, _) = read_vm_rss_kib();
        let t0 = Instant::now();
        let compiled =
            match compile_fragment_shader_in_arena(&arena, &words, "main", &empty_spec, &[]) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("ERROR: compile_fragment_shader_in_arena({path}): {e:?}");
                    process::exit(1);
                }
            };
        let compile_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        let (rss_after_kib, peak_rss_kib) = read_vm_rss_kib();
        let stats = arena.stats();

        let variants = 1u32
            + u32::from(compiled.fast_affine_nodepth_fn.is_some())
            + u32::from(compiled.fast_persp_nodepth_fn.is_some());
        let entry = if lanes == 64 {
            compiled.fast_affine_nodepth_fn.unwrap_or(compiled.entry_fn)
        } else {
            compiled.entry_fn
        };

        let mut out_color = [0.0f32; 4 * 64];
        let mut out_depth = [0.5f32; 64];
        let mut hash = 0xcbf2_9ce4_8422_2325u64;

        let tiles_x = (width / 8).max(1) as i32;
        let tiles_y = (height / 8).max(1) as i32;

        // Warm up 1 wave before timing
        if iters > 0 {
            let mut ctx = FragmentWaveContext {
                wave_width: lanes as u32,
                quad_base: 0,
                tile_px_x: (tiles_x / 2) * 8,
                tile_px_y: (tiles_y / 2) * 8,
                exec_mask,
                live_mask: exec_mask,
                tri: &tri,
                z_lut: Z_QUAD_F32_LUT.0.as_ptr(),
                out_color: out_color.as_mut_ptr(),
                out_depth: out_depth.as_mut_ptr(),
                descriptors: &desc_table,
                push_constants: (&push_consts as *const ShadertoyPushConstants).cast::<u8>(),
                push_constants_size: core::mem::size_of::<ShadertoyPushConstants>() as u32,
                flags: FS_FLAG_SKIP_DEPTH,
                ..FragmentWaveContext::default()
            };
            unsafe {
                entry(&mut ctx);
            }
        }

        let exec_t0 = Instant::now();
        for w_idx in 0..iters {
            // Deterministic sample of tiles spanning the viewport
            let tx = ((w_idx as i32 * 7 + 3) % tiles_x) * 8;
            let ty = ((w_idx as i32 * 5 + 2) % tiles_y) * 8;
            let mut ctx = FragmentWaveContext {
                wave_width: lanes as u32,
                quad_base: 0,
                tile_px_x: tx,
                tile_px_y: ty,
                exec_mask,
                live_mask: exec_mask,
                tri: &tri,
                z_lut: Z_QUAD_F32_LUT.0.as_ptr(),
                out_color: out_color.as_mut_ptr(),
                out_depth: out_depth.as_mut_ptr(),
                descriptors: &desc_table,
                push_constants: (&push_consts as *const ShadertoyPushConstants).cast::<u8>(),
                push_constants_size: core::mem::size_of::<ShadertoyPushConstants>() as u32,
                flags: FS_FLAG_SKIP_DEPTH,
                ..FragmentWaveContext::default()
            };
            unsafe {
                entry(&mut ctx);
            }
            hash = fnv1a_update(hash, &out_color, lanes);
        }
        let exec_secs = exec_t0.elapsed().as_secs_f64();
        let us_per_wave = if iters > 0 {
            (exec_secs * 1_000_000.0) / (iters as f64)
        } else {
            0.0
        };
        let mpix_per_sec = if iters > 0 && exec_secs > 0.0 {
            ((iters * lanes) as f64) / (exec_secs * 1_000_000.0)
        } else {
            0.0
        };

        let name = Path::new(path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(path);
        if json_out {
            let mut escaped_name = String::with_capacity(name.len());
            for ch in name.chars() {
                match ch {
                    '"' => escaped_name.push_str("\\\""),
                    '\\' => escaped_name.push_str("\\\\"),
                    c if c.is_control() => escaped_name.push_str(&format!("\\u{:04x}", c as u32)),
                    c => escaped_name.push(c),
                }
            }
            println!(
                "{{\"shader\":\"{}\",\"spv_insts\":{},\"id_bound\":{},\"variants\":{},\"compile_ms\":{:.3},\"exec_bytes\":{},\"rodata_bytes\":{},\"mapped_bytes\":{},\"rss_before_kib\":{},\"rss_after_kib\":{},\"peak_rss_kib\":{},\"us_per_wave\":{:.3},\"mpix_per_sec\":{:.3},\"fnv1a\":\"0x{:016x}\"}}",
                escaped_name,
                summary.instruction_count,
                summary.id_bound,
                variants,
                compile_ms,
                stats.exec_allocated_bytes,
                stats.rodata_allocated_bytes,
                stats.total_mapped_bytes,
                rss_before_kib,
                rss_after_kib,
                peak_rss_kib,
                us_per_wave,
                mpix_per_sec,
                hash
            );
        } else {
            println!(
                "{:<22} {:>8} {:>7} {:>4} {:>10.2} {:>9.1} {:>9.1} {:>10.1} {:>9.1} {:>10.3} 0x{:016x}",
                name,
                summary.instruction_count,
                summary.id_bound,
                variants,
                compile_ms,
                stats.exec_allocated_bytes as f64 / 1024.0,
                stats.rodata_allocated_bytes as f64 / 1024.0,
                peak_rss_kib as f64 / 1024.0,
                us_per_wave,
                mpix_per_sec,
                hash
            );
        }

        drop(compiled);
        arena.clear_hot_shader_caches();
        arena.rotate_and_reclaim();
    }
}
