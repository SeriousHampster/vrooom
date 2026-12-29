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

#![no_main]

use std::cell::RefCell;

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use vrooom_rast::Z_ORDER_QUAD_OFFSETS;
use vrooom_rop::rop::{
    is_noop_alpha_over_wave, read_color_pixel_fast, resolve_rt_tile_fn, resolve_rt_wave_fn,
    write_color_pixel_fast, TileU32,
};
use vrooom_rop::types::{ActiveAttachment, ColorBlendState};
use vrooom_tex::abi::{
    DescriptorImageBinding, DescriptorSamplerBinding, DescriptorTable, TexWaveRequest,
};
use vrooom_tex::texture::{
    select_wave_2d_single, vrooom_sample_2d_quad, vrooom_sample_2d_single_mip_fast,
    SAMPLE_FLAG_CONST_OFFSET,
};
use vrooom_vk::sys;

/// 64-byte aligned 8×8 quad-linear tile buffer for 16-byte/pixel `R32G32B32A32_SFLOAT` ROPs.
#[repr(C, align(64))]
struct TileF32([f32; 256]);

thread_local! {
    /// Reusable `DescriptorTable` so Oracle 3 avoids a ~62 KiB heap alloc/zero per fuzz iteration.
    static DESC_TABLE: RefCell<Box<DescriptorTable>> =
        RefCell::new(Box::new(DescriptorTable::default()));
}

/// Biased float generator covering normal values plus adversarial IEEE-754 edge cases
/// (`sNaN`, `qNaN`, `±Inf`, `-0.0`, subnormals, large magnitudes).
#[derive(Arbitrary, Debug, Copy, Clone)]
enum EdgeF32 {
    Raw(u32),
    Zero,
    NegZero,
    One,
    NegOne,
    SNaN,
    QNaN,
    PosInf,
    NegInf,
    Subnormal,
    BigPos,
    BigNeg,
    Unit(u8),
}

impl EdgeF32 {
    fn to_f32(self) -> f32 {
        match self {
            Self::Raw(bits) => f32::from_bits(bits),
            Self::Zero => 0.0,
            Self::NegZero => -0.0,
            Self::One => 1.0,
            Self::NegOne => -1.0,
            Self::SNaN => f32::from_bits(0x7FA0_0001),
            Self::QNaN => f32::from_bits(0x7FC0_0001),
            Self::PosInf => f32::INFINITY,
            Self::NegInf => f32::NEG_INFINITY,
            Self::Subnormal => f32::from_bits(1),
            Self::BigPos => 1.0e30,
            Self::BigNeg => -1.0e30,
            Self::Unit(v) => (v as f32) / 255.0,
        }
    }
}

/// Biased 64-lane mask generator ensuring full-wave (`u64::MAX`) SIMD paths are hit continuously.
#[derive(Arbitrary, Debug, Copy, Clone)]
enum EdgeMask {
    Full,
    Empty,
    HalfLo,
    HalfHi,
    SingleLane(u8),
    Raw(u64),
}

impl EdgeMask {
    fn to_u64(self) -> u64 {
        match self {
            Self::Full => u64::MAX,
            Self::Empty => 0,
            Self::HalfLo => 0x0000_0000_FFFF_FFFF,
            Self::HalfHi => 0xFFFF_FFFF_0000_0000,
            Self::SingleLane(l) => 1u64 << (l & 63),
            Self::Raw(m) => m,
        }
    }
}

#[derive(Arbitrary, Debug)]
struct DiffInput {
    case_sel: u8,
    fmt_sel: u8,
    blend_mode: u8,
    write_mask: u8,
    surviving_mask: EdgeMask,
    unaligned_pad: bool,
    src_r: [EdgeF32; 8],
    src_g: [EdgeF32; 8],
    src_b: [EdgeF32; 8],
    src_a: [EdgeF32; 8],
    /// Optional single-lane override so lanes `8..63` vary independently of lanes `0..7`.
    override_lane: Option<(u8, [EdgeF32; 4])>,
    dst_pixels: [u32; 64],
    tex_u: [EdgeF32; 4],
    tex_v: [EdgeF32; 4],
    tex_linear: bool,
    tex_bgra: bool,
    tex_srgb: bool,
    tex_npot: bool,
    tex_wave_quad_mask: u8,
    tex_addr_u: u8,
    tex_addr_v: u8,
    tex_swizzle: [u8; 4],
    tex_pixels: [u32; 16],
    blit_fy: u8,
    blit_swap_rb: bool,
    blit_scale_sel: u8,
}

const ROP_FORMATS: &[sys::VkFormat] = &[
    sys::VK_FORMAT_R8G8B8A8_UNORM,
    sys::VK_FORMAT_B8G8R8A8_UNORM,
    sys::VK_FORMAT_R8G8B8A8_SRGB,
    sys::VK_FORMAT_B8G8R8A8_SRGB,
    sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32,
    sys::VK_FORMAT_R32G32B32A32_SFLOAT,
];

fn build_soa(input: &DiffInput) -> [f32; 256] {
    let mut soa = [0.0f32; 256];
    for i in 0..64 {
        soa[i] = input.src_r[i & 7].to_f32();
        soa[64 + i] = input.src_g[i & 7].to_f32();
        soa[128 + i] = input.src_b[i & 7].to_f32();
        soa[192 + i] = input.src_a[i & 7].to_f32();
    }
    if let Some((lane_raw, rgba)) = input.override_lane {
        let lane = (lane_raw & 63) as usize;
        soa[lane] = rgba[0].to_f32();
        soa[64 + lane] = rgba[1].to_f32();
        soa[128 + lane] = rgba[2].to_f32();
        soa[192 + lane] = rgba[3].to_f32();
    }
    soa
}

fn make_blend(blend_mode: u8, write_mask: u8) -> ColorBlendState {
    let mut b = ColorBlendState::default();
    // Bias half the inputs to full `0xF` write mask so all specialized SIMD blend
    // fast paths are hit continuously while still fuzzing all 16 partial masks.
    b.write_mask = if (write_mask & 0x10) == 0 {
        0xF
    } else {
        (write_mask & 0xF) as u32
    };
    b.color_op = sys::VK_BLEND_OP_ADD;
    b.alpha_op = sys::VK_BLEND_OP_ADD;
    match blend_mode % 12 {
        0 => {
            b.enable = false;
        }
        1 => {
            // MODE_ALPHA_OVER
            b.enable = true;
            b.src_color = sys::VK_BLEND_FACTOR_SRC_ALPHA;
            b.dst_color = sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            b.src_alpha = sys::VK_BLEND_FACTOR_ONE;
            b.dst_alpha = sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        }
        2 => {
            // MODE_PREMUL_OVER
            b.enable = true;
            b.src_color = sys::VK_BLEND_FACTOR_ONE;
            b.dst_color = sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            b.src_alpha = sys::VK_BLEND_FACTOR_ONE;
            b.dst_alpha = sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        }
        3 => {
            // MODE_ALPHA_OVER_SAME
            b.enable = true;
            b.src_color = sys::VK_BLEND_FACTOR_SRC_ALPHA;
            b.dst_color = sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            b.src_alpha = sys::VK_BLEND_FACTOR_SRC_ALPHA;
            b.dst_alpha = sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        }
        4 => {
            // MODE_ALPHA_OVER_RGB (RGB-only write mask 0x7)
            b.enable = true;
            b.write_mask = 0x7;
            b.src_color = sys::VK_BLEND_FACTOR_SRC_ALPHA;
            b.dst_color = sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            b.src_alpha = sys::VK_BLEND_FACTOR_ONE;
            b.dst_alpha = sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        }
        5 => {
            // MODE_ADDITIVE
            b.enable = true;
            b.src_color = sys::VK_BLEND_FACTOR_ONE;
            b.dst_color = sys::VK_BLEND_FACTOR_ONE;
            b.src_alpha = sys::VK_BLEND_FACTOR_ONE;
            b.dst_alpha = sys::VK_BLEND_FACTOR_ONE;
        }
        6 => {
            // MODE_MODULATE
            b.enable = true;
            b.src_color = sys::VK_BLEND_FACTOR_DST_COLOR;
            b.dst_color = sys::VK_BLEND_FACTOR_ZERO;
            b.src_alpha = sys::VK_BLEND_FACTOR_DST_ALPHA;
            b.dst_alpha = sys::VK_BLEND_FACTOR_ZERO;
        }
        7 => {
            // MODE_MODULATE_2X
            b.enable = true;
            b.src_color = sys::VK_BLEND_FACTOR_DST_COLOR;
            b.dst_color = sys::VK_BLEND_FACTOR_SRC_COLOR;
            b.src_alpha = sys::VK_BLEND_FACTOR_DST_ALPHA;
            b.dst_alpha = sys::VK_BLEND_FACTOR_SRC_ALPHA;
        }
        8 => {
            // MODE_SRC_ALPHA_ADD
            b.enable = true;
            b.src_color = sys::VK_BLEND_FACTOR_SRC_ALPHA;
            b.dst_color = sys::VK_BLEND_FACTOR_ONE;
            b.src_alpha = sys::VK_BLEND_FACTOR_SRC_ALPHA;
            b.dst_alpha = sys::VK_BLEND_FACTOR_ONE;
        }
        9 => {
            // MODE_ONE_SRC_ALPHA
            b.enable = true;
            b.src_color = sys::VK_BLEND_FACTOR_ONE;
            b.dst_color = sys::VK_BLEND_FACTOR_SRC_ALPHA;
            b.src_alpha = sys::VK_BLEND_FACTOR_ONE;
            b.dst_alpha = sys::VK_BLEND_FACTOR_SRC_ALPHA;
        }
        10 => {
            // MODE_INV_SRC_COLOR
            b.enable = true;
            b.src_color = sys::VK_BLEND_FACTOR_ZERO;
            b.dst_color = sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
            b.src_alpha = sys::VK_BLEND_FACTOR_ZERO;
            b.dst_alpha = sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        }
        _ => {
            // MODE_GENERIC_BLEND (SUBTRACT / MAX)
            b.enable = true;
            b.src_color = sys::VK_BLEND_FACTOR_SRC_ALPHA;
            b.dst_color = sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            b.color_op = sys::VK_BLEND_OP_SUBTRACT;
            b.src_alpha = sys::VK_BLEND_FACTOR_ONE;
            b.dst_alpha = sys::VK_BLEND_FACTOR_ONE;
            b.alpha_op = sys::VK_BLEND_OP_MAX;
        }
    }
    b
}

fn check_packed_lsb_within(fmt: sys::VkFormat, a: u32, b: u32, max_lsb: u32) -> bool {
    if fmt == sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 {
        (a & 0x3FF).abs_diff(b & 0x3FF) <= max_lsb
            && ((a >> 10) & 0x3FF).abs_diff((b >> 10) & 0x3FF) <= max_lsb
            && ((a >> 20) & 0x3FF).abs_diff((b >> 20) & 0x3FF) <= max_lsb
            && ((a >> 30) & 0x3).abs_diff((b >> 30) & 0x3) <= max_lsb
    } else {
        (a & 0xFF).abs_diff(b & 0xFF) <= max_lsb
            && ((a >> 8) & 0xFF).abs_diff((b >> 8) & 0xFF) <= max_lsb
            && ((a >> 16) & 0xFF).abs_diff((b >> 16) & 0xFF) <= max_lsb
            && ((a >> 24) & 0xFF).abs_diff((b >> 24) & 0xFF) <= max_lsb
    }
}

unsafe fn invoke_wave_scalar_ref(
    wave_fn: vrooom_rop::rop::RtWaveFn,
    att: &ActiveAttachment,
    surviving_mask: u64,
    soa: &[f32; 256],
    blend: &ColorBlendState,
) {
    if surviving_mask == u64::MAX {
        // Split into two disjoint half-wave calls so `rt_wave_impl` always runs its scalar
        // per-pixel reference loop (`apply_rt_pixel_const`) rather than taking the same
        // full-wave SIMD fast path as `tile_fn`.
        wave_fn(
            att,
            0,
            0,
            0,
            0x0000_0000_FFFF_FFFF,
            soa,
            core::ptr::null(),
            blend,
            [0.0; 4],
            sys::VK_LOGIC_OP_COPY,
        );
        wave_fn(
            att,
            0,
            0,
            0,
            0xFFFF_FFFF_0000_0000,
            soa,
            core::ptr::null(),
            blend,
            [0.0; 4],
            sys::VK_LOGIC_OP_COPY,
        );
    } else {
        wave_fn(
            att,
            0,
            0,
            0,
            surviving_mask,
            soa,
            core::ptr::null(),
            blend,
            [0.0; 4],
            sys::VK_LOGIC_OP_COPY,
        );
    }
}

fuzz_target!(|input: DiffInput| {
    let surviving_mask = input.surviving_mask.to_u64();
    match input.case_sel % 4 {
        0 => {
            // Differential oracle 1: SIMD tile ROP vs scalar attachment wave ROP (including
            // unaligned attachment pointers, 12 blend modes, RGBA32F, and sNaN/qNaN/±Inf inputs).
            let fmt = ROP_FORMATS[(input.fmt_sel as usize) % ROP_FORMATS.len()];
            let blend = make_blend(input.blend_mode, input.write_mask);
            let Some(tile_fn) = resolve_rt_tile_fn(fmt, &blend, false) else {
                return;
            };
            let wave_fn = resolve_rt_wave_fn(fmt, &blend, false);
            let soa = build_soa(&input);
            let pad = if input.unaligned_pad { 1 } else { 0 };

            if fmt == sys::VK_FORMAT_R32G32B32A32_SFLOAT {
                let mut tile = TileF32([0.0f32; 256]);
                let mut raw_img = vec![0u8; 8 * 8 * 16 + 4];
                let img_ptr = unsafe { raw_img.as_mut_ptr().add(pad) };

                for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
                    let qx = qx as usize;
                    let qy = qy as usize;
                    for sub in 0..4usize {
                        let px = qx + (sub & 1);
                        let py = qy + (sub >> 1);
                        let w = input.dst_pixels[py * 8 + px];
                        let px_f = [
                            f32::from_bits(w),
                            f32::from_bits(w.rotate_left(8)),
                            f32::from_bits(w.rotate_left(16)),
                            f32::from_bits(w.rotate_left(24)),
                        ];
                        let tlane = q * 4 + sub;
                        tile.0[tlane * 4..tlane * 4 + 4].copy_from_slice(&px_f);
                        for ch in 0..4usize {
                            unsafe {
                                core::ptr::write_unaligned(
                                    img_ptr.add((py * 8 + px) * 16 + ch * 4) as *mut f32,
                                    px_f[ch],
                                );
                            }
                        }
                    }
                }

                let att = ActiveAttachment {
                    ptr: img_ptr,
                    row_stride: 8 * 16,
                    width: 8,
                    height: 8,
                    format: fmt,
                    bpp: 16,
                    samples: 1,
                    ..ActiveAttachment::default()
                };

                unsafe {
                    tile_fn(
                        tile.0.as_mut_ptr() as *mut u8,
                        0,
                        0,
                        8,
                        8,
                        true,
                        0,
                        surviving_mask,
                        &soa,
                        core::ptr::null(),
                        &blend,
                        [0.0; 4],
                        sys::VK_LOGIC_OP_COPY,
                    );
                    invoke_wave_scalar_ref(wave_fn, &att, surviving_mask, &soa, &blend);
                }

                for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
                    let qx = qx as usize;
                    let qy = qy as usize;
                    for sub in 0..4usize {
                        let px = qx + (sub & 1);
                        let py = qy + (sub >> 1);
                        let tlane = q * 4 + sub;
                        for ch in 0..4usize {
                            let ft = tile.0[tlane * 4 + ch];
                            let fw = unsafe {
                                core::ptr::read_unaligned(
                                    img_ptr.add((py * 8 + px) * 16 + ch * 4) as *const f32
                                )
                            };
                            let same = (ft.is_nan() && fw.is_nan()) || ft.to_bits() == fw.to_bits();
                            if !same {
                                if !blend.enable {
                                    assert!(
                                        same,
                                        "opaque RGBA32F SIMD tile vs wave mismatch at ({px},{py}) ch={ch}: tile={ft:?} ({:#010x}) wave={fw:?} ({:#010x})",
                                        ft.to_bits(),
                                        fw.to_bits()
                                    );
                                } else {
                                    let tol = 1e-5 * ft.abs().max(fw.abs()).max(1.0);
                                    assert!(
                                        ft.is_finite() && fw.is_finite() && (ft - fw).abs() <= tol,
                                        "blended RGBA32F SIMD tile vs wave mismatch at ({px},{py}) ch={ch}: tile={ft:?} wave={fw:?}"
                                    );
                                }
                            }
                        }
                    }
                }
            } else {
                // Prepare tile in quad-linear layout and matching linear 8x8 backing image
                // (optionally at an unaligned byte offset `ptr.add(1)`).
                let mut tile = TileU32([0u32; 64]);
                let mut raw_img = vec![0u8; 8 * 8 * 4 + 4];
                let img_ptr = unsafe { raw_img.as_mut_ptr().add(pad) };

                for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
                    let qx = qx as usize;
                    let qy = qy as usize;
                    for sub in 0..4usize {
                        let px = qx + (sub & 1);
                        let py = qy + (sub >> 1);
                        let w = input.dst_pixels[py * 8 + px];
                        tile.0[q * 4 + sub] = w;
                        unsafe {
                            core::ptr::write_unaligned(
                                img_ptr.add((py * 8 + px) * 4) as *mut u32,
                                w,
                            );
                        }
                    }
                }

                let att = ActiveAttachment {
                    ptr: img_ptr,
                    row_stride: 8 * 4,
                    width: 8,
                    height: 8,
                    format: fmt,
                    bpp: 4,
                    samples: 1,
                    ..ActiveAttachment::default()
                };

                unsafe {
                    tile_fn(
                        tile.0.as_mut_ptr() as *mut u8,
                        0,
                        0,
                        8,
                        8,
                        true,
                        0,
                        surviving_mask,
                        &soa,
                        core::ptr::null(),
                        &blend,
                        [0.0; 4],
                        sys::VK_LOGIC_OP_COPY,
                    );
                    invoke_wave_scalar_ref(wave_fn, &att, surviving_mask, &soa, &blend);
                }

                // Compare all 64 pixels between SIMD tile path and scalar wave attachment path.
                for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
                    let qx = qx as usize;
                    let qy = qy as usize;
                    for sub in 0..4usize {
                        let px = qx + (sub & 1);
                        let py = qy + (sub >> 1);
                        let got_tile = tile.0[q * 4 + sub];
                        let got_wave = unsafe {
                            core::ptr::read_unaligned(img_ptr.add((py * 8 + px) * 4) as *const u32)
                        };
                        if got_tile != got_wave {
                            // Allow 1-LSB FMA rounding difference only on blended conversions;
                            // opaque UNORM/sRGB/A2B10 must be bit-exact (including NaN -> 0.0).
                            if !blend.enable {
                                assert_eq!(
                                    got_tile, got_wave,
                                    "opaque SIMD tile vs wave mismatch at ({px},{py}) fmt={fmt:?} mask={:#x}",
                                    blend.write_mask
                                );
                            } else {
                                assert!(
                                    check_packed_lsb_within(fmt, got_tile, got_wave, 1),
                                    "blended SIMD tile vs wave >1 LSB mismatch at ({px},{py}) fmt={fmt:?} mode={}: tile={got_tile:#010x} wave={got_wave:#010x}",
                                    input.blend_mode % 12
                                );
                            }
                        }
                    }
                }
            }

            // Also smoke scalar pixel roundtrip with adversarial floats (never panics).
            let mut scratch = [0u8; 16];
            let rgba = [
                input.src_r[0].to_f32(),
                input.src_g[0].to_f32(),
                input.src_b[0].to_f32(),
                input.src_a[0].to_f32(),
            ];
            write_color_pixel_fast(scratch.as_mut_ptr(), fmt, rgba);
            let _ = read_color_pixel_fast(scratch.as_ptr(), fmt);
        }
        1 => {
            // Differential oracle 2: SIMD `is_noop_alpha_over_wave` vs exact scalar predicate
            // across arbitrary lane counts, single-lane overrides, & masks (never false-positive
            // on NaN/non-zero alpha).
            let soa = build_soa(&input);
            let fmt = if (input.fmt_sel & 1) == 0 {
                sys::VK_FORMAT_R8G8B8A8_UNORM
            } else {
                sys::VK_FORMAT_R16G16B16A16_SFLOAT
            };
            let mode_idx = match input.blend_mode % 4 {
                0 => 1, // MODE_ALPHA_OVER
                1 => 2, // MODE_PREMUL_OVER
                2 => 3, // MODE_ALPHA_OVER_SAME
                _ => 4, // MODE_ALPHA_OVER_RGB
            };
            let premul = mode_idx == 2;
            let blend = make_blend(mode_idx, 0xF);
            let got = is_noop_alpha_over_wave(fmt, &blend, false, surviving_mask, &soa, false);
            let clamped = fmt == sys::VK_FORMAT_R8G8B8A8_UNORM;
            let expected = if surviving_mask == 0 {
                false
            } else {
                let mut ok = true;
                for lane in 0..64usize {
                    if (surviving_mask & (1u64 << lane)) != 0 {
                        let r = soa[lane];
                        let g = soa[64 + lane];
                        let b = soa[128 + lane];
                        let a = soa[192 + lane];
                        let lane_noop = if clamped {
                            if premul {
                                r <= 0.0 && g <= 0.0 && b <= 0.0 && a <= 0.0
                            } else {
                                a <= 0.0
                            }
                        } else if premul {
                            r == 0.0 && g == 0.0 && b == 0.0 && a == 0.0
                        } else {
                            a == 0.0 && r.is_finite() && g.is_finite() && b.is_finite()
                        };
                        if !lane_noop {
                            ok = false;
                            break;
                        }
                    }
                }
                ok
            };
            assert_eq!(
                got, expected,
                "is_noop_alpha_over_wave mismatch (got={got}, expected={expected}) fmt={fmt:?} mode_idx={mode_idx} premul={premul} mask={surviving_mask:#018x}"
            );
        }
        2 => {
            // Differential oracle 3: Fast SIMD quad & wave samplers vs scalar quad sampler on
            // POT (4x4) and NPOT (3x5) RGBA8/BGRA8/SRGB textures with sparse `active_quad_mask`.
            DESC_TABLE.with(|cell| {
                let mut desc = cell.borrow_mut();
                let (tw, th) = if input.tex_npot { (3u32, 5u32) } else { (4u32, 4u32) };
                let n_texels = (tw * th) as usize;
                let mut tex_buf = [0u8; 4 * 4 * 4 + 4];
                let pad = if input.unaligned_pad { 1 } else { 0 };
                let ptr = unsafe { tex_buf.as_mut_ptr().add(pad) };
                for i in 0..n_texels {
                    unsafe {
                        core::ptr::write_unaligned(ptr.add(i * 4) as *mut u32, input.tex_pixels[i]);
                    }
                }
                let fmt = match (input.tex_bgra, input.tex_srgb) {
                    (false, false) => sys::VK_FORMAT_R8G8B8A8_UNORM,
                    (true, false) => sys::VK_FORMAT_B8G8R8A8_UNORM,
                    (false, true) => sys::VK_FORMAT_R8G8B8A8_SRGB,
                    (true, true) => sys::VK_FORMAT_B8G8R8A8_SRGB,
                };
                let mut img = DescriptorImageBinding::default();
                img.ptr = ptr;
                img.size = (n_texels * 4) as u64;
                img.width = tw;
                img.height = th;
                img.depth = 1;
                img.mip_count = 1;
                img.layer_count = 1;
                img.format = fmt;
                img.bpp = 4;
                img.mip0_stride = tw * 4;
                img.layer_stride = (n_texels * 4) as u64;
                img.fmt_codec_id = vrooom_tex::texture::resolve_fmt_codec_id(fmt, 0);
                desc.images[0][0] = img;

                // Valid address modes for `vrooom_sample_2d_single_mip_fast` (CLAMP_TO_BORDER is
                // routed to the wave border kernel or scalar fallback, tested separately below).
                const FAST_ADDR_MODES: [u8; 4] = [0, 1, 2, 4]; // REPEAT, MIRRORED, CLAMP_EDGE, MIRROR_CLAMP_EDGE
                let mut samp = DescriptorSamplerBinding::default();
                samp.mag_filter = if input.tex_linear { 1 } else { 0 };
                samp.min_filter = samp.mag_filter;
                samp.address_u =
                    FAST_ADDR_MODES[(input.tex_addr_u as usize) % FAST_ADDR_MODES.len()];
                samp.address_v =
                    FAST_ADDR_MODES[(input.tex_addr_v as usize) % FAST_ADDR_MODES.len()];
                desc.samplers[0][0] = samp;

                let u4 = [
                    input.tex_u[0].to_f32(),
                    input.tex_u[1].to_f32(),
                    input.tex_u[2].to_f32(),
                    input.tex_u[3].to_f32(),
                ];
                let v4 = [
                    input.tex_v[0].to_f32(),
                    input.tex_v[1].to_f32(),
                    input.tex_v[2].to_f32(),
                    input.tex_v[3].to_f32(),
                ];
                let zero4 = [0.0f32; 4];
                let mut out_fast = [0.0f32; 16];
                let mut out_scalar = [0.0f32; 16];

                unsafe {
                    match (input.tex_bgra, input.tex_srgb, input.tex_linear) {
                        (false, false, false) => {
                            vrooom_sample_2d_single_mip_fast::<false, false, false>(
                                &**desc,
                                0,
                                0,
                                u4.as_ptr(),
                                v4.as_ptr(),
                                zero4.as_ptr(),
                                0,
                                out_fast.as_mut_ptr(),
                            )
                        }
                        (false, false, true) => {
                            vrooom_sample_2d_single_mip_fast::<false, false, true>(
                                &**desc,
                                0,
                                0,
                                u4.as_ptr(),
                                v4.as_ptr(),
                                zero4.as_ptr(),
                                0,
                                out_fast.as_mut_ptr(),
                            )
                        }
                        (true, false, false) => {
                            vrooom_sample_2d_single_mip_fast::<true, false, false>(
                                &**desc,
                                0,
                                0,
                                u4.as_ptr(),
                                v4.as_ptr(),
                                zero4.as_ptr(),
                                0,
                                out_fast.as_mut_ptr(),
                            )
                        }
                        (true, false, true) => {
                            vrooom_sample_2d_single_mip_fast::<true, false, true>(
                                &**desc,
                                0,
                                0,
                                u4.as_ptr(),
                                v4.as_ptr(),
                                zero4.as_ptr(),
                                0,
                                out_fast.as_mut_ptr(),
                            )
                        }
                        (false, true, false) => {
                            vrooom_sample_2d_single_mip_fast::<false, true, false>(
                                &**desc,
                                0,
                                0,
                                u4.as_ptr(),
                                v4.as_ptr(),
                                zero4.as_ptr(),
                                0,
                                out_fast.as_mut_ptr(),
                            )
                        }
                        (false, true, true) => {
                            vrooom_sample_2d_single_mip_fast::<false, true, true>(
                                &**desc,
                                0,
                                0,
                                u4.as_ptr(),
                                v4.as_ptr(),
                                zero4.as_ptr(),
                                0,
                                out_fast.as_mut_ptr(),
                            )
                        }
                        (true, true, false) => {
                            vrooom_sample_2d_single_mip_fast::<true, true, false>(
                                &**desc,
                                0,
                                0,
                                u4.as_ptr(),
                                v4.as_ptr(),
                                zero4.as_ptr(),
                                0,
                                out_fast.as_mut_ptr(),
                            )
                        }
                        (true, true, true) => {
                            vrooom_sample_2d_single_mip_fast::<true, true, true>(
                                &**desc,
                                0,
                                0,
                                u4.as_ptr(),
                                v4.as_ptr(),
                                zero4.as_ptr(),
                                0,
                                out_fast.as_mut_ptr(),
                            )
                        }
                    }
                    // Pass SAMPLE_FLAG_CONST_OFFSET with (ox=0, oy=0) to bypass `fast_rgba8`
                    // and force the true scalar `sample_level_2d` reference path.
                    vrooom_sample_2d_quad(
                        &**desc,
                        0,
                        0,
                        u4.as_ptr(),
                        v4.as_ptr(),
                        zero4.as_ptr(),
                        SAMPLE_FLAG_CONST_OFFSET,
                        out_scalar.as_mut_ptr(),
                    );
                }

                // Finite UV coordinates must match within tolerance; non-finite UVs must never produce NaN.
                // For NPOT textures (`3x5`), SIMD uses fused `mul_add(u, w, -0.5)` while scalar uses
                // unfused `u * w - 0.5`; bound NPOT finite comparison to `|u|, |v| < 1e3` where
                // `|su_fma - su_unfused| <= 2^-10 << 2/255`.
                let max_finite_uv = if input.tex_npot { 1e3 } else { 1e6 };
                for lane in 0..4 {
                    let finite_uv = u4[lane].is_finite()
                        && v4[lane].is_finite()
                        && u4[lane].abs() < max_finite_uv
                        && v4[lane].abs() < max_finite_uv;
                    for ch in 0..4 {
                        let f = out_fast[ch * 4 + lane];
                        let s = out_scalar[ch * 4 + lane];
                        assert!(!f.is_nan(), "fast sampler produced NaN at lane {lane} ch {ch}");
                        assert!(!s.is_nan(), "scalar sampler produced NaN at lane {lane} ch {ch}");
                        if finite_uv {
                            let tol = if input.tex_linear {
                                2.0 / 255.0
                            } else if input.tex_srgb {
                                3.5e-4
                            } else {
                                1e-5
                            };
                            let diff = (f - s).abs();
                            assert!(
                                diff <= tol,
                                "SIMD vs scalar sampler mismatch diff={diff} (fast={f}, scalar={s}) lane={lane} ch={ch} dims={tw}x{th} u={} v={} linear={} bgra={} srgb={} addr=({},{})",
                                u4[lane], v4[lane], input.tex_linear, input.tex_bgra, input.tex_srgb, samp.address_u, samp.address_v
                            );
                        }
                    }
                }

                // Also test the 64-lane SIMD wave sampler across ALL 5 address modes (including
                // CLAMP_TO_BORDER + standard border colors), POT/NPOT dimensions, and sparse
                // `active_quad_mask` over 4 quads (16 lanes) against the scalar quad oracle.
                let mut wave_samp = samp;
                wave_samp.address_u = input.tex_addr_u % 5;
                wave_samp.address_v = input.tex_addr_v % 5;
                const FLOAT_BORDERS: [u32; 3] = [0, 2, 4]; // FLOAT_{TRANSPARENT_BLACK,OPAQUE_BLACK,OPAQUE_WHITE}
                wave_samp.border_color =
                    FLOAT_BORDERS[(input.fmt_sel as usize) % FLOAT_BORDERS.len()];
                desc.samplers[0][0] = wave_samp;
                let addr_mode = if wave_samp.address_u == 3 || wave_samp.address_v == 3 {
                    3u8 // ADDR_CLAMP_BORDER
                } else if wave_samp.address_u == 0 && wave_samp.address_v == 0 {
                    0u8 // ADDR_REPEAT
                } else if wave_samp.address_u == 2 && wave_samp.address_v == 2 {
                    1u8 // ADDR_CLAMP
                } else {
                    2u8 // ADDR_GENERAL
                };
                let wave_fn = select_wave_2d_single(
                    input.tex_bgra,
                    input.tex_srgb,
                    input.tex_linear,
                    addr_mode,
                );
                let qmask = (input.tex_wave_quad_mask & 0xF) as u16;
                const SENTINEL: f32 = f32::from_bits(0x3F12_3456);
                let mut req = TexWaveRequest {
                    img: &desc.images[0][0],
                    samp: &desc.samplers[0][0],
                    lane_count: 16,
                    flags: 0,
                    lod_offset: 0.0,
                    active_quad_mask: qmask,
                    _pad0: 0,
                    _pad: [0; 8],
                    data: [[SENTINEL; 64]; 4],
                };
                for q in 0..4usize {
                    for l in 0..4usize {
                        req.data[0][q * 4 + l] = u4[l];
                        req.data[1][q * 4 + l] = v4[l];
                    }
                }
                let mut out_scalar_wave = [0.0f32; 16];
                unsafe {
                    wave_fn(&mut req);
                    vrooom_sample_2d_quad(
                        &**desc,
                        0,
                        0,
                        u4.as_ptr(),
                        v4.as_ptr(),
                        zero4.as_ptr(),
                        SAMPLE_FLAG_CONST_OFFSET,
                        out_scalar_wave.as_mut_ptr(),
                    );
                }
                let first_active_q = if qmask != 0 {
                    Some(qmask.trailing_zeros() as usize)
                } else {
                    None
                };
                for q in 0..4usize {
                    let active = (qmask & (1u16 << q)) != 0;
                    for lane in 0..4usize {
                        if !active {
                            assert_eq!(
                                req.data[0][q * 4 + lane].to_bits(),
                                u4[lane].to_bits(),
                                "inactive wave quad {q} lane {lane} ch 0 overwritten"
                            );
                            assert_eq!(
                                req.data[1][q * 4 + lane].to_bits(),
                                v4[lane].to_bits(),
                                "inactive wave quad {q} lane {lane} ch 1 overwritten"
                            );
                            assert_eq!(
                                req.data[2][q * 4 + lane].to_bits(),
                                SENTINEL.to_bits(),
                                "inactive wave quad {q} lane {lane} ch 2 overwritten"
                            );
                            assert_eq!(
                                req.data[3][q * 4 + lane].to_bits(),
                                SENTINEL.to_bits(),
                                "inactive wave quad {q} lane {lane} ch 3 overwritten"
                            );
                            continue;
                        }
                        let finite_uv = u4[lane].is_finite()
                            && v4[lane].is_finite()
                            && u4[lane].abs() < max_finite_uv
                            && v4[lane].abs() < max_finite_uv;
                        for ch in 0..4usize {
                            let wv = req.data[ch][q * 4 + lane];
                            let s = out_scalar_wave[ch * 4 + lane];
                            assert!(
                                !wv.is_nan(),
                                "wave sampler produced NaN at quad {q} lane {lane} ch {ch}"
                            );
                            assert!(
                                !s.is_nan(),
                                "scalar border sampler produced NaN at lane {lane} ch {ch}"
                            );
                            if let Some(fq) = first_active_q {
                                assert_eq!(
                                    wv.to_bits(),
                                    req.data[ch][fq * 4 + lane].to_bits(),
                                    "wave active quad {q} vs quad {fq} mismatch (qmask={qmask:#x})"
                                );
                            }
                            if finite_uv {
                                let tol = if input.tex_linear {
                                    2.0 / 255.0
                                } else if input.tex_srgb {
                                    3.5e-4
                                } else {
                                    1e-5
                                };
                                let diff = (wv - s).abs();
                                assert!(
                                    diff <= tol,
                                    "wave SIMD vs scalar sampler mismatch diff={diff} (wave={wv}, scalar={s}) quad={q} lane={lane} ch={ch} dims={tw}x{th} qmask={qmask:#x} u={} v={} linear={} bgra={} srgb={} addr=({},{}) border={}",
                                    u4[lane], v4[lane], input.tex_linear, input.tex_bgra, input.tex_srgb, wave_samp.address_u, wave_samp.address_v, wave_samp.border_color
                                );
                            }
                        }
                    }
                }

                // Also verify non-identity view swizzles (`VkComponentMapping`) against identity
                // sampling + manual swizzle application so swizzled color views never diverge.
                let swz = [
                    input.tex_swizzle[0] % 7,
                    input.tex_swizzle[1] % 7,
                    input.tex_swizzle[2] % 7,
                    input.tex_swizzle[3] % 7,
                ];
                desc.images[0][0].swizzle = swz;
                let mut out_swz = [0.0f32; 16];
                vrooom_sample_2d_quad(
                    &**desc,
                    0,
                    0,
                    u4.as_ptr(),
                    v4.as_ptr(),
                    zero4.as_ptr(),
                    0,
                    out_swz.as_mut_ptr(),
                );
                desc.images[0][0].swizzle = [0; 4];
                for lane in 0..4usize {
                    let base_rgba = [
                        out_scalar_wave[lane],
                        out_scalar_wave[4 + lane],
                        out_scalar_wave[8 + lane],
                        out_scalar_wave[12 + lane],
                    ];
                    let finite_uv = u4[lane].is_finite()
                        && v4[lane].is_finite()
                        && u4[lane].abs() < max_finite_uv
                        && v4[lane].abs() < max_finite_uv;
                    for ch in 0..4usize {
                        let got = out_swz[ch * 4 + lane];
                        assert!(
                            !got.is_nan(),
                            "swizzled sampler produced NaN lane={lane} ch={ch} swz={swz:?}"
                        );
                        if finite_uv {
                            let exp = match swz[ch] {
                                0 => base_rgba[ch],
                                1 => 0.0,
                                2 => 1.0,
                                3 => base_rgba[0],
                                4 => base_rgba[1],
                                5 => base_rgba[2],
                                _ => base_rgba[3],
                            };
                            let tol = if input.tex_linear {
                                2.0 / 255.0
                            } else if input.tex_srgb {
                                3.5e-4
                            } else {
                                1e-5
                            };
                            assert!(
                                (got - exp).abs() <= tol,
                                "swizzled sampler mismatch lane={lane} ch={ch} swz={swz:?}: got={got} exp={exp}"
                            );
                        }
                    }
                }
            });
        }
        _ => {
            // Differential oracle 4: SIMD `blit_scaled_{linear,nearest}_row_unorm8` vs scalar
            // across arbitrary row lengths, unaligned offsets, negative/positive scales, and swap_rb.
            let sw = ((input.fmt_sel as usize) % 16) + 1;
            let count = ((input.write_mask as usize) % 35) + 1;
            let pad_s = usize::from(input.unaligned_pad);
            let pad_d = usize::from((input.blend_mode & 1) != 0);
            let mut r0_buf = vec![0u8; sw * 4 + 4];
            let mut r1_buf = vec![0u8; sw * 4 + 4];
            let mut dst_lin = vec![0xA5u8; count * 4 + 4];
            let mut dst_near = vec![0x5Au8; count * 4 + 4];
            for i in 0..sw {
                let p0 = input.tex_pixels[i % 16].to_ne_bytes();
                let p1 = input.dst_pixels[i % 64].to_ne_bytes();
                r0_buf[pad_s + i * 4..pad_s + i * 4 + 4].copy_from_slice(&p0);
                r1_buf[pad_s + i * 4..pad_s + i * 4 + 4].copy_from_slice(&p1);
            }
            let flip = (input.blit_scale_sel & 1) != 0;
            let inv_dx = if flip {
                -(sw as f32) / (count as f32)
            } else {
                (sw as f32) / (count as f32)
            };
            let sx0 = if flip { sw as f32 } else { 0.0 };
            let fy = (input.blit_fy as u32) + u32::from(input.blit_fy == 255);
            unsafe {
                vrooom_rop::blit::blit_scaled_linear_row_unorm8(
                    r0_buf.as_ptr().add(pad_s),
                    r1_buf.as_ptr().add(pad_s),
                    sw,
                    dst_lin.as_mut_ptr().add(pad_d),
                    0,
                    count,
                    0.0,
                    sx0,
                    inv_dx,
                    fy,
                    input.blit_swap_rb,
                );
                vrooom_rop::blit::blit_scaled_nearest_row_unorm8(
                    r0_buf.as_ptr().add(pad_s),
                    sw,
                    dst_near.as_mut_ptr().add(pad_d),
                    0,
                    count,
                    0.0,
                    sx0,
                    inv_dx,
                    input.blit_swap_rb,
                );
            }
            let max_sx = (sw - 1) as i32;
            let ify = 256 - fy;
            for x in 0..count {
                let u = sx0 + (x as f32 + 0.5) * inv_dx - 0.5;
                let x0_i = (u as i32).saturating_sub(i32::from(u < (u as i32) as f32));
                let fx = ((u - x0_i as f32).clamp(0.0, 1.0) * 256.0 + 0.5) as u32;
                let ifx = 256 - fx;
                let ix0 = (x0_i.clamp(0, max_sx) as usize) * 4;
                let ix1 = (x0_i.saturating_add(1).clamp(0, max_sx) as usize) * 4;
                let p00 =
                    u32::from_ne_bytes(r0_buf[pad_s + ix0..pad_s + ix0 + 4].try_into().unwrap());
                let p10 =
                    u32::from_ne_bytes(r0_buf[pad_s + ix1..pad_s + ix1 + 4].try_into().unwrap());
                let p01 =
                    u32::from_ne_bytes(r1_buf[pad_s + ix0..pad_s + ix0 + 4].try_into().unwrap());
                let p11 =
                    u32::from_ne_bytes(r1_buf[pad_s + ix1..pad_s + ix1 + 4].try_into().unwrap());
                let w00 = ifx * ify;
                let w10 = fx * ify;
                let w01 = ifx * fy;
                let w11 = fx * fy;
                let r = ((p00 & 0xFF) * w00
                    + (p10 & 0xFF) * w10
                    + (p01 & 0xFF) * w01
                    + (p11 & 0xFF) * w11
                    + 0x8000)
                    >> 16;
                let g = (((p00 >> 8) & 0xFF) * w00
                    + ((p10 >> 8) & 0xFF) * w10
                    + ((p01 >> 8) & 0xFF) * w01
                    + ((p11 >> 8) & 0xFF) * w11
                    + 0x8000)
                    >> 16;
                let b = (((p00 >> 16) & 0xFF) * w00
                    + ((p10 >> 16) & 0xFF) * w10
                    + ((p01 >> 16) & 0xFF) * w01
                    + ((p11 >> 16) & 0xFF) * w11
                    + 0x8000)
                    >> 16;
                let a = ((p00 >> 24) * w00
                    + (p10 >> 24) * w10
                    + (p01 >> 24) * w01
                    + (p11 >> 24) * w11
                    + 0x8000)
                    >> 16;
                let exp_lin = if input.blit_swap_rb {
                    b | (g << 8) | (r << 16) | (a << 24)
                } else {
                    r | (g << 8) | (b << 16) | (a << 24)
                };
                let got_lin = u32::from_ne_bytes(
                    dst_lin[pad_d + x * 4..pad_d + x * 4 + 4]
                        .try_into()
                        .unwrap(),
                );
                assert_eq!(got_lin, exp_lin, "scaled linear blit mismatch at x={x}");

                let sx_f = sx0 + (x as f32 + 0.5) * inv_dx;
                let sx_i = (sx_f as i32).saturating_sub(i32::from(sx_f < (sx_f as i32) as f32));
                let sx = (sx_i.clamp(0, max_sx) as usize) * 4;
                let mut exp_near =
                    u32::from_ne_bytes(r0_buf[pad_s + sx..pad_s + sx + 4].try_into().unwrap());
                if input.blit_swap_rb {
                    exp_near = (exp_near & 0xFF00_FF00)
                        | ((exp_near & 0x00FF_0000) >> 16)
                        | ((exp_near & 0x0000_00FF) << 16);
                }
                let got_near = u32::from_ne_bytes(
                    dst_near[pad_d + x * 4..pad_d + x * 4 + 4]
                        .try_into()
                        .unwrap(),
                );
                assert_eq!(got_near, exp_near, "scaled nearest blit mismatch at x={x}");
            }
        }
    }
});
