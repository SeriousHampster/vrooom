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

//! Single-source portable `fearless_simd` wave-batched (64-lane) and quad (4-lane) texture
//! sampling engine covering:
//! - 2D single-mip & mipmapped (nearest / bilinear / trilinear) for RGBA8/BGRA8 (UNORM & sRGB),
//!   A2B10G10R10, R8/A8, R8G8, R5G6B5, B10G11R11, R32/RG32/RGBA32F, and R16/RG16/RGBA16F.
//! - Uniform-face interior cubemap sampling (with seamless edge fallback).
//! - 64 KiB `SharedCachePool` tile-cached read-only RGBA8/BGRA8 (UNORM & sRGB) wave sampling.
//! - Direct `#[target_feature]` `WaveSampleFn` / `SpecializedSampleFn` selection across
//!   AVX2+FMA (8-wide), SSE2 (4-wide), NEON (4-wide), and portable fallback.
//!
//! ## Sections
//! - Portable SIMD Primitives: `srgb_ch*`, `bilerp_*`, `wrap_vec*`, `resolve_border_axis`, `gather_bilinear_u32`.
//! - `WaveTexelFormat` Trait & Impls: Unpack/nearest/bilinear/quad4 kernels for all 14 fast formats.
//! - 2D & Mipmapped Wave Loops: `sample_level_vec`, `run_single_level_wave`, `run_mipmapped_wave`, `resolve_nearest_mip_fast_simd`, `sample_generic_fmt_wave_impl`.
//! - Cubemap Wave Sampling: `project_cube_wave_uniform_face`, `sample_cube_wave_impl`.
//! - Tile-Cached RO Wave Sampler: `sample_wave_cached_rgba8_inner` / `_impl`.
//! - 4-Lane Quad RGBA8 SoA Sampler & `#[target_feature]` Selectors: `sample_quad_rgba8_soa_*`, `select_wave_*`.

use fearless_simd::{f32x4, i32x4, prelude::*, u32x4};
use vrooom_vk::f16_to_f32_bits;

use crate::abi::{
    DescriptorImageBinding, DescriptorSamplerBinding, DescriptorTable, SpecializedSampleFn,
    TexWaveRequest, WaveSampleFn, MAX_MIP_LEVELS,
};
use crate::shared_cache::{SharedCachePool, TexTilePin};

use super::formats::{
    cube_wave_all_interior, decode_ufloat_10, decode_ufloat_11, mip_dim, robust_oob_texel,
    wrap_fast_2d,
};
use super::quad_fast::{
    fetch_u32_rolling_tile, fill_wave_default, resolve_nearest_mip_fast, resolve_wave_lod_for_req,
    sample_wave_fallback_nonuniform, wave_border_u32_standard, wave_level_info, NearestMipFast,
    WaveLodPlan,
};
use super::scalar_ops::lookup_img_samp;
use super::{
    SAMPLE_FLAG_BIAS, SAMPLE_FLAG_EXPLICIT_LOD, VK_FILTER_LINEAR,
    VK_FORMAT_B10G11R11_UFLOAT_PACK32, VK_FORMAT_D32_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
    VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R16_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT,
    VK_FORMAT_R32G32_SFLOAT, VK_FORMAT_R32_SFLOAT, VK_FORMAT_R5G6B5_UNORM_PACK16,
    VK_FORMAT_R8G8_UNORM, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
    VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT,
    VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_REPEAT,
    VK_SAMPLER_MIPMAP_MODE_LINEAR,
};

pub(super) const ADDR_REPEAT: u8 = 0;
pub(super) const ADDR_CLAMP: u8 = 1;
pub(super) const ADDR_GENERAL: u8 = 2;
pub(super) const ADDR_CLAMP_BORDER: u8 = 3;

// ============================================================================
// Portable SIMD Primitives (Wrapping, Border, sRGB Poly, Chunk I/O, Pair Gather)
// ============================================================================

#[inline(always)]
fn srgb_ch_simd<S: Simd, const SHIFT: u32>(simd: S, pv: S::u32s) -> S::f32s {
    let ff = S::u32s::splat(simd, 0xFF);
    let byte_u = if SHIFT == 0 {
        pv & ff
    } else {
        (pv >> SHIFT) & ff
    };
    let byte_i = byte_u.bitcast::<S::i32s>();
    let x = S::f32s::float_from(byte_i);
    let lin = x * (1.0f32 / (12.92 * 255.0));
    let p = x.mul_add(
        S::f32s::splat(simd, -2.4067133702621035e-11),
        S::f32s::splat(simd, 3.012223359633026e-8),
    );
    let p = x.mul_add(p, S::f32s::splat(simd, 8.851636266626883e-6));
    let p = x.mul_add(p, S::f32s::splat(simd, 1.001241835183464e-4));
    let p = x.mul_add(p, S::f32s::splat(simd, 1.1845231056213379e-3));
    byte_i.simd_gt(S::i32s::splat(simd, 10)).select(p, lin)
}

#[inline(always)]
fn srgb_ch4<S: Simd, const SHIFT: u32>(simd: S, pv: u32x4<S>) -> f32x4<S> {
    let ff = u32x4::splat(simd, 0xFF);
    let byte_u = if SHIFT == 0 {
        pv & ff
    } else {
        (pv >> SHIFT) & ff
    };
    let byte_i = byte_u.bitcast::<i32x4<S>>();
    let x = f32x4::float_from(byte_i);
    let lin = x * (1.0f32 / (12.92 * 255.0));
    let p = x.mul_add(
        f32x4::splat(simd, -2.4067133702621035e-11),
        f32x4::splat(simd, 3.012223359633026e-8),
    );
    let p = x.mul_add(p, f32x4::splat(simd, 8.851636266626883e-6));
    let p = x.mul_add(p, f32x4::splat(simd, 1.001241835183464e-4));
    let p = x.mul_add(p, f32x4::splat(simd, 1.1845231056213379e-3));
    byte_i.simd_gt(i32x4::splat(simd, 10)).select(p, lin)
}

#[inline(always)]
fn bilerp_f32<S: Simd>(
    c00: S::f32s,
    c10: S::f32s,
    c01: S::f32s,
    c11: S::f32s,
    fx: S::f32s,
    fy: S::f32s,
) -> S::f32s {
    let top = (c10 - c00).mul_add(fx, c00);
    let bot = (c11 - c01).mul_add(fx, c01);
    (bot - top).mul_add(fy, top)
}

#[inline(always)]
fn bilerp_rgba<S: Simd>(
    c00: [S::f32s; 4],
    c10: [S::f32s; 4],
    c01: [S::f32s; 4],
    c11: [S::f32s; 4],
    fx: S::f32s,
    fy: S::f32s,
) -> [S::f32s; 4] {
    [
        bilerp_f32::<S>(c00[0], c10[0], c01[0], c11[0], fx, fy),
        bilerp_f32::<S>(c00[1], c10[1], c01[1], c11[1], fx, fy),
        bilerp_f32::<S>(c00[2], c10[2], c01[2], c11[2], fx, fy),
        bilerp_f32::<S>(c00[3], c10[3], c01[3], c11[3], fx, fy),
    ]
}

#[inline(always)]
fn floor_to_i32_sat<S: Simd>(simd: S, fl: S::f32s) -> S::i32s {
    // Map NaN -> 0.0 (matching `fast_floor_i32` / `fcvt_to_sint_sat`) and clamp floored
    // coords strictly inside `[i32::MIN + 128, i32::MAX - 255]` so `truncate_from` never
    // yields x86 `0x8000_0000` on `+Inf`/large values and subsequent `x0 + 1` never wraps.
    // `fl_n` is guaranteed non-NaN, so plain `.min/.max` emits single `vminps`/`vmaxps` ops.
    let zero = S::f32s::splat(simd, 0.0);
    let fl_n = fl.simd_eq(fl).select(fl, zero);
    let lo = S::f32s::splat(simd, -2_147_483_520.0);
    let hi = S::f32s::splat(simd, 2_147_483_392.0);
    S::i32s::truncate_from(fl_n.min(hi).max(lo))
}

#[inline(always)]
fn floor_to_i32x4_sat<S: Simd>(simd: S, fl: f32x4<S>) -> i32x4<S> {
    let zero = f32x4::splat(simd, 0.0);
    let fl_n = fl.simd_eq(fl).select(fl, zero);
    let lo = f32x4::splat(simd, -2_147_483_520.0);
    let hi = f32x4::splat(simd, 2_147_483_392.0);
    i32x4::truncate_from(fl_n.min(hi).max(lo))
}

#[inline(always)]
fn bilinear_frac_simd<S: Simd>(simd: S, s: S::f32s, fl: S::f32s) -> S::f32s {
    let f = s - fl;
    f.simd_eq(f).select(f, S::f32s::splat(simd, 0.0))
}

#[inline(always)]
fn bilinear_frac_x4<S: Simd>(simd: S, s: f32x4<S>, fl: f32x4<S>) -> f32x4<S> {
    let f = s - fl;
    f.simd_eq(f).select(f, f32x4::splat(simd, 0.0))
}

/// Fold a mirrored address in either a native-width wave or a four-lane quad.
#[inline(always)]
fn wrap_mirror<S: Simd, V: SimdInt<S, Element = i32>>(
    c: V,
    size: i32,
    mode: u8,
    max_i: V,
) -> Option<V> {
    if mode == VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT && size > 0 && (size & (size - 1)) == 0 {
        // Form 2*size - 1 without overflowing, then fold the second half of the period.
        let mask = V::splat(c.token(), ((size - 1) << 1) | 1);
        let r = c & mask;
        return Some(r.min(mask - r));
    }
    if mode == VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE && size > 0 {
        // Negative coordinates map to !c = -(c + 1), including i32::MIN, so bit 31 is always 0.
        let mirrored = c ^ (c >> 31);
        return Some(mirrored.min(max_i));
    }
    None
}

#[cold]
#[inline(never)]
fn wrap_vec_slow<S: Simd>(simd: S, c: S::i32s, size: i32, mode: u8) -> S::i32s {
    simd.vectorize(
        #[inline(always)]
        move || {
            let pow2 = (size & (size - 1)) == 0;
            let w = S::i32s::LEN;
            let mut raw = [0i32; 16];
            let mut out = [0i32; 16];
            c.store_slice(&mut raw[..w]);
            for l in 0..w {
                out[l] = wrap_fast_2d(raw[l], size, pow2, mode);
            }
            S::i32s::from_slice(simd, &out[..w])
        },
    )
}

#[inline(always)]
fn wrap_vec<S: Simd, const ADDR: u8, const POW2: bool>(
    simd: S,
    c: S::i32s,
    size: i32,
    mode: u8,
    zero_i: S::i32s,
    max_i: S::i32s,
) -> S::i32s {
    if ADDR == ADDR_REPEAT && POW2 {
        return c & max_i;
    }
    if ADDR == ADDR_CLAMP {
        return c.max(zero_i).min(max_i);
    }
    if mode == VK_SAMPLER_ADDRESS_MODE_REPEAT && (size & (size - 1)) == 0 {
        return c & max_i;
    }
    if mode == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE {
        return c.max(zero_i).min(max_i);
    }
    if let Some(wrapped) = wrap_mirror::<S, _>(c, size, mode, max_i) {
        return wrapped;
    }
    let in_range = c.simd_ge(zero_i) & c.simd_le(max_i);
    if in_range.all_true() {
        return c;
    }
    wrap_vec_slow::<S>(simd, c, size, mode)
}

#[inline(always)]
fn resolve_border_axis<S: Simd>(
    simd: S,
    raw: S::i32s,
    size: i32,
    mode: u8,
    zero_i: S::i32s,
    max_i: S::i32s,
) -> (S::i32s, S::mask32s) {
    if mode == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER {
        let oob = raw.simd_lt(zero_i) | raw.simd_gt(max_i);
        let safe = raw.max(zero_i).min(max_i);
        (safe, oob)
    } else {
        (
            wrap_vec::<S, ADDR_GENERAL, false>(simd, raw, size, mode, zero_i, max_i),
            S::mask32s::splat(simd, false),
        )
    }
}

#[inline(always)]
unsafe fn load_uv_chunk<S: Simd>(
    simd: S,
    u_ptr: *const f32,
    v_ptr: *const f32,
    base: usize,
    bits: u16,
    full: u16,
) -> (S::f32s, S::f32s) {
    let w = S::f32s::LEN;
    if bits == full {
        return (
            S::f32s::from_slice(simd, core::slice::from_raw_parts(u_ptr.add(base), w)),
            S::f32s::from_slice(simd, core::slice::from_raw_parts(v_ptr.add(base), w)),
        );
    }
    let qpv = w >> 2;
    let first_q = bits.trailing_zeros() as usize;
    let mut ubuf = [0.0f32; 16];
    let mut vbuf = [0.0f32; 16];
    for k in 0..qpv {
        let src_q = if (bits & (1u16 << k)) != 0 {
            k
        } else {
            first_q
        };
        let src = base + src_q * 4;
        let dst = k * 4;
        core::ptr::copy_nonoverlapping(u_ptr.add(src), ubuf.as_mut_ptr().add(dst), 4);
        core::ptr::copy_nonoverlapping(v_ptr.add(src), vbuf.as_mut_ptr().add(dst), 4);
    }
    (
        S::f32s::from_slice(simd, &ubuf[..w]),
        S::f32s::from_slice(simd, &vbuf[..w]),
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn store_rgba_chunk<S: Simd>(
    out_r: *mut f32,
    out_g: *mut f32,
    out_b: *mut f32,
    out_a: *mut f32,
    base: usize,
    bits: u16,
    full: u16,
    rgba: [S::f32s; 4],
) {
    let w = S::f32s::LEN;
    if bits == full {
        rgba[0].store_slice(core::slice::from_raw_parts_mut(out_r.add(base), w));
        rgba[1].store_slice(core::slice::from_raw_parts_mut(out_g.add(base), w));
        rgba[2].store_slice(core::slice::from_raw_parts_mut(out_b.add(base), w));
        rgba[3].store_slice(core::slice::from_raw_parts_mut(out_a.add(base), w));
        return;
    }
    let qpv = w >> 2;
    let mut rb = [0.0f32; 16];
    let mut gb = [0.0f32; 16];
    let mut bb = [0.0f32; 16];
    let mut ab = [0.0f32; 16];
    rgba[0].store_slice(&mut rb[..w]);
    rgba[1].store_slice(&mut gb[..w]);
    rgba[2].store_slice(&mut bb[..w]);
    rgba[3].store_slice(&mut ab[..w]);
    for k in 0..qpv {
        if (bits & (1u16 << k)) != 0 {
            let src = k * 4;
            let dst = base + src;
            core::ptr::copy_nonoverlapping(rb.as_ptr().add(src), out_r.add(dst), 4);
            core::ptr::copy_nonoverlapping(gb.as_ptr().add(src), out_g.add(dst), 4);
            core::ptr::copy_nonoverlapping(bb.as_ptr().add(src), out_b.add(dst), 4);
            core::ptr::copy_nonoverlapping(ab.as_ptr().add(src), out_a.add(dst), 4);
        }
    }
}

/// Cold scalar fallback for non-adjacent wrap-seam or >2 GiB 4B/texel bilinear gathers.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn gather_bilinear_u32_slow<S: Simd>(
    simd: S,
    base_ptr: *const u8,
    stride: usize,
    x0_v: S::i32s,
    x1_v: S::i32s,
    y0_v: S::i32s,
    y1_v: S::i32s,
) -> (S::u32s, S::u32s, S::u32s, S::u32s) {
    simd.vectorize(
        #[inline(always)]
        move || {
            let w = S::i32s::LEN;
            let mut x0 = [0i32; 16];
            let mut x1 = [0i32; 16];
            let mut y0 = [0i32; 16];
            let mut y1 = [0i32; 16];
            x0_v.store_slice(&mut x0[..w]);
            x1_v.store_slice(&mut x1[..w]);
            y0_v.store_slice(&mut y0[..w]);
            y1_v.store_slice(&mut y1[..w]);
            let mut p00 = [0u32; 16];
            let mut p10 = [0u32; 16];
            let mut p01 = [0u32; 16];
            let mut p11 = [0u32; 16];
            for l in 0..w {
                let r0 = base_ptr.add((y0[l] as usize) * stride);
                let r1 = base_ptr.add((y1[l] as usize) * stride);
                let xo0 = (x0[l] as usize) * 4;
                let xo1 = (x1[l] as usize) * 4;
                p00[l] = core::ptr::read_unaligned(r0.add(xo0) as *const u32);
                p10[l] = core::ptr::read_unaligned(r0.add(xo1) as *const u32);
                p01[l] = core::ptr::read_unaligned(r1.add(xo0) as *const u32);
                p11[l] = core::ptr::read_unaligned(r1.add(xo1) as *const u32);
            }
            (
                S::u32s::from_slice(simd, &p00[..w]),
                S::u32s::from_slice(simd, &p10[..w]),
                S::u32s::from_slice(simd, &p01[..w]),
                S::u32s::from_slice(simd, &p11[..w]),
            )
        },
    )
}

/// Fast 4B/texel bilinear gather with 64-bit adjacent pair load optimization (`x0 + 1 == x1`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn gather_bilinear_u32<S: Simd>(
    simd: S,
    base_ptr: *const u8,
    mw: i32,
    mh: i32,
    stride: usize,
    x0_v: S::i32s,
    x1_v: S::i32s,
    y0_v: S::i32s,
    y1_v: S::i32s,
) -> (S::u32s, S::u32s, S::u32s, S::u32s) {
    let w = S::i32s::LEN;
    let fits_i32 = (mh as u64)
        .saturating_mul(stride as u64)
        .saturating_add((mw as u64).saturating_mul(4))
        <= i32::MAX as u64;
    let adj = (x0_v + S::i32s::splat(simd, 1)).simd_eq(x1_v).all_true();
    if adj && fits_i32 {
        let is_pow2_stride = stride.is_power_of_two();
        let stride_sh = stride.trailing_zeros();
        let stride_v = S::i32s::splat(simd, stride as i32);
        let xo_v = x0_v << 2;
        if w == 8 {
            // Gather and deinterleave row 0 BEFORE row 1 to keep peak live XMM/YMM registers
            // well below 16 (zero spills of `max_w_i`/`max_h_i` or loaded texel pairs).
            let mut off0 = [0i32; 8];
            let off0_v = if is_pow2_stride {
                (y0_v << stride_sh) + xo_v
            } else {
                y0_v * stride_v + xo_v
            };
            off0_v.store_slice(&mut off0);
            let a0 = [
                core::ptr::read_unaligned(base_ptr.add(off0[0] as usize) as *const u64),
                core::ptr::read_unaligned(base_ptr.add(off0[1] as usize) as *const u64),
                core::ptr::read_unaligned(base_ptr.add(off0[2] as usize) as *const u64),
                core::ptr::read_unaligned(base_ptr.add(off0[3] as usize) as *const u64),
            ];
            let q0_lo = S::u64s::from_slice(simd, &a0).bitcast::<S::u32s>();
            let a1 = [
                core::ptr::read_unaligned(base_ptr.add(off0[4] as usize) as *const u64),
                core::ptr::read_unaligned(base_ptr.add(off0[5] as usize) as *const u64),
                core::ptr::read_unaligned(base_ptr.add(off0[6] as usize) as *const u64),
                core::ptr::read_unaligned(base_ptr.add(off0[7] as usize) as *const u64),
            ];
            let q0_hi = S::u64s::from_slice(simd, &a1).bitcast::<S::u32s>();
            let (p00, p10) = q0_lo.deinterleave(q0_hi);

            let mut off1 = [0i32; 8];
            let off1_v = if is_pow2_stride {
                (y1_v << stride_sh) + xo_v
            } else {
                y1_v * stride_v + xo_v
            };
            off1_v.store_slice(&mut off1);
            let b0 = [
                core::ptr::read_unaligned(base_ptr.add(off1[0] as usize) as *const u64),
                core::ptr::read_unaligned(base_ptr.add(off1[1] as usize) as *const u64),
                core::ptr::read_unaligned(base_ptr.add(off1[2] as usize) as *const u64),
                core::ptr::read_unaligned(base_ptr.add(off1[3] as usize) as *const u64),
            ];
            let q1_lo = S::u64s::from_slice(simd, &b0).bitcast::<S::u32s>();
            let b1 = [
                core::ptr::read_unaligned(base_ptr.add(off1[4] as usize) as *const u64),
                core::ptr::read_unaligned(base_ptr.add(off1[5] as usize) as *const u64),
                core::ptr::read_unaligned(base_ptr.add(off1[6] as usize) as *const u64),
                core::ptr::read_unaligned(base_ptr.add(off1[7] as usize) as *const u64),
            ];
            let q1_hi = S::u64s::from_slice(simd, &b1).bitcast::<S::u32s>();
            let (p01, p11) = q1_lo.deinterleave(q1_hi);
            return (p00, p10, p01, p11);
        }
        if w == 4 {
            let mut off0 = [0i32; 4];
            let off0_v = if is_pow2_stride {
                (y0_v << stride_sh) + xo_v
            } else {
                y0_v * stride_v + xo_v
            };
            off0_v.store_slice(&mut off0);
            let a0 = [
                core::ptr::read_unaligned(base_ptr.add(off0[0] as usize) as *const u64),
                core::ptr::read_unaligned(base_ptr.add(off0[1] as usize) as *const u64),
            ];
            let q0_lo = S::u64s::from_slice(simd, &a0).bitcast::<S::u32s>();
            let a1 = [
                core::ptr::read_unaligned(base_ptr.add(off0[2] as usize) as *const u64),
                core::ptr::read_unaligned(base_ptr.add(off0[3] as usize) as *const u64),
            ];
            let q0_hi = S::u64s::from_slice(simd, &a1).bitcast::<S::u32s>();
            let (p00, p10) = q0_lo.deinterleave(q0_hi);

            let mut off1 = [0i32; 4];
            let off1_v = if is_pow2_stride {
                (y1_v << stride_sh) + xo_v
            } else {
                y1_v * stride_v + xo_v
            };
            off1_v.store_slice(&mut off1);
            let b0 = [
                core::ptr::read_unaligned(base_ptr.add(off1[0] as usize) as *const u64),
                core::ptr::read_unaligned(base_ptr.add(off1[1] as usize) as *const u64),
            ];
            let q1_lo = S::u64s::from_slice(simd, &b0).bitcast::<S::u32s>();
            let b1 = [
                core::ptr::read_unaligned(base_ptr.add(off1[2] as usize) as *const u64),
                core::ptr::read_unaligned(base_ptr.add(off1[3] as usize) as *const u64),
            ];
            let q1_hi = S::u64s::from_slice(simd, &b1).bitcast::<S::u32s>();
            let (p01, p11) = q1_lo.deinterleave(q1_hi);
            return (p00, p10, p01, p11);
        }
        let mut q0 = [0u64; 16];
        let mut q1 = [0u64; 16];
        let mut off0 = [0i32; 16];
        let mut off1 = [0i32; 16];
        let off0_v = if is_pow2_stride {
            (y0_v << stride_sh) + xo_v
        } else {
            y0_v * stride_v + xo_v
        };
        let off1_v = if is_pow2_stride {
            (y1_v << stride_sh) + xo_v
        } else {
            y1_v * stride_v + xo_v
        };
        off0_v.store_slice(&mut off0[..w]);
        off1_v.store_slice(&mut off1[..w]);
        for l in 0..w {
            q0[l] = core::ptr::read_unaligned(base_ptr.add(off0[l] as usize) as *const u64);
            q1[l] = core::ptr::read_unaligned(base_ptr.add(off1[l] as usize) as *const u64);
        }
        let half = w >> 1;
        let q0_lo = S::u64s::from_slice(simd, &q0[..half]).bitcast::<S::u32s>();
        let q0_hi = S::u64s::from_slice(simd, &q0[half..w]).bitcast::<S::u32s>();
        let q1_lo = S::u64s::from_slice(simd, &q1[..half]).bitcast::<S::u32s>();
        let q1_hi = S::u64s::from_slice(simd, &q1[half..w]).bitcast::<S::u32s>();
        let (p00, p10) = q0_lo.deinterleave(q0_hi);
        let (p01, p11) = q1_lo.deinterleave(q1_hi);
        return (p00, p10, p01, p11);
    }
    gather_bilinear_u32_slow(simd, base_ptr, stride, x0_v, x1_v, y0_v, y1_v)
}

#[inline(always)]
unsafe fn gather_nearest_u32<S: Simd>(
    simd: S,
    base_ptr: *const u8,
    stride: usize,
    ix_v: S::i32s,
    iy_v: S::i32s,
) -> S::u32s {
    let w = S::i32s::LEN;
    let mut ix = [0i32; 16];
    let mut iy = [0i32; 16];
    ix_v.store_slice(&mut ix[..w]);
    iy_v.store_slice(&mut iy[..w]);
    let mut p = [0u32; 16];
    for l in 0..w {
        p[l] = core::ptr::read_unaligned(
            base_ptr.add((iy[l] as usize) * stride + (ix[l] as usize) * 4) as *const u32,
        );
    }
    S::u32s::from_slice(simd, &p[..w])
}

#[inline(always)]
fn unpack_rgba8_unorm_raw<S: Simd, const BGRA: bool>(simd: S, pv: S::u32s) -> [S::f32s; 4] {
    let ff = S::u32s::splat(simd, 0xFF);
    let c0 = S::f32s::float_from((pv & ff).bitcast::<S::i32s>());
    let c1 = S::f32s::float_from(((pv >> 8) & ff).bitcast::<S::i32s>());
    let c2 = S::f32s::float_from(((pv >> 16) & ff).bitcast::<S::i32s>());
    let c3 = S::f32s::float_from((pv >> 24).bitcast::<S::i32s>());
    if BGRA {
        [c2, c1, c0, c3]
    } else {
        [c0, c1, c2, c3]
    }
}

#[inline(always)]
fn unpack_rgba8_srgb<S: Simd, const BGRA: bool>(simd: S, pv: S::u32s) -> [S::f32s; 4] {
    let r = if BGRA {
        srgb_ch_simd::<S, 16>(simd, pv)
    } else {
        srgb_ch_simd::<S, 0>(simd, pv)
    };
    let g = srgb_ch_simd::<S, 8>(simd, pv);
    let b = if BGRA {
        srgb_ch_simd::<S, 0>(simd, pv)
    } else {
        srgb_ch_simd::<S, 16>(simd, pv)
    };
    let a = S::f32s::float_from((pv >> 24).bitcast::<S::i32s>()) * (1.0f32 / 255.0);
    [r, g, b, a]
}

#[inline(always)]
fn unpack_a2b10g10r10_raw<S: Simd>(simd: S, pv: S::u32s) -> [S::f32s; 4] {
    let m10 = S::u32s::splat(simd, 0x3FF);
    let r = S::f32s::float_from((pv & m10).bitcast::<S::i32s>());
    let g = S::f32s::float_from(((pv >> 10) & m10).bitcast::<S::i32s>());
    let b = S::f32s::float_from(((pv >> 20) & m10).bitcast::<S::i32s>());
    let a = S::f32s::float_from((pv >> 30).bitcast::<S::i32s>());
    [r, g, b, a]
}

// ============================================================================
// Unified WaveTexelFormat Trait (All 14 Fast-Path Texture Formats)
// ============================================================================

/// Channel-by-channel exact f32 bilinear filter for RGBA8/BGRA8 UNORM:
/// keeps peak live vector registers low (eliminating AVX2 register spills vs unpacking
/// all 16 corner channels upfront) while staying bit-exact with the scalar f32 reference.
#[inline(always)]
fn bilerp_rgba8_unorm_lowreg<S: Simd, const BGRA: bool>(
    simd: S,
    p00: S::u32s,
    p10: S::u32s,
    p01: S::u32s,
    p11: S::u32s,
    fx: S::f32s,
    fy: S::f32s,
) -> [S::f32s; 4] {
    let ff = S::u32s::splat(simd, 0xFF);
    let inv = S::f32s::splat(simd, 1.0 / 255.0);

    #[inline(always)]
    fn ch<S: Simd, const SHIFT: u32>(
        p00: S::u32s,
        p10: S::u32s,
        p01: S::u32s,
        p11: S::u32s,
        ff: S::u32s,
        fx: S::f32s,
        fy: S::f32s,
        inv: S::f32s,
    ) -> S::f32s {
        let ex = |p: S::u32s| -> S::f32s {
            let b = if SHIFT == 0 {
                p & ff
            } else if SHIFT == 24 {
                p >> 24
            } else {
                (p >> SHIFT) & ff
            };
            S::f32s::float_from(b.bitcast::<S::i32s>())
        };
        bilerp_f32::<S>(ex(p00), ex(p10), ex(p01), ex(p11), fx, fy) * inv
    }

    let c0 = ch::<S, 0>(p00, p10, p01, p11, ff, fx, fy, inv);
    let g = ch::<S, 8>(p00, p10, p01, p11, ff, fx, fy, inv);
    let c2 = ch::<S, 16>(p00, p10, p01, p11, ff, fx, fy, inv);
    let a = ch::<S, 24>(p00, p10, p01, p11, ff, fx, fy, inv);
    if BGRA {
        [c2, g, c0, a]
    } else {
        [c0, g, c2, a]
    }
}

/// 4-lane (2×2 quad) RGBA8/BGRA8 UNORM fast sampler avoiding 8-wide stack bounce on single-quad
/// partial chunks (`bits.count_ones() == 1` on AVX2 / AVX-512) and divergent mip quads.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn sample_quad4_rgba8_unorm<
    S: Simd,
    const BGRA: bool,
    const LINEAR: bool,
    const ADDR: u8,
    const POW2: bool,
>(
    simd: S,
    base_ptr: *const u8,
    mw: i32,
    mh: i32,
    stride: usize,
    au: u8,
    av: u8,
    border_u32: u32,
    uv: f32x4<S>,
    vv: f32x4<S>,
) -> [f32x4<S>; 4] {
    let zero_i = i32x4::splat(simd, 0);
    let max_w_i = i32x4::splat(simd, mw - 1);
    let max_h_i = i32x4::splat(simd, mh - 1);
    let mw_f = f32x4::splat(simd, mw as f32);
    let mh_f = f32x4::splat(simd, mh as f32);
    let pow2_w = POW2 || ((mw & (mw - 1)) == 0);
    let pow2_h = POW2 || ((mh & (mh - 1)) == 0);

    #[inline(always)]
    fn wrap4<S: Simd, const ADDR: u8, const POW2: bool>(
        simd: S,
        c: i32x4<S>,
        size: i32,
        pow2: bool,
        mode: u8,
        zero_i: i32x4<S>,
        max_i: i32x4<S>,
    ) -> i32x4<S> {
        if ADDR == ADDR_REPEAT && POW2 {
            return c & max_i;
        }
        if ADDR == ADDR_CLAMP {
            return c.max(zero_i).min(max_i);
        }
        if mode == VK_SAMPLER_ADDRESS_MODE_REPEAT && pow2 {
            return c & max_i;
        }
        if mode == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE {
            return c.max(zero_i).min(max_i);
        }
        if let Some(wrapped) = wrap_mirror::<S, _>(c, size, mode, max_i) {
            return wrapped;
        }
        let in_r = c.simd_ge(zero_i) & c.simd_le(max_i);
        if in_r.all_true() {
            return c;
        }
        let mut raw = [0i32; 4];
        c.store_slice(&mut raw);
        for l in 0..4 {
            raw[l] = wrap_fast_2d(raw[l], size, pow2, mode);
        }
        i32x4::from_slice(simd, &raw)
    }

    if !LINEAR {
        let ix_raw = floor_to_i32x4_sat(simd, (uv * mw_f).floor());
        let iy_raw = floor_to_i32x4_sat(simd, (vv * mh_f).floor());
        let (ix_v, iy_v, oob) = if ADDR == ADDR_CLAMP_BORDER {
            let (ix_s, ox) = if au == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER {
                (
                    ix_raw.max(zero_i).min(max_w_i),
                    ix_raw.simd_lt(zero_i) | ix_raw.simd_gt(max_w_i),
                )
            } else {
                (
                    wrap4::<S, ADDR_GENERAL, false>(simd, ix_raw, mw, pow2_w, au, zero_i, max_w_i),
                    fearless_simd::mask32x4::splat(simd, false),
                )
            };
            let (iy_s, oy) = if av == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER {
                (
                    iy_raw.max(zero_i).min(max_h_i),
                    iy_raw.simd_lt(zero_i) | iy_raw.simd_gt(max_h_i),
                )
            } else {
                (
                    wrap4::<S, ADDR_GENERAL, false>(simd, iy_raw, mh, pow2_h, av, zero_i, max_h_i),
                    fearless_simd::mask32x4::splat(simd, false),
                )
            };
            (ix_s, iy_s, ox | oy)
        } else {
            (
                wrap4::<S, ADDR, POW2>(simd, ix_raw, mw, pow2_w, au, zero_i, max_w_i),
                wrap4::<S, ADDR, POW2>(simd, iy_raw, mh, pow2_h, av, zero_i, max_h_i),
                fearless_simd::mask32x4::splat(simd, false),
            )
        };
        let mut ix = [0i32; 4];
        let mut iy = [0i32; 4];
        ix_v.store_slice(&mut ix);
        iy_v.store_slice(&mut iy);
        let p = [
            core::ptr::read_unaligned(
                base_ptr.add((iy[0] as usize) * stride + (ix[0] as usize) * 4) as *const u32,
            ),
            core::ptr::read_unaligned(
                base_ptr.add((iy[1] as usize) * stride + (ix[1] as usize) * 4) as *const u32,
            ),
            core::ptr::read_unaligned(
                base_ptr.add((iy[2] as usize) * stride + (ix[2] as usize) * 4) as *const u32,
            ),
            core::ptr::read_unaligned(
                base_ptr.add((iy[3] as usize) * stride + (ix[3] as usize) * 4) as *const u32,
            ),
        ];
        let mut pv = u32x4::from_slice(simd, &p);
        if ADDR == ADDR_CLAMP_BORDER && oob.any_true() {
            pv = oob.select(u32x4::splat(simd, border_u32), pv);
        }
        let c = unpack_rgba8_quad4::<S, BGRA, false>(simd, pv);
        let inv = 1.0f32 / 255.0;
        return [c[0] * inv, c[1] * inv, c[2] * inv, c[3] * inv];
    }

    let one_i = i32x4::splat(simd, 1);
    let half = f32x4::splat(simd, 0.5);
    let su = uv.mul_add(mw_f, -half);
    let sv = vv.mul_add(mh_f, -half);
    let flu = su.floor();
    let flv = sv.floor();
    let fx = bilinear_frac_x4(simd, su, flu);
    let fy = bilinear_frac_x4(simd, sv, flv);
    let x0_raw = floor_to_i32x4_sat(simd, flu);
    let y0_raw = floor_to_i32x4_sat(simd, flv);
    let x1_raw = x0_raw + one_i;
    let y1_raw = y0_raw + one_i;

    let (x0_v, x1_v, y0_v, y1_v, oob_x0, oob_x1, oob_y0, oob_y1) = if ADDR == ADDR_CLAMP_BORDER {
        let (x0, ox0, x1, ox1) = if au == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER {
            (
                x0_raw.max(zero_i).min(max_w_i),
                x0_raw.simd_lt(zero_i) | x0_raw.simd_gt(max_w_i),
                x1_raw.max(zero_i).min(max_w_i),
                x1_raw.simd_lt(zero_i) | x1_raw.simd_gt(max_w_i),
            )
        } else {
            let f = fearless_simd::mask32x4::splat(simd, false);
            (
                wrap4::<S, ADDR_GENERAL, false>(simd, x0_raw, mw, pow2_w, au, zero_i, max_w_i),
                f,
                wrap4::<S, ADDR_GENERAL, false>(simd, x1_raw, mw, pow2_w, au, zero_i, max_w_i),
                f,
            )
        };
        let (y0, oy0, y1, oy1) = if av == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER {
            (
                y0_raw.max(zero_i).min(max_h_i),
                y0_raw.simd_lt(zero_i) | y0_raw.simd_gt(max_h_i),
                y1_raw.max(zero_i).min(max_h_i),
                y1_raw.simd_lt(zero_i) | y1_raw.simd_gt(max_h_i),
            )
        } else {
            let f = fearless_simd::mask32x4::splat(simd, false);
            (
                wrap4::<S, ADDR_GENERAL, false>(simd, y0_raw, mh, pow2_h, av, zero_i, max_h_i),
                f,
                wrap4::<S, ADDR_GENERAL, false>(simd, y1_raw, mh, pow2_h, av, zero_i, max_h_i),
                f,
            )
        };
        (x0, x1, y0, y1, ox0, ox1, oy0, oy1)
    } else {
        let f = fearless_simd::mask32x4::splat(simd, false);
        (
            wrap4::<S, ADDR, POW2>(simd, x0_raw, mw, pow2_w, au, zero_i, max_w_i),
            wrap4::<S, ADDR, POW2>(simd, x1_raw, mw, pow2_w, au, zero_i, max_w_i),
            wrap4::<S, ADDR, POW2>(simd, y0_raw, mh, pow2_h, av, zero_i, max_h_i),
            wrap4::<S, ADDR, POW2>(simd, y1_raw, mh, pow2_h, av, zero_i, max_h_i),
            f,
            f,
            f,
            f,
        )
    };

    let fits_i32 = (mh as u64)
        .saturating_mul(stride as u64)
        .saturating_add((mw as u64).saturating_mul(4))
        <= i32::MAX as u64;
    let adj = (x0_v + one_i).simd_eq(x1_v).all_true();
    let (mut p00, mut p10, mut p01, mut p11) = if adj && fits_i32 {
        let is_pow2_stride = stride.is_power_of_two();
        let stride_sh = stride.trailing_zeros();
        let stride_v = i32x4::splat(simd, stride as i32);
        let xo_v = x0_v << 2;
        let mut off0 = [0i32; 4];
        let off0_v = if is_pow2_stride {
            (y0_v << stride_sh) + xo_v
        } else {
            y0_v * stride_v + xo_v
        };
        off0_v.store_slice(&mut off0);
        let a0 = [
            core::ptr::read_unaligned(base_ptr.add(off0[0] as usize) as *const u64),
            core::ptr::read_unaligned(base_ptr.add(off0[1] as usize) as *const u64),
        ];
        let q0_lo = fearless_simd::u64x2::from_slice(simd, &a0).bitcast::<u32x4<S>>();
        let a1 = [
            core::ptr::read_unaligned(base_ptr.add(off0[2] as usize) as *const u64),
            core::ptr::read_unaligned(base_ptr.add(off0[3] as usize) as *const u64),
        ];
        let q0_hi = fearless_simd::u64x2::from_slice(simd, &a1).bitcast::<u32x4<S>>();
        let (p00, p10) = q0_lo.deinterleave(q0_hi);

        let mut off1 = [0i32; 4];
        let off1_v = if is_pow2_stride {
            (y1_v << stride_sh) + xo_v
        } else {
            y1_v * stride_v + xo_v
        };
        off1_v.store_slice(&mut off1);
        let b0 = [
            core::ptr::read_unaligned(base_ptr.add(off1[0] as usize) as *const u64),
            core::ptr::read_unaligned(base_ptr.add(off1[1] as usize) as *const u64),
        ];
        let q1_lo = fearless_simd::u64x2::from_slice(simd, &b0).bitcast::<u32x4<S>>();
        let b1 = [
            core::ptr::read_unaligned(base_ptr.add(off1[2] as usize) as *const u64),
            core::ptr::read_unaligned(base_ptr.add(off1[3] as usize) as *const u64),
        ];
        let q1_hi = fearless_simd::u64x2::from_slice(simd, &b1).bitcast::<u32x4<S>>();
        let (p01, p11) = q1_lo.deinterleave(q1_hi);
        (p00, p10, p01, p11)
    } else {
        #[cold]
        #[inline(never)]
        unsafe fn gather_quad4_slow<S: Simd>(
            simd: S,
            base_ptr: *const u8,
            stride: usize,
            x0_v: i32x4<S>,
            x1_v: i32x4<S>,
            y0_v: i32x4<S>,
            y1_v: i32x4<S>,
        ) -> (u32x4<S>, u32x4<S>, u32x4<S>, u32x4<S>) {
            simd.vectorize(
                #[inline(always)]
                move || {
                    let mut x0 = [0i32; 4];
                    let mut x1 = [0i32; 4];
                    let mut y0 = [0i32; 4];
                    let mut y1 = [0i32; 4];
                    x0_v.store_slice(&mut x0);
                    x1_v.store_slice(&mut x1);
                    y0_v.store_slice(&mut y0);
                    y1_v.store_slice(&mut y1);
                    let mut v00 = [0u32; 4];
                    let mut v10 = [0u32; 4];
                    let mut v01 = [0u32; 4];
                    let mut v11 = [0u32; 4];
                    for l in 0..4 {
                        let r0 = base_ptr.add((y0[l] as usize) * stride);
                        let r1 = base_ptr.add((y1[l] as usize) * stride);
                        let xo0 = (x0[l] as usize) * 4;
                        let xo1 = (x1[l] as usize) * 4;
                        v00[l] = core::ptr::read_unaligned(r0.add(xo0) as *const u32);
                        v10[l] = core::ptr::read_unaligned(r0.add(xo1) as *const u32);
                        v01[l] = core::ptr::read_unaligned(r1.add(xo0) as *const u32);
                        v11[l] = core::ptr::read_unaligned(r1.add(xo1) as *const u32);
                    }
                    (
                        u32x4::from_slice(simd, &v00),
                        u32x4::from_slice(simd, &v10),
                        u32x4::from_slice(simd, &v01),
                        u32x4::from_slice(simd, &v11),
                    )
                },
            )
        }
        gather_quad4_slow(simd, base_ptr, stride, x0_v, x1_v, y0_v, y1_v)
    };
    if ADDR == ADDR_CLAMP_BORDER {
        let any_oob = (oob_x0 | oob_x1) | (oob_y0 | oob_y1);
        if any_oob.any_true() {
            let bv = u32x4::splat(simd, border_u32);
            p00 = (oob_x0 | oob_y0).select(bv, p00);
            p10 = (oob_x1 | oob_y0).select(bv, p10);
            p01 = (oob_x0 | oob_y1).select(bv, p01);
            p11 = (oob_x1 | oob_y1).select(bv, p11);
        }
    }

    let ff = u32x4::splat(simd, 0xFF);
    let inv = f32x4::splat(simd, 1.0 / 255.0);
    #[inline(always)]
    fn ch4<S: Simd, const SHIFT: u32>(
        p00: u32x4<S>,
        p10: u32x4<S>,
        p01: u32x4<S>,
        p11: u32x4<S>,
        ff: u32x4<S>,
        fx: f32x4<S>,
        fy: f32x4<S>,
        inv: f32x4<S>,
    ) -> f32x4<S> {
        let ex = |p: u32x4<S>| -> f32x4<S> {
            let b = if SHIFT == 0 {
                p & ff
            } else if SHIFT == 24 {
                p >> 24
            } else {
                (p >> SHIFT) & ff
            };
            f32x4::float_from(b.bitcast::<i32x4<S>>())
        };
        let c00 = ex(p00);
        let c10 = ex(p10);
        let c01 = ex(p01);
        let c11 = ex(p11);
        let top = (c10 - c00).mul_add(fx, c00);
        let bot = (c11 - c01).mul_add(fx, c01);
        (bot - top).mul_add(fy, top) * inv
    }

    let c0 = ch4::<S, 0>(p00, p10, p01, p11, ff, fx, fy, inv);
    let g = ch4::<S, 8>(p00, p10, p01, p11, ff, fx, fy, inv);
    let c2 = ch4::<S, 16>(p00, p10, p01, p11, ff, fx, fy, inv);
    let a = ch4::<S, 24>(p00, p10, p01, p11, ff, fx, fy, inv);
    if BGRA {
        [c2, g, c0, a]
    } else {
        [c0, g, c2, a]
    }
}

trait WaveTexelFormat<S: Simd> {
    const BPP: usize;
    const HAS_QUAD4_FAST: bool = false;

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn sample_quad4<const LINEAR: bool, const ADDR: u8, const POW2: bool>(
        _simd: S,
        _base_ptr: *const u8,
        _mw: i32,
        _mh: i32,
        _stride: usize,
        _au: u8,
        _av: u8,
        _border_u32: u32,
        _uv: f32x4<S>,
        _vv: f32x4<S>,
    ) -> [f32x4<S>; 4] {
        unreachable!()
    }

    /// Unpack `W = S::f32s::LEN` texels from byte offsets `offs[..W]` into normalized SoA RGBA.
    unsafe fn unpack_offs(simd: S, base_ptr: *const u8, offs: &[usize]) -> [S::f32s; 4];

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn sample_nearest(
        simd: S,
        base_ptr: *const u8,
        _mw: i32,
        _mh: i32,
        stride: usize,
        ix_v: S::i32s,
        iy_v: S::i32s,
        _oob: S::mask32s,
        _border_u32: u32,
        _has_border: bool,
    ) -> [S::f32s; 4] {
        let w = S::i32s::LEN;
        let mut ix = [0i32; 16];
        let mut iy = [0i32; 16];
        ix_v.store_slice(&mut ix[..w]);
        iy_v.store_slice(&mut iy[..w]);
        let mut offs = [0usize; 16];
        for l in 0..w {
            offs[l] = (iy[l] as usize) * stride + (ix[l] as usize) * Self::BPP;
        }
        Self::unpack_offs(simd, base_ptr, &offs[..w])
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn sample_bilinear(
        simd: S,
        base_ptr: *const u8,
        _mw: i32,
        _mh: i32,
        stride: usize,
        x0_v: S::i32s,
        x1_v: S::i32s,
        y0_v: S::i32s,
        y1_v: S::i32s,
        fx: S::f32s,
        fy: S::f32s,
        _oob_x0: S::mask32s,
        _oob_x1: S::mask32s,
        _oob_y0: S::mask32s,
        _oob_y1: S::mask32s,
        _border_u32: u32,
        _has_border: bool,
    ) -> [S::f32s; 4] {
        let w = S::i32s::LEN;
        let mut x0 = [0i32; 16];
        let mut x1 = [0i32; 16];
        let mut y0 = [0i32; 16];
        let mut y1 = [0i32; 16];
        x0_v.store_slice(&mut x0[..w]);
        x1_v.store_slice(&mut x1[..w]);
        y0_v.store_slice(&mut y0[..w]);
        y1_v.store_slice(&mut y1[..w]);
        let mut o00 = [0usize; 16];
        let mut o10 = [0usize; 16];
        let mut o01 = [0usize; 16];
        let mut o11 = [0usize; 16];
        for l in 0..w {
            let r0 = (y0[l] as usize) * stride;
            let r1 = (y1[l] as usize) * stride;
            let xo0 = (x0[l] as usize) * Self::BPP;
            let xo1 = (x1[l] as usize) * Self::BPP;
            o00[l] = r0 + xo0;
            o10[l] = r0 + xo1;
            o01[l] = r1 + xo0;
            o11[l] = r1 + xo1;
        }
        let c00 = Self::unpack_offs(simd, base_ptr, &o00[..w]);
        let c10 = Self::unpack_offs(simd, base_ptr, &o10[..w]);
        let c01 = Self::unpack_offs(simd, base_ptr, &o01[..w]);
        let c11 = Self::unpack_offs(simd, base_ptr, &o11[..w]);
        bilerp_rgba::<S>(c00, c10, c01, c11, fx, fy)
    }
}

struct FmtRgba8Unorm<const BGRA: bool>;
impl<S: Simd, const BGRA: bool> WaveTexelFormat<S> for FmtRgba8Unorm<BGRA> {
    const BPP: usize = 4;
    const HAS_QUAD4_FAST: bool = true;

    #[inline(always)]
    unsafe fn sample_quad4<const LINEAR: bool, const ADDR: u8, const POW2: bool>(
        simd: S,
        base_ptr: *const u8,
        mw: i32,
        mh: i32,
        stride: usize,
        au: u8,
        av: u8,
        border_u32: u32,
        uv: f32x4<S>,
        vv: f32x4<S>,
    ) -> [f32x4<S>; 4] {
        sample_quad4_rgba8_unorm::<S, BGRA, LINEAR, ADDR, POW2>(
            simd, base_ptr, mw, mh, stride, au, av, border_u32, uv, vv,
        )
    }

    #[inline(always)]
    unsafe fn unpack_offs(simd: S, base_ptr: *const u8, offs: &[usize]) -> [S::f32s; 4] {
        let mut raw = [0u32; 16];
        for l in 0..offs.len() {
            raw[l] = core::ptr::read_unaligned(base_ptr.add(offs[l]) as *const u32);
        }
        let c =
            unpack_rgba8_unorm_raw::<S, BGRA>(simd, S::u32s::from_slice(simd, &raw[..offs.len()]));
        let inv = 1.0f32 / 255.0;
        [c[0] * inv, c[1] * inv, c[2] * inv, c[3] * inv]
    }

    #[inline(always)]
    unsafe fn sample_nearest(
        simd: S,
        base_ptr: *const u8,
        _mw: i32,
        _mh: i32,
        stride: usize,
        ix_v: S::i32s,
        iy_v: S::i32s,
        oob: S::mask32s,
        border_u32: u32,
        has_border: bool,
    ) -> [S::f32s; 4] {
        let mut pv = gather_nearest_u32(simd, base_ptr, stride, ix_v, iy_v);
        if has_border && oob.any_true() {
            pv = oob.select(S::u32s::splat(simd, border_u32), pv);
        }
        let c = unpack_rgba8_unorm_raw::<S, BGRA>(simd, pv);
        let inv = 1.0f32 / 255.0;
        [c[0] * inv, c[1] * inv, c[2] * inv, c[3] * inv]
    }

    #[inline(always)]
    unsafe fn sample_bilinear(
        simd: S,
        base_ptr: *const u8,
        mw: i32,
        mh: i32,
        stride: usize,
        x0_v: S::i32s,
        x1_v: S::i32s,
        y0_v: S::i32s,
        y1_v: S::i32s,
        fx: S::f32s,
        fy: S::f32s,
        oob_x0: S::mask32s,
        oob_x1: S::mask32s,
        oob_y0: S::mask32s,
        oob_y1: S::mask32s,
        border_u32: u32,
        has_border: bool,
    ) -> [S::f32s; 4] {
        let (mut p00, mut p10, mut p01, mut p11) =
            gather_bilinear_u32(simd, base_ptr, mw, mh, stride, x0_v, x1_v, y0_v, y1_v);
        if has_border {
            let any_oob = (oob_x0 | oob_x1) | (oob_y0 | oob_y1);
            if any_oob.any_true() {
                let bv = S::u32s::splat(simd, border_u32);
                p00 = (oob_x0 | oob_y0).select(bv, p00);
                p10 = (oob_x1 | oob_y0).select(bv, p10);
                p01 = (oob_x0 | oob_y1).select(bv, p01);
                p11 = (oob_x1 | oob_y1).select(bv, p11);
            }
        }
        bilerp_rgba8_unorm_lowreg::<S, BGRA>(simd, p00, p10, p01, p11, fx, fy)
    }
}

struct FmtRgba8Srgb<const BGRA: bool>;
impl<S: Simd, const BGRA: bool> WaveTexelFormat<S> for FmtRgba8Srgb<BGRA> {
    const BPP: usize = 4;

    #[inline(always)]
    unsafe fn unpack_offs(simd: S, base_ptr: *const u8, offs: &[usize]) -> [S::f32s; 4] {
        let mut raw = [0u32; 16];
        for l in 0..offs.len() {
            raw[l] = core::ptr::read_unaligned(base_ptr.add(offs[l]) as *const u32);
        }
        unpack_rgba8_srgb::<S, BGRA>(simd, S::u32s::from_slice(simd, &raw[..offs.len()]))
    }

    #[inline(always)]
    unsafe fn sample_nearest(
        simd: S,
        base_ptr: *const u8,
        _mw: i32,
        _mh: i32,
        stride: usize,
        ix_v: S::i32s,
        iy_v: S::i32s,
        oob: S::mask32s,
        border_u32: u32,
        has_border: bool,
    ) -> [S::f32s; 4] {
        let mut pv = gather_nearest_u32(simd, base_ptr, stride, ix_v, iy_v);
        if has_border && oob.any_true() {
            pv = oob.select(S::u32s::splat(simd, border_u32), pv);
        }
        unpack_rgba8_srgb::<S, BGRA>(simd, pv)
    }

    #[inline(always)]
    unsafe fn sample_bilinear(
        simd: S,
        base_ptr: *const u8,
        mw: i32,
        mh: i32,
        stride: usize,
        x0_v: S::i32s,
        x1_v: S::i32s,
        y0_v: S::i32s,
        y1_v: S::i32s,
        fx: S::f32s,
        fy: S::f32s,
        oob_x0: S::mask32s,
        oob_x1: S::mask32s,
        oob_y0: S::mask32s,
        oob_y1: S::mask32s,
        border_u32: u32,
        has_border: bool,
    ) -> [S::f32s; 4] {
        let (mut p00, mut p10, mut p01, mut p11) =
            gather_bilinear_u32(simd, base_ptr, mw, mh, stride, x0_v, x1_v, y0_v, y1_v);
        if has_border {
            let any_oob = (oob_x0 | oob_x1) | (oob_y0 | oob_y1);
            if any_oob.any_true() {
                let bv = S::u32s::splat(simd, border_u32);
                p00 = (oob_x0 | oob_y0).select(bv, p00);
                p10 = (oob_x1 | oob_y0).select(bv, p10);
                p01 = (oob_x0 | oob_y1).select(bv, p01);
                p11 = (oob_x1 | oob_y1).select(bv, p11);
            }
        }
        let c00 = unpack_rgba8_srgb::<S, BGRA>(simd, p00);
        let c10 = unpack_rgba8_srgb::<S, BGRA>(simd, p10);
        let c01 = unpack_rgba8_srgb::<S, BGRA>(simd, p01);
        let c11 = unpack_rgba8_srgb::<S, BGRA>(simd, p11);
        bilerp_rgba::<S>(c00, c10, c01, c11, fx, fy)
    }
}

struct FmtA2B10G10R10Unorm;
impl<S: Simd> WaveTexelFormat<S> for FmtA2B10G10R10Unorm {
    const BPP: usize = 4;

    #[inline(always)]
    unsafe fn unpack_offs(simd: S, base_ptr: *const u8, offs: &[usize]) -> [S::f32s; 4] {
        let mut raw = [0u32; 16];
        for l in 0..offs.len() {
            raw[l] = core::ptr::read_unaligned(base_ptr.add(offs[l]) as *const u32);
        }
        let c = unpack_a2b10g10r10_raw(simd, S::u32s::from_slice(simd, &raw[..offs.len()]));
        let inv10 = 1.0f32 / 1023.0;
        let inv2 = 1.0f32 / 3.0;
        [c[0] * inv10, c[1] * inv10, c[2] * inv10, c[3] * inv2]
    }

    #[inline(always)]
    unsafe fn sample_nearest(
        simd: S,
        base_ptr: *const u8,
        _mw: i32,
        _mh: i32,
        stride: usize,
        ix_v: S::i32s,
        iy_v: S::i32s,
        _oob: S::mask32s,
        _border_u32: u32,
        _has_border: bool,
    ) -> [S::f32s; 4] {
        let pv = gather_nearest_u32(simd, base_ptr, stride, ix_v, iy_v);
        let c = unpack_a2b10g10r10_raw(simd, pv);
        let inv10 = 1.0f32 / 1023.0;
        let inv2 = 1.0f32 / 3.0;
        [c[0] * inv10, c[1] * inv10, c[2] * inv10, c[3] * inv2]
    }

    #[inline(always)]
    unsafe fn sample_bilinear(
        simd: S,
        base_ptr: *const u8,
        mw: i32,
        mh: i32,
        stride: usize,
        x0_v: S::i32s,
        x1_v: S::i32s,
        y0_v: S::i32s,
        y1_v: S::i32s,
        fx: S::f32s,
        fy: S::f32s,
        _oob_x0: S::mask32s,
        _oob_x1: S::mask32s,
        _oob_y0: S::mask32s,
        _oob_y1: S::mask32s,
        _border_u32: u32,
        _has_border: bool,
    ) -> [S::f32s; 4] {
        let (p00, p10, p01, p11) =
            gather_bilinear_u32(simd, base_ptr, mw, mh, stride, x0_v, x1_v, y0_v, y1_v);
        let c00 = unpack_a2b10g10r10_raw(simd, p00);
        let c10 = unpack_a2b10g10r10_raw(simd, p10);
        let c01 = unpack_a2b10g10r10_raw(simd, p01);
        let c11 = unpack_a2b10g10r10_raw(simd, p11);
        let out = bilerp_rgba::<S>(c00, c10, c01, c11, fx, fy);
        let inv10 = 1.0f32 / 1023.0;
        let inv2 = 1.0f32 / 3.0;
        [
            out[0] * inv10,
            out[1] * inv10,
            out[2] * inv10,
            out[3] * inv2,
        ]
    }
}

struct FmtR8Unorm<const IS_ALPHA: bool>;
impl<S: Simd, const IS_ALPHA: bool> WaveTexelFormat<S> for FmtR8Unorm<IS_ALPHA> {
    const BPP: usize = 1;

    #[inline(always)]
    unsafe fn unpack_offs(simd: S, base_ptr: *const u8, offs: &[usize]) -> [S::f32s; 4] {
        let mut raw = [0i32; 16];
        for l in 0..offs.len() {
            raw[l] = *base_ptr.add(offs[l]) as i32;
        }
        let v =
            S::f32s::float_from(S::i32s::from_slice(simd, &raw[..offs.len()])) * (1.0f32 / 255.0);
        let z = S::f32s::splat(simd, 0.0);
        if IS_ALPHA {
            [z, z, z, v]
        } else {
            [v, z, z, S::f32s::splat(simd, 1.0)]
        }
    }

    #[inline(always)]
    unsafe fn sample_bilinear(
        simd: S,
        base_ptr: *const u8,
        _mw: i32,
        _mh: i32,
        stride: usize,
        x0_v: S::i32s,
        x1_v: S::i32s,
        y0_v: S::i32s,
        y1_v: S::i32s,
        fx: S::f32s,
        fy: S::f32s,
        _oob_x0: S::mask32s,
        _oob_x1: S::mask32s,
        _oob_y0: S::mask32s,
        _oob_y1: S::mask32s,
        _border_u32: u32,
        _has_border: bool,
    ) -> [S::f32s; 4] {
        let w = S::i32s::LEN;
        let mut x0 = [0i32; 16];
        let mut x1 = [0i32; 16];
        let mut y0 = [0i32; 16];
        let mut y1 = [0i32; 16];
        x0_v.store_slice(&mut x0[..w]);
        x1_v.store_slice(&mut x1[..w]);
        y0_v.store_slice(&mut y0[..w]);
        y1_v.store_slice(&mut y1[..w]);
        let mut a00 = [0i32; 16];
        let mut a10 = [0i32; 16];
        let mut a01 = [0i32; 16];
        let mut a11 = [0i32; 16];
        for l in 0..w {
            let r0 = base_ptr.add((y0[l] as usize) * stride);
            let r1 = base_ptr.add((y1[l] as usize) * stride);
            let xo0 = x0[l] as usize;
            let xo1 = x1[l] as usize;
            a00[l] = *r0.add(xo0) as i32;
            a10[l] = *r0.add(xo1) as i32;
            a01[l] = *r1.add(xo0) as i32;
            a11[l] = *r1.add(xo1) as i32;
        }
        let c00 = S::f32s::float_from(S::i32s::from_slice(simd, &a00[..w]));
        let c10 = S::f32s::float_from(S::i32s::from_slice(simd, &a10[..w]));
        let c01 = S::f32s::float_from(S::i32s::from_slice(simd, &a01[..w]));
        let c11 = S::f32s::float_from(S::i32s::from_slice(simd, &a11[..w]));
        let v = bilerp_f32::<S>(c00, c10, c01, c11, fx, fy) * (1.0f32 / 255.0);
        let z = S::f32s::splat(simd, 0.0);
        if IS_ALPHA {
            [z, z, z, v]
        } else {
            [v, z, z, S::f32s::splat(simd, 1.0)]
        }
    }
}

struct FmtR8G8Unorm;
impl<S: Simd> WaveTexelFormat<S> for FmtR8G8Unorm {
    const BPP: usize = 2;

    #[inline(always)]
    unsafe fn unpack_offs(simd: S, base_ptr: *const u8, offs: &[usize]) -> [S::f32s; 4] {
        let mut raw = [0u32; 16];
        for l in 0..offs.len() {
            raw[l] = core::ptr::read_unaligned(base_ptr.add(offs[l]) as *const u16) as u32;
        }
        let pv = S::u32s::from_slice(simd, &raw[..offs.len()]);
        let ff = S::u32s::splat(simd, 0xFF);
        let inv = 1.0f32 / 255.0;
        let r = S::f32s::float_from((pv & ff).bitcast::<S::i32s>()) * inv;
        let g = S::f32s::float_from((pv >> 8).bitcast::<S::i32s>()) * inv;
        [r, g, S::f32s::splat(simd, 0.0), S::f32s::splat(simd, 1.0)]
    }
}

struct FmtR5G6B5Unorm;
impl<S: Simd> WaveTexelFormat<S> for FmtR5G6B5Unorm {
    const BPP: usize = 2;

    #[inline(always)]
    unsafe fn unpack_offs(simd: S, base_ptr: *const u8, offs: &[usize]) -> [S::f32s; 4] {
        let mut raw = [0u32; 16];
        for l in 0..offs.len() {
            raw[l] = core::ptr::read_unaligned(base_ptr.add(offs[l]) as *const u16) as u32;
        }
        let pv = S::u32s::from_slice(simd, &raw[..offs.len()]);
        let m5 = S::u32s::splat(simd, 0x1F);
        let m6 = S::u32s::splat(simd, 0x3F);
        let r = S::f32s::float_from(((pv >> 11) & m5).bitcast::<S::i32s>()) * (1.0f32 / 31.0);
        let g = S::f32s::float_from(((pv >> 5) & m6).bitcast::<S::i32s>()) * (1.0f32 / 63.0);
        let b = S::f32s::float_from((pv & m5).bitcast::<S::i32s>()) * (1.0f32 / 31.0);
        [r, g, b, S::f32s::splat(simd, 1.0)]
    }
}

struct FmtB10G11R11Ufloat;
impl<S: Simd> WaveTexelFormat<S> for FmtB10G11R11Ufloat {
    const BPP: usize = 4;

    #[inline(always)]
    unsafe fn unpack_offs(simd: S, base_ptr: *const u8, offs: &[usize]) -> [S::f32s; 4] {
        let mut r = [0.0f32; 16];
        let mut g = [0.0f32; 16];
        let mut b = [0.0f32; 16];
        for l in 0..offs.len() {
            let v = core::ptr::read_unaligned(base_ptr.add(offs[l]) as *const u32);
            r[l] = decode_ufloat_11(v & 0x7FF);
            g[l] = decode_ufloat_11((v >> 11) & 0x7FF);
            b[l] = decode_ufloat_10((v >> 22) & 0x3FF);
        }
        let n = offs.len();
        [
            S::f32s::from_slice(simd, &r[..n]),
            S::f32s::from_slice(simd, &g[..n]),
            S::f32s::from_slice(simd, &b[..n]),
            S::f32s::splat(simd, 1.0),
        ]
    }
}

struct FmtR32Sfloat;
impl<S: Simd> WaveTexelFormat<S> for FmtR32Sfloat {
    const BPP: usize = 4;

    #[inline(always)]
    unsafe fn unpack_offs(simd: S, base_ptr: *const u8, offs: &[usize]) -> [S::f32s; 4] {
        let mut r = [0.0f32; 16];
        for l in 0..offs.len() {
            r[l] = core::ptr::read_unaligned(base_ptr.add(offs[l]) as *const f32);
        }
        let z = S::f32s::splat(simd, 0.0);
        [
            S::f32s::from_slice(simd, &r[..offs.len()]),
            z,
            z,
            S::f32s::splat(simd, 1.0),
        ]
    }
}

struct FmtR32G32Sfloat;
impl<S: Simd> WaveTexelFormat<S> for FmtR32G32Sfloat {
    const BPP: usize = 8;

    #[inline(always)]
    unsafe fn unpack_offs(simd: S, base_ptr: *const u8, offs: &[usize]) -> [S::f32s; 4] {
        let mut r = [0.0f32; 16];
        let mut g = [0.0f32; 16];
        for l in 0..offs.len() {
            let p = base_ptr.add(offs[l]) as *const f32;
            r[l] = core::ptr::read_unaligned(p);
            g[l] = core::ptr::read_unaligned(p.add(1));
        }
        let n = offs.len();
        [
            S::f32s::from_slice(simd, &r[..n]),
            S::f32s::from_slice(simd, &g[..n]),
            S::f32s::splat(simd, 0.0),
            S::f32s::splat(simd, 1.0),
        ]
    }
}

struct FmtR32G32B32A32Sfloat;
impl<S: Simd> WaveTexelFormat<S> for FmtR32G32B32A32Sfloat {
    const BPP: usize = 16;

    #[inline(always)]
    unsafe fn unpack_offs(simd: S, base_ptr: *const u8, offs: &[usize]) -> [S::f32s; 4] {
        let mut r = [0.0f32; 16];
        let mut g = [0.0f32; 16];
        let mut b = [0.0f32; 16];
        let mut a = [0.0f32; 16];
        for l in 0..offs.len() {
            let p = base_ptr.add(offs[l]) as *const f32;
            r[l] = core::ptr::read_unaligned(p);
            g[l] = core::ptr::read_unaligned(p.add(1));
            b[l] = core::ptr::read_unaligned(p.add(2));
            a[l] = core::ptr::read_unaligned(p.add(3));
        }
        let n = offs.len();
        [
            S::f32s::from_slice(simd, &r[..n]),
            S::f32s::from_slice(simd, &g[..n]),
            S::f32s::from_slice(simd, &b[..n]),
            S::f32s::from_slice(simd, &a[..n]),
        ]
    }
}

struct FmtR16Sfloat;
impl<S: Simd> WaveTexelFormat<S> for FmtR16Sfloat {
    const BPP: usize = 2;

    #[inline(always)]
    unsafe fn unpack_offs(simd: S, base_ptr: *const u8, offs: &[usize]) -> [S::f32s; 4] {
        let mut r = [0.0f32; 16];
        for l in 0..offs.len() {
            r[l] = f16_to_f32_bits(core::ptr::read_unaligned(
                base_ptr.add(offs[l]) as *const u16
            ));
        }
        let z = S::f32s::splat(simd, 0.0);
        [
            S::f32s::from_slice(simd, &r[..offs.len()]),
            z,
            z,
            S::f32s::splat(simd, 1.0),
        ]
    }
}

struct FmtR16G16Sfloat;
impl<S: Simd> WaveTexelFormat<S> for FmtR16G16Sfloat {
    const BPP: usize = 4;

    #[inline(always)]
    unsafe fn unpack_offs(simd: S, base_ptr: *const u8, offs: &[usize]) -> [S::f32s; 4] {
        let mut r = [0.0f32; 16];
        let mut g = [0.0f32; 16];
        for l in 0..offs.len() {
            let v = core::ptr::read_unaligned(base_ptr.add(offs[l]) as *const u32);
            r[l] = f16_to_f32_bits(v as u16);
            g[l] = f16_to_f32_bits((v >> 16) as u16);
        }
        let n = offs.len();
        [
            S::f32s::from_slice(simd, &r[..n]),
            S::f32s::from_slice(simd, &g[..n]),
            S::f32s::splat(simd, 0.0),
            S::f32s::splat(simd, 1.0),
        ]
    }
}

struct FmtR16G16B16A16Sfloat;
impl<S: Simd> WaveTexelFormat<S> for FmtR16G16B16A16Sfloat {
    const BPP: usize = 8;

    #[inline(always)]
    unsafe fn unpack_offs(simd: S, base_ptr: *const u8, offs: &[usize]) -> [S::f32s; 4] {
        let mut r = [0.0f32; 16];
        let mut g = [0.0f32; 16];
        let mut b = [0.0f32; 16];
        let mut a = [0.0f32; 16];
        for l in 0..offs.len() {
            let v = core::ptr::read_unaligned(base_ptr.add(offs[l]) as *const u64);
            r[l] = f16_to_f32_bits(v as u16);
            g[l] = f16_to_f32_bits((v >> 16) as u16);
            b[l] = f16_to_f32_bits((v >> 32) as u16);
            a[l] = f16_to_f32_bits((v >> 48) as u16);
        }
        let n = offs.len();
        [
            S::f32s::from_slice(simd, &r[..n]),
            S::f32s::from_slice(simd, &g[..n]),
            S::f32s::from_slice(simd, &b[..n]),
            S::f32s::from_slice(simd, &a[..n]),
        ]
    }
}

// ============================================================================
// Core Unified Level / Single-Mip / Mipmapped / Cubemap Wave Loops
// ============================================================================

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn sample_level_vec<
    S: Simd,
    F: WaveTexelFormat<S>,
    const LINEAR: bool,
    const ADDR: u8,
    const POW2: bool,
>(
    simd: S,
    base_ptr: *const u8,
    mw: i32,
    mh: i32,
    stride: usize,
    au: u8,
    av: u8,
    border_u32: u32,
    uv: S::f32s,
    vv: S::f32s,
) -> [S::f32s; 4] {
    let zero_i = S::i32s::splat(simd, 0);
    let max_w_i = S::i32s::splat(simd, mw - 1);
    let max_h_i = S::i32s::splat(simd, mh - 1);
    let mw_f = S::f32s::splat(simd, mw as f32);
    let mh_f = S::f32s::splat(simd, mh as f32);
    if !LINEAR {
        let fu = uv * mw_f;
        let fv = vv * mh_f;
        let ix_raw = floor_to_i32_sat(simd, fu.floor());
        let iy_raw = floor_to_i32_sat(simd, fv.floor());
        let (ix_v, iy_v, oob) = if ADDR == ADDR_CLAMP_BORDER {
            let (ix_s, oob_x) = resolve_border_axis(simd, ix_raw, mw, au, zero_i, max_w_i);
            let (iy_s, oob_y) = resolve_border_axis(simd, iy_raw, mh, av, zero_i, max_h_i);
            (ix_s, iy_s, oob_x | oob_y)
        } else {
            (
                wrap_vec::<S, ADDR, POW2>(simd, ix_raw, mw, au, zero_i, max_w_i),
                wrap_vec::<S, ADDR, POW2>(simd, iy_raw, mh, av, zero_i, max_h_i),
                S::mask32s::splat(simd, false),
            )
        };
        return F::sample_nearest(
            simd,
            base_ptr,
            mw,
            mh,
            stride,
            ix_v,
            iy_v,
            oob,
            border_u32,
            ADDR == ADDR_CLAMP_BORDER,
        );
    }

    let one_i = S::i32s::splat(simd, 1);
    let half = S::f32s::splat(simd, 0.5);
    let su = uv.mul_add(mw_f, -half);
    let sv = vv.mul_add(mh_f, -half);
    let flu = su.floor();
    let flv = sv.floor();
    let fx = bilinear_frac_simd(simd, su, flu);
    let fy = bilinear_frac_simd(simd, sv, flv);
    let x0_raw = floor_to_i32_sat(simd, flu);
    let y0_raw = floor_to_i32_sat(simd, flv);
    let x1_raw = x0_raw + one_i;
    let y1_raw = y0_raw + one_i;
    if ADDR == ADDR_CLAMP_BORDER {
        let (x0_v, oob_x0) = resolve_border_axis(simd, x0_raw, mw, au, zero_i, max_w_i);
        let (x1_v, oob_x1) = resolve_border_axis(simd, x1_raw, mw, au, zero_i, max_w_i);
        let (y0_v, oob_y0) = resolve_border_axis(simd, y0_raw, mh, av, zero_i, max_h_i);
        let (y1_v, oob_y1) = resolve_border_axis(simd, y1_raw, mh, av, zero_i, max_h_i);
        F::sample_bilinear(
            simd, base_ptr, mw, mh, stride, x0_v, x1_v, y0_v, y1_v, fx, fy, oob_x0, oob_x1, oob_y0,
            oob_y1, border_u32, true,
        )
    } else {
        let x0_v = wrap_vec::<S, ADDR, POW2>(simd, x0_raw, mw, au, zero_i, max_w_i);
        let x1_v = wrap_vec::<S, ADDR, POW2>(simd, x1_raw, mw, au, zero_i, max_w_i);
        let y0_v = wrap_vec::<S, ADDR, POW2>(simd, y0_raw, mh, av, zero_i, max_h_i);
        let y1_v = wrap_vec::<S, ADDR, POW2>(simd, y1_raw, mh, av, zero_i, max_h_i);
        let no_oob = S::mask32s::splat(simd, false);
        F::sample_bilinear(
            simd, base_ptr, mw, mh, stride, x0_v, x1_v, y0_v, y1_v, fx, fy, no_oob, no_oob, no_oob,
            no_oob, 0, false,
        )
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_single_level_wave<
    S: Simd,
    F: WaveTexelFormat<S>,
    const LINEAR: bool,
    const ADDR: u8,
    const POW2: bool,
>(
    simd: S,
    base_ptr: *const u8,
    mw: i32,
    mh: i32,
    stride: usize,
    au: u8,
    av: u8,
    border_u32: u32,
    u_ptr: *const f32,
    v_ptr: *const f32,
    out_r: *mut f32,
    out_g: *mut f32,
    out_b: *mut f32,
    out_a: *mut f32,
    n_lanes: usize,
    qmask: u16,
) {
    let w = S::f32s::LEN;
    let qpv = w >> 2;
    let full = ((1u32 << qpv) - 1) as u16;
    let n_quads = n_lanes >> 2;
    let valid_qmask = if n_quads >= 16 {
        qmask
    } else {
        qmask & (((1u32 << n_quads) - 1) as u16)
    };
    let mut base = 0usize;
    let mut rem = valid_qmask;
    while rem != 0 {
        let bits = rem & full;
        rem >>= qpv;
        if bits == full {
            let uv = S::f32s::from_slice(simd, core::slice::from_raw_parts(u_ptr.add(base), w));
            let vv = S::f32s::from_slice(simd, core::slice::from_raw_parts(v_ptr.add(base), w));
            let rgba = sample_level_vec::<S, F, LINEAR, ADDR, POW2>(
                simd, base_ptr, mw, mh, stride, au, av, border_u32, uv, vv,
            );
            rgba[0].store_slice(core::slice::from_raw_parts_mut(out_r.add(base), w));
            rgba[1].store_slice(core::slice::from_raw_parts_mut(out_g.add(base), w));
            rgba[2].store_slice(core::slice::from_raw_parts_mut(out_b.add(base), w));
            rgba[3].store_slice(core::slice::from_raw_parts_mut(out_a.add(base), w));
        } else if bits != 0 {
            if F::HAS_QUAD4_FAST && qpv > 1 && (qpv == 2 || bits.count_ones() == 1) {
                let q_off = base + (bits.trailing_zeros() as usize) * 4;
                let uv4 = f32x4::from_slice(simd, core::slice::from_raw_parts(u_ptr.add(q_off), 4));
                let vv4 = f32x4::from_slice(simd, core::slice::from_raw_parts(v_ptr.add(q_off), 4));
                let rgba4 = F::sample_quad4::<LINEAR, ADDR, POW2>(
                    simd, base_ptr, mw, mh, stride, au, av, border_u32, uv4, vv4,
                );
                rgba4[0].store_slice(core::slice::from_raw_parts_mut(out_r.add(q_off), 4));
                rgba4[1].store_slice(core::slice::from_raw_parts_mut(out_g.add(q_off), 4));
                rgba4[2].store_slice(core::slice::from_raw_parts_mut(out_b.add(q_off), 4));
                rgba4[3].store_slice(core::slice::from_raw_parts_mut(out_a.add(q_off), 4));
            } else {
                let (uv, vv) = load_uv_chunk(simd, u_ptr, v_ptr, base, bits, full);
                let rgba = sample_level_vec::<S, F, LINEAR, ADDR, POW2>(
                    simd, base_ptr, mw, mh, stride, au, av, border_u32, uv, vv,
                );
                store_rgba_chunk::<S>(out_r, out_g, out_b, out_a, base, bits, full, rgba);
            }
        }
        base += w;
    }
}

#[inline(always)]
unsafe fn sample_single_mip_wave_impl<
    S: Simd,
    F: WaveTexelFormat<S>,
    const LINEAR: bool,
    const ADDR: u8,
>(
    simd: S,
    req: *mut TexWaveRequest,
) {
    let r = &mut *req;
    if r.img.is_null() || r.samp.is_null() {
        fill_wave_default(req);
        return;
    }
    let img = &*r.img;
    if img.ptr.is_null() {
        fill_wave_default(req);
        return;
    }
    let samp = &*r.samp;
    let Some((base_ptr, mw, mh, stride)) = wave_level_info(img, 0, 0) else {
        fill_wave_default(req);
        return;
    };
    let au = samp.address_u;
    let av = samp.address_v;
    let border_u32 = if ADDR == ADDR_CLAMP_BORDER {
        wave_border_u32_standard(samp.border_color)
    } else {
        0
    };
    let n_lanes = (r.lane_count as usize).min(64);
    let qmask = r.active_quad_mask;
    let out_r = r.data[0].as_mut_ptr();
    let out_g = r.data[1].as_mut_ptr();
    let out_b = r.data[2].as_mut_ptr();
    let out_a = r.data[3].as_mut_ptr();
    if ADDR == ADDR_REPEAT && (mw & (mw - 1)) == 0 && (mh & (mh - 1)) == 0 {
        run_single_level_wave::<S, F, LINEAR, ADDR_REPEAT, true>(
            simd, base_ptr, mw, mh, stride, au, av, 0, out_r, out_g, out_r, out_g, out_b, out_a,
            n_lanes, qmask,
        );
    } else {
        run_single_level_wave::<S, F, LINEAR, ADDR, false>(
            simd, base_ptr, mw, mh, stride, au, av, border_u32, out_r, out_g, out_r, out_g, out_b,
            out_a, n_lanes, qmask,
        );
    }
    crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveSimd);
}

#[inline(always)]
unsafe fn fill_oob_quad(
    img: &DescriptorImageBinding,
    out_r: *mut f32,
    out_g: *mut f32,
    out_b: *mut f32,
    out_a: *mut f32,
    base: usize,
) {
    let c = robust_oob_texel(img, false);
    for l in 0..4 {
        *out_r.add(base + l) = c[0];
        *out_g.add(base + l) = c[1];
        *out_b.add(base + l) = c[2];
        *out_a.add(base + l) = c[3];
    }
}

#[inline(always)]
unsafe fn fill_oob_lanes(
    img: &DescriptorImageBinding,
    out_r: *mut f32,
    out_g: *mut f32,
    out_b: *mut f32,
    out_a: *mut f32,
    valid_qmask: u16,
) {
    let mut rem = valid_qmask;
    while rem != 0 {
        let q = rem.trailing_zeros() as usize;
        rem &= rem - 1;
        fill_oob_quad(img, out_r, out_g, out_b, out_a, q * 4);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_mipmapped_wave<
    S: Simd,
    F: WaveTexelFormat<S>,
    const MIP_LINEAR: bool,
    const ADDR: u8,
>(
    simd: S,
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    layer: u32,
    u_ptr: *const f32,
    v_ptr: *const f32,
    out_r: *mut f32,
    out_g: *mut f32,
    out_b: *mut f32,
    out_a: *mut f32,
    n_lanes: usize,
    qmask: u16,
    plan: &WaveLodPlan,
) {
    let au = samp.address_u;
    let av = samp.address_v;
    let border_u32 = if ADDR == ADDR_CLAMP_BORDER {
        wave_border_u32_standard(samp.border_color)
    } else {
        0
    };
    let n_quads = n_lanes >> 2;
    let valid_qmask = if n_quads >= 16 {
        qmask
    } else {
        qmask & (((1u32 << n_quads) - 1) as u16)
    };

    if plan.uniform && (!MIP_LINEAR || !plan.any_blend) {
        let Some((bp, mw, mh, st)) = wave_level_info(img, plan.u_m0, layer) else {
            fill_oob_lanes(img, out_r, out_g, out_b, out_a, valid_qmask);
            return;
        };
        let pow2 = ADDR == ADDR_REPEAT && (mw & (mw - 1)) == 0 && (mh & (mh - 1)) == 0;
        match (plan.u_lin, pow2) {
            (true, true) => run_single_level_wave::<S, F, true, ADDR_REPEAT, true>(
                simd,
                bp,
                mw,
                mh,
                st,
                au,
                av,
                0,
                u_ptr,
                v_ptr,
                out_r,
                out_g,
                out_b,
                out_a,
                n_lanes,
                valid_qmask,
            ),
            (true, false) => run_single_level_wave::<S, F, true, ADDR, false>(
                simd,
                bp,
                mw,
                mh,
                st,
                au,
                av,
                border_u32,
                u_ptr,
                v_ptr,
                out_r,
                out_g,
                out_b,
                out_a,
                n_lanes,
                valid_qmask,
            ),
            (false, true) => run_single_level_wave::<S, F, false, ADDR_REPEAT, true>(
                simd,
                bp,
                mw,
                mh,
                st,
                au,
                av,
                0,
                u_ptr,
                v_ptr,
                out_r,
                out_g,
                out_b,
                out_a,
                n_lanes,
                valid_qmask,
            ),
            (false, false) => run_single_level_wave::<S, F, false, ADDR, false>(
                simd,
                bp,
                mw,
                mh,
                st,
                au,
                av,
                border_u32,
                u_ptr,
                v_ptr,
                out_r,
                out_g,
                out_b,
                out_a,
                n_lanes,
                valid_qmask,
            ),
        }
        return;
    }

    let w = S::f32s::LEN;
    let qpv = w >> 2;
    let full = ((1u32 << qpv) - 1) as u16;

    if plan.uniform {
        let lvl0 = wave_level_info(img, plan.u_m0, layer);
        let lvl1 = wave_level_info(img, plan.u_m1, layer);
        if lvl0.is_none() && lvl1.is_none() {
            fill_oob_lanes(img, out_r, out_g, out_b, out_a, valid_qmask);
            return;
        }
        let oob_vec = || {
            let c = robust_oob_texel(img, false);
            [
                S::f32s::splat(simd, c[0]),
                S::f32s::splat(simd, c[1]),
                S::f32s::splat(simd, c[2]),
                S::f32s::splat(simd, c[3]),
            ]
        };
        let pow2 = ADDR == ADDR_REPEAT
            && lvl0.is_none_or(|(_, mw, mh, _)| (mw & (mw - 1)) == 0 && (mh & (mh - 1)) == 0)
            && lvl1.is_none_or(|(_, mw, mh, _)| (mw & (mw - 1)) == 0 && (mh & (mh - 1)) == 0);
        macro_rules! trilinear_loop {
            ($lin:expr, $addr:expr, $p2:expr) => {{
                let mut base = 0usize;
                let mut q = 0usize;
                let mut rem = valid_qmask;
                let oob = if lvl0.is_none() || lvl1.is_none() {
                    Some(oob_vec())
                } else {
                    None
                };
                while base < n_lanes {
                    let bits = rem & full;
                    rem >>= qpv;
                    if bits != 0 {
                        let (uv, vv) = load_uv_chunk(simd, u_ptr, v_ptr, base, bits, full);
                        let c0 = match lvl0 {
                            Some((bp0, mw0, mh0, st0)) => {
                                sample_level_vec::<S, F, $lin, $addr, $p2>(
                                    simd, bp0, mw0, mh0, st0, au, av, border_u32, uv, vv,
                                )
                            }
                            None => oob.unwrap(),
                        };
                        let c1 = match lvl1 {
                            Some((bp1, mw1, mh1, st1)) => {
                                sample_level_vec::<S, F, $lin, $addr, $p2>(
                                    simd, bp1, mw1, mh1, st1, au, av, border_u32, uv, vv,
                                )
                            }
                            None => oob.unwrap(),
                        };
                        let tv = if qpv == 1 {
                            S::f32s::splat(simd, plan.frac[q])
                        } else {
                            let mut tb = [0.0f32; 16];
                            for k in 0..qpv {
                                let fq = plan.frac[(q + k).min(15)];
                                tb[k * 4] = fq;
                                tb[k * 4 + 1] = fq;
                                tb[k * 4 + 2] = fq;
                                tb[k * 4 + 3] = fq;
                            }
                            S::f32s::from_slice(simd, &tb[..w])
                        };
                        let out = [
                            (c1[0] - c0[0]).mul_add(tv, c0[0]),
                            (c1[1] - c0[1]).mul_add(tv, c0[1]),
                            (c1[2] - c0[2]).mul_add(tv, c0[2]),
                            (c1[3] - c0[3]).mul_add(tv, c0[3]),
                        ];
                        store_rgba_chunk::<S>(out_r, out_g, out_b, out_a, base, bits, full, out);
                    }
                    base += w;
                    q += qpv;
                }
            }};
        }
        match (plan.u_lin, pow2) {
            (true, true) => trilinear_loop!(true, ADDR_REPEAT, true),
            (true, false) => trilinear_loop!(true, ADDR, false),
            (false, true) => trilinear_loop!(false, ADDR_REPEAT, true),
            (false, false) => trilinear_loop!(false, ADDR, false),
        }
        return;
    }

    // Divergent mip levels within the 8×8 wave: process each active 2×2 quad.
    if F::HAS_QUAD4_FAST {
        let oob_c = robust_oob_texel(img, false);
        let oob4 = [
            f32x4::splat(simd, oob_c[0]),
            f32x4::splat(simd, oob_c[1]),
            f32x4::splat(simd, oob_c[2]),
            f32x4::splat(simd, oob_c[3]),
        ];
        let mut rem = valid_qmask;
        while rem != 0 {
            let q = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            let b = q * 4;
            let uv4 = f32x4::from_slice(simd, core::slice::from_raw_parts(u_ptr.add(b), 4));
            let vv4 = f32x4::from_slice(simd, core::slice::from_raw_parts(v_ptr.add(b), 4));
            let blend_mips = MIP_LINEAR && plan.m0[q] != plan.m1[q];
            let lvl0 = wave_level_info(img, plan.m0[q], layer);
            let lvl1 = if blend_mips {
                wave_level_info(img, plan.m1[q], layer)
            } else {
                lvl0
            };
            if lvl0.is_none() && lvl1.is_none() {
                fill_oob_quad(img, out_r, out_g, out_b, out_a, b);
                continue;
            }
            let c0 = match lvl0 {
                Some((bp0, mw0, mh0, st0)) => {
                    if plan.lin[q] {
                        F::sample_quad4::<true, ADDR, false>(
                            simd, bp0, mw0, mh0, st0, au, av, border_u32, uv4, vv4,
                        )
                    } else {
                        F::sample_quad4::<false, ADDR, false>(
                            simd, bp0, mw0, mh0, st0, au, av, border_u32, uv4, vv4,
                        )
                    }
                }
                None => oob4,
            };
            let res = if blend_mips {
                let c1 = match lvl1 {
                    Some((bp1, mw1, mh1, st1)) => {
                        if plan.lin[q] {
                            F::sample_quad4::<true, ADDR, false>(
                                simd, bp1, mw1, mh1, st1, au, av, border_u32, uv4, vv4,
                            )
                        } else {
                            F::sample_quad4::<false, ADDR, false>(
                                simd, bp1, mw1, mh1, st1, au, av, border_u32, uv4, vv4,
                            )
                        }
                    }
                    None => oob4,
                };
                let tv = f32x4::splat(simd, plan.frac[q]);
                [
                    (c1[0] - c0[0]).mul_add(tv, c0[0]),
                    (c1[1] - c0[1]).mul_add(tv, c0[1]),
                    (c1[2] - c0[2]).mul_add(tv, c0[2]),
                    (c1[3] - c0[3]).mul_add(tv, c0[3]),
                ]
            } else {
                c0
            };
            res[0].store_slice(core::slice::from_raw_parts_mut(out_r.add(b), 4));
            res[1].store_slice(core::slice::from_raw_parts_mut(out_g.add(b), 4));
            res[2].store_slice(core::slice::from_raw_parts_mut(out_b.add(b), 4));
            res[3].store_slice(core::slice::from_raw_parts_mut(out_a.add(b), 4));
        }
        return;
    }

    let oob_c = robust_oob_texel(img, false);
    let oob_v = [
        S::f32s::splat(simd, oob_c[0]),
        S::f32s::splat(simd, oob_c[1]),
        S::f32s::splat(simd, oob_c[2]),
        S::f32s::splat(simd, oob_c[3]),
    ];
    let mut u_rep = [0.0f32; 16];
    let mut v_rep = [0.0f32; 16];
    let mut tmp = [[0.0f32; 16]; 4];
    let mut rem = valid_qmask;
    while rem != 0 {
        let q = rem.trailing_zeros() as usize;
        rem &= rem - 1;
        let b = q * 4;
        for k in 0..qpv {
            core::ptr::copy_nonoverlapping(u_ptr.add(b), u_rep.as_mut_ptr().add(k * 4), 4);
            core::ptr::copy_nonoverlapping(v_ptr.add(b), v_rep.as_mut_ptr().add(k * 4), 4);
        }
        let uv = S::f32s::from_slice(simd, &u_rep[..w]);
        let vv = S::f32s::from_slice(simd, &v_rep[..w]);
        let blend_mips = MIP_LINEAR && plan.m0[q] != plan.m1[q];
        let lvl0 = wave_level_info(img, plan.m0[q], layer);
        let lvl1 = if blend_mips {
            wave_level_info(img, plan.m1[q], layer)
        } else {
            lvl0
        };
        if lvl0.is_none() && lvl1.is_none() {
            fill_oob_quad(img, out_r, out_g, out_b, out_a, b);
            continue;
        }
        let c0 = match lvl0 {
            Some((bp0, mw0, mh0, st0)) => {
                if plan.lin[q] {
                    sample_level_vec::<S, F, true, ADDR, false>(
                        simd, bp0, mw0, mh0, st0, au, av, border_u32, uv, vv,
                    )
                } else {
                    sample_level_vec::<S, F, false, ADDR, false>(
                        simd, bp0, mw0, mh0, st0, au, av, border_u32, uv, vv,
                    )
                }
            }
            None => oob_v,
        };
        let res = if blend_mips {
            let c1 = match lvl1 {
                Some((bp1, mw1, mh1, st1)) => {
                    if plan.lin[q] {
                        sample_level_vec::<S, F, true, ADDR, false>(
                            simd, bp1, mw1, mh1, st1, au, av, border_u32, uv, vv,
                        )
                    } else {
                        sample_level_vec::<S, F, false, ADDR, false>(
                            simd, bp1, mw1, mh1, st1, au, av, border_u32, uv, vv,
                        )
                    }
                }
                None => oob_v,
            };
            let tv = S::f32s::splat(simd, plan.frac[q]);
            [
                (c1[0] - c0[0]).mul_add(tv, c0[0]),
                (c1[1] - c0[1]).mul_add(tv, c0[1]),
                (c1[2] - c0[2]).mul_add(tv, c0[2]),
                (c1[3] - c0[3]).mul_add(tv, c0[3]),
            ]
        } else {
            c0
        };
        for c in 0..4 {
            res[c].store_slice(&mut tmp[c][..w]);
        }
        core::ptr::copy_nonoverlapping(tmp[0].as_ptr(), out_r.add(b), 4);
        core::ptr::copy_nonoverlapping(tmp[1].as_ptr(), out_g.add(b), 4);
        core::ptr::copy_nonoverlapping(tmp[2].as_ptr(), out_b.add(b), 4);
        core::ptr::copy_nonoverlapping(tmp[3].as_ptr(), out_a.add(b), 4);
    }
}

/// Width-generic `fearless_simd` nearest-mipmap LOD resolver for an 8×8 wave (16 2×2 quads).
/// Uses 4 `deinterleave` transposes to evaluate `W` quads at a time (8 quads/vec on AVX2,
/// 4 on NEON/SSE, 16 on AVX-512) with zero branches and bit-exact IEEE-754 exponent shift.
#[inline(always)]
unsafe fn resolve_nearest_mip_fast_simd<S: Simd>(
    simd: S,
    img: &DescriptorImageBinding,
    u_ptr: *const f32,
    v_ptr: *const f32,
    valid_qmask: u16,
    max_mip_idx: u32,
) -> NearestMipFast {
    if max_mip_idx == 0 {
        return NearestMipFast::Uniform(0);
    }
    if valid_qmask.count_ones() <= 2 {
        return resolve_nearest_mip_fast(img, u_ptr, v_ptr, valid_qmask, max_mip_idx);
    }
    let w = S::f32s::LEN;
    let base_w_v = S::f32s::splat(simd, mip_dim(img.width, img.base_mip as u32) as f32);
    let base_h_v = S::f32s::splat(simd, mip_dim(img.height, img.base_mip as u32) as f32);
    let one_f = S::f32s::splat(simd, 1.0);
    let one_u = S::u32s::splat(simd, 1);
    let c126_u = S::u32s::splat(simd, 126);
    let max_mip_i = S::i32s::splat(simd, max_mip_idx as i32);

    let chunk_mask = if w >= 16 {
        0xFFFFu16
    } else {
        ((1u32 << w) - 1) as u16
    };
    let mut vmin = S::i32s::splat(simd, i32::MAX);
    let mut vmax = S::i32s::splat(simd, 0);
    let mut m_buf = [0i32; 16];

    let mut q_base = 0usize;
    while q_base < 16 {
        let mc = (valid_qmask >> q_base) & chunk_mask;
        if mc != 0 {
            let l_base = q_base * 4;
            let u0 = S::f32s::from_slice(simd, core::slice::from_raw_parts(u_ptr.add(l_base), w));
            let u1 =
                S::f32s::from_slice(simd, core::slice::from_raw_parts(u_ptr.add(l_base + w), w));
            let u2 = S::f32s::from_slice(
                simd,
                core::slice::from_raw_parts(u_ptr.add(l_base + w * 2), w),
            );
            let u3 = S::f32s::from_slice(
                simd,
                core::slice::from_raw_parts(u_ptr.add(l_base + w * 3), w),
            );
            let (uev0, uod0) = u0.deinterleave(u1);
            let (uev1, uod1) = u2.deinterleave(u3);
            let (u_tl, u_bl) = uev0.deinterleave(uev1);
            let (u_tr, _) = uod0.deinterleave(uod1);

            let v0 = S::f32s::from_slice(simd, core::slice::from_raw_parts(v_ptr.add(l_base), w));
            let v1 =
                S::f32s::from_slice(simd, core::slice::from_raw_parts(v_ptr.add(l_base + w), w));
            let v2 = S::f32s::from_slice(
                simd,
                core::slice::from_raw_parts(v_ptr.add(l_base + w * 2), w),
            );
            let v3 = S::f32s::from_slice(
                simd,
                core::slice::from_raw_parts(v_ptr.add(l_base + w * 3), w),
            );
            let (vev0, vod0) = v0.deinterleave(v1);
            let (vev1, vod1) = v2.deinterleave(v3);
            let (v_tl, v_bl) = vev0.deinterleave(vev1);
            let (v_tr, _) = vod0.deinterleave(vod1);

            let dudx = (u_tr - u_tl) * base_w_v;
            let dudy = (u_bl - u_tl) * base_w_v;
            let dvdx = (v_tr - v_tl) * base_h_v;
            let dvdy = (v_bl - v_tl) * base_h_v;
            let rho2_x = dudx.mul_add(dudx, dvdx * dvdx);
            let rho2_y = dudy.mul_add(dudy, dvdy * dvdy);
            let rho2 = rho2_x.max_precise(rho2_y).max_precise(one_f);
            let bits = rho2.bitcast::<S::u32s>() - one_u;
            let exp = (bits >> 23) - c126_u;
            let mips = (exp >> 1).bitcast::<S::i32s>().min(max_mip_i);
            mips.store_slice(&mut m_buf[q_base..q_base + w]);
            if mc == chunk_mask {
                vmin = vmin.min(mips);
                vmax = vmax.max(mips);
            } else {
                let lm = S::mask32s::from_bitmask(simd, mc as u64);
                vmin = lm.select(vmin.min(mips), vmin);
                vmax = lm.select(vmax.max(mips), vmax);
            }
        }
        q_base += w;
    }

    let mn = vmin.reduce_min();
    let mx = vmax.reduce_max();
    if mn == mx {
        NearestMipFast::Uniform(mn as u32)
    } else {
        let mut m0_arr = [0u8; 16];
        for q in 0..16 {
            m0_arr[q] = m_buf[q] as u8;
        }
        NearestMipFast::Divergent(m0_arr)
    }
}

#[inline(always)]
unsafe fn sample_mip_wave_impl<
    S: Simd,
    F: WaveTexelFormat<S>,
    const MIP_LINEAR: bool,
    const ADDR: u8,
>(
    simd: S,
    req: *mut TexWaveRequest,
) {
    let r = &mut *req;
    if r.img.is_null() || r.samp.is_null() {
        fill_wave_default(req);
        return;
    }
    let img = &*r.img;
    if img.ptr.is_null() {
        fill_wave_default(req);
        return;
    }
    let samp = &*r.samp;
    let n_lanes = (r.lane_count as usize).min(64);
    let qmask = r.active_quad_mask;
    let n_quads = n_lanes >> 2;
    let valid_qmask = if n_quads >= 16 {
        qmask
    } else {
        qmask & (((1u32 << n_quads) - 1) as u16)
    };
    if valid_qmask == 0 {
        return;
    }
    let out_r = r.data[0].as_mut_ptr();
    let out_g = r.data[1].as_mut_ptr();
    let out_b = r.data[2].as_mut_ptr();
    let out_a = r.data[3].as_mut_ptr();
    let mag_lin = samp.mag_filter == VK_FILTER_LINEAR;
    let min_lin = samp.min_filter == VK_FILTER_LINEAR;

    // Zero-copy fast path for standard nearest-mipmap filtering (GL_LINEAR_MIPMAP_NEAREST /
    // GL_NEAREST_MIPMAP_NEAREST): skips allocating/zeroing/copying the 208-byte `WaveLodPlan`.
    let max_mip_idx = (img.mip_count as u32).max(1) - 1;
    if !MIP_LINEAR
        && mag_lin == min_lin
        && (r.flags & (SAMPLE_FLAG_EXPLICIT_LOD | SAMPLE_FLAG_BIAS)) == 0
        && samp.mip_lod_bias == 0.0
        && samp.min_lod <= 0.0
        && samp.max_lod >= (max_mip_idx as f32)
    {
        let au = samp.address_u;
        let av = samp.address_v;
        let border_u32 = if ADDR == ADDR_CLAMP_BORDER {
            wave_border_u32_standard(samp.border_color)
        } else {
            0
        };
        match resolve_nearest_mip_fast_simd(simd, img, out_r, out_g, valid_qmask, max_mip_idx) {
            NearestMipFast::Uniform(m0) => {
                if let Some((bp, mw, mh, st)) = wave_level_info(img, m0, 0) {
                    let pow2 = ADDR == ADDR_REPEAT && (mw & (mw - 1)) == 0 && (mh & (mh - 1)) == 0;
                    if mag_lin {
                        if pow2 {
                            run_single_level_wave::<S, F, true, ADDR_REPEAT, true>(
                                simd,
                                bp,
                                mw,
                                mh,
                                st,
                                au,
                                av,
                                0,
                                out_r,
                                out_g,
                                out_r,
                                out_g,
                                out_b,
                                out_a,
                                n_lanes,
                                valid_qmask,
                            );
                        } else {
                            run_single_level_wave::<S, F, true, ADDR, false>(
                                simd,
                                bp,
                                mw,
                                mh,
                                st,
                                au,
                                av,
                                border_u32,
                                out_r,
                                out_g,
                                out_r,
                                out_g,
                                out_b,
                                out_a,
                                n_lanes,
                                valid_qmask,
                            );
                        }
                    } else if pow2 {
                        run_single_level_wave::<S, F, false, ADDR_REPEAT, true>(
                            simd,
                            bp,
                            mw,
                            mh,
                            st,
                            au,
                            av,
                            0,
                            out_r,
                            out_g,
                            out_r,
                            out_g,
                            out_b,
                            out_a,
                            n_lanes,
                            valid_qmask,
                        );
                    } else {
                        run_single_level_wave::<S, F, false, ADDR, false>(
                            simd,
                            bp,
                            mw,
                            mh,
                            st,
                            au,
                            av,
                            border_u32,
                            out_r,
                            out_g,
                            out_r,
                            out_g,
                            out_b,
                            out_a,
                            n_lanes,
                            valid_qmask,
                        );
                    }
                } else {
                    fill_oob_lanes(img, out_r, out_g, out_b, out_a, valid_qmask);
                }
                crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveSimd);
                return;
            }
            NearestMipFast::Divergent(m0_arr) if F::HAS_QUAD4_FAST => {
                let mut rem = valid_qmask;
                while rem != 0 {
                    let q = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    let b = q * 4;
                    let Some((bp, mw, mh, st)) = wave_level_info(img, m0_arr[q] as u32, 0) else {
                        fill_oob_quad(img, out_r, out_g, out_b, out_a, b);
                        continue;
                    };
                    let uv4 = f32x4::from_slice(simd, core::slice::from_raw_parts(out_r.add(b), 4));
                    let vv4 = f32x4::from_slice(simd, core::slice::from_raw_parts(out_g.add(b), 4));
                    let pow2 = ADDR == ADDR_REPEAT && (mw & (mw - 1)) == 0 && (mh & (mh - 1)) == 0;
                    let c0 = match (mag_lin, pow2) {
                        (true, true) => F::sample_quad4::<true, ADDR_REPEAT, true>(
                            simd, bp, mw, mh, st, au, av, 0, uv4, vv4,
                        ),
                        (true, false) => F::sample_quad4::<true, ADDR, false>(
                            simd, bp, mw, mh, st, au, av, border_u32, uv4, vv4,
                        ),
                        (false, true) => F::sample_quad4::<false, ADDR_REPEAT, true>(
                            simd, bp, mw, mh, st, au, av, 0, uv4, vv4,
                        ),
                        (false, false) => F::sample_quad4::<false, ADDR, false>(
                            simd, bp, mw, mh, st, au, av, border_u32, uv4, vv4,
                        ),
                    };
                    c0[0].store_slice(core::slice::from_raw_parts_mut(out_r.add(b), 4));
                    c0[1].store_slice(core::slice::from_raw_parts_mut(out_g.add(b), 4));
                    c0[2].store_slice(core::slice::from_raw_parts_mut(out_b.add(b), 4));
                    c0[3].store_slice(core::slice::from_raw_parts_mut(out_a.add(b), 4));
                }
                crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveSimd);
                return;
            }
            NearestMipFast::Divergent(_) => {}
        }
    }

    sample_mip_wave_general::<S, F, MIP_LINEAR, ADDR>(
        simd, req, img, samp, n_lanes, qmask, out_r, out_g, out_b, out_a, mag_lin, min_lin,
    );
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn sample_mip_wave_general<
    S: Simd,
    F: WaveTexelFormat<S>,
    const MIP_LINEAR: bool,
    const ADDR: u8,
>(
    simd: S,
    req: *mut TexWaveRequest,
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    n_lanes: usize,
    qmask: u16,
    out_r: *mut f32,
    out_g: *mut f32,
    out_b: *mut f32,
    out_a: *mut f32,
    mag_lin: bool,
    min_lin: bool,
) {
    // Re-enter target-feature vectorization across the `#[inline(never)]` boundary so
    // trilinear and general mipmapped waves compile with full AVX2/FMA/NEON codegen.
    simd.vectorize(
        #[inline(always)]
        move || {
            let r = &*req;
            let plan = match resolve_wave_lod_for_req(
                img,
                samp,
                r.flags,
                r.lod_offset,
                out_r,
                out_g,
                out_a,
                n_lanes,
                qmask,
                MIP_LINEAR,
                mag_lin,
                min_lin,
            ) {
                Ok(Some(p)) => p,
                Ok(None) => return,
                Err(()) => {
                    sample_wave_fallback_nonuniform(req);
                    return;
                }
            };
            run_mipmapped_wave::<S, F, MIP_LINEAR, ADDR>(
                simd, img, samp, 0, out_r, out_g, out_r, out_g, out_b, out_a, n_lanes, qmask, &plan,
            );
            crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveSimd);
        },
    );
}

#[inline(always)]
unsafe fn sample_generic_fmt_wave_impl<S: Simd, F: WaveTexelFormat<S>>(
    simd: S,
    req: *mut TexWaveRequest,
) {
    let r = &mut *req;
    if r.img.is_null() || r.samp.is_null() {
        fill_wave_default(req);
        return;
    }
    let img = &*r.img;
    if img.ptr.is_null() {
        fill_wave_default(req);
        return;
    }
    let samp = &*r.samp;
    let n_lanes = (r.lane_count as usize).min(64);
    let qmask = r.active_quad_mask;
    let out_r = r.data[0].as_mut_ptr();
    let out_g = r.data[1].as_mut_ptr();
    let out_b = r.data[2].as_mut_ptr();
    let out_a = r.data[3].as_mut_ptr();
    let mip_lin = samp.mipmap_mode == VK_SAMPLER_MIPMAP_MODE_LINEAR;
    let mag_lin = samp.mag_filter == VK_FILTER_LINEAR;
    let min_lin = samp.min_filter == VK_FILTER_LINEAR;
    let plan = match resolve_wave_lod_for_req(
        img,
        samp,
        r.flags,
        r.lod_offset,
        out_r,
        out_g,
        out_a,
        n_lanes,
        qmask,
        mip_lin,
        mag_lin,
        min_lin,
    ) {
        Ok(Some(p)) => p,
        Ok(None) => return,
        Err(()) => {
            sample_wave_fallback_nonuniform(req);
            return;
        }
    };
    if mip_lin {
        run_mipmapped_wave::<S, F, true, ADDR_GENERAL>(
            simd, img, samp, 0, out_r, out_g, out_r, out_g, out_b, out_a, n_lanes, qmask, &plan,
        );
    } else {
        run_mipmapped_wave::<S, F, false, ADDR_GENERAL>(
            simd, img, samp, 0, out_r, out_g, out_r, out_g, out_b, out_a, n_lanes, qmask, &plan,
        );
    }
    crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveSimd);
}

// ============================================================================
// Cubemap Uniform-Face Wave Projection & Sampling
// ============================================================================

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn project_cube_wave_uniform_face<S: Simd>(
    simd: S,
    x_ptr: *const f32,
    y_ptr: *const f32,
    z_ptr: *const f32,
    n_lanes: usize,
    qmask: u16,
    max_layer: u32,
    cu: *mut f32,
    cv: *mut f32,
) -> Option<u32> {
    let w = S::f32s::LEN;
    let qpv = w >> 2;
    let full = ((1u32 << qpv) - 1) as u16;
    let zero = S::f32s::splat(simd, 0.0);
    let half = S::f32s::splat(simd, 0.5);
    let eps = S::f32s::splat(simd, 1e-20);
    let c0 = S::u32s::splat(simd, 0);
    let c1 = S::u32s::splat(simd, 1);
    let c2 = S::u32s::splat(simd, 2);
    let c3 = S::u32s::splat(simd, 3);
    let c4 = S::u32s::splat(simd, 4);
    let c5 = S::u32s::splat(simd, 5);
    let max_layer_v = S::u32s::splat(simd, max_layer);

    let n_quads = n_lanes >> 2;
    let valid_qmask = if n_quads >= 16 {
        qmask
    } else {
        qmask & (((1u32 << n_quads) - 1) as u16)
    };
    let mut common_face = u32::MAX;
    let mut common_v = c0;
    let mut base = 0usize;
    let mut rem = valid_qmask;
    while base < n_lanes {
        let bits = rem & full;
        rem >>= qpv;
        if bits != 0 {
            let (rx, ry, rz) = if bits == full {
                (
                    S::f32s::from_slice(simd, core::slice::from_raw_parts(x_ptr.add(base), w)),
                    S::f32s::from_slice(simd, core::slice::from_raw_parts(y_ptr.add(base), w)),
                    S::f32s::from_slice(simd, core::slice::from_raw_parts(z_ptr.add(base), w)),
                )
            } else {
                let first_q = bits.trailing_zeros() as usize;
                let mut xb = [0.0f32; 16];
                let mut yb = [0.0f32; 16];
                let mut zb = [0.0f32; 16];
                for k in 0..qpv {
                    let src_q = if (bits & (1u16 << k)) != 0 {
                        k
                    } else {
                        first_q
                    };
                    let src = base + src_q * 4;
                    let dst = k * 4;
                    core::ptr::copy_nonoverlapping(x_ptr.add(src), xb.as_mut_ptr().add(dst), 4);
                    core::ptr::copy_nonoverlapping(y_ptr.add(src), yb.as_mut_ptr().add(dst), 4);
                    core::ptr::copy_nonoverlapping(z_ptr.add(src), zb.as_mut_ptr().add(dst), 4);
                }
                (
                    S::f32s::from_slice(simd, &xb[..w]),
                    S::f32s::from_slice(simd, &yb[..w]),
                    S::f32s::from_slice(simd, &zb[..w]),
                )
            };
            let ax = rx.abs();
            let ay = ry.abs();
            let az = rz.abs();
            let nrx = -rx;
            let nry = -ry;
            let nrz = -rz;

            let is_x = ax.simd_ge(ay) & ax.simd_ge(az);
            let is_y = (!is_x) & ay.simd_ge(ax) & ay.simd_ge(az);
            let x_pos = rx.simd_ge(zero);
            let y_pos = ry.simd_ge(zero);
            let z_pos = rz.simd_ge(zero);

            let sc_x = x_pos.select(nrz, rz);
            let tc_y = y_pos.select(rz, nrz);
            let sc_z = z_pos.select(rx, nrx);

            let sc = is_x.select(sc_x, is_y.select(rx, sc_z));
            let tc = is_y.select(tc_y, nry);
            let ma = is_x.select(ax, is_y.select(ay, az));

            let fx = x_pos.select(c0, c1);
            let fy = y_pos.select(c2, c3);
            let fz = z_pos.select(c4, c5);
            let face = is_x.select(fx, is_y.select(fy, fz));
            let layer_v = face.min(max_layer_v);

            if common_face == u32::MAX {
                let mut lbuf = [0u32; 16];
                layer_v.store_slice(&mut lbuf[..w]);
                common_face = lbuf[0];
                common_v = S::u32s::splat(simd, common_face);
            }
            if !layer_v.simd_eq(common_v).all_true() {
                return None;
            }
            let valid_ma = ma.simd_gt(eps);
            let inv_ma = valid_ma.select(half / ma, zero);
            let u_out = sc.mul_add(inv_ma, half);
            let v_out = tc.mul_add(inv_ma, half);
            u_out.store_slice(core::slice::from_raw_parts_mut(cu.add(base), w));
            v_out.store_slice(core::slice::from_raw_parts_mut(cv.add(base), w));
        }
        base += w;
    }
    Some(common_face)
}

#[inline(always)]
unsafe fn sample_cube_wave_impl<S: Simd, F: WaveTexelFormat<S>, const MIP_LINEAR: bool>(
    simd: S,
    req: *mut TexWaveRequest,
) {
    let r = &mut *req;
    if r.img.is_null() || r.samp.is_null() {
        fill_wave_default(req);
        return;
    }
    let img = &*r.img;
    if img.ptr.is_null() {
        fill_wave_default(req);
        return;
    }
    let samp = &*r.samp;
    let n_lanes = (r.lane_count as usize).min(64);
    let qmask = r.active_quad_mask;
    let max_layer = (img.layer_count as u32).max(1) - 1;
    let mut cu = [0.0f32; 64];
    let mut cv = [0.0f32; 64];
    let Some(common_face) = project_cube_wave_uniform_face(
        simd,
        r.data[0].as_ptr(),
        r.data[1].as_ptr(),
        r.data[2].as_ptr(),
        n_lanes,
        qmask,
        max_layer,
        cu.as_mut_ptr(),
        cv.as_mut_ptr(),
    ) else {
        sample_wave_fallback_nonuniform(req);
        return;
    };
    if common_face == u32::MAX {
        return;
    }
    let mag_lin = samp.mag_filter == VK_FILTER_LINEAR;
    let min_lin = samp.min_filter == VK_FILTER_LINEAR;
    let plan = match resolve_wave_lod_for_req(
        img,
        samp,
        r.flags,
        r.lod_offset,
        cu.as_ptr(),
        cv.as_ptr(),
        r.data[3].as_ptr(),
        n_lanes,
        qmask,
        MIP_LINEAR,
        mag_lin,
        min_lin,
    ) {
        Ok(Some(p)) => p,
        Ok(None) => return,
        Err(()) => {
            sample_wave_fallback_nonuniform(req);
            return;
        }
    };
    if !plan.uniform {
        sample_wave_fallback_nonuniform(req);
        return;
    }
    if plan.u_lin {
        let max_mip_used = if MIP_LINEAR && plan.any_blend {
            plan.u_m0.max(plan.u_m1)
        } else {
            plan.u_m0
        };
        let Some((_, mw, mh, _)) = wave_level_info(img, max_mip_used, common_face) else {
            sample_wave_fallback_nonuniform(req);
            return;
        };
        if !cube_wave_all_interior(cu.as_ptr(), cv.as_ptr(), n_lanes, qmask, mw.min(mh)) {
            sample_wave_fallback_nonuniform(req);
            return;
        }
    }
    run_mipmapped_wave::<S, F, MIP_LINEAR, ADDR_CLAMP>(
        simd,
        img,
        samp,
        common_face,
        cu.as_ptr(),
        cv.as_ptr(),
        r.data[0].as_mut_ptr(),
        r.data[1].as_mut_ptr(),
        r.data[2].as_mut_ptr(),
        r.data[3].as_mut_ptr(),
        n_lanes,
        qmask,
        &plan,
    );
    crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveSimd);
}

// ============================================================================
// 64 KiB Tile-Cached RO External RGBA8/BGRA8 Wave Sampler (Portable SIMD)
// ============================================================================

#[inline(always)]
fn hmin_hmax_u32<S: Simd>(min_v: S::u32s, max_v: S::u32s) -> (u32, u32) {
    let w = S::u32s::LEN;
    let mut mn = [0u32; 16];
    let mut mx = [0u32; 16];
    min_v.store_slice(&mut mn[..w]);
    max_v.store_slice(&mut mx[..w]);
    let mut lo = u32::MAX;
    let mut hi = 0u32;
    for i in 0..w {
        lo = lo.min(mn[i]);
        hi = hi.max(mx[i]);
    }
    (lo, hi)
}

#[inline(always)]
fn decode_cached_nearest_vec<S: Simd, const BGRA: bool, const SRGB: bool>(
    simd: S,
    pv: S::u32s,
) -> [S::f32s; 4] {
    if SRGB {
        unpack_rgba8_srgb::<S, BGRA>(simd, pv)
    } else {
        let c = unpack_rgba8_unorm_raw::<S, BGRA>(simd, pv);
        let inv = 1.0f32 / 255.0;
        [c[0] * inv, c[1] * inv, c[2] * inv, c[3] * inv]
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn filter_cached_bilinear_vec<S: Simd, const BGRA: bool, const SRGB: bool>(
    simd: S,
    p00: S::u32s,
    p10: S::u32s,
    p01: S::u32s,
    p11: S::u32s,
    fx: S::f32s,
    fy: S::f32s,
) -> [S::f32s; 4] {
    if SRGB {
        let c00 = unpack_rgba8_srgb::<S, BGRA>(simd, p00);
        let c10 = unpack_rgba8_srgb::<S, BGRA>(simd, p10);
        let c01 = unpack_rgba8_srgb::<S, BGRA>(simd, p01);
        let c11 = unpack_rgba8_srgb::<S, BGRA>(simd, p11);
        bilerp_rgba::<S>(c00, c10, c01, c11, fx, fy)
    } else {
        let c00 = unpack_rgba8_unorm_raw::<S, BGRA>(simd, p00);
        let c10 = unpack_rgba8_unorm_raw::<S, BGRA>(simd, p10);
        let c01 = unpack_rgba8_unorm_raw::<S, BGRA>(simd, p01);
        let c11 = unpack_rgba8_unorm_raw::<S, BGRA>(simd, p11);
        let out = bilerp_rgba::<S>(c00, c10, c01, c11, fx, fy);
        let inv = 1.0f32 / 255.0;
        [out[0] * inv, out[1] * inv, out[2] * inv, out[3] * inv]
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn sample_wave_cached_rgba8_inner<
    S: Simd,
    const BGRA: bool,
    const SRGB: bool,
    const LINEAR: bool,
    const ADDR: u8,
    const POW2: bool,
>(
    simd: S,
    pool: &SharedCachePool,
    r: &mut TexWaveRequest,
    base_ptr: *const u8,
    mw: i32,
    mh: i32,
    stride: usize,
    au: u8,
    av: u8,
    n_lanes: usize,
    qmask: u16,
) {
    let w = S::f32s::LEN;
    let qpv = w >> 2;
    let full = ((1u32 << qpv) - 1) as u16;
    let zero_i = S::i32s::splat(simd, 0);
    let one_i = S::i32s::splat(simd, 1);
    let max_w_i = S::i32s::splat(simd, mw - 1);
    let max_h_i = S::i32s::splat(simd, mh - 1);
    let mw_v = S::f32s::splat(simd, mw as f32);
    let mh_v = S::f32s::splat(simd, mh as f32);
    let out_r = r.data[0].as_mut_ptr();
    let out_g = r.data[1].as_mut_ptr();
    let out_b = r.data[2].as_mut_ptr();
    let out_a = r.data[3].as_mut_ptr();

    if !LINEAR {
        let mut xs = [0i32; 64];
        let mut ys = [0i32; 64];
        let mut min_tx_v = S::u32s::splat(simd, u32::MAX);
        let mut max_tx_v = S::u32s::splat(simd, 0);
        let mut min_ty_v = S::u32s::splat(simd, u32::MAX);
        let mut max_ty_v = S::u32s::splat(simd, 0);
        let mut base = 0usize;
        let mut rem = qmask;
        while base < n_lanes {
            let bits = rem & full;
            rem >>= qpv;
            if bits != 0 {
                let (uv, vv) = load_uv_chunk(simd, out_r, out_g, base, bits, full);
                let ix = wrap_vec::<S, ADDR, POW2>(
                    simd,
                    floor_to_i32_sat(simd, (uv * mw_v).floor()),
                    mw,
                    au,
                    zero_i,
                    max_w_i,
                );
                let iy = wrap_vec::<S, ADDR, POW2>(
                    simd,
                    floor_to_i32_sat(simd, (vv * mh_v).floor()),
                    mh,
                    av,
                    zero_i,
                    max_h_i,
                );
                ix.store_slice(&mut xs[base..base + w]);
                iy.store_slice(&mut ys[base..base + w]);
                let tx = ix.bitcast::<S::u32s>() >> 7;
                let ty = iy.bitcast::<S::u32s>() >> 7;
                min_tx_v = min_tx_v.min(tx);
                max_tx_v = max_tx_v.max(tx);
                min_ty_v = min_ty_v.min(ty);
                max_ty_v = max_ty_v.max(ty);
            }
            base += w;
        }
        let (min_tx, max_tx) = hmin_hmax_u32::<S>(min_tx_v, max_tx_v);
        let (min_ty, max_ty) = hmin_hmax_u32::<S>(min_ty_v, max_ty_v);
        if min_tx == max_tx && min_ty == max_ty {
            if let Some(pin) =
                pool.lookup_or_fill_tile(base_ptr, mw as u32, mh as u32, stride, 4, min_tx, min_ty)
            {
                let p = pin.ptr as *const u32;
                let mut base = 0usize;
                let mut rem = qmask;
                while base < n_lanes {
                    let bits = rem & full;
                    rem >>= qpv;
                    if bits != 0 {
                        let mut raw = [0u32; 16];
                        for l in 0..w {
                            let idx = (((ys[base + l] & 127) as usize) << 7)
                                | ((xs[base + l] & 127) as usize);
                            raw[l] = *p.add(idx);
                        }
                        let pv = S::u32s::from_slice(simd, &raw[..w]);
                        let rgba = decode_cached_nearest_vec::<S, BGRA, SRGB>(simd, pv);
                        store_rgba_chunk::<S>(out_r, out_g, out_b, out_a, base, bits, full, rgba);
                    }
                    base += w;
                }
                return;
            }
        }
        let mut cur_pin: Option<TexTilePin<'_>> = None;
        let mut base = 0usize;
        let mut rem = qmask;
        while base < n_lanes {
            let bits = rem & full;
            rem >>= qpv;
            if bits != 0 {
                let mut raw = [0u32; 16];
                for l in 0..w {
                    if (bits & (1u16 << (l >> 2))) != 0 {
                        raw[l] = fetch_u32_rolling_tile(
                            pool,
                            &mut cur_pin,
                            base_ptr,
                            mw as u32,
                            mh as u32,
                            stride,
                            xs[base + l],
                            ys[base + l],
                        );
                    }
                }
                let pv = S::u32s::from_slice(simd, &raw[..w]);
                let rgba = decode_cached_nearest_vec::<S, BGRA, SRGB>(simd, pv);
                store_rgba_chunk::<S>(out_r, out_g, out_b, out_a, base, bits, full, rgba);
            }
            base += w;
        }
        return;
    }

    let mut x0s = [0i32; 64];
    let mut x1s = [0i32; 64];
    let mut y0s = [0i32; 64];
    let mut y1s = [0i32; 64];
    let mut fxs = [0.0f32; 64];
    let mut fys = [0.0f32; 64];
    let half = S::f32s::splat(simd, 0.5);
    let mut min_tx_v = S::u32s::splat(simd, u32::MAX);
    let mut max_tx_v = S::u32s::splat(simd, 0);
    let mut min_ty_v = S::u32s::splat(simd, u32::MAX);
    let mut max_ty_v = S::u32s::splat(simd, 0);
    let mut base = 0usize;
    let mut rem = qmask;
    while base < n_lanes {
        let bits = rem & full;
        rem >>= qpv;
        if bits != 0 {
            let (uv, vv) = load_uv_chunk(simd, out_r, out_g, base, bits, full);
            let su = uv.mul_add(mw_v, -half);
            let sv = vv.mul_add(mh_v, -half);
            let flu = su.floor();
            let flv = sv.floor();
            bilinear_frac_simd(simd, su, flu).store_slice(&mut fxs[base..base + w]);
            bilinear_frac_simd(simd, sv, flv).store_slice(&mut fys[base..base + w]);
            let x0_raw = floor_to_i32_sat(simd, flu);
            let y0_raw = floor_to_i32_sat(simd, flv);
            let x0_v = wrap_vec::<S, ADDR, POW2>(simd, x0_raw, mw, au, zero_i, max_w_i);
            let x1_v = wrap_vec::<S, ADDR, POW2>(simd, x0_raw + one_i, mw, au, zero_i, max_w_i);
            let y0_v = wrap_vec::<S, ADDR, POW2>(simd, y0_raw, mh, av, zero_i, max_h_i);
            let y1_v = wrap_vec::<S, ADDR, POW2>(simd, y0_raw + one_i, mh, av, zero_i, max_h_i);
            x0_v.store_slice(&mut x0s[base..base + w]);
            x1_v.store_slice(&mut x1s[base..base + w]);
            y0_v.store_slice(&mut y0s[base..base + w]);
            y1_v.store_slice(&mut y1s[base..base + w]);
            let tx0 = x0_v.bitcast::<S::u32s>() >> 7;
            let tx1 = x1_v.bitcast::<S::u32s>() >> 7;
            let ty0 = y0_v.bitcast::<S::u32s>() >> 7;
            let ty1 = y1_v.bitcast::<S::u32s>() >> 7;
            min_tx_v = min_tx_v.min(tx0.min(tx1));
            max_tx_v = max_tx_v.max(tx0.max(tx1));
            min_ty_v = min_ty_v.min(ty0.min(ty1));
            max_ty_v = max_ty_v.max(ty0.max(ty1));
        }
        base += w;
    }
    let (min_tx, max_tx) = hmin_hmax_u32::<S>(min_tx_v, max_tx_v);
    let (min_ty, max_ty) = hmin_hmax_u32::<S>(min_ty_v, max_ty_v);
    if min_tx == max_tx && min_ty == max_ty {
        if let Some(pin) =
            pool.lookup_or_fill_tile(base_ptr, mw as u32, mh as u32, stride, 4, min_tx, min_ty)
        {
            let p = pin.ptr as *const u32;
            let mut base = 0usize;
            let mut rem = qmask;
            while base < n_lanes {
                let bits = rem & full;
                rem >>= qpv;
                if bits != 0 {
                    let mut r00 = [0u32; 16];
                    let mut r10 = [0u32; 16];
                    let mut r01 = [0u32; 16];
                    let mut r11 = [0u32; 16];
                    for l in 0..w {
                        let i = base + l;
                        let lx0 = (x0s[i] & 127) as usize;
                        let lx1 = (x1s[i] & 127) as usize;
                        let ly0 = ((y0s[i] & 127) as usize) << 7;
                        let ly1 = ((y1s[i] & 127) as usize) << 7;
                        r00[l] = *p.add(ly0 | lx0);
                        r10[l] = *p.add(ly0 | lx1);
                        r01[l] = *p.add(ly1 | lx0);
                        r11[l] = *p.add(ly1 | lx1);
                    }
                    let rgba = filter_cached_bilinear_vec::<S, BGRA, SRGB>(
                        simd,
                        S::u32s::from_slice(simd, &r00[..w]),
                        S::u32s::from_slice(simd, &r10[..w]),
                        S::u32s::from_slice(simd, &r01[..w]),
                        S::u32s::from_slice(simd, &r11[..w]),
                        S::f32s::from_slice(simd, &fxs[base..base + w]),
                        S::f32s::from_slice(simd, &fys[base..base + w]),
                    );
                    store_rgba_chunk::<S>(out_r, out_g, out_b, out_a, base, bits, full, rgba);
                }
                base += w;
            }
            return;
        }
    }

    let mut cur_pin: Option<TexTilePin<'_>> = None;
    let mut base = 0usize;
    let mut rem = qmask;
    while base < n_lanes {
        let bits = rem & full;
        rem >>= qpv;
        if bits != 0 {
            let mut r00 = [0u32; 16];
            let mut r10 = [0u32; 16];
            let mut r01 = [0u32; 16];
            let mut r11 = [0u32; 16];
            for l in 0..w {
                if (bits & (1u16 << (l >> 2))) != 0 {
                    let i = base + l;
                    r00[l] = fetch_u32_rolling_tile(
                        pool,
                        &mut cur_pin,
                        base_ptr,
                        mw as u32,
                        mh as u32,
                        stride,
                        x0s[i],
                        y0s[i],
                    );
                    r10[l] = fetch_u32_rolling_tile(
                        pool,
                        &mut cur_pin,
                        base_ptr,
                        mw as u32,
                        mh as u32,
                        stride,
                        x1s[i],
                        y0s[i],
                    );
                    r01[l] = fetch_u32_rolling_tile(
                        pool,
                        &mut cur_pin,
                        base_ptr,
                        mw as u32,
                        mh as u32,
                        stride,
                        x0s[i],
                        y1s[i],
                    );
                    r11[l] = fetch_u32_rolling_tile(
                        pool,
                        &mut cur_pin,
                        base_ptr,
                        mw as u32,
                        mh as u32,
                        stride,
                        x1s[i],
                        y1s[i],
                    );
                }
            }
            let rgba = filter_cached_bilinear_vec::<S, BGRA, SRGB>(
                simd,
                S::u32s::from_slice(simd, &r00[..w]),
                S::u32s::from_slice(simd, &r10[..w]),
                S::u32s::from_slice(simd, &r01[..w]),
                S::u32s::from_slice(simd, &r11[..w]),
                S::f32s::from_slice(simd, &fxs[base..base + w]),
                S::f32s::from_slice(simd, &fys[base..base + w]),
            );
            store_rgba_chunk::<S>(out_r, out_g, out_b, out_a, base, bits, full, rgba);
        }
        base += w;
    }
}

#[inline(always)]
unsafe fn sample_wave_cached_rgba8_impl<
    S: Simd,
    const BGRA: bool,
    const SRGB: bool,
    const LINEAR: bool,
    const ADDR: u8,
>(
    simd: S,
    req: *mut TexWaveRequest,
) {
    let r = &mut *req;
    if r.img.is_null() || r.samp.is_null() {
        fill_wave_default(req);
        return;
    }
    let img = &*r.img;
    let samp = &*r.samp;
    let rel_mip = (img.base_mip as u32).min((MAX_MIP_LEVELS - 1) as u32);
    let mw = mip_dim(img.width, rel_mip) as i32;
    let mh = mip_dim(img.height, rel_mip) as i32;
    let stride = img.mip_stride(rel_mip) as usize;
    let base_off = (img.base_layer as u64)
        .saturating_mul(img.layer_stride)
        .saturating_add(img.mip_offset(rel_mip)) as usize;
    let min_bytes = ((mh as usize).saturating_sub(1))
        .saturating_mul(stride)
        .saturating_add((mw as usize).saturating_mul(4));
    if img.ptr.is_null()
        || mw <= 0
        || mh <= 0
        || stride < (mw as usize) * 4
        || (base_off as u64).saturating_add(min_bytes as u64) > img.size
    {
        fill_wave_default(req);
        return;
    }
    let n_lanes = ((r.lane_count as usize).min(64)) & !3;
    let n_quads = n_lanes >> 2;
    let valid_qmask = if n_quads >= 16 {
        u16::MAX
    } else {
        ((1u32 << n_quads) - 1) as u16
    };
    let qmask = r.active_quad_mask & valid_qmask;
    if qmask == 0 || n_lanes == 0 {
        return;
    }
    let Some(pool) = SharedCachePool::try_global() else {
        fill_wave_default(req);
        return;
    };
    let base_ptr = img.ptr.add(base_off) as *const u8;
    let au = samp.address_u;
    let av = samp.address_v;
    if ADDR == ADDR_REPEAT && (mw & (mw - 1)) == 0 && (mh & (mh - 1)) == 0 {
        sample_wave_cached_rgba8_inner::<S, BGRA, SRGB, LINEAR, ADDR_REPEAT, true>(
            simd, pool, r, base_ptr, mw, mh, stride, au, av, n_lanes, qmask,
        );
    } else {
        sample_wave_cached_rgba8_inner::<S, BGRA, SRGB, LINEAR, ADDR, false>(
            simd, pool, r, base_ptr, mw, mh, stride, au, av, n_lanes, qmask,
        );
    }
    crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveSimd);
}

// ============================================================================
// Portable 4-Lane (2×2 Quad) RGBA8/BGRA8 SoA Sampler
// ============================================================================

#[inline(always)]
fn wrap_quad4<S: Simd>(
    c: i32x4<S>,
    size: i32,
    pow2: bool,
    mode: u8,
    zero_i: i32x4<S>,
    max_i: i32x4<S>,
) -> [i32; 4] {
    let mut out = [0i32; 4];
    if mode == VK_SAMPLER_ADDRESS_MODE_REPEAT && pow2 {
        (c & max_i).store_slice(&mut out);
    } else if mode == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE {
        c.max(zero_i).min(max_i).store_slice(&mut out);
    } else if let Some(wrapped) = wrap_mirror::<S, _>(c, size, mode, max_i) {
        wrapped.store_slice(&mut out);
    } else {
        let mut raw = [0i32; 4];
        c.store_slice(&mut raw);
        for l in 0..4 {
            out[l] = wrap_fast_2d(raw[l], size, pow2, mode);
        }
    }
    out
}

#[inline(always)]
fn unpack_rgba8_quad4<S: Simd, const BGRA: bool, const SRGB: bool>(
    simd: S,
    pv: u32x4<S>,
) -> [f32x4<S>; 4] {
    if SRGB {
        let r = if BGRA {
            srgb_ch4::<S, 16>(simd, pv)
        } else {
            srgb_ch4::<S, 0>(simd, pv)
        };
        let g = srgb_ch4::<S, 8>(simd, pv);
        let b = if BGRA {
            srgb_ch4::<S, 0>(simd, pv)
        } else {
            srgb_ch4::<S, 16>(simd, pv)
        };
        let a = f32x4::float_from((pv >> 24).bitcast::<i32x4<S>>()) * (1.0f32 / 255.0);
        [r, g, b, a]
    } else {
        let ff = u32x4::splat(simd, 0xFF);
        let c0 = f32x4::float_from((pv & ff).bitcast::<i32x4<S>>());
        let c1 = f32x4::float_from(((pv >> 8) & ff).bitcast::<i32x4<S>>());
        let c2 = f32x4::float_from(((pv >> 16) & ff).bitcast::<i32x4<S>>());
        let c3 = f32x4::float_from((pv >> 24).bitcast::<i32x4<S>>());
        if BGRA {
            [c2, c1, c0, c3]
        } else {
            [c0, c1, c2, c3]
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn sample_quad_rgba8_soa_impl<
    S: Simd,
    const BGRA: bool,
    const SRGB: bool,
    const LINEAR: bool,
>(
    simd: S,
    base_ptr: *const u8,
    mw: i32,
    mh: i32,
    stride: usize,
    addr_u: u8,
    addr_v: u8,
    u: &[f32; 4],
    v: &[f32; 4],
) -> [[f32; 4]; 4] {
    let pow2_w = (mw & (mw - 1)) == 0;
    let pow2_h = (mh & (mh - 1)) == 0;
    let uv = f32x4::from_slice(simd, u);
    let vv = f32x4::from_slice(simd, v);
    let mw_f = f32x4::splat(simd, mw as f32);
    let mh_f = f32x4::splat(simd, mh as f32);
    let zero_i = i32x4::splat(simd, 0);
    let max_w_i = i32x4::splat(simd, mw - 1);
    let max_h_i = i32x4::splat(simd, mh - 1);
    let mut out = [[0.0f32; 4]; 4];

    if !LINEAR {
        let ix = wrap_quad4(
            floor_to_i32x4_sat(simd, (uv * mw_f).floor()),
            mw,
            pow2_w,
            addr_u,
            zero_i,
            max_w_i,
        );
        let iy = wrap_quad4(
            floor_to_i32x4_sat(simd, (vv * mh_f).floor()),
            mh,
            pow2_h,
            addr_v,
            zero_i,
            max_h_i,
        );
        let mut p = [0u32; 4];
        for l in 0..4 {
            p[l] = core::ptr::read_unaligned(
                base_ptr.add((iy[l] as usize) * stride + (ix[l] as usize) * 4) as *const u32,
            );
        }
        let c = unpack_rgba8_quad4::<S, BGRA, SRGB>(simd, u32x4::from_slice(simd, &p));
        if SRGB {
            for ch in 0..4 {
                c[ch].store_slice(&mut out[ch]);
            }
        } else {
            let inv = 1.0f32 / 255.0;
            for ch in 0..4 {
                (c[ch] * inv).store_slice(&mut out[ch]);
            }
        }
        return out;
    }

    let half = f32x4::splat(simd, 0.5);
    let one_i = i32x4::splat(simd, 1);
    let su = uv.mul_add(mw_f, -half);
    let sv = vv.mul_add(mh_f, -half);
    let flu = su.floor();
    let flv = sv.floor();
    let fx = bilinear_frac_x4(simd, su, flu);
    let fy = bilinear_frac_x4(simd, sv, flv);
    let x0_raw = floor_to_i32x4_sat(simd, flu);
    let y0_raw = floor_to_i32x4_sat(simd, flv);
    let x0 = wrap_quad4(x0_raw, mw, pow2_w, addr_u, zero_i, max_w_i);
    let x1 = wrap_quad4(x0_raw + one_i, mw, pow2_w, addr_u, zero_i, max_w_i);
    let y0 = wrap_quad4(y0_raw, mh, pow2_h, addr_v, zero_i, max_h_i);
    let y1 = wrap_quad4(y0_raw + one_i, mh, pow2_h, addr_v, zero_i, max_h_i);

    let mut p00 = [0u32; 4];
    let mut p10 = [0u32; 4];
    let mut p01 = [0u32; 4];
    let mut p11 = [0u32; 4];
    for l in 0..4 {
        let r0 = base_ptr.add((y0[l] as usize) * stride);
        let r1 = base_ptr.add((y1[l] as usize) * stride);
        let xo0 = (x0[l] as usize) * 4;
        let xo1 = (x1[l] as usize) * 4;
        p00[l] = core::ptr::read_unaligned(r0.add(xo0) as *const u32);
        p10[l] = core::ptr::read_unaligned(r0.add(xo1) as *const u32);
        p01[l] = core::ptr::read_unaligned(r1.add(xo0) as *const u32);
        p11[l] = core::ptr::read_unaligned(r1.add(xo1) as *const u32);
    }
    let c00 = unpack_rgba8_quad4::<S, BGRA, SRGB>(simd, u32x4::from_slice(simd, &p00));
    let c10 = unpack_rgba8_quad4::<S, BGRA, SRGB>(simd, u32x4::from_slice(simd, &p10));
    let c01 = unpack_rgba8_quad4::<S, BGRA, SRGB>(simd, u32x4::from_slice(simd, &p01));
    let c11 = unpack_rgba8_quad4::<S, BGRA, SRGB>(simd, u32x4::from_slice(simd, &p11));
    for ch in 0..4 {
        let top = (c10[ch] - c00[ch]).mul_add(fx, c00[ch]);
        let bot = (c11[ch] - c01[ch]).mul_add(fx, c01[ch]);
        let v = (bot - top).mul_add(fy, top);
        let final_v = if SRGB { v } else { v * (1.0f32 / 255.0) };
        final_v.store_slice(&mut out[ch]);
    }
    out
}

#[inline(always)]
unsafe fn sample_2d_single_mip_fast_quad_impl<
    S: Simd,
    const BGRA: bool,
    const SRGB: bool,
    const LINEAR: bool,
>(
    simd: S,
    desc: *const DescriptorTable,
    img_sb: u32,
    samp_sb: u32,
    u4: *const f32,
    v4: *const f32,
    _extra4: *const f32,
    _flags: u32,
    out_rgba4: *mut f32,
) {
    let Some((img, samp)) = lookup_img_samp(desc, img_sb, samp_sb) else {
        core::ptr::write_bytes(out_rgba4, 0, 16);
        return;
    };
    crate::hist::record_quad_sample(crate::hist::SamplePath::QuadSimd, img, samp, _flags);
    let rel_mip = (img.base_mip as u32).min((MAX_MIP_LEVELS - 1) as u32);
    let mw = mip_dim(img.width, rel_mip) as i32;
    let mh = mip_dim(img.height, rel_mip) as i32;
    let stride = img.mip_stride(rel_mip) as usize;
    let base_off = (img.base_layer as u64)
        .saturating_mul(img.layer_stride)
        .saturating_add(img.mip_offset(rel_mip)) as usize;
    let min_bytes = (mh.saturating_sub(1) as u64)
        .saturating_mul(stride as u64)
        .saturating_add((mw as u64).saturating_mul(4));
    if mw <= 0 || mh <= 0 || (base_off as u64).saturating_add(min_bytes) > img.size {
        let c = robust_oob_texel(img, false);
        for ch in 0..4 {
            for l in 0..4 {
                *out_rgba4.add(ch * 4 + l) = c[ch];
            }
        }
        return;
    }
    let base_ptr = img.ptr.add(base_off);
    let u = &*(u4 as *const [f32; 4]);
    let v = &*(v4 as *const [f32; 4]);
    let soa = sample_quad_rgba8_soa_impl::<S, BGRA, SRGB, LINEAR>(
        simd,
        base_ptr,
        mw,
        mh,
        stride,
        samp.address_u,
        samp.address_v,
        u,
        v,
    );
    core::ptr::copy_nonoverlapping(soa.as_ptr() as *const f32, out_rgba4, 16);
}

/// Dispatch helper for `sample_quad_rgba8_soa_impl` (used by `sample_quad_rgba8_level_soa`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn sample_quad_rgba8_soa_dispatch<
    const BGRA: bool,
    const SRGB: bool,
    const LINEAR: bool,
>(
    base_ptr: *const u8,
    mw: i32,
    mh: i32,
    stride: usize,
    addr_u: u8,
    addr_v: u8,
    u: &[f32; 4],
    v: &[f32; 4],
) -> [[f32; 4]; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        macro_rules! def_x86 {
            ($fn_name:ident, $feats:literal, $tok:ty) => {
                #[target_feature(enable = $feats)]
                #[allow(clippy::too_many_arguments)]
                unsafe fn $fn_name<const BGRA: bool, const SRGB: bool, const LINEAR: bool>(
                    base_ptr: *const u8,
                    mw: i32,
                    mh: i32,
                    stride: usize,
                    addr_u: u8,
                    addr_v: u8,
                    u: &[f32; 4],
                    v: &[f32; 4],
                ) -> [[f32; 4]; 4] {
                    sample_quad_rgba8_soa_impl::<$tok, BGRA, SRGB, LINEAR>(
                        <$tok>::assume_supported(),
                        base_ptr,
                        mw,
                        mh,
                        stride,
                        addr_u,
                        addr_v,
                        u,
                        v,
                    )
                }
            };
        }
        def_x86!(
            run_avx512,
            "adx,aes,avx512bitalg,avx512bw,avx512cd,avx512dq,avx512f,avx512ifma,avx512vbmi,avx512vbmi2,avx512vl,avx512vnni,avx512vpopcntdq,bmi1,bmi2,cmpxchg16b,fma,fxsr,gfni,lzcnt,movbe,pclmulqdq,popcnt,rdrand,rdseed,sha,vaes,vpclmulqdq,xsave,xsavec,xsaveopt,xsaves",
            fearless_simd::x86::Avx512
        );
        def_x86!(
            run_avx2,
            "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave",
            fearless_simd::x86::Avx2
        );
        def_x86!(
            run_sse42,
            "fxsr,sse4.2,cmpxchg16b,popcnt",
            fearless_simd::x86::Sse4_2
        );
        def_x86!(run_sse2, "fxsr,sse,sse2", fearless_simd::x86::Sse2);
        match crate::simd_level() {
            fearless_simd::Level::Avx512(_) => {
                run_avx512::<BGRA, SRGB, LINEAR>(base_ptr, mw, mh, stride, addr_u, addr_v, u, v)
            }
            fearless_simd::Level::Avx2(_) => {
                run_avx2::<BGRA, SRGB, LINEAR>(base_ptr, mw, mh, stride, addr_u, addr_v, u, v)
            }
            fearless_simd::Level::Sse4_2(_) => {
                run_sse42::<BGRA, SRGB, LINEAR>(base_ptr, mw, mh, stride, addr_u, addr_v, u, v)
            }
            _ => run_sse2::<BGRA, SRGB, LINEAR>(base_ptr, mw, mh, stride, addr_u, addr_v, u, v),
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        #[target_feature(enable = "neon")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn run_neon<const BGRA: bool, const SRGB: bool, const LINEAR: bool>(
            base_ptr: *const u8,
            mw: i32,
            mh: i32,
            stride: usize,
            addr_u: u32,
            addr_v: u32,
            u: &[f32; 4],
            v: &[f32; 4],
        ) -> [[f32; 4]; 4] {
            sample_quad_rgba8_soa_impl::<fearless_simd::aarch64::Neon, BGRA, SRGB, LINEAR>(
                fearless_simd::aarch64::Neon::assume_supported(),
                base_ptr,
                mw,
                mh,
                stride,
                addr_u,
                addr_v,
                u,
                v,
            )
        }
        run_neon::<BGRA, SRGB, LINEAR>(base_ptr, mw, mh, stride, addr_u, addr_v, u, v)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        fearless_simd::dispatch!(crate::simd_level(), simd => {
            sample_quad_rgba8_soa_impl::<_, BGRA, SRGB, LINEAR>(
                simd, base_ptr, mw, mh, stride, addr_u, addr_v, u, v,
            )
        })
    }
}

// ============================================================================
// Direct #[target_feature] WaveSampleFn & SpecializedSampleFn Entrypoint Selectors
// ============================================================================

/// Select the `#[target_feature]` `extern "C"` function pointer inside `$mod_name` matching
/// `crate::simd_level()` (`Avx512` / `Avx2` / `Sse4_2` / `Sse2` / `Neon` / fallback).
macro_rules! wave_entry_for_level {
    ($mod_name:ident :: < $($arg:tt),+ >) => {{
        #[cfg(target_arch = "x86_64")]
        {
            match crate::simd_level() {
                fearless_simd::Level::Avx512(_) => $mod_name::avx512::<$($arg),+>,
                fearless_simd::Level::Avx2(_) => $mod_name::avx2::<$($arg),+>,
                fearless_simd::Level::Sse4_2(_) => $mod_name::sse42::<$($arg),+>,
                _ => $mod_name::sse2::<$($arg),+>,
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            $mod_name::neon::<$($arg),+>
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            $mod_name::fb::<$($arg),+>
        }
    }};
}

/// Generate a submodule of direct `#[target_feature]` `unsafe extern "C"` entrypoints
/// (`avx512`, `avx2`, `sse42`, `sse2`, `neon`, `fb`) for a portable `fearless_simd` kernel.
macro_rules! define_extern_c_simd_entries {
    // Const-generic entrypoints (`WaveSampleFn` or `SpecializedSampleFn`)
    (
        mod $mod_name:ident < $(const $c:ident : $ct:ty),+ $(,)? > (
            $($arg:ident : $arg_ty:ty),* $(,)?
        ) => |$simd:ident| $body:block
    ) => {
        mod $mod_name {
            use super::*;
            #[cfg(target_arch = "x86_64")]
            #[target_feature(
                enable = "adx,aes,avx512bitalg,avx512bw,avx512cd,avx512dq,avx512f,avx512ifma,avx512vbmi,avx512vbmi2,avx512vl,avx512vnni,avx512vpopcntdq,bmi1,bmi2,cmpxchg16b,fma,fxsr,gfni,lzcnt,movbe,pclmulqdq,popcnt,rdrand,rdseed,sha,vaes,vpclmulqdq,xsave,xsavec,xsaveopt,xsaves"
            )]
            pub(super) unsafe extern "C" fn avx512<$(const $c : $ct),+>($($arg : $arg_ty),*) {
                let $simd = fearless_simd::x86::Avx512::assume_supported();
                $body
            }
            #[cfg(target_arch = "x86_64")]
            #[target_feature(
                enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave"
            )]
            pub(super) unsafe extern "C" fn avx2<$(const $c : $ct),+>($($arg : $arg_ty),*) {
                let $simd = fearless_simd::x86::Avx2::assume_supported();
                $body
            }
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "fxsr,sse4.2,cmpxchg16b,popcnt")]
            pub(super) unsafe extern "C" fn sse42<$(const $c : $ct),+>($($arg : $arg_ty),*) {
                let $simd = fearless_simd::x86::Sse4_2::assume_supported();
                $body
            }
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "fxsr,sse,sse2")]
            pub(super) unsafe extern "C" fn sse2<$(const $c : $ct),+>($($arg : $arg_ty),*) {
                let $simd = fearless_simd::x86::Sse2::assume_supported();
                $body
            }
            #[cfg(target_arch = "aarch64")]
            #[target_feature(enable = "neon")]
            pub(super) unsafe extern "C" fn neon<$(const $c : $ct),+>($($arg : $arg_ty),*) {
                let $simd = fearless_simd::aarch64::Neon::assume_supported();
                $body
            }
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            pub(super) unsafe extern "C" fn fb<$(const $c : $ct),+>($($arg : $arg_ty),*) {
                fearless_simd::dispatch!(crate::simd_level(), $simd => $body);
            }
        }
    };
    // Format-generic entrypoints (`F: WaveTexelFormat<S>`)
    (
        mod $mod_name:ident < $F:ident : WaveTexelFormat > (
            $($arg:ident : $arg_ty:ty),* $(,)?
        ) => |$simd:ident| $body:block
    ) => {
        mod $mod_name {
            use super::*;
            #[cfg(target_arch = "x86_64")]
            #[target_feature(
                enable = "adx,aes,avx512bitalg,avx512bw,avx512cd,avx512dq,avx512f,avx512ifma,avx512vbmi,avx512vbmi2,avx512vl,avx512vnni,avx512vpopcntdq,bmi1,bmi2,cmpxchg16b,fma,fxsr,gfni,lzcnt,movbe,pclmulqdq,popcnt,rdrand,rdseed,sha,vaes,vpclmulqdq,xsave,xsavec,xsaveopt,xsaves"
            )]
            pub(super) unsafe extern "C" fn avx512<$F: WaveTexelFormat<fearless_simd::x86::Avx512>>(
                $($arg : $arg_ty),*
            ) {
                let $simd = fearless_simd::x86::Avx512::assume_supported();
                $body
            }
            #[cfg(target_arch = "x86_64")]
            #[target_feature(
                enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave"
            )]
            pub(super) unsafe extern "C" fn avx2<$F: WaveTexelFormat<fearless_simd::x86::Avx2>>(
                $($arg : $arg_ty),*
            ) {
                let $simd = fearless_simd::x86::Avx2::assume_supported();
                $body
            }
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "fxsr,sse4.2,cmpxchg16b,popcnt")]
            pub(super) unsafe extern "C" fn sse42<$F: WaveTexelFormat<fearless_simd::x86::Sse4_2>>(
                $($arg : $arg_ty),*
            ) {
                let $simd = fearless_simd::x86::Sse4_2::assume_supported();
                $body
            }
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "fxsr,sse,sse2")]
            pub(super) unsafe extern "C" fn sse2<$F: WaveTexelFormat<fearless_simd::x86::Sse2>>(
                $($arg : $arg_ty),*
            ) {
                let $simd = fearless_simd::x86::Sse2::assume_supported();
                $body
            }
            #[cfg(target_arch = "aarch64")]
            #[target_feature(enable = "neon")]
            pub(super) unsafe extern "C" fn neon<$F: WaveTexelFormat<fearless_simd::aarch64::Neon>>(
                $($arg : $arg_ty),*
            ) {
                let $simd = fearless_simd::aarch64::Neon::assume_supported();
                $body
            }
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            pub(super) unsafe extern "C" fn fb<$F: WaveTexelFormat<fearless_simd::Fallback>>(
                $($arg : $arg_ty),*
            ) {
                let $simd = fearless_simd::Fallback::new();
                $body
            }
        }
    };
}

// --- 1. Single-mip RGBA8/BGRA8 (UNORM & sRGB) ---
define_extern_c_simd_entries! {
    mod single_rgba8 <const BGRA: bool, const SRGB: bool, const LINEAR: bool, const ADDR: u8>(
        req: *mut TexWaveRequest,
    ) => |s| {
        if SRGB {
            sample_single_mip_wave_impl::<_, FmtRgba8Srgb<BGRA>, LINEAR, ADDR>(s, req);
        } else {
            sample_single_mip_wave_impl::<_, FmtRgba8Unorm<BGRA>, LINEAR, ADDR>(s, req);
        }
    }
}

pub fn select_wave_2d_single(bgra: bool, srgb: bool, linear: bool, addr_mode: u8) -> WaveSampleFn {
    macro_rules! by_addr {
        ($b:tt, $s:tt, $l:tt) => {
            match addr_mode {
                ADDR_REPEAT => wave_entry_for_level!(single_rgba8::<$b, $s, $l, ADDR_REPEAT>),
                ADDR_CLAMP => wave_entry_for_level!(single_rgba8::<$b, $s, $l, ADDR_CLAMP>),
                ADDR_CLAMP_BORDER => {
                    wave_entry_for_level!(single_rgba8::<$b, $s, $l, ADDR_CLAMP_BORDER>)
                }
                _ => wave_entry_for_level!(single_rgba8::<$b, $s, $l, ADDR_GENERAL>),
            }
        };
    }
    match (bgra, srgb, linear) {
        (false, false, false) => by_addr!(false, false, false),
        (false, false, true) => by_addr!(false, false, true),
        (true, false, false) => by_addr!(true, false, false),
        (true, false, true) => by_addr!(true, false, true),
        (false, true, false) => by_addr!(false, true, false),
        (false, true, true) => by_addr!(false, true, true),
        (true, true, false) => by_addr!(true, true, false),
        (true, true, true) => by_addr!(true, true, true),
    }
}

// --- 2. Mipmapped RGBA8/BGRA8 (UNORM & sRGB) ---
define_extern_c_simd_entries! {
    mod mip_rgba8 <const BGRA: bool, const SRGB: bool, const MIP_LIN: bool, const ADDR: u8>(
        req: *mut TexWaveRequest,
    ) => |s| {
        if SRGB {
            sample_mip_wave_impl::<_, FmtRgba8Srgb<BGRA>, MIP_LIN, ADDR>(s, req);
        } else {
            sample_mip_wave_impl::<_, FmtRgba8Unorm<BGRA>, MIP_LIN, ADDR>(s, req);
        }
    }
}

pub fn select_wave_2d_mip(bgra: bool, srgb: bool, mip_linear: bool, addr_mode: u8) -> WaveSampleFn {
    macro_rules! by_addr {
        ($b:tt, $s:tt, $ml:tt) => {
            match addr_mode {
                ADDR_REPEAT => wave_entry_for_level!(mip_rgba8::<$b, $s, $ml, ADDR_REPEAT>),
                ADDR_CLAMP => wave_entry_for_level!(mip_rgba8::<$b, $s, $ml, ADDR_CLAMP>),
                ADDR_CLAMP_BORDER => {
                    wave_entry_for_level!(mip_rgba8::<$b, $s, $ml, ADDR_CLAMP_BORDER>)
                }
                _ => wave_entry_for_level!(mip_rgba8::<$b, $s, $ml, ADDR_GENERAL>),
            }
        };
    }
    match (bgra, srgb, mip_linear) {
        (false, false, false) => by_addr!(false, false, false),
        (false, false, true) => by_addr!(false, false, true),
        (true, false, false) => by_addr!(true, false, false),
        (true, false, true) => by_addr!(true, false, true),
        (false, true, false) => by_addr!(false, true, false),
        (false, true, true) => by_addr!(false, true, true),
        (true, true, false) => by_addr!(true, true, false),
        (true, true, true) => by_addr!(true, true, true),
    }
}

// --- 3. Cubemap RGBA8/BGRA8 (UNORM & sRGB) ---
define_extern_c_simd_entries! {
    mod cube_rgba8 <const BGRA: bool, const SRGB: bool, const MIP_LIN: bool>(
        req: *mut TexWaveRequest,
    ) => |s| {
        if SRGB {
            sample_cube_wave_impl::<_, FmtRgba8Srgb<BGRA>, MIP_LIN>(s, req);
        } else {
            sample_cube_wave_impl::<_, FmtRgba8Unorm<BGRA>, MIP_LIN>(s, req);
        }
    }
}

pub fn select_wave_cube(bgra: bool, srgb: bool, mip_linear: bool) -> WaveSampleFn {
    match (bgra, srgb, mip_linear) {
        (false, false, false) => wave_entry_for_level!(cube_rgba8::<false, false, false>),
        (false, false, true) => wave_entry_for_level!(cube_rgba8::<false, false, true>),
        (true, false, false) => wave_entry_for_level!(cube_rgba8::<true, false, false>),
        (true, false, true) => wave_entry_for_level!(cube_rgba8::<true, false, true>),
        (false, true, false) => wave_entry_for_level!(cube_rgba8::<false, true, false>),
        (false, true, true) => wave_entry_for_level!(cube_rgba8::<false, true, true>),
        (true, true, false) => wave_entry_for_level!(cube_rgba8::<true, true, false>),
        (true, true, true) => wave_entry_for_level!(cube_rgba8::<true, true, true>),
    }
}

// --- 4. R8_UNORM / A8_UNORM (single-mip & mipmapped) ---
define_extern_c_simd_entries! {
    mod single_r8 <const IS_ALPHA: bool, const LINEAR: bool, const ADDR: u8>(
        req: *mut TexWaveRequest,
    ) => |s| {
        sample_single_mip_wave_impl::<_, FmtR8Unorm<IS_ALPHA>, LINEAR, ADDR>(s, req);
    }
}

pub fn select_wave_2d_single_r8(is_alpha: bool, linear: bool, addr_mode: u8) -> WaveSampleFn {
    macro_rules! by_addr {
        ($a:tt, $l:tt) => {
            match addr_mode {
                ADDR_REPEAT => wave_entry_for_level!(single_r8::<$a, $l, ADDR_REPEAT>),
                ADDR_CLAMP => wave_entry_for_level!(single_r8::<$a, $l, ADDR_CLAMP>),
                _ => wave_entry_for_level!(single_r8::<$a, $l, ADDR_GENERAL>),
            }
        };
    }
    match (is_alpha, linear) {
        (false, false) => by_addr!(false, false),
        (false, true) => by_addr!(false, true),
        (true, false) => by_addr!(true, false),
        (true, true) => by_addr!(true, true),
    }
}

define_extern_c_simd_entries! {
    mod mip_r8 <const IS_ALPHA: bool, const MIP_LIN: bool, const ADDR: u8>(
        req: *mut TexWaveRequest,
    ) => |s| {
        sample_mip_wave_impl::<_, FmtR8Unorm<IS_ALPHA>, MIP_LIN, ADDR>(s, req);
    }
}

pub fn select_wave_2d_mip_r8(is_alpha: bool, mip_linear: bool, addr_mode: u8) -> WaveSampleFn {
    macro_rules! by_addr {
        ($a:tt, $ml:tt) => {
            match addr_mode {
                ADDR_REPEAT => wave_entry_for_level!(mip_r8::<$a, $ml, ADDR_REPEAT>),
                ADDR_CLAMP => wave_entry_for_level!(mip_r8::<$a, $ml, ADDR_CLAMP>),
                _ => wave_entry_for_level!(mip_r8::<$a, $ml, ADDR_GENERAL>),
            }
        };
    }
    match (is_alpha, mip_linear) {
        (false, false) => by_addr!(false, false),
        (false, true) => by_addr!(false, true),
        (true, false) => by_addr!(true, false),
        (true, true) => by_addr!(true, true),
    }
}

// --- 5. A2B10G10R10_UNORM (single-mip & mipmapped) ---
define_extern_c_simd_entries! {
    mod single_a2b10 <const LINEAR: bool, const ADDR: u8>(
        req: *mut TexWaveRequest,
    ) => |s| {
        sample_single_mip_wave_impl::<_, FmtA2B10G10R10Unorm, LINEAR, ADDR>(s, req);
    }
}

pub fn select_wave_2d_single_a2b10g10r10(linear: bool, addr_mode: u8) -> WaveSampleFn {
    match (linear, addr_mode) {
        (false, ADDR_REPEAT) => wave_entry_for_level!(single_a2b10::<false, ADDR_REPEAT>),
        (false, ADDR_CLAMP) => wave_entry_for_level!(single_a2b10::<false, ADDR_CLAMP>),
        (false, _) => wave_entry_for_level!(single_a2b10::<false, ADDR_GENERAL>),
        (true, ADDR_REPEAT) => wave_entry_for_level!(single_a2b10::<true, ADDR_REPEAT>),
        (true, ADDR_CLAMP) => wave_entry_for_level!(single_a2b10::<true, ADDR_CLAMP>),
        (true, _) => wave_entry_for_level!(single_a2b10::<true, ADDR_GENERAL>),
    }
}

define_extern_c_simd_entries! {
    mod mip_a2b10 <const MIP_LIN: bool, const ADDR: u8>(
        req: *mut TexWaveRequest,
    ) => |s| {
        sample_mip_wave_impl::<_, FmtA2B10G10R10Unorm, MIP_LIN, ADDR>(s, req);
    }
}

pub fn select_wave_2d_mip_a2b10g10r10(mip_linear: bool, addr_mode: u8) -> WaveSampleFn {
    match (mip_linear, addr_mode) {
        (false, ADDR_REPEAT) => wave_entry_for_level!(mip_a2b10::<false, ADDR_REPEAT>),
        (false, ADDR_CLAMP) => wave_entry_for_level!(mip_a2b10::<false, ADDR_CLAMP>),
        (false, _) => wave_entry_for_level!(mip_a2b10::<false, ADDR_GENERAL>),
        (true, ADDR_REPEAT) => wave_entry_for_level!(mip_a2b10::<true, ADDR_REPEAT>),
        (true, ADDR_CLAMP) => wave_entry_for_level!(mip_a2b10::<true, ADDR_CLAMP>),
        (true, _) => wave_entry_for_level!(mip_a2b10::<true, ADDR_GENERAL>),
    }
}

// --- 6. Generic 2D Formats (R8G8, R5G6B5, B10G11R11, R32/RG32/RGBA32F, R16/RG16/RGBA16F) ---
define_extern_c_simd_entries! {
    mod generic_fmt <F: WaveTexelFormat>(
        req: *mut TexWaveRequest,
    ) => |s| {
        sample_generic_fmt_wave_impl::<_, F>(s, req);
    }
}

pub fn select_wave_2d_generic_fmt(fmt: u32, is_stencil: bool) -> Option<WaveSampleFn> {
    match fmt {
        VK_FORMAT_R8G8_UNORM => Some(wave_entry_for_level!(generic_fmt::<FmtR8G8Unorm>)),
        VK_FORMAT_R5G6B5_UNORM_PACK16 => Some(wave_entry_for_level!(generic_fmt::<FmtR5G6B5Unorm>)),
        VK_FORMAT_B10G11R11_UFLOAT_PACK32 => {
            Some(wave_entry_for_level!(generic_fmt::<FmtB10G11R11Ufloat>))
        }
        VK_FORMAT_R32_SFLOAT => Some(wave_entry_for_level!(generic_fmt::<FmtR32Sfloat>)),
        VK_FORMAT_D32_SFLOAT if !is_stencil => {
            Some(wave_entry_for_level!(generic_fmt::<FmtR32Sfloat>))
        }
        VK_FORMAT_R32G32_SFLOAT => Some(wave_entry_for_level!(generic_fmt::<FmtR32G32Sfloat>)),
        VK_FORMAT_R32G32B32A32_SFLOAT => {
            Some(wave_entry_for_level!(generic_fmt::<FmtR32G32B32A32Sfloat>))
        }
        VK_FORMAT_R16_SFLOAT => Some(wave_entry_for_level!(generic_fmt::<FmtR16Sfloat>)),
        VK_FORMAT_R16G16_SFLOAT => Some(wave_entry_for_level!(generic_fmt::<FmtR16G16Sfloat>)),
        VK_FORMAT_R16G16B16A16_SFLOAT => {
            Some(wave_entry_for_level!(generic_fmt::<FmtR16G16B16A16Sfloat>))
        }
        _ => None,
    }
}

// --- 7. 64 KiB Tile-Cached RO RGBA8/BGRA8 ---
define_extern_c_simd_entries! {
    mod cached_rgba8 <const BGRA: bool, const SRGB: bool, const LINEAR: bool, const ADDR: u8>(
        req: *mut TexWaveRequest,
    ) => |s| {
        sample_wave_cached_rgba8_impl::<_, BGRA, SRGB, LINEAR, ADDR>(s, req);
    }
}

pub fn select_wave_cached_rgba8(
    bgra: bool,
    srgb: bool,
    linear: bool,
    addr_mode: u8,
) -> WaveSampleFn {
    macro_rules! by_addr {
        ($b:tt, $s:tt, $l:tt) => {
            match addr_mode {
                ADDR_REPEAT => wave_entry_for_level!(cached_rgba8::<$b, $s, $l, ADDR_REPEAT>),
                ADDR_CLAMP => wave_entry_for_level!(cached_rgba8::<$b, $s, $l, ADDR_CLAMP>),
                _ => wave_entry_for_level!(cached_rgba8::<$b, $s, $l, ADDR_GENERAL>),
            }
        };
    }
    match (bgra, srgb, linear) {
        (false, false, false) => by_addr!(false, false, false),
        (false, false, true) => by_addr!(false, false, true),
        (true, false, false) => by_addr!(true, false, false),
        (true, false, true) => by_addr!(true, false, true),
        (false, true, false) => by_addr!(false, true, false),
        (false, true, true) => by_addr!(false, true, true),
        (true, true, false) => by_addr!(true, true, false),
        (true, true, true) => by_addr!(true, true, true),
    }
}

// --- 8. Single-mip 4-lane Quad Entrypoint (`SpecializedSampleFn`) ---
define_extern_c_simd_entries! {
    mod quad_single <const BGRA: bool, const SRGB: bool, const LINEAR: bool>(
        desc: *const DescriptorTable,
        img_sb: u32,
        samp_sb: u32,
        u4: *const f32,
        v4: *const f32,
        extra4: *const f32,
        flags: u32,
        out_rgba4: *mut f32,
    ) => |s| {
        sample_2d_single_mip_fast_quad_impl::<_, BGRA, SRGB, LINEAR>(
            s, desc, img_sb, samp_sb, u4, v4, extra4, flags, out_rgba4,
        );
    }
}

pub fn select_sample_2d_single_mip_fast(
    bgra: bool,
    srgb: bool,
    linear: bool,
) -> SpecializedSampleFn {
    match (bgra, srgb, linear) {
        (false, false, false) => wave_entry_for_level!(quad_single::<false, false, false>),
        (false, false, true) => wave_entry_for_level!(quad_single::<false, false, true>),
        (true, false, false) => wave_entry_for_level!(quad_single::<true, false, false>),
        (true, false, true) => wave_entry_for_level!(quad_single::<true, false, true>),
        (false, true, false) => wave_entry_for_level!(quad_single::<false, true, false>),
        (false, true, true) => wave_entry_for_level!(quad_single::<false, true, true>),
        (true, true, false) => wave_entry_for_level!(quad_single::<true, true, false>),
        (true, true, true) => wave_entry_for_level!(quad_single::<true, true, true>),
    }
}

/// Test helper: evaluate `srgb_ch_simd` across all 256 byte values on the active SIMD backend.
#[cfg(test)]
pub(super) fn test_srgb_ch_all_256(out: &mut [f32; 256]) {
    #[inline(always)]
    fn run<S: Simd>(simd: S, out: &mut [f32; 256]) {
        let w = S::f32s::LEN;
        let mut i = 0usize;
        while i < 256 {
            let mut raw = [0u32; 16];
            for l in 0..w {
                raw[l] = (i + l) as u32;
            }
            let v = srgb_ch_simd::<S, 0>(simd, S::u32s::from_slice(simd, &raw[..w]));
            v.store_slice(&mut out[i..i + w]);
            i += w;
        }
    }
    fearless_simd::dispatch!(crate::simd_level(), simd => run(simd, out));
}

#[cfg(test)]
mod mirror_tests {
    use super::super::{
        VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT as REPEAT,
        VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE as CLAMP,
    };
    use super::*;

    #[inline(always)]
    fn check_coords<S: Simd, const QUAD: bool>(simd: S, mode: u8, size: i32, coords: &[i32]) {
        let width = if QUAD { 4 } else { S::i32s::LEN };
        let pow2 = size > 0 && (size & (size - 1)) == 0;
        for chunk in coords.chunks(width) {
            let mut input = [0; 16];
            let mut output = [0; 16];
            input[..chunk.len()].copy_from_slice(chunk);
            if QUAD {
                output[..4].copy_from_slice(&wrap_quad4(
                    i32x4::from_slice(simd, &input[..4]),
                    size,
                    pow2,
                    mode,
                    i32x4::splat(simd, 0),
                    i32x4::splat(simd, size - 1),
                ));
            } else {
                wrap_vec::<S, ADDR_GENERAL, false>(
                    simd,
                    S::i32s::from_slice(simd, &input[..width]),
                    size,
                    mode,
                    S::i32s::splat(simd, 0),
                    S::i32s::splat(simd, size - 1),
                )
                .store_slice(&mut output[..width]);
            }
            for (&c, actual) in chunk.iter().zip(output) {
                let expected = wrap_fast_2d(c, size, pow2, mode);
                assert_eq!(
                    actual, expected,
                    "quad={QUAD} mode={mode} size={size} c={c}"
                );
            }
        }
    }

    #[inline(always)]
    fn parity<S: Simd, const QUAD: bool>(simd: S) {
        for size in [
            4, 1, 2, 8, 16, 64, 256, 1024, 16384, 3, 5, 7, 100, 999, 16383,
        ] {
            let mut coords = vec![-2, -1, 0, 1, i32::MIN, i32::MIN + 1, i32::MAX - 1, i32::MAX];
            coords.extend(-3 * size - 2..=3 * size + 2);
            for mode in [REPEAT, CLAMP] {
                check_coords::<S, QUAD>(simd, mode, size, &coords);
            }
        }
    }

    #[test]
    fn mirror_wave_parity() {
        fearless_simd::dispatch!(crate::simd_level(), simd => parity::<_, false>(simd));
    }

    #[test]
    fn mirror_quad_parity() {
        fearless_simd::dispatch!(crate::simd_level(), simd => parity::<_, true>(simd));
    }

    #[test]
    fn mirror_zero_size() {
        fearless_simd::dispatch!(crate::simd_level(), simd => {
            for mode in [REPEAT, CLAMP] {
                check_coords::<_, false>(simd, mode, 0, &[-2, -1, 0, 1]);
                check_coords::<_, true>(simd, mode, 0, &[-2, -1, 0, 1]);
            }
        });
    }

    #[test]
    fn mirror_bilinear_quad() {
        // Hit the partial-wave quad kernel at exact texel centers.
        let texels = [0u32, 85, 170, 255];
        let coords = [-2, -1, 4, 6];
        let u = coords.map(|c| (c as f32 + 0.5) / 4.0);
        fearless_simd::dispatch!(crate::simd_level(), simd => {
            for mode in [REPEAT, CLAMP] {
                let rgba = unsafe {
                    sample_quad4_rgba8_unorm::<_, false, true, ADDR_GENERAL, false>(
                        simd, texels.as_ptr().cast(), 4, 1, 16, mode, mode, 0,
                        f32x4::from_slice(simd, &u), f32x4::splat(simd, 0.5),
                    )
                };
                for (lane, c) in coords.into_iter().enumerate() {
                    let ix = wrap_fast_2d(c, 4, true, mode);
                    assert_eq!((rgba[0][lane] * 255.0).round() as u32, texels[ix as usize]);
                }
            }
        });
    }
}
