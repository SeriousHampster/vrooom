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

//! Const-generic wave & cached-tile ROP writers (`RtWaveFn`, `RtTileFn`) with portable
//! `fearless_simd` fast paths for RGBA8/BGRA8/sRGB/A2B10G10R10/RGBA32F.

use fearless_simd::{f32x4, prelude::*};
use vrooom_rast::Z_ORDER_QUAD_OFFSETS;
use vrooom_vk::sys;

use crate::types::{ActiveAttachment, ColorBlendState};

use super::formats::*;
use super::msaa_resolve::is_integer_color_format;
use super::tile::*;

// ============================================================================
// Const-Generic Wave-Level Color Render Target Accessors (FMT × FastBlendMode)
// ============================================================================

pub(super) const MODE_OPAQUE_FULL: u8 = 0;
pub(super) const MODE_OPAQUE_MASKED: u8 = 1;
pub(super) const MODE_ALPHA_OVER: u8 = 2;
pub(super) const MODE_PREMUL_OVER: u8 = 3;
pub(super) const MODE_ADDITIVE: u8 = 4;
pub(super) const MODE_GENERIC_BLEND: u8 = 5;
pub(super) const MODE_LOGIC_OP: u8 = 6;
pub(super) const MODE_ALPHA_OVER_SAME: u8 = 7;
pub(super) const MODE_ALPHA_OVER_RGB: u8 = 8;
pub(super) const MODE_MODULATE: u8 = 9;
pub(super) const MODE_MODULATE_2X: u8 = 10;
pub(super) const MODE_SRC_ALPHA_ADD: u8 = 11;
pub(super) const MODE_ONE_SRC_ALPHA: u8 = 12;
pub(super) const MODE_INV_SRC_COLOR: u8 = 13;

/// Fast pre-fetch check: returns `true` when every surviving lane in `soa` produces an exact
/// identity no-op color blend (`src_alpha == 0` under `SRC_ALPHA / ONE_MINUS_SRC_ALPHA`, or
/// `src_alpha <= 0` for UNORM formats clamped to `[0, 1]`), allowing the caller to skip fetching,
/// blending, and dirtying the tile altogether.
#[inline(always)]
fn all_256_le_zero_simd<S: Simd>(simd: S, soa: &[f32; 256]) -> bool {
    let zero = S::f32s::splat(simd, 0.0);
    let w = S::f32s::LEN;
    // Check alpha plane [192..256] first so visible waves reject early.
    for &start in &[192usize, 0, 64, 128] {
        let mut i = 0usize;
        while i < 64 {
            if !S::f32s::from_slice(simd, &soa[start + i..start + i + w])
                .simd_le(zero)
                .all_true()
            {
                return false;
            }
            i += w;
        }
    }
    true
}

crate::define_simd_dispatch! {
    unsafe fn all_256_le_zero_dispatch(soa: &[f32; 256]) -> bool => all_256_le_zero_simd
}

/// Fast wave-level transparent no-op skip for `ALPHA_OVER` / `PREMUL_OVER` blends.
/// When all surviving pixels have zero contribution (`alpha <= 0` for straight alpha, or
/// `r,g,b,a <= 0` for premultiplied alpha on clamped UNORM targets), the blend leaves the
/// destination bit-exact unchanged so we skip tile-cache fetch, ROP writeback, and dirtying.
#[inline]
pub fn is_noop_alpha_over_wave(
    format: sys::VkFormat,
    blend: &ColorBlendState,
    logic_op_enable: bool,
    surviving_mask: u64,
    soa: &[f32; 256],
    alpha_to_one: bool,
) -> bool {
    if alpha_to_one || surviving_mask == 0 {
        return false;
    }
    let mode = classify_rop_mode(format, blend, logic_op_enable);
    let clamped_unorm = is_cached_color_32_format(format);
    if mode == MODE_PREMUL_OVER {
        if surviving_mask == u64::MAX {
            if clamped_unorm {
                return unsafe { all_256_le_zero_dispatch(soa) };
            } else {
                for &v in soa.iter() {
                    if v != 0.0 {
                        return false;
                    }
                }
            }
            return true;
        }
        let mut m = surviving_mask;
        if clamped_unorm {
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                m &= m - 1;
                if !(soa[lane] <= 0.0
                    && soa[64 + lane] <= 0.0
                    && soa[128 + lane] <= 0.0
                    && soa[192 + lane] <= 0.0)
                {
                    return false;
                }
            }
        } else {
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                m &= m - 1;
                if soa[lane] != 0.0
                    || soa[64 + lane] != 0.0
                    || soa[128 + lane] != 0.0
                    || soa[192 + lane] != 0.0
                {
                    return false;
                }
            }
        }
        return true;
    }
    if !matches!(
        mode,
        MODE_ALPHA_OVER | MODE_ALPHA_OVER_SAME | MODE_ALPHA_OVER_RGB
    ) {
        return false;
    }
    if surviving_mask == u64::MAX {
        if clamped_unorm {
            for &a in &soa[192..256] {
                if !(a <= 0.0) {
                    return false;
                }
            }
        } else {
            // For unclamped float formats, `Inf * 0.0` or `NaN * 0.0` yields `NaN` in IEEE-754
            // blending, so only skip when alpha is exact 0.0 AND RGB are all finite.
            for lane in 0..64 {
                if soa[192 + lane] != 0.0
                    || !soa[lane].is_finite()
                    || !soa[64 + lane].is_finite()
                    || !soa[128 + lane].is_finite()
                {
                    return false;
                }
            }
        }
        return true;
    }
    let mut m = surviving_mask;
    if clamped_unorm {
        while m != 0 {
            let lane = m.trailing_zeros() as usize;
            m &= m - 1;
            if !(soa[192 + lane] <= 0.0) {
                return false;
            }
        }
    } else {
        while m != 0 {
            let lane = m.trailing_zeros() as usize;
            m &= m - 1;
            if soa[192 + lane] != 0.0
                || !soa[lane].is_finite()
                || !soa[64 + lane].is_finite()
                || !soa[128 + lane].is_finite()
            {
                return false;
            }
        }
    }
    true
}

/// Pre-resolved wave-level Color RT writeback function stored per active attachment
/// on `GraphicsDrawState` and invoked ONCE per wave in ROP.
pub type RtWaveFn = unsafe fn(
    att: &ActiveAttachment,
    tile_px_x: i32,
    tile_px_y: i32,
    quad_base: u32,
    surviving_mask: u64,
    rt_color_soa: &[f32; 256], // R[64], G[64], B[64], A[64]
    src1_color_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    logic_op: sys::VkLogicOp,
);

unsafe fn rt_wave_impl<const FMT: u32, const MODE: u8>(
    att: &ActiveAttachment,
    tile_px_x: i32,
    tile_px_y: i32,
    quad_base: u32,
    surviving_mask: u64,
    rt_color_soa: &[f32; 256],
    src1_color_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    logic_op: sys::VkLogicOp,
) {
    if surviving_mask == 0 || att.ptr.is_null() {
        return;
    }
    let bpp = rt_fmt_bpp::<FMT>();
    let row_stride = att.row_stride as usize;
    let w = att.width;
    let h = att.height;
    let base_ptr = att.ptr;
    let write_mask = blend.write_mask;

    // Fast portable SIMD path for full 8×8 interior RGBA8/BGRA8 tiles via the shared
    // tile-ROP kernels + sequential 32-byte scanline gather/scatter.
    if surviving_mask == u64::MAX
        && quad_base == 0
        && tile_px_x >= 0
        && tile_px_y >= 0
        && (tile_px_x + 8) <= (w as i32)
        && (tile_px_y + 8) <= (h as i32)
        && (FMT == sys::VK_FORMAT_R8G8B8A8_UNORM || FMT == sys::VK_FORMAT_B8G8R8A8_UNORM)
        && (MODE == MODE_OPAQUE_FULL || MODE == MODE_ALPHA_OVER)
    {
        let mut tmp = TileU32([0u32; 64]);
        if MODE == MODE_OPAQUE_FULL {
            if FMT == sys::VK_FORMAT_B8G8R8A8_UNORM {
                rt_tile_opaque_full_fast::<true, true>(&mut tmp, u64::MAX, rt_color_soa);
            } else {
                rt_tile_opaque_full_fast::<false, true>(&mut tmp, u64::MAX, rt_color_soa);
            }
        } else {
            fetch_tile_32(att, tile_px_x, tile_px_y, true, &mut tmp);
            if FMT == sys::VK_FORMAT_B8G8R8A8_UNORM {
                rt_tile_alpha_over_fast::<true, false, true>(&mut tmp, u64::MAX, rt_color_soa);
            } else {
                rt_tile_alpha_over_fast::<false, false, true>(&mut tmp, u64::MAX, rt_color_soa);
            }
        }
        flush_tile_32(att, tile_px_x, tile_px_y, true, &tmp);
        return;
    }

    let mut mask = surviving_mask;
    while mask != 0 {
        let lane = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let z_quad = (quad_base as usize) + (lane >> 2);
        if z_quad >= 16 {
            continue;
        }
        let (qx, qy) = Z_ORDER_QUAD_OFFSETS[z_quad];
        let px = tile_px_x + (qx as i32) + ((lane & 1) as i32);
        let py = tile_px_y + (qy as i32) + (((lane >> 1) & 1) as i32);
        if px < 0 || py < 0 {
            continue;
        }
        let (ux, uy) = (px as u32, py as u32);
        if ux >= w || uy >= h {
            continue;
        }
        let dst_ptr = base_ptr.add((uy as usize) * row_stride + (ux as usize) * bpp);
        let src = [
            rt_color_soa[lane],
            rt_color_soa[64 + lane],
            rt_color_soa[128 + lane],
            rt_color_soa[192 + lane],
        ];
        apply_rt_pixel_const::<FMT, MODE>(
            dst_ptr,
            src,
            src1_color_soa,
            lane,
            blend,
            blend_constants,
            logic_op,
            write_mask,
        );
    }
}

/// Shared const-generic single-pixel ROP writer for linear (`rt_wave_impl`) and quad-linear
/// cached tile (`rt_tile_const_impl`) targets.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn apply_rt_pixel_const<const FMT: u32, const MODE: u8>(
    dst_ptr: *mut u8,
    src: [f32; 4],
    src1_color_soa: *const f32,
    lane: usize,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    logic_op: u32,
    write_mask: u32,
) {
    match MODE {
        MODE_OPAQUE_FULL => {
            write_rt_const::<FMT>(dst_ptr, src);
        }
        MODE_OPAQUE_MASKED => {
            let dst = read_rt_const::<FMT>(dst_ptr);
            let out = [
                if (write_mask & 1) != 0 { src[0] } else { dst[0] },
                if (write_mask & 2) != 0 { src[1] } else { dst[1] },
                if (write_mask & 4) != 0 { src[2] } else { dst[2] },
                if (write_mask & 8) != 0 { src[3] } else { dst[3] },
            ];
            write_rt_const::<FMT>(dst_ptr, out);
        }
        MODE_ALPHA_OVER => {
            let src = clamp_blend_rgba::<FMT>(src);
            let dst = clamp_blend_rgba::<FMT>(read_rt_const::<FMT>(dst_ptr));
            let sa = src[3];
            let inv_sa = 1.0 - sa;
            let out = [
                src[0] * sa + dst[0] * inv_sa,
                src[1] * sa + dst[1] * inv_sa,
                src[2] * sa + dst[2] * inv_sa,
                sa + dst[3] * inv_sa,
            ];
            write_rt_const::<FMT>(dst_ptr, out);
        }
        MODE_PREMUL_OVER => {
            let src = clamp_blend_rgba::<FMT>(src);
            let dst = clamp_blend_rgba::<FMT>(read_rt_const::<FMT>(dst_ptr));
            let inv_sa = 1.0 - src[3];
            let out = [
                src[0] + dst[0] * inv_sa,
                src[1] + dst[1] * inv_sa,
                src[2] + dst[2] * inv_sa,
                src[3] + dst[3] * inv_sa,
            ];
            write_rt_const::<FMT>(dst_ptr, out);
        }
        MODE_ADDITIVE => {
            let src = clamp_blend_rgba::<FMT>(src);
            let dst = clamp_blend_rgba::<FMT>(read_rt_const::<FMT>(dst_ptr));
            let out = [
                src[0] + dst[0],
                src[1] + dst[1],
                src[2] + dst[2],
                src[3] + dst[3],
            ];
            write_rt_const::<FMT>(dst_ptr, out);
        }
        MODE_GENERIC_BLEND => {
            let dst = read_rt_const::<FMT>(dst_ptr);
            let mut out = if rt_fmt_is_integer::<FMT>() {
                src
            } else {
                let src1 = load_src1_lane(src1_color_soa, lane, blend);
                blend_rgba_full::<FMT>(src, src1, dst, blend, blend_constants)
            };
            if (write_mask & 1) == 0 {
                out[0] = dst[0];
            }
            if (write_mask & 2) == 0 {
                out[1] = dst[1];
            }
            if (write_mask & 4) == 0 {
                out[2] = dst[2];
            }
            if (write_mask & 8) == 0 {
                out[3] = dst[3];
            }
            write_rt_const::<FMT>(dst_ptr, out);
        }
        MODE_LOGIC_OP => {
            apply_logic_op_pixel_const::<FMT>(dst_ptr, src, logic_op, write_mask);
        }
        _ => unreachable!(),
    }
}

macro_rules! dispatch_rt_mode {
    ($fmt:expr, $mode:expr) => {
        match $mode {
            MODE_OPAQUE_FULL => rt_wave_impl::<$fmt, MODE_OPAQUE_FULL>,
            MODE_OPAQUE_MASKED => rt_wave_impl::<$fmt, MODE_OPAQUE_MASKED>,
            MODE_ALPHA_OVER => rt_wave_impl::<$fmt, MODE_ALPHA_OVER>,
            MODE_PREMUL_OVER => rt_wave_impl::<$fmt, MODE_PREMUL_OVER>,
            MODE_ADDITIVE => rt_wave_impl::<$fmt, MODE_ADDITIVE>,
            MODE_GENERIC_BLEND => rt_wave_impl::<$fmt, MODE_GENERIC_BLEND>,
            MODE_LOGIC_OP => rt_wave_impl::<$fmt, MODE_LOGIC_OP>,
            _ => rt_wave_impl::<$fmt, MODE_GENERIC_BLEND>,
        }
    };
}

/// Classify a per-attachment blend/logic-op state into one of the monomorphized ROP modes.
/// Vulkan spec §27.13: blending is NOT performed on integer color formats even if `blend.enable`.
#[inline]
pub fn classify_rop_mode(
    format: sys::VkFormat,
    blend: &ColorBlendState,
    logic_op_enable: bool,
) -> u8 {
    // Vulkan spec §27.14: when logicOpEnable is VK_TRUE, blending is disabled for all attachments.
    if logic_op_enable {
        return MODE_LOGIC_OP;
    }
    if !blend.enable || is_integer_color_format(format) {
        return if blend.write_mask == 0xF {
            MODE_OPAQUE_FULL
        } else {
            MODE_OPAQUE_MASKED
        };
    }
    if blend.write_mask == 0xF
        && blend.color_op == sys::VK_BLEND_OP_ADD
        && blend.alpha_op == sys::VK_BLEND_OP_ADD
    {
        if blend.src_color == sys::VK_BLEND_FACTOR_SRC_ALPHA
            && blend.dst_color == sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA
            && blend.src_alpha == sys::VK_BLEND_FACTOR_ONE
            && blend.dst_alpha == sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA
        {
            return MODE_ALPHA_OVER;
        }
        if blend.src_color == sys::VK_BLEND_FACTOR_SRC_ALPHA
            && blend.dst_color == sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA
            && blend.src_alpha == sys::VK_BLEND_FACTOR_SRC_ALPHA
            && blend.dst_alpha == sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA
        {
            return MODE_ALPHA_OVER_SAME;
        }
        if blend.src_color == sys::VK_BLEND_FACTOR_ONE
            && blend.dst_color == sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA
            && blend.src_alpha == sys::VK_BLEND_FACTOR_ONE
            && blend.dst_alpha == sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA
        {
            return MODE_PREMUL_OVER;
        }
        if blend.src_color == sys::VK_BLEND_FACTOR_ONE
            && blend.dst_color == sys::VK_BLEND_FACTOR_ONE
            && blend.src_alpha == sys::VK_BLEND_FACTOR_ONE
            && blend.dst_alpha == sys::VK_BLEND_FACTOR_ONE
        {
            return MODE_ADDITIVE;
        }
        let col_mod = (blend.src_color == sys::VK_BLEND_FACTOR_DST_COLOR
            && blend.dst_color == sys::VK_BLEND_FACTOR_ZERO)
            || (blend.src_color == sys::VK_BLEND_FACTOR_ZERO
                && blend.dst_color == sys::VK_BLEND_FACTOR_SRC_COLOR);
        let alpha_mod = ((blend.src_alpha == sys::VK_BLEND_FACTOR_DST_COLOR
            || blend.src_alpha == sys::VK_BLEND_FACTOR_DST_ALPHA)
            && blend.dst_alpha == sys::VK_BLEND_FACTOR_ZERO)
            || (blend.src_alpha == sys::VK_BLEND_FACTOR_ZERO
                && (blend.dst_alpha == sys::VK_BLEND_FACTOR_SRC_COLOR
                    || blend.dst_alpha == sys::VK_BLEND_FACTOR_SRC_ALPHA));
        if col_mod && alpha_mod {
            return MODE_MODULATE;
        }
        if blend.src_color == sys::VK_BLEND_FACTOR_DST_COLOR
            && blend.dst_color == sys::VK_BLEND_FACTOR_SRC_COLOR
            && (blend.src_alpha == sys::VK_BLEND_FACTOR_DST_COLOR
                || blend.src_alpha == sys::VK_BLEND_FACTOR_DST_ALPHA)
            && (blend.dst_alpha == sys::VK_BLEND_FACTOR_SRC_COLOR
                || blend.dst_alpha == sys::VK_BLEND_FACTOR_SRC_ALPHA)
        {
            return MODE_MODULATE_2X;
        }
        if blend.src_color == sys::VK_BLEND_FACTOR_SRC_ALPHA
            && blend.dst_color == sys::VK_BLEND_FACTOR_ONE
            && blend.src_alpha == sys::VK_BLEND_FACTOR_SRC_ALPHA
            && blend.dst_alpha == sys::VK_BLEND_FACTOR_ONE
        {
            return MODE_SRC_ALPHA_ADD;
        }
        if blend.src_color == sys::VK_BLEND_FACTOR_ONE
            && blend.dst_color == sys::VK_BLEND_FACTOR_SRC_ALPHA
            && blend.src_alpha == sys::VK_BLEND_FACTOR_ONE
            && blend.dst_alpha == sys::VK_BLEND_FACTOR_SRC_ALPHA
        {
            return MODE_ONE_SRC_ALPHA;
        }
        if blend.src_color == sys::VK_BLEND_FACTOR_ZERO
            && blend.dst_color == sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR
            && blend.src_alpha == sys::VK_BLEND_FACTOR_ZERO
            && (blend.dst_alpha == sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR
                || blend.dst_alpha == sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA)
        {
            return MODE_INV_SRC_COLOR;
        }
    }
    if blend.write_mask == 0x7
        && blend.color_op == sys::VK_BLEND_OP_ADD
        && blend.src_color == sys::VK_BLEND_FACTOR_SRC_ALPHA
        && blend.dst_color == sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA
    {
        return MODE_ALPHA_OVER_RGB;
    }
    MODE_GENERIC_BLEND
}

/// Resolve the monomorphized Color RT wave function once per draw for a single attachment.
pub fn resolve_rt_wave_fn(
    format: sys::VkFormat,
    blend: &ColorBlendState,
    logic_op_enable: bool,
) -> RtWaveFn {
    let mode = classify_rop_mode(format, blend, logic_op_enable);
    match format {
        sys::VK_FORMAT_R8_UNORM => dispatch_rt_mode!({ sys::VK_FORMAT_R8_UNORM }, mode),
        sys::VK_FORMAT_R8_SRGB => dispatch_rt_mode!({ sys::VK_FORMAT_R8_SRGB }, mode),
        sys::VK_FORMAT_R8G8_UNORM => dispatch_rt_mode!({ sys::VK_FORMAT_R8G8_UNORM }, mode),
        sys::VK_FORMAT_R8G8_SRGB => dispatch_rt_mode!({ sys::VK_FORMAT_R8G8_SRGB }, mode),
        sys::VK_FORMAT_R8G8B8A8_UNORM | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R8G8B8A8_UNORM }, mode)
        }
        sys::VK_FORMAT_B8G8R8A8_UNORM => {
            dispatch_rt_mode!({ sys::VK_FORMAT_B8G8R8A8_UNORM }, mode)
        }
        sys::VK_FORMAT_R8G8B8A8_SRGB | sys::VK_FORMAT_A8B8G8R8_SRGB_PACK32 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R8G8B8A8_SRGB }, mode)
        }
        sys::VK_FORMAT_B8G8R8A8_SRGB => dispatch_rt_mode!({ sys::VK_FORMAT_B8G8R8A8_SRGB }, mode),
        sys::VK_FORMAT_R8_SNORM => dispatch_rt_mode!({ sys::VK_FORMAT_R8_SNORM }, mode),
        sys::VK_FORMAT_R8G8_SNORM => dispatch_rt_mode!({ sys::VK_FORMAT_R8G8_SNORM }, mode),
        sys::VK_FORMAT_R8G8B8A8_SNORM | sys::VK_FORMAT_A8B8G8R8_SNORM_PACK32 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R8G8B8A8_SNORM }, mode)
        }
        sys::VK_FORMAT_B8G8R8A8_SNORM => {
            dispatch_rt_mode!({ sys::VK_FORMAT_B8G8R8A8_SNORM }, mode)
        }
        sys::VK_FORMAT_R5G6B5_UNORM_PACK16 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R5G6B5_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_B5G6R5_UNORM_PACK16 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_B5G6R5_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_R5G5B5A1_UNORM_PACK16 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R5G5B5A1_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_B5G5R5A1_UNORM_PACK16 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_B5G5R5A1_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A1R5G5B5_UNORM_PACK16 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_A1R5G5B5_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A1B5G5R5_UNORM_PACK16 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_A1B5G5R5_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A8_UNORM => {
            dispatch_rt_mode!({ sys::VK_FORMAT_A8_UNORM }, mode)
        }
        sys::VK_FORMAT_R4G4B4A4_UNORM_PACK16 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R4G4B4A4_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_B4G4R4A4_UNORM_PACK16 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_B4G4R4A4_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A4R4G4B4_UNORM_PACK16 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_A4R4G4B4_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A4B4G4R4_UNORM_PACK16 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_A4B4G4R4_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 }, mode)
        }
        sys::VK_FORMAT_A2B10G10R10_UINT_PACK32 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_A2B10G10R10_UINT_PACK32 }, mode)
        }
        sys::VK_FORMAT_A2R10G10B10_UNORM_PACK32 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_A2R10G10B10_UNORM_PACK32 }, mode)
        }
        sys::VK_FORMAT_A2R10G10B10_UINT_PACK32 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_A2R10G10B10_UINT_PACK32 }, mode)
        }
        sys::VK_FORMAT_B10G11R11_UFLOAT_PACK32 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_B10G11R11_UFLOAT_PACK32 }, mode)
        }
        sys::VK_FORMAT_R16_UNORM => dispatch_rt_mode!({ sys::VK_FORMAT_R16_UNORM }, mode),
        sys::VK_FORMAT_R16G16_UNORM => dispatch_rt_mode!({ sys::VK_FORMAT_R16G16_UNORM }, mode),
        sys::VK_FORMAT_R16G16B16A16_UNORM => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R16G16B16A16_UNORM }, mode)
        }
        sys::VK_FORMAT_R16_SNORM => dispatch_rt_mode!({ sys::VK_FORMAT_R16_SNORM }, mode),
        sys::VK_FORMAT_R16G16_SNORM => dispatch_rt_mode!({ sys::VK_FORMAT_R16G16_SNORM }, mode),
        sys::VK_FORMAT_R16G16B16A16_SNORM => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R16G16B16A16_SNORM }, mode)
        }
        sys::VK_FORMAT_R16_SFLOAT => dispatch_rt_mode!({ sys::VK_FORMAT_R16_SFLOAT }, mode),
        sys::VK_FORMAT_R16G16_SFLOAT => dispatch_rt_mode!({ sys::VK_FORMAT_R16G16_SFLOAT }, mode),
        sys::VK_FORMAT_R16G16B16A16_SFLOAT => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R16G16B16A16_SFLOAT }, mode)
        }
        sys::VK_FORMAT_R32_SFLOAT => dispatch_rt_mode!({ sys::VK_FORMAT_R32_SFLOAT }, mode),
        sys::VK_FORMAT_R32G32_SFLOAT => dispatch_rt_mode!({ sys::VK_FORMAT_R32G32_SFLOAT }, mode),
        sys::VK_FORMAT_R32G32B32A32_SFLOAT => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R32G32B32A32_SFLOAT }, mode)
        }
        sys::VK_FORMAT_R8_UINT => dispatch_rt_mode!({ sys::VK_FORMAT_R8_UINT }, mode),
        sys::VK_FORMAT_R8_SINT => dispatch_rt_mode!({ sys::VK_FORMAT_R8_SINT }, mode),
        sys::VK_FORMAT_R8G8_UINT => dispatch_rt_mode!({ sys::VK_FORMAT_R8G8_UINT }, mode),
        sys::VK_FORMAT_R8G8_SINT => dispatch_rt_mode!({ sys::VK_FORMAT_R8G8_SINT }, mode),
        sys::VK_FORMAT_R8G8B8A8_UINT | sys::VK_FORMAT_A8B8G8R8_UINT_PACK32 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R8G8B8A8_UINT }, mode)
        }
        sys::VK_FORMAT_R8G8B8A8_SINT | sys::VK_FORMAT_A8B8G8R8_SINT_PACK32 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R8G8B8A8_SINT }, mode)
        }
        sys::VK_FORMAT_R16_UINT => dispatch_rt_mode!({ sys::VK_FORMAT_R16_UINT }, mode),
        sys::VK_FORMAT_R16_SINT => dispatch_rt_mode!({ sys::VK_FORMAT_R16_SINT }, mode),
        sys::VK_FORMAT_R16G16_UINT => dispatch_rt_mode!({ sys::VK_FORMAT_R16G16_UINT }, mode),
        sys::VK_FORMAT_R16G16_SINT => dispatch_rt_mode!({ sys::VK_FORMAT_R16G16_SINT }, mode),
        sys::VK_FORMAT_R16G16B16A16_UINT => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R16G16B16A16_UINT }, mode)
        }
        sys::VK_FORMAT_R16G16B16A16_SINT => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R16G16B16A16_SINT }, mode)
        }
        sys::VK_FORMAT_R32_UINT => dispatch_rt_mode!({ sys::VK_FORMAT_R32_UINT }, mode),
        sys::VK_FORMAT_R32_SINT => dispatch_rt_mode!({ sys::VK_FORMAT_R32_SINT }, mode),
        sys::VK_FORMAT_R32G32_UINT => dispatch_rt_mode!({ sys::VK_FORMAT_R32G32_UINT }, mode),
        sys::VK_FORMAT_R32G32_SINT => dispatch_rt_mode!({ sys::VK_FORMAT_R32G32_SINT }, mode),
        sys::VK_FORMAT_R32G32B32A32_UINT => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R32G32B32A32_UINT }, mode)
        }
        sys::VK_FORMAT_R32G32B32A32_SINT => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R32G32B32A32_SINT }, mode)
        }
        _ => dispatch_rt_mode!({ sys::VK_FORMAT_R8G8B8A8_UNORM }, mode),
    }
}

#[inline(always)]
pub(super) fn pack_unorm8_rgba_u32<const IS_BGRA: bool>(r: u32, g: u32, b: u32, a: u32) -> u32 {
    if IS_BGRA {
        b | (g << 8) | (r << 16) | (a << 24)
    } else {
        r | (g << 8) | (b << 16) | (a << 24)
    }
}

/// Scalar f32-FMA alpha-over blend for linear UNORM8 targets
/// (bit-identical to `rt_tile_alpha_over_simd` so partial edge tiles match interiors).
#[inline(always)]
pub(super) fn blend_alpha_over_u32_fx16<const IS_BGRA: bool, const SAME_ALPHA: bool>(
    src: [f32; 4],
    dst_px: u32,
) -> u32 {
    let sr = src[0].max(0.0).min(1.0);
    let sg = src[1].max(0.0).min(1.0);
    let sb = src[2].max(0.0).min(1.0);
    let sa = src[3].max(0.0).min(1.0);
    let inv_a = 1.0 - sa;
    let sa255 = sa * 255.0;

    let c0 = (dst_px & 0xFF) as f32;
    let dg = ((dst_px >> 8) & 0xFF) as f32;
    let c2 = ((dst_px >> 16) & 0xFF) as f32;
    let da = (dst_px >> 24) as f32;
    let (dr, db) = if IS_BGRA { (c2, c0) } else { (c0, c2) };

    let or = sr.mul_add(sa255, dr.mul_add(inv_a, 0.5)).min(255.5) as u32;
    let og = sg.mul_add(sa255, dg.mul_add(inv_a, 0.5)).min(255.5) as u32;
    let ob = sb.mul_add(sa255, db.mul_add(inv_a, 0.5)).min(255.5) as u32;
    let oa = if SAME_ALPHA {
        sa.mul_add(sa255, da.mul_add(inv_a, 0.5)).min(255.5) as u32
    } else {
        (sa255 + da.mul_add(inv_a, 0.5)).min(255.5) as u32
    };
    pack_unorm8_rgba_u32::<IS_BGRA>(or, og, ob, oa)
}

#[inline(always)]
pub(super) fn blend_premul_over_u32_fx16<const IS_BGRA: bool>(src: [f32; 4], dst_px: u32) -> u32 {
    let sr = src[0].max(0.0).min(1.0);
    let sg = src[1].max(0.0).min(1.0);
    let sb = src[2].max(0.0).min(1.0);
    let sa = src[3].max(0.0).min(1.0);
    let inv_a = 1.0 - sa;

    let c0 = (dst_px & 0xFF) as f32;
    let dg = ((dst_px >> 8) & 0xFF) as f32;
    let c2 = ((dst_px >> 16) & 0xFF) as f32;
    let da = (dst_px >> 24) as f32;
    let (dr, db) = if IS_BGRA { (c2, c0) } else { (c0, c2) };

    let or = sr.mul_add(255.0, dr.mul_add(inv_a, 0.5)).min(255.5) as u32;
    let og = sg.mul_add(255.0, dg.mul_add(inv_a, 0.5)).min(255.5) as u32;
    let ob = sb.mul_add(255.0, db.mul_add(inv_a, 0.5)).min(255.5) as u32;
    let oa = sa.mul_add(255.0, da.mul_add(inv_a, 0.5)).min(255.5) as u32;
    pack_unorm8_rgba_u32::<IS_BGRA>(or, og, ob, oa)
}

#[inline(always)]
pub(super) fn blend_additive_u32_fx8<const IS_BGRA: bool>(src: [f32; 4], dst_px: u32) -> u32 {
    let sr = f32_to_u8_unorm(src[0]);
    let sg = f32_to_u8_unorm(src[1]);
    let sb = f32_to_u8_unorm(src[2]);
    let sa = f32_to_u8_unorm(src[3]);
    let [c0, dg, c2, da] = dst_px.to_le_bytes();
    let (dr, db) = if IS_BGRA { (c2, c0) } else { (c0, c2) };
    pack_unorm8_rgba_u32::<IS_BGRA>(
        sr.saturating_add(dr) as u32,
        sg.saturating_add(dg) as u32,
        sb.saturating_add(db) as u32,
        sa.saturating_add(da) as u32,
    )
}

#[inline(always)]
pub(super) fn blend_modulate_u32_fx16<const IS_BGRA: bool, const DOUBLE: bool>(
    src: [f32; 4],
    dst_px: u32,
) -> u32 {
    let sr = src[0].max(0.0).min(1.0);
    let sg = src[1].max(0.0).min(1.0);
    let sb = src[2].max(0.0).min(1.0);
    let sa = src[3].max(0.0).min(1.0);
    let scale = if DOUBLE { 2.0 } else { 1.0 };

    let c0 = (dst_px & 0xFF) as f32;
    let dg = ((dst_px >> 8) & 0xFF) as f32;
    let c2 = ((dst_px >> 16) & 0xFF) as f32;
    let da = (dst_px >> 24) as f32;
    let (dr, db) = if IS_BGRA { (c2, c0) } else { (c0, c2) };

    let or = (sr * scale).mul_add(dr, 0.5).min(255.5) as u32;
    let og = (sg * scale).mul_add(dg, 0.5).min(255.5) as u32;
    let ob = (sb * scale).mul_add(db, 0.5).min(255.5) as u32;
    let oa = (sa * scale).mul_add(da, 0.5).min(255.5) as u32;
    pack_unorm8_rgba_u32::<IS_BGRA>(or, og, ob, oa)
}

#[inline(always)]
pub(super) fn pack_unorm8_vec<S: Simd, const IS_BGRA: bool>(
    r: S::u32s,
    g: S::u32s,
    b: S::u32s,
    a: S::u32s,
) -> S::u32s {
    if IS_BGRA {
        (b | (g << 8)) | ((r << 16) | (a << 24))
    } else {
        (r | (g << 8)) | ((b << 16) | (a << 24))
    }
}

/// Clamp a float SIMD vector to `[0, 1]` with Vulkan NaN -> 0 semantics on all backends.
#[inline(always)]
fn clamp_unit_f32<S: Simd>(simd: S, x: S::f32s) -> S::f32s {
    let zero = S::f32s::splat(simd, 0.0);
    let one = S::f32s::splat(simd, 1.0);
    #[cfg(target_arch = "x86_64")]
    {
        // All x86_64 SIMD backends implement max/min with `MAXPS`/`MINPS`, which return
        // the second operand when a lane is NaN, so with non-NaN bounds `x.max(0).min(1)`
        // maps NaN and -Inf to 0.0 and +Inf to 1.0. The scalar `Fallback` backend uses
        // `f32::max`/`f32::min` (returning the non-NaN operand), which gives the same
        // result. This avoids the compare+blend sequence emitted by `max_precise` on AVX2.
        x.max(zero).min(one)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        // NEON's non-precise vmax/vmin propagate NaN, so use vmaxnm/vminnm there.
        x.max_precise(zero).min_precise(one)
    }
}

#[inline(always)]
fn rt_tile_opaque_full_simd<S: Simd, const IS_BGRA: bool, const FULL: bool>(
    simd: S,
    tile: &mut TileU32,
    surviving_mask: u64,
    soa: &[f32; 256],
) {
    let c255 = S::f32s::splat(simd, 255.0);
    let half = S::f32s::splat(simd, 0.5);
    let w = S::f32s::LEN;
    let chunk_bits = (1u64 << w) - 1;
    let mut lane = 0usize;
    while lane < 64 {
        let mc = if FULL {
            chunk_bits
        } else {
            (surviving_mask >> lane) & chunk_bits
        };
        if FULL || mc != 0 {
            let r = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[lane..lane + w]));
            let g = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[64 + lane..64 + lane + w]));
            let b = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[128 + lane..128 + lane + w]));
            let a = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[192 + lane..192 + lane + w]));
            let ri = S::i32s::truncate_from(r.mul_add(c255, half)).bitcast::<S::u32s>();
            let gi = S::i32s::truncate_from(g.mul_add(c255, half)).bitcast::<S::u32s>();
            let bi = S::i32s::truncate_from(b.mul_add(c255, half)).bitcast::<S::u32s>();
            let ai = S::i32s::truncate_from(a.mul_add(c255, half)).bitcast::<S::u32s>();
            let packed = pack_unorm8_vec::<S, IS_BGRA>(ri, gi, bi, ai);
            if FULL || mc == chunk_bits {
                packed.store_slice(&mut tile.0[lane..lane + w]);
            } else {
                let d = S::u32s::from_slice(simd, &tile.0[lane..lane + w]);
                let lm = S::mask32s::from_bitmask(simd, mc);
                lm.select(packed, d).store_slice(&mut tile.0[lane..lane + w]);
            }
        }
        lane += w;
    }
}

/// Native-width portable SIMD f32-FMA alpha-over blend operating directly on quad-linear `TileU32`.
#[inline(always)]
fn rt_tile_alpha_over_simd<S: Simd, const IS_BGRA: bool, const SAME_ALPHA: bool, const FULL: bool>(
    simd: S,
    tile: &mut TileU32,
    surviving_mask: u64,
    soa: &[f32; 256],
) {
    let one = S::f32s::splat(simd, 1.0);
    let c255 = S::f32s::splat(simd, 255.0);
    let c255_5 = S::f32s::splat(simd, 255.5);
    let half = S::f32s::splat(simd, 0.5);
    let ff = S::u32s::splat(simd, 0xFF);
    let w = S::f32s::LEN;
    let chunk_bits = (1u64 << w) - 1;
    let mut lane = 0usize;
    while lane < 64 {
        let mc = if FULL {
            chunk_bits
        } else {
            (surviving_mask >> lane) & chunk_bits
        };
        if FULL || mc != 0 {
            let sr = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[lane..lane + w]));
            let sg = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[64 + lane..64 + lane + w]));
            let sb = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[128 + lane..128 + lane + w]));
            let sa = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[192 + lane..192 + lane + w]));
            let inv_a = one - sa;
            let sa255 = sa * c255;

            let d = S::u32s::from_slice(simd, &tile.0[lane..lane + w]);
            let dc0 = S::f32s::float_from((d & ff).bitcast::<S::i32s>());
            let dg = S::f32s::float_from(((d >> 8) & ff).bitcast::<S::i32s>());
            let dc2 = S::f32s::float_from(((d >> 16) & ff).bitcast::<S::i32s>());
            let da = S::f32s::float_from((d >> 24).bitcast::<S::i32s>());
            let (dr, db) = if IS_BGRA { (dc2, dc0) } else { (dc0, dc2) };

            let or = sr.mul_add(sa255, dr.mul_add(inv_a, half)).min(c255_5);
            let og = sg.mul_add(sa255, dg.mul_add(inv_a, half)).min(c255_5);
            let ob = sb.mul_add(sa255, db.mul_add(inv_a, half)).min(c255_5);
            let oa = if SAME_ALPHA {
                sa.mul_add(sa255, da.mul_add(inv_a, half)).min(c255_5)
            } else {
                (sa255 + da.mul_add(inv_a, half)).min(c255_5)
            };

            let ri = S::i32s::truncate_from(or).bitcast::<S::u32s>();
            let gi = S::i32s::truncate_from(og).bitcast::<S::u32s>();
            let bi = S::i32s::truncate_from(ob).bitcast::<S::u32s>();
            let ai = S::i32s::truncate_from(oa).bitcast::<S::u32s>();
            let packed = pack_unorm8_vec::<S, IS_BGRA>(ri, gi, bi, ai);
            if FULL || mc == chunk_bits {
                packed.store_slice(&mut tile.0[lane..lane + w]);
            } else {
                let lm = S::mask32s::from_bitmask(simd, mc);
                lm.select(packed, d).store_slice(&mut tile.0[lane..lane + w]);
            }
        }
        lane += w;
    }
}

#[inline(always)]
fn rt_tile_premul_over_simd<S: Simd, const IS_BGRA: bool, const FULL: bool>(
    simd: S,
    tile: &mut TileU32,
    surviving_mask: u64,
    soa: &[f32; 256],
) {
    let one = S::f32s::splat(simd, 1.0);
    let c255 = S::f32s::splat(simd, 255.0);
    let c255_5 = S::f32s::splat(simd, 255.5);
    let half = S::f32s::splat(simd, 0.5);
    let ff = S::u32s::splat(simd, 0xFF);
    let w = S::f32s::LEN;
    let chunk_bits = (1u64 << w) - 1;
    let mut lane = 0usize;
    while lane < 64 {
        let mc = if FULL {
            chunk_bits
        } else {
            (surviving_mask >> lane) & chunk_bits
        };
        if FULL || mc != 0 {
            let sr = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[lane..lane + w]));
            let sg = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[64 + lane..64 + lane + w]));
            let sb = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[128 + lane..128 + lane + w]));
            let sa = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[192 + lane..192 + lane + w]));
            let inv_a = one - sa;

            let d = S::u32s::from_slice(simd, &tile.0[lane..lane + w]);
            let dc0 = S::f32s::float_from((d & ff).bitcast::<S::i32s>());
            let dg = S::f32s::float_from(((d >> 8) & ff).bitcast::<S::i32s>());
            let dc2 = S::f32s::float_from(((d >> 16) & ff).bitcast::<S::i32s>());
            let da = S::f32s::float_from((d >> 24).bitcast::<S::i32s>());
            let (dr, db) = if IS_BGRA { (dc2, dc0) } else { (dc0, dc2) };

            let or = sr.mul_add(c255, dr.mul_add(inv_a, half)).min(c255_5);
            let og = sg.mul_add(c255, dg.mul_add(inv_a, half)).min(c255_5);
            let ob = sb.mul_add(c255, db.mul_add(inv_a, half)).min(c255_5);
            let oa = sa.mul_add(c255, da.mul_add(inv_a, half)).min(c255_5);

            let ri = S::i32s::truncate_from(or).bitcast::<S::u32s>();
            let gi = S::i32s::truncate_from(og).bitcast::<S::u32s>();
            let bi = S::i32s::truncate_from(ob).bitcast::<S::u32s>();
            let ai = S::i32s::truncate_from(oa).bitcast::<S::u32s>();
            let packed = pack_unorm8_vec::<S, IS_BGRA>(ri, gi, bi, ai);
            if FULL || mc == chunk_bits {
                packed.store_slice(&mut tile.0[lane..lane + w]);
            } else {
                let lm = S::mask32s::from_bitmask(simd, mc);
                lm.select(packed, d).store_slice(&mut tile.0[lane..lane + w]);
            }
        }
        lane += w;
    }
}

#[inline(always)]
fn rt_tile_additive_simd<S: Simd, const IS_BGRA: bool, const FULL: bool>(
    simd: S,
    tile: &mut TileU32,
    surviving_mask: u64,
    soa: &[f32; 256],
) {
    let c255 = S::f32s::splat(simd, 255.0);
    let half = S::f32s::splat(simd, 0.5);
    let w = S::f32s::LEN;
    let chunk_bits = (1u64 << w) - 1;
    let mut lane = 0usize;
    while lane < 64 {
        let mc = if FULL {
            chunk_bits
        } else {
            (surviving_mask >> lane) & chunk_bits
        };
        if FULL || mc != 0 {
            let r = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[lane..lane + w]));
            let g = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[64 + lane..64 + lane + w]));
            let b = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[128 + lane..128 + lane + w]));
            let a = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[192 + lane..192 + lane + w]));
            let ri = S::i32s::truncate_from(r.mul_add(c255, half)).bitcast::<S::u32s>();
            let gi = S::i32s::truncate_from(g.mul_add(c255, half)).bitcast::<S::u32s>();
            let bi = S::i32s::truncate_from(b.mul_add(c255, half)).bitcast::<S::u32s>();
            let ai = S::i32s::truncate_from(a.mul_add(c255, half)).bitcast::<S::u32s>();
            let src_p = pack_unorm8_vec::<S, IS_BGRA>(ri, gi, bi, ai).bitcast::<S::u8s>();
            let dst_u = S::u32s::from_slice(simd, &tile.0[lane..lane + w]);
            let packed = src_p
                .saturating_add(dst_u.bitcast::<S::u8s>())
                .bitcast::<S::u32s>();
            if FULL || mc == chunk_bits {
                packed.store_slice(&mut tile.0[lane..lane + w]);
            } else {
                let lm = S::mask32s::from_bitmask(simd, mc);
                lm.select(packed, dst_u)
                    .store_slice(&mut tile.0[lane..lane + w]);
            }
        }
        lane += w;
    }
}

#[inline(always)]
fn rt_tile_modulate_simd<S: Simd, const IS_BGRA: bool, const DOUBLE: bool, const FULL: bool>(
    simd: S,
    tile: &mut TileU32,
    surviving_mask: u64,
    soa: &[f32; 256],
) {
    let scale = S::f32s::splat(simd, if DOUBLE { 2.0 } else { 1.0 });
    let c255_5 = S::f32s::splat(simd, 255.5);
    let half = S::f32s::splat(simd, 0.5);
    let ff = S::u32s::splat(simd, 0xFF);
    let w = S::f32s::LEN;
    let chunk_bits = (1u64 << w) - 1;
    let mut lane = 0usize;
    while lane < 64 {
        let mc = if FULL {
            chunk_bits
        } else {
            (surviving_mask >> lane) & chunk_bits
        };
        if FULL || mc != 0 {
            let sr = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[lane..lane + w])) * scale;
            let sg = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[64 + lane..64 + lane + w])) * scale;
            let sb = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[128 + lane..128 + lane + w])) * scale;
            let sa = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[192 + lane..192 + lane + w])) * scale;

            let d = S::u32s::from_slice(simd, &tile.0[lane..lane + w]);
            let dc0 = S::f32s::float_from((d & ff).bitcast::<S::i32s>());
            let dg = S::f32s::float_from(((d >> 8) & ff).bitcast::<S::i32s>());
            let dc2 = S::f32s::float_from(((d >> 16) & ff).bitcast::<S::i32s>());
            let da = S::f32s::float_from((d >> 24).bitcast::<S::i32s>());
            let (dr, db) = if IS_BGRA { (dc2, dc0) } else { (dc0, dc2) };

            let ri = S::i32s::truncate_from(sr.mul_add(dr, half).min(c255_5)).bitcast::<S::u32s>();
            let gi = S::i32s::truncate_from(sg.mul_add(dg, half).min(c255_5)).bitcast::<S::u32s>();
            let bi = S::i32s::truncate_from(sb.mul_add(db, half).min(c255_5)).bitcast::<S::u32s>();
            let ai = S::i32s::truncate_from(sa.mul_add(da, half).min(c255_5)).bitcast::<S::u32s>();
            let packed = pack_unorm8_vec::<S, IS_BGRA>(ri, gi, bi, ai);
            if FULL || mc == chunk_bits {
                packed.store_slice(&mut tile.0[lane..lane + w]);
            } else {
                let lm = S::mask32s::from_bitmask(simd, mc);
                lm.select(packed, d).store_slice(&mut tile.0[lane..lane + w]);
            }
        }
        lane += w;
    }
}

/// `SRC_ALPHA, ONE` (`src * sa + dst`), `ONE, SRC_ALPHA` (`src + dst * sa`), and
/// `ZERO, ONE_MINUS_SRC_COLOR` (`dst * (1 - src)`) native-width SIMD tile blends.
#[inline(always)]
fn rt_tile_extra_blend_simd<S: Simd, const IS_BGRA: bool, const KIND: u8, const FULL: bool>(
    simd: S,
    tile: &mut TileU32,
    surviving_mask: u64,
    soa: &[f32; 256],
) {
    let one = S::f32s::splat(simd, 1.0);
    let c255 = S::f32s::splat(simd, 255.0);
    let c255_5 = S::f32s::splat(simd, 255.5);
    let half = S::f32s::splat(simd, 0.5);
    let ff = S::u32s::splat(simd, 0xFF);
    let w = S::f32s::LEN;
    let chunk_bits = (1u64 << w) - 1;
    let mut lane = 0usize;
    while lane < 64 {
        let mc = if FULL {
            chunk_bits
        } else {
            (surviving_mask >> lane) & chunk_bits
        };
        if FULL || mc != 0 {
            let sr = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[lane..lane + w]));
            let sg = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[64 + lane..64 + lane + w]));
            let sb = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[128 + lane..128 + lane + w]));
            let sa = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[192 + lane..192 + lane + w]));

            let d = S::u32s::from_slice(simd, &tile.0[lane..lane + w]);
            let dc0 = S::f32s::float_from((d & ff).bitcast::<S::i32s>());
            let dg = S::f32s::float_from(((d >> 8) & ff).bitcast::<S::i32s>());
            let dc2 = S::f32s::float_from(((d >> 16) & ff).bitcast::<S::i32s>());
            let da = S::f32s::float_from((d >> 24).bitcast::<S::i32s>());
            let (dr, db) = if IS_BGRA { (dc2, dc0) } else { (dc0, dc2) };

            let (or, og, ob, oa) = match KIND {
                MODE_SRC_ALPHA_ADD => {
                    let sa255 = sa * c255;
                    (
                        sr.mul_add(sa255, dr + half).min(c255_5),
                        sg.mul_add(sa255, dg + half).min(c255_5),
                        sb.mul_add(sa255, db + half).min(c255_5),
                        sa.mul_add(sa255, da + half).min(c255_5),
                    )
                }
                MODE_ONE_SRC_ALPHA => (
                    sr.mul_add(c255, dr.mul_add(sa, half)).min(c255_5),
                    sg.mul_add(c255, dg.mul_add(sa, half)).min(c255_5),
                    sb.mul_add(c255, db.mul_add(sa, half)).min(c255_5),
                    sa.mul_add(c255, da.mul_add(sa, half)).min(c255_5),
                ),
                _ => (
                    (one - sr).mul_add(dr, half).min(c255_5),
                    (one - sg).mul_add(dg, half).min(c255_5),
                    (one - sb).mul_add(db, half).min(c255_5),
                    (one - sa).mul_add(da, half).min(c255_5),
                ),
            };

            let ri = S::i32s::truncate_from(or).bitcast::<S::u32s>();
            let gi = S::i32s::truncate_from(og).bitcast::<S::u32s>();
            let bi = S::i32s::truncate_from(ob).bitcast::<S::u32s>();
            let ai = S::i32s::truncate_from(oa).bitcast::<S::u32s>();
            let packed = pack_unorm8_vec::<S, IS_BGRA>(ri, gi, bi, ai);
            if FULL || mc == chunk_bits {
                packed.store_slice(&mut tile.0[lane..lane + w]);
            } else {
                let lm = S::mask32s::from_bitmask(simd, mc);
                lm.select(packed, d).store_slice(&mut tile.0[lane..lane + w]);
            }
        }
        lane += w;
    }
}

crate::define_simd_dispatch! {
    pub(super) unsafe fn rt_tile_opaque_full_fast<const IS_BGRA: bool, const FULL: bool>(tile: &mut TileU32, surviving_mask: u64, soa: &[f32; 256]) => rt_tile_opaque_full_simd
}
crate::define_simd_dispatch! {
    pub(super) unsafe fn rt_tile_alpha_over_fast<const IS_BGRA: bool, const SAME_ALPHA: bool, const FULL: bool>(tile: &mut TileU32, surviving_mask: u64, soa: &[f32; 256]) => rt_tile_alpha_over_simd
}
crate::define_simd_dispatch! {
    pub(super) unsafe fn rt_tile_premul_over_fast<const IS_BGRA: bool, const FULL: bool>(tile: &mut TileU32, surviving_mask: u64, soa: &[f32; 256]) => rt_tile_premul_over_simd
}
crate::define_simd_dispatch! {
    pub(super) unsafe fn rt_tile_additive_fast<const IS_BGRA: bool, const FULL: bool>(tile: &mut TileU32, surviving_mask: u64, soa: &[f32; 256]) => rt_tile_additive_simd
}
crate::define_simd_dispatch! {
    pub(super) unsafe fn rt_tile_modulate_fast<const IS_BGRA: bool, const DOUBLE: bool, const FULL: bool>(tile: &mut TileU32, surviving_mask: u64, soa: &[f32; 256]) => rt_tile_modulate_simd
}
crate::define_simd_dispatch! {
    pub(super) unsafe fn rt_tile_extra_blend_fast<const IS_BGRA: bool, const KIND: u8, const FULL: bool>(tile: &mut TileU32, surviving_mask: u64, soa: &[f32; 256]) => rt_tile_extra_blend_simd
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn write_rt_tile_unorm8_scalar<const IS_BGRA: bool>(
    tile: &mut TileU32,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    surviving_mask: u64,
    soa: &[f32; 256],
    src1_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    mode: u8,
    logic_op: sys::VkLogicOp,
) {
    let base_lane = (quad_base as usize) * 4;
    let write_mask = blend.write_mask;
    let mut mask = surviving_mask;
    while mask != 0 {
        let lane = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let tlane = base_lane + lane;
        if tlane >= 64 {
            continue;
        }
        if !interior {
            let (qx, qy) = Z_ORDER_QUAD_OFFSETS[tlane >> 2];
            let px = tile_px_x + (qx as i32) + ((tlane & 1) as i32);
            let py = tile_px_y + (qy as i32) + (((tlane >> 1) & 1) as i32);
            if px < 0 || py < 0 || (px as u32) >= width || (py as u32) >= height {
                continue;
            }
        }
        let src = [soa[lane], soa[64 + lane], soa[128 + lane], soa[192 + lane]];
        let slot = &mut tile.0[tlane];
        match mode {
            MODE_OPAQUE_FULL => {
                *slot = pack_unorm8_rgba_u32::<IS_BGRA>(
                    f32_to_u8_unorm(src[0]) as u32,
                    f32_to_u8_unorm(src[1]) as u32,
                    f32_to_u8_unorm(src[2]) as u32,
                    f32_to_u8_unorm(src[3]) as u32,
                );
            }
            MODE_ALPHA_OVER => {
                *slot = blend_alpha_over_u32_fx16::<IS_BGRA, false>(src, *slot);
            }
            MODE_ALPHA_OVER_SAME => {
                *slot = blend_alpha_over_u32_fx16::<IS_BGRA, true>(src, *slot);
            }
            MODE_ALPHA_OVER_RGB => {
                if src[3] > 0.0 {
                    let prev = *slot;
                    let blended = blend_alpha_over_u32_fx16::<IS_BGRA, false>(src, prev);
                    *slot = (blended & 0x00FF_FFFF) | (prev & 0xFF00_0000);
                }
            }
            MODE_PREMUL_OVER => {
                *slot = blend_premul_over_u32_fx16::<IS_BGRA>(src, *slot);
            }
            MODE_ADDITIVE => {
                *slot = blend_additive_u32_fx8::<IS_BGRA>(src, *slot);
            }
            MODE_MODULATE => {
                *slot = blend_modulate_u32_fx16::<IS_BGRA, false>(src, *slot);
            }
            MODE_MODULATE_2X => {
                *slot = blend_modulate_u32_fx16::<IS_BGRA, true>(src, *slot);
            }
            MODE_OPAQUE_MASKED => {
                let mut px_mask = 0u32;
                if (write_mask & 1) != 0 {
                    px_mask |= if IS_BGRA { 0x00FF_0000 } else { 0x0000_00FF };
                }
                if (write_mask & 2) != 0 {
                    px_mask |= 0x0000_FF00;
                }
                if (write_mask & 4) != 0 {
                    px_mask |= if IS_BGRA { 0x0000_00FF } else { 0x00FF_0000 };
                }
                if (write_mask & 8) != 0 {
                    px_mask |= 0xFF00_0000;
                }
                let sp = pack_unorm8_rgba_u32::<IS_BGRA>(
                    f32_to_u8_unorm(src[0]) as u32,
                    f32_to_u8_unorm(src[1]) as u32,
                    f32_to_u8_unorm(src[2]) as u32,
                    f32_to_u8_unorm(src[3]) as u32,
                );
                *slot = (*slot & !px_mask) | (sp & px_mask);
            }
            MODE_LOGIC_OP => {
                let dst_ptr = (slot as *mut u32) as *mut u8;
                if IS_BGRA {
                    apply_logic_op_pixel_const::<{ sys::VK_FORMAT_B8G8R8A8_UNORM }>(
                        dst_ptr, src, logic_op, write_mask,
                    );
                } else {
                    apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R8G8B8A8_UNORM }>(
                        dst_ptr, src, logic_op, write_mask,
                    );
                }
            }
            _ => {
                let dst_ptr = (slot as *mut u32) as *mut u8;
                let src1 = load_src1_lane(src1_soa, lane, blend);
                if IS_BGRA {
                    let dst = read_rt_const::<{ sys::VK_FORMAT_B8G8R8A8_UNORM }>(dst_ptr);
                    let mut out = blend_rgba_full::<{ sys::VK_FORMAT_B8G8R8A8_UNORM }>(
                        src, src1, dst, blend, blend_constants,
                    );
                    for c in 0..4 {
                        if (write_mask & (1 << c)) == 0 {
                            out[c] = dst[c];
                        }
                    }
                    write_rt_const::<{ sys::VK_FORMAT_B8G8R8A8_UNORM }>(dst_ptr, out);
                } else {
                    let dst = read_rt_const::<{ sys::VK_FORMAT_R8G8B8A8_UNORM }>(dst_ptr);
                    let mut out = blend_rgba_full::<{ sys::VK_FORMAT_R8G8B8A8_UNORM }>(
                        src, src1, dst, blend, blend_constants,
                    );
                    for c in 0..4 {
                        if (write_mask & (1 << c)) == 0 {
                            out[c] = dst[c];
                        }
                    }
                    write_rt_const::<{ sys::VK_FORMAT_R8G8B8A8_UNORM }>(dst_ptr, out);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn write_rt_tile_unorm8<const IS_BGRA: bool>(
    tile: &mut TileU32,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    surviving_mask: u64,
    soa: &[f32; 256],
    src1_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    mode: u8,
    logic_op: sys::VkLogicOp,
) {
    if quad_base == 0 && interior {
        if surviving_mask == u64::MAX {
            match mode {
                MODE_OPAQUE_FULL => {
                    rt_tile_opaque_full_fast::<IS_BGRA, true>(tile, surviving_mask, soa);
                    return;
                }
                MODE_ALPHA_OVER => {
                    rt_tile_alpha_over_fast::<IS_BGRA, false, true>(tile, surviving_mask, soa);
                    return;
                }
                MODE_ALPHA_OVER_SAME => {
                    rt_tile_alpha_over_fast::<IS_BGRA, true, true>(tile, surviving_mask, soa);
                    return;
                }
                MODE_PREMUL_OVER => {
                    rt_tile_premul_over_fast::<IS_BGRA, true>(tile, surviving_mask, soa);
                    return;
                }
                MODE_ADDITIVE => {
                    rt_tile_additive_fast::<IS_BGRA, true>(tile, surviving_mask, soa);
                    return;
                }
                MODE_MODULATE => {
                    rt_tile_modulate_fast::<IS_BGRA, false, true>(tile, surviving_mask, soa);
                    return;
                }
                MODE_MODULATE_2X => {
                    rt_tile_modulate_fast::<IS_BGRA, true, true>(tile, surviving_mask, soa);
                    return;
                }
                MODE_SRC_ALPHA_ADD => {
                    rt_tile_extra_blend_fast::<IS_BGRA, MODE_SRC_ALPHA_ADD, true>(
                        tile,
                        surviving_mask,
                        soa,
                    );
                    return;
                }
                MODE_ONE_SRC_ALPHA => {
                    rt_tile_extra_blend_fast::<IS_BGRA, MODE_ONE_SRC_ALPHA, true>(
                        tile,
                        surviving_mask,
                        soa,
                    );
                    return;
                }
                MODE_INV_SRC_COLOR => {
                    rt_tile_extra_blend_fast::<IS_BGRA, MODE_INV_SRC_COLOR, true>(
                        tile,
                        surviving_mask,
                        soa,
                    );
                    return;
                }
                _ => {}
            }
        } else if surviving_mask != 0 {
            match mode {
                MODE_OPAQUE_FULL => {
                    rt_tile_opaque_full_fast::<IS_BGRA, false>(tile, surviving_mask, soa);
                    return;
                }
                MODE_ALPHA_OVER => {
                    rt_tile_alpha_over_fast::<IS_BGRA, false, false>(tile, surviving_mask, soa);
                    return;
                }
                MODE_ALPHA_OVER_SAME => {
                    rt_tile_alpha_over_fast::<IS_BGRA, true, false>(tile, surviving_mask, soa);
                    return;
                }
                MODE_PREMUL_OVER => {
                    rt_tile_premul_over_fast::<IS_BGRA, false>(tile, surviving_mask, soa);
                    return;
                }
                MODE_ADDITIVE => {
                    rt_tile_additive_fast::<IS_BGRA, false>(tile, surviving_mask, soa);
                    return;
                }
                MODE_MODULATE => {
                    rt_tile_modulate_fast::<IS_BGRA, false, false>(tile, surviving_mask, soa);
                    return;
                }
                MODE_MODULATE_2X => {
                    rt_tile_modulate_fast::<IS_BGRA, true, false>(tile, surviving_mask, soa);
                    return;
                }
                MODE_SRC_ALPHA_ADD => {
                    rt_tile_extra_blend_fast::<IS_BGRA, MODE_SRC_ALPHA_ADD, false>(
                        tile,
                        surviving_mask,
                        soa,
                    );
                    return;
                }
                MODE_ONE_SRC_ALPHA => {
                    rt_tile_extra_blend_fast::<IS_BGRA, MODE_ONE_SRC_ALPHA, false>(
                        tile,
                        surviving_mask,
                        soa,
                    );
                    return;
                }
                MODE_INV_SRC_COLOR => {
                    rt_tile_extra_blend_fast::<IS_BGRA, MODE_INV_SRC_COLOR, false>(
                        tile,
                        surviving_mask,
                        soa,
                    );
                    return;
                }
                _ => {}
            }
        }
    }

    write_rt_tile_unorm8_scalar::<IS_BGRA>(
        tile,
        tile_px_x,
        tile_px_y,
        width,
        height,
        interior,
        quad_base,
        surviving_mask,
        soa,
        src1_soa,
        blend,
        blend_constants,
        mode,
        logic_op,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn write_rt_tile_srgb<const FMT: u32>(
    tile: &mut TileU32,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    surviving_mask: u64,
    soa: &[f32; 256],
    src1_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    mode: u8,
    logic_op: sys::VkLogicOp,
) {
    let base_lane = (quad_base as usize) * 4;
    let write_mask = blend.write_mask;
    let mut mask = surviving_mask;
    while mask != 0 {
        let lane = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let tlane = base_lane + lane;
        if tlane >= 64 {
            continue;
        }
        if !interior {
            let (qx, qy) = Z_ORDER_QUAD_OFFSETS[tlane >> 2];
            let px = tile_px_x + (qx as i32) + ((tlane & 1) as i32);
            let py = tile_px_y + (qy as i32) + (((tlane >> 1) & 1) as i32);
            if px < 0 || py < 0 || (px as u32) >= width || (py as u32) >= height {
                continue;
            }
        }
        let dst_ptr = (&mut tile.0[tlane] as *mut u32) as *mut u8;
        let src = [soa[lane], soa[64 + lane], soa[128 + lane], soa[192 + lane]];
        match mode {
            MODE_OPAQUE_FULL => write_rt_const::<FMT>(dst_ptr, src),
            MODE_OPAQUE_MASKED => {
                let dst = read_rt_const::<FMT>(dst_ptr);
                let out = [
                    if (write_mask & 1) != 0 { src[0] } else { dst[0] },
                    if (write_mask & 2) != 0 { src[1] } else { dst[1] },
                    if (write_mask & 4) != 0 { src[2] } else { dst[2] },
                    if (write_mask & 8) != 0 { src[3] } else { dst[3] },
                ];
                write_rt_const::<FMT>(dst_ptr, out);
            }
            MODE_ALPHA_OVER => {
                let src = clamp_blend_rgba::<FMT>(src);
                let dst = clamp_blend_rgba::<FMT>(read_rt_const::<FMT>(dst_ptr));
                let sa = src[3];
                let inv_sa = 1.0 - sa;
                write_rt_const::<FMT>(
                    dst_ptr,
                    [
                        src[0] * sa + dst[0] * inv_sa,
                        src[1] * sa + dst[1] * inv_sa,
                        src[2] * sa + dst[2] * inv_sa,
                        sa + dst[3] * inv_sa,
                    ],
                );
            }
            MODE_LOGIC_OP => apply_logic_op_pixel_const::<FMT>(dst_ptr, src, logic_op, write_mask),
            _ => {
                let dst = read_rt_const::<FMT>(dst_ptr);
                let src1 = load_src1_lane(src1_soa, lane, blend);
                let mut out = blend_rgba_full::<FMT>(src, src1, dst, blend, blend_constants);
                for c in 0..4 {
                    if (write_mask & (1 << c)) == 0 {
                        out[c] = dst[c];
                    }
                }
                write_rt_const::<FMT>(dst_ptr, out);
            }
        }
    }
}

#[inline(always)]
fn rt_tile_a2b10g10r10_opaque_simd<S: Simd>(simd: S, tile: &mut TileU32, soa: &[f32; 256]) {
    let c1023 = S::f32s::splat(simd, 1023.0);
    let c3 = S::f32s::splat(simd, 3.0);
    let half = S::f32s::splat(simd, 0.5);
    let w = S::f32s::LEN;
    let mut lane = 0usize;
    while lane < 64 {
        let r = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[lane..lane + w]));
        let g = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[64 + lane..64 + lane + w]));
        let b = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[128 + lane..128 + lane + w]));
        let a = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[192 + lane..192 + lane + w]));
        let ri = S::i32s::truncate_from(r.mul_add(c1023, half)).bitcast::<S::u32s>();
        let gi = S::i32s::truncate_from(g.mul_add(c1023, half)).bitcast::<S::u32s>();
        let bi = S::i32s::truncate_from(b.mul_add(c1023, half)).bitcast::<S::u32s>();
        let ai = S::i32s::truncate_from(a.mul_add(c3, half)).bitcast::<S::u32s>();
        let packed = (ri | (gi << 10)) | ((bi << 20) | (ai << 30));
        packed.store_slice(&mut tile.0[lane..lane + w]);
        lane += w;
    }
}

#[inline(always)]
fn rt_tile_a2b10g10r10_blend_simd<S: Simd, const MODE: u8>(
    simd: S,
    tile: &mut TileU32,
    soa: &[f32; 256],
) {
    let one = S::f32s::splat(simd, 1.0);
    let c1023 = S::f32s::splat(simd, 1023.0);
    let c3 = S::f32s::splat(simd, 3.0);
    let inv1023 = S::f32s::splat(simd, 1.0 / 1023.0);
    let inv3 = S::f32s::splat(simd, 1.0 / 3.0);
    let half = S::f32s::splat(simd, 0.5);
    let m3ff = S::u32s::splat(simd, 0x3FF);
    let w = S::f32s::LEN;
    let mut lane = 0usize;
    while lane < 64 {
        let sr = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[lane..lane + w]));
        let sg = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[64 + lane..64 + lane + w]));
        let sb = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[128 + lane..128 + lane + w]));
        let sa = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[192 + lane..192 + lane + w]));
        let d = S::u32s::from_slice(simd, &tile.0[lane..lane + w]);
        let dr = S::f32s::float_from((d & m3ff).bitcast::<S::i32s>()) * inv1023;
        let dg = S::f32s::float_from(((d >> 10) & m3ff).bitcast::<S::i32s>()) * inv1023;
        let db = S::f32s::float_from(((d >> 20) & m3ff).bitcast::<S::i32s>()) * inv1023;
        let da = S::f32s::float_from((d >> 30).bitcast::<S::i32s>()) * inv3;

        let (or_, og, ob, oa) = match MODE {
            MODE_ALPHA_OVER => {
                let inv_sa = one - sa;
                (
                    sr.mul_add(sa, dr * inv_sa),
                    sg.mul_add(sa, dg * inv_sa),
                    sb.mul_add(sa, db * inv_sa),
                    da.mul_add(inv_sa, sa),
                )
            }
            MODE_ALPHA_OVER_SAME => {
                let inv_sa = one - sa;
                (
                    sr.mul_add(sa, dr * inv_sa),
                    sg.mul_add(sa, dg * inv_sa),
                    sb.mul_add(sa, db * inv_sa),
                    sa.mul_add(sa, da * inv_sa),
                )
            }
            MODE_ALPHA_OVER_RGB => {
                let inv_sa = one - sa;
                (
                    sr.mul_add(sa, dr * inv_sa),
                    sg.mul_add(sa, dg * inv_sa),
                    sb.mul_add(sa, db * inv_sa),
                    da,
                )
            }
            MODE_PREMUL_OVER => {
                let inv_sa = one - sa;
                (
                    dr.mul_add(inv_sa, sr),
                    dg.mul_add(inv_sa, sg),
                    db.mul_add(inv_sa, sb),
                    da.mul_add(inv_sa, sa),
                )
            }
            _ => (sr + dr, sg + dg, sb + db, sa + da),
        };
        let ri = S::i32s::truncate_from(clamp_unit_f32(simd, or_).mul_add(c1023, half)).bitcast::<S::u32s>();
        let gi = S::i32s::truncate_from(clamp_unit_f32(simd, og).mul_add(c1023, half)).bitcast::<S::u32s>();
        let bi = S::i32s::truncate_from(clamp_unit_f32(simd, ob).mul_add(c1023, half)).bitcast::<S::u32s>();
        let ai = S::i32s::truncate_from(clamp_unit_f32(simd, oa).mul_add(c3, half)).bitcast::<S::u32s>();
        let packed = (ri | (gi << 10)) | ((bi << 20) | (ai << 30));
        packed.store_slice(&mut tile.0[lane..lane + w]);
        lane += w;
    }
}

crate::define_simd_dispatch! {
    pub(super) unsafe fn rt_tile_a2b10g10r10_opaque_fast(tile: &mut TileU32, soa: &[f32; 256]) => rt_tile_a2b10g10r10_opaque_simd
}
crate::define_simd_dispatch! {
    pub(super) unsafe fn rt_tile_a2b10g10r10_blend_fast<const MODE: u8>(tile: &mut TileU32, soa: &[f32; 256]) => rt_tile_a2b10g10r10_blend_simd
}

#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn write_rt_tile_a2b10g10r10(
    tile: &mut TileU32,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    surviving_mask: u64,
    soa: &[f32; 256],
    src1_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    mode: u8,
    logic_op: sys::VkLogicOp,
) {
    const FMT: u32 = sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    if surviving_mask == u64::MAX && quad_base == 0 && interior {
        match mode {
            MODE_OPAQUE_FULL => {
                rt_tile_a2b10g10r10_opaque_fast(tile, soa);
                return;
            }
            MODE_ALPHA_OVER => {
                rt_tile_a2b10g10r10_blend_fast::<MODE_ALPHA_OVER>(tile, soa);
                return;
            }
            MODE_ALPHA_OVER_SAME => {
                rt_tile_a2b10g10r10_blend_fast::<MODE_ALPHA_OVER_SAME>(tile, soa);
                return;
            }
            MODE_ALPHA_OVER_RGB => {
                rt_tile_a2b10g10r10_blend_fast::<MODE_ALPHA_OVER_RGB>(tile, soa);
                return;
            }
            MODE_PREMUL_OVER => {
                rt_tile_a2b10g10r10_blend_fast::<MODE_PREMUL_OVER>(tile, soa);
                return;
            }
            MODE_ADDITIVE => {
                rt_tile_a2b10g10r10_blend_fast::<MODE_ADDITIVE>(tile, soa);
                return;
            }
            _ => {}
        }
    }

    let base_lane = (quad_base as usize) * 4;
    let write_mask = blend.write_mask;
    let mut mask = surviving_mask;
    while mask != 0 {
        let lane = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let tlane = base_lane + lane;
        if tlane >= 64 {
            continue;
        }
        if !interior {
            let (qx, qy) = Z_ORDER_QUAD_OFFSETS[tlane >> 2];
            let px = tile_px_x + (qx as i32) + ((tlane & 1) as i32);
            let py = tile_px_y + (qy as i32) + (((tlane >> 1) & 1) as i32);
            if px < 0 || py < 0 || (px as u32) >= width || (py as u32) >= height {
                continue;
            }
        }
        let dst_ptr = (&mut tile.0[tlane] as *mut u32) as *mut u8;
        let src = [soa[lane], soa[64 + lane], soa[128 + lane], soa[192 + lane]];
        match mode {
            MODE_OPAQUE_FULL => write_rt_const::<FMT>(dst_ptr, src),
            MODE_OPAQUE_MASKED => {
                let dst = read_rt_const::<FMT>(dst_ptr);
                let out = [
                    if (write_mask & 1) != 0 { src[0] } else { dst[0] },
                    if (write_mask & 2) != 0 { src[1] } else { dst[1] },
                    if (write_mask & 4) != 0 { src[2] } else { dst[2] },
                    if (write_mask & 8) != 0 { src[3] } else { dst[3] },
                ];
                write_rt_const::<FMT>(dst_ptr, out);
            }
            MODE_ALPHA_OVER => {
                let src = clamp_blend_rgba::<FMT>(src);
                let dst = clamp_blend_rgba::<FMT>(read_rt_const::<FMT>(dst_ptr));
                let sa = src[3];
                let inv_sa = 1.0 - sa;
                write_rt_const::<FMT>(
                    dst_ptr,
                    [
                        src[0] * sa + dst[0] * inv_sa,
                        src[1] * sa + dst[1] * inv_sa,
                        src[2] * sa + dst[2] * inv_sa,
                        sa + dst[3] * inv_sa,
                    ],
                );
            }
            MODE_ALPHA_OVER_SAME => {
                let src = clamp_blend_rgba::<FMT>(src);
                let dst = clamp_blend_rgba::<FMT>(read_rt_const::<FMT>(dst_ptr));
                let sa = src[3];
                let inv_sa = 1.0 - sa;
                write_rt_const::<FMT>(
                    dst_ptr,
                    [
                        src[0] * sa + dst[0] * inv_sa,
                        src[1] * sa + dst[1] * inv_sa,
                        src[2] * sa + dst[2] * inv_sa,
                        sa * sa + dst[3] * inv_sa,
                    ],
                );
            }
            MODE_ALPHA_OVER_RGB => {
                if src[3] > 0.0 {
                    let prev = tile.0[tlane];
                    let sa = src[3].clamp(0.0, 1.0);
                    let inv_sa = 1.0 - sa;
                    let sr = src[0].clamp(0.0, 1.0);
                    let sg = src[1].clamp(0.0, 1.0);
                    let sb = src[2].clamp(0.0, 1.0);
                    let dr = (prev & 0x3FF) as f32 * (1.0 / 1023.0);
                    let dg = ((prev >> 10) & 0x3FF) as f32 * (1.0 / 1023.0);
                    let db = ((prev >> 20) & 0x3FF) as f32 * (1.0 / 1023.0);
                    let ri = ((sr * sa + dr * inv_sa).clamp(0.0, 1.0) * 1023.0 + 0.5) as u32;
                    let gi = ((sg * sa + dg * inv_sa).clamp(0.0, 1.0) * 1023.0 + 0.5) as u32;
                    let bi = ((sb * sa + db * inv_sa).clamp(0.0, 1.0) * 1023.0 + 0.5) as u32;
                    tile.0[tlane] = (prev & 0xC000_0000) | ri | (gi << 10) | (bi << 20);
                }
            }
            MODE_PREMUL_OVER => {
                let src = clamp_blend_rgba::<FMT>(src);
                let dst = clamp_blend_rgba::<FMT>(read_rt_const::<FMT>(dst_ptr));
                let inv_sa = 1.0 - src[3];
                write_rt_const::<FMT>(
                    dst_ptr,
                    [
                        src[0] + dst[0] * inv_sa,
                        src[1] + dst[1] * inv_sa,
                        src[2] + dst[2] * inv_sa,
                        src[3] + dst[3] * inv_sa,
                    ],
                );
            }
            MODE_ADDITIVE => {
                let src = clamp_blend_rgba::<FMT>(src);
                let dst = clamp_blend_rgba::<FMT>(read_rt_const::<FMT>(dst_ptr));
                write_rt_const::<FMT>(
                    dst_ptr,
                    [
                        src[0] + dst[0],
                        src[1] + dst[1],
                        src[2] + dst[2],
                        src[3] + dst[3],
                    ],
                );
            }
            MODE_LOGIC_OP => {
                apply_logic_op_pixel_const::<FMT>(dst_ptr, src, logic_op, write_mask);
            }
            _ => {
                let dst = read_rt_const::<FMT>(dst_ptr);
                let src1 = load_src1_lane(src1_soa, lane, blend);
                let mut out = blend_rgba_full::<FMT>(src, src1, dst, blend, blend_constants);
                for c in 0..4 {
                    if (write_mask & (1 << c)) == 0 {
                        out[c] = dst[c];
                    }
                }
                write_rt_const::<FMT>(dst_ptr, out);
            }
        }
    }
}

/// Write a fragment wave directly into an L1-resident quad-linear 8×8 `TileU32`.
/// Uses AVX2 0.16 fixed-point blending for linear UNORM8 targets and linear FP for sRGB.
#[allow(clippy::too_many_arguments)]
#[inline]
#[cfg(test)]
pub unsafe fn write_rt_tile_u32(
    tile: &mut TileU32,
    format: sys::VkFormat,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    surviving_mask: u64,
    soa: &[f32; 256],
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    logic_op_enable: bool,
    logic_op: sys::VkLogicOp,
) {
    let mode = classify_rop_mode(format, blend, logic_op_enable);
    match format {
        sys::VK_FORMAT_B8G8R8A8_UNORM => write_rt_tile_unorm8::<true>(
            tile,
            tile_px_x,
            tile_px_y,
            width,
            height,
            interior,
            quad_base,
            surviving_mask,
            soa,
            core::ptr::null(),
            blend,
            blend_constants,
            mode,
            logic_op,
        ),
        sys::VK_FORMAT_R8G8B8A8_SRGB | sys::VK_FORMAT_A8B8G8R8_SRGB_PACK32 => {
            write_rt_tile_srgb::<{ sys::VK_FORMAT_R8G8B8A8_SRGB }>(
                tile,
                tile_px_x,
                tile_px_y,
                width,
                height,
                interior,
                quad_base,
                surviving_mask,
                soa,
                core::ptr::null(),
                blend,
                blend_constants,
                mode,
                logic_op,
            )
        }
        sys::VK_FORMAT_B8G8R8A8_SRGB => write_rt_tile_srgb::<{ sys::VK_FORMAT_B8G8R8A8_SRGB }>(
            tile,
            tile_px_x,
            tile_px_y,
            width,
            height,
            interior,
            quad_base,
            surviving_mask,
            soa,
            core::ptr::null(),
            blend,
            blend_constants,
            mode,
            logic_op,
        ),
        sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 => write_rt_tile_a2b10g10r10(
            tile,
            tile_px_x,
            tile_px_y,
            width,
            height,
            interior,
            quad_base,
            surviving_mask,
            soa,
            core::ptr::null(),
            blend,
            blend_constants,
            mode,
            logic_op,
        ),
        _ => write_rt_tile_unorm8::<false>(
            tile,
            tile_px_x,
            tile_px_y,
            width,
            height,
            interior,
            quad_base,
            surviving_mask,
            soa,
            core::ptr::null(),
            blend,
            blend_constants,
            mode,
            logic_op,
        ),
    }
}

// ============================================================================
// Monomorphized Unified-Tile Color ROP Backend (`RtTileFn`: 1B/2B/4B/8B/16B)
// ============================================================================

/// Pre-resolved per-draw Color RT ROP operating directly on an L1/L2-resident quad-linear
/// 8×8 tile (`tile_ptr`: `64 * bpp` bytes, 64B aligned) inside `SuperTileCache`.
pub type RtTileFn = unsafe fn(
    tile_ptr: *mut u8,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    surviving_mask: u64,
    soa: &[f32; 256],
    src1_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    logic_op: sys::VkLogicOp,
);

#[inline(always)]
unsafe fn rt_tile_rgba32f_opaque_full_simd<S: Simd>(
    simd: S,
    tile_ptr: *mut u8,
    soa: &[f32; 256],
) {
    let dst = core::slice::from_raw_parts_mut(tile_ptr as *mut f32, 256);
    let mut lane = 0usize;
    while lane < 64 {
        let r = f32x4::from_slice(simd, &soa[lane..lane + 4]);
        let g = f32x4::from_slice(simd, &soa[64 + lane..68 + lane]);
        let b = f32x4::from_slice(simd, &soa[128 + lane..132 + lane]);
        let a = f32x4::from_slice(simd, &soa[192 + lane..196 + lane]);
        f32x4::store_four_interleaved([r, g, b, a], &mut dst[lane * 4..lane * 4 + 16]);
        lane += 4;
    }
}

crate::define_simd_dispatch! {
    pub(super) unsafe fn rt_tile_rgba32f_opaque_full_fast(tile_ptr: *mut u8, soa: &[f32; 256]) => rt_tile_rgba32f_opaque_full_simd
}

unsafe fn rt_tile_fast_unorm8<const IS_BGRA: bool, const MODE: u8>(
    tile_ptr: *mut u8,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    surviving_mask: u64,
    soa: &[f32; 256],
    src1_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    logic_op: sys::VkLogicOp,
) {
    write_rt_tile_unorm8::<IS_BGRA>(
        &mut *(tile_ptr as *mut TileU32),
        tile_px_x,
        tile_px_y,
        width,
        height,
        interior,
        quad_base,
        surviving_mask,
        soa,
        src1_soa,
        blend,
        blend_constants,
        MODE,
        logic_op,
    );
}

unsafe fn rt_tile_fast_srgb<const FMT: u32, const MODE: u8>(
    tile_ptr: *mut u8,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    surviving_mask: u64,
    soa: &[f32; 256],
    src1_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    logic_op: sys::VkLogicOp,
) {
    write_rt_tile_srgb::<FMT>(
        &mut *(tile_ptr as *mut TileU32),
        tile_px_x,
        tile_px_y,
        width,
        height,
        interior,
        quad_base,
        surviving_mask,
        soa,
        src1_soa,
        blend,
        blend_constants,
        MODE,
        logic_op,
    );
}

unsafe fn rt_tile_fast_a2b10g10r10<const MODE: u8>(
    tile_ptr: *mut u8,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    surviving_mask: u64,
    soa: &[f32; 256],
    src1_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    logic_op: sys::VkLogicOp,
) {
    write_rt_tile_a2b10g10r10(
        &mut *(tile_ptr as *mut TileU32),
        tile_px_x,
        tile_px_y,
        width,
        height,
        interior,
        quad_base,
        surviving_mask,
        soa,
        src1_soa,
        blend,
        blend_constants,
        MODE,
        logic_op,
    );
}

unsafe fn rt_tile_const_impl<const FMT: u32, const MODE: u8>(
    tile_ptr: *mut u8,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    surviving_mask: u64,
    soa: &[f32; 256],
    src1_color_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    logic_op: sys::VkLogicOp,
) {
    if surviving_mask == 0 {
        return;
    }
    let write_mask = blend.write_mask;
    if MODE != MODE_OPAQUE_FULL && write_mask == 0 {
        return;
    }

    if FMT == sys::VK_FORMAT_R32G32B32A32_SFLOAT
        && MODE == MODE_OPAQUE_FULL
        && interior
        && quad_base == 0
        && surviving_mask == u64::MAX
    {
        rt_tile_rgba32f_opaque_full_fast(tile_ptr, soa);
        return;
    }

    let bpp = rt_fmt_bpp::<FMT>();
    let base_lane = (quad_base as usize) * 4;
    let mut m = surviving_mask;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
        let tlane = base_lane + lane;
        if tlane >= 64 {
            continue;
        }
        if !interior {
            let (qx, qy) = Z_ORDER_QUAD_OFFSETS[tlane >> 2];
            let px = tile_px_x + (qx as i32) + ((tlane & 1) as i32);
            let py = tile_px_y + (qy as i32) + (((tlane >> 1) & 1) as i32);
            if px < 0 || py < 0 || (px as u32) >= width || (py as u32) >= height {
                continue;
            }
        }
        let dst_ptr = tile_ptr.add(tlane * bpp);
        let src = [soa[lane], soa[64 + lane], soa[128 + lane], soa[192 + lane]];
        apply_rt_pixel_const::<FMT, MODE>(
            dst_ptr,
            src,
            src1_color_soa,
            lane,
            blend,
            blend_constants,
            logic_op,
            write_mask,
        );
    }
}

macro_rules! dispatch_rt_tile_mode {
    ($fmt:expr, $mode:expr) => {
        match $mode {
            MODE_OPAQUE_FULL => rt_tile_const_impl::<$fmt, MODE_OPAQUE_FULL>,
            MODE_OPAQUE_MASKED => rt_tile_const_impl::<$fmt, MODE_OPAQUE_MASKED>,
            MODE_ALPHA_OVER => rt_tile_const_impl::<$fmt, MODE_ALPHA_OVER>,
            MODE_PREMUL_OVER => rt_tile_const_impl::<$fmt, MODE_PREMUL_OVER>,
            MODE_ADDITIVE => rt_tile_const_impl::<$fmt, MODE_ADDITIVE>,
            MODE_LOGIC_OP => rt_tile_const_impl::<$fmt, MODE_LOGIC_OP>,
            _ => rt_tile_const_impl::<$fmt, MODE_GENERIC_BLEND>,
        }
    };
}

macro_rules! dispatch_rt_tile_fast_unorm8 {
    ($is_bgra:expr, $mode:expr) => {
        match $mode {
            MODE_OPAQUE_FULL => rt_tile_fast_unorm8::<$is_bgra, MODE_OPAQUE_FULL>,
            MODE_OPAQUE_MASKED => rt_tile_fast_unorm8::<$is_bgra, MODE_OPAQUE_MASKED>,
            MODE_ALPHA_OVER => rt_tile_fast_unorm8::<$is_bgra, MODE_ALPHA_OVER>,
            MODE_ALPHA_OVER_SAME => rt_tile_fast_unorm8::<$is_bgra, MODE_ALPHA_OVER_SAME>,
            MODE_ALPHA_OVER_RGB => rt_tile_fast_unorm8::<$is_bgra, MODE_ALPHA_OVER_RGB>,
            MODE_PREMUL_OVER => rt_tile_fast_unorm8::<$is_bgra, MODE_PREMUL_OVER>,
            MODE_ADDITIVE => rt_tile_fast_unorm8::<$is_bgra, MODE_ADDITIVE>,
            MODE_MODULATE => rt_tile_fast_unorm8::<$is_bgra, MODE_MODULATE>,
            MODE_MODULATE_2X => rt_tile_fast_unorm8::<$is_bgra, MODE_MODULATE_2X>,
            MODE_SRC_ALPHA_ADD => rt_tile_fast_unorm8::<$is_bgra, MODE_SRC_ALPHA_ADD>,
            MODE_ONE_SRC_ALPHA => rt_tile_fast_unorm8::<$is_bgra, MODE_ONE_SRC_ALPHA>,
            MODE_INV_SRC_COLOR => rt_tile_fast_unorm8::<$is_bgra, MODE_INV_SRC_COLOR>,
            MODE_LOGIC_OP => rt_tile_fast_unorm8::<$is_bgra, MODE_LOGIC_OP>,
            _ => rt_tile_fast_unorm8::<$is_bgra, MODE_GENERIC_BLEND>,
        }
    };
}

macro_rules! dispatch_rt_tile_fast_srgb {
    ($fmt:expr, $mode:expr) => {
        match $mode {
            MODE_OPAQUE_FULL => rt_tile_fast_srgb::<$fmt, MODE_OPAQUE_FULL>,
            MODE_OPAQUE_MASKED => rt_tile_fast_srgb::<$fmt, MODE_OPAQUE_MASKED>,
            MODE_ALPHA_OVER => rt_tile_fast_srgb::<$fmt, MODE_ALPHA_OVER>,
            MODE_ALPHA_OVER_SAME => rt_tile_fast_srgb::<$fmt, MODE_ALPHA_OVER_SAME>,
            MODE_PREMUL_OVER => rt_tile_fast_srgb::<$fmt, MODE_PREMUL_OVER>,
            MODE_ADDITIVE => rt_tile_fast_srgb::<$fmt, MODE_ADDITIVE>,
            MODE_LOGIC_OP => rt_tile_fast_srgb::<$fmt, MODE_LOGIC_OP>,
            _ => rt_tile_fast_srgb::<$fmt, MODE_GENERIC_BLEND>,
        }
    };
}

macro_rules! dispatch_rt_tile_fast_a2b10 {
    ($mode:expr) => {
        match $mode {
            MODE_OPAQUE_FULL => rt_tile_fast_a2b10g10r10::<MODE_OPAQUE_FULL>,
            MODE_OPAQUE_MASKED => rt_tile_fast_a2b10g10r10::<MODE_OPAQUE_MASKED>,
            MODE_ALPHA_OVER => rt_tile_fast_a2b10g10r10::<MODE_ALPHA_OVER>,
            MODE_ALPHA_OVER_SAME => rt_tile_fast_a2b10g10r10::<MODE_ALPHA_OVER_SAME>,
            MODE_ALPHA_OVER_RGB => rt_tile_fast_a2b10g10r10::<MODE_ALPHA_OVER_RGB>,
            MODE_PREMUL_OVER => rt_tile_fast_a2b10g10r10::<MODE_PREMUL_OVER>,
            MODE_ADDITIVE => rt_tile_fast_a2b10g10r10::<MODE_ADDITIVE>,
            MODE_LOGIC_OP => rt_tile_fast_a2b10g10r10::<MODE_LOGIC_OP>,
            _ => rt_tile_fast_a2b10g10r10::<MODE_GENERIC_BLEND>,
        }
    };
}

/// Resolve the monomorphized tile-cache Color RT wave function once per draw for a single
/// 1× attachment cached in `SuperTileCache`.
pub fn resolve_rt_tile_fn(
    format: sys::VkFormat,
    blend: &ColorBlendState,
    logic_op_enable: bool,
) -> Option<RtTileFn> {
    cached_color_tile_layout(format, 1)?;
    let mode = classify_rop_mode(format, blend, logic_op_enable);
    let f: RtTileFn = match format {
        sys::VK_FORMAT_R8G8B8A8_UNORM | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32 => {
            dispatch_rt_tile_fast_unorm8!(false, mode)
        }
        sys::VK_FORMAT_B8G8R8A8_UNORM => dispatch_rt_tile_fast_unorm8!(true, mode),
        sys::VK_FORMAT_R8G8B8A8_SRGB | sys::VK_FORMAT_A8B8G8R8_SRGB_PACK32 => {
            dispatch_rt_tile_fast_srgb!({ sys::VK_FORMAT_R8G8B8A8_SRGB }, mode)
        }
        sys::VK_FORMAT_B8G8R8A8_SRGB => {
            dispatch_rt_tile_fast_srgb!({ sys::VK_FORMAT_B8G8R8A8_SRGB }, mode)
        }
        sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 => dispatch_rt_tile_fast_a2b10!(mode),
        sys::VK_FORMAT_R8_UNORM => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8_UNORM }, mode),
        sys::VK_FORMAT_R8_SRGB => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8_SRGB }, mode),
        sys::VK_FORMAT_R8G8_UNORM => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8G8_UNORM }, mode),
        sys::VK_FORMAT_R8G8_SRGB => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8G8_SRGB }, mode),
        sys::VK_FORMAT_R8_SNORM => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8_SNORM }, mode),
        sys::VK_FORMAT_R8G8_SNORM => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8G8_SNORM }, mode),
        sys::VK_FORMAT_R8G8B8A8_SNORM | sys::VK_FORMAT_A8B8G8R8_SNORM_PACK32 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8G8B8A8_SNORM }, mode)
        }
        sys::VK_FORMAT_B8G8R8A8_SNORM => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_B8G8R8A8_SNORM }, mode)
        }
        sys::VK_FORMAT_R5G6B5_UNORM_PACK16 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R5G6B5_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_B5G6R5_UNORM_PACK16 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_B5G6R5_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_R5G5B5A1_UNORM_PACK16 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R5G5B5A1_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_B5G5R5A1_UNORM_PACK16 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_B5G5R5A1_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A1R5G5B5_UNORM_PACK16 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_A1R5G5B5_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A1B5G5R5_UNORM_PACK16 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_A1B5G5R5_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A8_UNORM => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_A8_UNORM }, mode)
        }
        sys::VK_FORMAT_R4G4B4A4_UNORM_PACK16 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R4G4B4A4_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_B4G4R4A4_UNORM_PACK16 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_B4G4R4A4_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A4R4G4B4_UNORM_PACK16 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_A4R4G4B4_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A4B4G4R4_UNORM_PACK16 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_A4B4G4R4_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A2B10G10R10_UINT_PACK32 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_A2B10G10R10_UINT_PACK32 }, mode)
        }
        sys::VK_FORMAT_A2R10G10B10_UNORM_PACK32 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_A2R10G10B10_UNORM_PACK32 }, mode)
        }
        sys::VK_FORMAT_A2R10G10B10_UINT_PACK32 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_A2R10G10B10_UINT_PACK32 }, mode)
        }
        sys::VK_FORMAT_B10G11R11_UFLOAT_PACK32 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_B10G11R11_UFLOAT_PACK32 }, mode)
        }
        sys::VK_FORMAT_R16_UNORM => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16_UNORM }, mode),
        sys::VK_FORMAT_R16G16_UNORM => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16G16_UNORM }, mode)
        }
        sys::VK_FORMAT_R16G16B16A16_UNORM => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16G16B16A16_UNORM }, mode)
        }
        sys::VK_FORMAT_R16_SNORM => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16_SNORM }, mode),
        sys::VK_FORMAT_R16G16_SNORM => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16G16_SNORM }, mode)
        }
        sys::VK_FORMAT_R16G16B16A16_SNORM => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16G16B16A16_SNORM }, mode)
        }
        sys::VK_FORMAT_R16_SFLOAT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16_SFLOAT }, mode),
        sys::VK_FORMAT_R16G16_SFLOAT => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16G16_SFLOAT }, mode)
        }
        sys::VK_FORMAT_R16G16B16A16_SFLOAT => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16G16B16A16_SFLOAT }, mode)
        }
        sys::VK_FORMAT_R32_SFLOAT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R32_SFLOAT }, mode),
        sys::VK_FORMAT_R32G32_SFLOAT => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R32G32_SFLOAT }, mode)
        }
        sys::VK_FORMAT_R32G32B32A32_SFLOAT => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R32G32B32A32_SFLOAT }, mode)
        }
        sys::VK_FORMAT_R8_UINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8_UINT }, mode),
        sys::VK_FORMAT_R8_SINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8_SINT }, mode),
        sys::VK_FORMAT_R8G8_UINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8G8_UINT }, mode),
        sys::VK_FORMAT_R8G8_SINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8G8_SINT }, mode),
        sys::VK_FORMAT_R8G8B8A8_UINT | sys::VK_FORMAT_A8B8G8R8_UINT_PACK32 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8G8B8A8_UINT }, mode)
        }
        sys::VK_FORMAT_R8G8B8A8_SINT | sys::VK_FORMAT_A8B8G8R8_SINT_PACK32 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8G8B8A8_SINT }, mode)
        }
        sys::VK_FORMAT_R16_UINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16_UINT }, mode),
        sys::VK_FORMAT_R16_SINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16_SINT }, mode),
        sys::VK_FORMAT_R16G16_UINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16G16_UINT }, mode),
        sys::VK_FORMAT_R16G16_SINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16G16_SINT }, mode),
        sys::VK_FORMAT_R16G16B16A16_UINT => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16G16B16A16_UINT }, mode)
        }
        sys::VK_FORMAT_R16G16B16A16_SINT => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16G16B16A16_SINT }, mode)
        }
        sys::VK_FORMAT_R32_UINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R32_UINT }, mode),
        sys::VK_FORMAT_R32_SINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R32_SINT }, mode),
        sys::VK_FORMAT_R32G32_UINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R32G32_UINT }, mode),
        sys::VK_FORMAT_R32G32_SINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R32G32_SINT }, mode),
        sys::VK_FORMAT_R32G32B32A32_UINT => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R32G32B32A32_UINT }, mode)
        }
        sys::VK_FORMAT_R32G32B32A32_SINT => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R32G32B32A32_SINT }, mode)
        }
        _ => return None,
    };
    Some(f)
}

#[cfg(test)]
mod tests {
    use fearless_simd::{prelude::*, Level};

    const CLAMP_INPUTS: [f32; 9] = [
        f32::NAN,
        -f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0,
        0.0,
        -0.5,
        0.5,
        1.5,
    ];
    const CLAMP_EXPECTED: [f32; 9] = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0];

    fn check_clamp_unit_simd<S: Simd>(simd: S) {
        let w = S::f32s::LEN;
        let mut padded = [0.0f32; 64];
        padded[..CLAMP_INPUTS.len()].copy_from_slice(&CLAMP_INPUTS);
        let mut out = [0.0f32; 64];
        let mut lane = 0usize;
        while lane < CLAMP_INPUTS.len() {
            let clamped =
                super::clamp_unit_f32(simd, S::f32s::from_slice(simd, &padded[lane..lane + w]));
            clamped.store_slice(&mut out[lane..lane + w]);
            lane += w;
        }
        for (i, &expected) in CLAMP_EXPECTED.iter().enumerate() {
            let got = out[i];
            assert!(!got.is_nan(), "clamp_unit_f32 produced NaN for input {i}");
            assert_eq!(got, expected, "clamp_unit_f32 mismatch for input {i}");
        }
    }

    #[test]
    fn clamp_unit_f32_matches_vulkan_nan_and_range_semantics() {
        // `Fallback` is not compiled on x86_64 baseline targets unless
        // `fearless_simd/force_support_fallback` is enabled. Its max/min implementation is
        // `f32::max`/`f32::min`, so verify that exact scalar formula as well.
        for (&x, &expected) in CLAMP_INPUTS.iter().zip(CLAMP_EXPECTED.iter()) {
            let scalar = f32::max(x, 0.0).min(1.0);
            assert!(!scalar.is_nan(), "fallback formula produced NaN for {x}");
            assert_eq!(scalar, expected, "fallback formula mismatch for {x}");
        }

        let level = Level::new();
        fearless_simd::dispatch!(level, simd => check_clamp_unit_simd(simd));
    }
}
