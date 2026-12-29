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

//! Depth/stencil format helpers, D16/D24 quantization, attachment clears (with portable
//! `fearless_simd` D32S8 clear), compare/stencil ops, and linear wave accessors.

use fearless_simd::prelude::*;
use vrooom_rast::{PixelRect, TriangleSetup, Z_ORDER_QUAD_OFFSETS};
use vrooom_vk::sys;

use crate::types::ActiveAttachment;

use super::tile::write_d32f_linear_full_tile_fast;

/// Returns true if `format` is a 32bpp depth/stencil format cached in `SuperTileCache`.
#[inline(always)]
pub const fn is_cached_depth_32_format(format: sys::VkFormat) -> bool {
    matches!(
        format,
        sys::VK_FORMAT_D32_SFLOAT
            | sys::VK_FORMAT_D24_UNORM_S8_UINT
            | sys::VK_FORMAT_X8_D24_UNORM_PACK32
    )
}

/// Returns `(quarter_units, tile_bpp)` if `(format, samples)` can live in the unified 4-quarter
/// (`4 × 16 KiB`) super-tile depth/stencil cache:
/// - `samples == 1`:
///   - `S8_UINT` -> `1` quarter (`1` B/px, `64 B/tile`)
///   - `D16_UNORM` -> `1` quarter (`2` B/px, `128 B/tile`)
///   - `D32_SFLOAT` / `D24_UNORM_S8_UINT` / `X8_D24_UNORM_PACK32` -> `1` quarter (`4` B/px, `256 B/tile`)
///   - `D32_SFLOAT_S8_UINT` -> `2` quarters (`8` B/px, `512 B/tile`)
/// - `samples == 4`:
///   - `S8_UINT` -> `1` quarter (`1` B/px `TileMsaa4S8`, `256 B/tile`)
///   - `D32_SFLOAT` / `D24_UNORM_S8_UINT` / `X8_D24_UNORM_PACK32` -> `4` quarters (`4` B/px `TileMsaa4`)
///   - `D32_SFLOAT_S8_UINT` -> `4` quarters (`8` B/px split `TileMsaa4` depth + `TileMsaa4S8` stencil)
#[inline(always)]
pub const fn cached_depth_tile_layout(format: sys::VkFormat, samples: u32) -> Option<(u8, u8)> {
    if samples > 1 {
        if samples == 4 {
            if format == sys::VK_FORMAT_S8_UINT {
                return Some((1, 1));
            }
            if is_cached_depth_32_format(format) {
                return Some((4, 4));
            }
            if format == sys::VK_FORMAT_D32_SFLOAT_S8_UINT {
                return Some((4, 8));
            }
        }
        return None;
    }
    match format {
        sys::VK_FORMAT_S8_UINT => Some((1, 1)),
        sys::VK_FORMAT_D16_UNORM => Some((1, 2)),
        sys::VK_FORMAT_D32_SFLOAT
        | sys::VK_FORMAT_D24_UNORM_S8_UINT
        | sys::VK_FORMAT_X8_D24_UNORM_PACK32 => Some((1, 4)),
        sys::VK_FORMAT_D32_SFLOAT_S8_UINT => Some((2, 8)),
        _ => None,
    }
}

pub(super) const D24_MAX_F64: f64 = 16_777_215.0; // (1 << 24) - 1 (not exact in f32!)
pub(super) const D24_INV_F64: f64 = 1.0 / D24_MAX_F64;
pub(super) const D16_MAX: f32 = 65_535.0;
pub(super) const D16_INV: f32 = 1.0 / D16_MAX;

#[inline(always)]
pub(super) fn d24_to_f32(raw: u32) -> f32 {
    (((raw & 0x00FF_FFFF) as f64) * D24_INV_F64) as f32
}

/// Per-face Vulkan stencil state (`front` or `back`).
#[derive(Copy, Clone, Debug)]
pub struct StencilFaceState {
    pub fail_op: sys::VkStencilOp,
    pub pass_op: sys::VkStencilOp,
    pub depth_fail_op: sys::VkStencilOp,
    pub compare_op: sys::VkCompareOp,
    pub compare_mask: u32,
    pub write_mask: u32,
    pub reference: u32,
}

impl Default for StencilFaceState {
    fn default() -> Self {
        Self {
            fail_op: sys::VK_STENCIL_OP_KEEP,
            pass_op: sys::VK_STENCIL_OP_KEEP,
            depth_fail_op: sys::VK_STENCIL_OP_KEEP,
            compare_op: sys::VK_COMPARE_OP_ALWAYS,
            compare_mask: 0xFF,
            write_mask: 0xFF,
            reference: 0,
        }
    }
}

impl From<&sys::VkStencilOpState> for StencilFaceState {
    fn from(s: &sys::VkStencilOpState) -> Self {
        Self {
            fail_op: s.failOp,
            pass_op: s.passOp,
            depth_fail_op: s.depthFailOp,
            compare_op: s.compareOp,
            compare_mask: s.compareMask,
            write_mask: s.writeMask,
            reference: s.reference,
        }
    }
}

#[inline]
pub fn format_has_depth(fmt: sys::VkFormat) -> bool {
    matches!(
        fmt,
        sys::VK_FORMAT_D16_UNORM
            | sys::VK_FORMAT_X8_D24_UNORM_PACK32
            | sys::VK_FORMAT_D32_SFLOAT
            | sys::VK_FORMAT_D16_UNORM_S8_UINT
            | sys::VK_FORMAT_D24_UNORM_S8_UINT
            | sys::VK_FORMAT_D32_SFLOAT_S8_UINT
    )
}

#[inline]
pub fn format_has_stencil(fmt: sys::VkFormat) -> bool {
    matches!(
        fmt,
        sys::VK_FORMAT_S8_UINT
            | sys::VK_FORMAT_D16_UNORM_S8_UINT
            | sys::VK_FORMAT_D24_UNORM_S8_UINT
            | sys::VK_FORMAT_D32_SFLOAT_S8_UINT
    )
}

/// Storage bytes per pixel for depth/stencil formats (4B aligned for D16S8/D24S8/D32F, 8B for D32FS8).
pub use vrooom_vk::depth_stencil_bpp;

#[inline]
pub fn quantize_d24(z: f32) -> u32 {
    (((z.clamp(0.0, 1.0) as f64) * D24_MAX_F64).round_ties_even() as u32).min(0x00FF_FFFF)
}

#[inline]
pub fn quantize_d16(z: f32) -> u16 {
    (((z.clamp(0.0, 1.0) as f64) * (D16_MAX as f64) + 0.5) as u32).min(0xFFFF) as u16
}

/// Convert a fragment depth value to the exact representable depth of `FMT` prior to
/// depth-test comparison and Hi-Z bounds tracking (Vulkan spec §27.10).
#[inline(always)]
pub(super) fn quantize_depth_const<const FMT: u32>(z: f32) -> f32 {
    match FMT {
        sys::VK_FORMAT_D24_UNORM_S8_UINT | sys::VK_FORMAT_X8_D24_UNORM_PACK32 => {
            d24_to_f32(quantize_d24(z))
        }
        sys::VK_FORMAT_D16_UNORM | sys::VK_FORMAT_D16_UNORM_S8_UINT => {
            (quantize_d16(z) as f32) * D16_INV
        }
        _ => z,
    }
}

#[inline(always)]
pub fn quantize_depth_for_format(format: sys::VkFormat, z: f32) -> f32 {
    match format {
        sys::VK_FORMAT_D24_UNORM_S8_UINT | sys::VK_FORMAT_X8_D24_UNORM_PACK32 => {
            d24_to_f32(quantize_d24(z))
        }
        sys::VK_FORMAT_D16_UNORM | sys::VK_FORMAT_D16_UNORM_S8_UINT => {
            (quantize_d16(z) as f32) * D16_INV
        }
        _ => z,
    }
}

/// Update conservative Hi-Z `[z_min, z_max]` with a written depth value `z`,
/// poisoning to `(-inf, +inf)` if `z` is `NaN` so Hi-Z never silently drops NaN writes.
#[inline(always)]
pub(super) fn accum_z_bounds(z_min: &mut f32, z_max: &mut f32, z: f32) {
    if z.is_nan() {
        *z_min = f32::NEG_INFINITY;
        *z_max = f32::INFINITY;
    } else {
        *z_min = (*z_min).min(z);
        *z_max = (*z_max).max(z);
    }
}

/// Read `(depth_f32, stencil_u8)` at pixel `(ux, uy)` and sample `s` from a depth/stencil attachment.
#[inline]
pub unsafe fn read_depth_stencil_sample(
    att: &ActiveAttachment,
    ux: u32,
    uy: u32,
    s: usize,
) -> (f32, u8) {
    let p = att.ptr.add(
        s * (att.sample_stride as usize)
            + (uy as usize) * (att.row_stride as usize)
            + (ux as usize) * (att.bpp as usize),
    );
    match att.format {
        // Primary packed 24-bit Z + 8-bit Stencil: [23:0] = D24_UNORM, [31:24] = S8_UINT
        sys::VK_FORMAT_D24_UNORM_S8_UINT => {
            let v = core::ptr::read_unaligned(p as *const u32);
            (d24_to_f32(v), (v >> 24) as u8)
        }
        sys::VK_FORMAT_X8_D24_UNORM_PACK32 => {
            let v = core::ptr::read_unaligned(p as *const u32);
            (d24_to_f32(v), 0)
        }
        sys::VK_FORMAT_D32_SFLOAT => (core::ptr::read_unaligned(p as *const f32), 0),
        sys::VK_FORMAT_D32_SFLOAT_S8_UINT => {
            (core::ptr::read_unaligned(p as *const f32), *p.add(4))
        }
        sys::VK_FORMAT_D16_UNORM => (
            (core::ptr::read_unaligned(p as *const u16) as f32) * D16_INV,
            0,
        ),
        sys::VK_FORMAT_D16_UNORM_S8_UINT => {
            let v = core::ptr::read_unaligned(p as *const u32);
            (((v & 0xFFFF) as f32) * D16_INV, ((v >> 16) & 0xFF) as u8)
        }
        sys::VK_FORMAT_S8_UINT => (1.0, *p),
        _ => (core::ptr::read_unaligned(p as *const f32), 0),
    }
}

/// Read `(depth_f32, stencil_u8)` at pixel `(ux, uy)` (sample 0) from a depth/stencil attachment.
#[cfg(test)]
#[inline]
pub unsafe fn read_depth_stencil(att: &ActiveAttachment, ux: u32, uy: u32) -> (f32, u8) {
    read_depth_stencil_sample(att, ux, uy, 0)
}

/// Write depth and/or stencil at pixel `(ux, uy)` and sample `s` without clobbering the untouched channel.
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn write_depth_stencil_sample(
    att: &ActiveAttachment,
    ux: u32,
    uy: u32,
    s: usize,
    write_depth: bool,
    depth: f32,
    write_stencil: bool,
    stencil: u8,
) {
    if !write_depth && !write_stencil {
        return;
    }
    let p = att.ptr.add(
        s * (att.sample_stride as usize)
            + (uy as usize) * (att.row_stride as usize)
            + (ux as usize) * (att.bpp as usize),
    );
    match att.format {
        sys::VK_FORMAT_D24_UNORM_S8_UINT => {
            let ptr32 = p as *mut u32;
            let cur = if write_depth && write_stencil {
                0
            } else {
                core::ptr::read_unaligned(ptr32)
            };
            let d = if write_depth {
                quantize_d24(depth)
            } else {
                cur & 0x00FF_FFFF
            };
            let s_bits = if write_stencil {
                (stencil as u32) << 24
            } else {
                cur & 0xFF00_0000
            };
            core::ptr::write_unaligned(ptr32, d | s_bits);
        }
        sys::VK_FORMAT_X8_D24_UNORM_PACK32 => {
            if write_depth {
                core::ptr::write_unaligned(p as *mut u32, quantize_d24(depth));
            }
        }
        sys::VK_FORMAT_D32_SFLOAT => {
            if write_depth {
                core::ptr::write_unaligned(p as *mut f32, depth);
            }
        }
        sys::VK_FORMAT_D32_SFLOAT_S8_UINT => {
            if write_depth {
                core::ptr::write_unaligned(p as *mut f32, depth);
            }
            if write_stencil {
                *p.add(4) = stencil;
            }
        }
        sys::VK_FORMAT_D16_UNORM => {
            if write_depth {
                core::ptr::write_unaligned(p as *mut u16, quantize_d16(depth));
            }
        }
        sys::VK_FORMAT_D16_UNORM_S8_UINT => {
            let ptr32 = p as *mut u32;
            let cur = if write_depth && write_stencil {
                0
            } else {
                core::ptr::read_unaligned(ptr32)
            };
            let d = if write_depth {
                quantize_d16(depth) as u32
            } else {
                cur & 0xFFFF
            };
            let s_bits = if write_stencil {
                (stencil as u32) << 16
            } else {
                cur & 0x00FF_0000
            };
            core::ptr::write_unaligned(ptr32, d | s_bits);
        }
        sys::VK_FORMAT_S8_UINT => {
            if write_stencil {
                *p = stencil;
            }
        }
        _ => {
            if write_depth {
                core::ptr::write_unaligned(p as *mut f32, depth);
            }
        }
    }
}

/// Write depth and/or stencil at pixel `(ux, uy)` (sample 0) without clobbering the untouched channel.
#[cfg(test)]
#[inline]
pub unsafe fn write_depth_stencil(
    att: &ActiveAttachment,
    ux: u32,
    uy: u32,
    write_depth: bool,
    depth: f32,
    write_stencil: bool,
    stencil: u8,
) {
    write_depth_stencil_sample(att, ux, uy, 0, write_depth, depth, write_stencil, stencil);
}

/// Clear depth and/or stencil channels in `area` for any supported depth/stencil format
/// across all `att.samples.max(1)` sample planes.
#[inline(always)]
unsafe fn clear_d32s8_both_simd<S: Simd>(simd: S, row: *mut u8, count: usize, word64: u64) {
    let v = S::u64s::splat(simd, word64).bitcast::<S::u8s>();
    let w = S::u64s::LEN;
    let wb = w * 8;
    let mut i = 0usize;
    while i + w <= count {
        v.store_slice(core::slice::from_raw_parts_mut(row.add(i * 8), wb));
        i += w;
    }
    while i < count {
        (row.add(i * 8) as *mut u64).write_unaligned(word64);
        i += 1;
    }
}

#[inline(always)]
unsafe fn clear_d32s8_depth_simd<S: Simd>(simd: S, row: *mut u8, count: usize, d_bits: u32) {
    let mask = S::u64s::splat(simd, 0xFFFF_FFFF_0000_0000u64);
    let dval = S::u64s::splat(simd, d_bits as u64);
    let w = S::u64s::LEN;
    let wb = w * 8;
    let mut i = 0usize;
    while i + w <= count {
        let sl = core::slice::from_raw_parts_mut(row.add(i * 8), wb);
        let cur = S::u8s::from_slice(simd, sl).bitcast::<S::u64s>();
        ((cur & mask) | dval).bitcast::<S::u8s>().store_slice(sl);
        i += w;
    }
    while i < count {
        (row.add(i * 8) as *mut u32).write_unaligned(d_bits);
        i += 1;
    }
}

#[inline(always)]
unsafe fn clear_d32s8_stencil_simd<S: Simd>(simd: S, row: *mut u8, count: usize, s8: u8) {
    let mask = S::u64s::splat(simd, 0xFFFF_FF00_FFFF_FFFFu64);
    let sval = S::u64s::splat(simd, (s8 as u64) << 32);
    let w = S::u64s::LEN;
    let wb = w * 8;
    let mut i = 0usize;
    while i + w <= count {
        let sl = core::slice::from_raw_parts_mut(row.add(i * 8), wb);
        let cur = S::u8s::from_slice(simd, sl).bitcast::<S::u64s>();
        ((cur & mask) | sval).bitcast::<S::u8s>().store_slice(sl);
        i += w;
    }
    while i < count {
        *row.add(i * 8 + 4) = s8;
        i += 1;
    }
}

crate::define_simd_dispatch! {
    pub(super) unsafe fn clear_d32s8_both_fast(row: *mut u8, count: usize, word64: u64) => clear_d32s8_both_simd
}
crate::define_simd_dispatch! {
    pub(super) unsafe fn clear_d32s8_depth_fast(row: *mut u8, count: usize, d_bits: u32) => clear_d32s8_depth_simd
}
crate::define_simd_dispatch! {
    pub(super) unsafe fn clear_d32s8_stencil_fast(row: *mut u8, count: usize, s8: u8) => clear_d32s8_stencil_simd
}

pub fn clear_depth_stencil_attachment(
    att: &ActiveAttachment,
    area: PixelRect,
    clear_depth: bool,
    depth: f32,
    clear_stencil: bool,
    stencil: u32,
) {
    if att.ptr.is_null() || (!clear_depth && !clear_stencil) {
        return;
    }
    let bounds = area.intersect(PixelRect {
        min_x: 0,
        min_y: 0,
        max_x: att.width as i32,
        max_y: att.height as i32,
    });
    if bounds.is_empty() {
        return;
    }
    let do_d = clear_depth && format_has_depth(att.format);
    let do_s = clear_stencil && format_has_stencil(att.format);
    if !do_d && !do_s {
        return;
    }
    let s8 = (stencil & 0xFF) as u8;
    let x0 = bounds.min_x as usize;
    let count = (bounds.max_x - bounds.min_x) as usize;
    let stride = att.row_stride as usize;
    let d_clamped = depth.clamp(0.0, 1.0);
    let sample_count = att.samples.max(1) as usize;
    let sample_stride = att.sample_stride as usize;

    unsafe {
        for sample in 0..sample_count {
            let base_ptr = att.ptr.add(sample * sample_stride);
            match att.format {
                sys::VK_FORMAT_D32_SFLOAT if do_d => {
                    let word = d_clamped.to_bits();
                    if word == 0 {
                        let row_bytes = count * 4;
                        if x0 == 0 && row_bytes == stride {
                            let rows = (bounds.max_y - bounds.min_y) as usize;
                            core::ptr::write_bytes(
                                base_ptr.add((bounds.min_y as usize) * stride),
                                0,
                                rows * stride,
                            );
                        } else {
                            for py in bounds.min_y..bounds.max_y {
                                core::ptr::write_bytes(
                                    base_ptr.add((py as usize) * stride + x0 * 4),
                                    0,
                                    row_bytes,
                                );
                            }
                        }
                        continue;
                    }
                    let pair = (word as u64) | ((word as u64) << 32);
                    let pairs = count >> 1;
                    let rem = count & 1;
                    for py in bounds.min_y..bounds.max_y {
                        let row = base_ptr.add((py as usize) * stride + x0 * 4) as *mut u64;
                        for i in 0..pairs {
                            row.add(i).write_unaligned(pair);
                        }
                        if rem != 0 {
                            (row.add(pairs) as *mut u32).write_unaligned(word);
                        }
                    }
                    continue;
                }
                sys::VK_FORMAT_D16_UNORM if do_d => {
                    let d16 = quantize_d16(d_clamped);
                    if d16 == 0 {
                        let row_bytes = count * 2;
                        if x0 == 0 && row_bytes == stride {
                            let rows = (bounds.max_y - bounds.min_y) as usize;
                            core::ptr::write_bytes(
                                base_ptr.add((bounds.min_y as usize) * stride),
                                0,
                                rows * stride,
                            );
                        } else {
                            for py in bounds.min_y..bounds.max_y {
                                core::ptr::write_bytes(
                                    base_ptr.add((py as usize) * stride + x0 * 2),
                                    0,
                                    row_bytes,
                                );
                            }
                        }
                        continue;
                    }
                    let w32 = (d16 as u32) | ((d16 as u32) << 16);
                    let pair = (w32 as u64) | ((w32 as u64) << 32);
                    let quads = count >> 2;
                    let rem_start = quads << 2;
                    for py in bounds.min_y..bounds.max_y {
                        let row_b = base_ptr.add((py as usize) * stride + x0 * 2);
                        let row64 = row_b as *mut u64;
                        for i in 0..quads {
                            row64.add(i).write_unaligned(pair);
                        }
                        let row16 = row_b as *mut u16;
                        for i in rem_start..count {
                            row16.add(i).write_unaligned(d16);
                        }
                    }
                    continue;
                }
                sys::VK_FORMAT_S8_UINT if do_s => {
                    for py in bounds.min_y..bounds.max_y {
                        let row = base_ptr.add((py as usize) * stride + x0);
                        core::ptr::write_bytes(row, s8, count);
                    }
                    continue;
                }
                sys::VK_FORMAT_X8_D24_UNORM_PACK32 if do_d => {
                    let d24 = quantize_d24(d_clamped);
                    if d24 == 0 {
                        let row_bytes = count * 4;
                        if x0 == 0 && row_bytes == stride {
                            let rows = (bounds.max_y - bounds.min_y) as usize;
                            core::ptr::write_bytes(
                                base_ptr.add((bounds.min_y as usize) * stride),
                                0,
                                rows * stride,
                            );
                        } else {
                            for py in bounds.min_y..bounds.max_y {
                                core::ptr::write_bytes(
                                    base_ptr.add((py as usize) * stride + x0 * 4),
                                    0,
                                    row_bytes,
                                );
                            }
                        }
                        continue;
                    }
                    let pair = (d24 as u64) | ((d24 as u64) << 32);
                    let pairs = count >> 1;
                    let rem = count & 1;
                    for py in bounds.min_y..bounds.max_y {
                        let row = base_ptr.add((py as usize) * stride + x0 * 4) as *mut u64;
                        for i in 0..pairs {
                            row.add(i).write_unaligned(pair);
                        }
                        if rem != 0 {
                            (row.add(pairs) as *mut u32).write_unaligned(d24);
                        }
                    }
                    continue;
                }
                sys::VK_FORMAT_D24_UNORM_S8_UINT => {
                    let d24 = quantize_d24(d_clamped);
                    if do_d && do_s {
                        let word = d24 | ((s8 as u32) << 24);
                        if word == 0 {
                            let row_bytes = count * 4;
                            if x0 == 0 && row_bytes == stride {
                                let rows = (bounds.max_y - bounds.min_y) as usize;
                                core::ptr::write_bytes(
                                    base_ptr.add((bounds.min_y as usize) * stride),
                                    0,
                                    rows * stride,
                                );
                            } else {
                                for py in bounds.min_y..bounds.max_y {
                                    core::ptr::write_bytes(
                                        base_ptr.add((py as usize) * stride + x0 * 4),
                                        0,
                                        row_bytes,
                                    );
                                }
                            }
                            continue;
                        }
                        let pair = (word as u64) | ((word as u64) << 32);
                        let pairs = count >> 1;
                        let rem = count & 1;
                        for py in bounds.min_y..bounds.max_y {
                            let row = base_ptr.add((py as usize) * stride + x0 * 4) as *mut u64;
                            for i in 0..pairs {
                                row.add(i).write_unaligned(pair);
                            }
                            if rem != 0 {
                                (row.add(pairs) as *mut u32).write_unaligned(word);
                            }
                        }
                    } else if do_d {
                        for py in bounds.min_y..bounds.max_y {
                            let row = base_ptr.add((py as usize) * stride + x0 * 4) as *mut u32;
                            for i in 0..count {
                                let cur = row.add(i).read_unaligned();
                                row.add(i).write_unaligned((cur & 0xFF00_0000) | d24);
                            }
                        }
                    } else if do_s {
                        let s_hi = (s8 as u32) << 24;
                        for py in bounds.min_y..bounds.max_y {
                            let row = base_ptr.add((py as usize) * stride + x0 * 4) as *mut u32;
                            for i in 0..count {
                                let cur = row.add(i).read_unaligned();
                                row.add(i).write_unaligned((cur & 0x00FF_FFFF) | s_hi);
                            }
                        }
                    }
                    continue;
                }
                sys::VK_FORMAT_D32_SFLOAT_S8_UINT => {
                    let d_bits = d_clamped.to_bits();
                    if do_d && do_s {
                        let word64 = (d_bits as u64) | ((s8 as u64) << 32);
                        if word64 == 0 {
                            let row_bytes = count * 8;
                            if x0 == 0 && row_bytes == stride {
                                let rows = (bounds.max_y - bounds.min_y) as usize;
                                core::ptr::write_bytes(
                                    base_ptr.add((bounds.min_y as usize) * stride),
                                    0,
                                    rows * stride,
                                );
                            } else {
                                for py in bounds.min_y..bounds.max_y {
                                    core::ptr::write_bytes(
                                        base_ptr.add((py as usize) * stride + x0 * 8),
                                        0,
                                        row_bytes,
                                    );
                                }
                            }
                            continue;
                        }
                        for py in bounds.min_y..bounds.max_y {
                            let row = base_ptr.add((py as usize) * stride + x0 * 8);
                            clear_d32s8_both_fast(row, count, word64);
                        }
                    } else if do_d {
                        for py in bounds.min_y..bounds.max_y {
                            let row = base_ptr.add((py as usize) * stride + x0 * 8);
                            clear_d32s8_depth_fast(row, count, d_bits);
                        }
                    } else if do_s {
                        for py in bounds.min_y..bounds.max_y {
                            let row = base_ptr.add((py as usize) * stride + x0 * 8);
                            clear_d32s8_stencil_fast(row, count, s8);
                        }
                    }
                    continue;
                }
                _ => {
                    for py in bounds.min_y..bounds.max_y {
                        for px in bounds.min_x..bounds.max_x {
                            write_depth_stencil_sample(
                                att, px as u32, py as u32, sample, do_d, depth, do_s, s8,
                            );
                        }
                    }
                }
            }
        }
    }
}

#[inline]
pub fn depth_compare(op: sys::VkCompareOp, src: f32, dst: f32) -> bool {
    match op {
        sys::VK_COMPARE_OP_NEVER => false,
        sys::VK_COMPARE_OP_LESS => src < dst,
        sys::VK_COMPARE_OP_EQUAL => src == dst,
        sys::VK_COMPARE_OP_LESS_OR_EQUAL => src <= dst,
        sys::VK_COMPARE_OP_GREATER => src > dst,
        sys::VK_COMPARE_OP_NOT_EQUAL => src != dst,
        sys::VK_COMPARE_OP_GREATER_OR_EQUAL => src >= dst,
        sys::VK_COMPARE_OP_ALWAYS => true,
        _ => src < dst,
    }
}

#[inline]
pub fn stencil_compare(op: sys::VkCompareOp, ref_val: u8, dst_val: u8, mask: u8) -> bool {
    let r = ref_val & mask;
    let d = dst_val & mask;
    match op {
        sys::VK_COMPARE_OP_NEVER => false,
        sys::VK_COMPARE_OP_LESS => r < d,
        sys::VK_COMPARE_OP_EQUAL => r == d,
        sys::VK_COMPARE_OP_LESS_OR_EQUAL => r <= d,
        sys::VK_COMPARE_OP_GREATER => r > d,
        sys::VK_COMPARE_OP_NOT_EQUAL => r != d,
        sys::VK_COMPARE_OP_GREATER_OR_EQUAL => r >= d,
        sys::VK_COMPARE_OP_ALWAYS => true,
        _ => true,
    }
}

#[inline]
pub fn apply_stencil_op(op: sys::VkStencilOp, dst: u8, reference: u8) -> u8 {
    match op {
        sys::VK_STENCIL_OP_KEEP => dst,
        sys::VK_STENCIL_OP_ZERO => 0,
        sys::VK_STENCIL_OP_REPLACE => reference,
        sys::VK_STENCIL_OP_INCREMENT_AND_CLAMP => dst.saturating_add(1),
        sys::VK_STENCIL_OP_DECREMENT_AND_CLAMP => dst.saturating_sub(1),
        sys::VK_STENCIL_OP_INVERT => !dst,
        sys::VK_STENCIL_OP_INCREMENT_AND_WRAP => dst.wrapping_add(1),
        sys::VK_STENCIL_OP_DECREMENT_AND_WRAP => dst.wrapping_sub(1),
        _ => dst,
    }
}

#[inline]
pub fn mask_stencil_write(old_s: u8, new_s: u8, write_mask: u8) -> u8 {
    (old_s & !write_mask) | (new_s & write_mask)
}

// ============================================================================
// Const-Generic Wave-Level Depth / Stencil Accessors (Resolved Once Per Draw)
// ============================================================================

/// Summary returned by a wave-level depth/stencil accessor for downstream Color ROP
/// and per-tile Hi-Z updates.
#[derive(Copy, Clone, Debug)]
pub struct DepthTileSummary {
    pub surviving_mask: u64,
    pub wrote_any_depth: bool,
    pub written_z_min: f32,
    pub written_z_max: f32,
    pub written_depth_count: u32,
}

impl DepthTileSummary {
    #[inline(always)]
    pub const fn empty() -> Self {
        Self {
            surviving_mask: 0,
            wrote_any_depth: false,
            written_z_min: f32::INFINITY,
            written_z_max: f32::NEG_INFINITY,
            written_depth_count: 0,
        }
    }

    #[inline(always)]
    pub const fn pass_only(surviving_mask: u64) -> Self {
        Self {
            surviving_mask,
            wrote_any_depth: false,
            written_z_min: f32::INFINITY,
            written_z_max: f32::NEG_INFINITY,
            written_depth_count: 0,
        }
    }
}

/// Pre-resolved wave-level Early-Z pre-rejection function (`FMT × VkCompareOp`).
pub type EarlyZWaveFn = unsafe fn(
    att: &ActiveAttachment,
    tri: &TriangleSetup,
    tile_px_x: i32,
    tile_px_y: i32,
    quad_base: u32,
    live_mask: u64,
) -> u64;

/// Pre-resolved wave-level Depth/Stencil test & writeback function.
pub type DsWaveFn = unsafe fn(
    att: &ActiveAttachment,
    tile_px_x: i32,
    tile_px_y: i32,
    quad_base: u32,
    live_mask: u64,
    out_depth: &[f32; 64],
    out_stencil_ref: Option<&[u32; 64]>,
    early_z_passed: bool,
    hiz_reject: bool,
    depth_test: bool,
    depth_write: bool,
    depth_cmp: sys::VkCompareOp,
    stencil_face: &StencilFaceState,
) -> DepthTileSummary;

#[inline(always)]
const fn ds_fmt_bpp<const FMT: u32>() -> usize {
    match FMT {
        sys::VK_FORMAT_S8_UINT => 1,
        sys::VK_FORMAT_D16_UNORM => 2,
        sys::VK_FORMAT_D32_SFLOAT_S8_UINT => 8,
        _ => 4,
    }
}

#[inline(always)]
const fn ds_fmt_has_depth<const FMT: u32>() -> bool {
    FMT != sys::VK_FORMAT_S8_UINT
}

#[inline(always)]
const fn ds_fmt_has_stencil<const FMT: u32>() -> bool {
    matches!(
        FMT,
        sys::VK_FORMAT_S8_UINT
            | sys::VK_FORMAT_D16_UNORM_S8_UINT
            | sys::VK_FORMAT_D24_UNORM_S8_UINT
            | sys::VK_FORMAT_D32_SFLOAT_S8_UINT
    )
}

#[inline(always)]
pub(super) unsafe fn read_depth_const<const FMT: u32>(p: *const u8) -> f32 {
    match FMT {
        sys::VK_FORMAT_D24_UNORM_S8_UINT | sys::VK_FORMAT_X8_D24_UNORM_PACK32 => {
            d24_to_f32(core::ptr::read_unaligned(p as *const u32))
        }
        sys::VK_FORMAT_D32_SFLOAT | sys::VK_FORMAT_D32_SFLOAT_S8_UINT => {
            core::ptr::read_unaligned(p as *const f32)
        }
        sys::VK_FORMAT_D16_UNORM => (core::ptr::read_unaligned(p as *const u16) as f32) * D16_INV,
        sys::VK_FORMAT_D16_UNORM_S8_UINT => {
            ((core::ptr::read_unaligned(p as *const u32) & 0xFFFF) as f32) * D16_INV
        }
        _ => 1.0,
    }
}

#[inline(always)]
pub(super) unsafe fn write_depth_only_const<const FMT: u32>(p: *mut u8, depth: f32) {
    match FMT {
        sys::VK_FORMAT_D24_UNORM_S8_UINT => {
            let ptr32 = p as *mut u32;
            let cur = core::ptr::read_unaligned(ptr32);
            core::ptr::write_unaligned(ptr32, (cur & 0xFF00_0000) | quantize_d24(depth));
        }
        sys::VK_FORMAT_X8_D24_UNORM_PACK32 => {
            core::ptr::write_unaligned(p as *mut u32, quantize_d24(depth));
        }
        sys::VK_FORMAT_D32_SFLOAT | sys::VK_FORMAT_D32_SFLOAT_S8_UINT => {
            core::ptr::write_unaligned(p as *mut f32, depth);
        }
        sys::VK_FORMAT_D16_UNORM => {
            core::ptr::write_unaligned(p as *mut u16, quantize_d16(depth));
        }
        sys::VK_FORMAT_D16_UNORM_S8_UINT => {
            let ptr32 = p as *mut u32;
            let cur = core::ptr::read_unaligned(ptr32);
            core::ptr::write_unaligned(ptr32, (cur & 0xFFFF_0000) | (quantize_d16(depth) as u32));
        }
        _ => {}
    }
}

#[inline(always)]
pub(super) unsafe fn read_ds_const<const FMT: u32>(p: *const u8) -> (f32, u8) {
    match FMT {
        sys::VK_FORMAT_D24_UNORM_S8_UINT => {
            let v = core::ptr::read_unaligned(p as *const u32);
            (d24_to_f32(v), (v >> 24) as u8)
        }
        sys::VK_FORMAT_D32_SFLOAT_S8_UINT => {
            (core::ptr::read_unaligned(p as *const f32), *p.add(4))
        }
        sys::VK_FORMAT_D16_UNORM_S8_UINT => {
            let v = core::ptr::read_unaligned(p as *const u32);
            (((v & 0xFFFF) as f32) * D16_INV, ((v >> 16) & 0xFF) as u8)
        }
        sys::VK_FORMAT_S8_UINT => (1.0, *p),
        _ => (read_depth_const::<FMT>(p), 0),
    }
}

#[inline(always)]
pub(super) unsafe fn write_ds_const<const FMT: u32>(
    p: *mut u8,
    write_depth: bool,
    depth: f32,
    write_stencil: bool,
    stencil: u8,
) {
    match FMT {
        sys::VK_FORMAT_D24_UNORM_S8_UINT => {
            let ptr32 = p as *mut u32;
            let cur = if write_depth && write_stencil {
                0
            } else {
                core::ptr::read_unaligned(ptr32)
            };
            let d = if write_depth {
                quantize_d24(depth)
            } else {
                cur & 0x00FF_FFFF
            };
            let s = if write_stencil {
                (stencil as u32) << 24
            } else {
                cur & 0xFF00_0000
            };
            core::ptr::write_unaligned(ptr32, d | s);
        }
        sys::VK_FORMAT_D32_SFLOAT_S8_UINT => {
            if write_depth {
                core::ptr::write_unaligned(p as *mut f32, depth);
            }
            if write_stencil {
                *p.add(4) = stencil;
            }
        }
        sys::VK_FORMAT_D16_UNORM_S8_UINT => {
            let ptr32 = p as *mut u32;
            let cur = if write_depth && write_stencil {
                0
            } else {
                core::ptr::read_unaligned(ptr32)
            };
            let d = if write_depth {
                quantize_d16(depth) as u32
            } else {
                cur & 0xFFFF
            };
            let s = if write_stencil {
                (stencil as u32) << 16
            } else {
                cur & 0x00FF_0000
            };
            core::ptr::write_unaligned(ptr32, d | s);
        }
        sys::VK_FORMAT_S8_UINT => {
            if write_stencil {
                *p = stencil;
            }
        }
        _ => {
            if write_depth {
                write_depth_only_const::<FMT>(p, depth);
            }
        }
    }
}

#[inline(always)]
pub(super) fn depth_cmp_const<const CMP: u32>(src: f32, dst: f32) -> bool {
    match CMP {
        sys::VK_COMPARE_OP_NEVER => false,
        sys::VK_COMPARE_OP_LESS => src < dst,
        sys::VK_COMPARE_OP_EQUAL => src == dst,
        sys::VK_COMPARE_OP_LESS_OR_EQUAL => src <= dst,
        sys::VK_COMPARE_OP_GREATER => src > dst,
        sys::VK_COMPARE_OP_NOT_EQUAL => src != dst,
        sys::VK_COMPARE_OP_GREATER_OR_EQUAL => src >= dst,
        sys::VK_COMPARE_OP_ALWAYS => true,
        _ => src < dst,
    }
}

unsafe fn early_z_wave_impl<const FMT: u32, const CMP: u32>(
    att: &ActiveAttachment,
    tri: &TriangleSetup,
    tile_px_x: i32,
    tile_px_y: i32,
    quad_base: u32,
    live_mask: u64,
) -> u64 {
    if CMP == sys::VK_COMPARE_OP_ALWAYS {
        return live_mask;
    }
    if CMP == sys::VK_COMPARE_OP_NEVER {
        return 0;
    }
    let bpp = ds_fmt_bpp::<FMT>();
    let row_stride = att.row_stride as usize;
    let w = att.width;
    let h = att.height;
    let base_ptr = att.ptr;
    let mut m = live_mask;
    let mut surviving = 0u64;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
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
        if ux < w && uy < h {
            let src_z =
                quantize_depth_const::<FMT>(tri.eval_depth_at(px as f32 + 0.5, py as f32 + 0.5));
            let p = base_ptr.add((uy as usize) * row_stride + (ux as usize) * bpp);
            let dst_z = read_depth_const::<FMT>(p);
            if depth_cmp_const::<CMP>(src_z, dst_z) {
                surviving |= 1u64 << lane;
            }
        }
    }
    surviving
}

unsafe fn ds_wave_depth_only_impl<const FMT: u32, const CMP: u32, const WRITE_D: bool>(
    att: &ActiveAttachment,
    tile_px_x: i32,
    tile_px_y: i32,
    quad_base: u32,
    live_mask: u64,
    out_depth: &[f32; 64],
    _out_stencil_ref: Option<&[u32; 64]>,
    early_z_passed: bool,
    hiz_reject: bool,
    _depth_test: bool,
    _depth_write: bool,
    _depth_cmp: sys::VkCompareOp,
    _stencil_face: &StencilFaceState,
) -> DepthTileSummary {
    if hiz_reject || CMP == sys::VK_COMPARE_OP_NEVER {
        return DepthTileSummary {
            surviving_mask: 0,
            wrote_any_depth: false,
            written_z_min: f32::INFINITY,
            written_z_max: f32::NEG_INFINITY,
            written_depth_count: 0,
        };
    }
    let bpp = ds_fmt_bpp::<FMT>();
    let row_stride = att.row_stride as usize;
    let w = att.width;
    let h = att.height;
    let base_ptr = att.ptr;

    let mut surviving = 0u64;
    let mut wrote_any = false;
    let mut z_min = f32::INFINITY;
    let mut z_max = f32::NEG_INFINITY;
    let mut write_cnt = 0u32;

    // Fast portable SIMD full-8×8-tile linear writeback for D32_SFLOAT when Hi-Z / Early-Z passed all 64 pixels.
    if FMT == sys::VK_FORMAT_D32_SFLOAT
        && (early_z_passed || CMP == sys::VK_COMPARE_OP_ALWAYS)
        && live_mask == u64::MAX
        && quad_base == 0
        && tile_px_x >= 0
        && tile_px_y >= 0
        && (tile_px_x + 8) <= (w as i32)
        && (tile_px_y + 8) <= (h as i32)
    {
        if !WRITE_D {
            return DepthTileSummary {
                surviving_mask: u64::MAX,
                wrote_any_depth: false,
                written_z_min: f32::INFINITY,
                written_z_max: f32::NEG_INFINITY,
                written_depth_count: 0,
            };
        }
        let tile_base = base_ptr.add((tile_px_y as usize) * row_stride + (tile_px_x as usize) * 4);
        let (z_lo, z_hi) = write_d32f_linear_full_tile_fast(tile_base, row_stride, out_depth);
        return DepthTileSummary {
            surviving_mask: u64::MAX,
            wrote_any_depth: true,
            written_z_min: z_lo,
            written_z_max: z_hi,
            written_depth_count: 64,
        };
    }

    let mut m = live_mask;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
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
        let p = base_ptr.add((uy as usize) * row_stride + (ux as usize) * bpp);
        let src_z = quantize_depth_const::<FMT>(out_depth[lane]);
        let pass = if early_z_passed || CMP == sys::VK_COMPARE_OP_ALWAYS {
            true
        } else {
            let dst_z = read_depth_const::<FMT>(p);
            depth_cmp_const::<CMP>(src_z, dst_z)
        };
        if !pass {
            continue;
        }
        surviving |= 1u64 << lane;
        if WRITE_D {
            write_depth_only_const::<FMT>(p, src_z);
            wrote_any = true;
            accum_z_bounds(&mut z_min, &mut z_max, src_z);
            write_cnt += 1;
        }
    }

    DepthTileSummary {
        surviving_mask: surviving,
        wrote_any_depth: wrote_any,
        written_z_min: z_min,
        written_z_max: z_max,
        written_depth_count: write_cnt,
    }
}

unsafe fn ds_wave_stencil_impl<const FMT: u32>(
    att: &ActiveAttachment,
    tile_px_x: i32,
    tile_px_y: i32,
    quad_base: u32,
    live_mask: u64,
    out_depth: &[f32; 64],
    out_stencil_ref: Option<&[u32; 64]>,
    early_z_passed: bool,
    hiz_reject: bool,
    depth_test: bool,
    depth_write: bool,
    depth_cmp: sys::VkCompareOp,
    stencil_face: &StencilFaceState,
) -> DepthTileSummary {
    let bpp = ds_fmt_bpp::<FMT>();
    let row_stride = att.row_stride as usize;
    let w = att.width;
    let h = att.height;
    let base_ptr = att.ptr;
    let has_d = ds_fmt_has_depth::<FMT>();
    let has_s = ds_fmt_has_stencil::<FMT>();
    let base_ref_u8 = (stencil_face.reference & 0xFF) as u8;
    let cmp_mask = (stencil_face.compare_mask & 0xFF) as u8;
    let wr_mask = (stencil_face.write_mask & 0xFF) as u8;

    let mut surviving = 0u64;
    let mut wrote_any = false;
    let mut z_min = f32::INFINITY;
    let mut z_max = f32::NEG_INFINITY;
    let mut write_cnt = 0u32;

    let mut m = live_mask;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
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
        let p = base_ptr.add((uy as usize) * row_stride + (ux as usize) * bpp);
        let (dst_z, dst_s) = read_ds_const::<FMT>(p);
        let ref_u8 = if let Some(sr) = out_stencil_ref {
            (sr[lane] & 0xFF) as u8
        } else {
            base_ref_u8
        };

        if has_s && !stencil_compare(stencil_face.compare_op, ref_u8, dst_s, cmp_mask) {
            let op_val = apply_stencil_op(stencil_face.fail_op, dst_s, ref_u8);
            let masked = mask_stencil_write(dst_s, op_val, wr_mask);
            if masked != dst_s {
                write_ds_const::<FMT>(p, false, 0.0, true, masked);
            }
            continue;
        }

        let src_z = quantize_depth_const::<FMT>(out_depth[lane]);
        let depth_pass = if depth_test && has_d {
            if early_z_passed {
                true
            } else if hiz_reject {
                false
            } else {
                depth_compare(depth_cmp, src_z, dst_z)
            }
        } else {
            true
        };

        if !depth_pass {
            if has_s {
                let op_val = apply_stencil_op(stencil_face.depth_fail_op, dst_s, ref_u8);
                let masked = mask_stencil_write(dst_s, op_val, wr_mask);
                if masked != dst_s {
                    write_ds_const::<FMT>(p, false, 0.0, true, masked);
                }
            }
            continue;
        }

        surviving |= 1u64 << lane;
        let mut new_s = dst_s;
        let mut write_s = false;
        if has_s {
            let op_val = apply_stencil_op(stencil_face.pass_op, dst_s, ref_u8);
            let masked = mask_stencil_write(dst_s, op_val, wr_mask);
            if masked != dst_s {
                new_s = masked;
                write_s = true;
            }
        }
        let write_d = depth_test && depth_write && has_d;
        if write_d || write_s {
            write_ds_const::<FMT>(p, write_d, src_z, write_s, new_s);
            if write_d {
                wrote_any = true;
                accum_z_bounds(&mut z_min, &mut z_max, src_z);
                write_cnt += 1;
            }
        }
    }

    DepthTileSummary {
        surviving_mask: surviving,
        wrote_any_depth: wrote_any,
        written_z_min: z_min,
        written_z_max: z_max,
        written_depth_count: write_cnt,
    }
}

macro_rules! dispatch_early_z_cmp {
    ($fmt:expr, $cmp:expr) => {
        match $cmp {
            sys::VK_COMPARE_OP_NEVER => early_z_wave_impl::<$fmt, { sys::VK_COMPARE_OP_NEVER }>,
            sys::VK_COMPARE_OP_LESS => early_z_wave_impl::<$fmt, { sys::VK_COMPARE_OP_LESS }>,
            sys::VK_COMPARE_OP_EQUAL => early_z_wave_impl::<$fmt, { sys::VK_COMPARE_OP_EQUAL }>,
            sys::VK_COMPARE_OP_LESS_OR_EQUAL => {
                early_z_wave_impl::<$fmt, { sys::VK_COMPARE_OP_LESS_OR_EQUAL }>
            }
            sys::VK_COMPARE_OP_GREATER => early_z_wave_impl::<$fmt, { sys::VK_COMPARE_OP_GREATER }>,
            sys::VK_COMPARE_OP_NOT_EQUAL => {
                early_z_wave_impl::<$fmt, { sys::VK_COMPARE_OP_NOT_EQUAL }>
            }
            sys::VK_COMPARE_OP_GREATER_OR_EQUAL => {
                early_z_wave_impl::<$fmt, { sys::VK_COMPARE_OP_GREATER_OR_EQUAL }>
            }
            sys::VK_COMPARE_OP_ALWAYS => early_z_wave_impl::<$fmt, { sys::VK_COMPARE_OP_ALWAYS }>,
            _ => early_z_wave_impl::<$fmt, { sys::VK_COMPARE_OP_LESS }>,
        }
    };
}

macro_rules! dispatch_ds_depth_cmp {
    ($fmt:expr, $cmp:expr, $wd:expr) => {
        match ($cmp, $wd) {
            (sys::VK_COMPARE_OP_NEVER, false) => {
                ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_NEVER }, false>
            }
            (sys::VK_COMPARE_OP_NEVER, true) => {
                ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_NEVER }, true>
            }
            (sys::VK_COMPARE_OP_LESS, false) => {
                ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_LESS }, false>
            }
            (sys::VK_COMPARE_OP_LESS, true) => {
                ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_LESS }, true>
            }
            (sys::VK_COMPARE_OP_EQUAL, false) => {
                ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_EQUAL }, false>
            }
            (sys::VK_COMPARE_OP_EQUAL, true) => {
                ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_EQUAL }, true>
            }
            (sys::VK_COMPARE_OP_LESS_OR_EQUAL, false) => {
                ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_LESS_OR_EQUAL }, false>
            }
            (sys::VK_COMPARE_OP_LESS_OR_EQUAL, true) => {
                ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_LESS_OR_EQUAL }, true>
            }
            (sys::VK_COMPARE_OP_GREATER, false) => {
                ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_GREATER }, false>
            }
            (sys::VK_COMPARE_OP_GREATER, true) => {
                ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_GREATER }, true>
            }
            (sys::VK_COMPARE_OP_NOT_EQUAL, false) => {
                ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_NOT_EQUAL }, false>
            }
            (sys::VK_COMPARE_OP_NOT_EQUAL, true) => {
                ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_NOT_EQUAL }, true>
            }
            (sys::VK_COMPARE_OP_GREATER_OR_EQUAL, false) => {
                ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_GREATER_OR_EQUAL }, false>
            }
            (sys::VK_COMPARE_OP_GREATER_OR_EQUAL, true) => {
                ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_GREATER_OR_EQUAL }, true>
            }
            (sys::VK_COMPARE_OP_ALWAYS, false) => {
                ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_ALWAYS }, false>
            }
            (sys::VK_COMPARE_OP_ALWAYS, true) => {
                ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_ALWAYS }, true>
            }
            (_, false) => ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_LESS }, false>,
            (_, true) => ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_LESS }, true>,
        }
    };
}

/// Resolve the monomorphized Early-Z wave function once per draw.
pub fn resolve_early_z_fn(format: sys::VkFormat, cmp: sys::VkCompareOp) -> EarlyZWaveFn {
    match format {
        sys::VK_FORMAT_D24_UNORM_S8_UINT => {
            dispatch_early_z_cmp!({ sys::VK_FORMAT_D24_UNORM_S8_UINT }, cmp)
        }
        sys::VK_FORMAT_X8_D24_UNORM_PACK32 => {
            dispatch_early_z_cmp!({ sys::VK_FORMAT_X8_D24_UNORM_PACK32 }, cmp)
        }
        sys::VK_FORMAT_D32_SFLOAT => dispatch_early_z_cmp!({ sys::VK_FORMAT_D32_SFLOAT }, cmp),
        sys::VK_FORMAT_D32_SFLOAT_S8_UINT => {
            dispatch_early_z_cmp!({ sys::VK_FORMAT_D32_SFLOAT_S8_UINT }, cmp)
        }
        sys::VK_FORMAT_D16_UNORM => dispatch_early_z_cmp!({ sys::VK_FORMAT_D16_UNORM }, cmp),
        sys::VK_FORMAT_D16_UNORM_S8_UINT => {
            dispatch_early_z_cmp!({ sys::VK_FORMAT_D16_UNORM_S8_UINT }, cmp)
        }
        _ => dispatch_early_z_cmp!({ sys::VK_FORMAT_D32_SFLOAT }, cmp),
    }
}

/// Resolve the monomorphized Depth/Stencil wave function once per draw.
/// Returns `None` when neither depth nor stencil testing/writing is active.
pub fn resolve_ds_wave_fn(
    format: sys::VkFormat,
    depth_test: bool,
    depth_write: bool,
    cmp: sys::VkCompareOp,
    stencil_test: bool,
) -> Option<DsWaveFn> {
    let has_d = format_has_depth(format);
    let has_s = format_has_stencil(format);
    if stencil_test && has_s {
        return Some(match format {
            sys::VK_FORMAT_D24_UNORM_S8_UINT => {
                ds_wave_stencil_impl::<{ sys::VK_FORMAT_D24_UNORM_S8_UINT }>
            }
            sys::VK_FORMAT_D32_SFLOAT_S8_UINT => {
                ds_wave_stencil_impl::<{ sys::VK_FORMAT_D32_SFLOAT_S8_UINT }>
            }
            sys::VK_FORMAT_D16_UNORM_S8_UINT => {
                ds_wave_stencil_impl::<{ sys::VK_FORMAT_D16_UNORM_S8_UINT }>
            }
            sys::VK_FORMAT_S8_UINT => ds_wave_stencil_impl::<{ sys::VK_FORMAT_S8_UINT }>,
            _ => ds_wave_stencil_impl::<{ sys::VK_FORMAT_D24_UNORM_S8_UINT }>,
        });
    }
    if !has_d || (!depth_test && !depth_write) {
        return None;
    }
    let eff_cmp = if depth_test {
        cmp
    } else {
        sys::VK_COMPARE_OP_ALWAYS
    };
    let eff_write = depth_test && depth_write;
    if !depth_test && !eff_write {
        return None;
    }
    Some(match format {
        sys::VK_FORMAT_D24_UNORM_S8_UINT => {
            dispatch_ds_depth_cmp!({ sys::VK_FORMAT_D24_UNORM_S8_UINT }, eff_cmp, eff_write)
        }
        sys::VK_FORMAT_X8_D24_UNORM_PACK32 => {
            dispatch_ds_depth_cmp!({ sys::VK_FORMAT_X8_D24_UNORM_PACK32 }, eff_cmp, eff_write)
        }
        sys::VK_FORMAT_D32_SFLOAT => {
            dispatch_ds_depth_cmp!({ sys::VK_FORMAT_D32_SFLOAT }, eff_cmp, eff_write)
        }
        sys::VK_FORMAT_D32_SFLOAT_S8_UINT => {
            dispatch_ds_depth_cmp!({ sys::VK_FORMAT_D32_SFLOAT_S8_UINT }, eff_cmp, eff_write)
        }
        sys::VK_FORMAT_D16_UNORM => {
            dispatch_ds_depth_cmp!({ sys::VK_FORMAT_D16_UNORM }, eff_cmp, eff_write)
        }
        sys::VK_FORMAT_D16_UNORM_S8_UINT => {
            dispatch_ds_depth_cmp!({ sys::VK_FORMAT_D16_UNORM_S8_UINT }, eff_cmp, eff_write)
        }
        _ => dispatch_ds_depth_cmp!({ sys::VK_FORMAT_D32_SFLOAT }, eff_cmp, eff_write),
    })
}
