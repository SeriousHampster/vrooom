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

//! Portable `fearless_simd` L1-cached quad-linear 1× depth/stencil tile Early-Z and ROP kernels.

use fearless_simd::{f32x4, prelude::*};
use vrooom_rast::{TriangleSetup, Z_ORDER_QUAD_OFFSETS};
use vrooom_vk::sys;

use crate::rop::TileU32;

use super::scalar::*;

// ============================================================================
// Quad-Linear L1-Cached 32bpp Depth/Stencil Wave Paths (AVX2 for D32_SFLOAT)
// ============================================================================

/// Precomputed Z-order pixel center offsets `(x + 0.5, y + 0.5)` for all 64 lanes of an 8×8 tile.
pub(super) const TILE_CENTER_X: [f32; 64] = {
    let mut a = [0.0f32; 64];
    let mut q = 0usize;
    while q < 16 {
        let qx = Z_ORDER_QUAD_OFFSETS[q].0 as f32;
        a[q * 4] = qx + 0.5;
        a[q * 4 + 1] = qx + 1.5;
        a[q * 4 + 2] = qx + 0.5;
        a[q * 4 + 3] = qx + 1.5;
        q += 1;
    }
    a
};

pub(super) const TILE_CENTER_Y: [f32; 64] = {
    let mut a = [0.0f32; 64];
    let mut q = 0usize;
    while q < 16 {
        let qy = Z_ORDER_QUAD_OFFSETS[q].1 as f32;
        a[q * 4] = qy + 0.5;
        a[q * 4 + 1] = qy + 0.5;
        a[q * 4 + 2] = qy + 1.5;
        a[q * 4 + 3] = qy + 1.5;
        q += 1;
    }
    a
};

#[inline(always)]
pub(super) fn simd_cmp_f32<S: Simd>(
    simd: S,
    src: S::f32s,
    dst: S::f32s,
    cmp: sys::VkCompareOp,
) -> S::mask32s {
    match cmp {
        sys::VK_COMPARE_OP_NEVER => S::mask32s::splat(simd, false),
        sys::VK_COMPARE_OP_LESS => src.simd_lt(dst),
        sys::VK_COMPARE_OP_EQUAL => src.simd_eq(dst),
        sys::VK_COMPARE_OP_LESS_OR_EQUAL => src.simd_le(dst),
        sys::VK_COMPARE_OP_GREATER => src.simd_gt(dst),
        sys::VK_COMPARE_OP_NOT_EQUAL => src.simd_ne(dst),
        sys::VK_COMPARE_OP_GREATER_OR_EQUAL => src.simd_ge(dst),
        _ => S::mask32s::splat(simd, true),
    }
}

#[inline(always)]
pub(super) fn simd_cmp_i32<S: Simd>(
    simd: S,
    src: S::i32s,
    dst: S::i32s,
    cmp: sys::VkCompareOp,
) -> S::mask32s {
    match cmp {
        sys::VK_COMPARE_OP_NEVER => S::mask32s::splat(simd, false),
        sys::VK_COMPARE_OP_LESS => src.simd_lt(dst),
        sys::VK_COMPARE_OP_EQUAL => src.simd_eq(dst),
        sys::VK_COMPARE_OP_LESS_OR_EQUAL => src.simd_le(dst),
        sys::VK_COMPARE_OP_GREATER => src.simd_gt(dst),
        sys::VK_COMPARE_OP_NOT_EQUAL => src.simd_ne(dst),
        sys::VK_COMPARE_OP_GREATER_OR_EQUAL => src.simd_ge(dst),
        _ => S::mask32s::splat(simd, true),
    }
}

#[inline(always)]
fn tile_z_plane(tri: &TriangleSetup, tile_px_x: i32, tile_px_y: i32) -> (f32, f32, f32) {
    let dx0 = tile_px_x as f64 - tri.x0 as f64;
    let dy0 = tile_px_y as f64 - tri.y0 as f64;
    let db1_dx = tri.db1_dx as f64;
    let db1_dy = tri.db1_dy as f64;
    let db2_dx = tri.db2_dx as f64;
    let db2_dy = tri.db2_dy as f64;
    let dz10 = tri.dz10 as f64;
    let dz20 = tri.dz20 as f64;
    let dz_dx = (db1_dx * dz10 + db2_dx * dz20) as f32;
    let dz_dy = (db1_dy * dz10 + db2_dy * dz20) as f32;
    let b1_0 = dx0 * db1_dx + dy0 * db1_dy;
    let b2_0 = dx0 * db2_dx + dy0 * db2_dy;
    let z_org = (tri.z0 as f64 + b1_0 * dz10 + b2_0 * dz20) as f32;
    (z_org, dz_dx, dz_dy)
}

#[inline(always)]
fn clamp_f32_fast<S: Simd>(z: S::f32s, lo: S::f32s, hi: S::f32s) -> S::f32s {
    #[cfg(target_arch = "x86_64")]
    {
        z.max(lo).min(hi)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        z.max_precise(lo).min_precise(hi)
    }
}

#[inline(always)]
fn simd_quantize_d24_bounds<S: Simd>(
    z: S::f32s,
    eff_lo: S::f32s,
    eff_hi: S::f32s,
    scale: S::f64s,
    zero_i: S::i32s,
    max_i: S::i32s,
) -> S::i32s {
    let zc = clamp_f32_fast::<S>(z, eff_lo, eff_hi);
    let (lo, hi) = zc.widen();
    let lo_r = (lo * scale).round_ties_even();
    let hi_r = (hi * scale).round_ties_even();
    S::i32s::truncate_from(lo_r.narrow(hi_r))
        .max(zero_i)
        .min(max_i)
}

#[inline(always)]
fn simd_quantize_d16_bounds<S: Simd>(
    z: S::f32s,
    eff_lo: S::f32s,
    eff_hi: S::f32s,
    d16_max: S::f32s,
    half: S::f32s,
    zero_i: S::i32s,
    max_i: S::i32s,
) -> S::i32s {
    let zc = clamp_f32_fast::<S>(z, eff_lo, eff_hi);
    S::i32s::truncate_from(zc.mul_add(d16_max, half))
        .max(zero_i)
        .min(max_i)
}

#[inline(always)]
pub(super) fn simd_quantize_d24<S: Simd>(simd: S, z: S::f32s) -> S::i32s {
    simd_quantize_d24_bounds::<S>(
        z,
        S::f32s::splat(simd, 0.0),
        S::f32s::splat(simd, 1.0),
        S::f64s::splat(simd, D24_MAX_F64),
        S::i32s::splat(simd, 0),
        S::i32s::splat(simd, 0x00FF_FFFF),
    )
}

#[inline(always)]
pub(super) fn simd_quantize_d16<S: Simd>(simd: S, z: S::f32s) -> S::i32s {
    simd_quantize_d16_bounds::<S>(
        z,
        S::f32s::splat(simd, 0.0),
        S::f32s::splat(simd, 1.0),
        S::f32s::splat(simd, D16_MAX),
        S::f32s::splat(simd, 0.5),
        S::i32s::splat(simd, 0),
        S::i32s::splat(simd, 0xFFFF),
    )
}

#[inline(always)]
unsafe fn write_d32f_linear_full_tile_simd<S: Simd>(
    simd: S,
    tile_base: *mut u8,
    row_stride: usize,
    out_depth: &[f32; 64],
) -> (f32, f32) {
    let mut vmin = f32x4::splat(simd, f32::INFINITY);
    let mut vmax = f32x4::splat(simd, f32::NEG_INFINITY);
    let mut any_nan = fearless_simd::mask32x4::splat(simd, false);
    for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
        let lane = q * 4;
        let zv = f32x4::from_slice(simd, &out_depth[lane..lane + 4]);
        any_nan = any_nan | zv.is_nan();
        vmin = vmin.min(zv);
        vmax = vmax.max(zv);
        let z64 = zv.bitcast::<fearless_simd::u64x2<S>>();
        let row0 = tile_base.add((qy as usize) * row_stride + (qx as usize) * 4);
        let row1 = row0.add(row_stride);
        core::ptr::write_unaligned(row0 as *mut u64, z64[0]);
        core::ptr::write_unaligned(row1 as *mut u64, z64[1]);
    }
    if any_nan.any_true() {
        (f32::NEG_INFINITY, f32::INFINITY)
    } else {
        (vmin.reduce_min(), vmax.reduce_max())
    }
}

crate::define_simd_dispatch! {
    pub(super) unsafe fn write_d32f_linear_full_tile_fast(
        tile_base: *mut u8,
        row_stride: usize,
        out_depth: &[f32; 64],
    ) -> (f32, f32) => write_d32f_linear_full_tile_simd
}

#[inline(always)]
fn early_z_tile_d32f_simd<S: Simd>(
    simd: S,
    z_tile: &[f32; 64],
    cmp: sys::VkCompareOp,
    tri: &TriangleSetup,
    tile_px_x: i32,
    tile_px_y: i32,
    live_mask: u64,
) -> u64 {
    let (z_org_s, dz_dx_s, dz_dy_s) = tile_z_plane(tri, tile_px_x, tile_px_y);
    let z_org = S::f32s::splat(simd, z_org_s);
    let dz_dx = S::f32s::splat(simd, dz_dx_s);
    let dz_dy = S::f32s::splat(simd, dz_dy_s);
    let clamp_active = tri.z_clamp_min.is_finite();
    let zmin = S::f32s::splat(simd, tri.z_clamp_min);
    let zmax = S::f32s::splat(simd, tri.z_clamp_max);

    let w = S::f32s::LEN;
    let chunk_mask_bits = (1u64 << w) - 1;
    let mut pass_mask = 0u64;
    let mut lane = 0usize;
    while lane < 64 {
        if ((live_mask >> lane) & chunk_mask_bits) != 0 {
            let cx = S::f32s::from_slice(simd, &TILE_CENTER_X[lane..lane + w]);
            let cy = S::f32s::from_slice(simd, &TILE_CENTER_Y[lane..lane + w]);
            let z_raw = cy.mul_add(dz_dy, cx.mul_add(dz_dx, z_org));
            let src_z = if clamp_active {
                clamp_f32_fast::<S>(z_raw, zmin, zmax)
            } else {
                z_raw
            };
            let dst_z = S::f32s::from_slice(simd, &z_tile[lane..lane + w]);
            let bits = simd_cmp_f32(simd, src_z, dst_z, cmp).to_bitmask() & chunk_mask_bits;
            pass_mask |= bits << lane;
        }
        lane += w;
    }
    pass_mask & live_mask
}

#[inline(always)]
fn early_z_tile_d24_simd<S: Simd>(
    simd: S,
    z_tile: &[u32; 64],
    cmp: sys::VkCompareOp,
    tri: &TriangleSetup,
    tile_px_x: i32,
    tile_px_y: i32,
    live_mask: u64,
) -> u64 {
    let (z_org_s, dz_dx_s, dz_dy_s) = tile_z_plane(tri, tile_px_x, tile_px_y);
    let z_org = S::f32s::splat(simd, z_org_s);
    let dz_dx = S::f32s::splat(simd, dz_dx_s);
    let dz_dy = S::f32s::splat(simd, dz_dy_s);
    let eff_lo = S::f32s::splat(simd, tri.z_clamp_min.clamp(0.0, 1.0));
    let eff_hi = S::f32s::splat(simd, tri.z_clamp_max.clamp(0.0, 1.0));
    let scale = S::f64s::splat(simd, D24_MAX_F64);
    let zero_i = S::i32s::splat(simd, 0);
    let d24_mask = S::i32s::splat(simd, 0x00FF_FFFF);

    let w = S::f32s::LEN;
    let chunk_mask_bits = (1u64 << w) - 1;
    let mut pass_mask = 0u64;
    let mut lane = 0usize;
    while lane < 64 {
        if ((live_mask >> lane) & chunk_mask_bits) != 0 {
            let cx = S::f32s::from_slice(simd, &TILE_CENTER_X[lane..lane + w]);
            let cy = S::f32s::from_slice(simd, &TILE_CENTER_Y[lane..lane + w]);
            let z_raw = cy.mul_add(dz_dy, cx.mul_add(dz_dx, z_org));
            let src_q = simd_quantize_d24_bounds::<S>(z_raw, eff_lo, eff_hi, scale, zero_i, d24_mask);
            let dst_q =
                S::u32s::from_slice(simd, &z_tile[lane..lane + w]).bitcast::<S::i32s>() & d24_mask;
            let bits = simd_cmp_i32(simd, src_q, dst_q, cmp).to_bitmask() & chunk_mask_bits;
            pass_mask |= bits << lane;
        }
        lane += w;
    }
    pass_mask & live_mask
}

#[inline(always)]
unsafe fn early_z_tile_d16_simd<S: Simd>(
    simd: S,
    z_tile: *const u16,
    cmp: sys::VkCompareOp,
    tri: &TriangleSetup,
    tile_px_x: i32,
    tile_px_y: i32,
    live_mask: u64,
) -> u64 {
    let (z_org_s, dz_dx_s, dz_dy_s) = tile_z_plane(tri, tile_px_x, tile_px_y);
    let z_org = S::f32s::splat(simd, z_org_s);
    let dz_dx = S::f32s::splat(simd, dz_dx_s);
    let dz_dy = S::f32s::splat(simd, dz_dy_s);
    let eff_lo = S::f32s::splat(simd, tri.z_clamp_min.clamp(0.0, 1.0));
    let eff_hi = S::f32s::splat(simd, tri.z_clamp_max.clamp(0.0, 1.0));
    let d16_max = S::f32s::splat(simd, D16_MAX);
    let half = S::f32s::splat(simd, 0.5);
    let zero_i = S::i32s::splat(simd, 0);
    let max_i = S::i32s::splat(simd, 0xFFFF);

    let w = S::f32s::LEN;
    let w16 = S::u16s::LEN;
    let chunk_mask_w = (1u64 << w) - 1;
    let chunk_mask_w16 = (1u64 << w16) - 1;
    let mut pass_mask = 0u64;
    let mut lane = 0usize;
    while lane < 64 {
        if ((live_mask >> lane) & chunk_mask_w16) != 0 {
            let (dst_lo, dst_hi) =
                S::u16s::from_slice(simd, core::slice::from_raw_parts(z_tile.add(lane), w16))
                    .widen();
            for (half_i, dst_u32) in [(0usize, dst_lo), (w, dst_hi)] {
                let l = lane + half_i;
                if ((live_mask >> l) & chunk_mask_w) != 0 {
                    let cx = S::f32s::from_slice(simd, &TILE_CENTER_X[l..l + w]);
                    let cy = S::f32s::from_slice(simd, &TILE_CENTER_Y[l..l + w]);
                    let z_raw = cy.mul_add(dz_dy, cx.mul_add(dz_dx, z_org));
                    let src_q = simd_quantize_d16_bounds::<S>(
                        z_raw, eff_lo, eff_hi, d16_max, half, zero_i, max_i,
                    );
                    let dst_q = dst_u32.bitcast::<S::i32s>();
                    let bits = simd_cmp_i32(simd, src_q, dst_q, cmp).to_bitmask() & chunk_mask_w;
                    pass_mask |= bits << l;
                }
            }
        }
        lane += w16;
    }
    pass_mask & live_mask
}

crate::define_simd_dispatch! {
    pub(super) unsafe fn early_z_tile_d32f_fast(
        z_tile: &[f32; 64],
        cmp: sys::VkCompareOp,
        tri: &TriangleSetup,
        tile_px_x: i32,
        tile_px_y: i32,
        live_mask: u64,
    ) -> u64 => early_z_tile_d32f_simd
}
crate::define_simd_dispatch! {
    pub(super) unsafe fn early_z_tile_d24_fast(
        z_tile: &[u32; 64],
        cmp: sys::VkCompareOp,
        tri: &TriangleSetup,
        tile_px_x: i32,
        tile_px_y: i32,
        live_mask: u64,
    ) -> u64 => early_z_tile_d24_simd
}
crate::define_simd_dispatch! {
    pub(super) unsafe fn early_z_tile_d16_fast(
        z_tile: *const u16,
        cmp: sys::VkCompareOp,
        tri: &TriangleSetup,
        tile_px_x: i32,
        tile_px_y: i32,
        live_mask: u64,
    ) -> u64 => early_z_tile_d16_simd
}

/// Fused native-width SIMD Early Depth Test + Write directly on a D32_SFLOAT quad-linear tile.
#[inline(always)]
fn early_ds_tile_d32f_simd<S: Simd>(
    simd: S,
    z_tile: &mut [f32; 64],
    tri: &TriangleSetup,
    tile_px_x: i32,
    tile_px_y: i32,
    live_mask: u64,
    hiz_trivial_accept: bool,
    write_depth: bool,
    cmp: sys::VkCompareOp,
) -> (DepthTileSummary, bool) {
    if live_mask == 0 || cmp == sys::VK_COMPARE_OP_NEVER {
        return (
            DepthTileSummary {
                surviving_mask: 0,
                wrote_any_depth: false,
                written_z_min: f32::INFINITY,
                written_z_max: f32::NEG_INFINITY,
                written_depth_count: 0,
            },
            false,
        );
    }
    let trivial_pass = hiz_trivial_accept || cmp == sys::VK_COMPARE_OP_ALWAYS;
    if trivial_pass && !write_depth {
        return (
            DepthTileSummary {
                surviving_mask: live_mask,
                wrote_any_depth: false,
                written_z_min: f32::INFINITY,
                written_z_max: f32::NEG_INFINITY,
                written_depth_count: 0,
            },
            false,
        );
    }

    let (z_org_s, dz_dx_s, dz_dy_s) = tile_z_plane(tri, tile_px_x, tile_px_y);
    let z_org = S::f32s::splat(simd, z_org_s);
    let dz_dx = S::f32s::splat(simd, dz_dx_s);
    let dz_dy = S::f32s::splat(simd, dz_dy_s);
    let clamp_active = tri.z_clamp_min.is_finite();
    let zmin = S::f32s::splat(simd, tri.z_clamp_min);
    let zmax = S::f32s::splat(simd, tri.z_clamp_max);

    let w = S::f32s::LEN;
    let chunk_bits = (1u64 << w) - 1;
    let mut any_nan = S::mask32s::splat(simd, false);
    let mut vmin = S::f32s::splat(simd, f32::INFINITY);
    let mut vmax = S::f32s::splat(simd, f32::NEG_INFINITY);

    if trivial_pass {
        let mut lane = 0usize;
        while lane < 64 {
            let mc = (live_mask >> lane) & chunk_bits;
            if mc != 0 {
                let cx = S::f32s::from_slice(simd, &TILE_CENTER_X[lane..lane + w]);
                let cy = S::f32s::from_slice(simd, &TILE_CENTER_Y[lane..lane + w]);
                let z_raw = cy.mul_add(dz_dy, cx.mul_add(dz_dx, z_org));
                let src_z = if clamp_active {
                    clamp_f32_fast::<S>(z_raw, zmin, zmax)
                } else {
                    z_raw
                };
                if mc == chunk_bits {
                    src_z.store_slice(&mut z_tile[lane..lane + w]);
                    any_nan = any_nan | src_z.is_nan();
                    vmin = vmin.min(src_z);
                    vmax = vmax.max(src_z);
                } else {
                    let lm = S::mask32s::from_bitmask(simd, mc);
                    let dst = S::f32s::from_slice(simd, &z_tile[lane..lane + w]);
                    lm.select(src_z, dst).store_slice(&mut z_tile[lane..lane + w]);
                    any_nan = any_nan | (lm & src_z.is_nan());
                    vmin = lm.select(vmin.min(src_z), vmin);
                    vmax = lm.select(vmax.max(src_z), vmax);
                }
            }
            lane += w;
        }
        let write_cnt = live_mask.count_ones();
        let (written_z_min, written_z_max) = if any_nan.any_true() {
            (f32::NEG_INFINITY, f32::INFINITY)
        } else {
            (vmin.reduce_min(), vmax.reduce_max())
        };
        return (
            DepthTileSummary {
                surviving_mask: live_mask,
                wrote_any_depth: true,
                written_z_min,
                written_z_max,
                written_depth_count: write_cnt,
            },
            true,
        );
    }

    let mut surviving = 0u64;
    let mut lane = 0usize;
    while lane < 64 {
        let mc = (live_mask >> lane) & chunk_bits;
        if mc != 0 {
            let cx = S::f32s::from_slice(simd, &TILE_CENTER_X[lane..lane + w]);
            let cy = S::f32s::from_slice(simd, &TILE_CENTER_Y[lane..lane + w]);
            let z_raw = cy.mul_add(dz_dy, cx.mul_add(dz_dx, z_org));
            let src_z = if clamp_active {
                clamp_f32_fast::<S>(z_raw, zmin, zmax)
            } else {
                z_raw
            };
            let dst_z = S::f32s::from_slice(simd, &z_tile[lane..lane + w]);
            let mut cm = simd_cmp_f32(simd, src_z, dst_z, cmp);
            if mc != chunk_bits {
                cm = cm & S::mask32s::from_bitmask(simd, mc);
            }
            let bits = cm.to_bitmask() & chunk_bits;
            surviving |= bits << lane;
            if write_depth && bits != 0 {
                cm.select(src_z, dst_z).store_slice(&mut z_tile[lane..lane + w]);
                any_nan = any_nan | (cm & src_z.is_nan());
                vmin = cm.select(vmin.min(src_z), vmin);
                vmax = cm.select(vmax.max(src_z), vmax);
            }
        }
        lane += w;
    }
    let write_cnt = if write_depth { surviving.count_ones() } else { 0 };
    let (written_z_min, written_z_max) = if write_cnt > 0 {
        if any_nan.any_true() {
            (f32::NEG_INFINITY, f32::INFINITY)
        } else {
            (vmin.reduce_min(), vmax.reduce_max())
        }
    } else {
        (f32::INFINITY, f32::NEG_INFINITY)
    };
    (
        DepthTileSummary {
            surviving_mask: surviving,
            wrote_any_depth: write_cnt > 0,
            written_z_min,
            written_z_max,
            written_depth_count: write_cnt,
        },
        write_cnt > 0,
    )
}

/// Specialized compare+write loop for `early_ds_tile_d24_simd` so `cmp` is resolved once
/// outside the 8-iteration loop instead of branching on a jump table per vector.
#[inline(always)]
fn early_ds_tile_d24_cmp_loop<S: Simd, const PRESERVE_STENCIL: bool, const CMP_CONST: u32>(
    simd: S,
    z_tile: &mut [u32; 64],
    live_mask: u64,
    write_depth: bool,
    cmp_dyn: sys::VkCompareOp,
    z_org: S::f32s,
    dz_dx: S::f32s,
    dz_dy: S::f32s,
    eff_lo: S::f32s,
    eff_hi: S::f32s,
) -> (DepthTileSummary, bool) {
    let scale = S::f64s::splat(simd, D24_MAX_F64);
    let zero_i = S::i32s::splat(simd, 0);
    let d24_mask = S::i32s::splat(simd, 0x00FF_FFFF);
    let s8_mask = S::i32s::splat(simd, 0xFF00_0000u32 as i32);

    let w = S::f32s::LEN;
    let chunk_bits = (1u64 << w) - 1;
    let mut vmin = S::i32s::splat(simd, i32::MAX);
    let mut vmax = S::i32s::splat(simd, 0);
    let mut surviving = 0u64;
    let mut lane = 0usize;
    while lane < 64 {
        let mc = (live_mask >> lane) & chunk_bits;
        if mc != 0 {
            let cx = S::f32s::from_slice(simd, &TILE_CENTER_X[lane..lane + w]);
            let cy = S::f32s::from_slice(simd, &TILE_CENTER_Y[lane..lane + w]);
            let z_raw = cy.mul_add(dz_dy, cx.mul_add(dz_dx, z_org));
            let src_q =
                simd_quantize_d24_bounds::<S>(z_raw, eff_lo, eff_hi, scale, zero_i, d24_mask);
            let dst_w = S::u32s::from_slice(simd, &z_tile[lane..lane + w]).bitcast::<S::i32s>();
            let dst_q = dst_w & d24_mask;
            let mut cm = match CMP_CONST {
                sys::VK_COMPARE_OP_LESS => src_q.simd_lt(dst_q),
                sys::VK_COMPARE_OP_LESS_OR_EQUAL => src_q.simd_le(dst_q),
                _ => simd_cmp_i32(simd, src_q, dst_q, cmp_dyn),
            };
            if mc != chunk_bits {
                cm = cm & S::mask32s::from_bitmask(simd, mc);
            }
            let bits = cm.to_bitmask() & chunk_bits;
            surviving |= bits << lane;
            if write_depth && bits != 0 {
                let new_w = if PRESERVE_STENCIL {
                    (dst_w & s8_mask) | src_q
                } else {
                    src_q
                };
                cm.select(new_w, dst_w)
                    .bitcast::<S::u32s>()
                    .store_slice(&mut z_tile[lane..lane + w]);
                vmin = cm.select(vmin.min(src_q), vmin);
                vmax = cm.select(vmax.max(src_q), vmax);
            }
        }
        lane += w;
    }
    let write_cnt = if write_depth { surviving.count_ones() } else { 0 };
    let (written_z_min, written_z_max) = if write_cnt > 0 {
        (
            d24_to_f32(vmin.reduce_min() as u32),
            d24_to_f32(vmax.reduce_max() as u32),
        )
    } else {
        (f32::INFINITY, f32::NEG_INFINITY)
    };
    (
        DepthTileSummary {
            surviving_mask: surviving,
            wrote_any_depth: write_cnt > 0,
            written_z_min,
            written_z_max,
            written_depth_count: write_cnt,
        },
        write_cnt > 0,
    )
}

/// Fused native-width SIMD Early Depth Test + Write directly on a D24_UNORM_S8_UINT /
/// X8_D24_UNORM_PACK32 quad-linear tile.
#[inline(always)]
fn early_ds_tile_d24_simd<S: Simd, const PRESERVE_STENCIL: bool>(
    simd: S,
    z_tile: &mut [u32; 64],
    tri: &TriangleSetup,
    tile_px_x: i32,
    tile_px_y: i32,
    live_mask: u64,
    hiz_trivial_accept: bool,
    write_depth: bool,
    cmp: sys::VkCompareOp,
) -> (DepthTileSummary, bool) {
    if live_mask == 0 || cmp == sys::VK_COMPARE_OP_NEVER {
        return (
            DepthTileSummary {
                surviving_mask: 0,
                wrote_any_depth: false,
                written_z_min: f32::INFINITY,
                written_z_max: f32::NEG_INFINITY,
                written_depth_count: 0,
            },
            false,
        );
    }
    let trivial_pass = hiz_trivial_accept || cmp == sys::VK_COMPARE_OP_ALWAYS;
    if trivial_pass && !write_depth {
        return (
            DepthTileSummary {
                surviving_mask: live_mask,
                wrote_any_depth: false,
                written_z_min: f32::INFINITY,
                written_z_max: f32::NEG_INFINITY,
                written_depth_count: 0,
            },
            false,
        );
    }

    let (z_org_s, dz_dx_s, dz_dy_s) = tile_z_plane(tri, tile_px_x, tile_px_y);
    let z_org = S::f32s::splat(simd, z_org_s);
    let dz_dx = S::f32s::splat(simd, dz_dx_s);
    let dz_dy = S::f32s::splat(simd, dz_dy_s);
    let eff_lo = S::f32s::splat(simd, tri.z_clamp_min.clamp(0.0, 1.0));
    let eff_hi = S::f32s::splat(simd, tri.z_clamp_max.clamp(0.0, 1.0));

    if trivial_pass {
        let scale = S::f64s::splat(simd, D24_MAX_F64);
        let zero_i = S::i32s::splat(simd, 0);
        let d24_mask = S::i32s::splat(simd, 0x00FF_FFFF);
        let s8_mask = S::i32s::splat(simd, 0xFF00_0000u32 as i32);

        let w = S::f32s::LEN;
        let chunk_bits = (1u64 << w) - 1;
        let mut vmin = S::i32s::splat(simd, i32::MAX);
        let mut vmax = S::i32s::splat(simd, 0);

        let mut lane = 0usize;
        while lane < 64 {
            let mc = (live_mask >> lane) & chunk_bits;
            if mc != 0 {
                let cx = S::f32s::from_slice(simd, &TILE_CENTER_X[lane..lane + w]);
                let cy = S::f32s::from_slice(simd, &TILE_CENTER_Y[lane..lane + w]);
                let z_raw = cy.mul_add(dz_dy, cx.mul_add(dz_dx, z_org));
                let src_q =
                    simd_quantize_d24_bounds::<S>(z_raw, eff_lo, eff_hi, scale, zero_i, d24_mask);
                if mc == chunk_bits {
                    let new_w = if PRESERVE_STENCIL {
                        let dst_w = S::u32s::from_slice(simd, &z_tile[lane..lane + w])
                            .bitcast::<S::i32s>();
                        (dst_w & s8_mask) | src_q
                    } else {
                        src_q
                    };
                    new_w.bitcast::<S::u32s>().store_slice(&mut z_tile[lane..lane + w]);
                    vmin = vmin.min(src_q);
                    vmax = vmax.max(src_q);
                } else {
                    let dst_w = S::u32s::from_slice(simd, &z_tile[lane..lane + w])
                        .bitcast::<S::i32s>();
                    let new_w = if PRESERVE_STENCIL {
                        (dst_w & s8_mask) | src_q
                    } else {
                        src_q
                    };
                    let lm = S::mask32s::from_bitmask(simd, mc);
                    lm.select(new_w, dst_w)
                        .bitcast::<S::u32s>()
                        .store_slice(&mut z_tile[lane..lane + w]);
                    vmin = lm.select(vmin.min(src_q), vmin);
                    vmax = lm.select(vmax.max(src_q), vmax);
                }
            }
            lane += w;
        }
        let write_cnt = live_mask.count_ones();
        return (
            DepthTileSummary {
                surviving_mask: live_mask,
                wrote_any_depth: true,
                written_z_min: d24_to_f32(vmin.reduce_min() as u32),
                written_z_max: d24_to_f32(vmax.reduce_max() as u32),
                written_depth_count: write_cnt,
            },
            true,
        );
    }

    match cmp {
        sys::VK_COMPARE_OP_LESS_OR_EQUAL => early_ds_tile_d24_cmp_loop::<
            S,
            PRESERVE_STENCIL,
            { sys::VK_COMPARE_OP_LESS_OR_EQUAL },
        >(
            simd,
            z_tile,
            live_mask,
            write_depth,
            cmp,
            z_org,
            dz_dx,
            dz_dy,
            eff_lo,
            eff_hi,
        ),
        sys::VK_COMPARE_OP_LESS => early_ds_tile_d24_cmp_loop::<
            S,
            PRESERVE_STENCIL,
            { sys::VK_COMPARE_OP_LESS },
        >(
            simd,
            z_tile,
            live_mask,
            write_depth,
            cmp,
            z_org,
            dz_dx,
            dz_dy,
            eff_lo,
            eff_hi,
        ),
        _ => early_ds_tile_d24_cmp_loop::<S, PRESERVE_STENCIL, { u32::MAX }>(
            simd,
            z_tile,
            live_mask,
            write_depth,
            cmp,
            z_org,
            dz_dx,
            dz_dy,
            eff_lo,
            eff_hi,
        ),
    }
}

/// Fused native-width SIMD Early Depth Test + Write directly on a D16_UNORM quad-linear tile.
#[inline(always)]
unsafe fn early_ds_tile_d16_simd<S: Simd>(
    simd: S,
    z_tile: *mut u16,
    tri: &TriangleSetup,
    tile_px_x: i32,
    tile_px_y: i32,
    live_mask: u64,
    hiz_trivial_accept: bool,
    write_depth: bool,
    cmp: sys::VkCompareOp,
) -> (DepthTileSummary, bool) {
    if live_mask == 0 || cmp == sys::VK_COMPARE_OP_NEVER {
        return (
            DepthTileSummary {
                surviving_mask: 0,
                wrote_any_depth: false,
                written_z_min: f32::INFINITY,
                written_z_max: f32::NEG_INFINITY,
                written_depth_count: 0,
            },
            false,
        );
    }
    let trivial_pass = hiz_trivial_accept || cmp == sys::VK_COMPARE_OP_ALWAYS;
    if trivial_pass && !write_depth {
        return (
            DepthTileSummary {
                surviving_mask: live_mask,
                wrote_any_depth: false,
                written_z_min: f32::INFINITY,
                written_z_max: f32::NEG_INFINITY,
                written_depth_count: 0,
            },
            false,
        );
    }

    let (z_org_s, dz_dx_s, dz_dy_s) = tile_z_plane(tri, tile_px_x, tile_px_y);
    let z_org = S::f32s::splat(simd, z_org_s);
    let dz_dx = S::f32s::splat(simd, dz_dx_s);
    let dz_dy = S::f32s::splat(simd, dz_dy_s);
    let eff_lo = S::f32s::splat(simd, tri.z_clamp_min.clamp(0.0, 1.0));
    let eff_hi = S::f32s::splat(simd, tri.z_clamp_max.clamp(0.0, 1.0));
    let d16_max = S::f32s::splat(simd, D16_MAX);
    let half = S::f32s::splat(simd, 0.5);
    let zero_i = S::i32s::splat(simd, 0);
    let max_i = S::i32s::splat(simd, 0xFFFF);

    let w = S::f32s::LEN;
    let w16 = S::u16s::LEN;
    let chunk_w = (1u64 << w) - 1;
    let chunk_w16 = (1u64 << w16) - 1;
    let mut surviving = 0u64;
    let mut vmin = S::i32s::splat(simd, i32::MAX);
    let mut vmax = S::i32s::splat(simd, 0);
    let mut lane = 0usize;
    while lane < 64 {
        let mc16 = (live_mask >> lane) & chunk_w16;
        if mc16 != 0 {
            let sl = core::slice::from_raw_parts_mut(z_tile.add(lane), w16);
            let (dst_lo, dst_hi) = S::u16s::from_slice(simd, sl).widen();
            let mut outs = [dst_lo, dst_hi];
            let mut wrote_pair = false;
            for (hi_idx, dst_u) in outs.iter_mut().enumerate() {
                let l = lane + hi_idx * w;
                let mc = (live_mask >> l) & chunk_w;
                if mc != 0 {
                    let cx = S::f32s::from_slice(simd, &TILE_CENTER_X[l..l + w]);
                    let cy = S::f32s::from_slice(simd, &TILE_CENTER_Y[l..l + w]);
                    let z_raw = cy.mul_add(dz_dy, cx.mul_add(dz_dx, z_org));
                    let src_q = simd_quantize_d16_bounds::<S>(
                        z_raw, eff_lo, eff_hi, d16_max, half, zero_i, max_i,
                    );
                    if trivial_pass {
                        surviving |= mc << l;
                        if write_depth {
                            if mc == chunk_w {
                                *dst_u = src_q.bitcast::<S::u32s>();
                                vmin = vmin.min(src_q);
                                vmax = vmax.max(src_q);
                            } else {
                                let lm = S::mask32s::from_bitmask(simd, mc);
                                *dst_u = lm.select(src_q.bitcast::<S::u32s>(), *dst_u);
                                vmin = lm.select(vmin.min(src_q), vmin);
                                vmax = lm.select(vmax.max(src_q), vmax);
                            }
                            wrote_pair = true;
                        }
                    } else {
                        let dst_q = dst_u.bitcast::<S::i32s>();
                        let mut cm = simd_cmp_i32(simd, src_q, dst_q, cmp);
                        if mc != chunk_w {
                            cm = cm & S::mask32s::from_bitmask(simd, mc);
                        }
                        let bits = cm.to_bitmask() & chunk_w;
                        surviving |= bits << l;
                        if write_depth && bits != 0 {
                            *dst_u = cm.select(src_q.bitcast::<S::u32s>(), *dst_u);
                            vmin = cm.select(vmin.min(src_q), vmin);
                            vmax = cm.select(vmax.max(src_q), vmax);
                            wrote_pair = true;
                        }
                    }
                }
            }
            if wrote_pair {
                outs[0].relaxed_narrow(outs[1]).store_slice(sl);
            }
        }
        lane += w16;
    }
    let write_cnt = if write_depth { surviving.count_ones() } else { 0 };
    let (written_z_min, written_z_max) = if write_cnt > 0 {
        (
            (vmin.reduce_min() as f32) * D16_INV,
            (vmax.reduce_max() as f32) * D16_INV,
        )
    } else {
        (f32::INFINITY, f32::NEG_INFINITY)
    };
    (
        DepthTileSummary {
            surviving_mask: surviving,
            wrote_any_depth: write_cnt > 0,
            written_z_min,
            written_z_max,
            written_depth_count: write_cnt,
        },
        write_cnt > 0,
    )
}

crate::define_simd_dispatch! {
    pub(super) unsafe fn early_ds_tile_d32f_fast(
        z_tile: &mut [f32; 64],
        tri: &TriangleSetup,
        tile_px_x: i32,
        tile_px_y: i32,
        live_mask: u64,
        hiz_trivial_accept: bool,
        write_depth: bool,
        cmp: sys::VkCompareOp,
    ) -> (DepthTileSummary, bool) => early_ds_tile_d32f_simd
}
crate::define_simd_dispatch! {
    pub(super) unsafe fn early_ds_tile_d24_fast<const PRESERVE_STENCIL: bool>(
        z_tile: &mut [u32; 64],
        tri: &TriangleSetup,
        tile_px_x: i32,
        tile_px_y: i32,
        live_mask: u64,
        hiz_trivial_accept: bool,
        write_depth: bool,
        cmp: sys::VkCompareOp,
    ) -> (DepthTileSummary, bool) => early_ds_tile_d24_simd
}
crate::define_simd_dispatch! {
    pub(super) unsafe fn early_ds_tile_d16_fast(
        z_tile: *mut u16,
        tri: &TriangleSetup,
        tile_px_x: i32,
        tile_px_y: i32,
        live_mask: u64,
        hiz_trivial_accept: bool,
        write_depth: bool,
        cmp: sys::VkCompareOp,
    ) -> (DepthTileSummary, bool) => early_ds_tile_d16_simd
}

/// Fused 1× Early Depth Test + Write directly on an L1 quad-linear depth tile (`interior && quad_base == 0`),
/// evaluating depth straight from `TriangleSetup` in native-width SIMD with zero `out_depth` intermediate.
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn early_ds_tile_1x(
    tile_ptr: *mut u8,
    format: sys::VkFormat,
    tri: &TriangleSetup,
    tile_px_x: i32,
    tile_px_y: i32,
    live_mask: u64,
    hiz_trivial_accept: bool,
    depth_write: bool,
    cmp: sys::VkCompareOp,
) -> Option<(DepthTileSummary, bool)> {
    match format {
        sys::VK_FORMAT_D32_SFLOAT => {
            let tile = &mut *(tile_ptr as *mut TileU32);
            Some(early_ds_tile_d32f_fast(
                tile.as_f32_slice_mut(),
                tri,
                tile_px_x,
                tile_px_y,
                live_mask,
                hiz_trivial_accept,
                depth_write,
                cmp,
            ))
        }
        sys::VK_FORMAT_D24_UNORM_S8_UINT => {
            let tile = &mut *(tile_ptr as *mut TileU32);
            Some(early_ds_tile_d24_fast::<true>(
                &mut tile.0,
                tri,
                tile_px_x,
                tile_px_y,
                live_mask,
                hiz_trivial_accept,
                depth_write,
                cmp,
            ))
        }
        sys::VK_FORMAT_X8_D24_UNORM_PACK32 => {
            let tile = &mut *(tile_ptr as *mut TileU32);
            Some(early_ds_tile_d24_fast::<false>(
                &mut tile.0,
                tri,
                tile_px_x,
                tile_px_y,
                live_mask,
                hiz_trivial_accept,
                depth_write,
                cmp,
            ))
        }
        sys::VK_FORMAT_D16_UNORM => Some(early_ds_tile_d16_fast(
            tile_ptr as *mut u16,
            tri,
            tile_px_x,
            tile_px_y,
            live_mask,
            hiz_trivial_accept,
            depth_write,
            cmp,
        )),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn early_z_tile_32(
    tile: &TileU32,
    format: sys::VkFormat,
    cmp: sys::VkCompareOp,
    tri: &TriangleSetup,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    live_mask: u64,
) -> u64 {
    if cmp == sys::VK_COMPARE_OP_ALWAYS {
        return live_mask;
    }
    if cmp == sys::VK_COMPARE_OP_NEVER {
        return 0;
    }
    if interior && quad_base == 0 {
        if format == sys::VK_FORMAT_D32_SFLOAT {
            return early_z_tile_d32f_fast(tile.as_f32_slice(), cmp, tri, tile_px_x, tile_px_y, live_mask);
        }
        return early_z_tile_d24_fast(&tile.0, cmp, tri, tile_px_x, tile_px_y, live_mask);
    }

    let base_lane = (quad_base as usize) * 4;
    let mut m = live_mask;
    let mut surviving = 0u64;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
        let tlane = base_lane + lane;
        if tlane >= 64 {
            continue;
        }
        let (qx, qy) = Z_ORDER_QUAD_OFFSETS[tlane >> 2];
        let px = tile_px_x + (qx as i32) + ((tlane & 1) as i32);
        let py = tile_px_y + (qy as i32) + (((tlane >> 1) & 1) as i32);
        if !interior {
            if px < 0 || py < 0 || (px as u32) >= width || (py as u32) >= height {
                continue;
            }
        }
        let src_z_raw = tri.eval_depth_at(px as f32 + 0.5, py as f32 + 0.5);
        let (src_z, dst_z) = if format == sys::VK_FORMAT_D32_SFLOAT {
            (src_z_raw, f32::from_bits(tile.0[tlane]))
        } else {
            (
                d24_to_f32(quantize_d24(src_z_raw)),
                d24_to_f32(tile.0[tlane]),
            )
        };
        if depth_compare(cmp, src_z, dst_z) {
            surviving |= 1u64 << lane;
        }
    }
    surviving
}

#[inline(always)]
fn ds_tile_d32f_simd<S: Simd>(
    simd: S,
    z_tile: &mut [f32; 64],
    out_depth: &[f32; 64],
    live_mask: u64,
    early_z_passed: bool,
    write_depth: bool,
    cmp: sys::VkCompareOp,
) -> (DepthTileSummary, bool) {
    if live_mask == 0 {
        return (
            DepthTileSummary {
                surviving_mask: 0,
                wrote_any_depth: false,
                written_z_min: f32::INFINITY,
                written_z_max: f32::NEG_INFINITY,
                written_depth_count: 0,
            },
            false,
        );
    }
    let w = S::f32s::LEN;
    let chunk_bits = (1u64 << w) - 1;
    let mut any_nan = S::mask32s::splat(simd, false);

    if early_z_passed || cmp == sys::VK_COMPARE_OP_ALWAYS {
        if !write_depth {
            return (
                DepthTileSummary {
                    surviving_mask: live_mask,
                    wrote_any_depth: false,
                    written_z_min: f32::INFINITY,
                    written_z_max: f32::NEG_INFINITY,
                    written_depth_count: 0,
                },
                false,
            );
        }
        let mut vmin = S::f32s::splat(simd, f32::INFINITY);
        let mut vmax = S::f32s::splat(simd, f32::NEG_INFINITY);
        let mut lane = 0usize;
        if live_mask == u64::MAX {
            while lane < 64 {
                let zv = S::f32s::from_slice(simd, &out_depth[lane..lane + w]);
                any_nan = any_nan | zv.is_nan();
                vmin = vmin.min(zv);
                vmax = vmax.max(zv);
                zv.store_slice(&mut z_tile[lane..lane + w]);
                lane += w;
            }
        } else {
            while lane < 64 {
                let mc = (live_mask >> lane) & chunk_bits;
                if mc == chunk_bits {
                    let zv = S::f32s::from_slice(simd, &out_depth[lane..lane + w]);
                    any_nan = any_nan | zv.is_nan();
                    vmin = vmin.min(zv);
                    vmax = vmax.max(zv);
                    zv.store_slice(&mut z_tile[lane..lane + w]);
                } else if mc != 0 {
                    let lm = S::mask32s::from_bitmask(simd, mc);
                    let src = S::f32s::from_slice(simd, &out_depth[lane..lane + w]);
                    let dst = S::f32s::from_slice(simd, &z_tile[lane..lane + w]);
                    lm.select(src, dst).store_slice(&mut z_tile[lane..lane + w]);
                    any_nan = any_nan | (lm & src.is_nan());
                    vmin = lm.select(vmin.min(src), vmin);
                    vmax = lm.select(vmax.max(src), vmax);
                }
                lane += w;
            }
        }
        let write_cnt = live_mask.count_ones();
        let (written_z_min, written_z_max) = if any_nan.any_true() {
            (f32::NEG_INFINITY, f32::INFINITY)
        } else {
            (vmin.reduce_min(), vmax.reduce_max())
        };
        return (
            DepthTileSummary {
                surviving_mask: live_mask,
                wrote_any_depth: true,
                written_z_min,
                written_z_max,
                written_depth_count: write_cnt,
            },
            true,
        );
    }

    let mut surviving = 0u64;
    let mut vmin = S::f32s::splat(simd, f32::INFINITY);
    let mut vmax = S::f32s::splat(simd, f32::NEG_INFINITY);
    let mut lane = 0usize;
    while lane < 64 {
        let mc = (live_mask >> lane) & chunk_bits;
        if mc != 0 {
            let src = S::f32s::from_slice(simd, &out_depth[lane..lane + w]);
            let dst = S::f32s::from_slice(simd, &z_tile[lane..lane + w]);
            let mut cm = simd_cmp_f32(simd, src, dst, cmp);
            if mc != chunk_bits {
                cm = cm & S::mask32s::from_bitmask(simd, mc);
            }
            let bits = cm.to_bitmask() & chunk_bits;
            surviving |= bits << lane;
            if write_depth && bits != 0 {
                cm.select(src, dst).store_slice(&mut z_tile[lane..lane + w]);
                any_nan = any_nan | (cm & src.is_nan());
                vmin = cm.select(vmin.min(src), vmin);
                vmax = cm.select(vmax.max(src), vmax);
            }
        }
        lane += w;
    }
    let write_cnt = if write_depth { surviving.count_ones() } else { 0 };
    let (written_z_min, written_z_max) = if write_cnt > 0 {
        if any_nan.any_true() {
            (f32::NEG_INFINITY, f32::INFINITY)
        } else {
            (vmin.reduce_min(), vmax.reduce_max())
        }
    } else {
        (f32::INFINITY, f32::NEG_INFINITY)
    };
    (
        DepthTileSummary {
            surviving_mask: surviving,
            wrote_any_depth: write_cnt > 0,
            written_z_min,
            written_z_max,
            written_depth_count: write_cnt,
        },
        write_cnt > 0,
    )
}

#[inline(always)]
fn simd_stencil_cmp_u8<S: Simd>(
    simd: S,
    op: sys::VkCompareOp,
    r_v: S::u8s,
    d_v: S::u8s,
) -> S::mask8s {
    match op {
        sys::VK_COMPARE_OP_NEVER => S::mask8s::splat(simd, false),
        sys::VK_COMPARE_OP_LESS => r_v.simd_lt(d_v),
        sys::VK_COMPARE_OP_EQUAL => r_v.simd_eq(d_v),
        sys::VK_COMPARE_OP_LESS_OR_EQUAL => r_v.simd_le(d_v),
        sys::VK_COMPARE_OP_GREATER => r_v.simd_gt(d_v),
        sys::VK_COMPARE_OP_NOT_EQUAL => r_v.simd_ne(d_v),
        sys::VK_COMPARE_OP_GREATER_OR_EQUAL => r_v.simd_ge(d_v),
        _ => S::mask8s::splat(simd, true),
    }
}

#[inline(always)]
fn simd_stencil_op_u8<S: Simd>(
    simd: S,
    op: sys::VkStencilOp,
    dst: S::u8s,
    ref_v: S::u8s,
) -> S::u8s {
    match op {
        sys::VK_STENCIL_OP_KEEP => dst,
        sys::VK_STENCIL_OP_ZERO => S::u8s::splat(simd, 0),
        sys::VK_STENCIL_OP_REPLACE => ref_v,
        sys::VK_STENCIL_OP_INCREMENT_AND_CLAMP => dst.saturating_add(S::u8s::splat(simd, 1)),
        sys::VK_STENCIL_OP_DECREMENT_AND_CLAMP => dst.saturating_sub(S::u8s::splat(simd, 1)),
        sys::VK_STENCIL_OP_INVERT => !dst,
        sys::VK_STENCIL_OP_INCREMENT_AND_WRAP => dst + S::u8s::splat(simd, 1),
        sys::VK_STENCIL_OP_DECREMENT_AND_WRAP => dst - S::u8s::splat(simd, 1),
        _ => dst,
    }
}

/// Native-width portable SIMD stencil test & op directly over a 64-byte quad-linear `S8_UINT` tile.
#[inline(always)]
unsafe fn ds_tile_s8_simd<S: Simd>(
    simd: S,
    tile_ptr: *mut u8,
    live_mask: u64,
    stencil_face: &StencilFaceState,
) -> (DepthTileSummary, bool) {
    if live_mask == 0 {
        return (
            DepthTileSummary {
                surviving_mask: 0,
                wrote_any_depth: false,
                written_z_min: f32::INFINITY,
                written_z_max: f32::NEG_INFINITY,
                written_depth_count: 0,
            },
            false,
        );
    }
    let ref_u8 = (stencil_face.reference & 0xFF) as u8;
    let cmp_mask = (stencil_face.compare_mask & 0xFF) as u8;
    let wr_mask = (stencil_face.write_mask & 0xFF) as u8;
    let cmp_op = stencil_face.compare_op;
    let fail_op = stencil_face.fail_op;
    let pass_op = stencil_face.pass_op;
    let read_only = wr_mask == 0
        || (fail_op == sys::VK_STENCIL_OP_KEEP && pass_op == sys::VK_STENCIL_OP_KEEP);

    let w = S::u8s::LEN;
    let chunk_bits: u64 = if w >= 64 { u64::MAX } else { (1u64 << w) - 1 };

    if read_only {
        if cmp_op == sys::VK_COMPARE_OP_ALWAYS {
            return (
                DepthTileSummary {
                    surviving_mask: live_mask,
                    wrote_any_depth: false,
                    written_z_min: f32::INFINITY,
                    written_z_max: f32::NEG_INFINITY,
                    written_depth_count: 0,
                },
                false,
            );
        }
        if cmp_op == sys::VK_COMPARE_OP_NEVER {
            return (
                DepthTileSummary {
                    surviving_mask: 0,
                    wrote_any_depth: false,
                    written_z_min: f32::INFINITY,
                    written_z_max: f32::NEG_INFINITY,
                    written_depth_count: 0,
                },
                false,
            );
        }
        let cmp_m_v = S::u8s::splat(simd, cmp_mask);
        let r_v = S::u8s::splat(simd, ref_u8 & cmp_mask);
        let mut surviving = 0u64;
        let mut off = 0usize;
        while off < 64 {
            let mc = (live_mask >> off) & chunk_bits;
            if mc != 0 {
                let dst = S::u8s::from_slice(simd, core::slice::from_raw_parts(tile_ptr.add(off), w));
                let pass_v = simd_stencil_cmp_u8(simd, cmp_op, r_v, dst & cmp_m_v);
                let bits = pass_v.to_bitmask() & mc;
                surviving |= bits << off;
            }
            off += w;
        }
        return (
            DepthTileSummary {
                surviving_mask: surviving,
                wrote_any_depth: false,
                written_z_min: f32::INFINITY,
                written_z_max: f32::NEG_INFINITY,
                written_depth_count: 0,
            },
            false,
        );
    }

    let ref_v = S::u8s::splat(simd, ref_u8);
    let cmp_m_v = S::u8s::splat(simd, cmp_mask);
    let wr_m_v = S::u8s::splat(simd, wr_mask);
    let r_v = S::u8s::splat(simd, ref_u8 & cmp_mask);
    let mut surviving = 0u64;
    let mut diff_acc = S::u8s::splat(simd, 0);
    let mut off = 0usize;
    while off < 64 {
        let mc = (live_mask >> off) & chunk_bits;
        if mc != 0 {
            let sl = core::slice::from_raw_parts_mut(tile_ptr.add(off), w);
            let dst = S::u8s::from_slice(simd, sl);
            let pass_v = simd_stencil_cmp_u8(simd, cmp_op, r_v, dst & cmp_m_v);
            let bits = pass_v.to_bitmask() & mc;
            surviving |= bits << off;

            let pass_val = simd_stencil_op_u8(simd, pass_op, dst, ref_v);
            let fail_val = simd_stencil_op_u8(simd, fail_op, dst, ref_v);
            let op_val = pass_v.select(pass_val, fail_val);
            let masked_val = (op_val & wr_m_v) | (dst & !wr_m_v);
            let new_s = if mc == chunk_bits {
                masked_val
            } else {
                S::mask8s::from_bitmask(simd, mc).select(masked_val, dst)
            };
            diff_acc = diff_acc | (new_s ^ dst);
            new_s.store_slice(sl);
        }
        off += w;
    }
    let dirty = diff_acc.simd_ne(S::u8s::splat(simd, 0)).any_true();
    (
        DepthTileSummary {
            surviving_mask: surviving,
            wrote_any_depth: false,
            written_z_min: f32::INFINITY,
            written_z_max: f32::NEG_INFINITY,
            written_depth_count: 0,
        },
        dirty,
    )
}

#[inline(always)]
fn ds_tile_d24_simd<S: Simd, const PRESERVE_STENCIL: bool>(
    simd: S,
    z_tile: &mut [u32; 64],
    out_depth: &[f32; 64],
    live_mask: u64,
    early_z_passed: bool,
    write_depth: bool,
    cmp: sys::VkCompareOp,
) -> (DepthTileSummary, bool) {
    if live_mask == 0 {
        return (
            DepthTileSummary {
                surviving_mask: 0,
                wrote_any_depth: false,
                written_z_min: f32::INFINITY,
                written_z_max: f32::NEG_INFINITY,
                written_depth_count: 0,
            },
            false,
        );
    }
    let d24_mask = S::i32s::splat(simd, 0x00FF_FFFF);
    let s8_mask = S::i32s::splat(simd, 0xFF00_0000u32 as i32);
    let w = S::f32s::LEN;
    let chunk_bits = (1u64 << w) - 1;

    if early_z_passed || cmp == sys::VK_COMPARE_OP_ALWAYS {
        if !write_depth {
            return (
                DepthTileSummary {
                    surviving_mask: live_mask,
                    wrote_any_depth: false,
                    written_z_min: f32::INFINITY,
                    written_z_max: f32::NEG_INFINITY,
                    written_depth_count: 0,
                },
                false,
            );
        }
        let mut vmin = S::i32s::splat(simd, i32::MAX);
        let mut vmax = S::i32s::splat(simd, 0);
        let mut lane = 0usize;
        while lane < 64 {
            let mc = (live_mask >> lane) & chunk_bits;
            if mc != 0 {
                let src_q = simd_quantize_d24(simd, S::f32s::from_slice(simd, &out_depth[lane..lane + w]));
                let dst_w = S::u32s::from_slice(simd, &z_tile[lane..lane + w]).bitcast::<S::i32s>();
                let new_w = if PRESERVE_STENCIL {
                    (dst_w & s8_mask) | src_q
                } else {
                    src_q
                };
                if mc == chunk_bits {
                    new_w.bitcast::<S::u32s>().store_slice(&mut z_tile[lane..lane + w]);
                    vmin = vmin.min(src_q);
                    vmax = vmax.max(src_q);
                } else {
                    let lm = S::mask32s::from_bitmask(simd, mc);
                    lm.select(new_w, dst_w)
                        .bitcast::<S::u32s>()
                        .store_slice(&mut z_tile[lane..lane + w]);
                    vmin = lm.select(vmin.min(src_q), vmin);
                    vmax = lm.select(vmax.max(src_q), vmax);
                }
            }
            lane += w;
        }
        let write_cnt = live_mask.count_ones();
        return (
            DepthTileSummary {
                surviving_mask: live_mask,
                wrote_any_depth: true,
                written_z_min: d24_to_f32(vmin.reduce_min() as u32),
                written_z_max: d24_to_f32(vmax.reduce_max() as u32),
                written_depth_count: write_cnt,
            },
            true,
        );
    }

    let mut surviving = 0u64;
    let mut vmin = S::i32s::splat(simd, i32::MAX);
    let mut vmax = S::i32s::splat(simd, 0);
    let mut lane = 0usize;
    while lane < 64 {
        let mc = (live_mask >> lane) & chunk_bits;
        if mc != 0 {
            let src_q = simd_quantize_d24(simd, S::f32s::from_slice(simd, &out_depth[lane..lane + w]));
            let dst_w = S::u32s::from_slice(simd, &z_tile[lane..lane + w]).bitcast::<S::i32s>();
            let dst_q = dst_w & d24_mask;
            let mut cm = simd_cmp_i32(simd, src_q, dst_q, cmp);
            if mc != chunk_bits {
                cm = cm & S::mask32s::from_bitmask(simd, mc);
            }
            let bits = cm.to_bitmask() & chunk_bits;
            surviving |= bits << lane;
            if write_depth && bits != 0 {
                let new_w = if PRESERVE_STENCIL {
                    (dst_w & s8_mask) | src_q
                } else {
                    src_q
                };
                cm.select(new_w, dst_w)
                    .bitcast::<S::u32s>()
                    .store_slice(&mut z_tile[lane..lane + w]);
                vmin = cm.select(vmin.min(src_q), vmin);
                vmax = cm.select(vmax.max(src_q), vmax);
            }
        }
        lane += w;
    }
    let write_cnt = if write_depth { surviving.count_ones() } else { 0 };
    let (written_z_min, written_z_max) = if write_cnt > 0 {
        (d24_to_f32(vmin.reduce_min() as u32), d24_to_f32(vmax.reduce_max() as u32))
    } else {
        (f32::INFINITY, f32::NEG_INFINITY)
    };
    (
        DepthTileSummary {
            surviving_mask: surviving,
            wrote_any_depth: write_cnt > 0,
            written_z_min,
            written_z_max,
            written_depth_count: write_cnt,
        },
        write_cnt > 0,
    )
}

#[inline(always)]
unsafe fn ds_tile_d16_simd<S: Simd>(
    simd: S,
    z_tile: *mut u16,
    out_depth: &[f32; 64],
    live_mask: u64,
    early_z_passed: bool,
    write_depth: bool,
    cmp: sys::VkCompareOp,
) -> (DepthTileSummary, bool) {
    if live_mask == 0 {
        return (
            DepthTileSummary {
                surviving_mask: 0,
                wrote_any_depth: false,
                written_z_min: f32::INFINITY,
                written_z_max: f32::NEG_INFINITY,
                written_depth_count: 0,
            },
            false,
        );
    }
    let w = S::f32s::LEN;
    let w16 = S::u16s::LEN;
    let chunk_w = (1u64 << w) - 1;
    let chunk_w16 = (1u64 << w16) - 1;

    if early_z_passed || cmp == sys::VK_COMPARE_OP_ALWAYS {
        if !write_depth {
            return (
                DepthTileSummary {
                    surviving_mask: live_mask,
                    wrote_any_depth: false,
                    written_z_min: f32::INFINITY,
                    written_z_max: f32::NEG_INFINITY,
                    written_depth_count: 0,
                },
                false,
            );
        }
        let mut vmin = S::i32s::splat(simd, i32::MAX);
        let mut vmax = S::i32s::splat(simd, 0);
        let mut lane = 0usize;
        while lane < 64 {
            let mc16 = (live_mask >> lane) & chunk_w16;
            if mc16 != 0 {
                let sl = core::slice::from_raw_parts_mut(z_tile.add(lane), w16);
                let (dst_lo, dst_hi) = S::u16s::from_slice(simd, sl).widen();
                let mut outs = [dst_lo, dst_hi];
                for (hi_idx, dst_u) in outs.iter_mut().enumerate() {
                    let l = lane + hi_idx * w;
                    let mc = (live_mask >> l) & chunk_w;
                    if mc != 0 {
                        let src_q = simd_quantize_d16(simd, S::f32s::from_slice(simd, &out_depth[l..l + w]));
                        if mc == chunk_w {
                            vmin = vmin.min(src_q);
                            vmax = vmax.max(src_q);
                            *dst_u = src_q.bitcast::<S::u32s>();
                        } else {
                            let lm = S::mask32s::from_bitmask(simd, mc);
                            vmin = lm.select(vmin.min(src_q), vmin);
                            vmax = lm.select(vmax.max(src_q), vmax);
                            *dst_u = lm.select(src_q.bitcast::<S::u32s>(), *dst_u);
                        }
                    }
                }
                outs[0].relaxed_narrow(outs[1]).store_slice(sl);
            }
            lane += w16;
        }
        let write_cnt = live_mask.count_ones();
        return (
            DepthTileSummary {
                surviving_mask: live_mask,
                wrote_any_depth: true,
                written_z_min: (vmin.reduce_min() as f32) * D16_INV,
                written_z_max: (vmax.reduce_max() as f32) * D16_INV,
                written_depth_count: write_cnt,
            },
            true,
        );
    }

    let mut surviving = 0u64;
    let mut vmin = S::i32s::splat(simd, i32::MAX);
    let mut vmax = S::i32s::splat(simd, 0);
    let mut lane = 0usize;
    while lane < 64 {
        let mc16 = (live_mask >> lane) & chunk_w16;
        if mc16 != 0 {
            let sl = core::slice::from_raw_parts_mut(z_tile.add(lane), w16);
            let (dst_lo, dst_hi) = S::u16s::from_slice(simd, sl).widen();
            let mut outs = [dst_lo, dst_hi];
            let mut wrote_pair = false;
            for (hi_idx, dst_u) in outs.iter_mut().enumerate() {
                let l = lane + hi_idx * w;
                let mc = (live_mask >> l) & chunk_w;
                if mc != 0 {
                    let src_q = simd_quantize_d16(simd, S::f32s::from_slice(simd, &out_depth[l..l + w]));
                    let dst_q = (*dst_u).bitcast::<S::i32s>();
                    let mut cm = simd_cmp_i32(simd, src_q, dst_q, cmp);
                    if mc != chunk_w {
                        cm = cm & S::mask32s::from_bitmask(simd, mc);
                    }
                    let bits = cm.to_bitmask() & chunk_w;
                    surviving |= bits << l;
                    if write_depth && bits != 0 {
                        vmin = cm.select(vmin.min(src_q), vmin);
                        vmax = cm.select(vmax.max(src_q), vmax);
                        *dst_u = cm.select(src_q.bitcast::<S::u32s>(), *dst_u);
                        wrote_pair = true;
                    }
                }
            }
            if wrote_pair {
                outs[0].relaxed_narrow(outs[1]).store_slice(sl);
            }
        }
        lane += w16;
    }
    let write_cnt = if write_depth { surviving.count_ones() } else { 0 };
    let (written_z_min, written_z_max) = if write_cnt > 0 {
        ((vmin.reduce_min() as f32) * D16_INV, (vmax.reduce_max() as f32) * D16_INV)
    } else {
        (f32::INFINITY, f32::NEG_INFINITY)
    };
    (
        DepthTileSummary {
            surviving_mask: surviving,
            wrote_any_depth: write_cnt > 0,
            written_z_min,
            written_z_max,
            written_depth_count: write_cnt,
        },
        write_cnt > 0,
    )
}

crate::define_simd_dispatch! {
    pub(super) unsafe fn ds_tile_d32f_fast(
        z_tile: &mut [f32; 64],
        out_depth: &[f32; 64],
        live_mask: u64,
        early_z_passed: bool,
        write_depth: bool,
        cmp: sys::VkCompareOp,
    ) -> (DepthTileSummary, bool) => ds_tile_d32f_simd
}
crate::define_simd_dispatch! {
    pub(crate) unsafe fn ds_tile_s8_fast(
        tile_ptr: *mut u8,
        live_mask: u64,
        stencil_face: &StencilFaceState,
    ) -> (DepthTileSummary, bool) => ds_tile_s8_simd
}
crate::define_simd_dispatch! {
    pub(super) unsafe fn ds_tile_d24_fast<const PRESERVE_STENCIL: bool>(
        z_tile: &mut [u32; 64],
        out_depth: &[f32; 64],
        live_mask: u64,
        early_z_passed: bool,
        write_depth: bool,
        cmp: sys::VkCompareOp,
    ) -> (DepthTileSummary, bool) => ds_tile_d24_simd
}
crate::define_simd_dispatch! {
    pub(super) unsafe fn ds_tile_d16_fast(
        z_tile: *mut u16,
        out_depth: &[f32; 64],
        live_mask: u64,
        early_z_passed: bool,
        write_depth: bool,
        cmp: sys::VkCompareOp,
    ) -> (DepthTileSummary, bool) => ds_tile_d16_simd
}

/// Depth/stencil test & writeback directly against an L1-resident quad-linear 8×8 `TileU32`.
/// Returns `(summary, tile_modified)`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn ds_wave_tile_32(
    tile: &mut TileU32,
    format: sys::VkFormat,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    live_mask: u64,
    out_depth: &[f32; 64],
    out_stencil_ref: Option<&[u32; 64]>,
    early_z_passed: bool,
    hiz_reject: bool,
    depth_test: bool,
    depth_write: bool,
    depth_cmp: sys::VkCompareOp,
    stencil_test: bool,
    stencil_face: &StencilFaceState,
) -> (DepthTileSummary, bool) {
    let has_s = format == sys::VK_FORMAT_D24_UNORM_S8_UINT;
    if !(stencil_test && has_s) {
        let eff_cmp = if depth_test {
            depth_cmp
        } else {
            sys::VK_COMPARE_OP_ALWAYS
        };
        let eff_write = depth_test && depth_write;
        if hiz_reject || eff_cmp == sys::VK_COMPARE_OP_NEVER {
            return (
                DepthTileSummary {
                    surviving_mask: 0,
                    wrote_any_depth: false,
                    written_z_min: f32::INFINITY,
                    written_z_max: f32::NEG_INFINITY,
                    written_depth_count: 0,
                },
                false,
            );
        }
        if interior && quad_base == 0 {
            if format == sys::VK_FORMAT_D32_SFLOAT {
                return ds_tile_d32f_fast(
                    tile.as_f32_slice_mut(),
                    out_depth,
                    live_mask,
                    early_z_passed,
                    eff_write,
                    eff_cmp,
                );
            }
            if format == sys::VK_FORMAT_D24_UNORM_S8_UINT {
                return ds_tile_d24_fast::<true>(
                    &mut tile.0,
                    out_depth,
                    live_mask,
                    early_z_passed,
                    eff_write,
                    eff_cmp,
                );
            }
            return ds_tile_d24_fast::<false>(
                &mut tile.0,
                out_depth,
                live_mask,
                early_z_passed,
                eff_write,
                eff_cmp,
            );
        }

        let base_lane = (quad_base as usize) * 4;
        let is_d32 = format == sys::VK_FORMAT_D32_SFLOAT;
        let mut surviving = 0u64;
        let mut wrote_any = false;
        let mut z_min = f32::INFINITY;
        let mut z_max = f32::NEG_INFINITY;
        let mut write_cnt = 0u32;
        let mut m = live_mask;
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
            let src_z_raw = out_depth[lane];
            let src_z = if is_d32 {
                src_z_raw
            } else {
                d24_to_f32(quantize_d24(src_z_raw))
            };
            let slot = &mut tile.0[tlane];
            let pass = if early_z_passed || eff_cmp == sys::VK_COMPARE_OP_ALWAYS {
                true
            } else {
                let dst_z = if is_d32 {
                    f32::from_bits(*slot)
                } else {
                    d24_to_f32(*slot)
                };
                depth_compare(eff_cmp, src_z, dst_z)
            };
            if !pass {
                continue;
            }
            surviving |= 1u64 << lane;
            if eff_write {
                if is_d32 {
                    *slot = src_z.to_bits();
                } else if format == sys::VK_FORMAT_D24_UNORM_S8_UINT {
                    *slot = (*slot & 0xFF00_0000) | quantize_d24(src_z_raw);
                } else {
                    *slot = quantize_d24(src_z_raw);
                }
                wrote_any = true;
                accum_z_bounds(&mut z_min, &mut z_max, src_z);
                write_cnt += 1;
            }
        }
        return (
            DepthTileSummary {
                surviving_mask: surviving,
                wrote_any_depth: wrote_any,
                written_z_min: z_min,
                written_z_max: z_max,
                written_depth_count: write_cnt,
            },
            wrote_any,
        );
    }

    // Stencil-enabled D24_UNORM_S8_UINT directly in the quad-linear tile cache.
    if !depth_test && interior && quad_base == 0 && out_stencil_ref.is_none() {
        let mut s_buf = [0u8; 64];
        for i in 0..64 {
            s_buf[i] = (tile.0[i] >> 24) as u8;
        }
        let (summary, dirty) = ds_tile_s8_fast(s_buf.as_mut_ptr(), live_mask, stencil_face);
        if dirty {
            for i in 0..64 {
                tile.0[i] = (tile.0[i] & 0x00FF_FFFF) | ((s_buf[i] as u32) << 24);
            }
        }
        return (summary, dirty);
    }
    let base_ref_u8 = (stencil_face.reference & 0xFF) as u8;
    let cmp_mask = (stencil_face.compare_mask & 0xFF) as u8;
    let wr_mask = (stencil_face.write_mask & 0xFF) as u8;
    let base_lane = (quad_base as usize) * 4;
    let mut surviving = 0u64;
    let mut wrote_any = false;
    let mut dirty = false;
    let mut z_min = f32::INFINITY;
    let mut z_max = f32::NEG_INFINITY;
    let mut write_cnt = 0u32;
    let mut m = live_mask;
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
        let slot = &mut tile.0[tlane];
        let v = *slot;
        let dst_z = d24_to_f32(v);
        let dst_s = (v >> 24) as u8;
        let ref_u8 = if let Some(sr) = out_stencil_ref {
            (sr[lane] & 0xFF) as u8
        } else {
            base_ref_u8
        };
        if !stencil_compare(stencil_face.compare_op, ref_u8, dst_s, cmp_mask) {
            let op_val = apply_stencil_op(stencil_face.fail_op, dst_s, ref_u8);
            let masked = mask_stencil_write(dst_s, op_val, wr_mask);
            if masked != dst_s {
                *slot = (v & 0x00FF_FFFF) | ((masked as u32) << 24);
                dirty = true;
            }
            continue;
        }
        let src_z_raw = out_depth[lane];
        let src_z_d24 = quantize_d24(src_z_raw);
        let src_z = d24_to_f32(src_z_d24);
        let depth_pass = if depth_test {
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
            let op_val = apply_stencil_op(stencil_face.depth_fail_op, dst_s, ref_u8);
            let masked = mask_stencil_write(dst_s, op_val, wr_mask);
            if masked != dst_s {
                *slot = (v & 0x00FF_FFFF) | ((masked as u32) << 24);
                dirty = true;
            }
            continue;
        }
        surviving |= 1u64 << lane;
        let op_val = apply_stencil_op(stencil_face.pass_op, dst_s, ref_u8);
        let new_s = mask_stencil_write(dst_s, op_val, wr_mask);
        let write_s = new_s != dst_s;
        let write_d = depth_test && depth_write;
        if write_d || write_s {
            let d_bits = if write_d {
                src_z_d24
            } else {
                v & 0x00FF_FFFF
            };
            let s_bits = if write_s {
                (new_s as u32) << 24
            } else {
                v & 0xFF00_0000
            };
            *slot = d_bits | s_bits;
            dirty = true;
            if write_d {
                wrote_any = true;
                accum_z_bounds(&mut z_min, &mut z_max, src_z);
                write_cnt += 1;
            }
        }
    }
    (
        DepthTileSummary {
            surviving_mask: surviving,
            wrote_any_depth: wrote_any,
            written_z_min: z_min,
            written_z_max: z_max,
            written_depth_count: write_cnt,
        },
        dirty,
    )
}

/// Early-Z test against any cached 1× quad-linear depth tile (`D16`, `D32F`, `D24S8`, `X8D24`, `D32F_S8`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn early_z_tile_1x(
    tile_ptr: *const u8,
    format: sys::VkFormat,
    cmp: sys::VkCompareOp,
    tri: &TriangleSetup,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    live_mask: u64,
) -> u64 {
    if is_cached_depth_32_format(format) {
        return early_z_tile_32(
            &*(tile_ptr as *const TileU32),
            format,
            cmp,
            tri,
            tile_px_x,
            tile_px_y,
            width,
            height,
            interior,
            quad_base,
            live_mask,
        );
    }
    if cmp == sys::VK_COMPARE_OP_ALWAYS {
        return live_mask;
    }
    if cmp == sys::VK_COMPARE_OP_NEVER {
        return 0;
    }
    let is_d16 = format == sys::VK_FORMAT_D16_UNORM;
    if is_d16 && interior && quad_base == 0 {
        return early_z_tile_d16_fast(
            tile_ptr as *const u16,
            cmp,
            tri,
            tile_px_x,
            tile_px_y,
            live_mask,
        );
    }
    let base_lane = (quad_base as usize) * 4;
    let mut m = live_mask;
    let mut surviving = 0u64;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
        let tlane = base_lane + lane;
        if tlane >= 64 {
            continue;
        }
        let (qx, qy) = Z_ORDER_QUAD_OFFSETS[tlane >> 2];
        let px = tile_px_x + (qx as i32) + ((tlane & 1) as i32);
        let py = tile_px_y + (qy as i32) + (((tlane >> 1) & 1) as i32);
        if !interior {
            if px < 0 || py < 0 || (px as u32) >= width || (py as u32) >= height {
                continue;
            }
        }
        let src_z_raw = tri.eval_depth_at(px as f32 + 0.5, py as f32 + 0.5);
        let (src_z, dst_z) = if is_d16 {
            (
                (quantize_d16(src_z_raw) as f32) * D16_INV,
                (*(tile_ptr.add(tlane * 2) as *const u16) as f32) * D16_INV,
            )
        } else {
            // D32_SFLOAT_S8_UINT: 8B/px, bytes 0..4 = f32 depth
            (src_z_raw, *(tile_ptr.add(tlane * 8) as *const f32))
        };
        if depth_compare(cmp, src_z, dst_z) {
            surviving |= 1u64 << lane;
        }
    }
    surviving
}

/// Depth/stencil test & writeback against any cached 1× quad-linear depth tile (`D16`, `D32F`,
/// `D24S8`, `X8D24`, `D32F_S8`). Returns `(summary, tile_modified)`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn ds_wave_tile_1x(
    tile_ptr: *mut u8,
    format: sys::VkFormat,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    live_mask: u64,
    out_depth: &[f32; 64],
    out_stencil_ref: Option<&[u32; 64]>,
    early_z_passed: bool,
    hiz_reject: bool,
    depth_test: bool,
    depth_write: bool,
    depth_cmp: sys::VkCompareOp,
    stencil_test: bool,
    stencil_face: &StencilFaceState,
) -> (DepthTileSummary, bool) {
    if is_cached_depth_32_format(format) {
        return ds_wave_tile_32(
            &mut *(tile_ptr as *mut TileU32),
            format,
            tile_px_x,
            tile_px_y,
            width,
            height,
            interior,
            quad_base,
            live_mask,
            out_depth,
            out_stencil_ref,
            early_z_passed,
            hiz_reject,
            depth_test,
            depth_write,
            depth_cmp,
            stencil_test,
            stencil_face,
        );
    }

    if format == sys::VK_FORMAT_S8_UINT {
        let base_lane = (quad_base as usize) * 4;
        if !stencil_test {
            return (
                DepthTileSummary {
                    surviving_mask: live_mask,
                    wrote_any_depth: false,
                    written_z_min: f32::INFINITY,
                    written_z_max: f32::NEG_INFINITY,
                    written_depth_count: 0,
                },
                false,
            );
        }
        if interior && quad_base == 0 && out_stencil_ref.is_none() {
            return ds_tile_s8_fast(tile_ptr, live_mask, stencil_face);
        }
        let base_ref_u8 = (stencil_face.reference & 0xFF) as u8;
        let cmp_mask = (stencil_face.compare_mask & 0xFF) as u8;
        let wr_mask = (stencil_face.write_mask & 0xFF) as u8;
        let mut surviving = 0u64;
        let mut dirty = false;
        let mut m = live_mask;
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
            let p = tile_ptr.add(tlane);
            let dst_s = *p;
            let ref_u8 = if let Some(sr) = out_stencil_ref {
                (sr[lane] & 0xFF) as u8
            } else {
                base_ref_u8
            };
            if !stencil_compare(stencil_face.compare_op, ref_u8, dst_s, cmp_mask) {
                let op_val = apply_stencil_op(stencil_face.fail_op, dst_s, ref_u8);
                let masked = mask_stencil_write(dst_s, op_val, wr_mask);
                if masked != dst_s {
                    *p = masked;
                    dirty = true;
                }
                continue;
            }
            surviving |= 1u64 << lane;
            let op_val = apply_stencil_op(stencil_face.pass_op, dst_s, ref_u8);
            let new_s = mask_stencil_write(dst_s, op_val, wr_mask);
            if new_s != dst_s {
                *p = new_s;
                dirty = true;
            }
        }
        return (
            DepthTileSummary {
                surviving_mask: surviving,
                wrote_any_depth: false,
                written_z_min: f32::INFINITY,
                written_z_max: f32::NEG_INFINITY,
                written_depth_count: 0,
            },
            dirty,
        );
    }

    let is_d16 = format == sys::VK_FORMAT_D16_UNORM;
    let do_stencil = stencil_test && format == sys::VK_FORMAT_D32_SFLOAT_S8_UINT;
    let base_lane = (quad_base as usize) * 4;
    let mut surviving = 0u64;
    let mut wrote_any = false;
    let mut dirty = false;
    let mut z_min = f32::INFINITY;
    let mut z_max = f32::NEG_INFINITY;
    let mut write_cnt = 0u32;

    if !do_stencil {
        let eff_cmp = if depth_test {
            depth_cmp
        } else {
            sys::VK_COMPARE_OP_ALWAYS
        };
        let eff_write = depth_test && depth_write;
        if hiz_reject || eff_cmp == sys::VK_COMPARE_OP_NEVER {
            return (
                DepthTileSummary {
                    surviving_mask: 0,
                    wrote_any_depth: false,
                    written_z_min: f32::INFINITY,
                    written_z_max: f32::NEG_INFINITY,
                    written_depth_count: 0,
                },
                false,
            );
        }
        if is_d16 && interior && quad_base == 0 {
            return ds_tile_d16_fast(
                tile_ptr as *mut u16,
                out_depth,
                live_mask,
                early_z_passed,
                eff_write,
                eff_cmp,
            );
        }
        let mut m = live_mask;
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
            let src_z_raw = out_depth[lane];
            let src_z = if is_d16 {
                (quantize_d16(src_z_raw) as f32) * D16_INV
            } else {
                src_z_raw
            };
            let pass = if early_z_passed || eff_cmp == sys::VK_COMPARE_OP_ALWAYS {
                true
            } else {
                let dst_z = if is_d16 {
                    (*(tile_ptr.add(tlane * 2) as *const u16) as f32) * D16_INV
                } else {
                    *(tile_ptr.add(tlane * 8) as *const f32)
                };
                depth_compare(eff_cmp, src_z, dst_z)
            };
            if !pass {
                continue;
            }
            surviving |= 1u64 << lane;
            if eff_write {
                if is_d16 {
                    *(tile_ptr.add(tlane * 2) as *mut u16) = quantize_d16(src_z_raw);
                } else {
                    *(tile_ptr.add(tlane * 8) as *mut f32) = src_z;
                }
                wrote_any = true;
                dirty = true;
                accum_z_bounds(&mut z_min, &mut z_max, src_z);
                write_cnt += 1;
            }
        }
        return (
            DepthTileSummary {
                surviving_mask: surviving,
                wrote_any_depth: wrote_any,
                written_z_min: z_min,
                written_z_max: z_max,
                written_depth_count: write_cnt,
            },
            dirty,
        );
    }

    // Stencil-enabled D32_SFLOAT_S8_UINT directly in the 2-quarter (512B) quad-linear tile cache.
    if !depth_test && interior && quad_base == 0 && out_stencil_ref.is_none() {
        let mut s_buf = [0u8; 64];
        for i in 0..64 {
            s_buf[i] = *tile_ptr.add(i * 8 + 4);
        }
        let (summary, dirty) = ds_tile_s8_fast(s_buf.as_mut_ptr(), live_mask, stencil_face);
        if dirty {
            for i in 0..64 {
                *tile_ptr.add(i * 8 + 4) = s_buf[i];
            }
        }
        return (summary, dirty);
    }
    let base_ref_u8 = (stencil_face.reference & 0xFF) as u8;
    let cmp_mask = (stencil_face.compare_mask & 0xFF) as u8;
    let wr_mask = (stencil_face.write_mask & 0xFF) as u8;
    let mut m = live_mask;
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
        let p = tile_ptr.add(tlane * 8);
        let dst_z = *(p as *const f32);
        let dst_s = *p.add(4);
        let ref_u8 = if let Some(sr) = out_stencil_ref {
            (sr[lane] & 0xFF) as u8
        } else {
            base_ref_u8
        };
        if !stencil_compare(stencil_face.compare_op, ref_u8, dst_s, cmp_mask) {
            let op_val = apply_stencil_op(stencil_face.fail_op, dst_s, ref_u8);
            let masked = mask_stencil_write(dst_s, op_val, wr_mask);
            if masked != dst_s {
                *p.add(4) = masked;
                dirty = true;
            }
            continue;
        }
        let src_z = out_depth[lane];
        let depth_pass = if depth_test {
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
            let op_val = apply_stencil_op(stencil_face.depth_fail_op, dst_s, ref_u8);
            let masked = mask_stencil_write(dst_s, op_val, wr_mask);
            if masked != dst_s {
                *p.add(4) = masked;
                dirty = true;
            }
            continue;
        }
        surviving |= 1u64 << lane;
        let op_val = apply_stencil_op(stencil_face.pass_op, dst_s, ref_u8);
        let new_s = mask_stencil_write(dst_s, op_val, wr_mask);
        let write_s = new_s != dst_s;
        if depth_test && depth_write {
            *(p as *mut f32) = src_z;
            wrote_any = true;
            dirty = true;
            accum_z_bounds(&mut z_min, &mut z_max, src_z);
            write_cnt += 1;
        }
        if write_s {
            *p.add(4) = new_s;
            dirty = true;
        }
    }
    (
        DepthTileSummary {
            surviving_mask: surviving,
            wrote_any_depth: wrote_any,
            written_z_min: z_min,
            written_z_max: z_max,
            written_depth_count: write_cnt,
        },
        dirty,
    )
}

