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

//! Pull-model `TriangleSetup`, frustum outcodes, portable `fearless_simd` SOA vertex wave
//! pre-transformation (`pretransform_wave_soa`), and fixed-size `TriangleSetupPool`.

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicU32, Ordering};

use fearless_simd::{Select, Simd, SimdBase, SimdCvtTruncate, SimdFloat, SimdMask};
use vrooom_sched::MagazineIndexPool;

use crate::{
    CullMode, EdgeEquation, Fixed24_8, Fixed28_4, FrontFace, PixelRect, Viewport,
    MAX_CLIP_DISTANCES, MAX_CULL_DISTANCES, MAX_VARYING_SCALARS,
};

#[cold]
#[inline(never)]
fn det_i128_slow(dx1: i64, dy2: i64, dy1: i64, dx2: i64) -> (i8, f64) {
    let d = (dx1 as i128) * (dy2 as i128) - (dy1 as i128) * (dx2 as i128);
    let sign = if d < 0 {
        -1
    } else if d > 0 {
        1
    } else {
        0
    };
    (sign, d as f64)
}

// ============================================================================
// Pull-Model TriangleSetup (Shared Parameter Cache for Fragment Shaders)
// ============================================================================

/// Clip-space vertex emitted by the Vertex Shader stage.
#[derive(Copy, Clone, Debug)]
pub struct ClipVertex {
    pub pos: [f32; 4],
    pub varyings: [f32; MAX_VARYING_SCALARS],
    pub point_size: f32,
    pub clip_dist: [f32; MAX_CLIP_DISTANCES],
    pub cull_dist: [f32; MAX_CULL_DISTANCES],
    pub viewport_index: u32,
    /// `gl_Layer` from the last pre-rasterization stage (`shaderOutputLayer` / GS).
    pub layer: u32,
}

impl Default for ClipVertex {
    fn default() -> Self {
        Self {
            pos: [0.0, 0.0, 0.0, 1.0],
            varyings: [0.0; MAX_VARYING_SCALARS],
            point_size: 1.0,
            clip_dist: [0.0; MAX_CLIP_DISTANCES],
            cull_dist: [0.0; MAX_CULL_DISTANCES],
            viewport_index: 0,
            layer: 0,
        }
    }
}

/// Per-draw rasterizer configuration passed into triangle/line/point setup.
#[derive(Copy, Clone, Debug)]
pub struct RasterOptions {
    pub depth_clamp: bool,
    pub depth_bias_enable: bool,
    pub depth_bias_constant: f32,
    pub depth_bias_slope: f32,
    pub depth_bias_clamp: f32,
    /// Minimum resolvable depth step `r` for the active depth attachment format.
    pub depth_res_r: f32,
    pub prim_id: u32,
    pub layer: u32,
    pub viewport_index: u32,
}

impl Default for RasterOptions {
    fn default() -> Self {
        Self {
            depth_clamp: false,
            depth_bias_enable: false,
            depth_bias_constant: 0.0,
            depth_bias_slope: 0.0,
            depth_bias_clamp: 0.0,
            depth_res_r: 1.0 / 16_777_215.0,
            prim_id: 0,
            layer: 0,
            viewport_index: 0,
        }
    }
}

/// Compute Vulkan §26.9.2 depth bias offset `o` for a triangle with screen-space vertex depths
/// `(z0, z1, z2)` and screen-space depth slopes `(dz_dx, dz_dy)`.
///
/// `opts.depth_res_r == 0.0` signals a floating-point depth format (`D32_SFLOAT`), where
/// `r = 2^(exponent(max(|z0|, |z1|, |z2|)) - 23)` (clamped to `2^-126`).
#[inline]
pub fn compute_depth_bias_offset(
    opts: &RasterOptions,
    z0: f32,
    z1: f32,
    z2: f32,
    dz_dx: f32,
    dz_dy: f32,
) -> f32 {
    let m = dz_dx.abs().max(dz_dy.abs());
    let r = if opts.depth_res_r == 0.0 {
        let zmax = z0.abs().max(z1.abs()).max(z2.abs());
        let exp_bits = (zmax.to_bits() >> 23) & 0xFF;
        if exp_bits == 0 {
            f32::from_bits(1 << 23)
        } else {
            f32::from_bits(exp_bits.saturating_sub(23).max(1) << 23)
        }
    } else {
        opts.depth_res_r
    };
    let mut o = opts.depth_bias_slope * m + opts.depth_bias_constant * r;
    if opts.depth_bias_clamp > 0.0 {
        o = o.min(opts.depth_bias_clamp);
    } else if opts.depth_bias_clamp < 0.0 {
        o = o.max(opts.depth_bias_clamp);
    }
    o
}

/// Read-only triangle setup & pre-differenced attribute block (`P0, P10, P20`)
/// read directly by Cranelift-JIT pull-model Fragment Shaders.
///
/// Field layout is part of the Cranelift FS ABI (`offset_of!`).
#[repr(C, align(64))]
pub struct TriangleSetup {
    // Vertex 0 screen-space anchor (avoids catastrophic cancellation at high coords)
    pub x0: f32,
    pub y0: f32,
    pub z0: f32,
    pub dz10: f32,
    pub dz20: f32,
    // Reciprocal clip W (`q_k = 1 / w_k`)
    pub q0: f32,
    pub q1: f32,
    pub q2: f32,
    // Screen-space linear barycentric gradients relative to (x0, y0)
    pub db1_dx: f32,
    pub db1_dy: f32,
    pub db2_dx: f32,
    pub db2_dy: f32,
    /// Pre-differenced varyings `[P0 = a0, P10 = a1 - a0, P20 = a2 - a0]` per scalar component.
    /// Flat interpolation reads `[c][0]` (`P0`, provoking vertex 0).
    pub varyings: [[f32; 3]; MAX_VARYING_SCALARS],
    pub edges: [EdgeEquation; 3],
    pub bbox: PixelRect,
    pub active_varying_count: u32,
    pub is_front_facing: u32,
    pub prim_id: u32,
    pub layer: u32,
    pub viewport_index: u32,
    pub is_point: u32,
    pub point_min_x: f32,
    pub point_min_y: f32,
    pub point_inv_size: f32,
    pub z_clamp_min: f32,
    pub z_clamp_max: f32,
    pub is_line: u32,
    pub refcount: AtomicU32,
}

impl Default for TriangleSetup {
    fn default() -> Self {
        Self {
            x0: 0.0,
            y0: 0.0,
            z0: 0.0,
            dz10: 0.0,
            dz20: 0.0,
            q0: 1.0,
            q1: 1.0,
            q2: 1.0,
            db1_dx: 0.0,
            db1_dy: 0.0,
            db2_dx: 0.0,
            db2_dy: 0.0,
            varyings: [[0.0; 3]; MAX_VARYING_SCALARS],
            edges: [EdgeEquation::default(); 3],
            bbox: PixelRect::default(),
            active_varying_count: 0,
            is_front_facing: 1,
            prim_id: 0,
            layer: 0,
            viewport_index: 0,
            is_point: 0,
            point_min_x: 0.0,
            point_min_y: 0.0,
            point_inv_size: 1.0,
            z_clamp_min: 0.0,
            z_clamp_max: 1.0,
            is_line: 0,
            refcount: AtomicU32::new(0),
        }
    }
}

/// Compute 7-bit Vulkan frustum clip outcode for a clip-space vertex position.
/// Non-zero `(oc0 & oc1 & oc2)` guarantees the entire triangle lies outside at least one plane.
/// Zero `(oc0 | oc1 | oc2)` guarantees all vertices are strictly inside the frustum with finite `w > 0`.
#[inline(always)]
pub fn clip_outcode(pos: [f32; 4], depth_clamp: bool) -> u8 {
    clip_outcode_opts(pos, depth_clamp, false)
}

/// Frustum clip outcode supporting `VK_EXT_depth_clip_control` (`negative_one_to_one`).
#[inline(always)]
pub fn clip_outcode_opts(pos: [f32; 4], depth_clamp: bool, negative_one_to_one: bool) -> u8 {
    let w = pos[3];
    if !(w >= f32::MIN_POSITIVE)
        || !pos[0].is_finite()
        || !pos[1].is_finite()
        || !pos[2].is_finite()
        || !w.is_finite()
    {
        return 0x40;
    }
    let mut oc = 0u8;
    if pos[0] < -w {
        oc |= 1 << 0;
    }
    if pos[0] > w {
        oc |= 1 << 1;
    }
    if pos[1] < -w {
        oc |= 1 << 2;
    }
    if pos[1] > w {
        oc |= 1 << 3;
    }
    if !depth_clamp {
        let z_min = if negative_one_to_one { -w } else { 0.0 };
        if pos[2] < z_min {
            oc |= 1 << 4;
        }
        if pos[2] > w {
            oc |= 1 << 5;
        }
    }
    oc
}

/// Pre-checked screen-space triangle geometry computed from ONLY clip-space positions,
/// allowing backface culling and empty-bbox rejection BEFORE allocating a `TriangleSetup`
/// slot or touching any vertex varyings.
#[derive(Copy, Clone)]
pub struct PrecheckedTri {
    pub fx0: Fixed28_4,
    pub fy0: Fixed28_4,
    pub fx1: Fixed28_4,
    pub fy1: Fixed28_4,
    pub fx2: Fixed28_4,
    pub fy2: Fixed28_4,
    pub x0: f32,
    pub y0: f32,
    pub z0: f32,
    pub x1: f32,
    pub y1: f32,
    pub z1: f32,
    pub x2: f32,
    pub y2: f32,
    pub z2: f32,
    pub q0: f32,
    pub q1: f32,
    pub q2: f32,
    pub det: f32,
    pub bbox: PixelRect,
    pub is_front: bool,
    pub swapped_12: bool,
}

/// Project clip-space `(x, y)` to fixed-point window coordinates with the centered viewport
/// transform shared by precheck, wave pretransform, and guard-band clip paths.
#[inline(always)]
fn screen_fixed_xy(
    x: f32,
    y: f32,
    q: f32,
    cx: f32,
    cy: f32,
    half_w: f32,
    half_h: f32,
) -> (Fixed28_4, Fixed28_4) {
    let sx = cx + (x * q) * half_w;
    let sy = cy + (y * q) * half_h;
    (Fixed28_4::from_f32(sx), Fixed28_4::from_f32(sy))
}

/// Fast position-only triangle pre-check (culling + winding normalization + clipped bbox).
/// Returns `None` if degenerate, culled, or outside `clip_rect` — zero varying accesses!
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn precheck_triangle(
    p0: [f32; 4],
    p1: [f32; 4],
    p2: [f32; 4],
    viewport: &Viewport,
    clip_rect: PixelRect,
    cull_mode: CullMode,
    front_face: FrontFace,
) -> Option<PrecheckedTri> {
    if !(p0[3] > 0.0
        && p1[3] > 0.0
        && p2[3] > 0.0
        && ((p0[0] + p0[1] + p0[2]) + (p1[0] + p1[1] + p1[2]) + (p2[0] + p2[1] + p2[2]))
            .is_finite())
    {
        return None;
    }
    let q0 = 1.0 / p0[3];
    let q1 = 1.0 / p1[3];
    let q2 = 1.0 / p2[3];
    // Rejects both `w == +inf` (`q == 0.0`) and subnormal `w` (`q == +inf`).
    if !(q0 > 0.0 && q1 > 0.0 && q2 > 0.0 && (q0 + q1 + q2).is_finite()) {
        return None;
    }

    let half_w = 0.5 * viewport.width;
    let half_h = 0.5 * viewport.height;
    let cx = viewport.x + half_w;
    let cy = viewport.y + half_h;

    let (fx0, fy0) = screen_fixed_xy(p0[0], p0[1], q0, cx, cy, half_w, half_h);
    let (fx1, fy1) = screen_fixed_xy(p1[0], p1[1], q1, cx, cy, half_w, half_h);
    let (fx2, fy2) = screen_fixed_xy(p2[0], p2[1], q2, cx, cy, half_w, half_h);

    let (z_bias, z_scale) = viewport.ndc_z_bias_scale();
    let z0 = z_bias + (p0[2] * q0) * z_scale;
    let z1 = z_bias + (p1[2] * q1) * z_scale;
    let z2 = z_bias + (p2[2] * q2) * z_scale;

    precheck_triangle_pretransformed(
        fx0, fy0, z0, q0, fx1, fy1, z1, q1, fx2, fy2, z2, q2, clip_rect, cull_mode, front_face,
    )
}

/// Per-wave pre-transformed vertex screen geometry (1,088 bytes, 64-byte aligned),
/// computed ONCE per VS wave in 8-wide AVX2 so shared vertices in strips/meshes never
/// repeat clip outcodes, `1/w` divisions, viewport transforms, or `Fixed24_8` rounding.
#[repr(C, align(64))]
#[derive(Clone)]
pub struct PretransformedWave {
    pub fx: [Fixed24_8; 64],
    pub fy: [Fixed24_8; 64],
    pub z: [f32; 64],
    pub q: [f32; 64],
    pub oc: [u8; 64],
}

impl Default for PretransformedWave {
    fn default() -> Self {
        Self {
            fx: [Fixed24_8(0); 64],
            fy: [Fixed24_8(0); 64],
            z: [0.0; 64],
            q: [0.0; 64],
            oc: [0; 64],
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn pretransform_wave_soa_simd<S: Simd>(
    simd: S,
    out_pos: &[f32; 256],
    n: usize,
    half_w: f32,
    half_h: f32,
    cx: f32,
    cy: f32,
    z_bias: f32,
    z_scale: f32,
    depth_clamp: bool,
    negative_one_to_one: bool,
    out: &mut PretransformedWave,
) -> usize {
    let w_lanes = S::f32s::LEN;
    let simd_lanes = n & !(w_lanes - 1);
    if simd_lanes == 0 {
        return 0;
    }
    let full_mask = (1u64 << w_lanes) - 1;
    let zero = S::f32s::splat(simd, 0.0);
    let ones = S::f32s::splat(simd, 1.0);
    let inf = S::f32s::splat(simd, f32::INFINITY);
    let v_cx = S::f32s::splat(simd, cx);
    let v_cy = S::f32s::splat(simd, cy);
    let v_hw = S::f32s::splat(simd, half_w);
    let v_hh = S::f32s::splat(simd, half_h);
    let v_zb = S::f32s::splat(simd, z_bias);
    let v_zs = S::f32s::splat(simd, z_scale);
    let v_neg8m = S::f32s::splat(simd, -8_000_000.0);
    let v_pos8m = S::f32s::splat(simd, 8_000_000.0);
    let v_scale = S::f32s::splat(simd, Fixed24_8::SUBPIXEL_SCALE as f32);

    let fx_slice = core::slice::from_raw_parts_mut(out.fx.as_mut_ptr() as *mut i32, 64);
    let fy_slice = core::slice::from_raw_parts_mut(out.fy.as_mut_ptr() as *mut i32, 64);

    let mut i = 0usize;
    while i < simd_lanes {
        let x = S::f32s::from_slice(simd, &out_pos[i..i + w_lanes]);
        let y = S::f32s::from_slice(simd, &out_pos[64 + i..64 + i + w_lanes]);
        let z = S::f32s::from_slice(simd, &out_pos[128 + i..128 + i + w_lanes]);
        let w = S::f32s::from_slice(simd, &out_pos[192 + i..192 + i + w_lanes]);

        let min_pos = S::f32s::splat(simd, f32::MIN_POSITIVE);
        let all_valid = w.simd_ge(min_pos)
            & w.simd_lt(inf)
            & x.abs().simd_lt(inf)
            & y.abs().simd_lt(inf)
            & z.abs().simd_lt(inf);
        let valid_mask = all_valid.to_bitmask() & full_mask;

        let nw = -w;
        let m0 = x.simd_lt(nw).to_bitmask() & full_mask;
        let m1 = x.simd_gt(w).to_bitmask() & full_mask;
        let m2 = y.simd_lt(nw).to_bitmask() & full_mask;
        let m3 = y.simd_gt(w).to_bitmask() & full_mask;
        let (m4, m5) = if !depth_clamp {
            let z_min = if negative_one_to_one { nw } else { zero };
            (
                z.simd_lt(z_min).to_bitmask() & full_mask,
                z.simd_gt(w).to_bitmask() & full_mask,
            )
        } else {
            (0u64, 0u64)
        };

        let out_mask = ((!valid_mask) | m0 | m1 | m2 | m3 | m4 | m5) & full_mask;
        if out_mask == 0 {
            out.oc[i..i + w_lanes].fill(0);
        } else {
            for k in 0..w_lanes {
                out.oc[i + k] = if ((valid_mask >> k) & 1) == 0 {
                    0x40u8
                } else {
                    (((m0 >> k) & 1)
                        | (((m1 >> k) & 1) << 1)
                        | (((m2 >> k) & 1) << 2)
                        | (((m3 >> k) & 1) << 3)
                        | (((m4 >> k) & 1) << 4)
                        | (((m5 >> k) & 1) << 5)) as u8
                };
            }
        }

        if out_mask != full_mask {
            let w_safe = if valid_mask == full_mask {
                w
            } else {
                all_valid.select(w, ones)
            };
            let q = ones / w_safe;
            // Separate mul + add (not FMA) to match `screen_fixed_xy` bit-for-bit.
            let sx = v_cx + (x * q) * v_hw;
            let sy = v_cy + (y * q) * v_hh;
            let sx_c = sx.max_precise(v_neg8m).min_precise(v_pos8m);
            let sy_c = sy.max_precise(v_neg8m).min_precise(v_pos8m);
            let fx = S::i32s::truncate_from((sx_c * v_scale).round_ties_even());
            let fy = S::i32s::truncate_from((sy_c * v_scale).round_ties_even());
            let sz = v_zb + (z * q) * v_zs;

            fx.store_slice(&mut fx_slice[i..i + w_lanes]);
            fy.store_slice(&mut fy_slice[i..i + w_lanes]);
            sz.store_slice(&mut out.z[i..i + w_lanes]);
            q.store_slice(&mut out.q[i..i + w_lanes]);
        }
        i += w_lanes;
    }
    simd_lanes
}

crate::define_simd_dispatch! {
    #[allow(clippy::too_many_arguments)]
    unsafe fn pretransform_wave_soa_fast(
        out_pos: &[f32; 256],
        n: usize,
        half_w: f32,
        half_h: f32,
        cx: f32,
        cy: f32,
        z_bias: f32,
        z_scale: f32,
        depth_clamp: bool,
        negative_one_to_one: bool,
        out: &mut PretransformedWave,
    ) -> usize => pretransform_wave_soa_simd
}

/// Pre-compute 7-bit frustum outcodes and (for in-frustum lanes) `1/w`, `Fixed24_8` `(fx, fy)`,
/// and window-space `z` ONCE per vertex for `lanes` (`<= 64`) vertices from SOA `out_pos`.
#[inline]
pub fn pretransform_wave_soa(
    out_pos: &[f32; 256],
    lanes: usize,
    viewport: &Viewport,
    depth_clamp: bool,
    negative_one_to_one: bool,
    out: &mut PretransformedWave,
) {
    let n = lanes.min(64);
    let half_w = 0.5 * viewport.width;
    let half_h = 0.5 * viewport.height;
    let cx = viewport.x + half_w;
    let cy = viewport.y + half_h;
    let (z_bias, z_scale) = viewport.ndc_z_bias_scale();

    let mut i = unsafe {
        pretransform_wave_soa_fast(
            out_pos,
            n,
            half_w,
            half_h,
            cx,
            cy,
            z_bias,
            z_scale,
            depth_clamp,
            negative_one_to_one,
            out,
        )
    };

    while i < n {
        let p = [
            out_pos[i],
            out_pos[64 + i],
            out_pos[128 + i],
            out_pos[192 + i],
        ];
        let oc = clip_outcode_opts(p, depth_clamp, negative_one_to_one);
        out.oc[i] = oc;
        if oc == 0 {
            let q = 1.0 / p[3];
            let (fx, fy) = screen_fixed_xy(p[0], p[1], q, cx, cy, half_w, half_h);
            out.fx[i] = fx;
            out.fy[i] = fy;
            out.z[i] = z_bias + (p[2] * q) * z_scale;
            out.q[i] = q;
        }
        i += 1;
    }
}

/// Ultra-fast triangle pre-check directly from pre-transformed screen-space vertex fields
/// `(fx, fy, z, q)`. Rejects degenerate, backfaced, and out-of-clip-rect triangles using pure
/// integer arithmetic before touching `z`, `q`, `det`, or varyings.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn precheck_triangle_pretransformed(
    fx0: Fixed24_8,
    fy0: Fixed24_8,
    z0: f32,
    q0: f32,
    mut fx1: Fixed24_8,
    mut fy1: Fixed24_8,
    mut z1: f32,
    mut rq1: f32,
    mut fx2: Fixed24_8,
    mut fy2: Fixed24_8,
    mut z2: f32,
    mut rq2: f32,
    clip_rect: PixelRect,
    cull_mode: CullMode,
    front_face: FrontFace,
) -> Option<PrecheckedTri> {
    if !(q0 > 0.0 && rq1 > 0.0 && rq2 > 0.0 && (q0 + rq1 + rq2).is_finite()) {
        return None;
    }
    let dx1 = (fx1.0 as i64) - (fx0.0 as i64);
    let dy2 = (fy2.0 as i64) - (fy0.0 as i64);
    let dy1 = (fy1.0 as i64) - (fy0.0 as i64);
    let dx2 = (fx2.0 as i64) - (fx0.0 as i64);
    const HALF: i64 = 1i64 << 30;
    let fits_i64 = ((dx1.wrapping_add(HALF) as u64)
        | (dy2.wrapping_add(HALF) as u64)
        | (dy1.wrapping_add(HALF) as u64)
        | (dx2.wrapping_add(HALF) as u64))
        < (1u64 << 31);
    let (det_i64, det_neg, det_pos) = if fits_i64 {
        let d = dx1 * dy2 - dy1 * dx2;
        if d == 0 {
            return None;
        }
        (d, d < 0, d > 0)
    } else {
        let (sign, _) = det_i128_slow(dx1, dy2, dy1, dx2);
        if sign == 0 {
            return None;
        }
        (0, sign < 0, sign > 0)
    };

    let is_front = match front_face {
        FrontFace::CounterClockwise => det_neg,
        FrontFace::Clockwise => det_pos,
    };
    let culled = match cull_mode {
        CullMode::None => false,
        CullMode::Front => is_front,
        CullMode::Back => !is_front,
        CullMode::FrontAndBack => true,
    };
    if culled {
        return None;
    }

    let min_fx = fx0.0.min(fx1.0).min(fx2.0);
    let max_fx = fx0.0.max(fx1.0).max(fx2.0);
    let min_fy = fy0.0.min(fy1.0).min(fy2.0);
    let max_fy = fy0.0.max(fy1.0).max(fy2.0);
    let raw_bbox = PixelRect {
        min_x: min_fx >> Fixed24_8::SUBPIXEL_BITS,
        min_y: min_fy >> Fixed24_8::SUBPIXEL_BITS,
        max_x: max_fx.saturating_add(Fixed24_8::SUBPIXEL_SCALE - 1) >> Fixed24_8::SUBPIXEL_BITS,
        max_y: max_fy.saturating_add(Fixed24_8::SUBPIXEL_SCALE - 1) >> Fixed24_8::SUBPIXEL_BITS,
    };
    let bbox = raw_bbox.intersect(clip_rect);
    if bbox.is_empty() {
        return None;
    }

    let det_f64 = if fits_i64 {
        det_i64 as f64
    } else {
        det_i128_slow(dx1, dy2, dy1, dx2).1
    };
    let mut det = (det_f64
        * (1.0 / ((Fixed24_8::SUBPIXEL_SCALE as f64) * (Fixed24_8::SUBPIXEL_SCALE as f64))))
        as f32;
    if !det.is_finite() || det == 0.0 {
        return None;
    }

    let swapped_12 = det > 0.0;
    if swapped_12 {
        core::mem::swap(&mut fx1, &mut fx2);
        core::mem::swap(&mut fy1, &mut fy2);
        core::mem::swap(&mut z1, &mut z2);
        core::mem::swap(&mut rq1, &mut rq2);
        det = -det;
    }
    let x0 = fx0.to_f32();
    let y0 = fy0.to_f32();
    let x1 = fx1.to_f32();
    let y1 = fy1.to_f32();
    let x2 = fx2.to_f32();
    let y2 = fy2.to_f32();

    Some(PrecheckedTri {
        fx0,
        fy0,
        fx1,
        fy1,
        fx2,
        fy2,
        x0,
        y0,
        z0,
        x1,
        y1,
        z1,
        x2,
        y2,
        z2,
        q0,
        q1: rq1,
        q2: rq2,
        det,
        bbox,
        is_front,
        swapped_12,
    })
}

/// Ultra-fast triangle pre-check reading pre-transformed vertices from `PretransformedWave`.
/// Caller MUST have already verified `(pw.oc[l0] | pw.oc[l1] | pw.oc[l2]) == 0`.
/// Rejects degenerate, backfaced, and out-of-clip-rect triangles using pure integer arithmetic
/// on 6 `i32` loads before touching `z`, `q`, `det`, or varyings.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn precheck_triangle_from_wave(
    pw: &PretransformedWave,
    l0: usize,
    l1: usize,
    l2: usize,
    clip_rect: PixelRect,
    cull_mode: CullMode,
    front_face: FrontFace,
) -> Option<PrecheckedTri> {
    precheck_triangle_pretransformed(
        pw.fx[l0], pw.fy[l0], pw.z[l0], pw.q[l0], pw.fx[l1], pw.fy[l1], pw.z[l1], pw.q[l1],
        pw.fx[l2], pw.fy[l2], pw.z[l2], pw.q[l2], clip_rect, cull_mode, front_face,
    )
}

impl TriangleSetup {
    /// Copy all active fields from `src` into `self`, copying ONLY `varyings[..active_varying_count]`
    /// (typically ~160–280 B instead of the full ~1.8 KiB struct) and leaving `self.refcount` intact.
    #[inline]
    pub fn copy_compact_from(&mut self, src: &TriangleSetup) {
        self.x0 = src.x0;
        self.y0 = src.y0;
        self.z0 = src.z0;
        self.dz10 = src.dz10;
        self.dz20 = src.dz20;
        self.q0 = src.q0;
        self.q1 = src.q1;
        self.q2 = src.q2;
        self.db1_dx = src.db1_dx;
        self.db1_dy = src.db1_dy;
        self.db2_dx = src.db2_dx;
        self.db2_dy = src.db2_dy;
        let n = (src.active_varying_count as usize).min(MAX_VARYING_SCALARS);
        if n > 0 {
            self.varyings[..n].copy_from_slice(&src.varyings[..n]);
        }
        self.edges = src.edges;
        self.bbox = src.bbox;
        self.active_varying_count = src.active_varying_count;
        self.is_front_facing = src.is_front_facing;
        self.prim_id = src.prim_id;
        self.layer = src.layer;
        self.viewport_index = src.viewport_index;
        self.is_point = src.is_point;
        self.point_min_x = src.point_min_x;
        self.point_min_y = src.point_min_y;
        self.point_inv_size = src.point_inv_size;
        self.z_clamp_min = src.z_clamp_min;
        self.z_clamp_max = src.z_clamp_max;
        self.is_line = src.is_line;
    }

    /// Populate this `TriangleSetup` directly from a `PrecheckedTri` and varying slices
    /// (zero intermediate `ClipVertex` construction or copying).
    #[inline]
    pub fn fill_from_prechecked(
        &mut self,
        pre: &PrecheckedTri,
        v0_vars: &[f32],
        v1_vars: &[f32],
        v2_vars: &[f32],
        viewport: &Viewport,
        opts: &RasterOptions,
    ) {
        let inv_det = 1.0 / pre.det;
        let db1_dx = (pre.y2 - pre.y0) * inv_det;
        let db1_dy = -(pre.x2 - pre.x0) * inv_det;
        let db2_dx = -(pre.y1 - pre.y0) * inv_det;
        let db2_dy = (pre.x1 - pre.x0) * inv_det;
        let dz10 = pre.z1 - pre.z0;
        let dz20 = pre.z2 - pre.z0;

        let mut z0_final = pre.z0;
        if opts.depth_bias_enable {
            let dz_dx = db1_dx * dz10 + db2_dx * dz20;
            let dz_dy = db1_dy * dz10 + db2_dy * dz20;
            z0_final += compute_depth_bias_offset(opts, pre.z0, pre.z1, pre.z2, dz_dx, dz_dy);
        }

        self.x0 = pre.x0;
        self.y0 = pre.y0;
        self.z0 = z0_final;
        self.dz10 = dz10;
        self.dz20 = dz20;
        self.q0 = pre.q0;
        self.q1 = pre.q1;
        self.q2 = pre.q2;
        self.db1_dx = db1_dx;
        self.db1_dy = db1_dy;
        self.db2_dx = db2_dx;
        self.db2_dy = db2_dy;

        let (rv1, rv2) = if pre.swapped_12 {
            (v2_vars, v1_vars)
        } else {
            (v1_vars, v2_vars)
        };
        let n = v0_vars.len().min(MAX_VARYING_SCALARS);
        self.active_varying_count = n as u32;
        for c in 0..n {
            let a0 = v0_vars[c];
            self.varyings[c] = [a0, rv1[c] - a0, rv2[c] - a0];
        }

        self.edges = [
            EdgeEquation::from_points(pre.fx0, pre.fy0, pre.fx1, pre.fy1),
            EdgeEquation::from_points(pre.fx1, pre.fy1, pre.fx2, pre.fy2),
            EdgeEquation::from_points(pre.fx2, pre.fy2, pre.fx0, pre.fy0),
        ];
        self.bbox = pre.bbox;
        self.is_front_facing = u32::from(pre.is_front);
        self.prim_id = opts.prim_id;
        self.layer = opts.layer;
        self.viewport_index = opts.viewport_index;
        self.is_point = 0;
        self.is_line = 0;
        self.point_min_x = 0.0;
        self.point_min_y = 0.0;
        self.point_inv_size = 1.0;
        let z_lo = viewport.min_depth.min(viewport.max_depth);
        let z_hi = viewport.min_depth.max(viewport.max_depth);
        if opts.depth_clamp {
            self.z_clamp_min = z_lo;
            self.z_clamp_max = z_hi;
        } else {
            self.z_clamp_min = -f32::INFINITY;
            self.z_clamp_max = f32::INFINITY;
        }
        self.refcount.store(0, Ordering::Relaxed);
    }

    /// Populate this `TriangleSetup` directly from a `PrecheckedTri` and SOA vertex outputs
    /// (`out_attrs[c * 64 + lane]`), eliminating intermediate `v0/v1/v2` copies.
    #[inline]
    pub fn fill_from_prechecked_soa(
        &mut self,
        pre: &PrecheckedTri,
        out_attrs: &[f32],
        l0: usize,
        l1: usize,
        l2: usize,
        active_varyings: usize,
        viewport: &Viewport,
        opts: &RasterOptions,
    ) {
        let inv_det = 1.0 / pre.det;
        let db1_dx = (pre.y2 - pre.y0) * inv_det;
        let db1_dy = -(pre.x2 - pre.x0) * inv_det;
        let db2_dx = -(pre.y1 - pre.y0) * inv_det;
        let db2_dy = (pre.x1 - pre.x0) * inv_det;
        let dz10 = pre.z1 - pre.z0;
        let dz20 = pre.z2 - pre.z0;

        let mut z0_final = pre.z0;
        if opts.depth_bias_enable {
            let dz_dx = db1_dx * dz10 + db2_dx * dz20;
            let dz_dy = db1_dy * dz10 + db2_dy * dz20;
            z0_final += compute_depth_bias_offset(opts, pre.z0, pre.z1, pre.z2, dz_dx, dz_dy);
        }

        self.x0 = pre.x0;
        self.y0 = pre.y0;
        self.z0 = z0_final;
        self.dz10 = dz10;
        self.dz20 = dz20;
        self.q0 = pre.q0;
        self.q1 = pre.q1;
        self.q2 = pre.q2;
        self.db1_dx = db1_dx;
        self.db1_dy = db1_dy;
        self.db2_dx = db2_dx;
        self.db2_dy = db2_dy;

        let (rl1, rl2) = if pre.swapped_12 { (l2, l1) } else { (l1, l2) };
        let n = active_varyings.min(MAX_VARYING_SCALARS);
        self.active_varying_count = n as u32;
        for c in 0..n {
            let base = c * 64;
            let a0 = out_attrs[base + l0];
            self.varyings[c] = [a0, out_attrs[base + rl1] - a0, out_attrs[base + rl2] - a0];
        }

        self.edges = [
            EdgeEquation::from_points(pre.fx0, pre.fy0, pre.fx1, pre.fy1),
            EdgeEquation::from_points(pre.fx1, pre.fy1, pre.fx2, pre.fy2),
            EdgeEquation::from_points(pre.fx2, pre.fy2, pre.fx0, pre.fy0),
        ];
        self.bbox = pre.bbox;
        self.is_front_facing = u32::from(pre.is_front);
        self.prim_id = opts.prim_id;
        self.layer = opts.layer;
        self.viewport_index = opts.viewport_index;
        self.is_point = 0;
        self.is_line = 0;
        self.point_min_x = 0.0;
        self.point_min_y = 0.0;
        self.point_inv_size = 1.0;
        let z_lo = viewport.min_depth.min(viewport.max_depth);
        let z_hi = viewport.min_depth.max(viewport.max_depth);
        if opts.depth_clamp {
            self.z_clamp_min = z_lo;
            self.z_clamp_max = z_hi;
        } else {
            self.z_clamp_min = -f32::INFINITY;
            self.z_clamp_max = f32::INFINITY;
        }
        self.refcount.store(0, Ordering::Relaxed);
    }

    /// Build a `TriangleSetup` from 3 already-clipped vertices in clip space.
    /// Returns `false` if the triangle is culled, degenerate, or outside `clip_rect`.
    pub fn build(
        &mut self,
        v0: &ClipVertex,
        v1: &ClipVertex,
        v2: &ClipVertex,
        viewport: &Viewport,
        scissor: PixelRect,
        cull_mode: CullMode,
        front_face: FrontFace,
        active_varying_count: usize,
    ) -> bool {
        self.build_with_opts(
            v0,
            v1,
            v2,
            viewport,
            scissor,
            cull_mode,
            front_face,
            active_varying_count,
            &RasterOptions::default(),
        )
    }

    /// Build a `TriangleSetup` with full Vulkan rasterizer options (depth bias, depth clamp, prim_id).
    #[allow(clippy::too_many_arguments)]
    pub fn build_with_opts(
        &mut self,
        v0: &ClipVertex,
        v1: &ClipVertex,
        v2: &ClipVertex,
        viewport: &Viewport,
        scissor: PixelRect,
        cull_mode: CullMode,
        front_face: FrontFace,
        active_varying_count: usize,
        opts: &RasterOptions,
    ) -> bool {
        if !(v0.pos[3] > 0.0
            && v1.pos[3] > 0.0
            && v2.pos[3] > 0.0
            && v0.pos[3].is_finite()
            && v1.pos[3].is_finite()
            && v2.pos[3].is_finite()
            && v0.pos[0].is_finite()
            && v0.pos[1].is_finite()
            && v0.pos[2].is_finite()
            && v1.pos[0].is_finite()
            && v1.pos[1].is_finite()
            && v1.pos[2].is_finite()
            && v2.pos[0].is_finite()
            && v2.pos[1].is_finite()
            && v2.pos[2].is_finite())
        {
            return false;
        }
        let q0 = 1.0 / v0.pos[3];
        let q1 = 1.0 / v1.pos[3];
        let q2 = 1.0 / v2.pos[3];
        if !(q0.is_finite() && q1.is_finite() && q2.is_finite()) {
            return false;
        }

        let half_w = 0.5 * viewport.width;
        let half_h = 0.5 * viewport.height;
        let cx = viewport.x + half_w;
        let cy = viewport.y + half_h;
        let (z_bias, z_scale) = viewport.ndc_z_bias_scale();
        let to_screen = |v: &ClipVertex, q: f32| -> (Fixed28_4, Fixed28_4, f32) {
            let (fx, fy) = screen_fixed_xy(v.pos[0], v.pos[1], q, cx, cy, half_w, half_h);
            let sz = z_bias + (v.pos[2] * q) * z_scale;
            (fx, fy, sz)
        };

        let (fx0, fy0, z0) = to_screen(v0, q0);
        let (mut fx1, mut fy1, mut z1) = to_screen(v1, q1);
        let (mut fx2, mut fy2, mut z2) = to_screen(v2, q2);

        let x0 = fx0.to_f32();
        let y0 = fy0.to_f32();
        let mut x1 = fx1.to_f32();
        let mut y1 = fy1.to_f32();
        let mut x2 = fx2.to_f32();
        let mut y2 = fy2.to_f32();

        // Signed 2× area in Vulkan Y-down screen space: < 0 is CCW, > 0 is CW.
        let dx1 = (fx1.0 as i64) - (fx0.0 as i64);
        let dy2 = (fy2.0 as i64) - (fy0.0 as i64);
        let dy1 = (fy1.0 as i64) - (fy0.0 as i64);
        let dx2 = (fx2.0 as i64) - (fx0.0 as i64);
        const HALF: i64 = 1i64 << 30;
        let det_f64 = if ((dx1.wrapping_add(HALF) as u64)
            | (dy2.wrapping_add(HALF) as u64)
            | (dy1.wrapping_add(HALF) as u64)
            | (dx2.wrapping_add(HALF) as u64))
            < (1u64 << 31)
        {
            let d = dx1 * dy2 - dy1 * dx2;
            if d == 0 {
                return false;
            }
            d as f64
        } else {
            let (sign, df) = det_i128_slow(dx1, dy2, dy1, dx2);
            if sign == 0 {
                return false;
            }
            df
        };
        let mut det = (det_f64
            * (1.0 / ((Fixed24_8::SUBPIXEL_SCALE as f64) * (Fixed24_8::SUBPIXEL_SCALE as f64))))
            as f32;
        if !det.is_finite() || det == 0.0 {
            return false;
        }

        let is_front = match front_face {
            FrontFace::CounterClockwise => det < 0.0,
            FrontFace::Clockwise => det > 0.0,
        };
        let culled = match cull_mode {
            CullMode::None => false,
            CullMode::Front => is_front,
            CullMode::Back => !is_front,
            CullMode::FrontAndBack => true,
        };
        if culled {
            return false;
        }

        // Normalize winding to CCW in Y-down (det < 0) by swapping v1 <-> v2 (keeps v0 provoking!).
        let mut rq1 = q1;
        let mut rq2 = q2;
        let (mut rv1, mut rv2) = (v1, v2);
        if det > 0.0 {
            core::mem::swap(&mut fx1, &mut fx2);
            core::mem::swap(&mut fy1, &mut fy2);
            core::mem::swap(&mut x1, &mut x2);
            core::mem::swap(&mut y1, &mut y2);
            core::mem::swap(&mut z1, &mut z2);
            core::mem::swap(&mut rq1, &mut rq2);
            core::mem::swap(&mut rv1, &mut rv2);
            det = -det;
        }

        let clip_rect = viewport.pixel_rect().intersect(scissor);
        let raw_bbox = PixelRect {
            min_x: x0.min(x1).min(x2).floor() as i32,
            min_y: y0.min(y1).min(y2).floor() as i32,
            max_x: x0.max(x1).max(x2).ceil() as i32,
            max_y: y0.max(y1).max(y2).ceil() as i32,
        };
        let bbox = raw_bbox.intersect(clip_rect);
        if bbox.is_empty() {
            return false;
        }

        let inv_det = 1.0 / det;
        let db1_dx = (y2 - y0) * inv_det;
        let db1_dy = -(x2 - x0) * inv_det;
        let db2_dx = -(y1 - y0) * inv_det;
        let db2_dy = (x1 - x0) * inv_det;
        let dz10 = z1 - z0;
        let dz20 = z2 - z0;

        let mut z0_final = z0;
        if opts.depth_bias_enable {
            let dz_dx = db1_dx * dz10 + db2_dx * dz20;
            let dz_dy = db1_dy * dz10 + db2_dy * dz20;
            z0_final += compute_depth_bias_offset(opts, z0, z1, z2, dz_dx, dz_dy);
        }

        self.x0 = x0;
        self.y0 = y0;
        self.z0 = z0_final;
        self.dz10 = dz10;
        self.dz20 = dz20;
        self.q0 = q0;
        self.q1 = rq1;
        self.q2 = rq2;
        self.db1_dx = db1_dx;
        self.db1_dy = db1_dy;
        self.db2_dx = db2_dx;
        self.db2_dy = db2_dy;

        let n = active_varying_count.min(MAX_VARYING_SCALARS);
        self.active_varying_count = n as u32;
        for c in 0..n {
            let a0 = v0.varyings[c];
            self.varyings[c] = [a0, rv1.varyings[c] - a0, rv2.varyings[c] - a0];
        }

        self.edges = [
            EdgeEquation::from_points(fx0, fy0, fx1, fy1),
            EdgeEquation::from_points(fx1, fy1, fx2, fy2),
            EdgeEquation::from_points(fx2, fy2, fx0, fy0),
        ];
        self.bbox = bbox;
        self.is_front_facing = u32::from(is_front);
        self.prim_id = opts.prim_id;
        self.layer = opts.layer;
        self.viewport_index = opts.viewport_index;
        self.is_point = 0;
        self.is_line = 0;
        self.point_min_x = 0.0;
        self.point_min_y = 0.0;
        self.point_inv_size = 1.0;
        let z_lo = viewport.min_depth.min(viewport.max_depth);
        let z_hi = viewport.min_depth.max(viewport.max_depth);
        if opts.depth_clamp {
            self.z_clamp_min = z_lo;
            self.z_clamp_max = z_hi;
        } else {
            self.z_clamp_min = -f32::INFINITY;
            self.z_clamp_max = f32::INFINITY;
        }
        self.refcount.store(0, Ordering::Relaxed);
        true
    }

    /// Build a screen-space triangle directly from pre-projected `(sx, sy, sz, q, varyings)` vertices
    /// (used for `POINT_LIST` sprite quads and `LINE_LIST`/`LINE_STRIP` thick-line quads).
    #[allow(clippy::too_many_arguments)]
    pub fn build_screen_triangle(
        &mut self,
        p0: [f32; 4],
        p1: [f32; 4],
        p2: [f32; 4],
        v0: &[f32; MAX_VARYING_SCALARS],
        v1: &[f32; MAX_VARYING_SCALARS],
        v2: &[f32; MAX_VARYING_SCALARS],
        viewport: &Viewport,
        scissor: PixelRect,
        active_varying_count: usize,
        opts: &RasterOptions,
        is_point: bool,
        is_front_facing: bool,
        point_min_x: f32,
        point_min_y: f32,
        point_inv_size: f32,
    ) -> bool {
        let (fx0, fy0) = (Fixed28_4::from_f32(p0[0]), Fixed28_4::from_f32(p0[1]));
        let (mut fx1, mut fy1) = (Fixed28_4::from_f32(p1[0]), Fixed28_4::from_f32(p1[1]));
        let (mut fx2, mut fy2) = (Fixed28_4::from_f32(p2[0]), Fixed28_4::from_f32(p2[1]));
        let (x0, y0, z0, q0) = (fx0.to_f32(), fy0.to_f32(), p0[2], p0[3]);
        let (mut x1, mut y1, mut z1, mut q1) = (fx1.to_f32(), fy1.to_f32(), p1[2], p1[3]);
        let (mut x2, mut y2, mut z2, mut q2) = (fx2.to_f32(), fy2.to_f32(), p2[2], p2[3]);

        let dx1 = (fx1.0 as i64) - (fx0.0 as i64);
        let dy2 = (fy2.0 as i64) - (fy0.0 as i64);
        let dy1 = (fy1.0 as i64) - (fy0.0 as i64);
        let dx2 = (fx2.0 as i64) - (fx0.0 as i64);
        const HALF: i64 = 1i64 << 30;
        let det_f64 = if ((dx1.wrapping_add(HALF) as u64)
            | (dy2.wrapping_add(HALF) as u64)
            | (dy1.wrapping_add(HALF) as u64)
            | (dx2.wrapping_add(HALF) as u64))
            < (1u64 << 31)
        {
            let d = dx1 * dy2 - dy1 * dx2;
            if d == 0 {
                return false;
            }
            d as f64
        } else {
            let (sign, df) = det_i128_slow(dx1, dy2, dy1, dx2);
            if sign == 0 {
                return false;
            }
            df
        };
        let mut det = (det_f64
            * (1.0 / ((Fixed24_8::SUBPIXEL_SCALE as f64) * (Fixed24_8::SUBPIXEL_SCALE as f64))))
            as f32;
        if !det.is_finite() || det == 0.0 {
            return false;
        }
        let (mut rv1, mut rv2) = (v1, v2);
        if det > 0.0 {
            core::mem::swap(&mut fx1, &mut fx2);
            core::mem::swap(&mut fy1, &mut fy2);
            core::mem::swap(&mut x1, &mut x2);
            core::mem::swap(&mut y1, &mut y2);
            core::mem::swap(&mut z1, &mut z2);
            core::mem::swap(&mut q1, &mut q2);
            core::mem::swap(&mut rv1, &mut rv2);
            det = -det;
        }

        let clip_rect = viewport.pixel_rect().intersect(scissor);
        let raw_bbox = PixelRect {
            min_x: x0.min(x1).min(x2).floor() as i32,
            min_y: y0.min(y1).min(y2).floor() as i32,
            max_x: x0.max(x1).max(x2).ceil() as i32,
            max_y: y0.max(y1).max(y2).ceil() as i32,
        };
        let bbox = raw_bbox.intersect(clip_rect);
        if bbox.is_empty() {
            return false;
        }

        let inv_det = 1.0 / det;
        let db1_dx = (y2 - y0) * inv_det;
        let db1_dy = -(x2 - x0) * inv_det;
        let db2_dx = -(y1 - y0) * inv_det;
        let db2_dy = (x1 - x0) * inv_det;
        let dz10 = z1 - z0;
        let dz20 = z2 - z0;

        self.x0 = x0;
        self.y0 = y0;
        self.z0 = z0;
        self.dz10 = dz10;
        self.dz20 = dz20;
        self.q0 = q0;
        self.q1 = q1;
        self.q2 = q2;
        self.db1_dx = db1_dx;
        self.db1_dy = db1_dy;
        self.db2_dx = db2_dx;
        self.db2_dy = db2_dy;

        let n = active_varying_count.min(MAX_VARYING_SCALARS);
        self.active_varying_count = n as u32;
        for c in 0..n {
            let a0 = v0[c];
            self.varyings[c] = [a0, rv1[c] - a0, rv2[c] - a0];
        }

        self.edges = [
            EdgeEquation::from_points(fx0, fy0, fx1, fy1),
            EdgeEquation::from_points(fx1, fy1, fx2, fy2),
            EdgeEquation::from_points(fx2, fy2, fx0, fy0),
        ];
        self.bbox = bbox;
        self.is_front_facing = u32::from(is_front_facing);
        self.prim_id = opts.prim_id;
        self.layer = opts.layer;
        self.viewport_index = opts.viewport_index;
        self.is_point = u32::from(is_point);
        self.is_line = u32::from(!is_point);
        self.point_min_x = point_min_x;
        self.point_min_y = point_min_y;
        self.point_inv_size = point_inv_size;
        let z_lo = viewport.min_depth.min(viewport.max_depth);
        let z_hi = viewport.min_depth.max(viewport.max_depth);
        if opts.depth_clamp {
            self.z_clamp_min = z_lo;
            self.z_clamp_max = z_hi;
        } else {
            self.z_clamp_min = -f32::INFINITY;
            self.z_clamp_max = f32::INFINITY;
        }
        self.refcount.store(0, Ordering::Relaxed);
        true
    }

    /// Linear depth gradients `(dz/dx, dz/dy)` across screen pixels (used for per-sample Z offsets).
    #[inline(always)]
    pub fn depth_gradients(&self) -> (f32, f32) {
        (
            self.db1_dx * self.dz10 + self.db2_dx * self.dz20,
            self.db1_dy * self.dz10 + self.db2_dy * self.dz20,
        )
    }

    /// Compute tile-local linear screen-space depth plane `(z_org, dz_dx, dz_dy)` at
    /// `(tile_px_x, tile_px_y)` in `f64` -> `f32`. Shared as the single source of truth across
    /// Early-Z, Early-DS, JIT FS depth interpolation, and scalar fallbacks so multi-pass
    /// `VK_COMPARE_OP_EQUAL` is bit-exact invariant across all paths.
    #[inline(always)]
    pub fn tile_z_plane(&self, tile_px_x: i32, tile_px_y: i32) -> (f32, f32, f32) {
        let dx0 = tile_px_x as f64 - self.x0 as f64;
        let dy0 = tile_px_y as f64 - self.y0 as f64;
        let db1_dx = self.db1_dx as f64;
        let db1_dy = self.db1_dy as f64;
        let db2_dx = self.db2_dx as f64;
        let db2_dy = self.db2_dy as f64;
        let dz10 = self.dz10 as f64;
        let dz20 = self.dz20 as f64;
        let dz_dx = (db1_dx * dz10 + db2_dx * dz20) as f32;
        let dz_dy = (db1_dy * dz10 + db2_dy * dz20) as f32;
        let b1_0 = dx0 * db1_dx + dy0 * db1_dy;
        let b2_0 = dx0 * db2_dx + dy0 * db2_dy;
        let z_org = (self.z0 as f64 + b1_0 * dz10 + b2_0 * dz20) as f32;
        (z_org, dz_dx, dz_dy)
    }

    /// Evaluate tile-local linear depth at tile-relative `(cx, cy)` (`0.5..=7.5` for pixel
    /// centers) using the exact 2-FMA order shared with SIMD Early-Z/Early-DS and JIT FS.
    #[inline(always)]
    pub fn eval_tile_depth_unclamped(z_org: f32, dz_dx: f32, dz_dy: f32, cx: f32, cy: f32) -> f32 {
        cy.mul_add(dz_dy, cx.mul_add(dz_dx, z_org))
    }

    /// Evaluate linear interpolated screen-space depth at arbitrary `(px, py)` WITHOUT clamping.
    #[inline]
    pub fn eval_depth_unclamped(&self, px: f32, py: f32) -> f32 {
        if (-8_388_608.0..=8_388_608.0).contains(&px) && (-8_388_608.0..=8_388_608.0).contains(&py)
        {
            let tile_px_x = (px.floor() as i32) & !7;
            let tile_px_y = (py.floor() as i32) & !7;
            let (z_org, dz_dx, dz_dy) = self.tile_z_plane(tile_px_x, tile_px_y);
            let cx = px - tile_px_x as f32;
            let cy = py - tile_px_y as f32;
            return Self::eval_tile_depth_unclamped(z_org, dz_dx, dz_dy, cx, cy);
        }
        let dx = px as f64 - self.x0 as f64;
        let dy = py as f64 - self.y0 as f64;
        let b1 = dx * self.db1_dx as f64 + dy * self.db1_dy as f64;
        let b2 = dx * self.db2_dx as f64 + dy * self.db2_dy as f64;
        (self.z0 as f64 + b1 * self.dz10 as f64 + b2 * self.dz20 as f64) as f32
    }

    /// Evaluate linear interpolated screen-space depth at arbitrary `(px, py)`.
    #[inline]
    pub fn eval_depth_at(&self, px: f32, py: f32) -> f32 {
        self.eval_depth_unclamped(px, py)
            .clamp(self.z_clamp_min, self.z_clamp_max)
    }

    /// Conservative `(z_min, z_max)` depth range of this linear triangle plane across pixel centers
    /// of `[min_x, max_x) × [min_y, max_y)` with ULP + format quantization margin (`depth_res_r`)
    /// for Hi-Z safety across D32F, D24, and D16 depth buffers.
    #[inline]
    pub fn box_depth_bounds(
        &self,
        min_x: i32,
        min_y: i32,
        max_x: i32,
        max_y: i32,
        depth_res_r: f32,
    ) -> (f32, f32) {
        let x0 = min_x as f32 + 0.5;
        let y0 = min_y as f32 + 0.5;
        let x1 = (max_x - 1).max(min_x) as f32 + 0.5;
        let y1 = (max_y - 1).max(min_y) as f32 + 0.5;
        let z00 = self.eval_depth_at(x0, y0);
        let z10 = self.eval_depth_at(x1, y0);
        let z01 = self.eval_depth_at(x0, y1);
        let z11 = self.eval_depth_at(x1, y1);
        if !z00.is_finite() || !z10.is_finite() || !z01.is_finite() || !z11.is_finite() {
            return (f32::NEG_INFINITY, f32::INFINITY);
        }
        let z_min = z00.min(z10).min(z01).min(z11);
        let z_max = z00.max(z10).max(z01).max(z11);
        // Widen by at least 1.5 format LSBs (matching per-tile Hi-Z) plus FMA rounding margin.
        let base_margin = 1.5 * depth_res_r.max(1.0 / 16_777_215.0);
        let margin = base_margin + z_min.abs().max(z_max.abs()) * 1e-6;
        (z_min - margin, z_max + margin)
    }

    /// Conservative `(z_min, z_max)` depth range spanning `[min_x, max_x] × [min_y, max_y]`
    /// (covering all subpixel sample positions in `[0, 1]` inside every pixel in the box).
    #[inline]
    pub fn box_depth_bounds_msaa(
        &self,
        min_x: i32,
        min_y: i32,
        max_x: i32,
        max_y: i32,
        depth_res_r: f32,
    ) -> (f32, f32) {
        let x0 = min_x as f32;
        let y0 = min_y as f32;
        let x1 = max_x.max(min_x) as f32;
        let y1 = max_y.max(min_y) as f32;
        let z00 = self.eval_depth_at(x0, y0);
        let z10 = self.eval_depth_at(x1, y0);
        let z01 = self.eval_depth_at(x0, y1);
        let z11 = self.eval_depth_at(x1, y1);
        if !z00.is_finite() || !z10.is_finite() || !z01.is_finite() || !z11.is_finite() {
            return (f32::NEG_INFINITY, f32::INFINITY);
        }
        let z_min = z00.min(z10).min(z01).min(z11);
        let z_max = z00.max(z10).max(z01).max(z11);
        let base_margin = 1.5 * depth_res_r.max(1.0 / 16_777_215.0);
        let margin = base_margin + z_min.abs().max(z_max.abs()) * 1e-6;
        (z_min - margin, z_max + margin)
    }
}

/// Use a byte-aligned zeroed allocation so the system allocator can use
/// calloc. An over-aligned zeroed allocation can instead require an eager
/// memset of the entire pool, even for a single triangle.
struct TriangleSlots<const CAP: usize> {
    backing: Box<[UnsafeCell<core::mem::MaybeUninit<u8>>]>,
    base_offset: usize,
}

impl<const CAP: usize> TriangleSlots<CAP> {
    fn new() -> Self {
        const {
            assert!(!core::mem::needs_drop::<TriangleSetup>());
        }
        let align = align_of::<TriangleSetup>();
        let total = size_of::<[TriangleSetup; CAP]>();
        let bytes = total
            .checked_add(align - 1)
            .expect("triangle slot byte size overflow");
        // SAFETY: all byte patterns are valid for MaybeUninit<u8>.
        let backing: Box<[UnsafeCell<core::mem::MaybeUninit<u8>>]> =
            unsafe { Box::new_zeroed_slice(bytes).assume_init() };
        let base_offset = backing.as_ptr().cast::<u8>().align_offset(align);
        assert!(
            base_offset < align && base_offset + total <= backing.len(),
            "triangle slot alignment overflow"
        );
        Self {
            backing,
            base_offset,
        }
    }
}

impl<const CAP: usize> core::ops::Index<usize> for TriangleSlots<CAP> {
    type Output = UnsafeCell<TriangleSetup>;

    #[inline]
    fn index(&self, i: usize) -> &Self::Output {
        assert!(i < CAP, "triangle slot index out of bounds");
        // SAFETY: `base_offset` aligns the pointer to `align_of::<TriangleSetup>()`,
        // `base_offset + size_of::<[TriangleSetup; CAP]>() <= self.backing.len()`,
        // and `i < CAP`. TriangleSetup contains only numbers and an AtomicU32, all
        // valid when zero. The aligned region is accessed exclusively as these cells
        // for its whole lifetime.
        unsafe {
            &*self
                .backing
                .as_ptr()
                .add(self.base_offset)
                .cast::<Self::Output>()
                .add(i)
        }
    }
}

/// Producers must populate all active fields before publishing a slot,
/// just as for a recycled triangle.
pub struct TriangleSetupPool<const CAP: usize> {
    slots: TriangleSlots<CAP>,
    free: MagazineIndexPool<CAP>,
}

unsafe impl<const CAP: usize> Send for TriangleSetupPool<CAP> {}
unsafe impl<const CAP: usize> Sync for TriangleSetupPool<CAP> {}

impl<const CAP: usize> TriangleSetupPool<CAP> {
    pub fn new_boxed() -> Self {
        Self {
            slots: TriangleSlots::new(),
            free: MagazineIndexPool::new_boxed(),
        }
    }

    #[inline]
    pub fn alloc(&self) -> Option<u32> {
        self.free.alloc_central()
    }

    #[inline]
    pub fn alloc_local(&self, worker_id: usize) -> Option<u32> {
        self.free.alloc_local(worker_id)
    }

    #[inline]
    pub fn free(&self, idx: u32) {
        self.free.free_central(idx);
    }

    #[inline]
    pub fn free_local(&self, worker_id: usize, idx: u32) {
        self.free.free_local(worker_id, idx);
    }

    #[inline]
    pub fn flush_local(&self, worker_id: usize) {
        self.free.flush_local(worker_id);
    }

    #[inline]
    pub fn free_count(&self) -> usize {
        self.free.approx_free()
    }

    /// Decrement a triangle's refcount; recycles the slot automatically when it reaches 0.
    #[inline]
    pub fn release_ref(&self, idx: u32) {
        let tri = unsafe { &*self.slots[idx as usize].get() };
        if tri.refcount.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.free(idx);
        }
    }

    /// Decrement a triangle's refcount and recycle via `worker_id`'s 64-entry local free magazine.
    #[inline]
    pub fn release_ref_local(&self, worker_id: usize, idx: u32) {
        let tri = unsafe { &*self.slots[idx as usize].get() };
        if tri.refcount.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.free_local(worker_id, idx);
        }
    }

    /// Decrement a triangle's refcount by `count` (e.g. skipped super-tiles) and recycle locally if 0.
    #[inline]
    pub fn release_refs_local(&self, worker_id: usize, idx: u32, count: u32) {
        if count == 0 {
            return;
        }
        let tri = unsafe { &*self.slots[idx as usize].get() };
        if tri.refcount.fetch_sub(count, Ordering::AcqRel) == count {
            self.free_local(worker_id, idx);
        }
    }

    /// Returns a mutable reference to slot `idx` backed by `UnsafeCell`.
    ///
    /// # Safety
    /// Caller must hold exclusive ownership of slot `idx` (no concurrent reads or writes).
    #[allow(clippy::mut_from_ref)]
    #[inline]
    pub unsafe fn get_mut(&self, idx: u32) -> &mut TriangleSetup {
        &mut *self.slots[idx as usize].get()
    }

    /// Returns a shared reference to slot `idx` backed by `UnsafeCell`.
    ///
    /// # Safety
    /// Caller must ensure slot `idx` is initialized and not concurrently mutated.
    #[inline]
    pub unsafe fn get(&self, idx: u32) -> &TriangleSetup {
        &*self.slots[idx as usize].get()
    }
}
