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

//! Zero-allocation Sutherland–Hodgman clip-space triangle clipper (6 frustum planes +
//! up to 8 user `ClipDistance` planes) and Vulkan point/line quad expanders.

use crate::{
    clip_outcode_opts, compute_depth_bias_offset, ClipVertex, FrontFace, RasterOptions, Viewport,
    CLIP_DIST_VARYING_BASE, CULL_DIST_VARYING_BASE, MAX_CLIP_DISTANCES, MAX_CULL_DISTANCES,
    MAX_VARYING_SCALARS,
};

/// Maximum vertices produced when clipping a triangle against 6 frustum planes + 8 user
/// `ClipDistance` planes (`3 + 14 = 17`; padded to `18`).
pub const MAX_CLIP_POLY_VERTS: usize = 18;

/// 6 Vulkan clip planes (`-w <= x <= w`, `-w <= y <= w`, `0 <= z <= w`).
pub fn clip_triangle_vulkan(
    v0: &ClipVertex,
    v1: &ClipVertex,
    v2: &ClipVertex,
    active_varyings: usize,
    out_poly: &mut [ClipVertex; 12],
) -> usize {
    let mut poly = [ClipVertex::default(); MAX_CLIP_POLY_VERTS];
    let n = clip_triangle_vulkan_with_interp(
        v0,
        v1,
        v2,
        active_varyings,
        false,
        false,
        0,
        0,
        0,
        0,
        &mut poly,
    );
    let m = n.min(12);
    out_poly[..m].copy_from_slice(&poly[..m]);
    m
}

/// Full Vulkan clip-space triangle clipper supporting `depth_clamp`, `ClipDistance[0..clip_count]`,
/// and `CullDistance[0..cull_count]`.
#[allow(clippy::too_many_arguments)]
pub fn clip_triangle_vulkan_opts(
    v0: &ClipVertex,
    v1: &ClipVertex,
    v2: &ClipVertex,
    active_varyings: usize,
    depth_clamp: bool,
    clip_dist_count: usize,
    cull_dist_count: usize,
    out_poly: &mut [ClipVertex],
) -> usize {
    clip_triangle_vulkan_with_interp(
        v0,
        v1,
        v2,
        active_varyings,
        depth_clamp,
        false,
        clip_dist_count,
        cull_dist_count,
        0,
        0,
        out_poly,
    )
}

/// Full Vulkan clip-space triangle clipper also supporting `VK_EXT_depth_clip_control`
/// (`negative_one_to_one`: near plane `z >= -w` instead of `z >= 0`).
#[allow(clippy::too_many_arguments)]
pub fn clip_triangle_vulkan_full(
    v0: &ClipVertex,
    v1: &ClipVertex,
    v2: &ClipVertex,
    active_varyings: usize,
    depth_clamp: bool,
    negative_one_to_one: bool,
    clip_dist_count: usize,
    cull_dist_count: usize,
    out_poly: &mut [ClipVertex],
) -> usize {
    clip_triangle_vulkan_with_interp(
        v0,
        v1,
        v2,
        active_varyings,
        depth_clamp,
        negative_one_to_one,
        clip_dist_count,
        cull_dist_count,
        0,
        0,
        out_poly,
    )
}

#[inline(always)]
fn sync_clip_cull_varyings(
    v: &mut ClipVertex,
    active_varyings: usize,
    n_clip: usize,
    n_cull: usize,
) {
    if active_varyings > CLIP_DIST_VARYING_BASE {
        for k in 0..n_clip {
            let s = CLIP_DIST_VARYING_BASE + k;
            if s < active_varyings {
                v.varyings[s] = v.clip_dist[k];
            }
        }
        if active_varyings > CULL_DIST_VARYING_BASE {
            for k in 0..n_cull {
                let s = CULL_DIST_VARYING_BASE + k;
                if s < active_varyings {
                    v.varyings[s] = v.cull_dist[k];
                }
            }
        }
    }
}

/// Guard-band triangle clipper: passes triangles strictly inside Z/W clip planes and user
/// clip/cull distances through unsplit whenever all 3 vertices lie within an 8× XY guard band
/// (`|x| <= 8*w`, `|y| <= 8*w`). Because the rasterizer always intersects `clip_rect` with
/// `viewport.pixel_rect()`, skipping XY frustum splitting avoids synthetic internal diagonal edges
/// on oversized/fullscreen triangles (preserving exact MSAA single-coverage feedback loops).
#[allow(clippy::too_many_arguments)]
pub fn clip_triangle_vulkan_guard_band(
    v0: &ClipVertex,
    v1: &ClipVertex,
    v2: &ClipVertex,
    active_varyings: usize,
    depth_clamp: bool,
    negative_one_to_one: bool,
    clip_dist_count: usize,
    cull_dist_count: usize,
    flat_mask: u128,
    nopersp_mask: u128,
    out_poly: &mut [ClipVertex],
) -> usize {
    if out_poly.len() < 3 {
        return 0;
    }
    let n_cull = cull_dist_count.min(MAX_CULL_DISTANCES);
    for k in 0..n_cull {
        if v0.cull_dist[k] < 0.0 && v1.cull_dist[k] < 0.0 && v2.cull_dist[k] < 0.0 {
            return 0;
        }
    }
    let oc0 = clip_outcode_opts(v0.pos, depth_clamp, negative_one_to_one);
    let oc1 = clip_outcode_opts(v1.pos, depth_clamp, negative_one_to_one);
    let oc2 = clip_outcode_opts(v2.pos, depth_clamp, negative_one_to_one);
    if (oc0 & oc1 & oc2) != 0 {
        return 0;
    }
    let oc_or = oc0 | oc1 | oc2;
    if (oc_or & !0x0F) == 0 {
        let in_gb = |v: &ClipVertex| -> bool {
            let lim = 8.0 * v.pos[3];
            v.pos[0].abs() <= lim && v.pos[1].abs() <= lim
        };
        if in_gb(v0) && in_gb(v1) && in_gb(v2) {
            let n_clip = clip_dist_count.min(MAX_CLIP_DISTANCES);
            let mut all_clip_in = true;
            for k in 0..n_clip {
                if !(v0.clip_dist[k] >= 0.0 && v1.clip_dist[k] >= 0.0 && v2.clip_dist[k] >= 0.0) {
                    all_clip_in = false;
                    break;
                }
            }
            if all_clip_in {
                out_poly[0] = *v0;
                out_poly[1] = *v1;
                out_poly[2] = *v2;
                if active_varyings > CLIP_DIST_VARYING_BASE {
                    for v in &mut out_poly[..3] {
                        sync_clip_cull_varyings(v, active_varyings, n_clip, n_cull);
                    }
                }
                return 3;
            }
        }
    }
    clip_triangle_vulkan_with_interp(
        v0,
        v1,
        v2,
        active_varyings,
        depth_clamp,
        negative_one_to_one,
        clip_dist_count,
        cull_dist_count,
        flat_mask,
        nopersp_mask,
        out_poly,
    )
}

/// Full Vulkan clip-space triangle clipper preserving `flat` provoking-vertex bit patterns
/// (`flat_mask`) and screen-space `noperspective` interpolation (`nopersp_mask`).
#[allow(clippy::too_many_arguments)]
pub fn clip_triangle_vulkan_with_interp(
    v0: &ClipVertex,
    v1: &ClipVertex,
    v2: &ClipVertex,
    active_varyings: usize,
    depth_clamp: bool,
    negative_one_to_one: bool,
    clip_dist_count: usize,
    cull_dist_count: usize,
    flat_mask: u128,
    nopersp_mask: u128,
    out_poly: &mut [ClipVertex],
) -> usize {
    clip_triangle_vulkan_planes(
        v0,
        v1,
        v2,
        active_varyings,
        depth_clamp,
        negative_one_to_one,
        clip_dist_count,
        cull_dist_count,
        flat_mask,
        nopersp_mask,
        true,
        out_poly,
    )
}

#[allow(clippy::too_many_arguments)]
fn clip_triangle_vulkan_planes(
    v0: &ClipVertex,
    v1: &ClipVertex,
    v2: &ClipVertex,
    active_varyings: usize,
    depth_clamp: bool,
    negative_one_to_one: bool,
    clip_dist_count: usize,
    cull_dist_count: usize,
    flat_mask: u128,
    nopersp_mask: u128,
    clip_xy: bool,
    out_poly: &mut [ClipVertex],
) -> usize {
    if out_poly.len() < 3 {
        return 0;
    }
    let n_cull = cull_dist_count.min(MAX_CULL_DISTANCES);
    for k in 0..n_cull {
        if v0.cull_dist[k] < 0.0 && v1.cull_dist[k] < 0.0 && v2.cull_dist[k] < 0.0 {
            return 0;
        }
    }

    let oc0 = clip_outcode_opts(v0.pos, depth_clamp, negative_one_to_one);
    let oc1 = clip_outcode_opts(v1.pos, depth_clamp, negative_one_to_one);
    let oc2 = clip_outcode_opts(v2.pos, depth_clamp, negative_one_to_one);
    // Reject non-finite / behind-eye triangles or triangles trivially outside any single frustum plane.
    if (oc0 & oc1 & oc2) != 0 {
        return 0;
    }
    if ((oc0 | oc1 | oc2) & 0x40) != 0 {
        let finite_pos = |v: &ClipVertex| -> bool {
            v.pos[0].is_finite()
                && v.pos[1].is_finite()
                && v.pos[2].is_finite()
                && v.pos[3].is_finite()
        };
        if !finite_pos(v0) || !finite_pos(v1) || !finite_pos(v2) {
            return 0;
        }
    }

    let n_clip = clip_dist_count.min(MAX_CLIP_DISTANCES);
    // Fast path: 99% of surviving triangles need no active clip planes.
    let active_oc_mask = if clip_xy { !0u8 } else { !0x0Fu8 };
    if ((oc0 | oc1 | oc2) & active_oc_mask) == 0 {
        let mut all_clip_in = true;
        for k in 0..n_clip {
            if !(v0.clip_dist[k] >= 0.0 && v1.clip_dist[k] >= 0.0 && v2.clip_dist[k] >= 0.0) {
                all_clip_in = false;
                break;
            }
        }
        if all_clip_in {
            out_poly[0] = *v0;
            out_poly[1] = *v1;
            out_poly[2] = *v2;
            if active_varyings > CLIP_DIST_VARYING_BASE {
                for v in &mut out_poly[..3] {
                    sync_clip_cull_varyings(v, active_varyings, n_clip, n_cull);
                }
            }
            return 3;
        }
    }
    for k in 0..n_clip {
        if v0.clip_dist[k] < 0.0 && v1.clip_dist[k] < 0.0 && v2.clip_dist[k] < 0.0 {
            return 0;
        }
    }

    let n_var = active_varyings.min(MAX_VARYING_SCALARS);
    let mut buf_a = [ClipVertex::default(); MAX_CLIP_POLY_VERTS];
    let mut buf_b = [ClipVertex::default(); MAX_CLIP_POLY_VERTS];

    #[inline(always)]
    fn copy_compact(dst: &mut ClipVertex, src: &ClipVertex, n_var: usize, n_clip: usize) {
        dst.pos = src.pos;
        dst.point_size = src.point_size;
        dst.viewport_index = src.viewport_index;
        dst.layer = src.layer;
        dst.varyings[..n_var].copy_from_slice(&src.varyings[..n_var]);
        if n_clip > 0 {
            dst.clip_dist[..n_clip].copy_from_slice(&src.clip_dist[..n_clip]);
        }
    }

    copy_compact(&mut buf_a[0], v0, n_var, n_clip);
    copy_compact(&mut buf_a[1], v1, n_var, n_clip);
    copy_compact(&mut buf_a[2], v2, n_var, n_clip);
    if n_var > CLIP_DIST_VARYING_BASE {
        for (dst, src) in buf_a[..3].iter_mut().zip([v0, v1, v2]) {
            dst.cull_dist[..n_cull].copy_from_slice(&src.cull_dist[..n_cull]);
            sync_clip_cull_varyings(dst, n_var, n_clip, n_cull);
        }
    }
    let mut count = 3usize;

    // When `clip_xy`: 0..4 = XY frustum, 4..base = Z frustum (or w>=1e-6 when depth_clamp), base.. = user clip.
    // When `!clip_xy` (outline LINE/POINT modes): skip XY frustum so viewport borders never synthesize
    // fake edges or points; clip only `w >= 1e-6`, Z frustum (when `!depth_clamp`), and user clip planes.
    let base_planes = if clip_xy {
        if depth_clamp {
            5usize
        } else {
            6usize
        }
    } else if depth_clamp {
        1usize
    } else {
        3usize
    };
    let total_planes = base_planes + n_clip;

    let plane_dist = |v: &ClipVertex, plane: usize| -> f32 {
        if clip_xy {
            match plane {
                0 => v.pos[0] + v.pos[3],                        // x >= -w
                1 => v.pos[3] - v.pos[0],                        // x <=  w
                2 => v.pos[1] + v.pos[3],                        // y >= -w
                3 => v.pos[3] - v.pos[1],                        // y <=  w
                4 if depth_clamp => v.pos[3] - 1e-6,             // w > 0 when depth clamping
                4 if negative_one_to_one => v.pos[2] + v.pos[3], // z >= -w
                4 => v.pos[2],                                   // z >=  0
                5 if !depth_clamp => v.pos[3] - v.pos[2],        // z <=  w
                p => v.clip_dist[p - base_planes],
            }
        } else {
            match plane {
                0 => v.pos[3] - 1e-6, // w > 0
                1 if !depth_clamp && negative_one_to_one => v.pos[2] + v.pos[3],
                1 if !depth_clamp => v.pos[2],            // z >= 0
                2 if !depth_clamp => v.pos[3] - v.pos[2], // z <= w
                p => v.clip_dist[p - base_planes],
            }
        }
    };

    for plane in 0..total_planes {
        if count < 3 {
            return 0;
        }
        let mut out_n = 0usize;
        for i in 0..count {
            let cur = &buf_a[i];
            let nxt = &buf_a[(i + 1) % count];
            let dc = plane_dist(cur, plane);
            let dn = plane_dist(nxt, plane);
            let cur_in = dc >= 0.0;
            let nxt_in = dn >= 0.0;

            if cur_in && out_n < MAX_CLIP_POLY_VERTS {
                copy_compact(&mut buf_b[out_n], cur, n_var, n_clip);
                out_n += 1;
            }
            if cur_in != nxt_in && out_n < MAX_CLIP_POLY_VERTS {
                let denom = dc - dn;
                let t = if denom != 0.0 {
                    (dc / denom).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                let dst = &mut buf_b[out_n];
                for k in 0..4 {
                    dst.pos[k] = cur.pos[k] + t * (nxt.pos[k] - cur.pos[k]);
                }
                if flat_mask == 0 && nopersp_mask == 0 {
                    for c in 0..n_var {
                        dst.varyings[c] = cur.varyings[c] + t * (nxt.varyings[c] - cur.varyings[c]);
                    }
                } else {
                    let s_nopersp = if nopersp_mask != 0 && dst.pos[3] != 0.0 {
                        ((t * nxt.pos[3]) / dst.pos[3]).clamp(0.0, 1.0)
                    } else {
                        t
                    };
                    for c in 0..n_var {
                        let bit = if c < 128 { 1u128 << c } else { 0 };
                        if (flat_mask & bit) != 0 {
                            // Preserve provoking vertex bit pattern verbatim (safe for integer/NaN flat varyings).
                            dst.varyings[c] = v0.varyings[c];
                        } else if (nopersp_mask & bit) != 0 {
                            dst.varyings[c] =
                                cur.varyings[c] + s_nopersp * (nxt.varyings[c] - cur.varyings[c]);
                        } else {
                            dst.varyings[c] =
                                cur.varyings[c] + t * (nxt.varyings[c] - cur.varyings[c]);
                        }
                    }
                }
                for c in 0..n_clip {
                    dst.clip_dist[c] = cur.clip_dist[c] + t * (nxt.clip_dist[c] - cur.clip_dist[c]);
                }
                dst.point_size = cur.point_size + t * (nxt.point_size - cur.point_size);
                dst.viewport_index = cur.viewport_index;
                dst.layer = cur.layer;
                out_n += 1;
            }
        }
        for i in 0..out_n {
            copy_compact(&mut buf_a[i], &buf_b[i], n_var, n_clip);
        }
        count = out_n;
    }

    if count < 3 {
        return 0;
    }
    let out_cnt = count.min(out_poly.len());
    for i in 0..out_cnt {
        copy_compact(&mut out_poly[i], &buf_a[i], n_var, n_clip);
    }
    // Guarantee every vertex in `out_poly[0..out_cnt]` carries exact provoking-vertex bits for
    // flat varyings even if `v0` itself was clipped away or vertices are swapped during setup.
    if flat_mask != 0 {
        let mut fm = flat_mask;
        while fm != 0 {
            let c = fm.trailing_zeros() as usize;
            fm &= fm - 1;
            if c < n_var {
                let pv = v0.varyings[c];
                for v in &mut out_poly[..out_cnt] {
                    v.varyings[c] = pv;
                }
            }
        }
    }
    out_cnt
}

/// Outline clip for `VK_POLYGON_MODE_LINE` / `POINT`: clips against `w > 0`, Z near/far
/// (when `!depth_clamp`), and user `ClipDistance` planes, while skipping XY viewport planes
/// so crossing a viewport edge never synthesizes spurious border edges or vertices (matching
/// Vulkan §26.7 / §27.1 and Mesa Lavapipe). Every output vertex carries the provoking-vertex
/// bits of `flat` varyings. When clipping was needed, coincident neighbours left by on-plane
/// corners are merged, and the result may then have fewer than 3 vertices.
#[allow(clippy::too_many_arguments)]
pub fn clip_polygon_outline_vulkan(
    v0: &ClipVertex,
    v1: &ClipVertex,
    v2: &ClipVertex,
    active_varyings: usize,
    viewport: &Viewport,
    depth_clamp: bool,
    clip_dist_count: usize,
    cull_dist_count: usize,
    flat_mask: u128,
    nopersp_mask: u128,
    out_poly: &mut [ClipVertex],
) -> usize {
    let neg1 = viewport.negative_one_to_one;
    let n = clip_triangle_vulkan_planes(
        v0,
        v1,
        v2,
        active_varyings,
        depth_clamp,
        neg1,
        clip_dist_count,
        cull_dist_count,
        flat_mask,
        nopersp_mask,
        false,
        out_poly,
    );
    let mut fm = flat_mask;
    while fm != 0 {
        let c = fm.trailing_zeros() as usize;
        fm &= fm - 1;
        if c < active_varyings.min(CLIP_DIST_VARYING_BASE) {
            for v in &mut out_poly[..n] {
                v.varyings[c] = v0.varyings[c];
            }
        }
    }
    let n_clip = clip_dist_count.min(MAX_CLIP_DISTANCES);
    let inside = [v0, v1, v2].iter().all(|v| {
        (clip_outcode_opts(v.pos, depth_clamp, neg1) & !0x0F) == 0
            && v.clip_dist[..n_clip].iter().all(|&d| d >= 0.0)
    });
    if inside {
        return n;
    }
    // Merge below one 24.8 sub-pixel step.
    let same = |a: &ClipVertex, b: &ClipVertex| {
        let d = |k: usize| (a.pos[k] / a.pos[3] - b.pos[k] / b.pos[3]).abs();
        d(0) * viewport.width.abs() <= 1.0 / 128.0
            && d(1) * viewport.height.abs() <= 1.0 / 128.0
            && d(2) <= 1e-6
    };
    let mut m = 0;
    for i in 0..n {
        if m == 0 || !same(&out_poly[m - 1], &out_poly[i]) {
            out_poly[m] = out_poly[i];
            m += 1;
        }
    }
    if m > 1 && same(&out_poly[m - 1], &out_poly[0]) {
        m -= 1;
    }
    m
}

/// Facing of a triangle from its unclipped clip-space positions. The determinant of `(x, y, w)`
/// has the sign of the framebuffer area of whatever part survives clipping, and keeps it when that
/// part is only a segment or a point. Vulkan allows the clipped or the unclipped polygon's area,
/// and a zero-area triangle is back-facing.
pub fn triangle_is_front_facing(
    p0: [f32; 4],
    p1: [f32; 4],
    p2: [f32; 4],
    viewport: &Viewport,
    front_face: FrontFace,
) -> bool {
    let [[x0, y0, w0], [x1, y1, w1], [x2, y2, w2]] =
        [p0, p1, p2].map(|p| [p[0], p[1], p[3]].map(f64::from));
    let det = x0 * (y1 * w2 - y2 * w1) - y0 * (x1 * w2 - x2 * w1) + w0 * (x1 * y2 - x2 * y1);
    // A negative viewport height flips the winding on screen.
    let area = det * f64::from(viewport.width) * f64::from(viewport.height);
    match front_face {
        FrontFace::CounterClockwise => area < 0.0,
        FrontFace::Clockwise => area > 0.0,
    }
}

/// Edges drawn in `VK_POLYGON_MODE_LINE` for a clipped polygon of `poly_n` vertices: a point has
/// none, and two vertices make one edge, not a closed loop.
pub const fn clipped_polygon_edge_count(poly_n: usize) -> usize {
    match poly_n {
        0 | 1 => 0,
        2 => 1,
        _ => poly_n,
    }
}

/// Depth-bias offset shared by the edges or vertices of a clipped polygon, taken from its first
/// vertex and the fan triangle with the largest screen area. `poly` holds exactly the polygon's
/// vertices; when fewer than 3 vertices survive or the polygon has degenerate area, slope is 0
/// while `depthBiasConstantFactor * r` (clamped by `depthBiasClamp`) is still applied.
pub fn clipped_polygon_depth_bias(
    poly: &[ClipVertex],
    viewport: &Viewport,
    rast_opts: &RasterOptions,
) -> f32 {
    if !rast_opts.depth_bias_enable || poly.is_empty() {
        return 0.0;
    }
    let (z_bias, z_scale) = viewport.ndc_z_bias_scale();
    let const_only_bias = || {
        let mut zmax = 0.0f32;
        for v in poly {
            let sz = z_bias + (v.pos[2] / v.pos[3]) * z_scale;
            zmax = zmax.max(sz.abs());
        }
        compute_depth_bias_offset(rast_opts, zmax, zmax, zmax, 0.0, 0.0)
    };
    if poly.len() < 3 {
        return const_only_bias();
    }
    let screen = |v: &ClipVertex| {
        (
            viewport.x + (v.pos[0] / v.pos[3] * 0.5 + 0.5) * viewport.width,
            viewport.y + (v.pos[1] / v.pos[3] * 0.5 + 0.5) * viewport.height,
        )
    };
    let p0 = &poly[0];
    let (sx0, sy0) = screen(p0);
    let mut best_fi = 1usize;
    let mut best_abs_det = -1.0f32;
    for fi in 1..(poly.len() - 1) {
        let (sxa, sya) = screen(&poly[fi]);
        let (sxb, syb) = screen(&poly[fi + 1]);
        let d_sub = (sxa - sx0) * (syb - sy0) - (sya - sy0) * (sxb - sx0);
        if d_sub.abs() > best_abs_det {
            best_abs_det = d_sub.abs();
            best_fi = fi;
        }
    }
    let p1 = &poly[best_fi];
    let p2 = &poly[best_fi + 1];
    let (sx1, sy1) = screen(p1);
    let (sx2, sy2) = screen(p2);
    let bias_det = (sx1 - sx0) * (sy2 - sy0) - (sy1 - sy0) * (sx2 - sx0);
    if bias_det.abs() > 1e-20 {
        let sz0 = z_bias + (p0.pos[2] / p0.pos[3]) * z_scale;
        let sz1 = z_bias + (p1.pos[2] / p1.pos[3]) * z_scale;
        let sz2 = z_bias + (p2.pos[2] / p2.pos[3]) * z_scale;
        let inv_det = 1.0 / bias_det;
        let db1_dx = (sy2 - sy0) * inv_det;
        let db1_dy = -(sx2 - sx0) * inv_det;
        let db2_dx = -(sy1 - sy0) * inv_det;
        let db2_dy = (sx1 - sx0) * inv_det;
        let dz_dx = db1_dx * (sz1 - sz0) + db2_dx * (sz2 - sz0);
        let dz_dy = db1_dy * (sz1 - sz0) + db2_dy * (sz2 - sz0);
        compute_depth_bias_offset(rast_opts, sz0, sz1, sz2, dz_dx, dz_dy)
    } else {
        const_only_bias()
    }
}

/// Screen-space expanded quad (2 triangles) for a clipped point sprite or thick line segment.
#[derive(Copy, Clone, Debug)]
pub struct ExpandedQuadVerts {
    /// 4 screen corners `[sx, sy, sz, q]` in quad order `(c0, c1, c2, c3)` -> tris `(0,1,2)` & `(0,2,3)`.
    pub corners: [[f32; 4]; 4],
    /// Varying set index per corner (`0` or `1`, indexing `endpoint_varyings`).
    pub var_idx: [usize; 4],
    pub endpoint_varyings: [[f32; MAX_VARYING_SCALARS]; 2],
    pub is_point: bool,
    pub is_front_facing: bool,
    pub point_min_x: f32,
    pub point_min_y: f32,
    pub point_inv_size: f32,
}

/// Clip a single point against frustum + user clip/cull planes and expand into a square sprite quad.
pub fn expand_point_vulkan(
    v: &ClipVertex,
    viewport: &Viewport,
    depth_clamp: bool,
    clip_dist_count: usize,
    cull_dist_count: usize,
) -> Option<ExpandedQuadVerts> {
    if !v.pos[0].is_finite()
        || !v.pos[1].is_finite()
        || !v.pos[2].is_finite()
        || !v.pos[3].is_finite()
        || !v.point_size.is_finite()
    {
        return None;
    }
    let w = v.pos[3];
    let z_min = if viewport.negative_one_to_one {
        -w
    } else {
        0.0
    };
    if w <= 0.0
        || v.pos[0] < -w
        || v.pos[0] > w
        || v.pos[1] < -w
        || v.pos[1] > w
        || (!depth_clamp && (v.pos[2] < z_min || v.pos[2] > w))
    {
        return None;
    }
    for k in 0..cull_dist_count.min(MAX_CULL_DISTANCES) {
        if v.cull_dist[k] < 0.0 {
            return None;
        }
    }
    for k in 0..clip_dist_count.min(MAX_CLIP_DISTANCES) {
        if v.clip_dist[k] < 0.0 {
            return None;
        }
    }
    let mut pt_vars = v.varyings;
    let clip_n = clip_dist_count.min(MAX_CLIP_DISTANCES);
    pt_vars[CLIP_DIST_VARYING_BASE..CLIP_DIST_VARYING_BASE + clip_n]
        .copy_from_slice(&v.clip_dist[..clip_n]);
    let cull_n = cull_dist_count.min(MAX_CULL_DISTANCES);
    pt_vars[CULL_DIST_VARYING_BASE..CULL_DIST_VARYING_BASE + cull_n]
        .copy_from_slice(&v.cull_dist[..cull_n]);
    Some(point_quad(v, viewport, depth_clamp, pt_vars))
}

/// Point sprite for a vertex of an outline-clipped (`w`/Z/user-plane) polygon under
/// `VK_POLYGON_MODE_POINT`. Rejects vertices outside the XY clip volume (`-w <= x, y <= w`)
/// per `VK_POINT_CLIPPING_BEHAVIOR_ALL_CLIP_PLANES` without re-testing Z or `ClipDistance`
/// (which were already clipped by [`clip_polygon_outline_vulkan`]), and leaves `cz` unclamped
/// so callers apply polygon depth bias before depth clamping.
pub fn expand_outline_point_vulkan(
    v: &ClipVertex,
    viewport: &Viewport,
) -> Option<ExpandedQuadVerts> {
    if !v.pos.iter().all(|c| c.is_finite()) || !v.point_size.is_finite() {
        return None;
    }
    let w = v.pos[3];
    if w <= 0.0 || v.pos[0] < -w || v.pos[0] > w || v.pos[1] < -w || v.pos[1] > w {
        return None;
    }
    Some(point_quad(v, viewport, false, v.varyings))
}

/// Thick-line quad for an edge of an outline-clipped (`w`/Z/user-plane) polygon under
/// `VK_POLYGON_MODE_LINE`. Clips the segment against the 4 XY viewport planes (`-w <= x, y <= w`)
/// without repeating Z or `ClipDistance` tests (avoiding rounding drops on clipped vertices) and
/// interpolates all `active_varyings` (preserving `flat_mask` and `nopersp_mask`).
#[allow(clippy::too_many_arguments)]
pub fn expand_outline_edge_vulkan(
    v0: &ClipVertex,
    v1: &ClipVertex,
    active_varyings: usize,
    viewport: &Viewport,
    line_width: f32,
    line_mode: u32,
    stipple_base: f32,
    flat_mask: u128,
    nopersp_mask: u128,
) -> Option<(ExpandedQuadVerts, f32)> {
    if !v0.pos.iter().chain(&v1.pos).all(|c| c.is_finite()) {
        return None;
    }
    let plane_dist = |v: &ClipVertex, plane: usize| -> f32 {
        match plane {
            0 => v.pos[0] + v.pos[3],
            1 => v.pos[3] - v.pos[0],
            2 => v.pos[1] + v.pos[3],
            _ => v.pos[3] - v.pos[1],
        }
    };
    let mut t0 = 0.0f32;
    let mut t1 = 1.0f32;
    for plane in 0..4usize {
        let d0 = plane_dist(v0, plane);
        let d1 = plane_dist(v1, plane);
        if d0.is_nan() || d1.is_nan() || (d0 < 0.0 && d1 < 0.0) {
            return None;
        }
        if d0 < 0.0 || d1 < 0.0 {
            let denom = d0 - d1;
            if denom.abs() < 1e-20 {
                return None;
            }
            let t = d0 / denom;
            if d0 < 0.0 {
                t0 = t0.max(t);
            } else {
                t1 = t1.min(t);
            }
            if t0 > t1 {
                return None;
            }
        }
    }
    if t0 == 0.0 && t1 == 1.0 {
        return line_quad(
            (v0.pos, v0.varyings),
            (v1.pos, v1.varyings),
            viewport,
            line_width,
            line_mode,
            stipple_base,
        );
    }
    let n_var = active_varyings.min(MAX_VARYING_SCALARS);
    let interp_vert = |t: f32| -> LineEnd {
        if t == 0.0 {
            return (v0.pos, v0.varyings);
        }
        if t == 1.0 {
            return (v1.pos, v1.varyings);
        }
        let mut pos = [0.0f32; 4];
        for k in 0..4 {
            pos[k] = v0.pos[k] + t * (v1.pos[k] - v0.pos[k]);
        }
        let mut vars = [0.0f32; MAX_VARYING_SCALARS];
        let s_nopersp = if nopersp_mask != 0 && pos[3] != 0.0 {
            ((t * v1.pos[3]) / pos[3]).clamp(0.0, 1.0)
        } else {
            t
        };
        for c in 0..n_var {
            let bit = if c < 128 { 1u128 << c } else { 0 };
            if (flat_mask & bit) != 0 {
                vars[c] = v0.varyings[c];
            } else if (nopersp_mask & bit) != 0 {
                vars[c] = v0.varyings[c] + s_nopersp * (v1.varyings[c] - v0.varyings[c]);
            } else {
                vars[c] = v0.varyings[c] + t * (v1.varyings[c] - v0.varyings[c]);
            }
        }
        (pos, vars)
    };
    line_quad(
        interp_vert(t0),
        interp_vert(t1),
        viewport,
        line_width,
        line_mode,
        stipple_base,
    )
}

/// Point sprite for a vertex of an already clipped polygon. No clip or cull test is repeated:
/// a created vertex lies on its plane only up to rounding, the primitive was culled as a whole,
/// and `varyings` already carries the interpolated clip and cull distances. A non-finite
/// position, as produced by a NaN clip distance, yields no sprite.
pub fn expand_clipped_point_vulkan(
    v: &ClipVertex,
    viewport: &Viewport,
    depth_clamp: bool,
) -> Option<ExpandedQuadVerts> {
    if !v.pos.iter().all(|c| c.is_finite()) || v.pos[3] <= 0.0 || !v.point_size.is_finite() {
        return None;
    }
    Some(point_quad(v, viewport, depth_clamp, v.varyings))
}

fn point_quad(
    v: &ClipVertex,
    viewport: &Viewport,
    depth_clamp: bool,
    pt_vars: [f32; MAX_VARYING_SCALARS],
) -> ExpandedQuadVerts {
    let q = 1.0 / v.pos[3];
    let cx = viewport.x + (v.pos[0] * q * 0.5 + 0.5) * viewport.width;
    let cy = viewport.y + (v.pos[1] * q * 0.5 + 0.5) * viewport.height;
    let (z_bias, z_scale) = viewport.ndc_z_bias_scale();
    let mut cz = z_bias + (v.pos[2] * q) * z_scale;
    if depth_clamp {
        cz = cz.clamp(
            viewport.min_depth.min(viewport.max_depth),
            viewport.min_depth.max(viewport.max_depth),
        );
    }
    let size = v.point_size.clamp(1.0, 512.0);
    let half = 0.5 * size;
    let min_x = cx - half;
    let max_x = cx + half;
    let min_y = cy - half;
    let max_y = cy + half;
    ExpandedQuadVerts {
        corners: [
            [min_x, min_y, cz, q],
            [min_x, max_y, cz, q],
            [max_x, max_y, cz, q],
            [max_x, min_y, cz, q],
        ],
        var_idx: [0, 0, 0, 0],
        endpoint_varyings: [pt_vars, pt_vars],
        is_point: true,
        is_front_facing: true,
        point_min_x: min_x,
        point_min_y: min_y,
        point_inv_size: 1.0 / size,
    }
}

/// Clip a line segment against frustum + user clip/cull planes and expand into a thick-line quad
/// using the specified Vulkan `VkLineRasterizationMode` (`0=DEFAULT`, `1=RECTANGULAR`, `2=BRESENHAM`),
/// returning `(quad, next_stipple_counter)`.
///
/// The linear stipple distance equation `s(px, py) = ax * px + ay * py + c` is packed into
/// `point_min_x = ax`, `point_min_y = ay`, `point_inv_size = c` while keeping `is_point = false`.
#[allow(clippy::too_many_arguments)]
pub fn clip_and_expand_line_vulkan_mode(
    v0: &ClipVertex,
    v1: &ClipVertex,
    active_varyings: usize,
    viewport: &Viewport,
    line_width: f32,
    depth_clamp: bool,
    clip_dist_count: usize,
    cull_dist_count: usize,
    line_mode: u32,
    stipple_base: f32,
) -> Option<(ExpandedQuadVerts, f32)> {
    clip_and_expand_line_vulkan_with_interp(
        v0,
        v1,
        active_varyings,
        viewport,
        line_width,
        depth_clamp,
        clip_dist_count,
        cull_dist_count,
        line_mode,
        stipple_base,
        0,
        0,
    )
}

/// Clip a line segment against frustum + user clip/cull planes and expand into a thick-line quad,
/// preserving `flat` provoking-vertex bit patterns (`flat_mask`) and screen-space `noperspective`
/// interpolation (`nopersp_mask`).
#[allow(clippy::too_many_arguments)]
pub fn clip_and_expand_line_vulkan_with_interp(
    v0: &ClipVertex,
    v1: &ClipVertex,
    active_varyings: usize,
    viewport: &Viewport,
    line_width: f32,
    depth_clamp: bool,
    clip_dist_count: usize,
    cull_dist_count: usize,
    line_mode: u32,
    stipple_base: f32,
    flat_mask: u128,
    nopersp_mask: u128,
) -> Option<(ExpandedQuadVerts, f32)> {
    if !v0.pos.iter().all(|c| c.is_finite()) || !v1.pos.iter().all(|c| c.is_finite()) {
        return None;
    }
    let n_cull = cull_dist_count.min(MAX_CULL_DISTANCES);
    for k in 0..n_cull {
        if v0.cull_dist[k] < 0.0 && v1.cull_dist[k] < 0.0 {
            return None;
        }
    }
    let n_clip = clip_dist_count.min(MAX_CLIP_DISTANCES);
    let base_planes = if depth_clamp { 5usize } else { 6usize };
    let total_planes = base_planes + n_clip;

    let neg1 = viewport.negative_one_to_one;
    let plane_dist = |v: &ClipVertex, plane: usize| -> f32 {
        match plane {
            0 => v.pos[0] + v.pos[3],
            1 => v.pos[3] - v.pos[0],
            2 => v.pos[1] + v.pos[3],
            3 => v.pos[3] - v.pos[1],
            4 if depth_clamp => v.pos[3] - 1e-6,
            4 if neg1 => v.pos[2] + v.pos[3],
            4 => v.pos[2],
            5 if !depth_clamp => v.pos[3] - v.pos[2],
            p => v.clip_dist[p - base_planes],
        }
    };

    let mut t0 = 0.0f32;
    let mut t1 = 1.0f32;
    for plane in 0..total_planes {
        let d0 = plane_dist(v0, plane);
        let d1 = plane_dist(v1, plane);
        if d0.is_nan() || d1.is_nan() {
            return None;
        }
        if d0 < 0.0 && d1 < 0.0 {
            return None;
        }
        if d0 < 0.0 || d1 < 0.0 {
            let denom = d0 - d1;
            if denom.abs() < 1e-20 {
                return None;
            }
            let t = d0 / denom;
            if d0 < 0.0 {
                t0 = t0.max(t);
            } else {
                t1 = t1.min(t);
            }
            if t0 > t1 {
                return None;
            }
        }
    }

    let n_var = active_varyings.min(MAX_VARYING_SCALARS);
    let interp_vert = |t: f32| -> ([f32; 4], [f32; MAX_VARYING_SCALARS]) {
        let mut pos = [0.0f32; 4];
        let mut vars = [0.0f32; MAX_VARYING_SCALARS];
        let n_user = n_var.min(CLIP_DIST_VARYING_BASE);
        if t == 0.0 {
            pos = v0.pos;
            vars[..n_user].copy_from_slice(&v0.varyings[..n_user]);
        } else if t == 1.0 {
            pos = v1.pos;
            if flat_mask == 0 {
                vars[..n_user].copy_from_slice(&v1.varyings[..n_user]);
            } else {
                for c in 0..n_user {
                    let bit = if c < 128 { 1u128 << c } else { 0 };
                    vars[c] = if (flat_mask & bit) != 0 {
                        v0.varyings[c]
                    } else {
                        v1.varyings[c]
                    };
                }
            }
        } else {
            for k in 0..4 {
                pos[k] = v0.pos[k] + t * (v1.pos[k] - v0.pos[k]);
            }
            if flat_mask == 0 && nopersp_mask == 0 {
                for c in 0..n_user {
                    vars[c] = v0.varyings[c] + t * (v1.varyings[c] - v0.varyings[c]);
                }
            } else {
                let s_nopersp = if nopersp_mask != 0 && pos[3] != 0.0 {
                    ((t * v1.pos[3]) / pos[3]).clamp(0.0, 1.0)
                } else {
                    t
                };
                for c in 0..n_user {
                    let bit = if c < 128 { 1u128 << c } else { 0 };
                    if (flat_mask & bit) != 0 {
                        // Preserve provoking vertex bit pattern verbatim (safe for integer/NaN flat varyings).
                        vars[c] = v0.varyings[c];
                    } else if (nopersp_mask & bit) != 0 {
                        vars[c] = v0.varyings[c] + s_nopersp * (v1.varyings[c] - v0.varyings[c]);
                    } else {
                        vars[c] = v0.varyings[c] + t * (v1.varyings[c] - v0.varyings[c]);
                    }
                }
            }
        }
        if n_var > CLIP_DIST_VARYING_BASE {
            for k in 0..n_clip {
                let s = CLIP_DIST_VARYING_BASE + k;
                if s < n_var {
                    vars[s] = if t == 0.0 {
                        v0.clip_dist[k]
                    } else if t == 1.0 {
                        v1.clip_dist[k]
                    } else {
                        v0.clip_dist[k] + t * (v1.clip_dist[k] - v0.clip_dist[k])
                    };
                }
            }
            for k in 0..n_cull {
                let s = CULL_DIST_VARYING_BASE + k;
                if s < n_var {
                    vars[s] = if t == 0.0 {
                        v0.cull_dist[k]
                    } else if t == 1.0 {
                        v1.cull_dist[k]
                    } else {
                        v0.cull_dist[k] + t * (v1.cull_dist[k] - v0.cull_dist[k])
                    };
                }
            }
        }
        (pos, vars)
    };
    line_quad(
        interp_vert(t0),
        interp_vert(t1),
        viewport,
        line_width,
        line_mode,
        stipple_base,
    )
}

/// Thick-line quad for an edge of an already clipped polygon, without repeating the clip or cull
/// tests (see [`expand_clipped_point_vulkan`]). As in [`clip_and_expand_line_vulkan`], a
/// non-finite end yields no quad: a NaN end would leave a wedge drawn from the other one.
pub fn expand_clipped_line_vulkan(
    v0: &ClipVertex,
    v1: &ClipVertex,
    viewport: &Viewport,
    line_width: f32,
    line_mode: u32,
    stipple_base: f32,
) -> Option<(ExpandedQuadVerts, f32)> {
    if !v0.pos.iter().chain(&v1.pos).all(|c| c.is_finite()) {
        return None;
    }
    line_quad(
        (v0.pos, v0.varyings),
        (v1.pos, v1.varyings),
        viewport,
        line_width,
        line_mode,
        stipple_base,
    )
}

/// Clip-space position and varyings of one line endpoint.
type LineEnd = ([f32; 4], [f32; MAX_VARYING_SCALARS]);

fn line_quad(
    (p0c, var0): LineEnd,
    (p1c, var1): LineEnd,
    viewport: &Viewport,
    line_width: f32,
    line_mode: u32,
    stipple_base: f32,
) -> Option<(ExpandedQuadVerts, f32)> {
    if !(p0c[3] > 0.0 && p1c[3] > 0.0) {
        return None;
    }
    let q0 = 1.0 / p0c[3];
    let q1 = 1.0 / p1c[3];
    let (z_bias, z_scale) = viewport.ndc_z_bias_scale();
    let sx0 = viewport.x + (p0c[0] * q0 * 0.5 + 0.5) * viewport.width;
    let sy0 = viewport.y + (p0c[1] * q0 * 0.5 + 0.5) * viewport.height;
    let sz0 = z_bias + (p0c[2] * q0) * z_scale;
    let sx1 = viewport.x + (p1c[0] * q1 * 0.5 + 0.5) * viewport.width;
    let sy1 = viewport.y + (p1c[1] * q1 * 0.5 + 0.5) * viewport.height;
    let sz1 = z_bias + (p1c[2] * q1) * z_scale;

    let dx = sx1 - sx0;
    let dy = sy1 - sy0;
    let len = (dx * dx + dy * dy).sqrt();
    if !(len >= 1e-6 && len.is_finite()) {
        return None;
    }
    let eff_w = if line_mode == 2 {
        line_width.round().clamp(1.0, 64.0)
    } else {
        line_width.clamp(1.0, 64.0)
    };
    let half_w = 0.5 * eff_w;
    let (nx, ny, stip_ax, stip_ay, stip_c, next_stipple) = if line_mode == 1 {
        // VK_LINE_RASTERIZATION_MODE_RECTANGULAR: perpendicular rectangle + Euclidean stipple distance.
        let inv_len = 1.0 / len;
        let ux = dx * inv_len;
        let uy = dy * inv_len;
        (
            -uy * half_w,
            ux * half_w,
            ux,
            uy,
            stipple_base - ux * sx0 - uy * sy0,
            stipple_base + len,
        )
    } else if dx.abs() >= dy.abs() {
        // X-major parallelogram / Bresenham line: offset along Y, stipple steps along X.
        let step = if dx >= 0.0 { 1.0f32 } else { -1.0f32 };
        (
            0.0f32,
            half_w,
            step,
            0.0f32,
            stipple_base - step * sx0,
            stipple_base + dx.abs(),
        )
    } else {
        // Y-major parallelogram / Bresenham line: offset along X, stipple steps along Y.
        let step = if dy >= 0.0 { 1.0f32 } else { -1.0f32 };
        (
            half_w,
            0.0f32,
            0.0f32,
            step,
            stipple_base - step * sy0,
            stipple_base + dy.abs(),
        )
    };

    Some((
        ExpandedQuadVerts {
            corners: [
                [sx0 - nx, sy0 - ny, sz0, q0],
                [sx1 - nx, sy1 - ny, sz1, q1],
                [sx1 + nx, sy1 + ny, sz1, q1],
                [sx0 + nx, sy0 + ny, sz0, q0],
            ],
            var_idx: [0, 1, 1, 0],
            endpoint_varyings: [var0, var1],
            is_point: false,
            is_front_facing: true,
            point_min_x: stip_ax,
            point_min_y: stip_ay,
            point_inv_size: stip_c,
        },
        next_stipple,
    ))
}

/// Clip a line segment against frustum + user clip/cull planes and expand into a thick-line quad.
#[allow(clippy::too_many_arguments)]
pub fn clip_and_expand_line_vulkan(
    v0: &ClipVertex,
    v1: &ClipVertex,
    active_varyings: usize,
    viewport: &Viewport,
    line_width: f32,
    depth_clamp: bool,
    clip_dist_count: usize,
    cull_dist_count: usize,
) -> Option<ExpandedQuadVerts> {
    clip_and_expand_line_vulkan_mode(
        v0,
        v1,
        active_varyings,
        viewport,
        line_width,
        depth_clamp,
        clip_dist_count,
        cull_dist_count,
        0,
        0.0,
    )
    .map(|(q, _)| q)
}
