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

//! Generic 1D/2D/3D/Cube/Array texture sampling (`vrooom_sample_2d_quad*`), gather,
//! LOD/size/sample queries, storage image fetch/write/texel-ptr, and SSBO atomics.
//!
//! ## Sections
//! - Coordinate wrapping, mip/aniso LOD derivation, and cube-face selection helpers
//! - `vrooom_sample_2d_quad` / `vrooom_sample_2d_quad_nu`: general 4-lane texture sampling
//! - `vrooom_image_gather_quad*` / `vrooom_image_query_lod_quad*`: gather & LOD queries
//! - `vrooom_image_fetch_quad*` / `vrooom_image_write_quad*`: storage image & buffer loads/stores
//! - `vrooom_image_query_size` / `vrooom_image_texel_ptr` / `vrooom_atomic_u{32,64}`

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::abi::{
    DescriptorImageBinding, DescriptorSamplerBinding, DescriptorTable, IMG_CHROMA_UNCACHED_RO,
    IMG_LAYOUT_ASTC_LDR, IMG_LAYOUT_BC, IMG_LAYOUT_ETC2_EAC, IMG_LAYOUT_LINEAR,
    IMG_LAYOUT_YCBCR_MULTIPLANE, IMG_LAYOUT_YCBCR_PACKED422, MAX_DESCRIPTOR_SETS, MAX_MIP_LEVELS,
    VIEW_TYPE_BUFFER,
};

use super::formats::*;
use super::quad_fast::{
    lerp_soa_quad, sample_lane_rgba8_aniso_fast, sample_level_rgba8_fast,
    sample_quad_astc_unorm_soa, sample_quad_compressed_8bit_soa, sample_quad_rgba8_level_soa,
    store_soa_quad, COMPRESSED_CODEC_ASTC, COMPRESSED_CODEC_BC, COMPRESSED_CODEC_ETC2,
};
use super::*;

#[inline]
pub(super) fn lerp4(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    [
        a[0] + t * (b[0] - a[0]),
        a[1] + t * (b[1] - a[1]),
        a[2] + t * (b[2] - a[2]),
        a[3] + t * (b[3] - a[3]),
    ]
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn sample_level_2d(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    mip: u32,
    layer: u32,
    u: f32,
    v: f32,
    ox: i32,
    oy: i32,
    linear: bool,
    dref: Option<f32>,
    is_1d: bool,
) -> [f32; 4] {
    let rel_mip = (img.base_mip as u32 + mip).min((MAX_MIP_LEVELS - 1) as u32);
    let mw = mip_dim(img.width, rel_mip) as i32;
    let mh = if is_1d {
        1
    } else {
        mip_dim(img.height, rel_mip) as i32
    };
    let (fu, fv) = if samp.unnormalized != 0 {
        (u + ox as f32, if is_1d { 0.5 } else { v + oy as f32 })
    } else {
        (
            u * (mw as f32) + ox as f32,
            if is_1d {
                0.5
            } else {
                v * (mh as f32) + oy as f32
            },
        )
    };

    let read_fn = get_texel_read_fn(img);
    let is_int = is_integer_image(img);
    let fetch_one = |ix: i32, iy: i32| -> [f32; 4] {
        let wx = wrap_texel_coord(ix, mw, samp.address_u);
        let wy = if is_1d {
            Some(0)
        } else {
            wrap_texel_coord(iy, mh, samp.address_v)
        };
        let c = match (wx, wy) {
            (Some(x), Some(y)) => read_texel_with_fn(img, read_fn, is_int, mip, layer, x, y, 0),
            _ => border_color_for_image(img, samp),
        };
        if let Some(ref_z) = dref {
            let ref_c = clamp_dref_for_format(img.format, ref_z);
            let cmp = if samp.compare_enable != 0 {
                compare_f32(samp.compare_op, ref_c, c[0])
            } else {
                compare_f32(3, ref_c, c[0])
            };
            [cmp, cmp, cmp, cmp]
        } else {
            c
        }
    };

    if !linear {
        let ix = fu.floor() as i32;
        let iy = fv.floor() as i32;
        return fetch_one(ix, iy);
    }

    if is_1d {
        let su = fu - 0.5;
        let flu = su.floor();
        let x0 = flu as i32;
        let fx = bilinear_frac(su, flu);
        return lerp4(fetch_one(x0, 0), fetch_one(x0.saturating_add(1), 0), fx);
    }

    let su = fu - 0.5;
    let sv = fv - 0.5;
    let flu = su.floor();
    let flv = sv.floor();
    let x0 = flu as i32;
    let y0 = flv as i32;
    let fx = bilinear_frac(su, flu);
    let fy = bilinear_frac(sv, flv);

    let x1 = x0.saturating_add(1);
    let y1 = y0.saturating_add(1);
    let top = lerp4(fetch_one(x0, y0), fetch_one(x1, y0), fx);
    let bot = lerp4(fetch_one(x0, y1), fetch_one(x1, y1), fx);
    lerp4(top, bot, fy)
}

/// Vulkan §16.9.2 seamless cube map / cube-array level sampler supporting all formats,
/// depth-compare (`dref`), cross-face edge adjacency, and 3-tap corner averaging.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn sample_level_cube_seamless(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    mip: u32,
    layer: u32,
    u: f32,
    v: f32,
    linear: bool,
    dref: Option<f32>,
) -> [f32; 4] {
    let rel_mip = (img.base_mip as u32 + mip).min((MAX_MIP_LEVELS - 1) as u32);
    let size = mip_dim(img.width, rel_mip).min(mip_dim(img.height, rel_mip)) as i32;
    if size <= 0 {
        return robust_oob_texel(img, is_integer_image(img));
    }
    let fu = u * (size as f32);
    let fv = v * (size as f32);

    let read_fn = get_texel_read_fn(img);
    let is_int = is_integer_image(img);
    let max_layer = (img.layer_count as u32).max(1) - 1;
    let face = layer % 6;
    let cube_base_layer = layer - face;

    let fetch_face_xy = |f_idx: u32, x: i32, y: i32| -> [f32; 4] {
        let lyr = (cube_base_layer + f_idx).min(max_layer);
        let c = read_texel_with_fn(img, read_fn, is_int, mip, lyr, x, y, 0);
        if let Some(ref_z) = dref {
            let ref_c = clamp_dref_for_format(img.format, ref_z);
            let cmp = if samp.compare_enable != 0 {
                compare_f32(samp.compare_op, ref_c, c[0])
            } else {
                compare_f32(3, ref_c, c[0])
            };
            [cmp, cmp, cmp, cmp]
        } else {
            c
        }
    };

    if !linear {
        let ix = (fu.floor() as i32).clamp(0, size - 1);
        let iy = (fv.floor() as i32).clamp(0, size - 1);
        return fetch_face_xy(face, ix, iy);
    }

    let su = fu - 0.5;
    let sv = fv - 0.5;
    let flu = su.floor();
    let flv = sv.floor();
    let x0 = flu as i32;
    let y0 = flv as i32;
    let fx = bilinear_frac(su, flu);
    let fy = bilinear_frac(sv, flv);

    let x1 = x0.saturating_add(1);
    let y1 = y0.saturating_add(1);
    // Fast interior path: all 4 bilinear taps lie on `face`.
    if x0 >= 0 && x1 < size && y0 >= 0 && y1 < size {
        let c00 = fetch_face_xy(face, x0, y0);
        let c10 = fetch_face_xy(face, x1, y0);
        let c01 = fetch_face_xy(face, x0, y1);
        let c11 = fetch_face_xy(face, x1, y1);
        return lerp4(lerp4(c00, c10, fx), lerp4(c01, c11, fx), fy);
    }

    let coords = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)];
    let mut taps = [[0.0f32; 4]; 4];
    let mut corner_idx = usize::MAX;
    for (i, &(ix, iy)) in coords.iter().enumerate() {
        if let Some((rf, rx, ry)) = remap_cube_edge_coords(face, ix, iy, size) {
            taps[i] = fetch_face_xy(rf, rx, ry);
        } else {
            corner_idx = i;
        }
    }
    if corner_idx < 4 {
        let mut sum = [0.0f32; 4];
        for (i, t) in taps.iter().enumerate() {
            if i != corner_idx {
                sum[0] += t[0];
                sum[1] += t[1];
                sum[2] += t[2];
                sum[3] += t[3];
            }
        }
        const INV3: f32 = 1.0 / 3.0;
        taps[corner_idx] = [sum[0] * INV3, sum[1] * INV3, sum[2] * INV3, sum[3] * INV3];
    }
    lerp4(lerp4(taps[0], taps[1], fx), lerp4(taps[2], taps[3], fx), fy)
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn sample_level_3d(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    mip: u32,
    u: f32,
    v: f32,
    w: f32,
    ox: i32,
    oy: i32,
    oz: i32,
    linear: bool,
) -> [f32; 4] {
    let rel_mip = (img.base_mip as u32 + mip).min((MAX_MIP_LEVELS - 1) as u32);
    let mw = mip_dim(img.width, rel_mip) as i32;
    let mh = mip_dim(img.height, rel_mip) as i32;
    let md = mip_dim(img.depth, rel_mip) as i32;

    let (fu, fv, fw) = if samp.unnormalized != 0 {
        (u + ox as f32, v + oy as f32, w + oz as f32)
    } else {
        (
            u * (mw as f32) + ox as f32,
            v * (mh as f32) + oy as f32,
            w * (md as f32) + oz as f32,
        )
    };

    let read_fn = get_texel_read_fn(img);
    let is_int = is_integer_image(img);
    let fetch_one = |ix: i32, iy: i32, iz: i32| -> [f32; 4] {
        let wx = wrap_texel_coord(ix, mw, samp.address_u);
        let wy = wrap_texel_coord(iy, mh, samp.address_v);
        let wz = wrap_texel_coord(iz, md, samp.address_w);
        match (wx, wy, wz) {
            (Some(x), Some(y), Some(z)) => {
                read_texel_with_fn(img, read_fn, is_int, mip, 0, x, y, z)
            }
            _ => border_color_for_image(img, samp),
        }
    };

    if !linear {
        return fetch_one(fu.floor() as i32, fv.floor() as i32, fw.floor() as i32);
    }

    let su = fu - 0.5;
    let sv = fv - 0.5;
    let sw = fw - 0.5;
    let flu = su.floor();
    let flv = sv.floor();
    let flw = sw.floor();
    let x0 = flu as i32;
    let y0 = flv as i32;
    let z0 = flw as i32;
    let fx = bilinear_frac(su, flu);
    let fy = bilinear_frac(sv, flv);
    let fz = bilinear_frac(sw, flw);

    let x1 = x0.saturating_add(1);
    let y1 = y0.saturating_add(1);
    let z1 = z0.saturating_add(1);
    let slice0 = lerp4(
        lerp4(fetch_one(x0, y0, z0), fetch_one(x1, y0, z0), fx),
        lerp4(fetch_one(x0, y1, z0), fetch_one(x1, y1, z0), fx),
        fy,
    );
    let slice1 = lerp4(
        lerp4(fetch_one(x0, y0, z1), fetch_one(x1, y0, z1), fx),
        lerp4(fetch_one(x0, y1, z1), fetch_one(x1, y1, z1), fx),
        fy,
    );
    lerp4(slice0, slice1, fz)
}

static DEFAULT_SAMPLER_BINDING: DescriptorSamplerBinding = DescriptorSamplerBinding {
    mag_filter: 0,
    min_filter: 0,
    mipmap_mode: 0,
    address_u: 0,
    address_v: 0,
    address_w: 0,
    border_color: 0,
    unnormalized: 0,
    compare_enable: 0,
    compare_op: 0,
    mip_lod_bias: 0.0,
    min_lod: 0.0,
    max_lod: 1000.0,
    anisotropy_enable: 0,
    max_anisotropy: 1.0,
    ycbcr_enable: 0,
    ycbcr_model: 0,
    ycbcr_range: 0,
    ycbcr_x_chroma_offset: 0,
    ycbcr_y_chroma_offset: 0,
    ycbcr_chroma_filter: 0,
    ycbcr_force_explicit: 0,
    border_swizzle_enable: 0,
    _pad0: [0; 2],
    ycbcr_components: [0; 4],
    border_swizzle: [0; 4],
    custom_border: [0; 4],
};

#[inline(always)]
pub(super) fn lookup_img_samp(
    desc: *const DescriptorTable,
    img_sb: u32,
    samp_sb: u32,
) -> Option<(
    &'static DescriptorImageBinding,
    &'static DescriptorSamplerBinding,
)> {
    if desc.is_null() {
        return None;
    }
    let dt = unsafe { &*desc };
    let iset = (img_sb >> 24) as usize;
    if iset >= MAX_DESCRIPTOR_SETS {
        return None;
    }
    let ibind = (img_sb & 0x00FF_FFFF) as usize;
    let sset = (samp_sb >> 24) as usize;
    let sbind = (samp_sb & 0x00FF_FFFF) as usize;

    let img: &'static DescriptorImageBinding = dt.lookup_image(iset, ibind)?;

    // A null view has no format or dimensions. Skip component substitution,
    // address modes and depth comparison, even with a valid sampler.
    if img.ptr.is_null() {
        return None;
    }
    let samp: &'static DescriptorSamplerBinding = dt
        .lookup_sampler(sset, sbind)
        .unwrap_or(&DEFAULT_SAMPLER_BINDING);

    Some((img, samp))
}

static KILL_TEX: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Returns `true` when `VROOOM_KILL=tex` ("infinitely fast texture unit") is set.
#[inline(always)]
pub fn kill_tex_enabled() -> bool {
    *KILL_TEX.get_or_init(|| {
        std::env::var("VROOOM_KILL")
            .ok()
            .map(|v| {
                let s = v.trim().to_ascii_lowercase();
                s == "tex" || s == "texture"
            })
            .unwrap_or(false)
    })
}

/// 4-lane (2×2 quad) unified texture sampler (`1D / 1DArray / 2D / 2DArray / 3D /
/// Cube / CubeArray`) callable from Cranelift JIT.
///
/// Output layout in `out_rgba4[0..16]`: `[R0..R3, G0..G3, B0..B3, A0..A3]`.
/// Optional pre-call inputs inside the caller's 256-byte scratch buffer (`out_rgba4`):
/// - `out_rgba4[0..4]`: 3rd coord (`layer` for 2DArray, `z` for 3D, `rz` for Cube/CubeArray)
/// - `out_rgba4[4..8]`: explicit Dref `lod` (if `DREF && EXPLICIT_LOD`), OR CubeArray `layer` (if `CUBE && ARRAYED`)
/// - `out_rgba4[8..12]`: `min_lod` (if `HAS_MIN_LOD`)
/// - `out_rgba4[16..32]`: explicit gradients `[dudx4, dvdx4, dudy4, dvdy4]` (if `HAS_GRAD`)
pub extern "C" fn vrooom_sample_2d_quad(
    desc: *const DescriptorTable,
    img_sb: u32,
    samp_sb: u32,
    u4: *const f32,
    v4: *const f32,
    extra4: *const f32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    if kill_tex_enabled() && !out_rgba4.is_null() {
        unsafe {
            for lane in 0..4 {
                *out_rgba4.add(lane) = 0.5;
                *out_rgba4.add(1 * 4 + lane) = 0.5;
                *out_rgba4.add(2 * 4 + lane) = 0.5;
                *out_rgba4.add(3 * 4 + lane) = 1.0;
            }
        }
        return;
    }
    let Some((img, samp)) = lookup_img_samp(desc, img_sb, samp_sb) else {
        unsafe {
            core::ptr::write_bytes(out_rgba4, 0, 16);
        }
        return;
    };

    sample_2d_quad_resolved::<true>(img, samp, u4, v4, extra4, flags, out_rgba4);
}

/// Compute cubemap face-space derivatives `(du/dx, dv/dx, du/dy, dv/dy)` for a 2×2 quad.
///
/// When all 4 lanes project onto the same cube face, use coarse P0 projected face differences
/// matching `wave_simd::sample_cube_wave_impl` -> `resolve_wave_lod_for_req` bit-for-bit.
/// When a quad straddles a cube-face seam, project the continuous 3D direction differences via
/// the quotient rule onto each lane's face so seam-crossing quads suffer zero LOD spikes.
#[inline]
#[allow(clippy::too_many_arguments)]
fn cube_quad_uv_derivs(
    faces: [u32; 4],
    cu: [f32; 4],
    cv: [f32; 4],
    rx: &[f32],
    ry: &[f32],
    rz: [f32; 4],
    base_w: f32,
    base_h: f32,
) -> ([f32; 4], [f32; 4], [f32; 4], [f32; 4]) {
    if faces[0] == faces[1] && faces[0] == faces[2] && faces[0] == faces[3] {
        let dudx = (cu[1] - cu[0]) * base_w;
        let dvdx = (cv[1] - cv[0]) * base_h;
        let dudy = (cu[2] - cu[0]) * base_w;
        let dvdy = (cv[2] - cv[0]) * base_h;
        return ([dudx; 4], [dvdx; 4], [dudy; 4], [dvdy; 4]);
    }
    let face_size = base_w.min(base_h);
    let drx_dx = [rx[1] - rx[0], rx[1] - rx[0], rx[3] - rx[2], rx[3] - rx[2]];
    let dry_dx = [ry[1] - ry[0], ry[1] - ry[0], ry[3] - ry[2], ry[3] - ry[2]];
    let drz_dx = [rz[1] - rz[0], rz[1] - rz[0], rz[3] - rz[2], rz[3] - rz[2]];
    let drx_dy = [rx[2] - rx[0], rx[3] - rx[1], rx[2] - rx[0], rx[3] - rx[1]];
    let dry_dy = [ry[2] - ry[0], ry[3] - ry[1], ry[2] - ry[0], ry[3] - ry[1]];
    let drz_dy = [rz[2] - rz[0], rz[3] - rz[1], rz[2] - rz[0], rz[3] - rz[1]];
    let mut a = [0.0f32; 4];
    let mut b = [0.0f32; 4];
    let mut c = [0.0f32; 4];
    let mut d = [0.0f32; 4];
    for l in 0..4 {
        let (ux, vx) = cube_uv_derivs_from_3d(
            faces[l], rx[l], ry[l], rz[l], drx_dx[l], dry_dx[l], drz_dx[l], face_size,
        );
        let (uy, vy) = cube_uv_derivs_from_3d(
            faces[l], rx[l], ry[l], rz[l], drx_dy[l], dry_dy[l], drz_dy[l], face_size,
        );
        a[l] = ux;
        b[l] = vx;
        c[l] = uy;
        d[l] = vy;
    }
    (a, b, c, d)
}

#[inline]
pub(super) fn sample_2d_quad_resolved<const RECORD_HIST: bool>(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    u4: *const f32,
    v4: *const f32,
    extra4: *const f32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    let u_in = unsafe { core::slice::from_raw_parts(u4, 4) };
    let v_in = unsafe { core::slice::from_raw_parts(v4, 4) };
    let extra = if extra4.is_null() {
        &[0.0f32; 4][..]
    } else {
        unsafe { core::slice::from_raw_parts(extra4, 4) }
    };

    let is_explicit = (flags & SAMPLE_FLAG_EXPLICIT_LOD) != 0;
    let is_dref = (flags & SAMPLE_FLAG_DREF) != 0;
    let has_bias = (flags & SAMPLE_FLAG_BIAS) != 0;
    let has_const_offset = (flags & SAMPLE_FLAG_CONST_OFFSET) != 0;
    let has_dyn_offset = (flags & SAMPLE_FLAG_DYN_OFFSET) != 0;
    let has_offset = has_const_offset || has_dyn_offset;
    let is_arrayed = (flags & SAMPLE_FLAG_ARRAYED) != 0;
    let is_1d = (flags & SAMPLE_FLAG_DIM_1D) != 0
        || img.view_type == VK_IMAGE_VIEW_TYPE_1D
        || img.view_type == VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    let is_3d = (flags & SAMPLE_FLAG_DIM_3D) != 0 || img.view_type == VK_IMAGE_VIEW_TYPE_3D;
    let is_cube = (flags & SAMPLE_FLAG_DIM_CUBE) != 0
        || img.view_type == VK_IMAGE_VIEW_TYPE_CUBE
        || img.view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
    let has_grad = (flags & SAMPLE_FLAG_HAS_GRAD) != 0;
    let has_min_lod = (flags & SAMPLE_FLAG_HAS_MIN_LOD) != 0;

    // Fast path for explicit-LOD NEAREST + CLAMP_TO_EDGE 2D R16G16_SFLOAT (XeGTAO SSAO depth pyramid!).
    if is_explicit
        && !is_dref
        && !has_offset
        && !is_arrayed
        && !is_1d
        && !is_3d
        && !is_cube
        && !has_grad
        && !has_min_lod
        && img.layout_kind == IMG_LAYOUT_LINEAR
        && img.plane0_pixel_stride <= img.bpp
        && (img.chroma_flags & IMG_CHROMA_UNCACHED_RO) == 0
        && img.format == VK_FORMAT_R16G16_SFLOAT
        && img.bpp == 4
        && img.samples <= 1
        && (img.aspect_mask as u32 & VK_IMAGE_ASPECT_STENCIL_BIT) == 0
        && img.width > 0
        && img.height > 0
        && samp.unnormalized == 0
        && samp.ycbcr_enable == 0
        && samp.min_filter != VK_FILTER_LINEAR
        && samp.mag_filter != VK_FILTER_LINEAR
        && samp.mipmap_mode != VK_SAMPLER_MIPMAP_MODE_LINEAR
        && samp.address_u == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
        && samp.address_v == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
        && is_identity_swizzle(img.swizzle)
        && !img.ptr.is_null()
    {
        let max_mip_idx = (img.mip_count as u32).max(1) - 1;
        if RECORD_HIST {
            crate::hist::record_quad_sample(crate::hist::SamplePath::QuadFast, img, samp, flags);
        }
        let min_lod = samp.min_lod.max(0.0);
        let max_lod = samp.max_lod.min(max_mip_idx as f32).max(min_lod);
        let min_clamped = min_lod.min(max_lod);
        // Vulkan §16.7.1: explicit Lod sets lambda_base = Lod, then adds clamped mipLodBias.
        let lod_bias = clamp_lod_bias(samp.mip_lod_bias, 0.0);
        let layer_off = (img.base_layer as u64).saturating_mul(img.layer_stride);
        unsafe {
            for lane in 0..4 {
                let clamped = (extra[lane] + lod_bias).clamp(min_clamped, max_lod);
                let rel_mip = nearest_mip_from_lod(clamped, max_mip_idx);
                let eff_mip = (img.base_mip as u32 + rel_mip).min((MAX_MIP_LEVELS - 1) as u32);
                let mw = mip_dim(img.width, eff_mip) as i32;
                let mh = mip_dim(img.height, eff_mip) as i32;
                if mw <= 0 || mh <= 0 {
                    *out_rgba4.add(lane) = 0.0;
                    *out_rgba4.add(4 + lane) = 0.0;
                    *out_rgba4.add(8 + lane) = 0.0;
                    *out_rgba4.add(12 + lane) = 1.0;
                    continue;
                }
                let stride = img.mip_stride(eff_mip) as usize;
                let ix = fast_floor_i32(u_in[lane] * (mw as f32));
                let iy = fast_floor_i32(v_in[lane] * (mh as f32));
                let cx = ix.clamp(0, mw - 1) as usize;
                let cy = iy.clamp(0, mh - 1) as usize;
                let off = layer_off
                    .saturating_add(img.mip_offset(eff_mip))
                    .saturating_add((cy as u64).saturating_mul(stride as u64))
                    .saturating_add((cx * 4) as u64);
                if off.checked_add(4).is_some_and(|e| e <= img.size) {
                    let bits = core::ptr::read_unaligned(img.ptr.add(off as usize) as *const u32);
                    *out_rgba4.add(lane) = f16_to_f32_bits(bits as u16);
                    *out_rgba4.add(1 * 4 + lane) = f16_to_f32_bits((bits >> 16) as u16);
                } else {
                    *out_rgba4.add(lane) = 0.0;
                    *out_rgba4.add(1 * 4 + lane) = 0.0;
                }
                *out_rgba4.add(2 * 4 + lane) = 0.0;
                *out_rgba4.add(3 * 4 + lane) = 1.0;
            }
        }
        return;
    }

    if RECORD_HIST {
        crate::hist::record_quad_sample(crate::hist::SamplePath::QuadGeneric, img, samp, flags);
    }
    let (const_ox, const_oy) = if has_const_offset {
        (
            ((flags >> 16) & 0xFF) as i8 as i32,
            ((flags >> 24) & 0xFF) as i8 as i32,
        )
    } else {
        (0, 0)
    };
    let mut ox4 = [const_ox; 4];
    let mut oy4 = [const_oy; 4];
    let mut oz4 = [0i32; 4];
    let mut dref_aux = [0.0f32; 4];

    let mut w_coord = [0.0f32; 4];
    let mut aux_lod_or_layer = [0.0f32; 4];
    let mut min_lod_op = [0.0f32; 4];
    let mut grad_dx_u = [0.0f32; 4];
    let mut grad_dx_v = [0.0f32; 4];
    let mut grad_dx_w = [0.0f32; 4];
    let mut grad_dy_u = [0.0f32; 4];
    let mut grad_dy_v = [0.0f32; 4];
    let mut grad_dy_w = [0.0f32; 4];
    unsafe {
        if is_arrayed || is_3d || is_cube {
            for l in 0..4 {
                w_coord[l] = *out_rgba4.add(l);
            }
        }
        if (is_dref && is_explicit) || (is_cube && is_arrayed) {
            for l in 0..4 {
                aux_lod_or_layer[l] = *out_rgba4.add(4 + l);
            }
        }
        if has_min_lod {
            for l in 0..4 {
                min_lod_op[l] = *out_rgba4.add(8 + l);
            }
        }
        if is_dref && (has_bias || (is_explicit && !has_grad && is_cube && is_arrayed)) {
            for l in 0..4 {
                dref_aux[l] = *out_rgba4.add(12 + l);
            }
        }
        if has_grad {
            for l in 0..4 {
                grad_dx_u[l] = *out_rgba4.add(16 + l);
                grad_dx_v[l] = *out_rgba4.add(20 + l);
                grad_dy_u[l] = *out_rgba4.add(24 + l);
                grad_dy_v[l] = *out_rgba4.add(28 + l);
                if is_cube || is_3d {
                    grad_dx_w[l] = *out_rgba4.add(44 + l);
                    grad_dy_w[l] = *out_rgba4.add(48 + l);
                }
            }
        }
        if has_dyn_offset {
            let i_ptr = out_rgba4 as *const i32;
            for l in 0..4 {
                ox4[l] = *i_ptr.add(52 + l);
                oy4[l] = *i_ptr.add(56 + l);
                oz4[l] = *i_ptr.add(60 + l);
            }
        }
    }

    let max_layer = (img.layer_count as u32).max(1) - 1;
    let mut u = [0.0f32; 4];
    let mut v = [0.0f32; 4];
    let mut layers = [0u32; 4];
    let mut cube_faces = [0u32; 4];
    let max_cube = (img.layer_count / 6).saturating_sub(1);
    for l in 0..4 {
        if is_cube {
            let (face, cu, cv) = cube_dir_to_face_uv(u_in[l], v_in[l], w_coord[l]);
            cube_faces[l] = face;
            u[l] = cu;
            v[l] = cv;
            let arr = if is_arrayed {
                (aux_lod_or_layer[l] + 0.5)
                    .floor()
                    .clamp(0.0, max_cube as f32) as u32
            } else {
                0
            };
            layers[l] = (arr.saturating_mul(6).saturating_add(face)).min(max_layer);
        } else if is_1d {
            u[l] = u_in[l];
            v[l] = 0.0;
            if is_arrayed {
                // For 1DArray, coord is vec2(u, layer) so v_in holds layer!
                layers[l] = v_in[l].round().clamp(0.0, max_layer as f32) as u32;
            }
        } else {
            u[l] = u_in[l];
            v[l] = v_in[l];
            if is_arrayed && !is_3d {
                layers[l] = w_coord[l].round().clamp(0.0, max_layer as f32) as u32;
            }
        }
    }

    let base_w = mip_dim(img.width, img.base_mip as u32) as f32;
    let base_h = if is_1d {
        1.0
    } else {
        mip_dim(img.height, img.base_mip as u32) as f32
    };
    let base_d = if is_3d {
        mip_dim(img.depth, img.base_mip as u32) as f32
    } else {
        1.0
    };
    let max_mip_idx = (img.mip_count as u32).max(1) - 1;
    let max_mip_f = max_mip_idx as f32;
    let samp_min_lod = samp.min_lod;
    let samp_max_lod = samp.max_lod.max(samp_min_lod);

    let (du_dx, dv_dx, dw_dx, du_dy, dv_dy, dw_dy) = if has_grad {
        let mut a = [0.0; 4];
        let mut b = [0.0; 4];
        let mut c = [0.0; 4];
        let mut d = [0.0; 4];
        let mut ew = [0.0; 4];
        let mut fw = [0.0; 4];
        if is_cube {
            let face_size = base_w.min(base_h);
            for l in 0..4 {
                let (ux, vx) = cube_uv_derivs_from_3d(
                    cube_faces[l],
                    u_in[l],
                    v_in[l],
                    w_coord[l],
                    grad_dx_u[l],
                    grad_dx_v[l],
                    grad_dx_w[l],
                    face_size,
                );
                let (uy, vy) = cube_uv_derivs_from_3d(
                    cube_faces[l],
                    u_in[l],
                    v_in[l],
                    w_coord[l],
                    grad_dy_u[l],
                    grad_dy_v[l],
                    grad_dy_w[l],
                    face_size,
                );
                a[l] = ux;
                b[l] = vx;
                c[l] = uy;
                d[l] = vy;
            }
        } else {
            for l in 0..4 {
                a[l] = grad_dx_u[l] * base_w;
                b[l] = grad_dx_v[l] * base_h;
                c[l] = grad_dy_u[l] * base_w;
                d[l] = grad_dy_v[l] * base_h;
                if is_3d {
                    ew[l] = grad_dx_w[l] * base_d;
                    fw[l] = grad_dy_w[l] * base_d;
                }
            }
        }
        (a, b, ew, c, d, fw)
    } else if !is_explicit {
        if is_cube {
            let (a, b, c, d) =
                cube_quad_uv_derivs(cube_faces, u, v, u_in, v_in, w_coord, base_w, base_h);
            (a, b, [0.0; 4], c, d, [0.0; 4])
        } else {
            // Coarse P0 derivatives: Vulkan allows an implementation to derive the quad
            // derivatives either per lane (fine) or from the bottom-left fragment P0 (coarse),
            // provided it is consistent. Use the same coarse convention as the fast/wave
            // samplers so non-affine quads do not disagree between paths or OpImageQueryLod.
            let dudx = (u[1] - u[0]) * base_w;
            let dvdx = (v[1] - v[0]) * base_h;
            let dwdx = if is_3d {
                (w_coord[1] - w_coord[0]) * base_d
            } else {
                0.0
            };
            let dudy = (u[2] - u[0]) * base_w;
            let dvdy = (v[2] - v[0]) * base_h;
            let dwdy = if is_3d {
                (w_coord[2] - w_coord[0]) * base_d
            } else {
                0.0
            };
            (
                [dudx; 4], [dvdx; 4], [dwdx; 4], [dudy; 4], [dvdy; 4], [dwdy; 4],
            )
        }
    } else {
        ([0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4])
    };

    let fast_rgba8 = !is_3d
        && !is_1d
        && !is_cube
        && !is_dref
        && !has_offset
        && samp.unnormalized == 0
        && !(samp.anisotropy_enable != 0 && samp.max_anisotropy > 1.0)
        && samp.ycbcr_enable == 0
        && img.layout_kind == IMG_LAYOUT_LINEAR
        && img.bpp == 4
        && img.samples <= 1
        && (img.aspect_mask as u32 & VK_IMAGE_ASPECT_STENCIL_BIT) == 0
        && img.plane0_pixel_stride <= img.bpp
        && is_identity_swizzle(img.swizzle)
        && !img.ptr.is_null()
        && samp.address_u != VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
        && samp.address_v != VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
        && matches!(
            img.format,
            VK_FORMAT_R8G8B8A8_UNORM
                | VK_FORMAT_A8B8G8R8_UNORM_PACK32
                | VK_FORMAT_B8G8R8A8_UNORM
                | VK_FORMAT_R8G8B8A8_SRGB
                | VK_FORMAT_A8B8G8R8_SRGB_PACK32
                | VK_FORMAT_B8G8R8A8_SRGB
        );

    if fast_rgba8 {
        let is_bgra = matches!(
            img.format,
            VK_FORMAT_B8G8R8A8_UNORM | VK_FORMAT_B8G8R8A8_SRGB
        );
        let is_srgb = matches!(
            img.format,
            VK_FORMAT_R8G8B8A8_SRGB | VK_FORMAT_A8B8G8R8_SRGB_PACK32 | VK_FORMAT_B8G8R8A8_SRGB
        );

        // Ultra-fast vectorized quad-hoisted path for 2D AND same-face Cubemap/2DArray quads!
        let uniform_layer = !is_arrayed
            && (!is_cube
                || (layers[0] == layers[1] && layers[0] == layers[2] && layers[0] == layers[3]));
        if !is_explicit && !has_grad && !has_bias && !has_min_lod && uniform_layer {
            let qlayer = layers[0];
            let (lod, use_linear) = if max_mip_idx == 0 && samp.min_filter == samp.mag_filter {
                (0.0f32, samp.mag_filter == VK_FILTER_LINEAR)
            } else {
                let rho_x_sq = du_dx[0] * du_dx[0] + dv_dx[0] * dv_dx[0];
                let rho_y_sq = du_dy[0] * du_dy[0] + dv_dy[0] * dv_dy[0];
                let rho_sq = rho_x_sq.max(rho_y_sq);
                let base_lambda = 0.5 * footprint_log2(rho_sq);
                let lambda_prime = (base_lambda + clamp_lod_bias(samp.mip_lod_bias, 0.0))
                    .clamp(samp_min_lod, samp_max_lod);
                let ul = if lambda_prime <= 0.0 {
                    samp.mag_filter == VK_FILTER_LINEAR
                } else {
                    samp.min_filter == VK_FILTER_LINEAR
                };
                let lod = lambda_prime.clamp(0.0, max_mip_f);
                (lod, ul)
            };

            let sample_q = |m: u32| -> [[f32; 4]; 4] {
                unsafe {
                    match (is_bgra, is_srgb) {
                        (false, false) => sample_quad_rgba8_level_soa::<false, false>(
                            img, samp, m, qlayer, &u, &v, use_linear,
                        ),
                        (true, false) => sample_quad_rgba8_level_soa::<true, false>(
                            img, samp, m, qlayer, &u, &v, use_linear,
                        ),
                        (false, true) => sample_quad_rgba8_level_soa::<false, true>(
                            img, samp, m, qlayer, &u, &v, use_linear,
                        ),
                        (true, true) => sample_quad_rgba8_level_soa::<true, true>(
                            img, samp, m, qlayer, &u, &v, use_linear,
                        ),
                    }
                }
            };

            let q_soa = if max_mip_idx == 0 || samp.mipmap_mode != VK_SAMPLER_MIPMAP_MODE_LINEAR {
                let m = nearest_mip_from_lod(lod, max_mip_idx);
                sample_q(m)
            } else {
                let (m0, m1, frac) = trilinear_mip_pair(lod, max_mip_idx);
                if m0 == m1 {
                    sample_q(m0)
                } else {
                    let c0 = sample_q(m0);
                    let c1 = sample_q(m1);
                    lerp_soa_quad(&c0, &c1, frac)
                }
            };
            store_soa_quad(out_rgba4, &q_soa);
            return;
        }

        if (img.chroma_flags & IMG_CHROMA_UNCACHED_RO) == 0 {
            let sample_one = |m: u32, layer: u32, lu: f32, lv: f32, ul: bool| -> [f32; 4] {
                unsafe {
                    match (is_bgra, is_srgb) {
                        (false, false) => {
                            sample_level_rgba8_fast::<false, false>(img, samp, m, layer, lu, lv, ul)
                        }
                        (true, false) => {
                            sample_level_rgba8_fast::<true, false>(img, samp, m, layer, lu, lv, ul)
                        }
                        (false, true) => {
                            sample_level_rgba8_fast::<false, true>(img, samp, m, layer, lu, lv, ul)
                        }
                        (true, true) => {
                            sample_level_rgba8_fast::<true, true>(img, samp, m, layer, lu, lv, ul)
                        }
                    }
                }
            };

            for lane in 0..4 {
                let raw_lod = if is_explicit && !has_grad {
                    // Vulkan §16.7.1: explicit Lod sets lambda_base = Lod, then adds clamped mipLodBias.
                    extra[lane] + clamp_lod_bias(samp.mip_lod_bias, 0.0)
                } else {
                    let rho_x_sq = du_dx[lane] * du_dx[lane] + dv_dx[lane] * dv_dx[lane];
                    let rho_y_sq = du_dy[lane] * du_dy[lane] + dv_dy[lane] * dv_dy[lane];
                    let rho_sq = rho_x_sq.max(rho_y_sq);
                    let base_lambda = 0.5 * footprint_log2(rho_sq);
                    let bias = if has_bias { extra[lane] } else { 0.0 };
                    base_lambda + clamp_lod_bias(samp.mip_lod_bias, bias)
                };
                let eff_min_lod = if has_min_lod {
                    samp_min_lod.max(min_lod_op[lane])
                } else {
                    samp_min_lod
                };
                let eff_max_lod = samp_max_lod.max(eff_min_lod);
                let lambda_prime = raw_lod.clamp(eff_min_lod, eff_max_lod);
                let use_linear = if lambda_prime <= 0.0 {
                    samp.mag_filter == VK_FILTER_LINEAR
                } else {
                    samp.min_filter == VK_FILTER_LINEAR
                };
                let lod = lambda_prime.clamp(0.0, max_mip_f);
                let rgba = if max_mip_idx == 0 || samp.mipmap_mode != VK_SAMPLER_MIPMAP_MODE_LINEAR
                {
                    let m = nearest_mip_from_lod(lod, max_mip_idx);
                    sample_one(m, layers[lane], u[lane], v[lane], use_linear)
                } else {
                    let (m0, m1, frac) = trilinear_mip_pair(lod, max_mip_idx);
                    if m0 == m1 {
                        sample_one(m0, layers[lane], u[lane], v[lane], use_linear)
                    } else {
                        let c0 = sample_one(m0, layers[lane], u[lane], v[lane], use_linear);
                        let c1 = sample_one(m1, layers[lane], u[lane], v[lane], use_linear);
                        lerp4(c0, c1, frac)
                    }
                };
                unsafe {
                    *out_rgba4.add(lane) = rgba[0];
                    *out_rgba4.add(1 * 4 + lane) = rgba[1];
                    *out_rgba4.add(2 * 4 + lane) = rgba[2];
                    *out_rgba4.add(3 * 4 + lane) = rgba[3];
                }
            }
            return;
        }
    }

    let use_ycbcr = samp.ycbcr_enable != 0
        || img.layout_kind == IMG_LAYOUT_YCBCR_MULTIPLANE
        || img.layout_kind == IMG_LAYOUT_YCBCR_PACKED422;
    let use_aniso = samp.anisotropy_enable != 0
        && samp.max_anisotropy > 1.0
        && !is_1d
        && !is_3d
        && !is_cube
        && !use_ycbcr
        && (!is_explicit || has_grad);

    // Fast compressed 2D block-cached path for ASTC sRGB (<= 8x8) and ETC2 8-bit textures.
    let fast_compressed_8bit = !is_3d
        && !is_1d
        && !is_cube
        && !is_dref
        && !has_offset
        && !has_grad
        && !has_bias
        && !has_min_lod
        && !is_explicit
        && !use_aniso
        && !use_ycbcr
        && samp.unnormalized == 0
        && img.samples <= 1
        && (img.aspect_mask as u32 & VK_IMAGE_ASPECT_STENCIL_BIT) == 0
        && is_identity_swizzle(img.swizzle)
        && !img.ptr.is_null()
        && samp.address_u != VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
        && samp.address_v != VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
        && (!is_arrayed
            && (!is_cube
                || (layers[0] == layers[1] && layers[0] == layers[2] && layers[0] == layers[3])))
        && ((img.layout_kind == IMG_LAYOUT_ASTC_LDR
            && (crate::astc::is_astc_srgb_le8_format(img.format)
                || crate::astc::is_astc_unorm_format(img.format)))
            || (img.layout_kind == IMG_LAYOUT_ETC2_EAC
                && crate::etc2::is_etc2_8bit_format(img.format))
            || (img.layout_kind == IMG_LAYOUT_BC && crate::bc::is_bc_8bit_format(img.format)));

    if fast_compressed_8bit {
        let is_astc = img.layout_kind == IMG_LAYOUT_ASTC_LDR;
        let is_bc = img.layout_kind == IMG_LAYOUT_BC;
        let is_srgb = if is_astc {
            crate::astc::is_astc_srgb_le8_format(img.format)
        } else if is_bc {
            crate::bc::is_bc_srgb_format(img.format)
        } else {
            crate::etc2::is_etc2_srgb_format(img.format)
        };
        let qlayer = layers[0];
        let (lod, use_linear) = if max_mip_idx == 0 && samp.min_filter == samp.mag_filter {
            (0.0f32, samp.mag_filter == VK_FILTER_LINEAR)
        } else {
            let rho_x_sq = du_dx[0] * du_dx[0] + dv_dx[0] * dv_dx[0];
            let rho_y_sq = du_dy[0] * du_dy[0] + dv_dy[0] * dv_dy[0];
            let rho_sq = rho_x_sq.max(rho_y_sq);
            let base_lambda = 0.5 * footprint_log2(rho_sq);
            let lambda_prime = (base_lambda + clamp_lod_bias(samp.mip_lod_bias, 0.0))
                .clamp(samp_min_lod, samp_max_lod);
            let ul = if lambda_prime <= 0.0 {
                samp.mag_filter == VK_FILTER_LINEAR
            } else {
                samp.min_filter == VK_FILTER_LINEAR
            };
            let lod = lambda_prime.clamp(0.0, max_mip_f);
            (lod, ul)
        };
        let sample_cq = |m: u32| -> [[f32; 4]; 4] {
            unsafe {
                match (is_astc, is_bc, is_srgb) {
                    (true, _, true) => {
                        sample_quad_compressed_8bit_soa::<COMPRESSED_CODEC_ASTC, true>(
                            img, samp, m, qlayer, &u, &v, use_linear,
                        )
                    }
                    (true, _, false) => {
                        sample_quad_astc_unorm_soa(img, samp, m, qlayer, &u, &v, use_linear)
                    }
                    (false, true, false) => {
                        sample_quad_compressed_8bit_soa::<COMPRESSED_CODEC_BC, false>(
                            img, samp, m, qlayer, &u, &v, use_linear,
                        )
                    }
                    (false, true, true) => {
                        sample_quad_compressed_8bit_soa::<COMPRESSED_CODEC_BC, true>(
                            img, samp, m, qlayer, &u, &v, use_linear,
                        )
                    }
                    (false, false, false) => {
                        sample_quad_compressed_8bit_soa::<COMPRESSED_CODEC_ETC2, false>(
                            img, samp, m, qlayer, &u, &v, use_linear,
                        )
                    }
                    (false, false, true) => {
                        sample_quad_compressed_8bit_soa::<COMPRESSED_CODEC_ETC2, true>(
                            img, samp, m, qlayer, &u, &v, use_linear,
                        )
                    }
                }
            }
        };
        let q_soa = if max_mip_idx == 0 || samp.mipmap_mode != VK_SAMPLER_MIPMAP_MODE_LINEAR {
            let m = nearest_mip_from_lod(lod, max_mip_idx);
            sample_cq(m)
        } else {
            let (m0, m1, frac) = trilinear_mip_pair(lod, max_mip_idx);
            if m0 == m1 {
                sample_cq(m0)
            } else {
                let c0 = sample_cq(m0);
                let c1 = sample_cq(m1);
                lerp_soa_quad(&c0, &c1, frac)
            }
        };
        store_soa_quad(out_rgba4, &q_soa);
        return;
    }

    // Fast anisotropic RGBA8/BGRA8 path (hoisted mip + SSE2 prepared bilinear loop).
    let fast_rgba8_aniso = use_aniso
        && !is_dref
        && !has_offset
        && samp.unnormalized == 0
        && img.layout_kind == IMG_LAYOUT_LINEAR
        && img.bpp == 4
        && img.samples <= 1
        && (img.aspect_mask as u32 & VK_IMAGE_ASPECT_STENCIL_BIT) == 0
        && img.plane0_pixel_stride <= img.bpp
        && (img.chroma_flags & IMG_CHROMA_UNCACHED_RO) == 0
        && is_identity_swizzle(img.swizzle)
        && !img.ptr.is_null()
        && samp.address_u != VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
        && samp.address_v != VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
        && matches!(
            img.format,
            VK_FORMAT_R8G8B8A8_UNORM
                | VK_FORMAT_A8B8G8R8_UNORM_PACK32
                | VK_FORMAT_B8G8R8A8_UNORM
                | VK_FORMAT_R8G8B8A8_SRGB
                | VK_FORMAT_A8B8G8R8_SRGB_PACK32
                | VK_FORMAT_B8G8R8A8_SRGB
        );

    if fast_rgba8_aniso {
        let is_bgra = matches!(
            img.format,
            VK_FORMAT_B8G8R8A8_UNORM | VK_FORMAT_B8G8R8A8_SRGB
        );
        let is_srgb = matches!(
            img.format,
            VK_FORMAT_R8G8B8A8_SRGB | VK_FORMAT_A8B8G8R8_SRGB_PACK32 | VK_FORMAT_B8G8R8A8_SRGB
        );
        let max_aniso = samp.max_anisotropy.clamp(1.0, 16.0);
        let inv_w = 1.0 / base_w.max(1.0);
        let inv_h = 1.0 / base_h.max(1.0);
        for lane in 0..4 {
            let px = (du_dx[lane] * du_dx[lane] + dv_dx[lane] * dv_dx[lane]).sqrt();
            let py = (du_dy[lane] * du_dy[lane] + dv_dy[lane] * dv_dy[lane]).sqrt();
            let p_max = px.max(py);
            let p_min = px.min(py);
            let eta = aniso_ratio(p_max, p_min, max_aniso);
            let aniso_n = (fast_ceil_i32(eta).max(1) as u32).min(16);
            let (ax_u, ax_v) = if px >= py {
                (du_dx[lane] * inv_w, dv_dx[lane] * inv_h)
            } else {
                (du_dy[lane] * inv_w, dv_dy[lane] * inv_h)
            };
            let rho = p_max / eta.max(1.0);
            let base_lambda = footprint_log2(rho);
            let bias = if has_bias { extra[lane] } else { 0.0 };
            let raw_lod = base_lambda + clamp_lod_bias(samp.mip_lod_bias, bias);
            let eff_min_lod = if has_min_lod {
                samp_min_lod.max(min_lod_op[lane])
            } else {
                samp_min_lod
            };
            let eff_max_lod = samp_max_lod.max(eff_min_lod);
            let lambda_prime = raw_lod.clamp(eff_min_lod, eff_max_lod);
            let use_linear = if lambda_prime <= 0.0 {
                samp.mag_filter == VK_FILTER_LINEAR
            } else {
                samp.min_filter == VK_FILTER_LINEAR
            };
            let lod = lambda_prime.clamp(0.0, max_mip_f);
            let rgba = unsafe {
                match (is_bgra, is_srgb) {
                    (false, false) => sample_lane_rgba8_aniso_fast::<false, false>(
                        img,
                        samp,
                        layers[lane],
                        u[lane],
                        v[lane],
                        ax_u,
                        ax_v,
                        aniso_n,
                        lod,
                        use_linear,
                        max_mip_idx,
                    ),
                    (true, false) => sample_lane_rgba8_aniso_fast::<true, false>(
                        img,
                        samp,
                        layers[lane],
                        u[lane],
                        v[lane],
                        ax_u,
                        ax_v,
                        aniso_n,
                        lod,
                        use_linear,
                        max_mip_idx,
                    ),
                    (false, true) => sample_lane_rgba8_aniso_fast::<false, true>(
                        img,
                        samp,
                        layers[lane],
                        u[lane],
                        v[lane],
                        ax_u,
                        ax_v,
                        aniso_n,
                        lod,
                        use_linear,
                        max_mip_idx,
                    ),
                    (true, true) => sample_lane_rgba8_aniso_fast::<true, true>(
                        img,
                        samp,
                        layers[lane],
                        u[lane],
                        v[lane],
                        ax_u,
                        ax_v,
                        aniso_n,
                        lod,
                        use_linear,
                        max_mip_idx,
                    ),
                }
            };
            unsafe {
                *out_rgba4.add(lane) = rgba[0];
                *out_rgba4.add(1 * 4 + lane) = rgba[1];
                *out_rgba4.add(2 * 4 + lane) = rgba[2];
                *out_rgba4.add(3 * 4 + lane) = rgba[3];
            }
        }
        return;
    }

    for lane in 0..4 {
        let (ox, oy, oz) = (ox4[lane], oy4[lane], oz4[lane]);
        let lane_bias = if has_bias {
            if is_dref {
                dref_aux[lane]
            } else {
                extra[lane]
            }
        } else {
            0.0
        };
        let mut aniso_n = 1u32;
        let mut aniso_axis = (0.0f32, 0.0f32);
        let raw_lod = if is_explicit && !has_grad {
            let explicit_lod = if is_dref {
                if is_cube && is_arrayed {
                    dref_aux[lane]
                } else {
                    aux_lod_or_layer[lane]
                }
            } else {
                extra[lane]
            };
            // Vulkan §16.7.1: explicit Lod sets lambda_base = Lod, then adds clamped mipLodBias.
            explicit_lod + clamp_lod_bias(samp.mip_lod_bias, 0.0)
        } else if use_aniso {
            let px = (du_dx[lane] * du_dx[lane] + dv_dx[lane] * dv_dx[lane]).sqrt();
            let py = (du_dy[lane] * du_dy[lane] + dv_dy[lane] * dv_dy[lane]).sqrt();
            let p_max = px.max(py);
            let p_min = px.min(py);
            let max_aniso = samp.max_anisotropy.clamp(1.0, 16.0);
            let eta = aniso_ratio(p_max, p_min, max_aniso);
            aniso_n = (fast_ceil_i32(eta).max(1) as u32).min(16);
            aniso_axis = if px >= py {
                (du_dx[lane] / base_w, dv_dx[lane] / base_h)
            } else {
                (du_dy[lane] / base_w, dv_dy[lane] / base_h)
            };
            let rho = p_max / eta.max(1.0);
            let base_lambda = footprint_log2(rho);
            base_lambda + clamp_lod_bias(samp.mip_lod_bias, lane_bias)
        } else {
            let rho_x_sq =
                du_dx[lane] * du_dx[lane] + dv_dx[lane] * dv_dx[lane] + dw_dx[lane] * dw_dx[lane];
            let rho_y_sq =
                du_dy[lane] * du_dy[lane] + dv_dy[lane] * dv_dy[lane] + dw_dy[lane] * dw_dy[lane];
            let rho_sq = rho_x_sq.max(rho_y_sq);
            let base_lambda = 0.5 * footprint_log2(rho_sq);
            base_lambda + clamp_lod_bias(samp.mip_lod_bias, lane_bias)
        };
        let eff_min_lod = if has_min_lod {
            samp_min_lod.max(min_lod_op[lane])
        } else {
            samp_min_lod
        };
        let eff_max_lod = samp_max_lod.max(eff_min_lod);
        let lambda_prime = raw_lod.clamp(eff_min_lod, eff_max_lod);
        let dref = if is_dref { Some(extra[lane]) } else { None };
        let use_linear = if lambda_prime <= 0.0 {
            samp.mag_filter == VK_FILTER_LINEAR
        } else {
            samp.min_filter == VK_FILTER_LINEAR
        };
        let lod = lambda_prime.clamp(0.0, max_mip_f);

        let sample_mip_uv = |m: u32, lu: f32, lv: f32| -> [f32; 4] {
            unsafe {
                if use_ycbcr {
                    let read_fn = get_texel_read_fn(img);
                    let is_int = is_integer_image(img);
                    let eff_mip = (img.base_mip as u32 + m).min((MAX_MIP_LEVELS - 1) as u32);
                    let mw = mip_dim(img.width, eff_mip) as i32;
                    let mh = mip_dim(img.height, eff_mip) as i32;
                    crate::ycbcr::sample_ycbcr_2d(
                        img,
                        samp,
                        m,
                        layers[lane],
                        lu,
                        lv,
                        ox,
                        oy,
                        use_linear,
                        |ix, iy| {
                            let wx = wrap_texel_coord(ix, mw, samp.address_u);
                            let wy = wrap_texel_coord(iy, mh, samp.address_v);
                            match (wx, wy) {
                                (Some(x), Some(y)) => read_texel_with_fn(
                                    img,
                                    read_fn,
                                    is_int,
                                    m,
                                    layers[lane],
                                    x,
                                    y,
                                    0,
                                ),
                                _ => border_color_for_image(img, samp),
                            }
                        },
                    )
                } else if is_3d {
                    sample_level_3d(img, samp, m, lu, lv, w_coord[lane], ox, oy, oz, use_linear)
                } else if is_cube {
                    sample_level_cube_seamless(img, samp, m, layers[lane], lu, lv, use_linear, dref)
                } else {
                    sample_level_2d(
                        img,
                        samp,
                        m,
                        layers[lane],
                        lu,
                        lv,
                        ox,
                        oy,
                        use_linear,
                        dref,
                        is_1d,
                    )
                }
            }
        };

        let sample_uv = |lu: f32, lv: f32| -> [f32; 4] {
            if max_mip_idx == 0 || samp.mipmap_mode != VK_SAMPLER_MIPMAP_MODE_LINEAR {
                let m = nearest_mip_from_lod(lod, max_mip_idx);
                sample_mip_uv(m, lu, lv)
            } else {
                let (m0, m1, frac) = trilinear_mip_pair(lod, max_mip_idx);
                if m0 == m1 {
                    sample_mip_uv(m0, lu, lv)
                } else {
                    lerp4(sample_mip_uv(m0, lu, lv), sample_mip_uv(m1, lu, lv), frac)
                }
            }
        };

        let rgba = if aniso_n > 1 {
            let inv_n = 1.0 / (aniso_n as f32);
            let mut acc = [0.0f32; 4];
            for i in 0..aniso_n {
                let t = (i as f32 + 0.5) * inv_n - 0.5;
                let s = sample_uv(u[lane] + t * aniso_axis.0, v[lane] + t * aniso_axis.1);
                acc[0] += s[0];
                acc[1] += s[1];
                acc[2] += s[2];
                acc[3] += s[3];
            }
            [
                acc[0] * inv_n,
                acc[1] * inv_n,
                acc[2] * inv_n,
                acc[3] * inv_n,
            ]
        } else {
            sample_uv(u[lane], v[lane])
        };

        unsafe {
            *out_rgba4.add(lane) = rgba[0];
            *out_rgba4.add(1 * 4 + lane) = rgba[1];
            *out_rgba4.add(2 * 4 + lane) = rgba[2];
            *out_rgba4.add(3 * 4 + lane) = rgba[3];
        }
    }
}

/// 4-lane `OpImageGather` / `OpImageDrefGather` returning `[c01, c11, c10, c00]`
/// for the requested component (`comp_or_dref` = component 0..3 or Dref compare).
pub extern "C" fn vrooom_image_gather_quad(
    desc: *const DescriptorTable,
    img_sb: u32,
    samp_sb: u32,
    u4: *const f32,
    v4: *const f32,
    extra4: *const f32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    let Some((img, samp)) = lookup_img_samp(desc, img_sb, samp_sb) else {
        unsafe {
            for i in 0..16 {
                *out_rgba4.add(i) = 0.0;
            }
        }
        return;
    };
    image_gather_quad_resolved(img, samp, u4, v4, extra4, flags, out_rgba4);
}

pub unsafe extern "C" fn vrooom_image_gather_quad_ptr(
    img: *const DescriptorImageBinding,
    samp: *const DescriptorSamplerBinding,
    u4: *const f32,
    v4: *const f32,
    extra4: *const f32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    if out_rgba4.is_null() {
        return;
    }
    if img.is_null() || samp.is_null() || (*img).ptr.is_null() {
        core::ptr::write_bytes(out_rgba4, 0, 16);
        return;
    }
    image_gather_quad_resolved(&*img, &*samp, u4, v4, extra4, flags, out_rgba4);
}

#[inline]
pub(super) fn image_gather_quad_resolved(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    u4: *const f32,
    v4: *const f32,
    extra4: *const f32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    let u_in = unsafe { core::slice::from_raw_parts(u4, 4) };
    let v_in = unsafe { core::slice::from_raw_parts(v4, 4) };
    let extra = if extra4.is_null() {
        &[0.0f32; 4][..]
    } else {
        unsafe { core::slice::from_raw_parts(extra4, 4) }
    };
    let is_dref = (flags & SAMPLE_FLAG_DREF) != 0;
    let is_arrayed = (flags & SAMPLE_FLAG_ARRAYED) != 0;
    let is_cube = (flags & SAMPLE_FLAG_DIM_CUBE) != 0
        || img.view_type == VK_IMAGE_VIEW_TYPE_CUBE
        || img.view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
    let has_offset = (flags & SAMPLE_FLAG_CONST_OFFSET) != 0;
    let has_dyn_offset = (flags & SAMPLE_FLAG_DYN_OFFSET) != 0;
    let has_const_offsets = (flags & SAMPLE_FLAG_CONST_OFFSETS) != 0;
    let has_dyn_comp = !is_dref && (flags & SAMPLE_FLAG_DYN_COMP) != 0;
    let (const_ox, const_oy) = if has_offset {
        (
            ((flags >> 16) & 0xFF) as i8 as i32,
            ((flags >> 24) & 0xFF) as i8 as i32,
        )
    } else {
        (0, 0)
    };
    // Component index is passed in bits 12..14 of flags when !is_dref && !has_dyn_comp
    let const_comp = ((flags >> 12) & 3) as usize;

    let mut w_coord = [0.0f32; 4];
    let mut arr_coord = [0.0f32; 4];
    let mut dyn_ox = [0i32; 4];
    let mut dyn_oy = [0i32; 4];
    let mut const_offsets = [(0i32, 0i32); 4];
    unsafe {
        if is_arrayed || is_cube {
            for l in 0..4 {
                w_coord[l] = *out_rgba4.add(l);
            }
        }
        if is_cube && is_arrayed {
            for l in 0..4 {
                arr_coord[l] = *out_rgba4.add(4 + l);
            }
        }
        if has_dyn_offset {
            let p_i32 = out_rgba4 as *const i32;
            for l in 0..4 {
                dyn_ox[l] = *p_i32.add(8 + l);
                dyn_oy[l] = *p_i32.add(12 + l);
            }
        } else if has_const_offsets {
            let p_i32 = out_rgba4 as *const i32;
            for k in 0..4 {
                const_offsets[k] = (*p_i32.add(8 + k * 2), *p_i32.add(8 + k * 2 + 1));
            }
        }
    }

    let max_layer = (img.layer_count as u32).max(1) - 1;
    let mw = mip_dim(img.width, img.base_mip as u32) as i32;
    let mh = mip_dim(img.height, img.base_mip as u32) as i32;

    // Fast path for linear 2D CLAMP_TO_EDGE gather on R8_UNORM / R16G16_SFLOAT / RGBA8 / BGRA8
    // (eliminates 16 indirect `read_fn` calls + wrap switches per quad in XeGTAO SSAO & filters!).
    if !is_cube
        && !is_arrayed
        && !is_dref
        && !has_const_offsets
        && !has_dyn_offset
        && !has_dyn_comp
        && img.layout_kind == IMG_LAYOUT_LINEAR
        && img.plane0_pixel_stride <= img.bpp
        && (img.chroma_flags & IMG_CHROMA_UNCACHED_RO) == 0
        && samp.unnormalized == 0
        && samp.address_u == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
        && samp.address_v == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
        && is_identity_swizzle(img.swizzle)
        && !img.ptr.is_null()
        && mw > 0
        && mh > 0
        && matches!(
            img.format,
            VK_FORMAT_R8_UNORM
                | VK_FORMAT_R16G16_SFLOAT
                | VK_FORMAT_R8G8B8A8_UNORM
                | VK_FORMAT_A8B8G8R8_UNORM_PACK32
                | VK_FORMAT_B8G8R8A8_UNORM
        )
    {
        let rel_mip = (img.base_mip as u32).min((MAX_MIP_LEVELS - 1) as u32);
        let stride = img.mip_stride(rel_mip) as usize;
        let bpp = img.bpp as usize;
        let base_off_u64 = (img.base_layer as u64)
            .saturating_mul(img.layer_stride)
            .saturating_add(img.mip_offset(rel_mip));
        let plane_end = base_off_u64
            .saturating_add(((mh - 1) as u64).saturating_mul(stride as u64))
            .saturating_add((mw as u64).saturating_mul(bpp as u64));
        if plane_end <= img.size {
            crate::hist::record_img_op(
                crate::hist::ImgOpKind::Gather,
                crate::hist::ImgOpPath::QuadFast,
                img,
                false,
                4,
            );
            let base_ptr = unsafe { img.ptr.add(base_off_u64 as usize) };
            let mw_f = mw as f32;
            let mh_f = mh as f32;
            let max_x = mw - 1;
            let max_y = mh - 1;
            let ox = if has_offset { const_ox } else { 0 };
            let oy = if has_offset { const_oy } else { 0 };
            unsafe {
                match img.format {
                    VK_FORMAT_R8_UNORM if bpp == 1 => {
                        const INV255: f32 = 1.0 / 255.0;
                        if const_comp == 0 {
                            for lane in 0..4 {
                                let x0 = fast_floor_i32(u_in[lane] * mw_f - 0.5).saturating_add(ox);
                                let y0 = fast_floor_i32(v_in[lane] * mh_f - 0.5).saturating_add(oy);
                                let cx0 = x0.clamp(0, max_x) as usize;
                                let cx1 = x0.saturating_add(1).clamp(0, max_x) as usize;
                                let cy0 = y0.clamp(0, max_y) as usize;
                                let cy1 = y0.saturating_add(1).clamp(0, max_y) as usize;
                                let r0 = base_ptr.add(cy0 * stride);
                                let r1 = base_ptr.add(cy1 * stride);
                                *out_rgba4.add(lane) = (*r1.add(cx0)) as f32 * INV255;
                                *out_rgba4.add(1 * 4 + lane) = (*r1.add(cx1)) as f32 * INV255;
                                *out_rgba4.add(2 * 4 + lane) = (*r0.add(cx1)) as f32 * INV255;
                                *out_rgba4.add(3 * 4 + lane) = (*r0.add(cx0)) as f32 * INV255;
                            }
                        } else {
                            let val = if const_comp == 3 { 1.0 } else { 0.0 };
                            for i in 0..16 {
                                *out_rgba4.add(i) = val;
                            }
                        }
                        return;
                    }
                    VK_FORMAT_R16G16_SFLOAT if bpp == 4 => {
                        if const_comp <= 1 {
                            let byte_off = const_comp * 2;
                            for lane in 0..4 {
                                let x0 = fast_floor_i32(u_in[lane] * mw_f - 0.5).saturating_add(ox);
                                let y0 = fast_floor_i32(v_in[lane] * mh_f - 0.5).saturating_add(oy);
                                let cx0 = x0.clamp(0, max_x) as usize;
                                let cx1 = x0.saturating_add(1).clamp(0, max_x) as usize;
                                let cy0 = y0.clamp(0, max_y) as usize;
                                let cy1 = y0.saturating_add(1).clamp(0, max_y) as usize;
                                let r0 = base_ptr.add(cy0 * stride + byte_off);
                                let r1 = base_ptr.add(cy1 * stride + byte_off);
                                let h00 = core::ptr::read_unaligned(r1.add(cx0 * 4) as *const u16);
                                let h10 = core::ptr::read_unaligned(r1.add(cx1 * 4) as *const u16);
                                let h11 = core::ptr::read_unaligned(r0.add(cx1 * 4) as *const u16);
                                let h01 = core::ptr::read_unaligned(r0.add(cx0 * 4) as *const u16);
                                *out_rgba4.add(lane) = f16_to_f32_bits(h00);
                                *out_rgba4.add(1 * 4 + lane) = f16_to_f32_bits(h10);
                                *out_rgba4.add(2 * 4 + lane) = f16_to_f32_bits(h11);
                                *out_rgba4.add(3 * 4 + lane) = f16_to_f32_bits(h01);
                            }
                        } else {
                            let val = if const_comp == 3 { 1.0 } else { 0.0 };
                            for i in 0..16 {
                                *out_rgba4.add(i) = val;
                            }
                        }
                        return;
                    }
                    VK_FORMAT_R8G8B8A8_UNORM
                    | VK_FORMAT_A8B8G8R8_UNORM_PACK32
                    | VK_FORMAT_B8G8R8A8_UNORM
                        if bpp == 4 =>
                    {
                        const INV255: f32 = 1.0 / 255.0;
                        let byte_off = if img.format == VK_FORMAT_B8G8R8A8_UNORM {
                            match const_comp {
                                0 => 2,
                                1 => 1,
                                2 => 0,
                                _ => 3,
                            }
                        } else {
                            const_comp
                        };
                        for lane in 0..4 {
                            let x0 = fast_floor_i32(u_in[lane] * mw_f - 0.5).saturating_add(ox);
                            let y0 = fast_floor_i32(v_in[lane] * mh_f - 0.5).saturating_add(oy);
                            let cx0 = x0.clamp(0, max_x) as usize;
                            let cx1 = x0.saturating_add(1).clamp(0, max_x) as usize;
                            let cy0 = y0.clamp(0, max_y) as usize;
                            let cy1 = y0.saturating_add(1).clamp(0, max_y) as usize;
                            let r0 = base_ptr.add(cy0 * stride + byte_off);
                            let r1 = base_ptr.add(cy1 * stride + byte_off);
                            *out_rgba4.add(lane) = (*r1.add(cx0 * 4)) as f32 * INV255;
                            *out_rgba4.add(1 * 4 + lane) = (*r1.add(cx1 * 4)) as f32 * INV255;
                            *out_rgba4.add(2 * 4 + lane) = (*r0.add(cx1 * 4)) as f32 * INV255;
                            *out_rgba4.add(3 * 4 + lane) = (*r0.add(cx0 * 4)) as f32 * INV255;
                        }
                        return;
                    }
                    _ => {}
                }
            }
        }
    }

    crate::hist::record_img_op(
        crate::hist::ImgOpKind::Gather,
        crate::hist::ImgOpPath::Generic,
        img,
        false,
        4,
    );
    let border = border_color_for_image(img, samp);
    let read_fn = get_texel_read_fn(img);
    let is_int = is_integer_image(img);

    for lane in 0..4 {
        let comp = if has_dyn_comp {
            (extra[lane].to_bits() & 3) as usize
        } else {
            const_comp
        };
        let max_cube = (img.layer_count / 6).saturating_sub(1);
        let (u, v, layer) = if is_cube {
            let (face, cu, cv) = cube_dir_to_face_uv(u_in[lane], v_in[lane], w_coord[lane]);
            let arr = if is_arrayed {
                (arr_coord[lane] + 0.5).floor().clamp(0.0, max_cube as f32) as u32
            } else {
                0
            };
            (
                cu,
                cv,
                arr.saturating_mul(6).saturating_add(face).min(max_layer),
            )
        } else {
            let lyr = if is_arrayed {
                w_coord[lane].round().clamp(0.0, max_layer as f32) as u32
            } else {
                0
            };
            (u_in[lane], v_in[lane], lyr)
        };

        let (ox, oy) = if has_dyn_offset {
            (dyn_ox[lane], dyn_oy[lane])
        } else if has_offset {
            (const_ox, const_oy)
        } else {
            (0, 0)
        };

        let fu = if samp.unnormalized != 0 {
            u
        } else {
            u * (mw as f32)
        };
        let fv = if samp.unnormalized != 0 {
            v
        } else {
            v * (mh as f32)
        };
        let x0 = (fu - 0.5).floor() as i32;
        let y0 = (fv - 0.5).floor() as i32;
        let addr_u = samp.address_u;
        let addr_v = samp.address_v;

        let eval_texel = |c: [f32; 4]| -> f32 {
            if is_dref {
                let ref_c = clamp_dref_for_format(img.format, extra[lane]);
                if samp.compare_enable != 0 {
                    compare_f32(samp.compare_op, ref_c, c[0])
                } else {
                    compare_f32(3, ref_c, c[0])
                }
            } else {
                c[comp]
            }
        };

        let tap = |ix: i32, iy: i32| -> f32 {
            let wx = wrap_texel_coord(ix, mw, addr_u);
            let wy = wrap_texel_coord(iy, mh, addr_v);
            let c = match (wx, wy) {
                (Some(x), Some(y)) => unsafe {
                    read_texel_with_fn(img, read_fn, is_int, 0, layer, x, y, 0)
                },
                _ => border,
            };
            eval_texel(c)
        };

        // Vulkan spec order:
        // - With ConstOffsets: R=(x0+off[0]), G=(x0+off[1]), B=(x0+off[2]), A=(x0+off[3])
        // - Otherwise:         R=(x0+ox,y0+oy+1), G=(x0+ox+1,y0+oy+1), B=(x0+ox+1,y0+oy), A=(x0+ox,y0+oy)
        unsafe {
            if is_cube {
                let face = layer % 6;
                let cube_base = layer - face;
                let size = mw.min(mh);
                let coords = if has_const_offsets {
                    [
                        (
                            x0.saturating_add(const_offsets[0].0),
                            y0.saturating_add(const_offsets[0].1),
                        ),
                        (
                            x0.saturating_add(const_offsets[1].0),
                            y0.saturating_add(const_offsets[1].1),
                        ),
                        (
                            x0.saturating_add(const_offsets[2].0),
                            y0.saturating_add(const_offsets[2].1),
                        ),
                        (
                            x0.saturating_add(const_offsets[3].0),
                            y0.saturating_add(const_offsets[3].1),
                        ),
                    ]
                } else {
                    let gx0 = x0.saturating_add(ox);
                    let gy0 = y0.saturating_add(oy);
                    let gx1 = gx0.saturating_add(1);
                    let gy1 = gy0.saturating_add(1);
                    [(gx0, gy1), (gx1, gy1), (gx1, gy0), (gx0, gy0)]
                };
                let mut vals = [0.0f32; 4];
                let mut corner_idx = usize::MAX;
                for (k, &(ix, iy)) in coords.iter().enumerate() {
                    if let Some((rf, rx, ry)) = remap_cube_edge_coords(face, ix, iy, size) {
                        let lyr = (cube_base + rf).min(max_layer);
                        let c = read_texel_with_fn(img, read_fn, is_int, 0, lyr, rx, ry, 0);
                        vals[k] = eval_texel(c);
                    } else {
                        corner_idx = k;
                    }
                }
                if corner_idx < 4 && is_int && !is_dref {
                    // Integer texels travel as raw bits in f32 lanes. Widen before
                    // averaging the three incident faces (the missing tap is zero).
                    let signed = vrooom_vk::formats::format_info(img.format).is_some_and(|info| {
                        info.components[0].numeric == vrooom_vk::formats::NumericFormat::SInt
                    });
                    let sum: i64 = vals
                        .iter()
                        .map(|v| {
                            if signed {
                                i64::from(v.to_bits() as i32)
                            } else {
                                i64::from(v.to_bits())
                            }
                        })
                        .sum();
                    vals[corner_idx] = f32::from_bits((sum / 3) as u32);
                } else if corner_idx < 4 {
                    let mut sum = 0.0f32;
                    for (k, &v) in vals.iter().enumerate() {
                        if k != corner_idx {
                            sum += v;
                        }
                    }
                    vals[corner_idx] = sum * (1.0 / 3.0);
                }
                for k in 0..4 {
                    *out_rgba4.add(k * 4 + lane) = vals[k];
                }
            } else if has_const_offsets {
                *out_rgba4.add(lane) = tap(
                    x0.saturating_add(const_offsets[0].0),
                    y0.saturating_add(const_offsets[0].1),
                );
                *out_rgba4.add(1 * 4 + lane) = tap(
                    x0.saturating_add(const_offsets[1].0),
                    y0.saturating_add(const_offsets[1].1),
                );
                *out_rgba4.add(2 * 4 + lane) = tap(
                    x0.saturating_add(const_offsets[2].0),
                    y0.saturating_add(const_offsets[2].1),
                );
                *out_rgba4.add(3 * 4 + lane) = tap(
                    x0.saturating_add(const_offsets[3].0),
                    y0.saturating_add(const_offsets[3].1),
                );
            } else {
                let gx0 = x0.saturating_add(ox);
                let gy0 = y0.saturating_add(oy);
                let gx1 = gx0.saturating_add(1);
                let gy1 = gy0.saturating_add(1);
                *out_rgba4.add(lane) = tap(gx0, gy1);
                *out_rgba4.add(1 * 4 + lane) = tap(gx1, gy1);
                *out_rgba4.add(2 * 4 + lane) = tap(gx1, gy0);
                *out_rgba4.add(3 * 4 + lane) = tap(gx0, gy0);
            }
        }
    }
}

/// 4-lane `OpImageQueryLod`: writes `out[0..4] = clamped_lod`, `out[4..8] = raw_lambda`.
pub extern "C" fn vrooom_image_query_lod_quad(
    desc: *const DescriptorTable,
    img_sb: u32,
    samp_sb: u32,
    u4: *const f32,
    v4: *const f32,
    out_xy4: *mut f32,
) {
    let Some((img, samp)) = lookup_img_samp(desc, img_sb, samp_sb) else {
        unsafe {
            for i in 0..8 {
                *out_xy4.add(i) = 0.0;
            }
        }
        return;
    };
    image_query_lod_quad_resolved(img, samp, u4, v4, out_xy4);
}

pub unsafe extern "C" fn vrooom_image_query_lod_quad_ptr(
    img: *const DescriptorImageBinding,
    samp: *const DescriptorSamplerBinding,
    u4: *const f32,
    v4: *const f32,
    out_xy4: *mut f32,
) {
    if out_xy4.is_null() {
        return;
    }
    if img.is_null() || samp.is_null() || (*img).ptr.is_null() {
        core::ptr::write_bytes(out_xy4, 0, 8);
        return;
    }
    image_query_lod_quad_resolved(&*img, &*samp, u4, v4, out_xy4);
}

#[inline]
pub(super) fn image_query_lod_quad_resolved(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    u4: *const f32,
    v4: *const f32,
    out_xy4: *mut f32,
) {
    let u = unsafe { core::slice::from_raw_parts(u4, 4) };
    let v = unsafe { core::slice::from_raw_parts(v4, 4) };
    let mut w = [0.0f32; 4];
    unsafe {
        for l in 0..4 {
            w[l] = *out_xy4.add(l);
        }
    }
    let is_1d =
        img.view_type == VK_IMAGE_VIEW_TYPE_1D || img.view_type == VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    let is_3d = img.view_type == VK_IMAGE_VIEW_TYPE_3D;
    let is_cube =
        img.view_type == VK_IMAGE_VIEW_TYPE_CUBE || img.view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;

    let base_w = mip_dim(img.width, img.base_mip as u32) as f32;
    let base_h = if is_1d {
        0.0
    } else {
        mip_dim(img.height, img.base_mip as u32) as f32
    };
    let base_d = if is_3d {
        mip_dim(img.depth, img.base_mip as u32) as f32
    } else {
        0.0
    };
    let max_mip = ((img.mip_count as u32).max(1) - 1) as f32;
    let samp_min_lod = samp.min_lod;
    let samp_max_lod = samp.max_lod.max(samp_min_lod);

    let (dudx, dvdx, dwdx, dudy, dvdy, dwdy) = if is_cube {
        let mut faces = [0u32; 4];
        let mut cu = [0.0f32; 4];
        let mut cv = [0.0f32; 4];
        for l in 0..4 {
            let (face, fu, fv) = cube_dir_to_face_uv(u[l], v[l], w[l]);
            faces[l] = face;
            cu[l] = fu;
            cv[l] = fv;
        }
        let (a, b, c, d) = cube_quad_uv_derivs(faces, cu, cv, u, v, w, base_w, base_h);
        (a, b, [0.0f32; 4], c, d, [0.0f32; 4])
    } else {
        let dudx = (u[1] - u[0]) * base_w;
        let dvdx = (v[1] - v[0]) * base_h;
        let dwdx = (w[1] - w[0]) * base_d;
        let dudy = (u[2] - u[0]) * base_w;
        let dvdy = (v[2] - v[0]) * base_h;
        let dwdy = (w[2] - w[0]) * base_d;
        (
            [dudx; 4], [dvdx; 4], [dwdx; 4], [dudy; 4], [dvdy; 4], [dwdy; 4],
        )
    };

    // As in `sample_2d_quad_resolved`, only 2D views are filtered anisotropically.
    let max_aniso = if samp.anisotropy_enable != 0 && !is_1d && !is_3d && !is_cube {
        samp.max_anisotropy.clamp(1.0, 16.0)
    } else {
        1.0
    };

    for lane in 0..4 {
        let rx = dudx[lane] * dudx[lane] + dvdx[lane] * dvdx[lane] + dwdx[lane] * dwdx[lane];
        let ry = dudy[lane] * dudy[lane] + dvdy[lane] * dvdy[lane] + dwdy[lane] * dwdy[lane];
        let rho_sq = rx.max(ry);
        let raw_lambda = if rho_sq <= 0.0 {
            f32::NEG_INFINITY
        } else {
            let eta = aniso_ratio(rho_sq.sqrt(), rx.min(ry).sqrt(), max_aniso);
            0.5 * rho_sq.log2() - eta.log2() + clamp_lod_bias(samp.mip_lod_bias, 0.0)
        };
        let clamped = raw_lambda
            .clamp(samp_min_lod, samp_max_lod)
            .clamp(0.0, max_mip);
        // Vulkan Spec §16.9.2: for VK_SAMPLER_MIPMAP_MODE_NEAREST, OpImageQueryLod.x returns
        // the integer mip level `d_l = clamp(ceil(lambda_prime + 0.5) - 1, 0, max_mip)`.
        let mip_sel = if samp.mipmap_mode == 0 {
            if clamped <= 0.5 {
                0.0
            } else {
                ((clamped + 0.5).ceil() - 1.0).clamp(0.0, max_mip)
            }
        } else {
            clamped
        };
        unsafe {
            *out_xy4.add(lane) = mip_sel;
            *out_xy4.add(1 * 4 + lane) = raw_lambda;
        }
    }
}

/// 4-lane integer texel fetch (`OpImageFetch` / `OpImageRead` on 1D/2D/2DArray/3D/Buffer).
pub extern "C" fn vrooom_image_fetch_quad(
    desc: *const DescriptorTable,
    img_sb: u32,
    x4: *const i32,
    y4: *const i32,
    lod_or_layer4: *const i32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    let Some((img, _)) = lookup_img_samp(desc, img_sb, 0) else {
        unsafe {
            for i in 0..16 {
                *out_rgba4.add(i) = 0.0;
            }
        }
        return;
    };
    image_fetch_quad_resolved(img, x4, y4, lod_or_layer4, flags, out_rgba4);
}

pub unsafe extern "C" fn vrooom_image_fetch_quad_ptr(
    img: *const DescriptorImageBinding,
    x4: *const i32,
    y4: *const i32,
    lod_or_layer4: *const i32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    if out_rgba4.is_null() {
        return;
    }
    if img.is_null() || (*img).ptr.is_null() {
        core::ptr::write_bytes(out_rgba4, 0, 16);
        return;
    }
    image_fetch_quad_resolved(&*img, x4, y4, lod_or_layer4, flags, out_rgba4);
}

#[inline]
pub(super) fn image_fetch_quad_resolved(
    img: &DescriptorImageBinding,
    x4: *const i32,
    y4: *const i32,
    lod_or_layer4: *const i32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    let xs = unsafe { core::slice::from_raw_parts(x4, 4) };
    let ys = unsafe { core::slice::from_raw_parts(y4, 4) };
    let extra = if lod_or_layer4.is_null() {
        &[0i32; 4][..]
    } else {
        unsafe { core::slice::from_raw_parts(lod_or_layer4, 4) }
    };
    let has_lod = (flags & SAMPLE_FLAG_EXPLICIT_LOD) != 0;
    let has_sample = (flags & SAMPLE_FLAG_HAS_SAMPLE) != 0;
    let is_arrayed = (flags & SAMPLE_FLAG_ARRAYED) != 0;
    let is_3d = (flags & SAMPLE_FLAG_DIM_3D) != 0 || img.view_type == VK_IMAGE_VIEW_TYPE_3D;
    let is_1d = (flags & SAMPLE_FLAG_DIM_1D) != 0
        || img.view_type == VK_IMAGE_VIEW_TYPE_1D
        || img.view_type == VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    let is_buf = (flags & SAMPLE_FLAG_DIM_BUFFER) != 0 || img.view_type == VIEW_TYPE_BUFFER;

    // Fast path for 2D mip-0 `subpassLoad` / `texelFetch` (both non-arrayed and uniform-layer
    // arrayed/multiview `subpassLoad`, both 1× and uniform-sample MSAA) across common render-target,
    // OIT (`RGBA16F`, `R16F`, `R8`), and depth (`D32F`, `D32F_S8`) formats.
    let uniform_layer = if !is_arrayed {
        Some(0u32)
    } else if extra[0] >= 0
        && (extra[0] as u32) < (img.layer_count as u32).max(1)
        && extra[1] == extra[0]
        && extra[2] == extra[0]
        && extra[3] == extra[0]
    {
        Some(extra[0] as u32)
    } else {
        None
    };
    let sample_lanes = if has_sample {
        if is_arrayed {
            unsafe {
                [
                    (*out_rgba4).to_bits() as i32,
                    (*out_rgba4.add(1)).to_bits() as i32,
                    (*out_rgba4.add(2)).to_bits() as i32,
                    (*out_rgba4.add(3)).to_bits() as i32,
                ]
            }
        } else {
            [extra[0], extra[1], extra[2], extra[3]]
        }
    } else {
        [0i32; 4]
    };
    let msaa_uniform_sample = has_sample
        && img.samples > 1
        && sample_lanes[0] >= 0
        && (sample_lanes[0] as u32) < (img.samples as u32)
        && sample_lanes[1] == sample_lanes[0]
        && sample_lanes[2] == sample_lanes[0]
        && sample_lanes[3] == sample_lanes[0];
    let uniform_lod = if !has_lod {
        Some(0u32)
    } else if !has_sample {
        let lod_lanes = if is_arrayed {
            unsafe {
                [
                    (*out_rgba4).to_bits() as i32,
                    (*out_rgba4.add(1)).to_bits() as i32,
                    (*out_rgba4.add(2)).to_bits() as i32,
                    (*out_rgba4.add(3)).to_bits() as i32,
                ]
            }
        } else {
            [extra[0], extra[1], extra[2], extra[3]]
        };
        if lod_lanes[0] >= 0
            && (lod_lanes[0] as u32) < (img.mip_count as u32).max(1)
            && lod_lanes[1] == lod_lanes[0]
            && lod_lanes[2] == lod_lanes[0]
            && lod_lanes[3] == lod_lanes[0]
        {
            Some(lod_lanes[0] as u32)
        } else {
            None
        }
    } else {
        None
    };
    let stencil_only = (img.aspect_mask as u32 & VK_IMAGE_ASPECT_STENCIL_BIT) != 0
        && (img.aspect_mask as u32 & VK_IMAGE_ASPECT_DEPTH_BIT) == 0;
    if let (Some(layer_idx), Some(lod_idx)) = (uniform_layer, uniform_lod) {
        if !is_buf
            && !is_1d
            && !is_3d
            && img.layout_kind == IMG_LAYOUT_LINEAR
            && img.plane0_pixel_stride <= img.bpp
            && (img.chroma_flags & IMG_CHROMA_UNCACHED_RO) == 0
            && ((!has_sample && img.samples <= 1) || msaa_uniform_sample)
            && is_identity_swizzle(img.swizzle)
            && !img.ptr.is_null()
            && ((stencil_only
                && matches!(
                    img.format,
                    VK_FORMAT_D24_UNORM_S8_UINT | VK_FORMAT_D32_SFLOAT_S8_UINT | VK_FORMAT_S8_UINT
                ))
                || (!stencil_only
                    && matches!(
                        img.format,
                        VK_FORMAT_A2B10G10R10_UNORM_PACK32
                            | VK_FORMAT_R8G8B8A8_UNORM
                            | VK_FORMAT_A8B8G8R8_UNORM_PACK32
                            | VK_FORMAT_B8G8R8A8_UNORM
                            | VK_FORMAT_R16G16B16A16_SFLOAT
                            | VK_FORMAT_R16G16_SFLOAT
                            | VK_FORMAT_R16_SFLOAT
                            | VK_FORMAT_R16_UINT
                            | VK_FORMAT_R32_UINT
                            | VK_FORMAT_R8_UNORM
                            | VK_FORMAT_D32_SFLOAT
                            | VK_FORMAT_D32_SFLOAT_S8_UINT
                            | VK_FORMAT_D24_UNORM_S8_UINT
                            | VK_FORMAT_X8_D24_UNORM_PACK32
                    )))
        {
            let rel_mip = (img.base_mip as u32 + lod_idx).min((MAX_MIP_LEVELS - 1) as u32);
            let mw = mip_dim(img.width, rel_mip) as i32;
            let mh = mip_dim(img.height, rel_mip) as i32;
            let stride = img.mip_stride(rel_mip) as usize;
            let sample_off = if msaa_uniform_sample {
                (sample_lanes[0] as u64).saturating_mul(img.sample_stride())
            } else {
                0
            };
            let base_off_u64 = ((img.base_layer as u32 + layer_idx) as u64)
                .saturating_mul(img.layer_stride)
                .saturating_add(sample_off)
                .saturating_add(img.mip_offset(rel_mip));
            let bpp = img.bpp as usize;
            let plane_end = if mw > 0 && mh > 0 {
                base_off_u64
                    .saturating_add(((mh - 1) as u64).saturating_mul(stride as u64))
                    .saturating_add((mw as u64).saturating_mul(bpp as u64))
            } else {
                base_off_u64
            };
            if plane_end <= img.size {
                crate::hist::record_img_op(
                    crate::hist::ImgOpKind::Fetch,
                    crate::hist::ImgOpPath::QuadFast,
                    img,
                    has_lod,
                    4,
                );
                let base_ptr = unsafe { img.ptr.add(base_off_u64 as usize) };
                unsafe {
                    if stencil_only {
                        let s_off = match img.format {
                            VK_FORMAT_D16_UNORM_S8_UINT => 2usize,
                            VK_FORMAT_D24_UNORM_S8_UINT => 3usize,
                            VK_FORMAT_D32_SFLOAT_S8_UINT => 4usize,
                            _ => 0usize,
                        };
                        if bpp > s_off {
                            for lane in 0..4 {
                                let x = xs[lane];
                                let y = ys[lane];
                                let sv = if x >= 0 && x < mw && y >= 0 && y < mh {
                                    (*base_ptr
                                        .add((y as usize) * stride + (x as usize) * bpp + s_off))
                                        as u32
                                } else {
                                    0u32
                                };
                                *out_rgba4.add(lane) = f32::from_bits(sv);
                                *out_rgba4.add(4 + lane) = 0.0;
                                *out_rgba4.add(8 + lane) = 0.0;
                                *out_rgba4.add(12 + lane) = f32::from_bits(1);
                            }
                            return;
                        }
                    }
                    match img.format {
                        VK_FORMAT_R16G16B16A16_SFLOAT if bpp == 8 => {
                            for lane in 0..4 {
                                let x = xs[lane];
                                let y = ys[lane];
                                if x >= 0 && x < mw && y >= 0 && y < mh {
                                    let p = base_ptr.add((y as usize) * stride + (x as usize) * 8);
                                    let bits = core::ptr::read_unaligned(p as *const u64);
                                    if bits == 0 {
                                        *out_rgba4.add(lane) = 0.0;
                                        *out_rgba4.add(4 + lane) = 0.0;
                                        *out_rgba4.add(8 + lane) = 0.0;
                                        *out_rgba4.add(12 + lane) = 0.0;
                                    } else {
                                        *out_rgba4.add(lane) = f16_to_f32_bits(bits as u16);
                                        *out_rgba4.add(4 + lane) =
                                            f16_to_f32_bits((bits >> 16) as u16);
                                        *out_rgba4.add(8 + lane) =
                                            f16_to_f32_bits((bits >> 32) as u16);
                                        *out_rgba4.add(12 + lane) =
                                            f16_to_f32_bits((bits >> 48) as u16);
                                    }
                                } else {
                                    *out_rgba4.add(lane) = 0.0;
                                    *out_rgba4.add(4 + lane) = 0.0;
                                    *out_rgba4.add(8 + lane) = 0.0;
                                    *out_rgba4.add(12 + lane) = 0.0;
                                }
                            }
                            return;
                        }
                        VK_FORMAT_R16G16_SFLOAT if bpp == 4 => {
                            for lane in 0..4 {
                                let x = xs[lane];
                                let y = ys[lane];
                                if x >= 0 && x < mw && y >= 0 && y < mh {
                                    let bits = core::ptr::read_unaligned(
                                        base_ptr.add((y as usize) * stride + (x as usize) * 4)
                                            as *const u32,
                                    );
                                    *out_rgba4.add(lane) = f16_to_f32_bits(bits as u16);
                                    *out_rgba4.add(4 + lane) = f16_to_f32_bits((bits >> 16) as u16);
                                } else {
                                    *out_rgba4.add(lane) = 0.0;
                                    *out_rgba4.add(4 + lane) = 0.0;
                                }
                                *out_rgba4.add(8 + lane) = 0.0;
                                *out_rgba4.add(12 + lane) = 1.0;
                            }
                            return;
                        }
                        VK_FORMAT_R16_UINT if bpp == 2 => {
                            for lane in 0..4 {
                                let x = xs[lane];
                                let y = ys[lane];
                                let v = if x >= 0 && x < mw && y >= 0 && y < mh {
                                    core::ptr::read_unaligned(
                                        base_ptr.add((y as usize) * stride + (x as usize) * 2)
                                            as *const u16,
                                    ) as u32
                                } else {
                                    0u32
                                };
                                *out_rgba4.add(lane) = f32::from_bits(v);
                                *out_rgba4.add(4 + lane) = 0.0;
                                *out_rgba4.add(8 + lane) = 0.0;
                                *out_rgba4.add(12 + lane) = f32::from_bits(1);
                            }
                            return;
                        }
                        VK_FORMAT_R32_UINT if bpp == 4 => {
                            for lane in 0..4 {
                                let x = xs[lane];
                                let y = ys[lane];
                                let v = if x >= 0 && x < mw && y >= 0 && y < mh {
                                    core::ptr::read_unaligned(
                                        base_ptr.add((y as usize) * stride + (x as usize) * 4)
                                            as *const u32,
                                    )
                                } else {
                                    0u32
                                };
                                *out_rgba4.add(lane) = f32::from_bits(v);
                                *out_rgba4.add(4 + lane) = 0.0;
                                *out_rgba4.add(8 + lane) = 0.0;
                                *out_rgba4.add(12 + lane) = f32::from_bits(1);
                            }
                            return;
                        }
                        VK_FORMAT_D24_UNORM_S8_UINT | VK_FORMAT_X8_D24_UNORM_PACK32 if bpp == 4 => {
                            for lane in 0..4 {
                                let x = xs[lane];
                                let y = ys[lane];
                                let d = if x >= 0 && x < mw && y >= 0 && y < mh {
                                    let v = core::ptr::read_unaligned(
                                        base_ptr.add((y as usize) * stride + (x as usize) * 4)
                                            as *const u32,
                                    ) & 0x00FF_FFFF;
                                    (v as f32) / 16_777_215.0
                                } else {
                                    0.0
                                };
                                *out_rgba4.add(lane) = d;
                                *out_rgba4.add(4 + lane) = 0.0;
                                *out_rgba4.add(8 + lane) = 0.0;
                                *out_rgba4.add(12 + lane) = 1.0;
                            }
                            return;
                        }
                        VK_FORMAT_R16_SFLOAT if bpp == 2 => {
                            for lane in 0..4 {
                                let x = xs[lane];
                                let y = ys[lane];
                                let r = if x >= 0 && x < mw && y >= 0 && y < mh {
                                    let h = core::ptr::read_unaligned(
                                        base_ptr.add((y as usize) * stride + (x as usize) * 2)
                                            as *const u16,
                                    );
                                    if h == 0 {
                                        0.0
                                    } else {
                                        f16_to_f32_bits(h)
                                    }
                                } else {
                                    0.0
                                };
                                *out_rgba4.add(lane) = r;
                                *out_rgba4.add(4 + lane) = 0.0;
                                *out_rgba4.add(8 + lane) = 0.0;
                                *out_rgba4.add(12 + lane) = 1.0;
                            }
                            return;
                        }
                        VK_FORMAT_R8_UNORM if bpp == 1 => {
                            const INV255: f32 = 1.0 / 255.0;
                            for lane in 0..4 {
                                let x = xs[lane];
                                let y = ys[lane];
                                let r = if x >= 0 && x < mw && y >= 0 && y < mh {
                                    (*base_ptr.add((y as usize) * stride + (x as usize))) as f32
                                        * INV255
                                } else {
                                    0.0
                                };
                                *out_rgba4.add(lane) = r;
                                *out_rgba4.add(4 + lane) = 0.0;
                                *out_rgba4.add(8 + lane) = 0.0;
                                *out_rgba4.add(12 + lane) = 1.0;
                            }
                            return;
                        }
                        VK_FORMAT_D32_SFLOAT if bpp == 4 => {
                            for lane in 0..4 {
                                let x = xs[lane];
                                let y = ys[lane];
                                let d = if x >= 0 && x < mw && y >= 0 && y < mh {
                                    core::ptr::read_unaligned(
                                        base_ptr.add((y as usize) * stride + (x as usize) * 4)
                                            as *const f32,
                                    )
                                } else {
                                    0.0
                                };
                                *out_rgba4.add(lane) = d;
                                *out_rgba4.add(4 + lane) = 0.0;
                                *out_rgba4.add(8 + lane) = 0.0;
                                *out_rgba4.add(12 + lane) = 1.0;
                            }
                            return;
                        }
                        VK_FORMAT_D32_SFLOAT_S8_UINT if bpp == 8 => {
                            for lane in 0..4 {
                                let x = xs[lane];
                                let y = ys[lane];
                                let d = if x >= 0 && x < mw && y >= 0 && y < mh {
                                    core::ptr::read_unaligned(
                                        base_ptr.add((y as usize) * stride + (x as usize) * 8)
                                            as *const f32,
                                    )
                                } else {
                                    0.0
                                };
                                *out_rgba4.add(lane) = d;
                                *out_rgba4.add(4 + lane) = 0.0;
                                *out_rgba4.add(8 + lane) = 0.0;
                                *out_rgba4.add(12 + lane) = 1.0;
                            }
                            return;
                        }
                        VK_FORMAT_A2B10G10R10_UNORM_PACK32
                        | VK_FORMAT_R8G8B8A8_UNORM
                        | VK_FORMAT_A8B8G8R8_UNORM_PACK32
                        | VK_FORMAT_B8G8R8A8_UNORM
                            if bpp == 4 =>
                        {
                            let mut p = [0u32; 4];
                            let mut in_bounds = 0u8;
                            for lane in 0..4 {
                                let x = xs[lane];
                                let y = ys[lane];
                                if x >= 0 && x < mw && y >= 0 && y < mh {
                                    in_bounds |= 1u8 << lane;
                                    p[lane] = core::ptr::read_unaligned(
                                        base_ptr.add((y as usize) * stride + (x as usize) * 4)
                                            as *const u32,
                                    );
                                }
                            }
                            match img.format {
                                VK_FORMAT_A2B10G10R10_UNORM_PACK32 => {
                                    const INV1023: f32 = 1.0 / 1023.0;
                                    const INV3: f32 = 1.0 / 3.0;
                                    for lane in 0..4 {
                                        if (in_bounds & (1u8 << lane)) != 0 {
                                            let v = p[lane];
                                            *out_rgba4.add(lane) = (v & 0x3FF) as f32 * INV1023;
                                            *out_rgba4.add(4 + lane) =
                                                ((v >> 10) & 0x3FF) as f32 * INV1023;
                                            *out_rgba4.add(8 + lane) =
                                                ((v >> 20) & 0x3FF) as f32 * INV1023;
                                            *out_rgba4.add(12 + lane) = (v >> 30) as f32 * INV3;
                                        } else {
                                            *out_rgba4.add(lane) = 0.0;
                                            *out_rgba4.add(4 + lane) = 0.0;
                                            *out_rgba4.add(8 + lane) = 0.0;
                                            *out_rgba4.add(12 + lane) = 0.0;
                                        }
                                    }
                                }
                                VK_FORMAT_B8G8R8A8_UNORM => {
                                    const INV255: f32 = 1.0 / 255.0;
                                    for lane in 0..4 {
                                        if (in_bounds & (1u8 << lane)) != 0 {
                                            let v = p[lane];
                                            *out_rgba4.add(lane) =
                                                ((v >> 16) & 0xFF) as f32 * INV255;
                                            *out_rgba4.add(4 + lane) =
                                                ((v >> 8) & 0xFF) as f32 * INV255;
                                            *out_rgba4.add(8 + lane) = (v & 0xFF) as f32 * INV255;
                                            *out_rgba4.add(12 + lane) = (v >> 24) as f32 * INV255;
                                        } else {
                                            *out_rgba4.add(lane) = 0.0;
                                            *out_rgba4.add(4 + lane) = 0.0;
                                            *out_rgba4.add(8 + lane) = 0.0;
                                            *out_rgba4.add(12 + lane) = 0.0;
                                        }
                                    }
                                }
                                _ => {
                                    const INV255: f32 = 1.0 / 255.0;
                                    for lane in 0..4 {
                                        if (in_bounds & (1u8 << lane)) != 0 {
                                            let v = p[lane];
                                            *out_rgba4.add(lane) = (v & 0xFF) as f32 * INV255;
                                            *out_rgba4.add(4 + lane) =
                                                ((v >> 8) & 0xFF) as f32 * INV255;
                                            *out_rgba4.add(8 + lane) =
                                                ((v >> 16) & 0xFF) as f32 * INV255;
                                            *out_rgba4.add(12 + lane) = (v >> 24) as f32 * INV255;
                                        } else {
                                            *out_rgba4.add(lane) = 0.0;
                                            *out_rgba4.add(4 + lane) = 0.0;
                                            *out_rgba4.add(8 + lane) = 0.0;
                                            *out_rgba4.add(12 + lane) = 0.0;
                                        }
                                    }
                                }
                            }
                            return;
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    crate::hist::record_img_op(
        crate::hist::ImgOpKind::Fetch,
        crate::hist::ImgOpPath::Generic,
        img,
        has_lod,
        4,
    );
    // If BOTH 3D/arrayed AND (explicit lod or sample index), caller placed aux4 in out_rgba4[0..4] (as i32 bits) before call.
    let mut aux_val = [0i32; 4];
    if (has_lod || has_sample) && (is_3d || is_arrayed) {
        unsafe {
            for l in 0..4 {
                aux_val[l] = (*out_rgba4.add(l)).to_bits() as i32;
            }
        }
    }

    let read_fn = get_texel_read_fn(img);
    let is_int = is_integer_image(img);
    let mip_limit = (img.mip_count as u32).max(1);
    let layer_limit = (img.layer_count as u32).max(1);

    for lane in 0..4 {
        let mut oob = false;
        let mip = if is_buf || has_sample {
            0
        } else if has_lod && (is_3d || is_arrayed) {
            let raw = aux_val[lane];
            if raw < 0 || (raw as u32) >= mip_limit {
                oob = true;
                0
            } else {
                raw as u32
            }
        } else if has_lod {
            let raw = extra[lane];
            if raw < 0 || (raw as u32) >= mip_limit {
                oob = true;
                0
            } else {
                raw as u32
            }
        } else {
            0
        };
        let sample = if has_sample {
            let raw_s = if is_3d || is_arrayed {
                aux_val[lane]
            } else {
                extra[lane]
            };
            if raw_s < 0 || (raw_s as u32) >= (img.samples as u32).max(1) {
                oob = true;
                0
            } else {
                raw_s as u32
            }
        } else {
            0
        };
        let (y, layer, z) = if is_buf {
            (0, 0, 0)
        } else if is_1d {
            let lyr = if is_arrayed {
                let raw = ys[lane];
                if raw < 0 || (raw as u32) >= layer_limit {
                    oob = true;
                    0
                } else {
                    raw as u32
                }
            } else {
                0
            };
            (0, lyr, 0)
        } else if is_3d {
            (ys[lane], 0, extra[lane])
        } else {
            let lyr = if is_arrayed {
                let raw = extra[lane];
                if raw < 0 || (raw as u32) >= layer_limit {
                    oob = true;
                    0
                } else {
                    raw as u32
                }
            } else {
                0
            };
            (ys[lane], lyr, 0)
        };
        let c = if oob {
            robust_oob_texel(img, is_int)
        } else {
            unsafe {
                read_texel_with_fn_sample(img, read_fn, is_int, mip, layer, sample, xs[lane], y, z)
            }
        };
        unsafe {
            *out_rgba4.add(lane) = c[0];
            *out_rgba4.add(1 * 4 + lane) = c[1];
            *out_rgba4.add(2 * 4 + lane) = c[2];
            *out_rgba4.add(3 * 4 + lane) = c[3];
        }
    }
}

/// 4-lane masked storage image / storage texel buffer store (`OpImageWrite`), with optional MSAA `sample4`.
pub extern "C" fn vrooom_image_write_quad(
    desc: *const DescriptorTable,
    img_sb: u32,
    x4: *const i32,
    y4: *const i32,
    mask4: *const i32,
    rgba4: *const f32,
    layer_or_z4: *const i32,
    sample4: *const i32,
) {
    let Some((img, _)) = lookup_img_samp(desc, img_sb, 0) else {
        return;
    };
    image_write_quad_resolved(img, x4, y4, mask4, rgba4, layer_or_z4, sample4);
}

pub unsafe extern "C" fn vrooom_image_write_quad_ptr(
    img: *const DescriptorImageBinding,
    x4: *const i32,
    y4: *const i32,
    mask4: *const i32,
    rgba4: *const f32,
    layer_or_z4: *const i32,
    sample4: *const i32,
) {
    if img.is_null() || (*img).ptr.is_null() {
        return;
    }
    image_write_quad_resolved(&*img, x4, y4, mask4, rgba4, layer_or_z4, sample4);
}

#[inline]
pub(super) fn image_write_quad_resolved(
    img: &DescriptorImageBinding,
    x4: *const i32,
    y4: *const i32,
    mask4: *const i32,
    rgba4: *const f32,
    layer_or_z4: *const i32,
    sample4: *const i32,
) {
    let xs = unsafe { core::slice::from_raw_parts(x4, 4) };
    let ys = unsafe { core::slice::from_raw_parts(y4, 4) };
    let ms = unsafe { core::slice::from_raw_parts(mask4, 4) };
    let vals = unsafe { core::slice::from_raw_parts(rgba4, 16) };
    let layer_limit = (img.layer_count as u32).max(1);
    let is_3d = img.view_type == VK_IMAGE_VIEW_TYPE_3D;
    let is_1d_arr = img.view_type == VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    let is_2d_arr = img.view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY
        || img.view_type == VK_IMAGE_VIEW_TYPE_CUBE
        || img.view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;

    // Fast path for non-arrayed 2D linear storage image writes (`screen_effects.comp`, `ssao_*`!).
    if layer_or_z4.is_null()
        && sample4.is_null()
        && img.view_type != VIEW_TYPE_BUFFER
        && img.view_type != VK_IMAGE_VIEW_TYPE_1D
        && !is_1d_arr
        && !is_3d
        && !is_2d_arr
        && img.layout_kind == IMG_LAYOUT_LINEAR
        && img.plane0_pixel_stride <= img.bpp
        && !img.ptr.is_null()
        && matches!(
            img.format,
            VK_FORMAT_R8G8B8A8_UNORM
                | VK_FORMAT_A8B8G8R8_UNORM_PACK32
                | VK_FORMAT_B8G8R8A8_UNORM
                | VK_FORMAT_A2B10G10R10_UNORM_PACK32
                | VK_FORMAT_R16G16_SFLOAT
                | VK_FORMAT_R8_UNORM
                | VK_FORMAT_R16G16B16A16_SFLOAT
                | VK_FORMAT_R32G32B32A32_SFLOAT
        )
    {
        let rel_mip = (img.base_mip as u32).min((MAX_MIP_LEVELS - 1) as u32);
        let mw = mip_dim(img.width, rel_mip) as i32;
        let mh = mip_dim(img.height, rel_mip) as i32;
        let stride = img.mip_stride(rel_mip) as usize;
        let bpp = img.bpp as usize;
        let base_off_u64 = (img.base_layer as u64)
            .saturating_mul(img.layer_stride)
            .saturating_add(img.mip_offset(rel_mip));
        let plane_end = if mw > 0 && mh > 0 {
            base_off_u64
                .saturating_add(((mh - 1) as u64).saturating_mul(stride as u64))
                .saturating_add((mw as u64).saturating_mul(bpp as u64))
        } else {
            base_off_u64
        };
        if plane_end <= img.size {
            crate::hist::record_img_op(
                crate::hist::ImgOpKind::Write,
                crate::hist::ImgOpPath::QuadFast,
                img,
                false,
                4,
            );
            let base_ptr = unsafe { img.ptr.add(base_off_u64 as usize) };
            unsafe {
                match img.format {
                    VK_FORMAT_R8G8B8A8_UNORM | VK_FORMAT_A8B8G8R8_UNORM_PACK32 if bpp == 4 => {
                        for lane in 0..4 {
                            if ms[lane] == 0 {
                                continue;
                            }
                            let x = xs[lane];
                            let y = ys[lane];
                            if x >= 0 && x < mw && y >= 0 && y < mh {
                                let r = f32_to_u8(vals[lane]) as u32;
                                let g = f32_to_u8(vals[4 + lane]) as u32;
                                let b = f32_to_u8(vals[8 + lane]) as u32;
                                let a = f32_to_u8(vals[12 + lane]) as u32;
                                let p = base_ptr.add((y as usize) * stride + (x as usize) * 4)
                                    as *mut u32;
                                core::ptr::write_unaligned(p, r | (g << 8) | (b << 16) | (a << 24));
                            }
                        }
                        return;
                    }
                    VK_FORMAT_B8G8R8A8_UNORM if bpp == 4 => {
                        for lane in 0..4 {
                            if ms[lane] == 0 {
                                continue;
                            }
                            let x = xs[lane];
                            let y = ys[lane];
                            if x >= 0 && x < mw && y >= 0 && y < mh {
                                let r = f32_to_u8(vals[lane]) as u32;
                                let g = f32_to_u8(vals[4 + lane]) as u32;
                                let b = f32_to_u8(vals[8 + lane]) as u32;
                                let a = f32_to_u8(vals[12 + lane]) as u32;
                                let p = base_ptr.add((y as usize) * stride + (x as usize) * 4)
                                    as *mut u32;
                                core::ptr::write_unaligned(p, b | (g << 8) | (r << 16) | (a << 24));
                            }
                        }
                        return;
                    }
                    VK_FORMAT_A2B10G10R10_UNORM_PACK32 if bpp == 4 => {
                        for lane in 0..4 {
                            if ms[lane] == 0 {
                                continue;
                            }
                            let x = xs[lane];
                            let y = ys[lane];
                            if x >= 0 && x < mw && y >= 0 && y < mh {
                                let r = (vals[lane].clamp(0.0, 1.0) * 1023.0 + 0.5) as u32 & 0x3FF;
                                let g =
                                    (vals[4 + lane].clamp(0.0, 1.0) * 1023.0 + 0.5) as u32 & 0x3FF;
                                let b =
                                    (vals[8 + lane].clamp(0.0, 1.0) * 1023.0 + 0.5) as u32 & 0x3FF;
                                let a = (vals[12 + lane].clamp(0.0, 1.0) * 3.0 + 0.5) as u32 & 0x3;
                                let p = base_ptr.add((y as usize) * stride + (x as usize) * 4)
                                    as *mut u32;
                                core::ptr::write_unaligned(
                                    p,
                                    r | (g << 10) | (b << 20) | (a << 30),
                                );
                            }
                        }
                        return;
                    }
                    VK_FORMAT_R16G16_SFLOAT if bpp == 4 => {
                        for lane in 0..4 {
                            if ms[lane] == 0 {
                                continue;
                            }
                            let x = xs[lane];
                            let y = ys[lane];
                            if x >= 0 && x < mw && y >= 0 && y < mh {
                                let lo = f32_to_f16_bits(vals[lane]) as u32;
                                let hi = f32_to_f16_bits(vals[4 + lane]) as u32;
                                let p = base_ptr.add((y as usize) * stride + (x as usize) * 4)
                                    as *mut u32;
                                core::ptr::write_unaligned(p, lo | (hi << 16));
                            }
                        }
                        return;
                    }
                    VK_FORMAT_R8_UNORM if bpp == 1 => {
                        for lane in 0..4 {
                            if ms[lane] == 0 {
                                continue;
                            }
                            let x = xs[lane];
                            let y = ys[lane];
                            if x >= 0 && x < mw && y >= 0 && y < mh {
                                *base_ptr.add((y as usize) * stride + (x as usize)) =
                                    f32_to_u8(vals[lane]);
                            }
                        }
                        return;
                    }
                    VK_FORMAT_R16G16B16A16_SFLOAT if bpp == 8 => {
                        for lane in 0..4 {
                            if ms[lane] == 0 {
                                continue;
                            }
                            let x = xs[lane];
                            let y = ys[lane];
                            if x >= 0 && x < mw && y >= 0 && y < mh {
                                let w0 = f32_to_f16_bits(vals[lane]) as u64;
                                let w1 = f32_to_f16_bits(vals[4 + lane]) as u64;
                                let w2 = f32_to_f16_bits(vals[8 + lane]) as u64;
                                let w3 = f32_to_f16_bits(vals[12 + lane]) as u64;
                                let p = base_ptr.add((y as usize) * stride + (x as usize) * 8)
                                    as *mut u64;
                                core::ptr::write_unaligned(
                                    p,
                                    w0 | (w1 << 16) | (w2 << 32) | (w3 << 48),
                                );
                            }
                        }
                        return;
                    }
                    VK_FORMAT_R32G32B32A32_SFLOAT if bpp == 16 => {
                        for lane in 0..4 {
                            if ms[lane] == 0 {
                                continue;
                            }
                            let x = xs[lane];
                            let y = ys[lane];
                            if x >= 0 && x < mw && y >= 0 && y < mh {
                                let p = base_ptr.add((y as usize) * stride + (x as usize) * 16)
                                    as *mut f32;
                                core::ptr::write_unaligned(p, vals[lane]);
                                core::ptr::write_unaligned(p.add(1), vals[4 + lane]);
                                core::ptr::write_unaligned(p.add(2), vals[8 + lane]);
                                core::ptr::write_unaligned(p.add(3), vals[12 + lane]);
                            }
                        }
                        return;
                    }
                    _ => {}
                }
            }
        }
    }

    crate::hist::record_img_op(
        crate::hist::ImgOpKind::Write,
        crate::hist::ImgOpPath::Generic,
        img,
        false,
        4,
    );
    let write_fn = get_texel_write_fn(img);

    for lane in 0..4 {
        if ms[lane] == 0 {
            continue;
        }
        let sample = if sample4.is_null() {
            0u32
        } else {
            let s = unsafe { *sample4.add(lane) };
            if s < 0 || (s as u32) >= (img.samples as u32).max(1) {
                continue;
            }
            s as u32
        };
        let z_or_l = if layer_or_z4.is_null() {
            0
        } else {
            unsafe { *layer_or_z4.add(lane) }
        };
        let (y, layer, z) =
            if img.view_type == VIEW_TYPE_BUFFER || img.view_type == VK_IMAGE_VIEW_TYPE_1D {
                (0, 0, 0)
            } else if is_1d_arr {
                if ys[lane] < 0 || (ys[lane] as u32) >= layer_limit {
                    continue;
                }
                (0, ys[lane] as u32, 0)
            } else if is_3d {
                (ys[lane], 0, z_or_l)
            } else if is_2d_arr {
                if z_or_l < 0 || (z_or_l as u32) >= layer_limit {
                    continue;
                }
                (ys[lane], z_or_l as u32, 0)
            } else {
                (ys[lane], 0, 0)
            };
        let c = [
            vals[lane],
            vals[1 * 4 + lane],
            vals[2 * 4 + lane],
            vals[3 * 4 + lane],
        ];
        unsafe {
            write_texel_with_fn_sample(img, write_fn, 0, layer, sample, xs[lane], y, z, c);
        }
    }
}

/// Query sample count for `OpImageQuerySamples` (`textureSamples` / `imageSamples`).
pub extern "C" fn vrooom_image_query_samples(desc: *const DescriptorTable, img_sb: u32) -> i32 {
    let Some((img, _)) = lookup_img_samp(desc, img_sb, 0) else {
        return 0;
    };
    img.samples.max(1) as i32
}

pub unsafe extern "C" fn vrooom_image_query_samples_ptr(img: *const DescriptorImageBinding) -> i32 {
    if img.is_null() || (*img).ptr.is_null() {
        return 0;
    }
    (*img).samples.max(1) as i32
}

/// Query `[mip_width, mip_height, depth_or_layers, mip_count]` for `OpImageQuerySize[Lod]/Levels`.
pub extern "C" fn vrooom_image_query_size(
    desc: *const DescriptorTable,
    img_sb: u32,
    lod: i32,
    out_whdl: *mut i32,
) {
    let Some((img, _)) = lookup_img_samp(desc, img_sb, 0) else {
        unsafe {
            for i in 0..4 {
                *out_whdl.add(i) = 0;
            }
        }
        return;
    };
    image_query_size_resolved(img, lod, out_whdl);
}

pub unsafe extern "C" fn vrooom_image_query_size_ptr(
    img: *const DescriptorImageBinding,
    lod: i32,
    out_whdl: *mut i32,
) {
    if out_whdl.is_null() {
        return;
    }
    if img.is_null() || (*img).ptr.is_null() {
        core::ptr::write_bytes(out_whdl, 0, 4);
        return;
    }
    image_query_size_resolved(&*img, lod, out_whdl);
}

#[inline]
pub(super) fn image_query_size_resolved(
    img: &DescriptorImageBinding,
    lod: i32,
    out_whdl: *mut i32,
) {
    let mip_count = (img.mip_count as u32).max(1);
    if lod < 0 || (lod as u32) >= mip_count {
        unsafe {
            *out_whdl.add(0) = 0;
            *out_whdl.add(1) = 0;
            *out_whdl.add(2) = 0;
            *out_whdl.add(3) = mip_count as i32;
        }
        return;
    }
    let rel_mip = (img.base_mip as u32).saturating_add(lod as u32);
    let third = if img.view_type == VK_IMAGE_VIEW_TYPE_3D {
        mip_dim(img.depth, rel_mip) as i32
    } else if img.view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY {
        ((img.layer_count as u32) / 6).max(1) as i32
    } else {
        (img.layer_count as u32).max(1) as i32
    };
    let h_out = if img.view_type == VK_IMAGE_VIEW_TYPE_1D_ARRAY {
        (img.layer_count as u32).max(1) as i32
    } else {
        mip_dim(img.height, rel_mip) as i32
    };
    unsafe {
        *out_whdl.add(0) = mip_dim(img.width, rel_mip) as i32;
        *out_whdl.add(1) = h_out;
        *out_whdl.add(2) = third;
        *out_whdl.add(3) = mip_count as i32;
    }
}

// Atomic opcode tags shared with compiler.rs
pub const ATOMIC_OP_LOAD: u32 = 0;
pub const ATOMIC_OP_STORE: u32 = 1;
pub const ATOMIC_OP_EXCHANGE: u32 = 2;
pub const ATOMIC_OP_COMPARE_EXCHANGE: u32 = 3;
pub const ATOMIC_OP_IADD: u32 = 4;
pub const ATOMIC_OP_ISUB: u32 = 5;
pub const ATOMIC_OP_SMIN: u32 = 6;
pub const ATOMIC_OP_UMIN: u32 = 7;
pub const ATOMIC_OP_SMAX: u32 = 8;
pub const ATOMIC_OP_UMAX: u32 = 9;
pub const ATOMIC_OP_AND: u32 = 10;
pub const ATOMIC_OP_OR: u32 = 11;
pub const ATOMIC_OP_XOR: u32 = 12;
pub const ATOMIC_OP_FADD: u32 = 13;

/// Bounds-checked 32-bit SSBO atomic operation callable from Cranelift JIT.
pub extern "C" fn vrooom_atomic_u32(
    base_ptr: *mut u8,
    buf_size: u64,
    byte_off: u32,
    op_code: u32,
    val: u32,
    cmp: u32,
) -> u32 {
    if base_ptr.is_null() || (byte_off as u64).saturating_add(4) > buf_size {
        return 0;
    }
    let ptr = unsafe { base_ptr.add(byte_off as usize) };
    if ((ptr as usize) & 3) != 0 {
        return 0;
    }
    let atom = unsafe { &*(ptr as *const AtomicU32) };
    match op_code {
        ATOMIC_OP_LOAD => atom.load(Ordering::SeqCst),
        ATOMIC_OP_STORE => {
            atom.store(val, Ordering::SeqCst);
            0
        }
        ATOMIC_OP_EXCHANGE => atom.swap(val, Ordering::SeqCst),
        ATOMIC_OP_COMPARE_EXCHANGE => {
            match atom.compare_exchange(cmp, val, Ordering::SeqCst, Ordering::SeqCst) {
                Ok(prev) | Err(prev) => prev,
            }
        }
        ATOMIC_OP_IADD => atom.fetch_add(val, Ordering::SeqCst),
        ATOMIC_OP_FADD => {
            // Compare bits so NaNs and signed zeros retain their exact old value.
            let addend = f32::from_bits(val);
            let mut cur = atom.load(Ordering::SeqCst);
            loop {
                let next = (f32::from_bits(cur) + addend).to_bits();
                match atom.compare_exchange_weak(cur, next, Ordering::SeqCst, Ordering::SeqCst) {
                    Ok(prev) => return prev,
                    Err(actual) => {
                        cur = actual;
                        core::hint::spin_loop();
                    }
                }
            }
        }
        ATOMIC_OP_ISUB => atom.fetch_sub(val, Ordering::SeqCst),
        ATOMIC_OP_UMIN => atom.fetch_min(val, Ordering::SeqCst),
        ATOMIC_OP_UMAX => atom.fetch_max(val, Ordering::SeqCst),
        ATOMIC_OP_SMIN => {
            let mut cur = atom.load(Ordering::SeqCst);
            loop {
                let next = ((cur as i32).min(val as i32)) as u32;
                match atom.compare_exchange_weak(cur, next, Ordering::SeqCst, Ordering::SeqCst) {
                    Ok(prev) => return prev,
                    Err(actual) => {
                        cur = actual;
                        core::hint::spin_loop();
                    }
                }
            }
        }
        ATOMIC_OP_SMAX => {
            let mut cur = atom.load(Ordering::SeqCst);
            loop {
                let next = ((cur as i32).max(val as i32)) as u32;
                match atom.compare_exchange_weak(cur, next, Ordering::SeqCst, Ordering::SeqCst) {
                    Ok(prev) => return prev,
                    Err(actual) => {
                        cur = actual;
                        core::hint::spin_loop();
                    }
                }
            }
        }
        ATOMIC_OP_AND => atom.fetch_and(val, Ordering::SeqCst),
        ATOMIC_OP_OR => atom.fetch_or(val, Ordering::SeqCst),
        ATOMIC_OP_XOR => atom.fetch_xor(val, Ordering::SeqCst),
        _ => 0,
    }
}

/// Bounds-checked 64-bit SSBO / Workgroup / BDA / Image atomic operation callable from Cranelift JIT.
pub extern "C" fn vrooom_atomic_u64(
    base_ptr: *mut u8,
    buf_size: u64,
    byte_off: u32,
    op_code: u32,
    val: u64,
    cmp: u64,
) -> u64 {
    if base_ptr.is_null() || (byte_off as u64).saturating_add(8) > buf_size {
        return 0;
    }
    let ptr = unsafe { base_ptr.add(byte_off as usize) };
    if ((ptr as usize) & 7) != 0 {
        return 0;
    }
    let atom = unsafe { &*(ptr as *const AtomicU64) };
    match op_code {
        ATOMIC_OP_LOAD => atom.load(Ordering::SeqCst),
        ATOMIC_OP_STORE => {
            atom.store(val, Ordering::SeqCst);
            0
        }
        ATOMIC_OP_EXCHANGE => atom.swap(val, Ordering::SeqCst),
        ATOMIC_OP_COMPARE_EXCHANGE => {
            match atom.compare_exchange(cmp, val, Ordering::SeqCst, Ordering::SeqCst) {
                Ok(prev) | Err(prev) => prev,
            }
        }
        ATOMIC_OP_IADD => atom.fetch_add(val, Ordering::SeqCst),
        ATOMIC_OP_ISUB => atom.fetch_sub(val, Ordering::SeqCst),
        ATOMIC_OP_UMIN => atom.fetch_min(val, Ordering::SeqCst),
        ATOMIC_OP_UMAX => atom.fetch_max(val, Ordering::SeqCst),
        ATOMIC_OP_SMIN => {
            let mut cur = atom.load(Ordering::SeqCst);
            loop {
                let next = ((cur as i64).min(val as i64)) as u64;
                match atom.compare_exchange_weak(cur, next, Ordering::SeqCst, Ordering::SeqCst) {
                    Ok(prev) => return prev,
                    Err(actual) => {
                        cur = actual;
                        core::hint::spin_loop();
                    }
                }
            }
        }
        ATOMIC_OP_SMAX => {
            let mut cur = atom.load(Ordering::SeqCst);
            loop {
                let next = ((cur as i64).max(val as i64)) as u64;
                match atom.compare_exchange_weak(cur, next, Ordering::SeqCst, Ordering::SeqCst) {
                    Ok(prev) => return prev,
                    Err(actual) => {
                        cur = actual;
                        core::hint::spin_loop();
                    }
                }
            }
        }
        ATOMIC_OP_AND => atom.fetch_and(val, Ordering::SeqCst),
        ATOMIC_OP_OR => atom.fetch_or(val, Ordering::SeqCst),
        ATOMIC_OP_XOR => atom.fetch_xor(val, Ordering::SeqCst),
        _ => 0,
    }
}

/// Resolve raw `*mut u8` texel address for `OpImageTexelPointer` (`imageAtomic*`).
/// Returns null if out of bounds or unbound.
pub extern "C" fn vrooom_image_texel_ptr(
    desc: *const DescriptorTable,
    img_sb: u32,
    x: i32,
    y: i32,
    z_or_layer: i32,
    sample: i32,
    flags: u32,
) -> *mut u8 {
    let Some((img, _)) = lookup_img_samp(desc, img_sb, 0) else {
        return core::ptr::null_mut();
    };
    image_texel_ptr_resolved(img, x, y, z_or_layer, sample, flags)
}

pub unsafe extern "C" fn vrooom_image_texel_ptr_raw(
    img: *const DescriptorImageBinding,
    x: i32,
    y: i32,
    z_or_layer: i32,
    sample: i32,
    flags: u32,
) -> *mut u8 {
    if img.is_null() || (*img).ptr.is_null() {
        return core::ptr::null_mut();
    }
    image_texel_ptr_resolved(&*img, x, y, z_or_layer, sample, flags)
}

#[inline]
pub(super) fn image_texel_ptr_resolved(
    img: &DescriptorImageBinding,
    x: i32,
    y: i32,
    z_or_layer: i32,
    sample: i32,
    flags: u32,
) -> *mut u8 {
    let is_buf = (flags & SAMPLE_FLAG_DIM_BUFFER) != 0 || img.view_type == VIEW_TYPE_BUFFER;
    let is_1d = (flags & SAMPLE_FLAG_DIM_1D) != 0
        || img.view_type == VK_IMAGE_VIEW_TYPE_1D
        || img.view_type == VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    let is_3d = (flags & SAMPLE_FLAG_DIM_3D) != 0 || img.view_type == VK_IMAGE_VIEW_TYPE_3D;
    let is_arrayed = (flags & SAMPLE_FLAG_ARRAYED) != 0;
    let has_sample = (flags & SAMPLE_FLAG_HAS_SAMPLE) != 0;
    let layer_limit = (img.layer_count as u32).max(1);

    let sample_idx = if has_sample || img.samples > 1 {
        if sample < 0 || (sample as u32) >= (img.samples as u32).max(1) {
            return core::ptr::null_mut();
        }
        sample as u32
    } else {
        0
    };

    let (ey, layer, ez) = if is_buf {
        (0, 0, 0)
    } else if is_1d {
        let lyr = if is_arrayed {
            if y < 0 || (y as u32) >= layer_limit {
                return core::ptr::null_mut();
            }
            y as u32
        } else {
            0
        };
        (0, lyr, 0)
    } else if is_3d {
        (y, 0, z_or_layer)
    } else {
        let lyr = if is_arrayed {
            if z_or_layer < 0 || (z_or_layer as u32) >= layer_limit {
                return core::ptr::null_mut();
            }
            z_or_layer as u32
        } else {
            0
        };
        (y, lyr, 0)
    };
    let Some(base_off) = texel_byte_offset(img, 0, layer, x, ey, ez) else {
        return core::ptr::null_mut();
    };
    let sample_off = (sample_idx as usize).saturating_mul(img.sample_stride() as usize);
    let Some(off) = base_off.checked_add(sample_off) else {
        return core::ptr::null_mut();
    };
    let req_bytes: usize = if (flags & SAMPLE_FLAG_TEXEL_64BIT) != 0 {
        8
    } else {
        4
    };
    let bpp = img.bpp as usize;
    if bpp < req_bytes || off.saturating_add(bpp.max(req_bytes)) > img.size as usize {
        return core::ptr::null_mut();
    }
    unsafe { img.ptr.add(off) }
}

// ============================================================================
// Non-Uniform Descriptor Indexing 4-Lane Waterfall Helpers
// (`VK_EXT_descriptor_indexing`: preserves 2x2 quad derivatives for
// `quadDivergentImplicitLod = VK_TRUE` and skips inactive/partially-bound lanes)
// ============================================================================

/// Shared 4-lane non-uniform descriptor waterfall driver: groups active lanes sharing the
/// same `(img_sb, samp_sb)` pair, replays the quad op with saved in/out scratch buffers, and
/// scatters `OUT_CH` output channels back per active lane.
#[inline(always)]
unsafe fn waterfall_quad_nu<const SAVED_N: usize, const TMP_N: usize, const OUT_CH: usize>(
    img_sb4: *const u32,
    samp_sb4: Option<*const u32>,
    mask4: *const i32,
    out_ptr: *mut f32,
    mut run: impl FnMut(u32, u32, *mut f32),
) {
    if out_ptr.is_null() || img_sb4.is_null() || mask4.is_null() {
        return;
    }
    let ssbs = match samp_sb4 {
        Some(p) if p.is_null() => return,
        Some(p) => *(p as *const [u32; 4]),
        None => [0u32; 4],
    };
    let mut saved_in = [0.0f32; SAVED_N];
    core::ptr::copy_nonoverlapping(out_ptr, saved_in.as_mut_ptr(), SAVED_N);
    let isbs = *(img_sb4 as *const [u32; 4]);
    let m4 = *(mask4 as *const [i32; 4]);
    let mut acc = [0.0f32; 16];
    let mut done = 0u8;
    for l in 0..4usize {
        if m4[l] == 0 || (done & (1u8 << l)) != 0 {
            continue;
        }
        let isb = isbs[l];
        let ssb = ssbs[l];
        let mut sub = 0u8;
        for k in l..4usize {
            if m4[k] != 0 && isbs[k] == isb && ssbs[k] == ssb {
                sub |= 1u8 << k;
            }
        }
        done |= sub;
        let mut tmp = [0.0f32; TMP_N];
        tmp[..SAVED_N].copy_from_slice(&saved_in);
        run(isb, ssb, tmp.as_mut_ptr());
        for k in 0..4usize {
            if (sub & (1u8 << k)) != 0 {
                for c in 0..OUT_CH {
                    acc[c * 4 + k] = tmp[c * 4 + k];
                }
            }
        }
    }
    core::ptr::copy_nonoverlapping(acc.as_ptr(), out_ptr, OUT_CH * 4);
}

pub extern "C" fn vrooom_sample_2d_quad_nu(
    desc: *const DescriptorTable,
    img_sb4: *const u32,
    samp_sb4: *const u32,
    mask4: *const i32,
    u4: *const f32,
    v4: *const f32,
    extra4: *const f32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    unsafe {
        if out_rgba4.is_null() || img_sb4.is_null() || samp_sb4.is_null() || mask4.is_null() {
            return;
        }
        let isbs = *(img_sb4 as *const [u32; 4]);
        let ssbs = *(samp_sb4 as *const [u32; 4]);
        let m4 = *(mask4 as *const [i32; 4]);
        let mut active_bits = 0u8;
        let mut first_isb = 0u32;
        let mut first_ssb = 0u32;
        let mut all_same = true;
        for l in 0..4usize {
            if m4[l] != 0 {
                if active_bits == 0 {
                    first_isb = isbs[l];
                    first_ssb = ssbs[l];
                } else if isbs[l] != first_isb || ssbs[l] != first_ssb {
                    all_same = false;
                }
                active_bits |= 1u8 << l;
            }
        }
        if active_bits == 0 {
            core::ptr::write_bytes(out_rgba4, 0, 16);
            return;
        }
        if all_same {
            // Fast uniform path: zero scratch copies, dispatches directly to portable
            // `fearless_simd` quad kernels (`sample_2d_quad_fast_resolved`).
            super::quad_fast::vrooom_sample_2d_quad_uniform_dyn(
                desc, first_isb, first_ssb, u4, v4, extra4, flags, out_rgba4,
            );
            if active_bits != 0xF {
                for l in 0..4usize {
                    if (active_bits & (1u8 << l)) == 0 {
                        for c in 0..4usize {
                            *out_rgba4.add(c * 4 + l) = 0.0;
                        }
                    }
                }
            }
            return;
        }
        waterfall_quad_nu::<64, 64, 4>(
            img_sb4,
            Some(samp_sb4),
            mask4,
            out_rgba4,
            |isb, ssb, tmp| {
                super::quad_fast::vrooom_sample_2d_quad_uniform_dyn(
                    desc, isb, ssb, u4, v4, extra4, flags, tmp,
                );
            },
        );
    }
}

pub extern "C" fn vrooom_image_gather_quad_nu(
    desc: *const DescriptorTable,
    img_sb4: *const u32,
    samp_sb4: *const u32,
    mask4: *const i32,
    u4: *const f32,
    v4: *const f32,
    extra4: *const f32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    unsafe {
        waterfall_quad_nu::<16, 16, 4>(
            img_sb4,
            Some(samp_sb4),
            mask4,
            out_rgba4,
            |isb, ssb, tmp| {
                vrooom_image_gather_quad(desc, isb, ssb, u4, v4, extra4, flags, tmp);
            },
        );
    }
}

pub extern "C" fn vrooom_image_query_lod_quad_nu(
    desc: *const DescriptorTable,
    img_sb4: *const u32,
    samp_sb4: *const u32,
    mask4: *const i32,
    u4: *const f32,
    v4: *const f32,
    out_xy4: *mut f32,
) {
    unsafe {
        waterfall_quad_nu::<4, 8, 2>(img_sb4, Some(samp_sb4), mask4, out_xy4, |isb, ssb, tmp| {
            vrooom_image_query_lod_quad(desc, isb, ssb, u4, v4, tmp);
        });
    }
}

pub extern "C" fn vrooom_image_fetch_quad_nu(
    desc: *const DescriptorTable,
    img_sb4: *const u32,
    mask4: *const i32,
    x4: *const i32,
    y4: *const i32,
    lod_or_layer4: *const i32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    unsafe {
        waterfall_quad_nu::<16, 16, 4>(img_sb4, None, mask4, out_rgba4, |isb, _ssb, tmp| {
            vrooom_image_fetch_quad(desc, isb, x4, y4, lod_or_layer4, flags, tmp);
        });
    }
}

pub extern "C" fn vrooom_image_write_quad_nu(
    desc: *const DescriptorTable,
    img_sb4: *const u32,
    x4: *const i32,
    y4: *const i32,
    mask4: *const i32,
    rgba4: *const f32,
    layer_or_z4: *const i32,
    sample4: *const i32,
) {
    if img_sb4.is_null() || mask4.is_null() {
        return;
    }
    unsafe {
        let isbs = *(img_sb4 as *const [u32; 4]);
        let m4 = *(mask4 as *const [i32; 4]);
        let mut done = 0u8;
        for l in 0..4usize {
            if m4[l] == 0 || (done & (1u8 << l)) != 0 {
                continue;
            }
            let isb = isbs[l];
            let mut sub_mask = [0i32; 4];
            for k in l..4usize {
                if m4[k] != 0 && isbs[k] == isb {
                    sub_mask[k] = -1;
                    done |= 1u8 << k;
                }
            }
            vrooom_image_write_quad(
                desc,
                isb,
                x4,
                y4,
                sub_mask.as_ptr(),
                rgba4,
                layer_or_z4,
                sample4,
            );
        }
    }
}

// ============================================================================
// Pointer-Array Non-Uniform Waterfalls & Hardened Descriptor-Buffer Sanitizers
// ============================================================================

/// Shared 4-lane pointer-array non-uniform waterfall driver for `VK_EXT_descriptor_buffer`:
/// groups active lanes sharing the same `(img_ptr, samp_ptr)` pair and invokes `run`.
#[inline(always)]
unsafe fn waterfall_quad_nu_ptr<const SAVED_N: usize, const TMP_N: usize, const OUT_CH: usize>(
    img_ptrs4: *const *const DescriptorImageBinding,
    samp_ptrs4: Option<*const *const DescriptorSamplerBinding>,
    mask4: *const i32,
    out_ptr: *mut f32,
    mut run: impl FnMut(*const DescriptorImageBinding, *const DescriptorSamplerBinding, *mut f32),
) {
    if out_ptr.is_null() || img_ptrs4.is_null() || mask4.is_null() {
        return;
    }
    let sps = match samp_ptrs4 {
        Some(p) if p.is_null() => return,
        Some(p) => *(p as *const [*const DescriptorSamplerBinding; 4]),
        None => [core::ptr::null(); 4],
    };
    let ips = *(img_ptrs4 as *const [*const DescriptorImageBinding; 4]);
    let m4 = *(mask4 as *const [i32; 4]);
    let mut active_bits = 0u8;
    let mut first_ip = core::ptr::null();
    let mut first_sp = core::ptr::null();
    let mut all_same = true;
    for l in 0..4usize {
        if m4[l] != 0 {
            if active_bits == 0 {
                first_ip = ips[l];
                first_sp = sps[l];
            } else if ips[l] != first_ip || sps[l] != first_sp {
                all_same = false;
            }
            active_bits |= 1u8 << l;
        }
    }
    if active_bits == 0 {
        core::ptr::write_bytes(out_ptr, 0, OUT_CH * 4);
        return;
    }
    if all_same {
        run(first_ip, first_sp, out_ptr);
        if active_bits != 0xF {
            for l in 0..4usize {
                if (active_bits & (1u8 << l)) == 0 {
                    for c in 0..OUT_CH {
                        *out_ptr.add(c * 4 + l) = 0.0;
                    }
                }
            }
        }
        return;
    }
    let mut saved_in = [0.0f32; SAVED_N];
    core::ptr::copy_nonoverlapping(out_ptr, saved_in.as_mut_ptr(), SAVED_N);
    let mut acc = [0.0f32; 16];
    let mut done = 0u8;
    for l in 0..4usize {
        if m4[l] == 0 || (done & (1u8 << l)) != 0 {
            continue;
        }
        let ip = ips[l];
        let sp = sps[l];
        let mut sub = 0u8;
        for k in l..4usize {
            if m4[k] != 0 && ips[k] == ip && sps[k] == sp {
                sub |= 1u8 << k;
            }
        }
        done |= sub;
        let mut tmp = [0.0f32; TMP_N];
        tmp[..SAVED_N].copy_from_slice(&saved_in);
        run(ip, sp, tmp.as_mut_ptr());
        for k in 0..4usize {
            if (sub & (1u8 << k)) != 0 {
                for c in 0..OUT_CH {
                    acc[c * 4 + k] = tmp[c * 4 + k];
                }
            }
        }
    }
    core::ptr::copy_nonoverlapping(acc.as_ptr(), out_ptr, OUT_CH * 4);
}

pub unsafe extern "C" fn vrooom_sample_2d_quad_nu_ptr(
    img_ptrs4: *const *const DescriptorImageBinding,
    samp_ptrs4: *const *const DescriptorSamplerBinding,
    mask4: *const i32,
    u4: *const f32,
    v4: *const f32,
    extra4: *const f32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    waterfall_quad_nu_ptr::<64, 64, 4>(
        img_ptrs4,
        Some(samp_ptrs4),
        mask4,
        out_rgba4,
        |ip, sp, tmp| {
            super::quad_fast::vrooom_sample_2d_quad_fast_ptr(ip, sp, u4, v4, extra4, flags, tmp);
        },
    );
}

pub unsafe extern "C" fn vrooom_image_gather_quad_nu_ptr(
    img_ptrs4: *const *const DescriptorImageBinding,
    samp_ptrs4: *const *const DescriptorSamplerBinding,
    mask4: *const i32,
    u4: *const f32,
    v4: *const f32,
    extra4: *const f32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    waterfall_quad_nu_ptr::<16, 16, 4>(
        img_ptrs4,
        Some(samp_ptrs4),
        mask4,
        out_rgba4,
        |ip, sp, tmp| {
            vrooom_image_gather_quad_ptr(ip, sp, u4, v4, extra4, flags, tmp);
        },
    );
}

pub unsafe extern "C" fn vrooom_image_query_lod_quad_nu_ptr(
    img_ptrs4: *const *const DescriptorImageBinding,
    samp_ptrs4: *const *const DescriptorSamplerBinding,
    mask4: *const i32,
    u4: *const f32,
    v4: *const f32,
    out_xy4: *mut f32,
) {
    waterfall_quad_nu_ptr::<4, 8, 2>(
        img_ptrs4,
        Some(samp_ptrs4),
        mask4,
        out_xy4,
        |ip, sp, tmp| {
            vrooom_image_query_lod_quad_ptr(ip, sp, u4, v4, tmp);
        },
    );
}

pub unsafe extern "C" fn vrooom_image_fetch_quad_nu_ptr(
    img_ptrs4: *const *const DescriptorImageBinding,
    mask4: *const i32,
    x4: *const i32,
    y4: *const i32,
    lod_or_layer4: *const i32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    waterfall_quad_nu_ptr::<16, 16, 4>(img_ptrs4, None, mask4, out_rgba4, |ip, _sp, tmp| {
        vrooom_image_fetch_quad_ptr(ip, x4, y4, lod_or_layer4, flags, tmp);
    });
}

pub unsafe extern "C" fn vrooom_image_write_quad_nu_ptr(
    img_ptrs4: *const *const DescriptorImageBinding,
    x4: *const i32,
    y4: *const i32,
    mask4: *const i32,
    rgba4: *const f32,
    layer_or_z4: *const i32,
    sample4: *const i32,
) {
    if img_ptrs4.is_null() || mask4.is_null() {
        return;
    }
    let ips = *(img_ptrs4 as *const [*const DescriptorImageBinding; 4]);
    let m4 = *(mask4 as *const [i32; 4]);
    let mut done = 0u8;
    for l in 0..4usize {
        if m4[l] == 0 || (done & (1u8 << l)) != 0 {
            continue;
        }
        let ip = ips[l];
        let mut sub_mask = [0i32; 4];
        for k in l..4usize {
            if m4[k] != 0 && ips[k] == ip {
                sub_mask[k] = -1;
                done |= 1u8 << k;
            }
        }
        vrooom_image_write_quad_ptr(ip, x4, y4, sub_mask.as_ptr(), rgba4, layer_or_z4, sample4);
    }
}

/// Race-free atomic byte/word snapshot of a POD descriptor from app-writable
/// `VK_EXT_descriptor_buffer` memory (immune to concurrent host-thread writes / TSan).
#[inline]
unsafe fn atomic_copy_pod<T: Copy>(raw: *const T) -> T {
    use core::sync::atomic::{AtomicU64, AtomicU8, Ordering};
    let mut dst = core::mem::MaybeUninit::<T>::uninit();
    let len = core::mem::size_of::<T>();
    if len.is_multiple_of(8) && (raw as usize).is_multiple_of(8) {
        let src_words = raw as *const AtomicU64;
        let dst_words = dst.as_mut_ptr() as *mut u64;
        let n = len / 8;
        for i in 0..n {
            core::ptr::write_unaligned(
                dst_words.add(i),
                (*src_words.add(i)).load(Ordering::Relaxed),
            );
        }
    } else {
        let src_bytes = raw as *const AtomicU8;
        let dst_bytes = dst.as_mut_ptr() as *mut u8;
        for i in 0..len {
            *dst_bytes.add(i) = (*src_bytes.add(i)).load(Ordering::Relaxed);
        }
    }
    dst.assume_init()
}

/// Hardened TOCTOU-safe stack copy + sanitization of a 128 B `VK_EXT_descriptor_buffer` image
/// descriptor. Re-derives `layout_kind`, `bpp`, `block_w`, `block_h`, `fmt_codec_id`, clears
/// `IMG_CHROMA_UNCACHED_RO` (preventing `SharedCachePool` key forgery), enforces union tag
/// invariants (`samples` vs `mips` vs `ycbcr`), and validates every backing data pointer
/// range against `validate_range`.
pub unsafe fn sanitize_db_image_copy(
    raw: *const DescriptorImageBinding,
    validate_range: impl Fn(u64, u64) -> bool,
) -> Option<DescriptorImageBinding> {
    if raw.is_null() {
        return None;
    }
    let mut img = atomic_copy_pod(raw);
    if img.ptr.is_null()
        || img.size == 0
        || img.width == 0
        || img.height == 0
        || img.depth == 0
        || !validate_range(img.ptr as u64, img.size)
    {
        return None;
    }
    // Strip uncached-RO flag so forged strides can never alias SharedCachePool tiles.
    img.chroma_flags &= !crate::abi::IMG_CHROMA_UNCACHED_RO;

    let fmt = img.format;
    let layout_kind = if crate::astc::is_astc_ldr_format(fmt) {
        IMG_LAYOUT_ASTC_LDR
    } else if crate::etc2::is_etc2_eac_format(fmt) {
        IMG_LAYOUT_ETC2_EAC
    } else if crate::bc::is_bc_format(fmt) {
        IMG_LAYOUT_BC
    } else if crate::ycbcr::is_supported_ycbcr_format(fmt) {
        if crate::ycbcr::ycbcr_plane_count(fmt) > 1 {
            IMG_LAYOUT_YCBCR_MULTIPLANE
        } else {
            IMG_LAYOUT_YCBCR_PACKED422
        }
    } else {
        IMG_LAYOUT_LINEAR
    };
    img.layout_kind = layout_kind;

    if layout_kind == IMG_LAYOUT_YCBCR_MULTIPLANE {
        img.bpp = if fmt == crate::ycbcr::VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16 {
            2
        } else {
            1
        };
        img.block_w = 1;
        img.block_h = 1;
        img.samples = 1;
        img.base_mip = 0;
        img.mip_count = 1;
        // Preserve valid Android AHB 3-lockPlane encodings of 2-plane NV12/P010 while
        // preventing forged chroma_flags (0/1) from misrouting plane selection.
        let fmt_planes = crate::ycbcr::ycbcr_plane_count(fmt);
        let flag_planes = (img.chroma_flags >> 2) & 0x3;
        let planes = if flag_planes == 3 { 3 } else { fmt_planes };
        let (dx, dy) = crate::ycbcr::ycbcr_chroma_div(fmt);
        img.chroma_flags = (planes << 2) | u8::from(dx > 1) | (u8::from(dy > 1) << 1);
        let y = &mut img.aux.ycbcr;
        for p in 0..2usize {
            let need = (p == 0 && planes >= 2) || (p == 1 && planes >= 3);
            if need {
                if y.plane_ptrs[p].is_null()
                    || y.plane_sizes[p] == 0
                    || !validate_range(y.plane_ptrs[p] as u64, y.plane_sizes[p])
                {
                    return None;
                }
            } else {
                y.plane_ptrs[p] = core::ptr::null_mut();
                y.plane_sizes[p] = 0;
            }
        }
    } else {
        let info = vrooom_vk::formats::format_info(fmt)?;
        img.bpp = vrooom_vk::depth_stencil_bpp(fmt)
            .map_or(info.block_size, |b| b as u8)
            .max(1);
        img.block_w = info.block_extent[0].max(1);
        img.block_h = info.block_extent[1].max(1);
        if img.samples > 1 {
            img.samples = if img.samples <= 2 { 2 } else { 4 };
            img.base_mip = 0;
            img.mip_count = 1;
        } else {
            img.samples = 1;
            img.base_mip = img.base_mip.min((MAX_MIP_LEVELS as u8) - 1);
            img.mip_count = img
                .mip_count
                .clamp(1, (MAX_MIP_LEVELS as u8).saturating_sub(img.base_mip));
        }
    }
    img.layer_count = img.layer_count.max(1);
    img.fmt_codec_id = resolve_fmt_codec_id(fmt, img.aspect_mask as u32);
    // Allow interleaved single-plane AHB chroma views (pixel_stride up to 4*bpp) while
    // rejecting extreme forged strides.
    let max_px_stride = img.bpp.saturating_mul(4);
    if img.plane0_pixel_stride > max_px_stride {
        img.plane0_pixel_stride = max_px_stride;
    }
    if img.view_type == VIEW_TYPE_BUFFER {
        let max_texels = (img.size / (img.bpp.max(1) as u64)).min(i32::MAX as u64) as u32;
        img.width = img.width.min(max_texels).max(1);
        img.height = 1;
        img.depth = 1;
    } else {
        const MAX_DIM: u32 = 16384;
        img.width = img.width.min(MAX_DIM);
        img.height = img.height.min(MAX_DIM);
        img.depth = img.depth.min(2048);
    }
    Some(img)
}

/// Hardened TOCTOU-safe stack copy + sanitization of a 64 B `VK_EXT_descriptor_buffer` sampler.
#[inline]
pub unsafe fn sanitize_db_sampler_copy(
    raw: *const DescriptorSamplerBinding,
) -> DescriptorSamplerBinding {
    if raw.is_null() {
        return DescriptorSamplerBinding::default();
    }
    let mut s = atomic_copy_pod(raw);
    if !s.max_anisotropy.is_finite() {
        s.max_anisotropy = 1.0;
    } else {
        s.max_anisotropy = s.max_anisotropy.clamp(1.0, 16.0);
    }
    if !s.mip_lod_bias.is_finite() {
        s.mip_lod_bias = 0.0;
    }
    if !s.min_lod.is_finite() {
        s.min_lod = 0.0;
    }
    if !s.max_lod.is_finite() {
        s.max_lod = 1000.0;
    }
    if s.max_lod < s.min_lod {
        s.max_lod = s.min_lod;
    }
    s
}
