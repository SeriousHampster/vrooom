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

//! Fast specialized quad & wave samplers: mipmapped/anisotropic RGBA8, tile-cached quad,
//! compressed ASTC/ETC2 block-cached wave samplers, LOD planner, and non-uniform fallback.

use crate::abi::{
    DescriptorImageBinding, DescriptorSamplerBinding, DescriptorTable, TexWaveRequest,
    WaveSampleFn, IMG_CHROMA_UNCACHED_RO, IMG_LAYOUT_ASTC_LDR, IMG_LAYOUT_BC, IMG_LAYOUT_ETC2_EAC,
    IMG_LAYOUT_LINEAR, MAX_MIP_LEVELS,
};
use crate::shared_cache::{SharedCachePool, TexTilePin};
use vrooom_vk::SRGB_TO_LINEAR_TABLE;

use super::formats::*;
use super::scalar_ops::{kill_tex_enabled, lerp4, lookup_img_samp, sample_2d_quad_resolved};
use super::wave_simd::sample_quad_rgba8_soa_dispatch;
use super::*;

/// Quad-hoisted 2D/Cube-face level fetch returning SoA `[[f32; 4]; 4]` (`[R4, G4, B4, A4]`)
/// before the view swizzle.
#[inline(always)]
pub(super) unsafe fn sample_quad_rgba8_level_soa<const BGRA: bool, const SRGB: bool>(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    mip: u32,
    layer: u32,
    u: &[f32; 4],
    v: &[f32; 4],
    linear: bool,
) -> [[f32; 4]; 4] {
    if (img.chroma_flags & IMG_CHROMA_UNCACHED_RO) != 0
        && SharedCachePool::is_tex_cache_enabled()
        && SharedCachePool::try_global().is_some()
    {
        return sample_quad_rgba8_cached_soa::<BGRA, SRGB>(img, samp, mip, layer, u, v, linear);
    }
    let rel_mip = (img.base_mip as u32 + mip).min((MAX_MIP_LEVELS - 1) as u32);
    let mw = mip_dim(img.width, rel_mip) as i32;
    let mh = mip_dim(img.height, rel_mip) as i32;
    let stride = img.mip_stride(rel_mip) as usize;
    let base_off = ((img.base_layer as u32 + layer) as u64)
        .saturating_mul(img.layer_stride)
        .saturating_add(img.mip_offset(rel_mip)) as usize;
    let min_bytes = (mh.saturating_sub(1) as u64)
        .saturating_mul(stride as u64)
        .saturating_add((mw as u64).saturating_mul(4));
    if mw <= 0 || mh <= 0 || (base_off as u64).saturating_add(min_bytes) > img.size {
        let c = robust_oob_texel_unswizzled(img, false);
        return [[c[0]; 4], [c[1]; 4], [c[2]; 4], [c[3]; 4]];
    }
    let base_ptr = img.ptr.add(base_off);
    let au = samp.address_u;
    let av = samp.address_v;
    if linear {
        sample_quad_rgba8_soa_dispatch::<BGRA, SRGB, true>(base_ptr, mw, mh, stride, au, av, u, v)
    } else {
        sample_quad_rgba8_soa_dispatch::<BGRA, SRGB, false>(base_ptr, mw, mh, stride, au, av, u, v)
    }
}

/// Fast monomorphized single-mip 2D quad sampler entrypoint (`SpecializedSampleFn` ABI).
/// Bypasses LOD/log2/flags/dim checks completely and runs the vectorized AVX2+FMA quad kernel.
pub unsafe extern "C" fn vrooom_sample_2d_single_mip_fast<
    const BGRA: bool,
    const SRGB: bool,
    const LINEAR: bool,
>(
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
    let u = &*(u4 as *const [f32; 4]);
    let v = &*(v4 as *const [f32; 4]);
    let soa = sample_quad_rgba8_level_soa::<BGRA, SRGB>(img, samp, 0, 0, u, v, LINEAR);
    core::ptr::copy_nonoverlapping(soa.as_ptr() as *const f32, out_rgba4, 16);
}

/// Resolved 4-lane (2×2 quad) mipmapped & anisotropic 2D RGBA8/BGRA8 (UNORM/sRGB) sampler.
#[inline]
pub(super) unsafe fn sample_2d_mip_rgba8_resolved<const BGRA: bool, const SRGB: bool>(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    u4: *const f32,
    v4: *const f32,
    extra4: *const f32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    crate::hist::record_quad_sample(crate::hist::SamplePath::QuadSimd, img, samp, flags);
    let u = &*(u4 as *const [f32; 4]);
    let v = &*(v4 as *const [f32; 4]);
    let is_explicit = (flags & SAMPLE_FLAG_EXPLICIT_LOD) != 0;
    let has_bias = (flags & SAMPLE_FLAG_BIAS) != 0;
    let max_mip_idx = (img.mip_count as u32).max(1) - 1;
    let max_mip_f = max_mip_idx as f32;
    let samp_min_lod = samp.min_lod;
    let samp_max_lod = samp.max_lod.max(samp_min_lod);
    let mag_lin = samp.mag_filter == VK_FILTER_LINEAR;
    let min_lin = samp.min_filter == VK_FILTER_LINEAR;
    let mip_lin = samp.mipmap_mode == VK_SAMPLER_MIPMAP_MODE_LINEAR;

    if is_explicit {
        let e = if extra4.is_null() {
            [0.0f32; 4]
        } else {
            *(extra4 as *const [f32; 4])
        };
        // Vulkan §16.7.1: explicit Lod sets lambda_base = Lod, then adds clamped mipLodBias.
        let lod_bias = clamp_lod_bias(samp.mip_lod_bias, 0.0);
        let l0 = (e[0] + lod_bias).clamp(samp_min_lod, samp_max_lod);
        let l1 = (e[1] + lod_bias).clamp(samp_min_lod, samp_max_lod);
        let l2 = (e[2] + lod_bias).clamp(samp_min_lod, samp_max_lod);
        let l3 = (e[3] + lod_bias).clamp(samp_min_lod, samp_max_lod);
        if l0 == l1 && l1 == l2 && l2 == l3 {
            let use_lin = if l0 <= 0.0 { mag_lin } else { min_lin };
            let d = l0.clamp(0.0, max_mip_f);
            let q_soa = if max_mip_idx == 0 || !mip_lin {
                let m = nearest_mip_from_lod(d, max_mip_idx);
                sample_quad_rgba8_level_soa::<BGRA, SRGB>(img, samp, m, 0, u, v, use_lin)
            } else {
                let (m0, m1, frac) = trilinear_mip_pair(d, max_mip_idx);
                if m0 == m1 {
                    sample_quad_rgba8_level_soa::<BGRA, SRGB>(img, samp, m0, 0, u, v, use_lin)
                } else {
                    let c0 =
                        sample_quad_rgba8_level_soa::<BGRA, SRGB>(img, samp, m0, 0, u, v, use_lin);
                    let c1 =
                        sample_quad_rgba8_level_soa::<BGRA, SRGB>(img, samp, m1, 0, u, v, use_lin);
                    lerp_soa_quad(&c0, &c1, frac)
                }
            };
            store_soa_quad(out_rgba4, &q_soa);
            return;
        }
        let lods = [l0, l1, l2, l3];
        for lane in 0..4 {
            let lambda_prime = lods[lane];
            let use_lin = if lambda_prime <= 0.0 {
                mag_lin
            } else {
                min_lin
            };
            let lod = lambda_prime.clamp(0.0, max_mip_f);
            let rgba = sample_lane_rgba8_aniso_fast::<BGRA, SRGB>(
                img,
                samp,
                0,
                u[lane],
                v[lane],
                0.0,
                0.0,
                1,
                lod,
                use_lin,
                max_mip_idx,
            );
            *out_rgba4.add(lane) = rgba[0];
            *out_rgba4.add(1 * 4 + lane) = rgba[1];
            *out_rgba4.add(2 * 4 + lane) = rgba[2];
            *out_rgba4.add(3 * 4 + lane) = rgba[3];
        }
        return;
    }

    let base_w = mip_dim(img.width, img.base_mip as u32) as f32;
    let base_h = mip_dim(img.height, img.base_mip as u32) as f32;
    let use_aniso = samp.anisotropy_enable != 0 && samp.max_anisotropy > 1.0;

    let (base_lambda, ax_u, ax_v, aniso_n) = if use_aniso {
        let inv_w = 1.0 / base_w.max(1.0);
        let inv_h = 1.0 / base_h.max(1.0);
        let max_aniso = samp.max_anisotropy.clamp(1.0, 16.0);
        let dudx = (u[1] - u[0]) * base_w;
        let dvdx = (v[1] - v[0]) * base_h;
        let dudy = (u[2] - u[0]) * base_w;
        let dvdy = (v[2] - v[0]) * base_h;
        let px = (dudx * dudx + dvdx * dvdx).sqrt();
        let py = (dudy * dudy + dvdy * dvdy).sqrt();
        let p_max = px.max(py);
        let p_min = px.min(py);
        let eta = aniso_ratio(p_max, p_min, max_aniso);
        let n = (fast_ceil_i32(eta).max(1) as u32).min(16);
        let (au, av) = if n > 1 {
            if px >= py {
                (dudx * inv_w, dvdx * inv_h)
            } else {
                (dudy * inv_w, dvdy * inv_h)
            }
        } else {
            (0.0, 0.0)
        };
        let rho = p_max / eta.max(1.0);
        let bl = footprint_log2(rho);
        (bl, au, av, n)
    } else {
        let dudx = (u[1] - u[0]) * base_w;
        let dvdx = (v[1] - v[0]) * base_h;
        let dudy = (u[2] - u[0]) * base_w;
        let dvdy = (v[2] - v[0]) * base_h;
        let rho_sq = (dudx * dudx + dvdx * dvdx).max(dudy * dudy + dvdy * dvdy);
        let bl = 0.5 * footprint_log2(rho_sq);
        (bl, 0.0, 0.0, 1u32)
    };

    let bias_opt = if !has_bias || extra4.is_null() {
        Some(0.0f32)
    } else {
        let e = *(extra4 as *const [f32; 4]);
        if e[0] == e[1] && e[1] == e[2] && e[2] == e[3] {
            Some(e[0])
        } else {
            None
        }
    };

    if let Some(bias) = bias_opt {
        let lambda_prime = (base_lambda + clamp_lod_bias(samp.mip_lod_bias, bias))
            .clamp(samp_min_lod, samp_max_lod);
        let use_lin = if lambda_prime <= 0.0 {
            mag_lin
        } else {
            min_lin
        };
        let lod = lambda_prime.clamp(0.0, max_mip_f);
        let q_soa = if max_mip_idx == 0 || !mip_lin {
            let m = nearest_mip_from_lod(lod, max_mip_idx);
            sample_quad_rgba8_aniso_level_soa::<BGRA, SRGB>(
                img, samp, m, 0, u, v, ax_u, ax_v, aniso_n, use_lin,
            )
        } else {
            let (m0, m1, frac) = trilinear_mip_pair(lod, max_mip_idx);
            if m0 == m1 {
                sample_quad_rgba8_aniso_level_soa::<BGRA, SRGB>(
                    img, samp, m0, 0, u, v, ax_u, ax_v, aniso_n, use_lin,
                )
            } else {
                let c0 = sample_quad_rgba8_aniso_level_soa::<BGRA, SRGB>(
                    img, samp, m0, 0, u, v, ax_u, ax_v, aniso_n, use_lin,
                );
                let c1 = sample_quad_rgba8_aniso_level_soa::<BGRA, SRGB>(
                    img, samp, m1, 0, u, v, ax_u, ax_v, aniso_n, use_lin,
                );
                lerp_soa_quad(&c0, &c1, frac)
            }
        };
        store_soa_quad(out_rgba4, &q_soa);
    } else {
        let e = *(extra4 as *const [f32; 4]);
        for lane in 0..4 {
            let lambda_prime = (base_lambda + clamp_lod_bias(samp.mip_lod_bias, e[lane]))
                .clamp(samp_min_lod, samp_max_lod);
            let use_lin = if lambda_prime <= 0.0 {
                mag_lin
            } else {
                min_lin
            };
            let lod = lambda_prime.clamp(0.0, max_mip_f);
            let rgba = sample_lane_rgba8_aniso_fast::<BGRA, SRGB>(
                img,
                samp,
                0,
                u[lane],
                v[lane],
                ax_u,
                ax_v,
                aniso_n,
                lod,
                use_lin,
                max_mip_idx,
            );
            *out_rgba4.add(lane) = rgba[0];
            *out_rgba4.add(1 * 4 + lane) = rgba[1];
            *out_rgba4.add(2 * 4 + lane) = rgba[2];
            *out_rgba4.add(3 * 4 + lane) = rgba[3];
        }
    }
}

/// Fast 4-lane (2×2 quad) mipmapped & anisotropic 2D RGBA8/BGRA8 (UNORM/sRGB) sampler.
/// Handles implicit LOD, LOD bias, explicit LOD (ignoring anisotropy per Vulkan §16.9.1),
/// and 2×–16× anisotropic filtering via quad-centered derivatives + 4-lane AVX2/SSE2 taps.
pub unsafe extern "C" fn vrooom_sample_2d_mip_rgba8_fast<const BGRA: bool, const SRGB: bool>(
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
        core::ptr::write_bytes(out_rgba4, 0, 16);
        return;
    };
    sample_2d_mip_rgba8_resolved::<BGRA, SRGB>(img, samp, u4, v4, extra4, flags, out_rgba4);
}

/// `vrooom_sample_2d_single_mip_fast` / `_cached` for views with a non-identity swizzle.
///
/// # Safety
/// Same contract as `vrooom_sample_2d_single_mip_fast`.
pub unsafe extern "C" fn vrooom_sample_2d_single_mip_swizzled<
    const BGRA: bool,
    const SRGB: bool,
    const LINEAR: bool,
    const CACHED: bool,
>(
    desc: *const DescriptorTable,
    img_sb: u32,
    samp_sb: u32,
    u4: *const f32,
    v4: *const f32,
    _extra4: *const f32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    let Some((img, samp)) = lookup_img_samp(desc, img_sb, samp_sb) else {
        core::ptr::write_bytes(out_rgba4, 0, 16);
        return;
    };
    crate::hist::record_quad_sample(crate::hist::SamplePath::QuadSimd, img, samp, flags);
    let u = &*(u4 as *const [f32; 4]);
    let v = &*(v4 as *const [f32; 4]);
    let soa = if CACHED {
        sample_quad_rgba8_cached_soa::<BGRA, SRGB>(img, samp, 0, 0, u, v, LINEAR)
    } else {
        sample_quad_rgba8_level_soa::<BGRA, SRGB>(img, samp, 0, 0, u, v, LINEAR)
    };
    store_soa_quad(out_rgba4, &apply_swizzle_soa(&soa, img.swizzle));
}

/// `vrooom_sample_2d_mip_rgba8_fast` for views with a non-identity swizzle.
///
/// # Safety
/// Same contract as `vrooom_sample_2d_mip_rgba8_fast`.
pub unsafe extern "C" fn vrooom_sample_2d_mip_rgba8_swizzled<const BGRA: bool, const SRGB: bool>(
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
        core::ptr::write_bytes(out_rgba4, 0, 16);
        return;
    };
    let mut soa = [[0.0f32; 4]; 4];
    sample_2d_mip_rgba8_resolved::<BGRA, SRGB>(
        img,
        samp,
        u4,
        v4,
        extra4,
        flags,
        soa.as_mut_ptr() as *mut f32,
    );
    store_soa_quad(out_rgba4, &apply_swizzle_soa(&soa, img.swizzle));
}

/// Fast dynamic quad sampler dispatcher over pre-resolved `(img, samp)` bindings.
///
/// Routes eligible 2D `RGBA8`/`BGRA8` (`UNORM`/`SRGB`, single-mip, mipmapped, anisotropic,
/// swizzled, or tile-cached RO) directly into the portable `fearless_simd` quad kernels,
/// falling back to `sample_2d_quad_resolved` for all other formats, dimensions, or options.
/// Shared by Phase 2 bindless/dynamic descriptor sampling and `VK_EXT_descriptor_buffer`.
#[inline]
pub unsafe fn sample_2d_quad_fast_resolved(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    u4: *const f32,
    v4: *const f32,
    extra4: *const f32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    if kill_tex_enabled() {
        for lane in 0..4 {
            *out_rgba4.add(lane) = 0.5;
            *out_rgba4.add(4 + lane) = 0.5;
            *out_rgba4.add(8 + lane) = 0.5;
            *out_rgba4.add(12 + lane) = 1.0;
        }
        return;
    }
    if img.ptr.is_null() {
        core::ptr::write_bytes(out_rgba4, 0, 16);
        return;
    }
    const SLOW_FLAGS: u32 = SAMPLE_FLAG_DREF
        | SAMPLE_FLAG_CONST_OFFSET
        | SAMPLE_FLAG_DYN_OFFSET
        | SAMPLE_FLAG_ARRAYED
        | SAMPLE_FLAG_DIM_1D
        | SAMPLE_FLAG_DIM_3D
        | SAMPLE_FLAG_DIM_CUBE
        | SAMPLE_FLAG_HAS_GRAD
        | SAMPLE_FLAG_HAS_MIN_LOD
        | SAMPLE_FLAG_DIM_BUFFER;
    if (flags & SLOW_FLAGS) == 0
        && img.view_type == 1 /* VK_IMAGE_VIEW_TYPE_2D */
        && img.layout_kind == IMG_LAYOUT_LINEAR
        && img.bpp == 4
        && img.plane0_pixel_stride <= img.bpp
        && img.samples <= 1
        && (img.aspect_mask as u32 & VK_IMAGE_ASPECT_STENCIL_BIT) == 0
        && samp.unnormalized == 0
        && samp.ycbcr_enable == 0
        && samp.address_u != VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
        && samp.address_v != VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
        && img.swizzle.iter().all(|&s| s <= 6)
    {
        let rgba8_kind = match img.format {
            VK_FORMAT_R8G8B8A8_UNORM | VK_FORMAT_A8B8G8R8_UNORM_PACK32 => Some((false, false)),
            VK_FORMAT_B8G8R8A8_UNORM => Some((true, false)),
            VK_FORMAT_R8G8B8A8_SRGB | VK_FORMAT_A8B8G8R8_SRGB_PACK32 => Some((false, true)),
            VK_FORMAT_B8G8R8A8_SRGB => Some((true, true)),
            _ => None,
        };
        if let Some((bgra, srgb)) = rgba8_kind {
            let is_explicit = (flags & SAMPLE_FLAG_EXPLICIT_LOD) != 0;
            let aniso_eff =
                samp.anisotropy_enable != 0 && samp.max_anisotropy > 1.0 && !is_explicit;
            let single_mip_noop =
                img.mip_count <= 1 && !aniso_eff && samp.mag_filter == samp.min_filter;
            let id_swiz = is_identity_swizzle(img.swizzle);
            if single_mip_noop {
                crate::hist::record_quad_sample(
                    crate::hist::SamplePath::QuadSimd,
                    img,
                    samp,
                    flags,
                );
                let u = &*(u4 as *const [f32; 4]);
                let v = &*(v4 as *const [f32; 4]);
                let linear = samp.mag_filter == VK_FILTER_LINEAR;
                let soa = match (bgra, srgb) {
                    (false, false) => {
                        sample_quad_rgba8_level_soa::<false, false>(img, samp, 0, 0, u, v, linear)
                    }
                    (true, false) => {
                        sample_quad_rgba8_level_soa::<true, false>(img, samp, 0, 0, u, v, linear)
                    }
                    (false, true) => {
                        sample_quad_rgba8_level_soa::<false, true>(img, samp, 0, 0, u, v, linear)
                    }
                    (true, true) => {
                        sample_quad_rgba8_level_soa::<true, true>(img, samp, 0, 0, u, v, linear)
                    }
                };
                if id_swiz {
                    store_soa_quad(out_rgba4, &soa);
                } else {
                    store_soa_quad(out_rgba4, &apply_swizzle_soa(&soa, img.swizzle));
                }
                return;
            }
            if id_swiz {
                match (bgra, srgb) {
                    (false, false) => sample_2d_mip_rgba8_resolved::<false, false>(
                        img, samp, u4, v4, extra4, flags, out_rgba4,
                    ),
                    (true, false) => sample_2d_mip_rgba8_resolved::<true, false>(
                        img, samp, u4, v4, extra4, flags, out_rgba4,
                    ),
                    (false, true) => sample_2d_mip_rgba8_resolved::<false, true>(
                        img, samp, u4, v4, extra4, flags, out_rgba4,
                    ),
                    (true, true) => sample_2d_mip_rgba8_resolved::<true, true>(
                        img, samp, u4, v4, extra4, flags, out_rgba4,
                    ),
                }
                return;
            }
            let mut soa = [[0.0f32; 4]; 4];
            let dst = soa.as_mut_ptr() as *mut f32;
            match (bgra, srgb) {
                (false, false) => sample_2d_mip_rgba8_resolved::<false, false>(
                    img, samp, u4, v4, extra4, flags, dst,
                ),
                (true, false) => sample_2d_mip_rgba8_resolved::<true, false>(
                    img, samp, u4, v4, extra4, flags, dst,
                ),
                (false, true) => sample_2d_mip_rgba8_resolved::<false, true>(
                    img, samp, u4, v4, extra4, flags, dst,
                ),
                (true, true) => sample_2d_mip_rgba8_resolved::<true, true>(
                    img, samp, u4, v4, extra4, flags, dst,
                ),
            }
            store_soa_quad(out_rgba4, &apply_swizzle_soa(&soa, img.swizzle));
            return;
        }
    }
    sample_2d_quad_resolved::<true>(img, samp, u4, v4, extra4, flags, out_rgba4);
}

/// Pointer-based portable `fearless_simd` 4-lane quad sampler entrypoint.
/// Used by dynamic/bindless uniform sampling and `VK_EXT_descriptor_buffer` pipelines.
pub unsafe extern "C" fn vrooom_sample_2d_quad_fast_ptr(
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
    if img.is_null() || samp.is_null() {
        core::ptr::write_bytes(out_rgba4, 0, 16);
        return;
    }
    sample_2d_quad_fast_resolved(&*img, &*samp, u4, v4, extra4, flags, out_rgba4);
}

/// Uniform-descriptor dynamic 4-lane quad sampler (`SpecializedSampleFn` ABI): resolves
/// `(img_sb, samp_sb)` via `DescriptorTable::lookup_{image,sampler}` and dispatches to
/// the portable `fearless_simd` quad fast paths with zero `SamplerHelperCache` lock.
pub unsafe extern "C" fn vrooom_sample_2d_quad_uniform_dyn(
    desc: *const DescriptorTable,
    img_sb: u32,
    samp_sb: u32,
    u4: *const f32,
    v4: *const f32,
    extra4: *const f32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    if out_rgba4.is_null() {
        return;
    }
    if kill_tex_enabled() {
        for lane in 0..4 {
            *out_rgba4.add(lane) = 0.5;
            *out_rgba4.add(4 + lane) = 0.5;
            *out_rgba4.add(8 + lane) = 0.5;
            *out_rgba4.add(12 + lane) = 1.0;
        }
        return;
    }
    let Some((img, samp)) = lookup_img_samp(desc, img_sb, samp_sb) else {
        core::ptr::write_bytes(out_rgba4, 0, 16);
        return;
    };
    sample_2d_quad_fast_resolved(img, samp, u4, v4, extra4, flags, out_rgba4);
}

/// Select the fastest portable `fearless_simd` 64-lane `WaveSampleFn` for a live
/// `(img, samp, flags)` descriptor pair without hitting `SamplerHelperCache`.
#[inline]
pub fn select_wave_sampler_for_binding(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    flags: u32,
) -> WaveSampleFn {
    if kill_tex_enabled() {
        return vrooom_sample_wave_kill;
    }
    const UNSUP_FLAGS: u32 = SAMPLE_FLAG_DREF
        | SAMPLE_FLAG_ARRAYED
        | SAMPLE_FLAG_CONST_OFFSET
        | SAMPLE_FLAG_DYN_OFFSET
        | SAMPLE_FLAG_HAS_GRAD
        | SAMPLE_FLAG_HAS_MIN_LOD
        | SAMPLE_FLAG_DIM_1D
        | SAMPLE_FLAG_DIM_3D
        | SAMPLE_FLAG_DIM_BUFFER;
    if (flags & UNSUP_FLAGS) != 0
        || img.plane0_pixel_stride > img.bpp
        || img.samples > 1
        || (img.aspect_mask as u32 & VK_IMAGE_ASPECT_STENCIL_BIT) != 0
        || samp.ycbcr_enable != 0
        || samp.unnormalized != 0
        || !is_identity_swizzle(img.swizzle)
    {
        return vrooom_sample_wave_fallback;
    }
    let is_cube = (flags & SAMPLE_FLAG_DIM_CUBE) != 0;
    let is_explicit = (flags & SAMPLE_FLAG_EXPLICIT_LOD) != 0;
    let has_border = samp.address_u == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
        || samp.address_v == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    if has_border && samp.border_swizzle_enable != 0 && !is_identity_swizzle(samp.border_swizzle) {
        return vrooom_sample_wave_fallback;
    }
    let aniso_eff = samp.anisotropy_enable != 0 && samp.max_anisotropy > 1.0 && !is_explicit;
    let single_mip_noop = img.mip_count <= 1 && !aniso_eff && samp.mag_filter == samp.min_filter;
    let is_uncached_ro = (img.chroma_flags & IMG_CHROMA_UNCACHED_RO) != 0
        && SharedCachePool::is_tex_cache_enabled()
        && SharedCachePool::try_global().is_some();

    let rgba8_opt = if img.bpp == 4 {
        match img.format {
            VK_FORMAT_R8G8B8A8_UNORM | VK_FORMAT_A8B8G8R8_UNORM_PACK32 => Some((false, false)),
            VK_FORMAT_B8G8R8A8_UNORM => Some((true, false)),
            VK_FORMAT_R8G8B8A8_SRGB | VK_FORMAT_A8B8G8R8_SRGB_PACK32 => Some((false, true)),
            VK_FORMAT_B8G8R8A8_SRGB => Some((true, true)),
            _ => None,
        }
    } else {
        None
    };
    if has_border {
        if !matches!(samp.border_color, 0 | 2 | 4)
            || is_cube
            || img.view_type != 1
            || img.layout_kind != IMG_LAYOUT_LINEAR
            || is_uncached_ro
            || aniso_eff
            || rgba8_opt.is_none()
        {
            return vrooom_sample_wave_fallback;
        }
    }
    if !aniso_eff && !is_explicit && !is_cube && img.view_type == 1 {
        if img.layout_kind == IMG_LAYOUT_ASTC_LDR
            && img.bpp == 16
            && crate::astc::astc_ldr_info(img.format)
                .is_some_and(|(bw, bh, _)| img.block_w == bw as u8 && img.block_h == bh as u8)
        {
            if crate::astc::is_astc_srgb_le8_format(img.format) {
                return select_wave_compressed_8bit(true, true);
            }
            if crate::astc::is_astc_unorm_format(img.format) {
                return select_wave_compressed_8bit(true, false);
            }
        }
        if img.layout_kind == IMG_LAYOUT_ETC2_EAC
            && crate::etc2::is_etc2_8bit_format(img.format)
            && img.bpp == crate::etc2::etc2_eac_block_bytes(img.format) as u8
            && img.block_w == 4
            && img.block_h == 4
        {
            return select_wave_compressed_8bit(
                false,
                crate::etc2::is_etc2_srgb_format(img.format),
            );
        }
        if img.layout_kind == IMG_LAYOUT_BC
            && crate::bc::is_bc_8bit_format(img.format)
            && img.bpp == crate::bc::bc_block_bytes(img.format) as u8
            && img.block_w == 4
            && img.block_h == 4
        {
            return select_wave_compressed_bc_8bit(crate::bc::is_bc_srgb_format(img.format));
        }
    }
    if img.layout_kind != IMG_LAYOUT_LINEAR {
        return vrooom_sample_wave_fallback;
    }
    let addr_mode = if has_border {
        3u8
    } else if samp.address_u == VK_SAMPLER_ADDRESS_MODE_REPEAT
        && samp.address_v == VK_SAMPLER_ADDRESS_MODE_REPEAT
    {
        0u8
    } else if samp.address_u == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
        && samp.address_v == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
    {
        1u8
    } else {
        2u8
    };
    let mag_lin = samp.mag_filter == VK_FILTER_LINEAR;
    let mip_lin = samp.mipmap_mode == VK_SAMPLER_MIPMAP_MODE_LINEAR;

    if is_uncached_ro {
        if single_mip_noop && !is_cube && img.view_type == 1 {
            if let Some((bgra, srgb)) = rgba8_opt {
                return select_wave_cached_rgba8(bgra, srgb, mag_lin, addr_mode);
            }
        }
        return vrooom_sample_wave_fallback;
    }
    if aniso_eff {
        if !is_cube && img.view_type == 1 {
            if let Some((bgra, srgb)) = rgba8_opt {
                return select_wave_rgba8_aniso(bgra, srgb);
            }
        }
        return vrooom_sample_wave_fallback;
    }
    if (img.format == VK_FORMAT_R8_UNORM || img.format == VK_FORMAT_A8_UNORM)
        && img.bpp == 1
        && !is_cube
        && img.view_type == 1
    {
        let is_alpha = img.format == VK_FORMAT_A8_UNORM;
        return if single_mip_noop {
            select_wave_2d_single_r8(is_alpha, mag_lin, addr_mode)
        } else {
            select_wave_2d_mip_r8(is_alpha, mip_lin, addr_mode)
        };
    }
    if img.format == VK_FORMAT_A2B10G10R10_UNORM_PACK32
        && img.bpp == 4
        && !is_cube
        && img.view_type == 1
    {
        return if single_mip_noop {
            select_wave_2d_single_a2b10g10r10(mag_lin, addr_mode)
        } else {
            select_wave_2d_mip_a2b10g10r10(mip_lin, addr_mode)
        };
    }
    if let Some((bgra, srgb)) = rgba8_opt {
        if !is_cube && img.view_type == 1 {
            return if single_mip_noop {
                select_wave_2d_single(bgra, srgb, mag_lin, addr_mode)
            } else {
                select_wave_2d_mip(bgra, srgb, mip_lin, addr_mode)
            };
        }
        if is_cube && img.view_type == VK_IMAGE_VIEW_TYPE_CUBE {
            return select_wave_cube(bgra, srgb, mip_lin);
        }
    } else if !is_cube && img.view_type == 1 {
        let expected_bpp = vrooom_vk::depth_stencil_bpp(img.format)
            .map(|b| b as u8)
            .or_else(|| vrooom_vk::formats::format_info(img.format).map(|fi| fi.block_size));
        if expected_bpp == Some(img.bpp) {
            if let Some(f) = select_wave_2d_generic_fmt(img.format, false) {
                return f;
            }
        }
    }
    vrooom_sample_wave_fallback
}

/// Dynamic 64-lane wave sampler (`WaveSampleFn` ABI): inspects `req.img`/`req.samp` once per
/// 64-pixel wave and tail-dispatches to the matching portable `fearless_simd` wave kernel.
pub unsafe extern "C" fn vrooom_sample_wave_dynamic(req: *mut TexWaveRequest) {
    if req.is_null() {
        return;
    }
    if kill_tex_enabled() {
        vrooom_sample_wave_kill(req);
        return;
    }
    let r = &*req;
    if r.img.is_null() || r.samp.is_null() || (*r.img).ptr.is_null() {
        fill_wave_default(req);
        return;
    }
    let f = select_wave_sampler_for_binding(&*r.img, &*r.samp, r.flags);
    f(req);
}

#[inline(always)]
pub(super) fn decode_rgba8_u32<const BGRA: bool, const SRGB: bool>(p: u32) -> [f32; 4] {
    const INV255: f32 = 1.0 / 255.0;
    let b0 = (p & 0xFF) as usize;
    let b1 = ((p >> 8) & 0xFF) as usize;
    let b2 = ((p >> 16) & 0xFF) as usize;
    let a = (p >> 24) as f32 * INV255;
    if SRGB {
        if BGRA {
            [
                SRGB_TO_LINEAR_TABLE[b2],
                SRGB_TO_LINEAR_TABLE[b1],
                SRGB_TO_LINEAR_TABLE[b0],
                a,
            ]
        } else {
            [
                SRGB_TO_LINEAR_TABLE[b0],
                SRGB_TO_LINEAR_TABLE[b1],
                SRGB_TO_LINEAR_TABLE[b2],
                a,
            ]
        }
    } else if BGRA {
        [
            b2 as f32 * INV255,
            b1 as f32 * INV255,
            b0 as f32 * INV255,
            a,
        ]
    } else {
        [
            b0 as f32 * INV255,
            b1 as f32 * INV255,
            b2 as f32 * INV255,
            a,
        ]
    }
}

/// Fetch one `u32` RGBA8/BGRA8 pixel through a rolling single-pin 64 KiB 2D tile (`128×128`),
/// swapping `cur_pin` only when `(tx, ty)` changes (zero deadlock, max 1 pin held at a time).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn fetch_u32_rolling_tile<'a>(
    pool: &'a SharedCachePool,
    cur_pin: &mut Option<TexTilePin<'a>>,
    base_ptr: *const u8,
    mw: u32,
    mh: u32,
    stride: usize,
    x: i32,
    y: i32,
) -> u32 {
    let ux = x as u32;
    let uy = y as u32;
    let tx = ux >> 7;
    let ty = uy >> 7;
    let hit = matches!(cur_pin, Some(p) if p.tile_x == tx && p.tile_y == ty);
    if !hit {
        *cur_pin = None; // Drop old pin BEFORE acquiring new pin (max 1 pin/thread).
        *cur_pin = pool.lookup_or_fill_tile(base_ptr, mw, mh, stride, 4, tx, ty);
    }
    if let Some(ref p) = *cur_pin {
        let off = ((((uy & 127) << 7) | (ux & 127)) as usize) * 4;
        *(p.ptr.add(off) as *const u32)
    } else {
        core::ptr::read_unaligned(
            base_ptr.add((uy as usize) * stride + (ux as usize) * 4) as *const u32
        )
    }
}

/// Quad-coherent 64 KiB 2D-tile-cached RGBA8/BGRA8 sampler returning SoA `[[f32; 4]; 4]`
/// before the view swizzle.
pub(super) unsafe fn sample_quad_rgba8_cached_soa<const BGRA: bool, const SRGB: bool>(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    mip: u32,
    layer: u32,
    u: &[f32; 4],
    v: &[f32; 4],
    linear: bool,
) -> [[f32; 4]; 4] {
    let rel_mip = (img.base_mip as u32 + mip).min((MAX_MIP_LEVELS - 1) as u32);
    let mw = mip_dim(img.width, rel_mip) as i32;
    let mh = mip_dim(img.height, rel_mip) as i32;
    let stride = img.mip_stride(rel_mip) as usize;
    let base_off = ((img.base_layer as u32 + layer) as u64)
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
        let c = robust_oob_texel_unswizzled(img, false);
        return [[c[0]; 4], [c[1]; 4], [c[2]; 4], [c[3]; 4]];
    }
    let base_ptr = img.ptr.add(base_off) as *const u8;
    let au = samp.address_u;
    let av = samp.address_v;
    let pow2_w = (mw & (mw - 1)) == 0;
    let pow2_h = (mh & (mh - 1)) == 0;
    let mw_f = mw as f32;
    let mh_f = mh as f32;
    let Some(pool) = SharedCachePool::try_global() else {
        let c = robust_oob_texel_unswizzled(img, false);
        return [[c[0]; 4], [c[1]; 4], [c[2]; 4], [c[3]; 4]];
    };
    let mut out = [[0.0f32; 4]; 4];

    if !linear {
        let mut xs = [0i32; 4];
        let mut ys = [0i32; 4];
        let mut min_tx = u32::MAX;
        let mut max_tx = 0u32;
        let mut min_ty = u32::MAX;
        let mut max_ty = 0u32;
        for l in 0..4 {
            let x = wrap_fast_2d(fast_floor_i32(u[l] * mw_f), mw, pow2_w, au);
            let y = wrap_fast_2d(fast_floor_i32(v[l] * mh_f), mh, pow2_h, av);
            xs[l] = x;
            ys[l] = y;
            let tx = (x as u32) >> 7;
            let ty = (y as u32) >> 7;
            min_tx = min_tx.min(tx);
            max_tx = max_tx.max(tx);
            min_ty = min_ty.min(ty);
            max_ty = max_ty.max(ty);
        }
        if min_tx == max_tx && min_ty == max_ty {
            if let Some(pin) =
                pool.lookup_or_fill_tile(base_ptr, mw as u32, mh as u32, stride, 4, min_tx, min_ty)
            {
                let p = pin.ptr as *const u32;
                for l in 0..4 {
                    let off = ((((ys[l] as u32) & 127) << 7) | ((xs[l] as u32) & 127)) as usize;
                    let c = decode_rgba8_u32::<BGRA, SRGB>(*p.add(off));
                    out[0][l] = c[0];
                    out[1][l] = c[1];
                    out[2][l] = c[2];
                    out[3][l] = c[3];
                }
                return out;
            }
        }
        let mut cur_pin: Option<TexTilePin<'_>> = None;
        for l in 0..4 {
            let raw = fetch_u32_rolling_tile(
                pool,
                &mut cur_pin,
                base_ptr,
                mw as u32,
                mh as u32,
                stride,
                xs[l],
                ys[l],
            );
            let c = decode_rgba8_u32::<BGRA, SRGB>(raw);
            out[0][l] = c[0];
            out[1][l] = c[1];
            out[2][l] = c[2];
            out[3][l] = c[3];
        }
        return out;
    }

    let mut x0s = [0i32; 4];
    let mut x1s = [0i32; 4];
    let mut y0s = [0i32; 4];
    let mut y1s = [0i32; 4];
    let mut fxs = [0.0f32; 4];
    let mut fys = [0.0f32; 4];
    let mut min_tx = u32::MAX;
    let mut max_tx = 0u32;
    let mut min_ty = u32::MAX;
    let mut max_ty = 0u32;
    for l in 0..4 {
        let su = u[l] * mw_f - 0.5;
        let sv = v[l] * mh_f - 0.5;
        let flu = su.floor();
        let flv = sv.floor();
        let x0_raw = fast_floor_i32(flu);
        let y0_raw = fast_floor_i32(flv);
        fxs[l] = bilinear_frac(su, flu);
        fys[l] = bilinear_frac(sv, flv);
        let x0 = wrap_fast_2d(x0_raw, mw, pow2_w, au);
        let x1 = wrap_fast_2d(x0_raw.saturating_add(1), mw, pow2_w, au);
        let y0 = wrap_fast_2d(y0_raw, mh, pow2_h, av);
        let y1 = wrap_fast_2d(y0_raw.saturating_add(1), mh, pow2_h, av);
        x0s[l] = x0;
        x1s[l] = x1;
        y0s[l] = y0;
        y1s[l] = y1;
        min_tx = min_tx.min((x0 as u32) >> 7).min((x1 as u32) >> 7);
        max_tx = max_tx.max((x0 as u32) >> 7).max((x1 as u32) >> 7);
        min_ty = min_ty.min((y0 as u32) >> 7).min((y1 as u32) >> 7);
        max_ty = max_ty.max((y0 as u32) >> 7).max((y1 as u32) >> 7);
    }
    if min_tx == max_tx && min_ty == max_ty {
        if let Some(pin) =
            pool.lookup_or_fill_tile(base_ptr, mw as u32, mh as u32, stride, 4, min_tx, min_ty)
        {
            let p = pin.ptr as *const u32;
            for l in 0..4 {
                let lx0 = ((x0s[l] as u32) & 127) as usize;
                let lx1 = ((x1s[l] as u32) & 127) as usize;
                let ly0 = (((y0s[l] as u32) & 127) << 7) as usize;
                let ly1 = (((y1s[l] as u32) & 127) << 7) as usize;
                let c00 = decode_rgba8_u32::<BGRA, SRGB>(*p.add(ly0 | lx0));
                let c10 = decode_rgba8_u32::<BGRA, SRGB>(*p.add(ly0 | lx1));
                let c01 = decode_rgba8_u32::<BGRA, SRGB>(*p.add(ly1 | lx0));
                let c11 = decode_rgba8_u32::<BGRA, SRGB>(*p.add(ly1 | lx1));
                let fx = fxs[l];
                let fy = fys[l];
                let w00 = (1.0 - fx) * (1.0 - fy);
                let w10 = fx * (1.0 - fy);
                let w01 = (1.0 - fx) * fy;
                let w11 = fx * fy;
                for c in 0..4 {
                    out[c][l] = c00[c] * w00 + c10[c] * w10 + c01[c] * w01 + c11[c] * w11;
                }
            }
            return out;
        }
    }
    let mut cur_pin: Option<TexTilePin<'_>> = None;
    for l in 0..4 {
        let p00 = fetch_u32_rolling_tile(
            pool,
            &mut cur_pin,
            base_ptr,
            mw as u32,
            mh as u32,
            stride,
            x0s[l],
            y0s[l],
        );
        let p10 = fetch_u32_rolling_tile(
            pool,
            &mut cur_pin,
            base_ptr,
            mw as u32,
            mh as u32,
            stride,
            x1s[l],
            y0s[l],
        );
        let p01 = fetch_u32_rolling_tile(
            pool,
            &mut cur_pin,
            base_ptr,
            mw as u32,
            mh as u32,
            stride,
            x0s[l],
            y1s[l],
        );
        let p11 = fetch_u32_rolling_tile(
            pool,
            &mut cur_pin,
            base_ptr,
            mw as u32,
            mh as u32,
            stride,
            x1s[l],
            y1s[l],
        );
        let c00 = decode_rgba8_u32::<BGRA, SRGB>(p00);
        let c10 = decode_rgba8_u32::<BGRA, SRGB>(p10);
        let c01 = decode_rgba8_u32::<BGRA, SRGB>(p01);
        let c11 = decode_rgba8_u32::<BGRA, SRGB>(p11);
        let fx = fxs[l];
        let fy = fys[l];
        let w00 = (1.0 - fx) * (1.0 - fy);
        let w10 = fx * (1.0 - fy);
        let w01 = (1.0 - fx) * fy;
        let w11 = fx * fy;
        for c in 0..4 {
            out[c][l] = c00[c] * w00 + c10[c] * w10 + c01[c] * w01 + c11[c] * w11;
        }
    }
    out
}

/// Monomorphized single-mip 2D quad sampler for uncached external RGBA8/BGRA8 textures
/// backed by the shared 64 KiB 2D RO texture tile cache.
pub unsafe extern "C" fn vrooom_sample_2d_single_mip_cached<
    const BGRA: bool,
    const SRGB: bool,
    const LINEAR: bool,
>(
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
    let u = &*(u4 as *const [f32; 4]);
    let v = &*(v4 as *const [f32; 4]);
    let soa = sample_quad_rgba8_cached_soa::<BGRA, SRGB>(img, samp, 0, 0, u, v, LINEAR);
    core::ptr::copy_nonoverlapping(soa.as_ptr() as *const f32, out_rgba4, 16);
}

/// 64-lane wave-batched single-mip 2D RGBA8/BGRA8 sampler backed by the shared 64 KiB 2D
/// read-only texture tile cache (`128×128` tiles, portable across ARM64 and x86_64).
///
/// Fast path: when all active lanes in the 8×8 wave (and their bilinear neighbors) fall inside
/// a single 128×128 tile (98%+ of UI / blur waves), acquires ONE `TexTilePin` for the entire
/// 64-lane wave and runs straight out of L1/L2 WB RAM.
#[cfg(test)]
pub(super) unsafe extern "C" fn vrooom_sample_wave_cached_rgba8<
    const BGRA: bool,
    const SRGB: bool,
    const LINEAR: bool,
>(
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

    let base_ptr = img.ptr.add(base_off) as *const u8;
    let au = samp.address_u;
    let av = samp.address_v;
    let pow2_w = (mw & (mw - 1)) == 0;
    let pow2_h = (mh & (mh - 1)) == 0;
    let mw_f = mw as f32;
    let mh_f = mh as f32;
    let n_quads = ((r.lane_count as usize).min(64)) >> 2;
    let qmask = r.active_quad_mask;
    if qmask == 0 || n_quads == 0 {
        return;
    }
    let Some(pool) = SharedCachePool::try_global() else {
        fill_wave_default(req);
        return;
    };

    if !LINEAR {
        let mut xs = [0i32; 64];
        let mut ys = [0i32; 64];
        let mut min_tx = u32::MAX;
        let mut max_tx = 0u32;
        let mut min_ty = u32::MAX;
        let mut max_ty = 0u32;
        let mut qm = qmask;
        for q in 0..n_quads {
            if (qm & 1) != 0 {
                let base = q * 4;
                for l in base..base + 4 {
                    let x = wrap_fast_2d(fast_floor_i32(r.data[0][l] * mw_f), mw, pow2_w, au);
                    let y = wrap_fast_2d(fast_floor_i32(r.data[1][l] * mh_f), mh, pow2_h, av);
                    xs[l] = x;
                    ys[l] = y;
                    let tx = (x as u32) >> 7;
                    let ty = (y as u32) >> 7;
                    min_tx = min_tx.min(tx);
                    max_tx = max_tx.max(tx);
                    min_ty = min_ty.min(ty);
                    max_ty = max_ty.max(ty);
                }
            }
            qm >>= 1;
        }
        if min_tx == max_tx && min_ty == max_ty {
            if let Some(pin) =
                pool.lookup_or_fill_tile(base_ptr, mw as u32, mh as u32, stride, 4, min_tx, min_ty)
            {
                let p = pin.ptr as *const u32;
                let mut qm = qmask;
                for q in 0..n_quads {
                    if (qm & 1) != 0 {
                        let base = q * 4;
                        for l in base..base + 4 {
                            let off =
                                ((((ys[l] as u32) & 127) << 7) | ((xs[l] as u32) & 127)) as usize;
                            let c = decode_rgba8_u32::<BGRA, SRGB>(*p.add(off));
                            r.data[0][l] = c[0];
                            r.data[1][l] = c[1];
                            r.data[2][l] = c[2];
                            r.data[3][l] = c[3];
                        }
                    }
                    qm >>= 1;
                }
                return;
            }
        }
        let mut cur_pin: Option<TexTilePin<'_>> = None;
        let mut qm = qmask;
        for q in 0..n_quads {
            if (qm & 1) != 0 {
                let base = q * 4;
                for l in base..base + 4 {
                    let raw = fetch_u32_rolling_tile(
                        pool,
                        &mut cur_pin,
                        base_ptr,
                        mw as u32,
                        mh as u32,
                        stride,
                        xs[l],
                        ys[l],
                    );
                    let c = decode_rgba8_u32::<BGRA, SRGB>(raw);
                    r.data[0][l] = c[0];
                    r.data[1][l] = c[1];
                    r.data[2][l] = c[2];
                    r.data[3][l] = c[3];
                }
            }
            qm >>= 1;
        }
        return;
    }

    // LINEAR (bilinear) wave-batched 64 KiB tile-cached path.
    let mut x0s = [0i32; 64];
    let mut x1s = [0i32; 64];
    let mut y0s = [0i32; 64];
    let mut y1s = [0i32; 64];
    let mut fxs = [0.0f32; 64];
    let mut fys = [0.0f32; 64];
    let mut min_tx = u32::MAX;
    let mut max_tx = 0u32;
    let mut min_ty = u32::MAX;
    let mut max_ty = 0u32;
    let mut qm = qmask;
    for q in 0..n_quads {
        if (qm & 1) != 0 {
            let base = q * 4;
            for l in base..base + 4 {
                let su = r.data[0][l] * mw_f - 0.5;
                let sv = r.data[1][l] * mh_f - 0.5;
                let flu = su.floor();
                let flv = sv.floor();
                let x0_raw = fast_floor_i32(flu);
                let y0_raw = fast_floor_i32(flv);
                fxs[l] = bilinear_frac(su, flu);
                fys[l] = bilinear_frac(sv, flv);
                let x0 = wrap_fast_2d(x0_raw, mw, pow2_w, au);
                let x1 = wrap_fast_2d(x0_raw.saturating_add(1), mw, pow2_w, au);
                let y0 = wrap_fast_2d(y0_raw, mh, pow2_h, av);
                let y1 = wrap_fast_2d(y0_raw.saturating_add(1), mh, pow2_h, av);
                x0s[l] = x0;
                x1s[l] = x1;
                y0s[l] = y0;
                y1s[l] = y1;
                min_tx = min_tx.min((x0 as u32) >> 7).min((x1 as u32) >> 7);
                max_tx = max_tx.max((x0 as u32) >> 7).max((x1 as u32) >> 7);
                min_ty = min_ty.min((y0 as u32) >> 7).min((y1 as u32) >> 7);
                max_ty = max_ty.max((y0 as u32) >> 7).max((y1 as u32) >> 7);
            }
        }
        qm >>= 1;
    }

    if min_tx == max_tx && min_ty == max_ty {
        if let Some(pin) =
            pool.lookup_or_fill_tile(base_ptr, mw as u32, mh as u32, stride, 4, min_tx, min_ty)
        {
            let p = pin.ptr as *const u32;
            let mut qm = qmask;
            for q in 0..n_quads {
                if (qm & 1) != 0 {
                    let base = q * 4;
                    for l in base..base + 4 {
                        let lx0 = ((x0s[l] as u32) & 127) as usize;
                        let lx1 = ((x1s[l] as u32) & 127) as usize;
                        let ly0 = (((y0s[l] as u32) & 127) << 7) as usize;
                        let ly1 = (((y1s[l] as u32) & 127) << 7) as usize;
                        let c00 = decode_rgba8_u32::<BGRA, SRGB>(*p.add(ly0 | lx0));
                        let c10 = decode_rgba8_u32::<BGRA, SRGB>(*p.add(ly0 | lx1));
                        let c01 = decode_rgba8_u32::<BGRA, SRGB>(*p.add(ly1 | lx0));
                        let c11 = decode_rgba8_u32::<BGRA, SRGB>(*p.add(ly1 | lx1));
                        let fx = fxs[l];
                        let fy = fys[l];
                        let omx = 1.0 - fx;
                        let omy = 1.0 - fy;
                        let w00 = omx * omy;
                        let w10 = fx * omy;
                        let w01 = omx * fy;
                        let w11 = fx * fy;
                        r.data[0][l] = c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11;
                        r.data[1][l] = c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11;
                        r.data[2][l] = c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11;
                        r.data[3][l] = c00[3] * w00 + c10[3] * w10 + c01[3] * w01 + c11[3] * w11;
                    }
                }
                qm >>= 1;
            }
            return;
        }
    }

    let mut cur_pin: Option<TexTilePin<'_>> = None;
    let mut qm = qmask;
    for q in 0..n_quads {
        if (qm & 1) != 0 {
            let base = q * 4;
            for l in base..base + 4 {
                let p00 = fetch_u32_rolling_tile(
                    pool,
                    &mut cur_pin,
                    base_ptr,
                    mw as u32,
                    mh as u32,
                    stride,
                    x0s[l],
                    y0s[l],
                );
                let p10 = fetch_u32_rolling_tile(
                    pool,
                    &mut cur_pin,
                    base_ptr,
                    mw as u32,
                    mh as u32,
                    stride,
                    x1s[l],
                    y0s[l],
                );
                let p01 = fetch_u32_rolling_tile(
                    pool,
                    &mut cur_pin,
                    base_ptr,
                    mw as u32,
                    mh as u32,
                    stride,
                    x0s[l],
                    y1s[l],
                );
                let p11 = fetch_u32_rolling_tile(
                    pool,
                    &mut cur_pin,
                    base_ptr,
                    mw as u32,
                    mh as u32,
                    stride,
                    x1s[l],
                    y1s[l],
                );
                let c00 = decode_rgba8_u32::<BGRA, SRGB>(p00);
                let c10 = decode_rgba8_u32::<BGRA, SRGB>(p10);
                let c01 = decode_rgba8_u32::<BGRA, SRGB>(p01);
                let c11 = decode_rgba8_u32::<BGRA, SRGB>(p11);
                let fx = fxs[l];
                let fy = fys[l];
                let omx = 1.0 - fx;
                let omy = 1.0 - fy;
                let w00 = omx * omy;
                let w10 = fx * omy;
                let w01 = omx * fy;
                let w11 = fx * fy;
                r.data[0][l] = c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11;
                r.data[1][l] = c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11;
                r.data[2][l] = c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11;
                r.data[3][l] = c00[3] * w00 + c10[3] * w10 + c01[3] * w01 + c11[3] * w11;
            }
        }
        qm >>= 1;
    }
}

#[inline(always)]
pub(super) unsafe fn fill_wave_rgba(req: *mut TexWaveRequest, r: f32, g: f32, b: f32, a: f32) {
    let n = ((*req).lane_count as usize).min(64);
    let d = &mut (*req).data;
    d[0][..n].fill(r);
    d[1][..n].fill(g);
    d[2][..n].fill(b);
    d[3][..n].fill(a);
}

#[cold]
#[inline(never)]
pub(super) unsafe fn fill_wave_default(req: *mut TexWaveRequest) {
    let img = (*req).img;
    if img.is_null() || (*img).ptr.is_null() {
        fill_wave_rgba(req, 0.0, 0.0, 0.0, 0.0);
    } else {
        let c = robust_oob_texel(&*img, false);
        fill_wave_rgba(req, c[0], c[1], c[2], c[3]);
    }
}

/// Stub wave sampler used when `VROOOM_KILL=tex` is active.
pub unsafe extern "C" fn vrooom_sample_wave_kill(req: *mut TexWaveRequest) {
    fill_wave_rgba(req, 0.5, 0.5, 0.5, 1.0);
}

/// Generic fallback wave sampler wrapping `sample_2d_quad_resolved` across active 2×2 quads.
pub unsafe extern "C" fn vrooom_sample_wave_fallback(req: *mut TexWaveRequest) {
    crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveFallbackUnsupported);
    sample_wave_fallback_inner(req);
}

#[inline]
pub(super) unsafe fn sample_wave_fallback_nonuniform(req: *mut TexWaveRequest) {
    crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveFallbackNonUniform);
    sample_wave_fallback_inner(req);
}

unsafe fn sample_wave_fallback_inner(req: *mut TexWaveRequest) {
    if kill_tex_enabled() {
        fill_wave_rgba(req, 0.5, 0.5, 0.5, 1.0);
        return;
    }
    let r = &mut *req;
    if r.img.is_null() || r.samp.is_null() || (*r.img).ptr.is_null() {
        fill_wave_default(req);
        return;
    }
    let img = &*r.img;
    let samp = &*r.samp;
    let flags = r.flags;
    let raw_flags = flags & !SAMPLE_FLAG_UNIFORM_LOD_OFFSET;
    let has_w =
        (raw_flags & (SAMPLE_FLAG_ARRAYED | SAMPLE_FLAG_DIM_3D | SAMPLE_FLAG_DIM_CUBE)) != 0;
    let uniform_lod = (flags & SAMPLE_FLAG_UNIFORM_LOD_OFFSET) != 0;
    let n_quads = ((r.lane_count as usize).min(64)) >> 2;
    let mut qmask = r.active_quad_mask;
    for q in 0..n_quads {
        if (qmask & 1) != 0 {
            let base = q * 4;
            let u4 = [
                r.data[0][base],
                r.data[0][base + 1],
                r.data[0][base + 2],
                r.data[0][base + 3],
            ];
            let v4 = [
                r.data[1][base],
                r.data[1][base + 1],
                r.data[1][base + 2],
                r.data[1][base + 3],
            ];
            let extra4 = if uniform_lod {
                [r.lod_offset; 4]
            } else {
                [
                    r.data[3][base],
                    r.data[3][base + 1],
                    r.data[3][base + 2],
                    r.data[3][base + 3],
                ]
            };
            let mut out_buf = [0.0f32; 16];
            if has_w {
                out_buf[0] = r.data[2][base];
                out_buf[1] = r.data[2][base + 1];
                out_buf[2] = r.data[2][base + 2];
                out_buf[3] = r.data[2][base + 3];
            }
            sample_2d_quad_resolved::<false>(
                img,
                samp,
                u4.as_ptr(),
                v4.as_ptr(),
                extra4.as_ptr(),
                raw_flags,
                out_buf.as_mut_ptr(),
            );
            for c in 0..4 {
                r.data[c][base] = out_buf[c * 4];
                r.data[c][base + 1] = out_buf[c * 4 + 1];
                r.data[c][base + 2] = out_buf[c * 4 + 2];
                r.data[c][base + 3] = out_buf[c * 4 + 3];
            }
        }
        qmask >>= 1;
    }
}

/// Packed RGBA8/BGRA8 u32 representation of the 6 standard Vulkan border colors (`0..=5`).
/// Because `0x00` and `0xFF` are invariant under both R<->B swizzle and sRGB decode, this
/// single packed u32 is bit-exact for RGBA8/BGRA8 UNORM and SRGB.
#[inline(always)]
pub(super) fn wave_border_u32_standard(border_color: u32) -> u32 {
    match border_color {
        2 | 3 => 0xFF00_0000, // OPAQUE_BLACK (float/int)
        4 | 5 => 0xFFFF_FFFF, // OPAQUE_WHITE (float/int)
        _ => 0x0000_0000,     // TRANSPARENT_BLACK (0 | 1)
    }
}

#[inline(always)]
pub(super) unsafe fn wave_level_info(
    img: &DescriptorImageBinding,
    mip: u32,
    layer: u32,
) -> Option<(*const u8, i32, i32, usize)> {
    let rel_mip = (img.base_mip as u32 + mip).min((MAX_MIP_LEVELS - 1) as u32);
    let mw = mip_dim(img.width, rel_mip) as i32;
    let mh = mip_dim(img.height, rel_mip) as i32;
    if mw <= 0 || mh <= 0 || img.ptr.is_null() || img.plane0_pixel_stride > img.bpp {
        return None;
    }
    let stride = img.mip_stride(rel_mip) as usize;
    let base_off = ((img.base_layer as u32 + layer) as u64)
        .saturating_mul(img.layer_stride)
        .saturating_add(img.mip_offset(rel_mip));
    let bpp = img.bpp.max(1) as u64;
    let plane_end = base_off
        .saturating_add(((mh - 1) as u64).saturating_mul(stride as u64))
        .saturating_add((mw as u64).saturating_mul(bpp));
    if plane_end > img.size {
        return None;
    }
    Some((img.ptr.add(base_off as usize), mw, mh, stride))
}

pub(super) enum NearestMipFast {
    Uniform(u32),
    Divergent([u8; 16]),
}

/// Zero-copy fast LOD resolver for standard `GL_LINEAR_MIPMAP_NEAREST` /
/// `GL_NEAREST_MIPMAP_NEAREST` (matching mag/min filter, zero bias/clamping):
/// uses bit-exact IEEE-754 exponent shift and iterates only active quads via `trailing_zeros()`.
#[inline(always)]
pub(super) unsafe fn resolve_nearest_mip_fast(
    img: &DescriptorImageBinding,
    u_ptr: *const f32,
    v_ptr: *const f32,
    valid_qmask: u16,
    max_mip_idx: u32,
) -> NearestMipFast {
    if max_mip_idx == 0 {
        return NearestMipFast::Uniform(0);
    }
    let base_w = mip_dim(img.width, img.base_mip as u32) as f32;
    let base_h = mip_dim(img.height, img.base_mip as u32) as f32;
    let mut m0_arr = [0u8; 16];
    let mut uniform = true;
    let mut u_m0 = 0u32;
    let mut first_q = true;
    let mut rem = valid_qmask;
    while rem != 0 {
        let q = rem.trailing_zeros() as usize;
        rem &= rem - 1;
        let b = q * 4;
        let u0 = *u_ptr.add(b);
        let u1 = *u_ptr.add(b + 1);
        let u2 = *u_ptr.add(b + 2);
        let v0 = *v_ptr.add(b);
        let v1 = *v_ptr.add(b + 1);
        let v2 = *v_ptr.add(b + 2);
        let dudx = (u1 - u0) * base_w;
        let dvdx = (v1 - v0) * base_h;
        let dudy = (u2 - u0) * base_w;
        let dvdy = (v2 - v0) * base_h;
        let rho_sq = (dudx * dudx + dvdx * dvdx).max(dudy * dudy + dvdy * dvdy);
        let m = if !(rho_sq > 0.5) {
            0u32
        } else {
            let bits = rho_sq.to_bits().wrapping_sub(1);
            let exp = ((bits >> 23) as i32) - 126;
            ((exp >> 1).max(0) as u32).min(max_mip_idx)
        };
        m0_arr[q] = m as u8;
        if first_q {
            u_m0 = m;
            first_q = false;
        } else if m != u_m0 {
            uniform = false;
        }
    }
    if uniform {
        NearestMipFast::Uniform(u_m0)
    } else {
        NearestMipFast::Divergent(m0_arr)
    }
}

pub(super) struct WaveLodPlan {
    pub(super) m0: [u32; 16],
    pub(super) m1: [u32; 16],
    pub(super) frac: [f32; 16],
    pub(super) lin: [bool; 16],
    pub(super) uniform: bool,
    pub(super) any_blend: bool,
    pub(super) u_m0: u32,
    pub(super) u_m1: u32,
    pub(super) u_lin: bool,
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn resolve_wave_lod_for_req(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    flags: u32,
    lod_offset: f32,
    u_ptr: *const f32,
    v_ptr: *const f32,
    extra_ptr: *const f32,
    n_lanes: usize,
    qmask: u16,
    mip_lin: bool,
    mag_lin: bool,
    min_lin: bool,
) -> Result<Option<WaveLodPlan>, ()> {
    let n_quads = n_lanes >> 2;
    let valid_qmask = if n_quads >= 16 {
        qmask
    } else {
        qmask & ((1u16 << n_quads) - 1)
    };
    if valid_qmask == 0 {
        return Ok(None);
    }
    let max_mip_idx = (img.mip_count as u32).max(1) - 1;
    if max_mip_idx == 0 && mag_lin == min_lin {
        return Ok(Some(WaveLodPlan {
            m0: [0; 16],
            m1: [0; 16],
            frac: [0.0; 16],
            lin: [mag_lin; 16],
            uniform: true,
            any_blend: false,
            u_m0: 0,
            u_m1: 0,
            u_lin: mag_lin,
        }));
    }
    let samp_min_lod = samp.min_lod;
    let samp_max_lod = samp.max_lod.max(samp_min_lod);
    let max_mip_f = max_mip_idx as f32;
    let is_explicit = (flags & SAMPLE_FLAG_EXPLICIT_LOD) != 0;
    let is_uniform_off = (flags & SAMPLE_FLAG_UNIFORM_LOD_OFFSET) != 0;
    let has_bias = (flags & SAMPLE_FLAG_BIAS) != 0;

    let lod_to_quad = |lambda_prime: f32| -> (u32, u32, f32, bool) {
        // Vulkan §16.7.1: magnification vs minification is determined by clamped lambda'
        // BEFORE clamping level-of-detail `d` to `[0, levelCount - 1]`.
        let use_lin = if lambda_prime <= 0.0 {
            mag_lin
        } else {
            min_lin
        };
        let lod = lambda_prime.clamp(0.0, max_mip_f);
        if !mip_lin || max_mip_idx == 0 {
            let m = nearest_mip_from_lod(lod, max_mip_idx);
            (m, m, 0.0, use_lin)
        } else {
            let (lo, hi, fr) = trilinear_mip_pair(lod, max_mip_idx);
            (lo, hi, fr, use_lin)
        }
    };

    if is_explicit && is_uniform_off {
        // Vulkan §16.7.1: explicit Lod sets lambda_base = Lod, then adds clamped mipLodBias.
        let lod =
            (lod_offset + clamp_lod_bias(samp.mip_lod_bias, 0.0)).clamp(samp_min_lod, samp_max_lod);
        let (m0, m1, fr, ul) = lod_to_quad(lod);
        return Ok(Some(WaveLodPlan {
            m0: [m0; 16],
            m1: [m1; 16],
            frac: [fr; 16],
            lin: [ul; 16],
            uniform: true,
            any_blend: m0 != m1,
            u_m0: m0,
            u_m1: m1,
            u_lin: ul,
        }));
    }

    let mut plan = WaveLodPlan {
        m0: [0; 16],
        m1: [0; 16],
        frac: [0.0; 16],
        lin: [false; 16],
        uniform: true,
        any_blend: false,
        u_m0: 0,
        u_m1: 0,
        u_lin: false,
    };
    let mut first = true;

    if is_explicit {
        // Vulkan §16.7.1: explicit Lod sets lambda_base = Lod, then adds clamped mipLodBias.
        let lod_bias = clamp_lod_bias(samp.mip_lod_bias, 0.0);
        for q in 0..n_quads {
            if (valid_qmask & (1u16 << q)) == 0 {
                continue;
            }
            let b = q * 4;
            let l0 = (*extra_ptr.add(b) + lod_bias).clamp(samp_min_lod, samp_max_lod);
            let l1 = (*extra_ptr.add(b + 1) + lod_bias).clamp(samp_min_lod, samp_max_lod);
            let l2 = (*extra_ptr.add(b + 2) + lod_bias).clamp(samp_min_lod, samp_max_lod);
            let l3 = (*extra_ptr.add(b + 3) + lod_bias).clamp(samp_min_lod, samp_max_lod);
            if l0 != l1 || l1 != l2 || l2 != l3 {
                return Err(());
            }
            let (m0, m1, frac, use_lin) = lod_to_quad(l0);
            if m0 != m1 {
                plan.any_blend = true;
            }
            plan.m0[q] = m0;
            plan.m1[q] = m1;
            plan.frac[q] = frac;
            plan.lin[q] = use_lin;
            if first {
                plan.u_m0 = m0;
                plan.u_m1 = m1;
                plan.u_lin = use_lin;
                first = false;
            } else if m0 != plan.u_m0 || m1 != plan.u_m1 || use_lin != plan.u_lin {
                plan.uniform = false;
            }
        }
        return Ok(if first { None } else { Some(plan) });
    }

    let base_w = mip_dim(img.width, img.base_mip as u32) as f32;
    let base_h = mip_dim(img.height, img.base_mip as u32) as f32;
    let const_bias = clamp_lod_bias(
        samp.mip_lod_bias,
        if is_uniform_off { lod_offset } else { 0.0 },
    );
    let var_bias = has_bias && !is_uniform_off;

    // Fast path for standard nearest-mipmap filtering (GL_LINEAR_MIPMAP_NEAREST /
    // GL_NEAREST_MIPMAP_NEAREST) with matching mag/min filter and zero bias/clamping:
    // uses exact IEEE-754 exponent shift instead of fast_log2_f32 + fast_ceil_i32
    // and iterates only active quads via trailing_zeros().
    if !mip_lin
        && mag_lin == min_lin
        && !var_bias
        && const_bias == 0.0
        && samp_min_lod <= 0.0
        && samp_max_lod >= max_mip_f
    {
        let mut m0_arr = [0u32; 16];
        let mut uniform = true;
        let mut u_m0 = 0u32;
        let mut first_q = true;
        let mut rem = valid_qmask;
        while rem != 0 {
            let q = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            let b = q * 4;
            let u0 = *u_ptr.add(b);
            let u1 = *u_ptr.add(b + 1);
            let u2 = *u_ptr.add(b + 2);
            let v0 = *v_ptr.add(b);
            let v1 = *v_ptr.add(b + 1);
            let v2 = *v_ptr.add(b + 2);
            let dudx = (u1 - u0) * base_w;
            let dvdx = (v1 - v0) * base_h;
            let dudy = (u2 - u0) * base_w;
            let dvdy = (v2 - v0) * base_h;
            let rho_sq = (dudx * dudx + dvdx * dvdx).max(dudy * dudy + dvdy * dvdy);
            let m = if !(rho_sq > 0.5) {
                0u32
            } else {
                let bits = rho_sq.to_bits().wrapping_sub(1);
                let exp = ((bits >> 23) as i32) - 126;
                ((exp >> 1).max(0) as u32).min(max_mip_idx)
            };
            m0_arr[q] = m;
            if first_q {
                u_m0 = m;
                first_q = false;
            } else if m != u_m0 {
                uniform = false;
            }
        }
        return Ok(if first_q {
            None
        } else {
            Some(WaveLodPlan {
                m0: m0_arr,
                m1: m0_arr,
                frac: [0.0; 16],
                lin: [mag_lin; 16],
                uniform,
                any_blend: false,
                u_m0,
                u_m1: u_m0,
                u_lin: mag_lin,
            })
        });
    }

    let mut rem = valid_qmask;
    while rem != 0 {
        let q = rem.trailing_zeros() as usize;
        rem &= rem - 1;
        let b = q * 4;
        let extra_b = if var_bias {
            let e0 = *extra_ptr.add(b);
            let e1 = *extra_ptr.add(b + 1);
            let e2 = *extra_ptr.add(b + 2);
            let e3 = *extra_ptr.add(b + 3);
            if e0 != e1 || e1 != e2 || e2 != e3 {
                return Err(());
            }
            e0
        } else {
            0.0
        };
        let u0 = *u_ptr.add(b);
        let u1 = *u_ptr.add(b + 1);
        let u2 = *u_ptr.add(b + 2);
        let v0 = *v_ptr.add(b);
        let v1 = *v_ptr.add(b + 1);
        let v2 = *v_ptr.add(b + 2);
        let dudx = (u1 - u0) * base_w;
        let dvdx = (v1 - v0) * base_h;
        let dudy = (u2 - u0) * base_w;
        let dvdy = (v2 - v0) * base_h;
        let rho_sq = (dudx * dudx + dvdx * dvdx).max(dudy * dudy + dvdy * dvdy);
        let base_lambda = 0.5 * footprint_log2(rho_sq);
        let total_bias = if var_bias {
            clamp_lod_bias(samp.mip_lod_bias, extra_b)
        } else {
            const_bias
        };
        let lod = (base_lambda + total_bias).clamp(samp_min_lod, samp_max_lod);
        let (m0, m1, frac, use_lin) = lod_to_quad(lod);
        if m0 != m1 {
            plan.any_blend = true;
        }
        plan.m0[q] = m0;
        plan.m1[q] = m1;
        plan.frac[q] = frac;
        plan.lin[q] = use_lin;
        if first {
            plan.u_m0 = m0;
            plan.u_m1 = m1;
            plan.u_lin = use_lin;
            first = false;
        } else if m0 != plan.u_m0 || m1 != plan.u_m1 || use_lin != plan.u_lin {
            plan.uniform = false;
        }
    }
    Ok(if first { None } else { Some(plan) })
}

#[inline(always)]
pub(super) fn store_soa_quad(out_rgba4: *mut f32, soa: &[[f32; 4]; 4]) {
    unsafe {
        core::ptr::copy_nonoverlapping(soa.as_ptr() as *const f32, out_rgba4, 16);
    }
}

#[inline(always)]
pub(super) fn lerp_soa_quad(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4], t: f32) -> [[f32; 4]; 4] {
    let mut out = [[0.0f32; 4]; 4];
    for c in 0..4 {
        for l in 0..4 {
            out[c][l] = a[c][l] + t * (b[c][l] - a[c][l]);
        }
    }
    out
}

/// Fast monomorphized 2D/Cube level fetch for `R8G8B8A8_UNORM` (`BGRA=false`) and
/// `B8G8R8A8_UNORM` (`BGRA=true`).
#[inline(always)]
pub(super) unsafe fn sample_level_rgba8_fast<const BGRA: bool, const SRGB: bool>(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    mip: u32,
    layer: u32,
    u: f32,
    v: f32,
    linear: bool,
) -> [f32; 4] {
    let rel_mip = (img.base_mip as u32 + mip).min((MAX_MIP_LEVELS - 1) as u32);
    let mw = mip_dim(img.width, rel_mip) as i32;
    let mh = mip_dim(img.height, rel_mip) as i32;
    if mw <= 0 || mh <= 0 || img.ptr.is_null() {
        return [0.0; 4];
    }
    let stride = img.mip_stride(rel_mip) as usize;
    let abs_layer = (img.base_layer as u32 + layer) as u64;
    let base_off = abs_layer
        .saturating_mul(img.layer_stride)
        .saturating_add(img.mip_offset(rel_mip));
    let plane_end = base_off
        .saturating_add(((mh - 1) as u64).saturating_mul(stride as u64))
        .saturating_add((mw as u64).saturating_mul(4));
    if plane_end > img.size {
        return [0.0; 4];
    }
    let base_ptr = img.ptr.add(base_off as usize);
    let pow2_w = (mw & (mw - 1)) == 0;
    let pow2_h = (mh & (mh - 1)) == 0;
    if SRGB {
        sample_rgba8_srgb_prepared::<BGRA>(
            base_ptr,
            mw,
            mh,
            stride,
            pow2_w,
            pow2_h,
            samp.address_u,
            samp.address_v,
            u,
            v,
            linear,
        )
    } else {
        sample_rgba8_prepared::<BGRA>(
            base_ptr,
            mw,
            mh,
            stride,
            pow2_w,
            pow2_h,
            samp.address_u,
            samp.address_v,
            u,
            v,
            linear,
        )
    }
}

/// Fast hoisted-mip anisotropic loop for 4-bpp linear RGBA8/BGRA8 (UNORM or sRGB) textures.
/// Resolves mip base pointers and strides ONCE per mip level instead of per anisotropic tap.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn sample_mip_rgba8_aniso_loop<const BGRA: bool, const SRGB: bool>(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    mip: u32,
    layer: u32,
    u: f32,
    v: f32,
    axis_u: f32,
    axis_v: f32,
    aniso_n: u32,
    linear: bool,
) -> [f32; 4] {
    let rel_mip = (img.base_mip as u32 + mip).min((MAX_MIP_LEVELS - 1) as u32);
    let mw = mip_dim(img.width, rel_mip) as i32;
    let mh = mip_dim(img.height, rel_mip) as i32;
    if mw <= 0 || mh <= 0 || img.ptr.is_null() {
        return [0.0; 4];
    }
    let stride = img.mip_stride(rel_mip) as usize;
    let abs_layer = (img.base_layer as u32 + layer) as u64;
    let base_off = abs_layer
        .saturating_mul(img.layer_stride)
        .saturating_add(img.mip_offset(rel_mip));
    let plane_end = base_off
        .saturating_add(((mh - 1) as u64).saturating_mul(stride as u64))
        .saturating_add((mw as u64).saturating_mul(4));
    if plane_end > img.size {
        return [0.0; 4];
    }
    let base_ptr = img.ptr.add(base_off as usize);
    let pow2_w = (mw & (mw - 1)) == 0;
    let pow2_h = (mh & (mh - 1)) == 0;
    let addr_u = samp.address_u;
    let addr_v = samp.address_v;

    if aniso_n <= 1 {
        return if SRGB {
            sample_rgba8_srgb_prepared::<BGRA>(
                base_ptr, mw, mh, stride, pow2_w, pow2_h, addr_u, addr_v, u, v, linear,
            )
        } else {
            sample_rgba8_prepared::<BGRA>(
                base_ptr, mw, mh, stride, pow2_w, pow2_h, addr_u, addr_v, u, v, linear,
            )
        };
    }

    let inv_n = 1.0 / (aniso_n as f32);
    let step_u = axis_u * inv_n;
    let step_v = axis_v * inv_n;
    let mut cur_u = u + (0.5 * inv_n - 0.5) * axis_u;
    let mut cur_v = v + (0.5 * inv_n - 0.5) * axis_v;
    let mut acc = [0.0f32; 4];
    for _ in 0..aniso_n {
        let s = if SRGB {
            sample_rgba8_srgb_prepared::<BGRA>(
                base_ptr, mw, mh, stride, pow2_w, pow2_h, addr_u, addr_v, cur_u, cur_v, linear,
            )
        } else {
            sample_rgba8_prepared::<BGRA>(
                base_ptr, mw, mh, stride, pow2_w, pow2_h, addr_u, addr_v, cur_u, cur_v, linear,
            )
        };
        acc[0] += s[0];
        acc[1] += s[1];
        acc[2] += s[2];
        acc[3] += s[3];
        cur_u += step_u;
        cur_v += step_v;
    }
    [
        acc[0] * inv_n,
        acc[1] * inv_n,
        acc[2] * inv_n,
        acc[3] * inv_n,
    ]
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn sample_lane_rgba8_aniso_fast<const BGRA: bool, const SRGB: bool>(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    layer: u32,
    u: f32,
    v: f32,
    axis_u: f32,
    axis_v: f32,
    aniso_n: u32,
    lod: f32,
    use_linear: bool,
    max_mip_idx: u32,
) -> [f32; 4] {
    if max_mip_idx == 0 || samp.mipmap_mode != VK_SAMPLER_MIPMAP_MODE_LINEAR {
        let m = nearest_mip_from_lod(lod, max_mip_idx);
        sample_mip_rgba8_aniso_loop::<BGRA, SRGB>(
            img, samp, m, layer, u, v, axis_u, axis_v, aniso_n, use_linear,
        )
    } else {
        let (m0, m1, frac) = trilinear_mip_pair(lod, max_mip_idx);
        if m0 == m1 {
            sample_mip_rgba8_aniso_loop::<BGRA, SRGB>(
                img, samp, m0, layer, u, v, axis_u, axis_v, aniso_n, use_linear,
            )
        } else {
            let c0 = sample_mip_rgba8_aniso_loop::<BGRA, SRGB>(
                img, samp, m0, layer, u, v, axis_u, axis_v, aniso_n, use_linear,
            );
            let c1 = sample_mip_rgba8_aniso_loop::<BGRA, SRGB>(
                img, samp, m1, layer, u, v, axis_u, axis_v, aniso_n, use_linear,
            );
            lerp4(c0, c1, frac)
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn sample_quad_rgba8_aniso_level_soa<const BGRA: bool, const SRGB: bool>(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    mip: u32,
    layer: u32,
    u: &[f32; 4],
    v: &[f32; 4],
    axis_u: f32,
    axis_v: f32,
    aniso_n: u32,
    linear: bool,
) -> [[f32; 4]; 4] {
    if aniso_n <= 1 {
        return sample_quad_rgba8_level_soa::<BGRA, SRGB>(img, samp, mip, layer, u, v, linear);
    }
    let inv_n = 1.0 / (aniso_n as f32);
    let step_u = axis_u * inv_n;
    let step_v = axis_v * inv_n;
    let start_off = 0.5 * inv_n - 0.5;
    let du0 = start_off * axis_u;
    let dv0 = start_off * axis_v;
    let mut cu = [u[0] + du0, u[1] + du0, u[2] + du0, u[3] + du0];
    let mut cv = [v[0] + dv0, v[1] + dv0, v[2] + dv0, v[3] + dv0];
    let mut acc = [[0.0f32; 4]; 4];
    for _ in 0..aniso_n {
        let tap =
            sample_quad_rgba8_level_soa::<BGRA, SRGB>(img, samp, mip, layer, &cu, &cv, linear);
        for c in 0..4 {
            acc[c][0] += tap[c][0];
            acc[c][1] += tap[c][1];
            acc[c][2] += tap[c][2];
            acc[c][3] += tap[c][3];
        }
        cu[0] += step_u;
        cu[1] += step_u;
        cu[2] += step_u;
        cu[3] += step_u;
        cv[0] += step_v;
        cv[1] += step_v;
        cv[2] += step_v;
        cv[3] += step_v;
    }
    for c in 0..4 {
        acc[c][0] *= inv_n;
        acc[c][1] *= inv_n;
        acc[c][2] *= inv_n;
        acc[c][3] *= inv_n;
    }
    acc
}

/// Fast wave sampler for anisotropic 2D RGBA8/BGRA8 (UNORM/sRGB) textures.
/// Uses quad-centered Vulkan §16.9.1 derivatives (1 `sqrt`/`log2` pair per 2×2 quad) and
/// runs the vectorized 4-lane AVX2/SSE2 `sample_quad_rgba8_level_soa` path across ALL quads
/// (both isotropic and 2×–16× anisotropic!).
pub unsafe extern "C" fn vrooom_sample_wave_rgba8_aniso<const BGRA: bool, const SRGB: bool>(
    req: *mut TexWaveRequest,
) {
    if kill_tex_enabled() {
        fill_wave_rgba(req, 0.5, 0.5, 0.5, 1.0);
        return;
    }
    let r = &mut *req;
    if r.img.is_null() || r.samp.is_null() {
        fill_wave_default(req);
        return;
    }
    let img = &*r.img;
    let samp = &*r.samp;
    if img.ptr.is_null() {
        fill_wave_default(req);
        return;
    }
    let flags = r.flags;
    crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveAniso);
    let has_bias = (flags & SAMPLE_FLAG_BIAS) != 0;
    let uniform_lod = (flags & SAMPLE_FLAG_UNIFORM_LOD_OFFSET) != 0;
    let base_w = mip_dim(img.width, img.base_mip as u32) as f32;
    let base_h = mip_dim(img.height, img.base_mip as u32) as f32;
    let inv_w = 1.0 / base_w.max(1.0);
    let inv_h = 1.0 / base_h.max(1.0);
    let max_mip_idx = (img.mip_count as u32).max(1) - 1;
    let max_mip_f = max_mip_idx as f32;
    let samp_min_lod = samp.min_lod;
    let samp_max_lod = samp.max_lod.max(samp_min_lod);
    let max_aniso = samp.max_anisotropy.clamp(1.0, 16.0);
    let mag_lin = samp.mag_filter == VK_FILTER_LINEAR;
    let min_lin = samp.min_filter == VK_FILTER_LINEAR;
    let mip_lin = samp.mipmap_mode == VK_SAMPLER_MIPMAP_MODE_LINEAR;

    let n_quads = ((r.lane_count as usize).min(64)) >> 2;
    let mut qmask = r.active_quad_mask;
    for q in 0..n_quads {
        if (qmask & 1) != 0 {
            let base = q * 4;
            let u = [
                r.data[0][base],
                r.data[0][base + 1],
                r.data[0][base + 2],
                r.data[0][base + 3],
            ];
            let v = [
                r.data[1][base],
                r.data[1][base + 1],
                r.data[1][base + 2],
                r.data[1][base + 3],
            ];
            // Coarse P0 derivatives (lanes 0/1 use P1-P0, lanes 2/3 reuse the same delta):
            // uniform aniso_n / mip across all 4 lanes -> full 4-lane AVX2 tap loop, while
            // remaining one of the two derivative conventions allowed by Vulkan.
            let dudx = (u[1] - u[0]) * base_w;
            let dvdx = (v[1] - v[0]) * base_h;
            let dudy = (u[2] - u[0]) * base_w;
            let dvdy = (v[2] - v[0]) * base_h;

            let px = (dudx * dudx + dvdx * dvdx).sqrt();
            let py = (dudy * dudy + dvdy * dvdy).sqrt();
            let p_max = px.max(py);
            let p_min = px.min(py);
            let eta = aniso_ratio(p_max, p_min, max_aniso);
            let n = (fast_ceil_i32(eta).max(1) as u32).min(16);
            let (ax_u, ax_v) = if n > 1 {
                if px >= py {
                    (dudx * inv_w, dvdx * inv_h)
                } else {
                    (dudy * inv_w, dvdy * inv_h)
                }
            } else {
                (0.0, 0.0)
            };
            let rho = p_max / eta.max(1.0);
            let base_lambda = footprint_log2(rho);

            if !has_bias || uniform_lod {
                let bias = if has_bias { r.lod_offset } else { 0.0 };
                let lambda_prime = (base_lambda + clamp_lod_bias(samp.mip_lod_bias, bias))
                    .clamp(samp_min_lod, samp_max_lod);
                let use_linear = if lambda_prime <= 0.0 {
                    mag_lin
                } else {
                    min_lin
                };
                let lod = lambda_prime.clamp(0.0, max_mip_f);
                let q_soa = if max_mip_idx == 0 || !mip_lin {
                    let m = nearest_mip_from_lod(lod, max_mip_idx);
                    sample_quad_rgba8_aniso_level_soa::<BGRA, SRGB>(
                        img, samp, m, 0, &u, &v, ax_u, ax_v, n, use_linear,
                    )
                } else {
                    let (m0, m1, frac) = trilinear_mip_pair(lod, max_mip_idx);
                    if m0 == m1 {
                        sample_quad_rgba8_aniso_level_soa::<BGRA, SRGB>(
                            img, samp, m0, 0, &u, &v, ax_u, ax_v, n, use_linear,
                        )
                    } else {
                        let c0 = sample_quad_rgba8_aniso_level_soa::<BGRA, SRGB>(
                            img, samp, m0, 0, &u, &v, ax_u, ax_v, n, use_linear,
                        );
                        let c1 = sample_quad_rgba8_aniso_level_soa::<BGRA, SRGB>(
                            img, samp, m1, 0, &u, &v, ax_u, ax_v, n, use_linear,
                        );
                        lerp_soa_quad(&c0, &c1, frac)
                    }
                };
                for c in 0..4 {
                    r.data[c][base] = q_soa[c][0];
                    r.data[c][base + 1] = q_soa[c][1];
                    r.data[c][base + 2] = q_soa[c][2];
                    r.data[c][base + 3] = q_soa[c][3];
                }
            } else {
                for l in 0..4 {
                    let lambda_prime = (base_lambda
                        + clamp_lod_bias(samp.mip_lod_bias, r.data[3][base + l]))
                    .clamp(samp_min_lod, samp_max_lod);
                    let use_linear = if lambda_prime <= 0.0 {
                        mag_lin
                    } else {
                        min_lin
                    };
                    let lod = lambda_prime.clamp(0.0, max_mip_f);
                    let rgba = sample_lane_rgba8_aniso_fast::<BGRA, SRGB>(
                        img,
                        samp,
                        0,
                        u[l],
                        v[l],
                        ax_u,
                        ax_v,
                        n,
                        lod,
                        use_linear,
                        max_mip_idx,
                    );
                    r.data[0][base + l] = rgba[0];
                    r.data[1][base + l] = rgba[1];
                    r.data[2][base + l] = rgba[2];
                    r.data[3][base + l] = rgba[3];
                }
            }
        }
        qmask >>= 1;
    }
}

pub fn select_wave_rgba8_aniso(bgra: bool, srgb: bool) -> crate::abi::WaveSampleFn {
    match (bgra, srgb) {
        (false, false) => vrooom_sample_wave_rgba8_aniso::<false, false>,
        (true, false) => vrooom_sample_wave_rgba8_aniso::<true, false>,
        (false, true) => vrooom_sample_wave_rgba8_aniso::<false, true>,
        (true, true) => vrooom_sample_wave_rgba8_aniso::<true, true>,
    }
}

/// Exact block-coordinate divmod for ASTC block extents.
///
/// Dispatching to a const-generic divisor lets LLVM replace the runtime
/// `div`/`rem` pair with reciprocal multiplication for the non-power-of-two
/// ASTC extents (5, 6, 10, 12); 4 and 8 stay shifts. Unknown extents keep
/// the generic runtime path.
#[inline(always)]
fn astc_block_divmod(x: u32, d: u32) -> (u32, u32) {
    #[inline(always)]
    fn divmod_const<const D: u32>(x: u32) -> (u32, u32) {
        (x / D, x % D)
    }
    match d {
        4 => (x >> 2, x & 3),
        5 => divmod_const::<5>(x),
        6 => divmod_const::<6>(x),
        8 => (x >> 3, x & 7),
        10 => divmod_const::<10>(x),
        12 => divmod_const::<12>(x),
        _ => (x / d, x % d),
    }
}

pub(super) const COMPRESSED_CODEC_ETC2: u8 = 0;
pub(super) const COMPRESSED_CODEC_ASTC: u8 = 1;
pub(super) const COMPRESSED_CODEC_BC: u8 = 2;

/// Per-wave last-decoded compressed block pointer cache.
///
/// Safe to reuse across 2×2 quads within a single wave because `img` is invariant for the wave,
/// `(abs_mip, layer, bx, by)` uniquely identifies the block in `img`, and the TLS block cache
/// entry stays alive until the next `get_*_block` call (which updates this struct immediately).
struct LastCompressedBlock<T> {
    mip: u32,
    layer: u32,
    bx: u32,
    by: u32,
    ptr: *const T,
}

impl<T> LastCompressedBlock<T> {
    const EMPTY: Self = Self {
        mip: u32::MAX,
        layer: u32::MAX,
        bx: u32::MAX,
        by: u32::MAX,
        ptr: core::ptr::null(),
    };
}

/// Fast 4-lane (2x2 quad) compressed 8-bit block-cached mip level sampler for
/// ETC2 8-bit (`CODEC=0`), ASTC LDR sRGB `<= 8x8` (`CODEC=1`), and BC1/BC2/BC3/BC7
/// (`CODEC=2`, both UNORM & SRGB).
#[inline(always)]
pub(super) unsafe fn sample_quad_compressed_8bit_soa<const CODEC: u8, const SRGB: bool>(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    mip: u32,
    layer: u32,
    u4: &[f32; 4],
    v4: &[f32; 4],
    linear: bool,
) -> [[f32; 4]; 4] {
    let mut last = LastCompressedBlock::EMPTY;
    sample_quad_compressed_8bit_soa_cached::<CODEC, SRGB>(
        img, samp, mip, layer, u4, v4, linear, &mut last,
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn sample_quad_compressed_8bit_soa_cached<const CODEC: u8, const SRGB: bool>(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    mip: u32,
    layer: u32,
    u4: &[f32; 4],
    v4: &[f32; 4],
    linear: bool,
    last: &mut LastCompressedBlock<u32>,
) -> [[f32; 4]; 4] {
    const INV255: f32 = 1.0 / 255.0;
    let rel_mip = (img.base_mip as u32 + mip).min((MAX_MIP_LEVELS - 1) as u32);
    let mw = mip_dim(img.width, rel_mip) as i32;
    let mh = mip_dim(img.height, rel_mip) as i32;
    let bw = (img.block_w as u32).max(1);
    let bh = (img.block_h as u32).max(1);
    let stride = img.mip_stride(rel_mip) as usize;
    let block_bytes = img.bpp as usize;
    let fmt = img.format;
    let (req_bytes, dims_ok) = match CODEC {
        COMPRESSED_CODEC_ASTC => {
            let ok = crate::astc::astc_ldr_info(fmt).is_some_and(|(ebw, ebh, is_srgb)| {
                ebw as u32 == bw
                    && ebh as u32 == bh
                    && bw.saturating_mul(bh) <= 64
                    && is_srgb == SRGB
            });
            (16usize, ok)
        }
        COMPRESSED_CODEC_BC => (crate::bc::bc_block_bytes(fmt) as usize, bw == 4 && bh == 4),
        _ => (
            crate::etc2::etc2_eac_block_bytes(fmt) as usize,
            bw == 4 && bh == 4,
        ),
    };
    let blocks_x = (mw as u32).div_ceil(bw) as u64;
    let blocks_y = (mh as u32).div_ceil(bh) as u64;
    let base_off = ((img.base_layer as u32 + layer) as u64)
        .saturating_mul(img.layer_stride)
        .saturating_add(img.mip_offset(rel_mip));
    let plane_end = if blocks_x > 0 && blocks_y > 0 {
        base_off
            .saturating_add((blocks_y - 1).saturating_mul(stride as u64))
            .saturating_add(blocks_x.saturating_mul(block_bytes as u64))
    } else {
        base_off
    };
    if !dims_ok
        || mw <= 0
        || mh <= 0
        || block_bytes < req_bytes
        || plane_end > img.size
        || img.ptr.is_null()
    {
        let c = robust_oob_texel_unswizzled(img, false);
        return [[c[0]; 4], [c[1]; 4], [c[2]; 4], [c[3]; 4]];
    }
    let base_ptr = img.ptr.add(base_off as usize);
    let pow2_w = (mw & (mw - 1)) == 0;
    let pow2_h = (mh & (mh - 1)) == 0;
    let addr_u = samp.address_u;
    let addr_v = samp.address_v;
    let mw_f = mw as f32;
    let mh_f = mh as f32;
    let abs_mip_u32 = rel_mip;

    let mut fetch_px = |x: i32, y: i32| -> u32 {
        let xu = x as u32;
        let yu = y as u32;
        let (bx, lx) = if CODEC == COMPRESSED_CODEC_ASTC {
            astc_block_divmod(xu, bw)
        } else {
            (xu >> 2, xu & 3)
        };
        let (by, ly) = if CODEC == COMPRESSED_CODEC_ASTC {
            astc_block_divmod(yu, bh)
        } else {
            (yu >> 2, yu & 3)
        };
        if bx != last.bx || by != last.by || abs_mip_u32 != last.mip || layer != last.layer {
            let bptr = base_ptr.add((by as usize) * stride + (bx as usize) * block_bytes);
            last.ptr = match CODEC {
                COMPRESSED_CODEC_ASTC => crate::astc::get_astc_srgb_le8_block(fmt, bptr),
                COMPRESSED_CODEC_BC => crate::bc::get_bc_8bit_block(fmt, bptr),
                _ => crate::etc2::get_etc2_8bit_block(fmt, bptr),
            };
            last.mip = abs_mip_u32;
            last.layer = layer;
            last.bx = bx;
            last.by = by;
        }
        *last.ptr.add((ly * bw + lx) as usize)
    };

    let mut out = [[0.0f32; 4]; 4];
    if !linear {
        for l in 0..4 {
            let x = wrap_fast_2d(fast_floor_i32(u4[l] * mw_f), mw, pow2_w, addr_u);
            let y = wrap_fast_2d(fast_floor_i32(v4[l] * mh_f), mh, pow2_h, addr_v);
            let p = fetch_px(x, y);
            let r = (p & 0xFF) as usize;
            let g = ((p >> 8) & 0xFF) as usize;
            let b = ((p >> 16) & 0xFF) as usize;
            let a = (p >> 24) as f32 * INV255;
            if SRGB {
                out[0][l] = SRGB_TO_LINEAR_TABLE[r];
                out[1][l] = SRGB_TO_LINEAR_TABLE[g];
                out[2][l] = SRGB_TO_LINEAR_TABLE[b];
            } else {
                out[0][l] = r as f32 * INV255;
                out[1][l] = g as f32 * INV255;
                out[2][l] = b as f32 * INV255;
            }
            out[3][l] = a;
        }
        return out;
    }

    for l in 0..4 {
        let su = u4[l] * mw_f - 0.5;
        let sv = v4[l] * mh_f - 0.5;
        let flu = su.floor();
        let flv = sv.floor();
        let x0_raw = fast_floor_i32(flu);
        let y0_raw = fast_floor_i32(flv);
        let fx = bilinear_frac(su, flu);
        let fy = bilinear_frac(sv, flv);
        let x0 = wrap_fast_2d(x0_raw, mw, pow2_w, addr_u);
        let x1 = wrap_fast_2d(x0_raw.saturating_add(1), mw, pow2_w, addr_u);
        let y0 = wrap_fast_2d(y0_raw, mh, pow2_h, addr_v);
        let y1 = wrap_fast_2d(y0_raw.saturating_add(1), mh, pow2_h, addr_v);

        let p00 = fetch_px(x0, y0);
        let p10 = fetch_px(x1, y0);
        let p01 = fetch_px(x0, y1);
        let p11 = fetch_px(x1, y1);

        let w00 = (1.0 - fx) * (1.0 - fy);
        let w10 = fx * (1.0 - fy);
        let w01 = (1.0 - fx) * fy;
        let w11 = fx * fy;

        if SRGB {
            out[0][l] = SRGB_TO_LINEAR_TABLE[(p00 & 0xFF) as usize] * w00
                + SRGB_TO_LINEAR_TABLE[(p10 & 0xFF) as usize] * w10
                + SRGB_TO_LINEAR_TABLE[(p01 & 0xFF) as usize] * w01
                + SRGB_TO_LINEAR_TABLE[(p11 & 0xFF) as usize] * w11;
            out[1][l] = SRGB_TO_LINEAR_TABLE[((p00 >> 8) & 0xFF) as usize] * w00
                + SRGB_TO_LINEAR_TABLE[((p10 >> 8) & 0xFF) as usize] * w10
                + SRGB_TO_LINEAR_TABLE[((p01 >> 8) & 0xFF) as usize] * w01
                + SRGB_TO_LINEAR_TABLE[((p11 >> 8) & 0xFF) as usize] * w11;
            out[2][l] = SRGB_TO_LINEAR_TABLE[((p00 >> 16) & 0xFF) as usize] * w00
                + SRGB_TO_LINEAR_TABLE[((p10 >> 16) & 0xFF) as usize] * w10
                + SRGB_TO_LINEAR_TABLE[((p01 >> 16) & 0xFF) as usize] * w01
                + SRGB_TO_LINEAR_TABLE[((p11 >> 16) & 0xFF) as usize] * w11;
            out[3][l] = ((p00 >> 24) as f32 * w00
                + (p10 >> 24) as f32 * w10
                + (p01 >> 24) as f32 * w01
                + (p11 >> 24) as f32 * w11)
                * INV255;
        } else {
            out[0][l] = ((p00 & 0xFF) as f32 * w00
                + (p10 & 0xFF) as f32 * w10
                + (p01 & 0xFF) as f32 * w01
                + (p11 & 0xFF) as f32 * w11)
                * INV255;
            out[1][l] = (((p00 >> 8) & 0xFF) as f32 * w00
                + ((p10 >> 8) & 0xFF) as f32 * w10
                + ((p01 >> 8) & 0xFF) as f32 * w01
                + ((p11 >> 8) & 0xFF) as f32 * w11)
                * INV255;
            out[2][l] = (((p00 >> 16) & 0xFF) as f32 * w00
                + ((p10 >> 16) & 0xFF) as f32 * w10
                + ((p01 >> 16) & 0xFF) as f32 * w01
                + ((p11 >> 16) & 0xFF) as f32 * w11)
                * INV255;
            out[3][l] = ((p00 >> 24) as f32 * w00
                + (p10 >> 24) as f32 * w10
                + (p01 >> 24) as f32 * w01
                + (p11 >> 24) as f32 * w11)
                * INV255;
        }
    }
    out
}

/// Shared wave-level driver for 2D block-compressed textures (ASTC sRGB/UNORM & ETC2 8-bit).
#[inline(always)]
unsafe fn sample_wave_compressed_impl(
    req: *mut TexWaveRequest,
    mut sample_quad: impl FnMut(
        &DescriptorImageBinding,
        &DescriptorSamplerBinding,
        u32,
        &[f32; 4],
        &[f32; 4],
        bool,
    ) -> [[f32; 4]; 4],
) {
    if kill_tex_enabled() {
        fill_wave_rgba(req, 0.5, 0.5, 0.5, 1.0);
        return;
    }
    let r = &mut *req;
    if r.img.is_null() || r.samp.is_null() {
        fill_wave_default(req);
        return;
    }
    let img = &*r.img;
    let samp = &*r.samp;
    if img.ptr.is_null() {
        fill_wave_default(req);
        return;
    }
    let flags = r.flags;
    let has_bias = (flags & SAMPLE_FLAG_BIAS) != 0;
    let uniform_lod = (flags & SAMPLE_FLAG_UNIFORM_LOD_OFFSET) != 0;
    let n_quads = ((r.lane_count as usize).min(64)) >> 2;
    // The compressed path picks one mip pair per quad. Check the entire wave
    // before replacing any input coordinates with sampled colors.
    if has_bias && !uniform_lod {
        for q in 0..n_quads {
            let base = q * 4;
            if r.active_quad_mask & (1 << q) != 0
                && r.data[3][base + 1..base + 4]
                    .iter()
                    .any(|&bias| bias != r.data[3][base])
            {
                return sample_wave_fallback_nonuniform(req);
            }
        }
    }
    crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveCompressed);
    let base_w = mip_dim(img.width, img.base_mip as u32) as f32;
    let base_h = mip_dim(img.height, img.base_mip as u32) as f32;
    let max_mip_idx = (img.mip_count as u32).max(1) - 1;
    let max_mip_f = max_mip_idx as f32;
    let samp_min_lod = samp.min_lod;
    let samp_max_lod = samp.max_lod.max(samp_min_lod);
    let mag_lin = samp.mag_filter == VK_FILTER_LINEAR;
    let min_lin = samp.min_filter == VK_FILTER_LINEAR;
    let mip_lin = samp.mipmap_mode == VK_SAMPLER_MIPMAP_MODE_LINEAR;

    let mut qmask = r.active_quad_mask;
    for q in 0..n_quads {
        if (qmask & 1) != 0 {
            let base = q * 4;
            let u = [
                r.data[0][base],
                r.data[0][base + 1],
                r.data[0][base + 2],
                r.data[0][base + 3],
            ];
            let v = [
                r.data[1][base],
                r.data[1][base + 1],
                r.data[1][base + 2],
                r.data[1][base + 3],
            ];
            let (lod, use_linear) = if max_mip_idx == 0 && mag_lin == min_lin && !has_bias {
                (0.0f32, mag_lin)
            } else {
                let dudx = (u[1] - u[0]) * base_w;
                let dvdx = (v[1] - v[0]) * base_h;
                let dudy = (u[2] - u[0]) * base_w;
                let dvdy = (v[2] - v[0]) * base_h;
                let rho_sq = (dudx * dudx + dvdx * dvdx).max(dudy * dudy + dvdy * dvdy);
                let base_lambda = 0.5 * footprint_log2(rho_sq);
                let bias = if has_bias {
                    if uniform_lod {
                        r.lod_offset
                    } else {
                        r.data[3][base]
                    }
                } else {
                    0.0
                };
                let lambda_prime = (base_lambda + clamp_lod_bias(samp.mip_lod_bias, bias))
                    .clamp(samp_min_lod, samp_max_lod);
                (
                    lambda_prime.clamp(0.0, max_mip_f),
                    if lambda_prime <= 0.0 {
                        mag_lin
                    } else {
                        min_lin
                    },
                )
            };
            let q_soa = if max_mip_idx == 0 || !mip_lin {
                let m = nearest_mip_from_lod(lod, max_mip_idx);
                sample_quad(img, samp, m, &u, &v, use_linear)
            } else {
                let (m0, m1, frac) = trilinear_mip_pair(lod, max_mip_idx);
                if m0 == m1 {
                    sample_quad(img, samp, m0, &u, &v, use_linear)
                } else {
                    let c0 = sample_quad(img, samp, m0, &u, &v, use_linear);
                    let c1 = sample_quad(img, samp, m1, &u, &v, use_linear);
                    lerp_soa_quad(&c0, &c1, frac)
                }
            };
            for c in 0..4 {
                r.data[c][base] = q_soa[c][0];
                r.data[c][base + 1] = q_soa[c][1];
                r.data[c][base + 2] = q_soa[c][2];
                r.data[c][base + 3] = q_soa[c][3];
            }
        }
        qmask >>= 1;
    }
}

/// Fast wave sampler for 2D compressed ASTC sRGB (`<= 8x8`), ETC2 8-bit, and BC1/BC2/BC3/BC7 textures.
pub unsafe extern "C" fn vrooom_sample_wave_compressed_8bit<const CODEC: u8, const SRGB: bool>(
    req: *mut TexWaveRequest,
) {
    let mut last_blk = LastCompressedBlock::EMPTY;
    sample_wave_compressed_impl(req, |img, samp, mip, u, v, linear| {
        sample_quad_compressed_8bit_soa_cached::<CODEC, SRGB>(
            img,
            samp,
            mip,
            0,
            u,
            v,
            linear,
            &mut last_blk,
        )
    });
}

/// Fast 4-lane (2x2 quad) ASTC LDR UNORM block-cached mip level sampler.
#[inline(always)]
pub(super) unsafe fn sample_quad_astc_unorm_soa(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    mip: u32,
    layer: u32,
    u4: &[f32; 4],
    v4: &[f32; 4],
    linear: bool,
) -> [[f32; 4]; 4] {
    let mut last = LastCompressedBlock::EMPTY;
    sample_quad_astc_unorm_soa_cached(img, samp, mip, layer, u4, v4, linear, &mut last)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn sample_quad_astc_unorm_soa_cached(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    mip: u32,
    layer: u32,
    u4: &[f32; 4],
    v4: &[f32; 4],
    linear: bool,
    last: &mut LastCompressedBlock<[u16; 4]>,
) -> [[f32; 4]; 4] {
    const INV65536: f32 = 1.0 / 65536.0;
    #[inline(always)]
    fn u16_to_unorm(c: u16) -> f32 {
        if c == 65535 {
            1.0
        } else {
            c as f32 * INV65536
        }
    }
    let rel_mip = (img.base_mip as u32 + mip).min((MAX_MIP_LEVELS - 1) as u32);
    let mw = mip_dim(img.width, rel_mip) as i32;
    let mh = mip_dim(img.height, rel_mip) as i32;
    let bw = (img.block_w as u32).max(1);
    let bh = (img.block_h as u32).max(1);
    let stride = img.mip_stride(rel_mip) as usize;
    let block_bytes = img.bpp as usize;
    let blocks_x = (mw as u32).div_ceil(bw) as u64;
    let blocks_y = (mh as u32).div_ceil(bh) as u64;
    let base_off = ((img.base_layer as u32 + layer) as u64)
        .saturating_mul(img.layer_stride)
        .saturating_add(img.mip_offset(rel_mip));
    let plane_end = if blocks_x > 0 && blocks_y > 0 {
        base_off
            .saturating_add((blocks_y - 1).saturating_mul(stride as u64))
            .saturating_add(blocks_x.saturating_mul(block_bytes as u64))
    } else {
        base_off
    };
    let fmt = img.format;
    let astc_ok = crate::astc::astc_ldr_info(fmt).is_some_and(|(ebw, ebh, _)| {
        ebw as u32 == bw && ebh as u32 == bh && bw.saturating_mul(bh) <= 144
    });
    if !astc_ok
        || mw <= 0
        || mh <= 0
        || block_bytes < 16
        || plane_end > img.size
        || img.ptr.is_null()
    {
        let c = robust_oob_texel_unswizzled(img, false);
        return [[c[0]; 4], [c[1]; 4], [c[2]; 4], [c[3]; 4]];
    }
    let base_ptr = img.ptr.add(base_off as usize);
    let pow2_w = (mw & (mw - 1)) == 0;
    let pow2_h = (mh & (mh - 1)) == 0;
    let addr_u = samp.address_u;
    let addr_v = samp.address_v;
    let mw_f = mw as f32;
    let mh_f = mh as f32;
    let abs_mip_u32 = rel_mip;

    let mut fetch_px = |x: i32, y: i32| -> [u16; 4] {
        let xu = x as u32;
        let yu = y as u32;
        let (bx, lx) = astc_block_divmod(xu, bw);
        let (by, ly) = astc_block_divmod(yu, bh);
        if bx != last.bx || by != last.by || abs_mip_u32 != last.mip || layer != last.layer {
            let bptr = base_ptr.add((by as usize) * stride + (bx as usize) * block_bytes);
            last.ptr = crate::astc::get_astc_gen16_block(fmt, bptr);
            last.mip = abs_mip_u32;
            last.layer = layer;
            last.bx = bx;
            last.by = by;
        }
        *last.ptr.add((ly * bw + lx) as usize)
    };

    let mut out = [[0.0f32; 4]; 4];
    if !linear {
        for l in 0..4 {
            let x = wrap_fast_2d(fast_floor_i32(u4[l] * mw_f), mw, pow2_w, addr_u);
            let y = wrap_fast_2d(fast_floor_i32(v4[l] * mh_f), mh, pow2_h, addr_v);
            let p = fetch_px(x, y);
            out[0][l] = u16_to_unorm(p[0]);
            out[1][l] = u16_to_unorm(p[1]);
            out[2][l] = u16_to_unorm(p[2]);
            out[3][l] = u16_to_unorm(p[3]);
        }
        return out;
    }

    for l in 0..4 {
        let su = u4[l] * mw_f - 0.5;
        let sv = v4[l] * mh_f - 0.5;
        let flu = su.floor();
        let flv = sv.floor();
        let x0_raw = fast_floor_i32(flu);
        let y0_raw = fast_floor_i32(flv);
        let fx = bilinear_frac(su, flu);
        let fy = bilinear_frac(sv, flv);
        let x0 = wrap_fast_2d(x0_raw, mw, pow2_w, addr_u);
        let x1 = wrap_fast_2d(x0_raw.saturating_add(1), mw, pow2_w, addr_u);
        let y0 = wrap_fast_2d(y0_raw, mh, pow2_h, addr_v);
        let y1 = wrap_fast_2d(y0_raw.saturating_add(1), mh, pow2_h, addr_v);

        let p00 = fetch_px(x0, y0);
        let p10 = fetch_px(x1, y0);
        let p01 = fetch_px(x0, y1);
        let p11 = fetch_px(x1, y1);

        let w00 = (1.0 - fx) * (1.0 - fy);
        let w10 = fx * (1.0 - fy);
        let w01 = (1.0 - fx) * fy;
        let w11 = fx * fy;
        for c in 0..4 {
            out[c][l] = u16_to_unorm(p00[c]) * w00
                + u16_to_unorm(p10[c]) * w10
                + u16_to_unorm(p01[c]) * w01
                + u16_to_unorm(p11[c]) * w11;
        }
    }
    out
}

/// Fast wave sampler for 2D compressed ASTC UNORM textures (`4x4`..=`12x12`).
pub unsafe extern "C" fn vrooom_sample_wave_astc_unorm(req: *mut TexWaveRequest) {
    let mut last_blk = LastCompressedBlock::EMPTY;
    sample_wave_compressed_impl(req, |img, samp, mip, u, v, linear| {
        sample_quad_astc_unorm_soa_cached(img, samp, mip, 0, u, v, linear, &mut last_blk)
    });
}

pub fn select_wave_compressed_8bit(is_astc: bool, srgb: bool) -> crate::abi::WaveSampleFn {
    match (is_astc, srgb) {
        (true, true) => vrooom_sample_wave_compressed_8bit::<COMPRESSED_CODEC_ASTC, true>,
        (true, false) => vrooom_sample_wave_astc_unorm,
        (false, false) => vrooom_sample_wave_compressed_8bit::<COMPRESSED_CODEC_ETC2, false>,
        (false, true) => vrooom_sample_wave_compressed_8bit::<COMPRESSED_CODEC_ETC2, true>,
    }
}

pub fn select_wave_compressed_bc_8bit(srgb: bool) -> crate::abi::WaveSampleFn {
    if srgb {
        vrooom_sample_wave_compressed_8bit::<COMPRESSED_CODEC_BC, true>
    } else {
        vrooom_sample_wave_compressed_8bit::<COMPRESSED_CODEC_BC, false>
    }
}

#[cfg(test)]
mod astc_divmod_tests {
    use super::astc_block_divmod;

    #[test]
    fn astc_block_divmod_matches_runtime_divmod() {
        // Every ASTC LDR block extent, exhaustive over plausible texture
        // coordinates plus boundaries near u32::MAX.
        for d in [4u32, 5, 6, 8, 10, 12] {
            for x in 0..=65_535u32 {
                assert_eq!(astc_block_divmod(x, d), (x / d, x % d), "x={x} d={d}");
            }
            let mut state = 0x9E37_79B9u32 ^ d;
            for _ in 0..100_000 {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                assert_eq!(
                    astc_block_divmod(state, d),
                    (state / d, state % d),
                    "x={state} d={d}"
                );
            }
            for x in [u32::MAX - 12, u32::MAX - 1, u32::MAX] {
                assert_eq!(astc_block_divmod(x, d), (x / d, x % d), "x={x} d={d}");
            }
        }
    }

    /// Manual bench: `cargo test --release -p vrooom-tex astc_divmod_bench -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn astc_divmod_bench() {
        use std::hint::black_box;
        use std::time::Instant;
        // 16 bilinear corners of a quad, mixed non-power-of-two extents.
        let coords: Vec<u32> = (0..16_384u32).map(|i| (i * 2_654_435_761) >> 13).collect();
        for d in [5u32, 6, 10, 12] {
            let mut best = [f64::MAX; 2];
            for _ in 0..7 {
                let t = Instant::now();
                let mut acc = 0u32;
                for &x in &coords {
                    let (q, r) = (black_box(x) / black_box(d), black_box(x) % black_box(d));
                    acc = acc.wrapping_add(q ^ r);
                }
                black_box(acc);
                best[0] = best[0].min(t.elapsed().as_nanos() as f64 / coords.len() as f64);
                let t = Instant::now();
                let mut acc = 0u32;
                for &x in &coords {
                    let (q, r) = astc_block_divmod(black_box(x), black_box(d));
                    acc = acc.wrapping_add(q ^ r);
                }
                black_box(acc);
                best[1] = best[1].min(t.elapsed().as_nanos() as f64 / coords.len() as f64);
            }
            println!(
                "astc divmod d={d}: runtime {:.3} ns/op, const-dispatch {:.3} ns/op ({:.2}x)",
                best[0],
                best[1],
                best[0] / best[1]
            );
        }
    }
}
