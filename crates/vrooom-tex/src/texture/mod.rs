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

//! Zero-allocation software texture sampling (1D / 1DArray / 2D / 2DArray / 3D /
//! Cube / CubeArray / BufferView; NEAREST / BILINEAR / TRILINEAR with quad implicit
//! LOD, explicit LOD/Grad/MinLod, wrap/mirror/clamp/border addressing, shadow Dref
//! compare, Gather, QueryLod, VkComponentMapping swizzle, and full UNORM/SNORM/sRGB/
//! f16/f32/packed/int format decode), storage image load/store, and SSBO atomics.
//!
//! ## Module Map
//! - [`formats`]: Texel format encoders/decoders (`resolve_texel_{read,write}_fn`),
//!   swizzle, border colors, wrap/cube math, and single-texel RGBA8/sRGB samplers.
//! - [`wave_simd`]: Single-source portable `fearless_simd` wave (64-lane) & quad (4-lane)
//!   texture samplers across 14 formats, cubemaps, and 64 KiB tile-cached RO textures.
//! - [`quad_fast`]: Mipmapped/anisotropic quad & wave samplers, compressed ASTC/ETC2
//!   block-cached wave samplers, LOD planner, and non-uniform wave fallback.
//! - [`scalar_ops`]: Generic 1D/2D/3D/Cube/Array `vrooom_sample_2d_quad*`, gather,
//!   query LOD/size/samples, fetch, write, texel pointer, and SSBO atomics.

mod formats;
mod quad_fast;
mod scalar_ops;
mod wave_simd;

#[cfg(test)]
mod tests;

pub use vrooom_vk::{
    f16_to_f32_bits, f32_to_f16_bits, f32_to_f16_rtz_bits, linear_to_srgb_u8, srgb_u8_to_linear,
    SRGB_TO_LINEAR_TABLE,
};

pub use formats::{
    border_color_for_image, has_write_texel, resolve_fmt_codec_id, resolve_texel_read_fn,
    resolve_texel_read_fn_with_aspect, resolve_texel_write_fn, swizzle_source, vrooom_f16_to_f32,
    vrooom_f32_to_f16, vrooom_f32_to_f16_rtz, SwizzleSource, TexelCodecEntry, CODEC_ID_UNRESOLVED,
    CODEC_ID_UNSUPPORTED, CODEC_TABLE,
};
pub use quad_fast::{
    sample_2d_quad_fast_resolved, select_wave_compressed_8bit, select_wave_compressed_bc_8bit,
    select_wave_rgba8_aniso, select_wave_sampler_for_binding, vrooom_sample_2d_mip_rgba8_fast,
    vrooom_sample_2d_mip_rgba8_swizzled, vrooom_sample_2d_quad_fast_ptr,
    vrooom_sample_2d_quad_uniform_dyn, vrooom_sample_2d_single_mip_cached,
    vrooom_sample_2d_single_mip_fast, vrooom_sample_2d_single_mip_swizzled,
    vrooom_sample_wave_astc_unorm, vrooom_sample_wave_compressed_8bit, vrooom_sample_wave_dynamic,
    vrooom_sample_wave_fallback, vrooom_sample_wave_kill, vrooom_sample_wave_rgba8_aniso,
};
pub use scalar_ops::{
    kill_tex_enabled, sanitize_db_image_copy, sanitize_db_sampler_copy, vrooom_atomic_u32,
    vrooom_atomic_u64, vrooom_image_fetch_quad, vrooom_image_fetch_quad_nu,
    vrooom_image_fetch_quad_nu_ptr, vrooom_image_fetch_quad_ptr, vrooom_image_gather_quad,
    vrooom_image_gather_quad_nu, vrooom_image_gather_quad_nu_ptr, vrooom_image_gather_quad_ptr,
    vrooom_image_query_lod_quad, vrooom_image_query_lod_quad_nu,
    vrooom_image_query_lod_quad_nu_ptr, vrooom_image_query_lod_quad_ptr,
    vrooom_image_query_samples, vrooom_image_query_samples_ptr, vrooom_image_query_size,
    vrooom_image_query_size_ptr, vrooom_image_texel_ptr, vrooom_image_texel_ptr_raw,
    vrooom_image_write_quad, vrooom_image_write_quad_nu, vrooom_image_write_quad_nu_ptr,
    vrooom_image_write_quad_ptr, vrooom_sample_2d_quad, vrooom_sample_2d_quad_nu,
    vrooom_sample_2d_quad_nu_ptr, ATOMIC_OP_AND, ATOMIC_OP_COMPARE_EXCHANGE, ATOMIC_OP_EXCHANGE,
    ATOMIC_OP_FADD, ATOMIC_OP_IADD, ATOMIC_OP_ISUB, ATOMIC_OP_LOAD, ATOMIC_OP_OR, ATOMIC_OP_SMAX,
    ATOMIC_OP_SMIN, ATOMIC_OP_STORE, ATOMIC_OP_UMAX, ATOMIC_OP_UMIN, ATOMIC_OP_XOR,
};
pub use wave_simd::{
    select_sample_2d_single_mip_fast, select_wave_2d_generic_fmt, select_wave_2d_mip,
    select_wave_2d_mip_a2b10g10r10, select_wave_2d_mip_r8, select_wave_2d_single,
    select_wave_2d_single_a2b10g10r10, select_wave_2d_single_r8, select_wave_cached_rgba8,
    select_wave_cube,
};

// VkFormat numeric constants matching vulkan_core.h
pub(super) const VK_FORMAT_R4G4B4A4_UNORM_PACK16: u32 = 2;
pub(super) const VK_FORMAT_B4G4R4A4_UNORM_PACK16: u32 = 3;
pub(super) const VK_FORMAT_R5G6B5_UNORM_PACK16: u32 = 4;
pub(super) const VK_FORMAT_B5G6R5_UNORM_PACK16: u32 = 5;
pub(super) const VK_FORMAT_R5G5B5A1_UNORM_PACK16: u32 = 6;
pub(super) const VK_FORMAT_B5G5R5A1_UNORM_PACK16: u32 = 7;
pub(super) const VK_FORMAT_A1R5G5B5_UNORM_PACK16: u32 = 8;
pub(super) const VK_FORMAT_A1B5G5R5_UNORM_PACK16: u32 = 1000470000;
pub(super) const VK_FORMAT_A8_UNORM: u32 = 1000470001;
pub(super) const VK_FORMAT_R8_UNORM: u32 = 9;
pub(super) const VK_FORMAT_R8_SNORM: u32 = 10;
pub(super) const VK_FORMAT_R8_UINT: u32 = 13;
pub(super) const VK_FORMAT_R8_SINT: u32 = 14;
pub(super) const VK_FORMAT_R8_SRGB: u32 = 15;
pub(super) const VK_FORMAT_R8G8_UNORM: u32 = 16;
pub(super) const VK_FORMAT_R8G8_SNORM: u32 = 17;
pub(super) const VK_FORMAT_R8G8_UINT: u32 = 20;
pub(super) const VK_FORMAT_R8G8_SINT: u32 = 21;
pub(super) const VK_FORMAT_R8G8_SRGB: u32 = 22;
pub(super) const VK_FORMAT_R8G8B8A8_UNORM: u32 = 37;
pub(super) const VK_FORMAT_R8G8B8A8_SNORM: u32 = 38;
pub(super) const VK_FORMAT_R8G8B8A8_UINT: u32 = 41;
pub(super) const VK_FORMAT_R8G8B8A8_SINT: u32 = 42;
pub(super) const VK_FORMAT_R8G8B8A8_SRGB: u32 = 43;
pub(super) const VK_FORMAT_B8G8R8A8_UNORM: u32 = 44;
pub(super) const VK_FORMAT_B8G8R8A8_SNORM: u32 = 45;
pub(super) const VK_FORMAT_B8G8R8A8_SRGB: u32 = 50;
pub(super) const VK_FORMAT_A8B8G8R8_UNORM_PACK32: u32 = 51;
pub(super) const VK_FORMAT_A8B8G8R8_SNORM_PACK32: u32 = 52;
pub(super) const VK_FORMAT_A8B8G8R8_UINT_PACK32: u32 = 55;
pub(super) const VK_FORMAT_A8B8G8R8_SINT_PACK32: u32 = 56;
pub(super) const VK_FORMAT_A8B8G8R8_SRGB_PACK32: u32 = 57;
pub(super) const VK_FORMAT_A2R10G10B10_UNORM_PACK32: u32 = 58;
pub(super) const VK_FORMAT_A2R10G10B10_UINT_PACK32: u32 = 62;
pub(super) const VK_FORMAT_A2B10G10R10_UNORM_PACK32: u32 = 64;
pub(super) const VK_FORMAT_A2B10G10R10_UINT_PACK32: u32 = 68;
pub(super) const VK_FORMAT_R16_UNORM: u32 = 70;
pub(super) const VK_FORMAT_R10X6_UNORM_PACK16: u32 = 1000156007;
pub(super) const VK_FORMAT_R10X6G10X6_UNORM_2PACK16: u32 = 1000156008;
pub(super) const VK_FORMAT_R16_SNORM: u32 = 71;
pub(super) const VK_FORMAT_R16_UINT: u32 = 74;
pub(super) const VK_FORMAT_R16_SINT: u32 = 75;
pub(super) const VK_FORMAT_R16_SFLOAT: u32 = 76;
pub(super) const VK_FORMAT_R16G16_UNORM: u32 = 77;
pub(super) const VK_FORMAT_R16G16_SNORM: u32 = 78;
pub(super) const VK_FORMAT_R16G16_UINT: u32 = 81;
pub(super) const VK_FORMAT_R16G16_SINT: u32 = 82;
pub(super) const VK_FORMAT_R16G16_SFLOAT: u32 = 83;
pub(super) const VK_FORMAT_R16G16B16A16_UNORM: u32 = 91;
pub(super) const VK_FORMAT_R16G16B16A16_SNORM: u32 = 92;
pub(super) const VK_FORMAT_R16G16B16A16_UINT: u32 = 95;
pub(super) const VK_FORMAT_R16G16B16A16_SINT: u32 = 96;
pub(super) const VK_FORMAT_R16G16B16A16_SFLOAT: u32 = 97;
pub(super) const VK_FORMAT_R32_UINT: u32 = 98;
pub(super) const VK_FORMAT_R32_SINT: u32 = 99;
pub(super) const VK_FORMAT_R32_SFLOAT: u32 = 100;
pub(super) const VK_FORMAT_R32G32_UINT: u32 = 101;
pub(super) const VK_FORMAT_R32G32_SINT: u32 = 102;
pub(super) const VK_FORMAT_R32G32_SFLOAT: u32 = 103;
pub(super) const VK_FORMAT_R32G32B32A32_UINT: u32 = 107;
pub(super) const VK_FORMAT_R32G32B32A32_SINT: u32 = 108;
pub(super) const VK_FORMAT_R32G32B32A32_SFLOAT: u32 = 109;
pub(super) const VK_FORMAT_B10G11R11_UFLOAT_PACK32: u32 = 122;
pub(super) const VK_FORMAT_E5B9G9R9_UFLOAT_PACK32: u32 = 123;
pub(super) const VK_FORMAT_D16_UNORM: u32 = 124;
pub(super) const VK_FORMAT_X8_D24_UNORM_PACK32: u32 = 125;
pub(super) const VK_FORMAT_D32_SFLOAT: u32 = 126;
pub(super) const VK_FORMAT_S8_UINT: u32 = 127;
pub(super) const VK_FORMAT_D16_UNORM_S8_UINT: u32 = 128;
pub(super) const VK_FORMAT_D24_UNORM_S8_UINT: u32 = 129;
pub(super) const VK_FORMAT_D32_SFLOAT_S8_UINT: u32 = 130;
pub(super) const VK_FORMAT_A4R4G4B4_UNORM_PACK16: u32 = 1_000_340_000;
pub(super) const VK_FORMAT_A4B4G4R4_UNORM_PACK16: u32 = 1_000_340_001;

pub(super) const VK_IMAGE_ASPECT_DEPTH_BIT: u32 = 0x0000_0002;
pub(super) const VK_IMAGE_ASPECT_STENCIL_BIT: u32 = 0x0000_0004;

// VkImageViewType constants
pub(super) const VK_IMAGE_VIEW_TYPE_1D: u8 = 0;
pub(super) const VK_IMAGE_VIEW_TYPE_3D: u8 = 2;
pub(super) const VK_IMAGE_VIEW_TYPE_CUBE: u8 = 3;
pub(super) const VK_IMAGE_VIEW_TYPE_1D_ARRAY: u8 = 4;
pub(super) const VK_IMAGE_VIEW_TYPE_2D_ARRAY: u8 = 5;
pub(super) const VK_IMAGE_VIEW_TYPE_CUBE_ARRAY: u8 = 6;

// VkFilter / VkSamplerMipmapMode
pub(super) const VK_FILTER_LINEAR: u8 = 1;
pub(super) const VK_SAMPLER_MIPMAP_MODE_LINEAR: u8 = 1;

// VkSamplerAddressMode
pub(super) const VK_SAMPLER_ADDRESS_MODE_REPEAT: u8 = 0;
pub(super) const VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT: u8 = 1;
pub(super) const VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE: u8 = 2;
pub(super) const VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER: u8 = 3;
pub(super) const VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE: u8 = 4;

/// Maximum magnitude of combined sampler + shader LOD bias (`VkPhysicalDeviceLimits::maxSamplerLodBias`).
pub const MAX_SAMPLER_LOD_BIAS: f32 = 16.0;

#[inline(always)]
pub(super) fn clamp_lod_bias(sampler_bias: f32, shader_bias: f32) -> f32 {
    let sum = sampler_bias + shader_bias;
    if sum.is_nan() {
        0.0
    } else {
        sum.clamp(-MAX_SAMPLER_LOD_BIAS, MAX_SAMPLER_LOD_BIAS)
    }
}

/// Resolve trilinear mip pair `(m0, m1, frac)` from `lod` and `max_mip_idx`, mapping
/// non-finite/NaN `lod` to `(0, 0, 0.0)` (or `(max_mip_idx, max_mip_idx, 0.0)` for `+Inf`)
/// and collapsing near-integer weights (`!(frac > 1e-5)`) to a single mip fetch.
#[inline(always)]
pub(super) fn trilinear_mip_pair(lod: f32, max_mip_idx: u32) -> (u32, u32, f32) {
    if !lod.is_finite() {
        let m = if lod.is_infinite() && lod.is_sign_positive() {
            max_mip_idx
        } else {
            0
        };
        return (m, m, 0.0);
    }
    let d = lod.clamp(0.0, max_mip_idx as f32);
    let m0 = (formats::fast_floor_i32(d).max(0) as u32).min(max_mip_idx);
    let m1 = (m0 + 1).min(max_mip_idx);
    let frac = (d - m0 as f32).clamp(0.0, 1.0);
    if m0 == m1 || !(frac > 1e-5) {
        (m0, m0, 0.0)
    } else {
        (m0, m1, frac)
    }
}

/// Compute bilinear fractional weight `s - floor(s)` in `[0.0, 1.0]`, sanitizing non-finite
/// results (`±Inf - ±Inf` or `NaN - NaN`) to `0.0` so non-finite coordinates under clamped
/// or border addressing never poison bilinear filtering with `NaN`.
#[inline(always)]
pub(crate) fn bilinear_frac(s: f32, fl: f32) -> f32 {
    let f = s - fl;
    if f.is_nan() {
        0.0
    } else {
        f
    }
}

// Sample flags bitfield shared with compiler.rs
pub const SAMPLE_FLAG_EXPLICIT_LOD: u32 = 1 << 0;
pub const SAMPLE_FLAG_DREF: u32 = 1 << 1;
pub const SAMPLE_FLAG_BIAS: u32 = 1 << 2;
pub const SAMPLE_FLAG_CONST_OFFSET: u32 = 1 << 3;
pub const SAMPLE_FLAG_ARRAYED: u32 = 1 << 4;
pub const SAMPLE_FLAG_DIM_1D: u32 = 1 << 5;
pub const SAMPLE_FLAG_DIM_3D: u32 = 1 << 6;
pub const SAMPLE_FLAG_DIM_CUBE: u32 = 1 << 7;
pub const SAMPLE_FLAG_HAS_GRAD: u32 = 1 << 8;
pub const SAMPLE_FLAG_HAS_MIN_LOD: u32 = 1 << 9;
pub const SAMPLE_FLAG_DIM_BUFFER: u32 = 1 << 10;
/// When set on `TexWaveRequest.flags`, `req.lod_offset` holds a uniform scalar LOD / bias value
/// instead of reading 64 per-lane floats from `req.data[3]`.
pub const SAMPLE_FLAG_UNIFORM_LOD_OFFSET: u32 = 1 << 11;
/// When set on `vrooom_image_fetch_quad`, an explicit MSAA sample index is supplied (`OpImageFetch`/`OpImageRead` Sample operand).
pub const SAMPLE_FLAG_HAS_SAMPLE: u32 = 1 << 12;
/// Gather-extended flags (`vrooom_image_gather_quad` only):
/// - `DYN_COMP` (bit 11): `extra4` holds per-lane component index (`I32X4`).
/// - `DYN_OFFSET` (bit 14): `out_rgba4 + 32` = `ox: I32X4`, `out_rgba4 + 48` = `oy: I32X4`.
/// - `CONST_OFFSETS` (bit 15): `out_rgba4 + 32..64` = 4 `(ox, oy)` pairs (`[i32; 8]`).
pub const SAMPLE_FLAG_DYN_COMP: u32 = 1 << 11;
pub const SAMPLE_FLAG_DYN_OFFSET: u32 = 1 << 14;
pub const SAMPLE_FLAG_CONST_OFFSETS: u32 = 1 << 15;
/// For `OpImageTexelPointer`: request a 64-bit (8-byte) texel pointer instead of 32-bit (4-byte).
pub const SAMPLE_FLAG_TEXEL_64BIT: u32 = 1 << 16;

// ============================================================================
// IEEE-754 Half-Float (f16) & Packed Format Conversions
// ============================================================================

#[cfg(test)]
mod non_finite_coord_tests {
    use super::formats::{sample_rgba8_prepared, sample_rgba8_srgb_prepared};
    use super::scalar_ops::sample_level_2d;
    use super::*;
    use crate::{DescriptorImageBinding, DescriptorSamplerBinding};

    #[test]
    fn sampling_non_finite_coords_does_not_overflow_in_debug() {
        let mut pixels = [0xFF80_4020u32; 16];
        let base_ptr = pixels.as_mut_ptr() as *const u8;
        let mut img = DescriptorImageBinding::default();
        img.ptr = base_ptr as *mut u8;
        img.size = (pixels.len() * 4) as u64;
        img.width = 4;
        img.height = 4;
        img.depth = 1;
        img.mip_count = 1;
        img.layer_count = 1;
        img.bpp = 4;
        img.format = VK_FORMAT_R8G8B8A8_UNORM;
        img.mip0_stride = 16;

        let mut samp = DescriptorSamplerBinding::default();
        samp.mag_filter = VK_FILTER_LINEAR;
        samp.min_filter = VK_FILTER_LINEAR;
        samp.address_u = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        samp.address_v = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;

        let bad_coords = [
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(0x7FA0_0001), // sNaN
            1.0e9,
            -1.0e9,
            1.0e38,
            -1.0e38,
        ];
        for &u in &bad_coords {
            for &v in &bad_coords {
                for &linear in &[false, true] {
                    unsafe {
                        let c1 = sample_rgba8_prepared::<false>(
                            base_ptr, 4, 4, 16, true, true, 2, 2, u, v, linear,
                        );
                        let c2 = sample_rgba8_srgb_prepared::<false>(
                            base_ptr, 4, 4, 16, true, true, 2, 2, u, v, linear,
                        );
                        let c3 = sample_level_2d(
                            &img,
                            &samp,
                            0,
                            0,
                            u,
                            v,
                            i32::MAX,
                            i32::MIN,
                            linear,
                            None,
                            false,
                        );
                        for ch in 0..4 {
                            assert!(!c1[ch].is_nan(), "sample_rgba8_prepared NaN for ({u},{v})");
                            assert!(
                                !c2[ch].is_nan(),
                                "sample_rgba8_srgb_prepared NaN for ({u},{v})"
                            );
                            assert!(!c3[ch].is_nan(), "sample_level_2d NaN for ({u},{v})");
                        }
                    }
                }
            }
        }

        // Verify SIMD quad & wave samplers (including CLAMP_TO_BORDER), trilinear NaN LOD/bias,
        // and all 3 YCbCr bilinear branches never produce NaN or catastrophic cancellation.
        let mut desc = Box::new(crate::abi::DescriptorTable::default());
        desc.images[0][0] = img;
        desc.samplers[0][0] = samp;
        let u4 = [
            f32::from_bits(0x7FA0_0001),
            f32::INFINITY,
            f32::NEG_INFINITY,
            1.0e9,
        ];
        let v4 = [1.0, f32::NEG_INFINITY, f32::INFINITY, -1.0e9];
        let zero4 = [0.0f32; 4];
        let mut out_fast = [0.0f32; 16];
        let mut out_scalar = [0.0f32; 16];
        unsafe {
            // Matching RGBA8_UNORM fast path vs true scalar `sample_level_2d` (via CONST_OFFSET=0).
            vrooom_sample_2d_single_mip_fast::<false, false, true>(
                &*desc,
                0,
                0,
                u4.as_ptr(),
                v4.as_ptr(),
                zero4.as_ptr(),
                0,
                out_fast.as_mut_ptr(),
            );
            vrooom_sample_2d_quad(
                &*desc,
                0,
                0,
                u4.as_ptr(),
                v4.as_ptr(),
                zero4.as_ptr(),
                SAMPLE_FLAG_CONST_OFFSET,
                out_scalar.as_mut_ptr(),
            );
        }
        for i in 0..16 {
            assert!(!out_fast[i].is_nan(), "fast quad sampler NaN at {i}");
            assert!(!out_scalar[i].is_nan(), "scalar quad sampler NaN at {i}");
            assert!(
                (out_fast[i] - out_scalar[i]).abs() < 1e-4,
                "fast vs scalar non-finite quad mismatch at {i}: {} vs {}",
                out_fast[i],
                out_scalar[i]
            );
        }

        // Also test BGRA8_SRGB fast path vs true scalar `sample_level_2d`.
        desc.images[0][0].format = VK_FORMAT_B8G8R8A8_SRGB;
        unsafe {
            vrooom_sample_2d_single_mip_fast::<true, true, true>(
                &*desc,
                0,
                0,
                u4.as_ptr(),
                v4.as_ptr(),
                zero4.as_ptr(),
                0,
                out_fast.as_mut_ptr(),
            );
            vrooom_sample_2d_quad(
                &*desc,
                0,
                0,
                u4.as_ptr(),
                v4.as_ptr(),
                zero4.as_ptr(),
                SAMPLE_FLAG_CONST_OFFSET,
                out_scalar.as_mut_ptr(),
            );
        }
        for i in 0..16 {
            assert!(
                !out_fast[i].is_nan(),
                "BGRA8_SRGB fast quad sampler NaN at {i}"
            );
            assert!(
                !out_scalar[i].is_nan(),
                "BGRA8_SRGB scalar quad sampler NaN at {i}"
            );
            assert!((out_fast[i] - out_scalar[i]).abs() < 1e-3);
        }

        // Mipmapped trilinear sampling with explicit Lod = NaN and Bias = NaN must not yield NaN.
        // mip0: 4x4 RGBA8 (stride 16 = 64 B), mip1: 2x2 RGBA8 (canonical 64 B stride -> 128 B).
        let mut mip_pixels = [0xFF80_4020u32; 48];
        let mut mip_img = img;
        mip_img.ptr = mip_pixels.as_mut_ptr() as *mut u8;
        mip_img.size = (mip_pixels.len() * 4) as u64;
        mip_img.mip_count = 2;
        mip_img.mip0_stride = 4 * 4;
        mip_img.set_mip_offset(1, 64);
        let mut mip_samp = samp;
        mip_samp.mipmap_mode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        desc.images[0][0] = mip_img;
        desc.samplers[0][0] = mip_samp;
        let uv_ok = [0.25f32, 0.75, 0.25, 0.75];
        let nan4 = [f32::NAN; 4];
        for flag in [SAMPLE_FLAG_EXPLICIT_LOD, SAMPLE_FLAG_BIAS] {
            let mut out_mip_fast = [0.0f32; 16];
            let mut out_mip_scalar = [0.0f32; 16];
            unsafe {
                vrooom_sample_2d_mip_rgba8_fast::<false, false>(
                    &*desc,
                    0,
                    0,
                    uv_ok.as_ptr(),
                    uv_ok.as_ptr(),
                    nan4.as_ptr(),
                    flag,
                    out_mip_fast.as_mut_ptr(),
                );
                vrooom_sample_2d_quad(
                    &*desc,
                    0,
                    0,
                    uv_ok.as_ptr(),
                    uv_ok.as_ptr(),
                    nan4.as_ptr(),
                    flag | SAMPLE_FLAG_CONST_OFFSET,
                    out_mip_scalar.as_mut_ptr(),
                );
            }
            for i in 0..16 {
                assert!(
                    !out_mip_fast[i].is_nan(),
                    "trilinear fast NaN for flag={flag} i={i}"
                );
                assert!(
                    !out_mip_scalar[i].is_nan(),
                    "trilinear scalar NaN for flag={flag} i={i}"
                );
                assert!(
                    (out_mip_fast[i] - out_mip_scalar[i]).abs() < 1e-4,
                    "trilinear NaN LOD/bias mismatch for flag={flag} i={i}: {} vs {}",
                    out_mip_fast[i],
                    out_mip_scalar[i]
                );
            }
        }

        let mut border_samp = samp;
        border_samp.address_u = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        border_samp.address_v = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        let mut req = crate::abi::TexWaveRequest {
            img: &img,
            samp: &border_samp,
            lane_count: 8,
            flags: 0,
            lod_offset: 0.0,
            active_quad_mask: 0x3,
            _pad0: 0,
            _pad: [0; 8],
            data: [[0.0; 64]; 4],
        };
        req.data[0][..4].copy_from_slice(&u4);
        req.data[1][..4].copy_from_slice(&v4);
        req.data[0][4..8].copy_from_slice(&u4);
        req.data[1][4..8].copy_from_slice(&v4);
        let wave_fn = select_wave_2d_single(false, false, true, wave_simd::ADDR_CLAMP_BORDER);
        unsafe { wave_fn(&mut req) };
        for ch in 0..4 {
            for l in 0..8 {
                assert!(
                    !req.data[ch][l].is_nan(),
                    "wave border sampler NaN ch={ch} l={l}"
                );
            }
        }

        // YCbCr bilinear across all 3 `sample_ycbcr_2d` branches (single-plane, explicit, implicit)
        // with large finite / Inf / NaN in BOTH u and v must preserve exact constant value (128/255).
        let expected_mid = 128.0f32 / 255.0;
        let mut ycbcr_buf = [0x80u8; 64];
        let mut y_img = DescriptorImageBinding::default();
        y_img.ptr = ycbcr_buf.as_mut_ptr();
        y_img.size = ycbcr_buf.len() as u64;
        y_img.width = 4;
        y_img.height = 4;
        y_img.depth = 1;
        y_img.mip_count = 1;
        y_img.layer_count = 1;
        y_img.format = 1000156000; // G8B8G8R8_422_UNORM
        y_img.bpp = 4;
        y_img.mip0_stride = 8;
        y_img.layout_kind = crate::abi::IMG_LAYOUT_YCBCR_PACKED422;
        y_img.chroma_flags = (1 << 2) | 1;
        let mut y_samp = samp;
        y_samp.ycbcr_enable = 1;
        y_samp.ycbcr_model = 0; // RGB_IDENTITY
        y_samp.ycbcr_range = 0; // ITU_FULL
        y_samp.ycbcr_chroma_filter = VK_FILTER_LINEAR as u8;

        for &force_explicit in &[0u8, 1u8] {
            y_samp.ycbcr_force_explicit = force_explicit;
            for &u in &bad_coords {
                for &v in &[
                    0.5,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    f32::NAN,
                    1.0e9,
                    -1.0e9,
                ] {
                    let c = unsafe {
                        crate::ycbcr::sample_ycbcr_2d(
                            &y_img,
                            &y_samp,
                            0,
                            0,
                            u,
                            v,
                            0,
                            0,
                            true,
                            |_, _| [0.0; 4],
                        )
                    };
                    for ch in 0..3 {
                        assert!(
                            (c[ch] - expected_mid).abs() < 1e-4,
                            "YCbCr explicit={force_explicit} bad output {:?} for ({u},{v})",
                            c
                        );
                    }
                    assert!((c[3] - 1.0).abs() < 1e-4);
                }
            }
        }
        // Single-plane non-subsampled branch (`!is_ycbcr_layout`).
        let mut single_img = y_img;
        single_img.layout_kind = crate::abi::IMG_LAYOUT_LINEAR;
        for &u in &bad_coords {
            let c = unsafe {
                crate::ycbcr::sample_ycbcr_2d(
                    &single_img,
                    &y_samp,
                    0,
                    0,
                    u,
                    u,
                    0,
                    0,
                    true,
                    |_, _| [expected_mid, expected_mid, expected_mid, 1.0],
                )
            };
            for ch in 0..3 {
                assert!(
                    (c[ch] - expected_mid).abs() < 1e-4,
                    "YCbCr single-plane bad output {:?} for u={u}",
                    c
                );
            }
        }
    }
}
