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
    resolve_texel_read_fn, resolve_texel_read_fn_with_aspect, resolve_texel_write_fn,
    vrooom_f16_to_f32, vrooom_f32_to_f16, vrooom_f32_to_f16_rtz,
};
pub use quad_fast::{
    select_wave_compressed_8bit, select_wave_compressed_bc_8bit, select_wave_rgba8_aniso,
    vrooom_sample_2d_mip_rgba8_fast,
    vrooom_sample_2d_single_mip_cached, vrooom_sample_2d_single_mip_fast,
    vrooom_sample_wave_astc_unorm, vrooom_sample_wave_compressed_8bit, vrooom_sample_wave_fallback,
    vrooom_sample_wave_kill, vrooom_sample_wave_rgba8_aniso,
};
pub use scalar_ops::{
    kill_tex_enabled, vrooom_atomic_u32, vrooom_atomic_u64, vrooom_image_fetch_quad,
    vrooom_image_fetch_quad_nu, vrooom_image_gather_quad, vrooom_image_gather_quad_nu,
    vrooom_image_query_lod_quad, vrooom_image_query_lod_quad_nu, vrooom_image_query_samples,
    vrooom_image_query_size, vrooom_image_texel_ptr, vrooom_image_write_quad,
    vrooom_image_write_quad_nu, vrooom_sample_2d_quad, vrooom_sample_2d_quad_nu, ATOMIC_OP_AND,
    ATOMIC_OP_COMPARE_EXCHANGE, ATOMIC_OP_EXCHANGE, ATOMIC_OP_IADD, ATOMIC_OP_ISUB, ATOMIC_OP_LOAD,
    ATOMIC_OP_OR, ATOMIC_OP_SMAX, ATOMIC_OP_SMIN, ATOMIC_OP_STORE, ATOMIC_OP_UMAX, ATOMIC_OP_UMIN,
    ATOMIC_OP_XOR,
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
pub(super) const VK_IMAGE_VIEW_TYPE_1D: u32 = 0;
pub(super) const VK_IMAGE_VIEW_TYPE_3D: u32 = 2;
pub(super) const VK_IMAGE_VIEW_TYPE_CUBE: u32 = 3;
pub(super) const VK_IMAGE_VIEW_TYPE_1D_ARRAY: u32 = 4;
pub(super) const VK_IMAGE_VIEW_TYPE_2D_ARRAY: u32 = 5;
pub(super) const VK_IMAGE_VIEW_TYPE_CUBE_ARRAY: u32 = 6;

// VkFilter / VkSamplerMipmapMode
pub(super) const VK_FILTER_LINEAR: u32 = 1;
pub(super) const VK_SAMPLER_MIPMAP_MODE_LINEAR: u32 = 1;

// VkSamplerAddressMode
pub(super) const VK_SAMPLER_ADDRESS_MODE_REPEAT: u32 = 0;
pub(super) const VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT: u32 = 1;
pub(super) const VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE: u32 = 2;
pub(super) const VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER: u32 = 3;
pub(super) const VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE: u32 = 4;

/// Maximum magnitude of combined sampler + shader LOD bias (`VkPhysicalDeviceLimits::maxSamplerLodBias`).
pub const MAX_SAMPLER_LOD_BIAS: f32 = 16.0;

#[inline(always)]
pub(super) fn clamp_lod_bias(sampler_bias: f32, shader_bias: f32) -> f32 {
    (sampler_bias + shader_bias).clamp(-MAX_SAMPLER_LOD_BIAS, MAX_SAMPLER_LOD_BIAS)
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
        img.mip_strides[0] = 16;

        let mut samp = DescriptorSamplerBinding::default();
        samp.mag_filter = VK_FILTER_LINEAR;
        samp.min_filter = VK_FILTER_LINEAR;
        samp.address_u = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        samp.address_v = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;

        let bad_coords = [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1.0e38, -1.0e38];
        for &u in &bad_coords {
            for &v in &bad_coords {
                for &linear in &[false, true] {
                    unsafe {
                        let _ = sample_rgba8_prepared::<false>(
                            base_ptr, 4, 4, 16, true, true, 2, 2, u, v, linear,
                        );
                        let _ = sample_rgba8_srgb_prepared::<false>(
                            base_ptr, 4, 4, 16, true, true, 2, 2, u, v, linear,
                        );
                        let _ = sample_level_2d(
                            &img, &samp, 0, 0, u, v, i32::MAX, i32::MIN, linear, None, false,
                        );
                    }
                }
            }
        }
    }
}
