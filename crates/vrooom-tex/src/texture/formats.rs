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

//! Texel format pack/unpack accessors (`resolve_texel_{read,write}_fn`), component swizzle,
//! border colors, coordinate wrapping, cubemap geometry helpers, and single-texel RGBA8/sRGB.

use vrooom_vk::{
    f16_to_f32_bits, f32_to_f16_bits, f32_to_f16_rtz_bits, linear_to_srgb_u8, srgb_u8_to_linear,
    SRGB_TO_LINEAR_TABLE,
};

use crate::abi::{
    DescriptorImageBinding, DescriptorSamplerBinding, TexelReadFn, TexelWriteFn,
    IMG_CHROMA_UNCACHED_RO, IMG_LAYOUT_ASTC_LDR, IMG_LAYOUT_BC, IMG_LAYOUT_ETC2_EAC,
    IMG_LAYOUT_LINEAR, IMG_LAYOUT_YCBCR_PACKED422, MAX_MIP_LEVELS, VIEW_TYPE_BUFFER,
};
use crate::shared_cache::{tex_tile_shifts_for_bpp, SharedCachePool};

use super::*;

pub extern "C" fn vrooom_f16_to_f32(h: u32) -> f32 {
    f16_to_f32_bits(h as u16)
}

/// JIT-callable f32 -> f16 (RTE) helper.
pub extern "C" fn vrooom_f32_to_f16(v: f32) -> u32 {
    f32_to_f16_bits(v) as u32
}

/// JIT-callable f32 -> f16 (RTZ) helper.
pub extern "C" fn vrooom_f32_to_f16_rtz(v: f32) -> u32 {
    f32_to_f16_rtz_bits(v) as u32
}

#[inline]
pub(super) fn decode_ufloat_11(v: u32) -> f32 {
    let exp = (v >> 6) & 0x1F;
    let mant = v & 0x3F;
    if exp == 0 {
        (mant as f32) * (1.0 / ((1u32 << 20) as f32))
    } else if exp == 31 {
        if mant == 0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        f32::from_bits(((exp + 112) << 23) | (mant << 17))
    }
}

#[inline]
pub(super) fn decode_ufloat_10(v: u32) -> f32 {
    let exp = (v >> 5) & 0x1F;
    let mant = v & 0x1F;
    if exp == 0 {
        (mant as f32) * (1.0 / ((1u32 << 19) as f32))
    } else if exp == 31 {
        if mant == 0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        f32::from_bits(((exp + 112) << 23) | (mant << 18))
    }
}

#[inline]
pub(super) fn encode_ufloat_n(v: f32, mant_bits: u32) -> u32 {
    if v.is_nan() {
        return (0x1F << mant_bits) | (1 << (mant_bits - 1));
    }
    if v <= 0.0 {
        return 0;
    }
    // Vulkan fp11/fp10: finite values above max finite saturate; +Inf remains +Inf.
    if v.is_finite() {
        let (max_value, max_bits) = if mant_bits == 6 {
            (65_024.0, 0x7BF)
        } else {
            (64_512.0, 0x3DF)
        };
        if v > max_value {
            return max_bits;
        }
    }
    let h = f32_to_f16_bits(v) as u32;
    if (h & 0x8000) != 0 {
        return 0;
    }
    let exp = (h >> 10) & 0x1F;
    let mant = h & 0x3FF;
    (exp << mant_bits) | (mant >> (10 - mant_bits))
}

#[inline]
pub(super) fn encode_e5b9g9r9(r: f32, g: f32, b: f32) -> u32 {
    const MAX_VAL: f32 = 65408.0; // ((2^9 - 1) / 2^9) * 2^(31 - 15)
    let rc = if r.is_nan() || r <= 0.0 {
        0.0
    } else {
        r.min(MAX_VAL)
    };
    let gc = if g.is_nan() || g <= 0.0 {
        0.0
    } else {
        g.min(MAX_VAL)
    };
    let bc = if b.is_nan() || b <= 0.0 {
        0.0
    } else {
        b.min(MAX_VAL)
    };
    let max_c = rc.max(gc).max(bc);
    if max_c == 0.0 {
        return 0;
    }
    let exp_bits = ((max_c.to_bits() >> 23) & 0xFF) as i32;
    let mut exp_s = if exp_bits == 0 {
        0
    } else {
        (exp_bits - 127 + 16).clamp(0, 31)
    };
    let mut denom = f32::from_bits(((exp_s + 103) as u32) << 23);
    if (max_c / denom + 0.5).floor() >= 512.0 && exp_s < 31 {
        exp_s += 1;
        denom = f32::from_bits(((exp_s + 103) as u32) << 23);
    }
    let rm = ((rc / denom + 0.5).floor() as u32).min(511);
    let gm = ((gc / denom + 0.5).floor() as u32).min(511);
    let bm = ((bc / denom + 0.5).floor() as u32).min(511);
    ((exp_s as u32) << 27) | (bm << 18) | (gm << 9) | rm
}

#[inline]
pub(super) fn f32_to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[inline]
fn f32_to_snorm8(v: f32) -> u8 {
    (v.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8
}

#[inline]
fn f32_to_u16(v: f32) -> u16 {
    (v.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16
}

#[inline]
fn f32_to_snorm16(v: f32) -> u16 {
    (v.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16
}

#[inline]
fn snorm8_to_f32(b: u8) -> f32 {
    ((b as i8) as f32 / 127.0).max(-1.0)
}

#[inline]
fn snorm16_to_f32(v: u16) -> f32 {
    ((v as i16) as f32 / 32767.0).max(-1.0)
}

#[inline]
pub(super) fn is_stencil_aspect(fmt: u32, aspect_mask: u32) -> bool {
    fmt == VK_FORMAT_S8_UINT
        || ((aspect_mask & VK_IMAGE_ASPECT_STENCIL_BIT) != 0
            && (aspect_mask & VK_IMAGE_ASPECT_DEPTH_BIT) == 0)
}

#[inline]
pub(super) fn is_integer_image(img: &DescriptorImageBinding) -> bool {
    is_integer_format(img.format) || is_stencil_aspect(img.format, img.aspect_mask as u32)
}

#[inline]
pub(super) fn is_integer_format(fmt: u32) -> bool {
    matches!(
        fmt,
        VK_FORMAT_R8_UINT
            | VK_FORMAT_R8_SINT
            | VK_FORMAT_R8G8_UINT
            | VK_FORMAT_R8G8_SINT
            | VK_FORMAT_R8G8B8A8_UINT
            | VK_FORMAT_R8G8B8A8_SINT
            | VK_FORMAT_A8B8G8R8_UINT_PACK32
            | VK_FORMAT_A8B8G8R8_SINT_PACK32
            | VK_FORMAT_A2R10G10B10_UINT_PACK32
            | VK_FORMAT_A2B10G10R10_UINT_PACK32
            | VK_FORMAT_R16_UINT
            | VK_FORMAT_R16_SINT
            | VK_FORMAT_R16G16_UINT
            | VK_FORMAT_R16G16_SINT
            | VK_FORMAT_R16G16B16A16_UINT
            | VK_FORMAT_R16G16B16A16_SINT
            | VK_FORMAT_R32_UINT
            | VK_FORMAT_R32_SINT
            | VK_FORMAT_R32G32_UINT
            | VK_FORMAT_R32G32_SINT
            | VK_FORMAT_R32G32B32A32_UINT
            | VK_FORMAT_R32G32B32A32_SINT
    )
}

#[inline(always)]
pub(super) fn is_identity_swizzle(s: [u8; 4]) -> bool {
    (s[0] == 0 || s[0] == 3)
        && (s[1] == 0 || s[1] == 4)
        && (s[2] == 0 || s[2] == 5)
        && (s[3] == 0 || s[3] == 6)
}

/// Where one component of a sampled color comes from under a view's `VkComponentSwizzle`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SwizzleSource {
    Zero,
    One,
    Channel(usize),
}

/// Resolve the `VkComponentSwizzle` of `component`. Shared by the scalar, SIMD quad, and
/// JIT samplers so that all of them agree on the component mapping.
#[inline(always)]
pub const fn swizzle_source(swizzle: u8, component: usize) -> SwizzleSource {
    match swizzle {
        1 => SwizzleSource::Zero,
        2 => SwizzleSource::One,
        3..=6 => SwizzleSource::Channel(swizzle as usize - 3), // R, G, B, A
        _ => SwizzleSource::Channel(component),                // IDENTITY
    }
}

/// Apply a view swizzle to a filtered SoA quad (`[R4, G4, B4, A4]`) of a non-integer format.
#[inline(always)]
pub(super) fn apply_swizzle_soa(soa: &[[f32; 4]; 4], swiz: [u8; 4]) -> [[f32; 4]; 4] {
    core::array::from_fn(|i| match swizzle_source(swiz[i], i) {
        SwizzleSource::Zero => [0.0; 4],
        SwizzleSource::One => [1.0; 4],
        SwizzleSource::Channel(c) => soa[c],
    })
}

#[inline]
pub(super) fn apply_swizzle(c: [f32; 4], swiz: [u8; 4], int_fmt: bool) -> [f32; 4] {
    if is_identity_swizzle(swiz) {
        return c;
    }
    let zero = if int_fmt { f32::from_bits(0) } else { 0.0 };
    let one = if int_fmt { f32::from_bits(1) } else { 1.0 };
    let mut out = c;
    for i in 0..4 {
        out[i] = match swizzle_source(swiz[i], i) {
            SwizzleSource::Zero => zero,
            SwizzleSource::One => one,
            SwizzleSource::Channel(ch) => c[ch],
        };
    }
    out
}

#[inline]
const fn format_channel_count(fmt: u32) -> usize {
    match fmt {
        VK_FORMAT_R8_UNORM
        | VK_FORMAT_R8_SNORM
        | VK_FORMAT_R8_UINT
        | VK_FORMAT_R8_SINT
        | VK_FORMAT_R8_SRGB
        | VK_FORMAT_R16_UNORM
        | VK_FORMAT_R10X6_UNORM_PACK16
        | 1000156017 // VK_FORMAT_R12X4_UNORM_PACK16
        | VK_FORMAT_R16_SNORM
        | VK_FORMAT_R16_UINT
        | VK_FORMAT_R16_SINT
        | VK_FORMAT_R16_SFLOAT
        | VK_FORMAT_R32_UINT
        | VK_FORMAT_R32_SINT
        | VK_FORMAT_R32_SFLOAT
        | VK_FORMAT_D16_UNORM
        | VK_FORMAT_X8_D24_UNORM_PACK32
        | VK_FORMAT_D32_SFLOAT
        | VK_FORMAT_S8_UINT
        | VK_FORMAT_D16_UNORM_S8_UINT
        | VK_FORMAT_D24_UNORM_S8_UINT
        | VK_FORMAT_D32_SFLOAT_S8_UINT
        | VK_FORMAT_A8_UNORM
        | 139 // VK_FORMAT_BC4_UNORM_BLOCK
        | 140 // VK_FORMAT_BC4_SNORM_BLOCK
        | 153 // VK_FORMAT_EAC_R11_UNORM_BLOCK
        | 154 // VK_FORMAT_EAC_R11_SNORM_BLOCK
        => 1,
        VK_FORMAT_R8G8_UNORM
        | VK_FORMAT_R8G8_SNORM
        | VK_FORMAT_R8G8_UINT
        | VK_FORMAT_R8G8_SINT
        | VK_FORMAT_R8G8_SRGB
        | VK_FORMAT_R16G16_UNORM
        | VK_FORMAT_R10X6G10X6_UNORM_2PACK16
        | 1000156018 // VK_FORMAT_R12X4G12X4_UNORM_2PACK16
        | VK_FORMAT_R16G16_SNORM
        | VK_FORMAT_R16G16_UINT
        | VK_FORMAT_R16G16_SINT
        | VK_FORMAT_R16G16_SFLOAT
        | VK_FORMAT_R32G32_UINT
        | VK_FORMAT_R32G32_SINT
        | VK_FORMAT_R32G32_SFLOAT
        | 141 // VK_FORMAT_BC5_UNORM_BLOCK
        | 142 // VK_FORMAT_BC5_SNORM_BLOCK
        | 155 // VK_FORMAT_EAC_R11G11_UNORM_BLOCK
        | 156 // VK_FORMAT_EAC_R11G11_SNORM_BLOCK
        => 2,
        VK_FORMAT_R5G6B5_UNORM_PACK16
        | VK_FORMAT_B5G6R5_UNORM_PACK16
        | VK_FORMAT_B10G11R11_UFLOAT_PACK32
        | VK_FORMAT_E5B9G9R9_UFLOAT_PACK32
        | 131 // VK_FORMAT_BC1_RGB_UNORM_BLOCK
        | 132 // VK_FORMAT_BC1_RGB_SRGB_BLOCK
        | 143 // VK_FORMAT_BC6H_UFLOAT_BLOCK
        | 144 // VK_FORMAT_BC6H_SFLOAT_BLOCK
        | 147 // VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK
        | 148 // VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK
        | 1000156000..=1000156006 // Packed and multi-planar 8-bit YCbCr
        | 1000156010..=1000156016 // Packed and multi-planar 10-bit YCbCr (incl. P010)
        | 1000156020..=1000156033 // Packed and multi-planar 12/16-bit YCbCr
        | 1000330000..=1000330003 // 2-plane 444 YCbCr
        => 3,
        _ => 4,
    }
}

/// `robustImageAccess2` out-of-bounds texel: zero in every present component,
/// with missing components substituted as in conversion to RGBA. Alpha is
/// therefore 1 only when the format has no alpha component (R/RG/RGB); an
/// RGBA (or A8) format returns alpha 0. The view swizzle still applies.
#[inline]
pub(super) fn robust_oob_texel(img: &DescriptorImageBinding, is_int: bool) -> [f32; 4] {
    apply_swizzle(
        robust_oob_texel_unswizzled(img, is_int),
        img.swizzle,
        is_int,
    )
}

/// `robust_oob_texel` before the view swizzle, for samplers that map components after filtering.
#[inline]
pub(super) fn robust_oob_texel_unswizzled(img: &DescriptorImageBinding, is_int: bool) -> [f32; 4] {
    let has_alpha = img.format == VK_FORMAT_A8_UNORM || format_channel_count(img.format) == 4;
    let alpha = if has_alpha {
        0.0
    } else if is_int {
        f32::from_bits(1)
    } else {
        1.0
    };
    [0.0, 0.0, 0.0, alpha]
}

#[cold]
#[inline(never)]
pub fn border_color_for_image(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
) -> [f32; 4] {
    const VK_BORDER_COLOR_FLOAT_CUSTOM_EXT: u32 = 1_000_287_003;
    const VK_BORDER_COLOR_INT_CUSTOM_EXT: u32 = 1_000_287_004;
    let is_int = is_integer_image(img);
    let raw = match samp.border_color {
        0 => [0.0, 0.0, 0.0, 0.0],   // FLOAT_TRANSPARENT_BLACK
        1 => [f32::from_bits(0); 4], // INT_TRANSPARENT_BLACK
        2 => [0.0, 0.0, 0.0, 1.0],   // FLOAT_OPAQUE_BLACK
        3 => [
            f32::from_bits(0),
            f32::from_bits(0),
            f32::from_bits(0),
            f32::from_bits(1),
        ], // INT_OPAQUE_BLACK
        4 => [1.0, 1.0, 1.0, 1.0],   // FLOAT_OPAQUE_WHITE
        5 => [f32::from_bits(1); 4], // INT_OPAQUE_WHITE
        VK_BORDER_COLOR_FLOAT_CUSTOM_EXT | VK_BORDER_COLOR_INT_CUSTOM_EXT => [
            f32::from_bits(samp.custom_border[0]),
            f32::from_bits(samp.custom_border[1]),
            f32::from_bits(samp.custom_border[2]),
            f32::from_bits(samp.custom_border[3]),
        ],
        _ => [0.0, 0.0, 0.0, 1.0],
    };
    // Vulkan §16.8.1: expand channels missing from the image format to (0, 0, 0, 1),
    // then apply the image view's component swizzle.
    let zero = if is_int { f32::from_bits(0) } else { 0.0 };
    let one = if is_int { f32::from_bits(1) } else { 1.0 };
    let mut expanded = [zero, zero, zero, one];
    if img.format == VK_FORMAT_A8_UNORM {
        // VK_FORMAT_A8_UNORM has only the Alpha channel; R/G/B are missing and default to 0.
        expanded[3] = raw[3];
    } else {
        let n = format_channel_count(img.format);
        expanded[..n].copy_from_slice(&raw[..n]);
    }
    let swz = if samp.border_swizzle_enable != 0 {
        samp.border_swizzle
    } else {
        img.swizzle
    };
    apply_swizzle(expanded, swz, is_int)
}

#[inline]
pub(super) fn clamp_dref_for_format(format: u32, ref_z: f32) -> f32 {
    // Vulkan §16.7.2: for fixed-point normalized depth formats, Dref is clamped to [0, 1]
    // before performing the depth compare operation.
    match format {
        VK_FORMAT_D16_UNORM
        | VK_FORMAT_X8_D24_UNORM_PACK32
        | VK_FORMAT_D16_UNORM_S8_UINT
        | VK_FORMAT_D24_UNORM_S8_UINT => ref_z.clamp(0.0, 1.0),
        _ => ref_z,
    }
}

#[inline]
pub(super) fn compare_f32(op: u8, reference: f32, texel: f32) -> f32 {
    let pass = match op {
        0 => false,              // NEVER
        1 => reference < texel,  // LESS
        2 => reference == texel, // EQUAL
        3 => reference <= texel, // LESS_OR_EQUAL
        4 => reference > texel,  // GREATER
        5 => reference != texel, // NOT_EQUAL
        6 => reference >= texel, // GREATER_OR_EQUAL
        7 => true,               // ALWAYS
        _ => reference <= texel,
    };
    if pass {
        1.0
    } else {
        0.0
    }
}

#[inline]
pub(super) fn wrap_texel_coord(i: i32, size: i32, mode: u8) -> Option<i32> {
    if size <= 0 {
        return None;
    }
    match mode {
        VK_SAMPLER_ADDRESS_MODE_REPEAT => Some(i.rem_euclid(size)),
        VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT => {
            let s64 = size as i64;
            let period = s64 * 2;
            let r = (i as i64).rem_euclid(period);
            Some((if r < s64 { r } else { period - 1 - r }) as i32)
        }
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE => Some(i.clamp(0, size - 1)),
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER => {
            if i < 0 || i >= size {
                None
            } else {
                Some(i)
            }
        }
        VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE => {
            // Vulkan §16.7: mirror(i) = i if i >= 0 else -(1 + i), then clamp to [0, size - 1].
            let mirrored = if i >= 0 { i } else { -(1 + i) };
            Some(mirrored.clamp(0, size - 1))
        }
        _ => Some(i.clamp(0, size - 1)),
    }
}

#[inline]
pub(super) fn mip_dim(base: u32, mip: u32) -> u32 {
    if mip >= 32 {
        1
    } else {
        (base >> mip).max(1)
    }
}

/// Exact Vulkan Spec Section 16.5.4 Cube Map face selection + normalized `(u, v)`.
#[inline]
pub(super) fn cube_dir_to_face_uv(rx: f32, ry: f32, rz: f32) -> (u32, f32, f32) {
    let ax = rx.abs();
    let ay = ry.abs();
    let az = rz.abs();
    let (face, sc, tc, ma) = if ax >= ay && ax >= az {
        if rx >= 0.0 {
            (0u32, -rz, -ry, ax) // +X
        } else {
            (1u32, rz, -ry, ax) // -X
        }
    } else if ay >= ax && ay >= az {
        if ry >= 0.0 {
            (2u32, rx, rz, ay) // +Y
        } else {
            (3u32, rx, -rz, ay) // -Y
        }
    } else if rz >= 0.0 {
        (4u32, rx, -ry, az) // +Z
    } else {
        (5u32, -rx, -ry, az) // -Z
    };
    let inv_ma = if ma > 1e-20 { 0.5 / ma } else { 0.0 };
    (face, sc * inv_ma + 0.5, tc * inv_ma + 0.5)
}

/// Vulkan §16.5.4 / §16.9.2 seamless cube map edge coordinate remapping.
/// Given a face index (`0..6`: +X, -X, +Y, -Y, +Z, -Z), integer texel coordinates `(x, y)` on
/// that face, and face dimension `size` (`>= 1`), returns:
/// - `Some((remapped_face, remapped_x, remapped_y))` when at most one axis is out of bounds.
/// - `None` when BOTH axes are out of bounds (a cube corner: per spec, the 4th bilinear tap
///   is synthesized as the average of the 3 valid corner-adjacent texels).
#[inline(always)]
pub(super) fn remap_cube_edge_coords(
    face: u32,
    x: i32,
    y: i32,
    size: i32,
) -> Option<(u32, i32, i32)> {
    let u_in = x >= 0 && x < size;
    let v_in = y >= 0 && y < size;
    if u_in && v_in {
        return Some((face, x, y));
    }
    if !u_in && !v_in {
        return None;
    }
    let cx = x.clamp(-1, size);
    let cy = y.clamp(-1, size);
    let s1 = size - 1;
    let (gx, gy, gz) = match face {
        0 => (s1, s1 - cy, s1 - cx), // +X
        1 => (0, s1 - cy, cx),       // -X
        2 => (cx, s1, cy),           // +Y
        3 => (cx, 0, s1 - cy),       // -Y
        4 => (cx, s1 - cy, s1),      // +Z
        _ => (s1 - cx, s1 - cy, 0),  // -Z
    };
    if gx == -1 {
        Some((1, gz, s1 - gy))
    } else if gx == size {
        Some((0, s1 - gz, s1 - gy))
    } else if gy == -1 {
        Some((3, gx, s1 - gz))
    } else if gy == size {
        Some((2, gx, gz))
    } else if gz == -1 {
        Some((5, s1 - gx, s1 - gy))
    } else {
        Some((4, gx, s1 - gy))
    }
}

/// Vulkan §16.7.1 continuous cube-map screen-space UV derivatives (scaled by `face_size`),
/// computed analytically via quotient rule on the 3D direction vector `R = (rx, ry, rz)` and
/// `dR = (drx, dry, drz)` so derivatives never explode across cube face seams.
#[inline(always)]
pub(super) fn cube_uv_derivs_from_3d(
    face: u32,
    rx: f32,
    ry: f32,
    rz: f32,
    drx: f32,
    dry: f32,
    drz: f32,
    face_size: f32,
) -> (f32, f32) {
    let (sc, tc, ma, dsc, dtc, dma) = match face {
        0 => (-rz, -ry, rx, -drz, -dry, drx),   // +X
        1 => (rz, -ry, -rx, drz, -dry, -drx),   // -X
        2 => (rx, rz, ry, drx, drz, dry),       // +Y
        3 => (rx, -rz, -ry, drx, -drz, -dry),   // -Y
        4 => (rx, -ry, rz, drx, -dry, drz),     // +Z
        _ => (-rx, -ry, -rz, -drx, -dry, -drz), // -Z
    };
    let ma_sq = ma * ma;
    if ma_sq <= 1e-30 {
        return (0.0, 0.0);
    }
    let scale = (0.5 * face_size) / ma_sq;
    ((dsc * ma - sc * dma) * scale, (dtc * ma - tc * dma) * scale)
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
pub(super) unsafe fn cube_wave_all_interior(
    cu: *const f32,
    cv: *const f32,
    n_lanes: usize,
    qmask: u16,
    min_dim: i32,
) -> bool {
    if min_dim <= 1 {
        return false;
    }
    let margin = 0.5 / (min_dim as f32) + 1e-5;
    let hi = 1.0 - margin;
    let n_quads = n_lanes >> 2;
    let mut rem = qmask;
    for q in 0..n_quads {
        if (rem & 1) != 0 {
            let b = q * 4;
            for l in 0..4 {
                let u = *cu.add(b + l);
                let v = *cv.add(b + l);
                if !(u >= margin && u <= hi && v >= margin && v <= hi) {
                    return false;
                }
            }
        }
        rem >>= 1;
    }
    true
}

// ============================================================================
// Const-Generic Per-Format Texel Read / Write Accessors (0 format branches)
// ============================================================================

#[inline]
pub(super) fn texel_byte_offset(
    img: &DescriptorImageBinding,
    mip: u32,
    layer: u32,
    x: i32,
    y: i32,
    z: i32,
) -> Option<usize> {
    texel_byte_offset_sample(img, mip, layer, 0, x, y, z)
}

#[inline]
pub(super) fn texel_byte_offset_sample(
    img: &DescriptorImageBinding,
    mip: u32,
    layer: u32,
    sample: u32,
    x: i32,
    y: i32,
    z: i32,
) -> Option<usize> {
    if img.ptr.is_null() {
        return None;
    }
    let off = if img.view_type == VIEW_TYPE_BUFFER {
        if x < 0 || x >= img.width as i32 {
            return None;
        }
        (x as u64).saturating_mul(img.bpp as u64)
    } else {
        let rel_mip = (img.base_mip as u32 + mip).min((MAX_MIP_LEVELS - 1) as u32);
        let mw = mip_dim(img.width, rel_mip) as i32;
        let mh = mip_dim(img.height, rel_mip) as i32;
        let md = if img.view_type == VK_IMAGE_VIEW_TYPE_3D {
            mip_dim(img.depth, rel_mip) as i32
        } else {
            1
        };
        if x < 0 || y < 0 || z < 0 || x >= mw || y >= mh || z >= md {
            return None;
        }
        let stride = img.mip_stride(rel_mip) as u64;
        let slice_off = if img.view_type == VK_IMAGE_VIEW_TYPE_3D {
            (z as u64).saturating_mul(mh as u64).saturating_mul(stride)
        } else {
            let abs_layer = (img.base_layer as u32) + layer;
            let s_idx = if img.samples > 1 {
                sample.min((img.samples as u32) - 1) as u64
            } else {
                0u64
            };
            (abs_layer as u64)
                .saturating_mul(img.layer_stride)
                .saturating_add(s_idx.saturating_mul(img.sample_stride()))
        };
        let pstride = if img.layout_kind == IMG_LAYOUT_LINEAR {
            (img.plane0_pixel_stride as u64).max(img.bpp as u64)
        } else {
            img.bpp as u64
        };
        slice_off
            .saturating_add(img.mip_offset(rel_mip))
            .saturating_add((y as u64).saturating_mul(stride))
            .saturating_add((x as u64).saturating_mul(pstride))
    };

    if off.saturating_add(img.bpp as u64) > img.size {
        return None;
    }
    Some(off as usize)
}

unsafe fn read_texel_fmt<const FMT: u32>(p: *const u8) -> [f32; 4] {
    match FMT {
        VK_FORMAT_R8_UNORM => [(*p) as f32 * (1.0 / 255.0), 0.0, 0.0, 1.0],
        VK_FORMAT_R8_SNORM => [snorm8_to_f32(*p), 0.0, 0.0, 1.0],
        VK_FORMAT_R8_UINT => [f32::from_bits((*p) as u32), 0.0, 0.0, f32::from_bits(1)],
        VK_FORMAT_R8_SINT => [
            f32::from_bits((*p as i8 as i32) as u32),
            0.0,
            0.0,
            f32::from_bits(1),
        ],
        VK_FORMAT_R8_SRGB => [srgb_u8_to_linear(*p), 0.0, 0.0, 1.0],
        VK_FORMAT_R8G8_UNORM => [
            (*p) as f32 * (1.0 / 255.0),
            (*p.add(1)) as f32 * (1.0 / 255.0),
            0.0,
            1.0,
        ],
        VK_FORMAT_R8G8_SNORM => [snorm8_to_f32(*p), snorm8_to_f32(*p.add(1)), 0.0, 1.0],
        VK_FORMAT_R8G8_UINT => [
            f32::from_bits((*p) as u32),
            f32::from_bits((*p.add(1)) as u32),
            0.0,
            f32::from_bits(1),
        ],
        VK_FORMAT_R8G8_SINT => [
            f32::from_bits((*p as i8 as i32) as u32),
            f32::from_bits((*p.add(1) as i8 as i32) as u32),
            0.0,
            f32::from_bits(1),
        ],
        VK_FORMAT_R8G8_SRGB => [
            srgb_u8_to_linear(*p),
            srgb_u8_to_linear(*p.add(1)),
            0.0,
            1.0,
        ],
        VK_FORMAT_R8G8B8A8_UNORM => [
            (*p) as f32 * (1.0 / 255.0),
            (*p.add(1)) as f32 * (1.0 / 255.0),
            (*p.add(2)) as f32 * (1.0 / 255.0),
            (*p.add(3)) as f32 * (1.0 / 255.0),
        ],
        VK_FORMAT_R8G8B8A8_SNORM => [
            snorm8_to_f32(*p),
            snorm8_to_f32(*p.add(1)),
            snorm8_to_f32(*p.add(2)),
            snorm8_to_f32(*p.add(3)),
        ],
        VK_FORMAT_R8G8B8A8_SRGB => [
            srgb_u8_to_linear(*p),
            srgb_u8_to_linear(*p.add(1)),
            srgb_u8_to_linear(*p.add(2)),
            (*p.add(3)) as f32 * (1.0 / 255.0),
        ],
        VK_FORMAT_B8G8R8A8_UNORM => [
            (*p.add(2)) as f32 * (1.0 / 255.0),
            (*p.add(1)) as f32 * (1.0 / 255.0),
            (*p) as f32 * (1.0 / 255.0),
            (*p.add(3)) as f32 * (1.0 / 255.0),
        ],
        VK_FORMAT_B8G8R8A8_SNORM => [
            snorm8_to_f32(*p.add(2)),
            snorm8_to_f32(*p.add(1)),
            snorm8_to_f32(*p),
            snorm8_to_f32(*p.add(3)),
        ],
        VK_FORMAT_R4G4B4A4_UNORM_PACK16 => {
            let v = core::ptr::read_unaligned(p as *const u16) as u32;
            [
                ((v >> 12) & 0xF) as f32 * (1.0 / 15.0),
                ((v >> 8) & 0xF) as f32 * (1.0 / 15.0),
                ((v >> 4) & 0xF) as f32 * (1.0 / 15.0),
                (v & 0xF) as f32 * (1.0 / 15.0),
            ]
        }
        VK_FORMAT_B4G4R4A4_UNORM_PACK16 => {
            let v = core::ptr::read_unaligned(p as *const u16) as u32;
            [
                ((v >> 4) & 0xF) as f32 * (1.0 / 15.0),
                ((v >> 8) & 0xF) as f32 * (1.0 / 15.0),
                ((v >> 12) & 0xF) as f32 * (1.0 / 15.0),
                (v & 0xF) as f32 * (1.0 / 15.0),
            ]
        }
        VK_FORMAT_A4R4G4B4_UNORM_PACK16 => {
            let v = core::ptr::read_unaligned(p as *const u16) as u32;
            [
                ((v >> 8) & 0xF) as f32 * (1.0 / 15.0),
                ((v >> 4) & 0xF) as f32 * (1.0 / 15.0),
                (v & 0xF) as f32 * (1.0 / 15.0),
                ((v >> 12) & 0xF) as f32 * (1.0 / 15.0),
            ]
        }
        VK_FORMAT_A4B4G4R4_UNORM_PACK16 => {
            let v = core::ptr::read_unaligned(p as *const u16) as u32;
            [
                (v & 0xF) as f32 * (1.0 / 15.0),
                ((v >> 4) & 0xF) as f32 * (1.0 / 15.0),
                ((v >> 8) & 0xF) as f32 * (1.0 / 15.0),
                ((v >> 12) & 0xF) as f32 * (1.0 / 15.0),
            ]
        }
        VK_FORMAT_R5G6B5_UNORM_PACK16 => {
            let v = core::ptr::read_unaligned(p as *const u16) as u32;
            [
                ((v >> 11) & 0x1F) as f32 * (1.0 / 31.0),
                ((v >> 5) & 0x3F) as f32 * (1.0 / 63.0),
                (v & 0x1F) as f32 * (1.0 / 31.0),
                1.0,
            ]
        }
        VK_FORMAT_B5G6R5_UNORM_PACK16 => {
            let v = core::ptr::read_unaligned(p as *const u16) as u32;
            [
                (v & 0x1F) as f32 * (1.0 / 31.0),
                ((v >> 5) & 0x3F) as f32 * (1.0 / 63.0),
                ((v >> 11) & 0x1F) as f32 * (1.0 / 31.0),
                1.0,
            ]
        }
        VK_FORMAT_R5G5B5A1_UNORM_PACK16 => {
            let v = core::ptr::read_unaligned(p as *const u16) as u32;
            [
                ((v >> 11) & 0x1F) as f32 * (1.0 / 31.0),
                ((v >> 6) & 0x1F) as f32 * (1.0 / 31.0),
                ((v >> 1) & 0x1F) as f32 * (1.0 / 31.0),
                (v & 1) as f32,
            ]
        }
        VK_FORMAT_B5G5R5A1_UNORM_PACK16 => {
            let v = core::ptr::read_unaligned(p as *const u16) as u32;
            [
                ((v >> 1) & 0x1F) as f32 * (1.0 / 31.0),
                ((v >> 6) & 0x1F) as f32 * (1.0 / 31.0),
                ((v >> 11) & 0x1F) as f32 * (1.0 / 31.0),
                (v & 1) as f32,
            ]
        }
        VK_FORMAT_A1R5G5B5_UNORM_PACK16 => {
            let v = core::ptr::read_unaligned(p as *const u16) as u32;
            [
                ((v >> 10) & 0x1F) as f32 * (1.0 / 31.0),
                ((v >> 5) & 0x1F) as f32 * (1.0 / 31.0),
                (v & 0x1F) as f32 * (1.0 / 31.0),
                ((v >> 15) & 1) as f32,
            ]
        }
        VK_FORMAT_A1B5G5R5_UNORM_PACK16 => {
            let v = core::ptr::read_unaligned(p as *const u16) as u32;
            [
                (v & 0x1F) as f32 * (1.0 / 31.0),
                ((v >> 5) & 0x1F) as f32 * (1.0 / 31.0),
                ((v >> 10) & 0x1F) as f32 * (1.0 / 31.0),
                ((v >> 15) & 1) as f32,
            ]
        }
        VK_FORMAT_A8_UNORM => [0.0, 0.0, 0.0, (*p as f32) * (1.0 / 255.0)],
        VK_FORMAT_A2R10G10B10_UINT_PACK32 => {
            let v = core::ptr::read_unaligned(p as *const u32);
            [
                f32::from_bits((v >> 20) & 0x3FF),
                f32::from_bits((v >> 10) & 0x3FF),
                f32::from_bits(v & 0x3FF),
                f32::from_bits((v >> 30) & 0x3),
            ]
        }
        VK_FORMAT_A2B10G10R10_UINT_PACK32 => {
            let v = core::ptr::read_unaligned(p as *const u32);
            [
                f32::from_bits(v & 0x3FF),
                f32::from_bits((v >> 10) & 0x3FF),
                f32::from_bits((v >> 20) & 0x3FF),
                f32::from_bits((v >> 30) & 0x3),
            ]
        }
        VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 => {
            let v = core::ptr::read_unaligned(p as *const u32);
            let exp = ((v >> 27) & 0x1F) as i32 - 24;
            let scale = f32::from_bits(((exp + 127).clamp(1, 254) as u32) << 23);
            [
                (v & 0x1FF) as f32 * scale,
                ((v >> 9) & 0x1FF) as f32 * scale,
                ((v >> 18) & 0x1FF) as f32 * scale,
                1.0,
            ]
        }
        VK_FORMAT_B8G8R8A8_SRGB => [
            srgb_u8_to_linear(*p.add(2)),
            srgb_u8_to_linear(*p.add(1)),
            srgb_u8_to_linear(*p),
            (*p.add(3)) as f32 * (1.0 / 255.0),
        ],
        VK_FORMAT_R8G8B8A8_UINT => [
            f32::from_bits((*p) as u32),
            f32::from_bits((*p.add(1)) as u32),
            f32::from_bits((*p.add(2)) as u32),
            f32::from_bits((*p.add(3)) as u32),
        ],
        VK_FORMAT_R8G8B8A8_SINT => [
            f32::from_bits((*p as i8 as i32) as u32),
            f32::from_bits((*p.add(1) as i8 as i32) as u32),
            f32::from_bits((*p.add(2) as i8 as i32) as u32),
            f32::from_bits((*p.add(3) as i8 as i32) as u32),
        ],
        VK_FORMAT_A2B10G10R10_UNORM_PACK32 => {
            let v = core::ptr::read_unaligned(p as *const u32);
            [
                (v & 0x3FF) as f32 * (1.0 / 1023.0),
                ((v >> 10) & 0x3FF) as f32 * (1.0 / 1023.0),
                ((v >> 20) & 0x3FF) as f32 * (1.0 / 1023.0),
                ((v >> 30) & 0x3) as f32 * (1.0 / 3.0),
            ]
        }
        VK_FORMAT_A2R10G10B10_UNORM_PACK32 => {
            let v = core::ptr::read_unaligned(p as *const u32);
            [
                ((v >> 20) & 0x3FF) as f32 * (1.0 / 1023.0),
                ((v >> 10) & 0x3FF) as f32 * (1.0 / 1023.0),
                (v & 0x3FF) as f32 * (1.0 / 1023.0),
                ((v >> 30) & 0x3) as f32 * (1.0 / 3.0),
            ]
        }
        VK_FORMAT_B10G11R11_UFLOAT_PACK32 => {
            let v = core::ptr::read_unaligned(p as *const u32);
            [
                decode_ufloat_11(v & 0x7FF),
                decode_ufloat_11((v >> 11) & 0x7FF),
                decode_ufloat_10((v >> 22) & 0x3FF),
                1.0,
            ]
        }
        VK_FORMAT_R16_UNORM => [
            core::ptr::read_unaligned(p as *const u16) as f32 * (1.0 / 65535.0),
            0.0,
            0.0,
            1.0,
        ],
        VK_FORMAT_R16_SNORM => [
            snorm16_to_f32(core::ptr::read_unaligned(p as *const u16)),
            0.0,
            0.0,
            1.0,
        ],
        VK_FORMAT_R16_UINT => [
            f32::from_bits(core::ptr::read_unaligned(p as *const u16) as u32),
            0.0,
            0.0,
            f32::from_bits(1),
        ],
        VK_FORMAT_R16_SINT => [
            f32::from_bits((core::ptr::read_unaligned(p as *const i16) as i32) as u32),
            0.0,
            0.0,
            f32::from_bits(1),
        ],
        VK_FORMAT_R16_SFLOAT => [
            f16_to_f32_bits(core::ptr::read_unaligned(p as *const u16)),
            0.0,
            0.0,
            1.0,
        ],
        VK_FORMAT_R16G16_UNORM => {
            let q = p as *const u16;
            [
                core::ptr::read_unaligned(q) as f32 * (1.0 / 65535.0),
                core::ptr::read_unaligned(q.add(1)) as f32 * (1.0 / 65535.0),
                0.0,
                1.0,
            ]
        }
        VK_FORMAT_R10X6_UNORM_PACK16 => {
            let v = core::ptr::read_unaligned(p as *const u16) >> 6;
            [v as f32 * (1.0 / 1023.0), 0.0, 0.0, 1.0]
        }
        VK_FORMAT_R10X6G10X6_UNORM_2PACK16 => {
            let q = p as *const u16;
            let r = core::ptr::read_unaligned(q) >> 6;
            let g = core::ptr::read_unaligned(q.add(1)) >> 6;
            [
                r as f32 * (1.0 / 1023.0),
                g as f32 * (1.0 / 1023.0),
                0.0,
                1.0,
            ]
        }
        VK_FORMAT_R16G16_SNORM => {
            let q = p as *const u16;
            [
                snorm16_to_f32(core::ptr::read_unaligned(q)),
                snorm16_to_f32(core::ptr::read_unaligned(q.add(1))),
                0.0,
                1.0,
            ]
        }
        VK_FORMAT_R16G16_UINT => {
            let q = p as *const u16;
            [
                f32::from_bits(core::ptr::read_unaligned(q) as u32),
                f32::from_bits(core::ptr::read_unaligned(q.add(1)) as u32),
                0.0,
                f32::from_bits(1),
            ]
        }
        VK_FORMAT_R16G16_SINT => {
            let q = p as *const i16;
            [
                f32::from_bits((core::ptr::read_unaligned(q) as i32) as u32),
                f32::from_bits((core::ptr::read_unaligned(q.add(1)) as i32) as u32),
                0.0,
                f32::from_bits(1),
            ]
        }
        VK_FORMAT_R16G16_SFLOAT => {
            let q = p as *const u16;
            [
                f16_to_f32_bits(core::ptr::read_unaligned(q)),
                f16_to_f32_bits(core::ptr::read_unaligned(q.add(1))),
                0.0,
                1.0,
            ]
        }
        VK_FORMAT_R16G16B16A16_UNORM => {
            let q = p as *const u16;
            [
                core::ptr::read_unaligned(q) as f32 * (1.0 / 65535.0),
                core::ptr::read_unaligned(q.add(1)) as f32 * (1.0 / 65535.0),
                core::ptr::read_unaligned(q.add(2)) as f32 * (1.0 / 65535.0),
                core::ptr::read_unaligned(q.add(3)) as f32 * (1.0 / 65535.0),
            ]
        }
        VK_FORMAT_R16G16B16A16_SNORM => {
            let q = p as *const u16;
            [
                snorm16_to_f32(core::ptr::read_unaligned(q)),
                snorm16_to_f32(core::ptr::read_unaligned(q.add(1))),
                snorm16_to_f32(core::ptr::read_unaligned(q.add(2))),
                snorm16_to_f32(core::ptr::read_unaligned(q.add(3))),
            ]
        }
        VK_FORMAT_R16G16B16A16_UINT => {
            let q = p as *const u16;
            [
                f32::from_bits(core::ptr::read_unaligned(q) as u32),
                f32::from_bits(core::ptr::read_unaligned(q.add(1)) as u32),
                f32::from_bits(core::ptr::read_unaligned(q.add(2)) as u32),
                f32::from_bits(core::ptr::read_unaligned(q.add(3)) as u32),
            ]
        }
        VK_FORMAT_R16G16B16A16_SINT => {
            let q = p as *const i16;
            [
                f32::from_bits((core::ptr::read_unaligned(q) as i32) as u32),
                f32::from_bits((core::ptr::read_unaligned(q.add(1)) as i32) as u32),
                f32::from_bits((core::ptr::read_unaligned(q.add(2)) as i32) as u32),
                f32::from_bits((core::ptr::read_unaligned(q.add(3)) as i32) as u32),
            ]
        }
        VK_FORMAT_R16G16B16A16_SFLOAT => {
            let q = p as *const u16;
            [
                f16_to_f32_bits(core::ptr::read_unaligned(q)),
                f16_to_f32_bits(core::ptr::read_unaligned(q.add(1))),
                f16_to_f32_bits(core::ptr::read_unaligned(q.add(2))),
                f16_to_f32_bits(core::ptr::read_unaligned(q.add(3))),
            ]
        }
        VK_FORMAT_R32_SFLOAT => [core::ptr::read_unaligned(p as *const f32), 0.0, 0.0, 1.0],
        VK_FORMAT_R32_UINT => {
            let v = core::ptr::read_unaligned(p as *const u32);
            [f32::from_bits(v), 0.0, 0.0, f32::from_bits(1)]
        }
        VK_FORMAT_R32G32_SFLOAT => {
            let f = p as *const f32;
            [
                core::ptr::read_unaligned(f),
                core::ptr::read_unaligned(f.add(1)),
                0.0,
                1.0,
            ]
        }
        VK_FORMAT_R32G32_UINT => {
            let u = p as *const u32;
            [
                f32::from_bits(core::ptr::read_unaligned(u)),
                f32::from_bits(core::ptr::read_unaligned(u.add(1))),
                0.0,
                f32::from_bits(1),
            ]
        }
        VK_FORMAT_R32G32B32A32_SFLOAT => {
            let f = p as *const f32;
            [
                core::ptr::read_unaligned(f),
                core::ptr::read_unaligned(f.add(1)),
                core::ptr::read_unaligned(f.add(2)),
                core::ptr::read_unaligned(f.add(3)),
            ]
        }
        VK_FORMAT_R32G32B32A32_UINT => {
            let u = p as *const u32;
            [
                f32::from_bits(core::ptr::read_unaligned(u)),
                f32::from_bits(core::ptr::read_unaligned(u.add(1))),
                f32::from_bits(core::ptr::read_unaligned(u.add(2))),
                f32::from_bits(core::ptr::read_unaligned(u.add(3))),
            ]
        }
        VK_FORMAT_D32_SFLOAT => [core::ptr::read_unaligned(p as *const f32), 0.0, 0.0, 1.0],
        VK_FORMAT_D24_UNORM_S8_UINT => {
            let v = core::ptr::read_unaligned(p as *const u32) & 0x00FF_FFFF;
            [((v as f64) / 16_777_215.0) as f32, 0.0, 0.0, 1.0]
        }
        VK_FORMAT_D16_UNORM => {
            let v = core::ptr::read_unaligned(p as *const u16);
            [(v as f32) * (1.0 / 65_535.0), 0.0, 0.0, 1.0]
        }
        _ => [0.0, 0.0, 0.0, 1.0],
    }
}

unsafe fn read_texel_unsupported(_p: *const u8) -> [f32; 4] {
    [0.0, 0.0, 0.0, 1.0]
}

unsafe fn write_texel_unsupported(_p: *mut u8, _rgba: [f32; 4]) {}

unsafe fn read_texel_stencil_s8(p: *const u8) -> [f32; 4] {
    [f32::from_bits((*p) as u32), 0.0, 0.0, f32::from_bits(1)]
}

pub(super) unsafe fn read_texel_stencil_d16s8(p: *const u8) -> [f32; 4] {
    // Read single stencil byte at offset +2 (avoid 4-byte read past 3-byte texel boundary).
    let s = (*p.add(2)) as u32;
    [f32::from_bits(s), 0.0, 0.0, f32::from_bits(1)]
}

unsafe fn read_texel_stencil_d24s8(p: *const u8) -> [f32; 4] {
    let s = core::ptr::read_unaligned(p as *const u32) >> 24;
    [f32::from_bits(s), 0.0, 0.0, f32::from_bits(1)]
}

unsafe fn read_texel_stencil_d32s8(p: *const u8) -> [f32; 4] {
    [
        f32::from_bits((*p.add(4)) as u32),
        0.0,
        0.0,
        f32::from_bits(1),
    ]
}

/// Resolve the monomorphized const-generic texel decode function for `(fmt, aspect_mask)`.
pub fn resolve_texel_read_fn_with_aspect(fmt: u32, aspect_mask: u32) -> TexelReadFn {
    if is_stencil_aspect(fmt, aspect_mask) {
        return match fmt {
            VK_FORMAT_S8_UINT => read_texel_stencil_s8,
            VK_FORMAT_D16_UNORM_S8_UINT => read_texel_stencil_d16s8,
            VK_FORMAT_D24_UNORM_S8_UINT => read_texel_stencil_d24s8,
            VK_FORMAT_D32_SFLOAT_S8_UINT => read_texel_stencil_d32s8,
            _ => read_texel_stencil_s8,
        };
    }
    resolve_texel_read_fn(fmt)
}

/// Resolve the monomorphized const-generic texel decode function for `fmt`.
pub fn resolve_texel_read_fn(fmt: u32) -> TexelReadFn {
    match fmt {
        VK_FORMAT_R8_UNORM => read_texel_fmt::<VK_FORMAT_R8_UNORM>,
        VK_FORMAT_R8_SNORM => read_texel_fmt::<VK_FORMAT_R8_SNORM>,
        VK_FORMAT_R8_UINT => read_texel_fmt::<VK_FORMAT_R8_UINT>,
        VK_FORMAT_R8_SINT => read_texel_fmt::<VK_FORMAT_R8_SINT>,
        VK_FORMAT_R8_SRGB => read_texel_fmt::<VK_FORMAT_R8_SRGB>,
        VK_FORMAT_R8G8_UNORM => read_texel_fmt::<VK_FORMAT_R8G8_UNORM>,
        VK_FORMAT_R8G8_SNORM => read_texel_fmt::<VK_FORMAT_R8G8_SNORM>,
        VK_FORMAT_R8G8_UINT => read_texel_fmt::<VK_FORMAT_R8G8_UINT>,
        VK_FORMAT_R8G8_SINT => read_texel_fmt::<VK_FORMAT_R8G8_SINT>,
        VK_FORMAT_R8G8_SRGB => read_texel_fmt::<VK_FORMAT_R8G8_SRGB>,
        VK_FORMAT_R8G8B8A8_UNORM | VK_FORMAT_A8B8G8R8_UNORM_PACK32 => {
            read_texel_fmt::<VK_FORMAT_R8G8B8A8_UNORM>
        }
        VK_FORMAT_R8G8B8A8_SNORM | VK_FORMAT_A8B8G8R8_SNORM_PACK32 => {
            read_texel_fmt::<VK_FORMAT_R8G8B8A8_SNORM>
        }
        VK_FORMAT_R8G8B8A8_SRGB | VK_FORMAT_A8B8G8R8_SRGB_PACK32 => {
            read_texel_fmt::<VK_FORMAT_R8G8B8A8_SRGB>
        }
        VK_FORMAT_B8G8R8A8_UNORM => read_texel_fmt::<VK_FORMAT_B8G8R8A8_UNORM>,
        VK_FORMAT_B8G8R8A8_SNORM => read_texel_fmt::<VK_FORMAT_B8G8R8A8_SNORM>,
        VK_FORMAT_B8G8R8A8_SRGB => read_texel_fmt::<VK_FORMAT_B8G8R8A8_SRGB>,
        VK_FORMAT_R8G8B8A8_UINT | VK_FORMAT_A8B8G8R8_UINT_PACK32 => {
            read_texel_fmt::<VK_FORMAT_R8G8B8A8_UINT>
        }
        VK_FORMAT_R8G8B8A8_SINT | VK_FORMAT_A8B8G8R8_SINT_PACK32 => {
            read_texel_fmt::<VK_FORMAT_R8G8B8A8_SINT>
        }
        VK_FORMAT_R4G4B4A4_UNORM_PACK16 => read_texel_fmt::<VK_FORMAT_R4G4B4A4_UNORM_PACK16>,
        VK_FORMAT_B4G4R4A4_UNORM_PACK16 => read_texel_fmt::<VK_FORMAT_B4G4R4A4_UNORM_PACK16>,
        VK_FORMAT_A4R4G4B4_UNORM_PACK16 => read_texel_fmt::<VK_FORMAT_A4R4G4B4_UNORM_PACK16>,
        VK_FORMAT_A4B4G4R4_UNORM_PACK16 => read_texel_fmt::<VK_FORMAT_A4B4G4R4_UNORM_PACK16>,
        VK_FORMAT_R5G6B5_UNORM_PACK16 => read_texel_fmt::<VK_FORMAT_R5G6B5_UNORM_PACK16>,
        VK_FORMAT_B5G6R5_UNORM_PACK16 => read_texel_fmt::<VK_FORMAT_B5G6R5_UNORM_PACK16>,
        VK_FORMAT_R5G5B5A1_UNORM_PACK16 => read_texel_fmt::<VK_FORMAT_R5G5B5A1_UNORM_PACK16>,
        VK_FORMAT_B5G5R5A1_UNORM_PACK16 => read_texel_fmt::<VK_FORMAT_B5G5R5A1_UNORM_PACK16>,
        VK_FORMAT_A1R5G5B5_UNORM_PACK16 => read_texel_fmt::<VK_FORMAT_A1R5G5B5_UNORM_PACK16>,
        VK_FORMAT_A1B5G5R5_UNORM_PACK16 => read_texel_fmt::<VK_FORMAT_A1B5G5R5_UNORM_PACK16>,
        VK_FORMAT_A8_UNORM => read_texel_fmt::<VK_FORMAT_A8_UNORM>,
        VK_FORMAT_A2B10G10R10_UNORM_PACK32 => read_texel_fmt::<VK_FORMAT_A2B10G10R10_UNORM_PACK32>,
        VK_FORMAT_A2B10G10R10_UINT_PACK32 => read_texel_fmt::<VK_FORMAT_A2B10G10R10_UINT_PACK32>,
        VK_FORMAT_A2R10G10B10_UNORM_PACK32 => read_texel_fmt::<VK_FORMAT_A2R10G10B10_UNORM_PACK32>,
        VK_FORMAT_A2R10G10B10_UINT_PACK32 => read_texel_fmt::<VK_FORMAT_A2R10G10B10_UINT_PACK32>,
        VK_FORMAT_B10G11R11_UFLOAT_PACK32 => read_texel_fmt::<VK_FORMAT_B10G11R11_UFLOAT_PACK32>,
        VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 => read_texel_fmt::<VK_FORMAT_E5B9G9R9_UFLOAT_PACK32>,
        VK_FORMAT_R16_UNORM => read_texel_fmt::<VK_FORMAT_R16_UNORM>,
        VK_FORMAT_R10X6_UNORM_PACK16 => read_texel_fmt::<VK_FORMAT_R10X6_UNORM_PACK16>,
        VK_FORMAT_R10X6G10X6_UNORM_2PACK16 => read_texel_fmt::<VK_FORMAT_R10X6G10X6_UNORM_2PACK16>,
        VK_FORMAT_R16_SNORM => read_texel_fmt::<VK_FORMAT_R16_SNORM>,
        VK_FORMAT_R16_UINT => read_texel_fmt::<VK_FORMAT_R16_UINT>,
        VK_FORMAT_R16_SINT => read_texel_fmt::<VK_FORMAT_R16_SINT>,
        VK_FORMAT_R16_SFLOAT => read_texel_fmt::<VK_FORMAT_R16_SFLOAT>,
        VK_FORMAT_R16G16_UNORM => read_texel_fmt::<VK_FORMAT_R16G16_UNORM>,
        VK_FORMAT_R16G16_SNORM => read_texel_fmt::<VK_FORMAT_R16G16_SNORM>,
        VK_FORMAT_R16G16_UINT => read_texel_fmt::<VK_FORMAT_R16G16_UINT>,
        VK_FORMAT_R16G16_SINT => read_texel_fmt::<VK_FORMAT_R16G16_SINT>,
        VK_FORMAT_R16G16_SFLOAT => read_texel_fmt::<VK_FORMAT_R16G16_SFLOAT>,
        VK_FORMAT_R16G16B16A16_UNORM => read_texel_fmt::<VK_FORMAT_R16G16B16A16_UNORM>,
        VK_FORMAT_R16G16B16A16_SNORM => read_texel_fmt::<VK_FORMAT_R16G16B16A16_SNORM>,
        VK_FORMAT_R16G16B16A16_UINT => read_texel_fmt::<VK_FORMAT_R16G16B16A16_UINT>,
        VK_FORMAT_R16G16B16A16_SINT => read_texel_fmt::<VK_FORMAT_R16G16B16A16_SINT>,
        VK_FORMAT_R16G16B16A16_SFLOAT => read_texel_fmt::<VK_FORMAT_R16G16B16A16_SFLOAT>,
        VK_FORMAT_R32_SFLOAT => read_texel_fmt::<VK_FORMAT_R32_SFLOAT>,
        VK_FORMAT_R32_UINT | VK_FORMAT_R32_SINT => read_texel_fmt::<VK_FORMAT_R32_UINT>,
        VK_FORMAT_R32G32_SFLOAT => read_texel_fmt::<VK_FORMAT_R32G32_SFLOAT>,
        VK_FORMAT_R32G32_UINT | VK_FORMAT_R32G32_SINT => read_texel_fmt::<VK_FORMAT_R32G32_UINT>,
        VK_FORMAT_R32G32B32A32_SFLOAT => read_texel_fmt::<VK_FORMAT_R32G32B32A32_SFLOAT>,
        VK_FORMAT_R32G32B32A32_UINT | VK_FORMAT_R32G32B32A32_SINT => {
            read_texel_fmt::<VK_FORMAT_R32G32B32A32_UINT>
        }
        VK_FORMAT_D32_SFLOAT | VK_FORMAT_D32_SFLOAT_S8_UINT => {
            read_texel_fmt::<VK_FORMAT_D32_SFLOAT>
        }
        VK_FORMAT_D24_UNORM_S8_UINT | VK_FORMAT_X8_D24_UNORM_PACK32 => {
            read_texel_fmt::<VK_FORMAT_D24_UNORM_S8_UINT>
        }
        VK_FORMAT_D16_UNORM | VK_FORMAT_D16_UNORM_S8_UINT => read_texel_fmt::<VK_FORMAT_D16_UNORM>,
        VK_FORMAT_S8_UINT => read_texel_stencil_s8,
        _ => read_texel_unsupported,
    }
}

unsafe fn write_texel_fmt<const FMT: u32>(p: *mut u8, rgba: [f32; 4]) {
    match FMT {
        VK_FORMAT_R8_UNORM => *p = f32_to_u8(rgba[0]),
        VK_FORMAT_R8_SNORM => *p = f32_to_snorm8(rgba[0]),
        VK_FORMAT_R8_UINT => *p = rgba[0].to_bits() as u8,
        VK_FORMAT_R8_SRGB => *p = linear_to_srgb_u8(rgba[0]),
        VK_FORMAT_R8G8_UNORM => {
            *p = f32_to_u8(rgba[0]);
            *p.add(1) = f32_to_u8(rgba[1]);
        }
        VK_FORMAT_R8G8_SNORM => {
            *p = f32_to_snorm8(rgba[0]);
            *p.add(1) = f32_to_snorm8(rgba[1]);
        }
        VK_FORMAT_R8G8_UINT => {
            *p = rgba[0].to_bits() as u8;
            *p.add(1) = rgba[1].to_bits() as u8;
        }
        VK_FORMAT_R8G8_SRGB => {
            *p = linear_to_srgb_u8(rgba[0]);
            *p.add(1) = linear_to_srgb_u8(rgba[1]);
        }
        VK_FORMAT_R8G8B8A8_UNORM => {
            *p = f32_to_u8(rgba[0]);
            *p.add(1) = f32_to_u8(rgba[1]);
            *p.add(2) = f32_to_u8(rgba[2]);
            *p.add(3) = f32_to_u8(rgba[3]);
        }
        VK_FORMAT_R8G8B8A8_SNORM => {
            *p = f32_to_snorm8(rgba[0]);
            *p.add(1) = f32_to_snorm8(rgba[1]);
            *p.add(2) = f32_to_snorm8(rgba[2]);
            *p.add(3) = f32_to_snorm8(rgba[3]);
        }
        VK_FORMAT_R8G8B8A8_SRGB => {
            *p = linear_to_srgb_u8(rgba[0]);
            *p.add(1) = linear_to_srgb_u8(rgba[1]);
            *p.add(2) = linear_to_srgb_u8(rgba[2]);
            *p.add(3) = f32_to_u8(rgba[3]);
        }
        VK_FORMAT_B8G8R8A8_UNORM => {
            *p = f32_to_u8(rgba[2]);
            *p.add(1) = f32_to_u8(rgba[1]);
            *p.add(2) = f32_to_u8(rgba[0]);
            *p.add(3) = f32_to_u8(rgba[3]);
        }
        VK_FORMAT_B8G8R8A8_SNORM => {
            *p = f32_to_snorm8(rgba[2]);
            *p.add(1) = f32_to_snorm8(rgba[1]);
            *p.add(2) = f32_to_snorm8(rgba[0]);
            *p.add(3) = f32_to_snorm8(rgba[3]);
        }
        VK_FORMAT_R4G4B4A4_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let g = (rgba[1].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let b = (rgba[2].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let a = (rgba[3].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            core::ptr::write_unaligned(p as *mut u16, (r << 12) | (g << 8) | (b << 4) | a);
        }
        VK_FORMAT_B4G4R4A4_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let g = (rgba[1].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let b = (rgba[2].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let a = (rgba[3].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            core::ptr::write_unaligned(p as *mut u16, (b << 12) | (g << 8) | (r << 4) | a);
        }
        VK_FORMAT_A4R4G4B4_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let g = (rgba[1].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let b = (rgba[2].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let a = (rgba[3].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            core::ptr::write_unaligned(p as *mut u16, (a << 12) | (r << 8) | (g << 4) | b);
        }
        VK_FORMAT_A4B4G4R4_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let g = (rgba[1].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let b = (rgba[2].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let a = (rgba[3].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            core::ptr::write_unaligned(p as *mut u16, (a << 12) | (b << 8) | (g << 4) | r);
        }
        VK_FORMAT_R5G6B5_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let g = (rgba[1].clamp(0.0, 1.0) * 63.0 + 0.5) as u16 & 0x3F;
            let b = (rgba[2].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            core::ptr::write_unaligned(p as *mut u16, (r << 11) | (g << 5) | b);
        }
        VK_FORMAT_B5G6R5_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let g = (rgba[1].clamp(0.0, 1.0) * 63.0 + 0.5) as u16 & 0x3F;
            let b = (rgba[2].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            core::ptr::write_unaligned(p as *mut u16, (b << 11) | (g << 5) | r);
        }
        VK_FORMAT_R5G5B5A1_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let g = (rgba[1].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let b = (rgba[2].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let a = (rgba[3].clamp(0.0, 1.0) + 0.5) as u16 & 0x1;
            core::ptr::write_unaligned(p as *mut u16, (r << 11) | (g << 6) | (b << 1) | a);
        }
        VK_FORMAT_B5G5R5A1_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let g = (rgba[1].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let b = (rgba[2].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let a = (rgba[3].clamp(0.0, 1.0) + 0.5) as u16 & 0x1;
            core::ptr::write_unaligned(p as *mut u16, (b << 11) | (g << 6) | (r << 1) | a);
        }
        VK_FORMAT_A1R5G5B5_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let g = (rgba[1].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let b = (rgba[2].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let a = (rgba[3].clamp(0.0, 1.0) + 0.5) as u16 & 0x1;
            core::ptr::write_unaligned(p as *mut u16, (a << 15) | (r << 10) | (g << 5) | b);
        }
        VK_FORMAT_A1B5G5R5_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let g = (rgba[1].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let b = (rgba[2].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let a = (rgba[3].clamp(0.0, 1.0) + 0.5) as u16 & 0x1;
            core::ptr::write_unaligned(p as *mut u16, (a << 15) | (b << 10) | (g << 5) | r);
        }
        VK_FORMAT_A8_UNORM => {
            *p = (rgba[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
        VK_FORMAT_A2R10G10B10_UINT_PACK32 => {
            let r = rgba[0].to_bits() & 0x3FF;
            let g = rgba[1].to_bits() & 0x3FF;
            let b = rgba[2].to_bits() & 0x3FF;
            let a = rgba[3].to_bits() & 0x3;
            core::ptr::write_unaligned(p as *mut u32, b | (g << 10) | (r << 20) | (a << 30));
        }
        VK_FORMAT_A2B10G10R10_UINT_PACK32 => {
            let r = rgba[0].to_bits() & 0x3FF;
            let g = rgba[1].to_bits() & 0x3FF;
            let b = rgba[2].to_bits() & 0x3FF;
            let a = rgba[3].to_bits() & 0x3;
            core::ptr::write_unaligned(p as *mut u32, r | (g << 10) | (b << 20) | (a << 30));
        }
        VK_FORMAT_B8G8R8A8_SRGB => {
            *p = linear_to_srgb_u8(rgba[2]);
            *p.add(1) = linear_to_srgb_u8(rgba[1]);
            *p.add(2) = linear_to_srgb_u8(rgba[0]);
            *p.add(3) = f32_to_u8(rgba[3]);
        }
        VK_FORMAT_R8G8B8A8_UINT => {
            *p = rgba[0].to_bits() as u8;
            *p.add(1) = rgba[1].to_bits() as u8;
            *p.add(2) = rgba[2].to_bits() as u8;
            *p.add(3) = rgba[3].to_bits() as u8;
        }
        VK_FORMAT_A2B10G10R10_UNORM_PACK32 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 1023.0 + 0.5) as u32 & 0x3FF;
            let g = (rgba[1].clamp(0.0, 1.0) * 1023.0 + 0.5) as u32 & 0x3FF;
            let b = (rgba[2].clamp(0.0, 1.0) * 1023.0 + 0.5) as u32 & 0x3FF;
            let a = (rgba[3].clamp(0.0, 1.0) * 3.0 + 0.5) as u32 & 0x3;
            core::ptr::write_unaligned(p as *mut u32, r | (g << 10) | (b << 20) | (a << 30));
        }
        VK_FORMAT_A2R10G10B10_UNORM_PACK32 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 1023.0 + 0.5) as u32 & 0x3FF;
            let g = (rgba[1].clamp(0.0, 1.0) * 1023.0 + 0.5) as u32 & 0x3FF;
            let b = (rgba[2].clamp(0.0, 1.0) * 1023.0 + 0.5) as u32 & 0x3FF;
            let a = (rgba[3].clamp(0.0, 1.0) * 3.0 + 0.5) as u32 & 0x3;
            core::ptr::write_unaligned(p as *mut u32, b | (g << 10) | (r << 20) | (a << 30));
        }
        VK_FORMAT_B10G11R11_UFLOAT_PACK32 => {
            let r = encode_ufloat_n(rgba[0], 6) & 0x7FF;
            let g = encode_ufloat_n(rgba[1], 6) & 0x7FF;
            let b = encode_ufloat_n(rgba[2], 5) & 0x3FF;
            core::ptr::write_unaligned(p as *mut u32, r | (g << 11) | (b << 22));
        }
        VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 => {
            core::ptr::write_unaligned(p as *mut u32, encode_e5b9g9r9(rgba[0], rgba[1], rgba[2]));
        }
        VK_FORMAT_R16_UNORM => core::ptr::write_unaligned(p as *mut u16, f32_to_u16(rgba[0])),
        VK_FORMAT_R16_SNORM => core::ptr::write_unaligned(p as *mut u16, f32_to_snorm16(rgba[0])),
        VK_FORMAT_R16_UINT => core::ptr::write_unaligned(p as *mut u16, rgba[0].to_bits() as u16),
        VK_FORMAT_R16_SFLOAT => core::ptr::write_unaligned(p as *mut u16, f32_to_f16_bits(rgba[0])),
        VK_FORMAT_R16G16_UNORM => {
            let q = p as *mut u16;
            core::ptr::write_unaligned(q, f32_to_u16(rgba[0]));
            core::ptr::write_unaligned(q.add(1), f32_to_u16(rgba[1]));
        }
        VK_FORMAT_R10X6_UNORM_PACK16 => {
            let v = if rgba[0].is_nan() {
                0u16
            } else {
                (rgba[0].clamp(0.0, 1.0) * 1023.0 + 0.5) as u16
            };
            core::ptr::write_unaligned(p as *mut u16, v << 6);
        }
        VK_FORMAT_R10X6G10X6_UNORM_2PACK16 => {
            let q = p as *mut u16;
            let r = if rgba[0].is_nan() {
                0u16
            } else {
                (rgba[0].clamp(0.0, 1.0) * 1023.0 + 0.5) as u16
            };
            let g = if rgba[1].is_nan() {
                0u16
            } else {
                (rgba[1].clamp(0.0, 1.0) * 1023.0 + 0.5) as u16
            };
            core::ptr::write_unaligned(q, r << 6);
            core::ptr::write_unaligned(q.add(1), g << 6);
        }
        VK_FORMAT_R16G16_SNORM => {
            let q = p as *mut u16;
            core::ptr::write_unaligned(q, f32_to_snorm16(rgba[0]));
            core::ptr::write_unaligned(q.add(1), f32_to_snorm16(rgba[1]));
        }
        VK_FORMAT_R16G16_UINT => {
            let q = p as *mut u16;
            core::ptr::write_unaligned(q, rgba[0].to_bits() as u16);
            core::ptr::write_unaligned(q.add(1), rgba[1].to_bits() as u16);
        }
        VK_FORMAT_R16G16_SFLOAT => {
            let q = p as *mut u16;
            core::ptr::write_unaligned(q, f32_to_f16_bits(rgba[0]));
            core::ptr::write_unaligned(q.add(1), f32_to_f16_bits(rgba[1]));
        }
        VK_FORMAT_R16G16B16A16_UNORM => {
            let q = p as *mut u16;
            for c in 0..4 {
                core::ptr::write_unaligned(q.add(c), f32_to_u16(rgba[c]));
            }
        }
        VK_FORMAT_R16G16B16A16_SNORM => {
            let q = p as *mut u16;
            for c in 0..4 {
                core::ptr::write_unaligned(q.add(c), f32_to_snorm16(rgba[c]));
            }
        }
        VK_FORMAT_R16G16B16A16_UINT => {
            let q = p as *mut u16;
            for c in 0..4 {
                core::ptr::write_unaligned(q.add(c), rgba[c].to_bits() as u16);
            }
        }
        VK_FORMAT_R16G16B16A16_SFLOAT => {
            let q = p as *mut u16;
            for c in 0..4 {
                core::ptr::write_unaligned(q.add(c), f32_to_f16_bits(rgba[c]));
            }
        }
        VK_FORMAT_R32_UINT => {
            core::ptr::write_unaligned(p as *mut u32, rgba[0].to_bits());
        }
        VK_FORMAT_R32G32_UINT => {
            let u = p as *mut u32;
            core::ptr::write_unaligned(u, rgba[0].to_bits());
            core::ptr::write_unaligned(u.add(1), rgba[1].to_bits());
        }
        VK_FORMAT_R32G32B32A32_UINT => {
            let u = p as *mut u32;
            for c in 0..4 {
                core::ptr::write_unaligned(u.add(c), rgba[c].to_bits());
            }
        }
        _ => {}
    }
}

/// Resolve the monomorphized const-generic texel encode function for `fmt`.
pub fn resolve_texel_write_fn(fmt: u32) -> TexelWriteFn {
    match fmt {
        VK_FORMAT_R8_UNORM => write_texel_fmt::<VK_FORMAT_R8_UNORM>,
        VK_FORMAT_R8_SNORM => write_texel_fmt::<VK_FORMAT_R8_SNORM>,
        VK_FORMAT_R8_UINT | VK_FORMAT_R8_SINT => write_texel_fmt::<VK_FORMAT_R8_UINT>,
        VK_FORMAT_R8_SRGB => write_texel_fmt::<VK_FORMAT_R8_SRGB>,
        VK_FORMAT_R8G8_UNORM => write_texel_fmt::<VK_FORMAT_R8G8_UNORM>,
        VK_FORMAT_R8G8_SNORM => write_texel_fmt::<VK_FORMAT_R8G8_SNORM>,
        VK_FORMAT_R8G8_UINT | VK_FORMAT_R8G8_SINT => write_texel_fmt::<VK_FORMAT_R8G8_UINT>,
        VK_FORMAT_R8G8_SRGB => write_texel_fmt::<VK_FORMAT_R8G8_SRGB>,
        VK_FORMAT_R8G8B8A8_UNORM | VK_FORMAT_A8B8G8R8_UNORM_PACK32 => {
            write_texel_fmt::<VK_FORMAT_R8G8B8A8_UNORM>
        }
        VK_FORMAT_R8G8B8A8_SNORM | VK_FORMAT_A8B8G8R8_SNORM_PACK32 => {
            write_texel_fmt::<VK_FORMAT_R8G8B8A8_SNORM>
        }
        VK_FORMAT_R8G8B8A8_SRGB | VK_FORMAT_A8B8G8R8_SRGB_PACK32 => {
            write_texel_fmt::<VK_FORMAT_R8G8B8A8_SRGB>
        }
        VK_FORMAT_B8G8R8A8_UNORM => write_texel_fmt::<VK_FORMAT_B8G8R8A8_UNORM>,
        VK_FORMAT_B8G8R8A8_SNORM => write_texel_fmt::<VK_FORMAT_B8G8R8A8_SNORM>,
        VK_FORMAT_B8G8R8A8_SRGB => write_texel_fmt::<VK_FORMAT_B8G8R8A8_SRGB>,
        VK_FORMAT_R8G8B8A8_UINT
        | VK_FORMAT_R8G8B8A8_SINT
        | VK_FORMAT_A8B8G8R8_UINT_PACK32
        | VK_FORMAT_A8B8G8R8_SINT_PACK32 => write_texel_fmt::<VK_FORMAT_R8G8B8A8_UINT>,
        VK_FORMAT_R4G4B4A4_UNORM_PACK16 => write_texel_fmt::<VK_FORMAT_R4G4B4A4_UNORM_PACK16>,
        VK_FORMAT_B4G4R4A4_UNORM_PACK16 => write_texel_fmt::<VK_FORMAT_B4G4R4A4_UNORM_PACK16>,
        VK_FORMAT_A4R4G4B4_UNORM_PACK16 => write_texel_fmt::<VK_FORMAT_A4R4G4B4_UNORM_PACK16>,
        VK_FORMAT_A4B4G4R4_UNORM_PACK16 => write_texel_fmt::<VK_FORMAT_A4B4G4R4_UNORM_PACK16>,
        VK_FORMAT_R5G6B5_UNORM_PACK16 => write_texel_fmt::<VK_FORMAT_R5G6B5_UNORM_PACK16>,
        VK_FORMAT_B5G6R5_UNORM_PACK16 => write_texel_fmt::<VK_FORMAT_B5G6R5_UNORM_PACK16>,
        VK_FORMAT_R5G5B5A1_UNORM_PACK16 => write_texel_fmt::<VK_FORMAT_R5G5B5A1_UNORM_PACK16>,
        VK_FORMAT_B5G5R5A1_UNORM_PACK16 => write_texel_fmt::<VK_FORMAT_B5G5R5A1_UNORM_PACK16>,
        VK_FORMAT_A1R5G5B5_UNORM_PACK16 => write_texel_fmt::<VK_FORMAT_A1R5G5B5_UNORM_PACK16>,
        VK_FORMAT_A1B5G5R5_UNORM_PACK16 => write_texel_fmt::<VK_FORMAT_A1B5G5R5_UNORM_PACK16>,
        VK_FORMAT_A8_UNORM => write_texel_fmt::<VK_FORMAT_A8_UNORM>,
        VK_FORMAT_A2B10G10R10_UNORM_PACK32 => write_texel_fmt::<VK_FORMAT_A2B10G10R10_UNORM_PACK32>,
        VK_FORMAT_A2B10G10R10_UINT_PACK32 => write_texel_fmt::<VK_FORMAT_A2B10G10R10_UINT_PACK32>,
        VK_FORMAT_A2R10G10B10_UNORM_PACK32 => write_texel_fmt::<VK_FORMAT_A2R10G10B10_UNORM_PACK32>,
        VK_FORMAT_A2R10G10B10_UINT_PACK32 => write_texel_fmt::<VK_FORMAT_A2R10G10B10_UINT_PACK32>,
        VK_FORMAT_B10G11R11_UFLOAT_PACK32 => write_texel_fmt::<VK_FORMAT_B10G11R11_UFLOAT_PACK32>,
        VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 => write_texel_fmt::<VK_FORMAT_E5B9G9R9_UFLOAT_PACK32>,
        VK_FORMAT_R16_UNORM => write_texel_fmt::<VK_FORMAT_R16_UNORM>,
        VK_FORMAT_R10X6_UNORM_PACK16 => write_texel_fmt::<VK_FORMAT_R10X6_UNORM_PACK16>,
        VK_FORMAT_R10X6G10X6_UNORM_2PACK16 => write_texel_fmt::<VK_FORMAT_R10X6G10X6_UNORM_2PACK16>,
        VK_FORMAT_R16_SNORM => write_texel_fmt::<VK_FORMAT_R16_SNORM>,
        VK_FORMAT_R16_UINT | VK_FORMAT_R16_SINT => write_texel_fmt::<VK_FORMAT_R16_UINT>,
        VK_FORMAT_R16_SFLOAT => write_texel_fmt::<VK_FORMAT_R16_SFLOAT>,
        VK_FORMAT_R16G16_UNORM => write_texel_fmt::<VK_FORMAT_R16G16_UNORM>,
        VK_FORMAT_R16G16_SNORM => write_texel_fmt::<VK_FORMAT_R16G16_SNORM>,
        VK_FORMAT_R16G16_UINT | VK_FORMAT_R16G16_SINT => write_texel_fmt::<VK_FORMAT_R16G16_UINT>,
        VK_FORMAT_R16G16_SFLOAT => write_texel_fmt::<VK_FORMAT_R16G16_SFLOAT>,
        VK_FORMAT_R16G16B16A16_UNORM => write_texel_fmt::<VK_FORMAT_R16G16B16A16_UNORM>,
        VK_FORMAT_R16G16B16A16_SNORM => write_texel_fmt::<VK_FORMAT_R16G16B16A16_SNORM>,
        VK_FORMAT_R16G16B16A16_UINT | VK_FORMAT_R16G16B16A16_SINT => {
            write_texel_fmt::<VK_FORMAT_R16G16B16A16_UINT>
        }
        VK_FORMAT_R16G16B16A16_SFLOAT => write_texel_fmt::<VK_FORMAT_R16G16B16A16_SFLOAT>,
        VK_FORMAT_R32_SFLOAT | VK_FORMAT_R32_UINT | VK_FORMAT_R32_SINT => {
            write_texel_fmt::<VK_FORMAT_R32_UINT>
        }
        VK_FORMAT_R32G32_SFLOAT | VK_FORMAT_R32G32_UINT | VK_FORMAT_R32G32_SINT => {
            write_texel_fmt::<VK_FORMAT_R32G32_UINT>
        }
        VK_FORMAT_R32G32B32A32_SFLOAT
        | VK_FORMAT_R32G32B32A32_UINT
        | VK_FORMAT_R32G32B32A32_SINT => write_texel_fmt::<VK_FORMAT_R32G32B32A32_UINT>,
        _ => write_texel_unsupported,
    }
}

/// Paired texel read/write accessors and byte width stored in static [`CODEC_TABLE`].
/// Indexed by `DescriptorImageBinding::fmt_codec_id: u8` so descriptors contain zero raw
/// function pointers (critical for `VK_EXT_descriptor_buffer` and `--features hardened`).
#[derive(Copy, Clone)]
pub struct TexelCodecEntry {
    pub read_fn: TexelReadFn,
    pub write_fn: TexelWriteFn,
    pub bpp: u8,
    pub can_write: bool,
}

const UNSUPPORTED_CODEC: TexelCodecEntry = TexelCodecEntry {
    read_fn: read_texel_unsupported,
    write_fn: write_texel_unsupported,
    bpp: 0,
    can_write: false,
};

pub const CODEC_ID_UNRESOLVED: u8 = 0;
pub const CODEC_ID_UNSUPPORTED: u8 = 1;

const fn build_codec_table() -> [TexelCodecEntry; 256] {
    const fn rw(r: TexelReadFn, w: TexelWriteFn, bpp: u8) -> TexelCodecEntry {
        TexelCodecEntry {
            read_fn: r,
            write_fn: w,
            bpp,
            can_write: true,
        }
    }
    const fn ro(r: TexelReadFn, bpp: u8) -> TexelCodecEntry {
        TexelCodecEntry {
            read_fn: r,
            write_fn: write_texel_unsupported,
            bpp,
            can_write: false,
        }
    }
    let mut t = [UNSUPPORTED_CODEC; 256];
    // 8-bit formats (2..=20)
    t[2] = rw(
        read_texel_fmt::<VK_FORMAT_R8_UNORM>,
        write_texel_fmt::<VK_FORMAT_R8_UNORM>,
        1,
    );
    t[3] = rw(
        read_texel_fmt::<VK_FORMAT_R8_SNORM>,
        write_texel_fmt::<VK_FORMAT_R8_SNORM>,
        1,
    );
    t[4] = rw(
        read_texel_fmt::<VK_FORMAT_R8_UINT>,
        write_texel_fmt::<VK_FORMAT_R8_UINT>,
        1,
    );
    t[5] = rw(
        read_texel_fmt::<VK_FORMAT_R8_SINT>,
        write_texel_fmt::<VK_FORMAT_R8_UINT>,
        1,
    );
    t[6] = rw(
        read_texel_fmt::<VK_FORMAT_R8_SRGB>,
        write_texel_fmt::<VK_FORMAT_R8_SRGB>,
        1,
    );
    t[7] = rw(
        read_texel_fmt::<VK_FORMAT_R8G8_UNORM>,
        write_texel_fmt::<VK_FORMAT_R8G8_UNORM>,
        2,
    );
    t[8] = rw(
        read_texel_fmt::<VK_FORMAT_R8G8_SNORM>,
        write_texel_fmt::<VK_FORMAT_R8G8_SNORM>,
        2,
    );
    t[9] = rw(
        read_texel_fmt::<VK_FORMAT_R8G8_UINT>,
        write_texel_fmt::<VK_FORMAT_R8G8_UINT>,
        2,
    );
    t[10] = rw(
        read_texel_fmt::<VK_FORMAT_R8G8_SINT>,
        write_texel_fmt::<VK_FORMAT_R8G8_UINT>,
        2,
    );
    t[11] = rw(
        read_texel_fmt::<VK_FORMAT_R8G8_SRGB>,
        write_texel_fmt::<VK_FORMAT_R8G8_SRGB>,
        2,
    );
    t[12] = rw(
        read_texel_fmt::<VK_FORMAT_R8G8B8A8_UNORM>,
        write_texel_fmt::<VK_FORMAT_R8G8B8A8_UNORM>,
        4,
    );
    t[13] = rw(
        read_texel_fmt::<VK_FORMAT_R8G8B8A8_SNORM>,
        write_texel_fmt::<VK_FORMAT_R8G8B8A8_SNORM>,
        4,
    );
    t[14] = rw(
        read_texel_fmt::<VK_FORMAT_R8G8B8A8_SRGB>,
        write_texel_fmt::<VK_FORMAT_R8G8B8A8_SRGB>,
        4,
    );
    t[15] = rw(
        read_texel_fmt::<VK_FORMAT_R8G8B8A8_UINT>,
        write_texel_fmt::<VK_FORMAT_R8G8B8A8_UINT>,
        4,
    );
    t[16] = rw(
        read_texel_fmt::<VK_FORMAT_R8G8B8A8_SINT>,
        write_texel_fmt::<VK_FORMAT_R8G8B8A8_UINT>,
        4,
    );
    t[17] = rw(
        read_texel_fmt::<VK_FORMAT_B8G8R8A8_UNORM>,
        write_texel_fmt::<VK_FORMAT_B8G8R8A8_UNORM>,
        4,
    );
    t[18] = rw(
        read_texel_fmt::<VK_FORMAT_B8G8R8A8_SNORM>,
        write_texel_fmt::<VK_FORMAT_B8G8R8A8_SNORM>,
        4,
    );
    t[19] = rw(
        read_texel_fmt::<VK_FORMAT_B8G8R8A8_SRGB>,
        write_texel_fmt::<VK_FORMAT_B8G8R8A8_SRGB>,
        4,
    );
    t[20] = rw(
        read_texel_fmt::<VK_FORMAT_A8_UNORM>,
        write_texel_fmt::<VK_FORMAT_A8_UNORM>,
        1,
    );
    // 16-bit packed formats (21..=30)
    t[21] = rw(
        read_texel_fmt::<VK_FORMAT_R4G4B4A4_UNORM_PACK16>,
        write_texel_fmt::<VK_FORMAT_R4G4B4A4_UNORM_PACK16>,
        2,
    );
    t[22] = rw(
        read_texel_fmt::<VK_FORMAT_B4G4R4A4_UNORM_PACK16>,
        write_texel_fmt::<VK_FORMAT_B4G4R4A4_UNORM_PACK16>,
        2,
    );
    t[23] = rw(
        read_texel_fmt::<VK_FORMAT_A4R4G4B4_UNORM_PACK16>,
        write_texel_fmt::<VK_FORMAT_A4R4G4B4_UNORM_PACK16>,
        2,
    );
    t[24] = rw(
        read_texel_fmt::<VK_FORMAT_A4B4G4R4_UNORM_PACK16>,
        write_texel_fmt::<VK_FORMAT_A4B4G4R4_UNORM_PACK16>,
        2,
    );
    t[25] = rw(
        read_texel_fmt::<VK_FORMAT_R5G6B5_UNORM_PACK16>,
        write_texel_fmt::<VK_FORMAT_R5G6B5_UNORM_PACK16>,
        2,
    );
    t[26] = rw(
        read_texel_fmt::<VK_FORMAT_B5G6R5_UNORM_PACK16>,
        write_texel_fmt::<VK_FORMAT_B5G6R5_UNORM_PACK16>,
        2,
    );
    t[27] = rw(
        read_texel_fmt::<VK_FORMAT_R5G5B5A1_UNORM_PACK16>,
        write_texel_fmt::<VK_FORMAT_R5G5B5A1_UNORM_PACK16>,
        2,
    );
    t[28] = rw(
        read_texel_fmt::<VK_FORMAT_B5G5R5A1_UNORM_PACK16>,
        write_texel_fmt::<VK_FORMAT_B5G5R5A1_UNORM_PACK16>,
        2,
    );
    t[29] = rw(
        read_texel_fmt::<VK_FORMAT_A1R5G5B5_UNORM_PACK16>,
        write_texel_fmt::<VK_FORMAT_A1R5G5B5_UNORM_PACK16>,
        2,
    );
    t[30] = rw(
        read_texel_fmt::<VK_FORMAT_A1B5G5R5_UNORM_PACK16>,
        write_texel_fmt::<VK_FORMAT_A1B5G5R5_UNORM_PACK16>,
        2,
    );
    // 32-bit packed formats (31..=36)
    t[31] = rw(
        read_texel_fmt::<VK_FORMAT_A2B10G10R10_UNORM_PACK32>,
        write_texel_fmt::<VK_FORMAT_A2B10G10R10_UNORM_PACK32>,
        4,
    );
    t[32] = rw(
        read_texel_fmt::<VK_FORMAT_A2B10G10R10_UINT_PACK32>,
        write_texel_fmt::<VK_FORMAT_A2B10G10R10_UINT_PACK32>,
        4,
    );
    t[33] = rw(
        read_texel_fmt::<VK_FORMAT_A2R10G10B10_UNORM_PACK32>,
        write_texel_fmt::<VK_FORMAT_A2R10G10B10_UNORM_PACK32>,
        4,
    );
    t[34] = rw(
        read_texel_fmt::<VK_FORMAT_A2R10G10B10_UINT_PACK32>,
        write_texel_fmt::<VK_FORMAT_A2R10G10B10_UINT_PACK32>,
        4,
    );
    t[35] = rw(
        read_texel_fmt::<VK_FORMAT_B10G11R11_UFLOAT_PACK32>,
        write_texel_fmt::<VK_FORMAT_B10G11R11_UFLOAT_PACK32>,
        4,
    );
    t[36] = rw(
        read_texel_fmt::<VK_FORMAT_E5B9G9R9_UFLOAT_PACK32>,
        write_texel_fmt::<VK_FORMAT_E5B9G9R9_UFLOAT_PACK32>,
        4,
    );
    // 16-bit per-channel formats (37..=53)
    t[37] = rw(
        read_texel_fmt::<VK_FORMAT_R16_UNORM>,
        write_texel_fmt::<VK_FORMAT_R16_UNORM>,
        2,
    );
    t[38] = rw(
        read_texel_fmt::<VK_FORMAT_R10X6_UNORM_PACK16>,
        write_texel_fmt::<VK_FORMAT_R10X6_UNORM_PACK16>,
        2,
    );
    t[39] = rw(
        read_texel_fmt::<VK_FORMAT_R10X6G10X6_UNORM_2PACK16>,
        write_texel_fmt::<VK_FORMAT_R10X6G10X6_UNORM_2PACK16>,
        4,
    );
    t[40] = rw(
        read_texel_fmt::<VK_FORMAT_R16_SNORM>,
        write_texel_fmt::<VK_FORMAT_R16_SNORM>,
        2,
    );
    t[41] = rw(
        read_texel_fmt::<VK_FORMAT_R16_UINT>,
        write_texel_fmt::<VK_FORMAT_R16_UINT>,
        2,
    );
    t[42] = rw(
        read_texel_fmt::<VK_FORMAT_R16_SINT>,
        write_texel_fmt::<VK_FORMAT_R16_UINT>,
        2,
    );
    t[43] = rw(
        read_texel_fmt::<VK_FORMAT_R16_SFLOAT>,
        write_texel_fmt::<VK_FORMAT_R16_SFLOAT>,
        2,
    );
    t[44] = rw(
        read_texel_fmt::<VK_FORMAT_R16G16_UNORM>,
        write_texel_fmt::<VK_FORMAT_R16G16_UNORM>,
        4,
    );
    t[45] = rw(
        read_texel_fmt::<VK_FORMAT_R16G16_SNORM>,
        write_texel_fmt::<VK_FORMAT_R16G16_SNORM>,
        4,
    );
    t[46] = rw(
        read_texel_fmt::<VK_FORMAT_R16G16_UINT>,
        write_texel_fmt::<VK_FORMAT_R16G16_UINT>,
        4,
    );
    t[47] = rw(
        read_texel_fmt::<VK_FORMAT_R16G16_SINT>,
        write_texel_fmt::<VK_FORMAT_R16G16_UINT>,
        4,
    );
    t[48] = rw(
        read_texel_fmt::<VK_FORMAT_R16G16_SFLOAT>,
        write_texel_fmt::<VK_FORMAT_R16G16_SFLOAT>,
        4,
    );
    t[49] = rw(
        read_texel_fmt::<VK_FORMAT_R16G16B16A16_UNORM>,
        write_texel_fmt::<VK_FORMAT_R16G16B16A16_UNORM>,
        8,
    );
    t[50] = rw(
        read_texel_fmt::<VK_FORMAT_R16G16B16A16_SNORM>,
        write_texel_fmt::<VK_FORMAT_R16G16B16A16_SNORM>,
        8,
    );
    t[51] = rw(
        read_texel_fmt::<VK_FORMAT_R16G16B16A16_UINT>,
        write_texel_fmt::<VK_FORMAT_R16G16B16A16_UINT>,
        8,
    );
    t[52] = rw(
        read_texel_fmt::<VK_FORMAT_R16G16B16A16_SINT>,
        write_texel_fmt::<VK_FORMAT_R16G16B16A16_UINT>,
        8,
    );
    t[53] = rw(
        read_texel_fmt::<VK_FORMAT_R16G16B16A16_SFLOAT>,
        write_texel_fmt::<VK_FORMAT_R16G16B16A16_SFLOAT>,
        8,
    );
    // 32-bit per-channel formats (54..=59)
    t[54] = rw(
        read_texel_fmt::<VK_FORMAT_R32_SFLOAT>,
        write_texel_fmt::<VK_FORMAT_R32_UINT>,
        4,
    );
    t[55] = rw(
        read_texel_fmt::<VK_FORMAT_R32_UINT>,
        write_texel_fmt::<VK_FORMAT_R32_UINT>,
        4,
    );
    t[56] = rw(
        read_texel_fmt::<VK_FORMAT_R32G32_SFLOAT>,
        write_texel_fmt::<VK_FORMAT_R32G32_UINT>,
        8,
    );
    t[57] = rw(
        read_texel_fmt::<VK_FORMAT_R32G32_UINT>,
        write_texel_fmt::<VK_FORMAT_R32G32_UINT>,
        8,
    );
    t[58] = rw(
        read_texel_fmt::<VK_FORMAT_R32G32B32A32_SFLOAT>,
        write_texel_fmt::<VK_FORMAT_R32G32B32A32_UINT>,
        16,
    );
    t[59] = rw(
        read_texel_fmt::<VK_FORMAT_R32G32B32A32_UINT>,
        write_texel_fmt::<VK_FORMAT_R32G32B32A32_UINT>,
        16,
    );
    // Depth / stencil read-only codecs (60..=68)
    t[60] = ro(read_texel_fmt::<VK_FORMAT_D16_UNORM>, 2);
    t[61] = ro(read_texel_fmt::<VK_FORMAT_D16_UNORM>, 4); // D16_UNORM_S8_UINT (depth aspect)
    t[62] = ro(read_texel_fmt::<VK_FORMAT_D24_UNORM_S8_UINT>, 4);
    t[63] = ro(read_texel_fmt::<VK_FORMAT_D32_SFLOAT>, 4);
    t[64] = ro(read_texel_fmt::<VK_FORMAT_D32_SFLOAT>, 8); // D32_SFLOAT_S8_UINT (depth aspect)
    t[65] = ro(read_texel_stencil_s8, 1);
    t[66] = ro(read_texel_stencil_d16s8, 4);
    t[67] = ro(read_texel_stencil_d24s8, 4);
    t[68] = ro(read_texel_stencil_d32s8, 8);
    t
}

/// Static 256-entry texel codec table indexed by `DescriptorImageBinding::fmt_codec_id`.
pub static CODEC_TABLE: [TexelCodecEntry; 256] = build_codec_table();

/// Resolve the compact `u8` [`CODEC_TABLE`] index for `(fmt, aspect_mask)`.
/// Always returns a non-zero ID (`CODEC_ID_UNSUPPORTED = 1` for compressed/YCbCr/unknown formats).
pub fn resolve_fmt_codec_id(fmt: u32, aspect_mask: u32) -> u8 {
    if is_stencil_aspect(fmt, aspect_mask) {
        return match fmt {
            VK_FORMAT_S8_UINT => 65,
            VK_FORMAT_D16_UNORM_S8_UINT => 66,
            VK_FORMAT_D24_UNORM_S8_UINT => 67,
            VK_FORMAT_D32_SFLOAT_S8_UINT => 68,
            _ => 65,
        };
    }
    match fmt {
        VK_FORMAT_R8_UNORM => 2,
        VK_FORMAT_R8_SNORM => 3,
        VK_FORMAT_R8_UINT => 4,
        VK_FORMAT_R8_SINT => 5,
        VK_FORMAT_R8_SRGB => 6,
        VK_FORMAT_R8G8_UNORM => 7,
        VK_FORMAT_R8G8_SNORM => 8,
        VK_FORMAT_R8G8_UINT => 9,
        VK_FORMAT_R8G8_SINT => 10,
        VK_FORMAT_R8G8_SRGB => 11,
        VK_FORMAT_R8G8B8A8_UNORM | VK_FORMAT_A8B8G8R8_UNORM_PACK32 => 12,
        VK_FORMAT_R8G8B8A8_SNORM | VK_FORMAT_A8B8G8R8_SNORM_PACK32 => 13,
        VK_FORMAT_R8G8B8A8_SRGB | VK_FORMAT_A8B8G8R8_SRGB_PACK32 => 14,
        VK_FORMAT_R8G8B8A8_UINT | VK_FORMAT_A8B8G8R8_UINT_PACK32 => 15,
        VK_FORMAT_R8G8B8A8_SINT | VK_FORMAT_A8B8G8R8_SINT_PACK32 => 16,
        VK_FORMAT_B8G8R8A8_UNORM => 17,
        VK_FORMAT_B8G8R8A8_SNORM => 18,
        VK_FORMAT_B8G8R8A8_SRGB => 19,
        VK_FORMAT_A8_UNORM => 20,
        VK_FORMAT_R4G4B4A4_UNORM_PACK16 => 21,
        VK_FORMAT_B4G4R4A4_UNORM_PACK16 => 22,
        VK_FORMAT_A4R4G4B4_UNORM_PACK16 => 23,
        VK_FORMAT_A4B4G4R4_UNORM_PACK16 => 24,
        VK_FORMAT_R5G6B5_UNORM_PACK16 => 25,
        VK_FORMAT_B5G6R5_UNORM_PACK16 => 26,
        VK_FORMAT_R5G5B5A1_UNORM_PACK16 => 27,
        VK_FORMAT_B5G5R5A1_UNORM_PACK16 => 28,
        VK_FORMAT_A1R5G5B5_UNORM_PACK16 => 29,
        VK_FORMAT_A1B5G5R5_UNORM_PACK16 => 30,
        VK_FORMAT_A2B10G10R10_UNORM_PACK32 => 31,
        VK_FORMAT_A2B10G10R10_UINT_PACK32 => 32,
        VK_FORMAT_A2R10G10B10_UNORM_PACK32 => 33,
        VK_FORMAT_A2R10G10B10_UINT_PACK32 => 34,
        VK_FORMAT_B10G11R11_UFLOAT_PACK32 => 35,
        VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 => 36,
        VK_FORMAT_R16_UNORM => 37,
        VK_FORMAT_R10X6_UNORM_PACK16 => 38,
        VK_FORMAT_R10X6G10X6_UNORM_2PACK16 => 39,
        VK_FORMAT_R16_SNORM => 40,
        VK_FORMAT_R16_UINT => 41,
        VK_FORMAT_R16_SINT => 42,
        VK_FORMAT_R16_SFLOAT => 43,
        VK_FORMAT_R16G16_UNORM => 44,
        VK_FORMAT_R16G16_SNORM => 45,
        VK_FORMAT_R16G16_UINT => 46,
        VK_FORMAT_R16G16_SINT => 47,
        VK_FORMAT_R16G16_SFLOAT => 48,
        VK_FORMAT_R16G16B16A16_UNORM => 49,
        VK_FORMAT_R16G16B16A16_SNORM => 50,
        VK_FORMAT_R16G16B16A16_UINT => 51,
        VK_FORMAT_R16G16B16A16_SINT => 52,
        VK_FORMAT_R16G16B16A16_SFLOAT => 53,
        VK_FORMAT_R32_SFLOAT => 54,
        VK_FORMAT_R32_UINT | VK_FORMAT_R32_SINT => 55,
        VK_FORMAT_R32G32_SFLOAT => 56,
        VK_FORMAT_R32G32_UINT | VK_FORMAT_R32G32_SINT => 57,
        VK_FORMAT_R32G32B32A32_SFLOAT => 58,
        VK_FORMAT_R32G32B32A32_UINT | VK_FORMAT_R32G32B32A32_SINT => 59,
        VK_FORMAT_D16_UNORM => 60,
        VK_FORMAT_D16_UNORM_S8_UINT => 61,
        VK_FORMAT_D24_UNORM_S8_UINT | VK_FORMAT_X8_D24_UNORM_PACK32 => 62,
        VK_FORMAT_D32_SFLOAT => 63,
        VK_FORMAT_D32_SFLOAT_S8_UINT => 64,
        VK_FORMAT_S8_UINT => 65,
        _ => CODEC_ID_UNSUPPORTED,
    }
}

/// Returns true if `img` has a writable storage-image texel codec.
#[inline(always)]
pub fn has_write_texel(img: &DescriptorImageBinding) -> bool {
    let id = if img.fmt_codec_id != CODEC_ID_UNRESOLVED {
        img.fmt_codec_id
    } else {
        resolve_fmt_codec_id(img.format, img.aspect_mask as u32)
    };
    CODEC_TABLE[id as usize].can_write
}

#[inline(always)]
pub(super) fn get_texel_read_fn(img: &DescriptorImageBinding) -> TexelReadFn {
    let id = img.fmt_codec_id;
    if id != CODEC_ID_UNRESOLVED {
        CODEC_TABLE[id as usize].read_fn
    } else {
        resolve_texel_read_fn_with_aspect(img.format, img.aspect_mask as u32)
    }
}

#[inline(always)]
pub(super) fn get_texel_write_fn(img: &DescriptorImageBinding) -> TexelWriteFn {
    let id = img.fmt_codec_id;
    if id != CODEC_ID_UNRESOLVED {
        CODEC_TABLE[id as usize].write_fn
    } else {
        resolve_texel_write_fn(img.format)
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn read_texel_with_fn_sample(
    img: &DescriptorImageBinding,
    read_fn: TexelReadFn,
    is_int: bool,
    mip: u32,
    layer: u32,
    sample: u32,
    x: i32,
    y: i32,
    z: i32,
) -> [f32; 4] {
    if img.layout_kind != IMG_LAYOUT_LINEAR {
        return read_special_layout_texel(img, is_int, mip, layer, x, y, z);
    }
    if (img.chroma_flags & IMG_CHROMA_UNCACHED_RO) != 0
        && sample == 0
        && z == 0
        && img.samples <= 1
        && SharedCachePool::is_tex_cache_enabled()
    {
        if let Some(v) = read_uncached_texel_cached(img, read_fn, is_int, mip, layer, x, y) {
            return v;
        }
    }
    let Some(off) = texel_byte_offset_sample(img, mip, layer, sample, x, y, z) else {
        return robust_oob_texel(img, is_int);
    };
    let raw = read_fn(img.ptr.add(off));
    apply_swizzle(raw, img.swizzle, is_int)
}

/// Slow-path fallback texel read routed through the shared 64 KiB 2D RO texture tile cache
/// for non-RGBA8 / border-clamped / unnormalized / mipmapped uncached external images.
#[cold]
#[inline(never)]
pub(super) unsafe fn read_uncached_texel_cached(
    img: &DescriptorImageBinding,
    read_fn: TexelReadFn,
    is_int: bool,
    mip: u32,
    layer: u32,
    x: i32,
    y: i32,
) -> Option<[f32; 4]> {
    if img.ptr.is_null() || img.plane0_pixel_stride > img.bpp {
        return None;
    }
    let (w_shift, h_shift) = tex_tile_shifts_for_bpp(img.bpp as u32)?;
    let rel_mip = (img.base_mip as u32 + mip).min((MAX_MIP_LEVELS - 1) as u32);
    let mw = mip_dim(img.width, rel_mip);
    let mh = mip_dim(img.height, rel_mip);
    if x < 0 || y < 0 || (x as u32) >= mw || (y as u32) >= mh {
        return Some(robust_oob_texel(img, is_int));
    }
    let abs_layer = (img.base_layer as u32).saturating_add(layer);
    let slice_off = (abs_layer as u64)
        .saturating_mul(img.layer_stride)
        .saturating_add(img.mip_offset(rel_mip));
    let stride = img.mip_stride(rel_mip) as usize;
    let bpp_usize = img.bpp as usize;
    let min_bytes = ((mh as usize).saturating_sub(1))
        .saturating_mul(stride)
        .saturating_add((mw as usize).saturating_mul(bpp_usize));
    if stride < (mw as usize).saturating_mul(bpp_usize)
        || slice_off.saturating_add(min_bytes as u64) > img.size
    {
        return None;
    }
    let slice_base = img.ptr.add(slice_off as usize) as *const u8;
    let tx = (x as u32) >> w_shift;
    let ty = (y as u32) >> h_shift;
    let pin = SharedCachePool::try_global()?.lookup_or_fill_tile(
        slice_base,
        mw,
        mh,
        stride,
        img.bpp as u32,
        tx,
        ty,
    )?;
    let lx = (x as u32) & ((1u32 << w_shift) - 1);
    let ly = (y as u32) & ((1u32 << h_shift) - 1);
    let local_off = (((ly << w_shift) + lx) as usize) * bpp_usize;
    let raw = read_fn(pin.ptr.add(local_off));
    Some(apply_swizzle(raw, img.swizzle, is_int))
}

#[cold]
#[inline(never)]
pub(super) unsafe fn read_special_layout_texel(
    img: &DescriptorImageBinding,
    is_int: bool,
    mip: u32,
    layer: u32,
    x: i32,
    y: i32,
    z: i32,
) -> [f32; 4] {
    if img.ptr.is_null() {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let rel_mip = (img.base_mip as u32 + mip).min((MAX_MIP_LEVELS - 1) as u32);
    let mw = mip_dim(img.width, rel_mip) as i32;
    let mh = mip_dim(img.height, rel_mip) as i32;
    let md = if img.view_type == VK_IMAGE_VIEW_TYPE_3D {
        mip_dim(img.depth, rel_mip) as i32
    } else {
        1
    };
    if x < 0 || y < 0 || z < 0 || x >= mw || y >= mh || z >= md {
        return robust_oob_texel(img, is_int);
    }
    let bw = (img.block_w as u32).max(1);
    let bh = (img.block_h as u32).max(1);
    let bx = (x as u32) / bw;
    let by = (y as u32) / bh;
    let lx = (x as u32) % bw;
    let ly = (y as u32) % bh;
    let stride = img.mip_stride(rel_mip) as u64;
    let blocks_y = (mh as u32).div_ceil(bh) as u64;
    let slice_off = if img.view_type == VK_IMAGE_VIEW_TYPE_3D {
        (z as u64).saturating_mul(blocks_y).saturating_mul(stride)
    } else {
        ((img.base_layer as u32 + layer) as u64).saturating_mul(img.layer_stride)
    };
    let block_bytes = img.bpp as u64;
    let (req_bytes, dims_ok) = match img.layout_kind {
        IMG_LAYOUT_ETC2_EAC => (
            crate::etc2::etc2_eac_block_bytes(img.format) as u64,
            bw == 4 && bh == 4,
        ),
        IMG_LAYOUT_ASTC_LDR => (
            16u64,
            crate::astc::astc_ldr_info(img.format)
                .is_some_and(|(ebw, ebh, _)| ebw as u32 == bw && ebh as u32 == bh),
        ),
        IMG_LAYOUT_BC => (
            crate::bc::bc_block_bytes(img.format) as u64,
            bw == 4 && bh == 4,
        ),
        IMG_LAYOUT_YCBCR_PACKED422 => (4u64, bw == 2 && bh == 1),
        _ => (block_bytes, true),
    };
    let off = slice_off
        .saturating_add(img.mip_offset(rel_mip))
        .saturating_add((by as u64).saturating_mul(stride))
        .saturating_add((bx as u64).saturating_mul(block_bytes));
    if !dims_ok || block_bytes < req_bytes || off.saturating_add(req_bytes) > img.size {
        // Invalid backing/layout safety fallback (also reached by sampled taps),
        // not a coordinate out-of-bounds fetch: keep opaque-black expansion.
        return [0.0, 0.0, 0.0, 1.0];
    }
    let ptr = img.ptr.add(off as usize);
    let raw = match img.layout_kind {
        IMG_LAYOUT_ETC2_EAC => crate::etc2::decode_etc2_eac_texel(img.format, ptr, lx, ly),
        IMG_LAYOUT_ASTC_LDR => crate::astc::decode_astc_ldr_texel(img.format, ptr, lx, ly),
        IMG_LAYOUT_BC => crate::bc::decode_bc_texel(img.format, ptr, lx, ly),
        IMG_LAYOUT_YCBCR_PACKED422 => {
            if img.format == crate::ycbcr::VK_FORMAT_G8B8G8R8_422_UNORM {
                let g = if lx == 0 { *ptr } else { *ptr.add(2) };
                [
                    (*ptr.add(3)) as f32 / 255.0,
                    g as f32 / 255.0,
                    (*ptr.add(1)) as f32 / 255.0,
                    1.0,
                ]
            } else {
                let g = if lx == 0 { *ptr.add(1) } else { *ptr.add(3) };
                [
                    (*ptr.add(2)) as f32 / 255.0,
                    g as f32 / 255.0,
                    (*ptr) as f32 / 255.0,
                    1.0,
                ]
            }
        }
        _ => [0.0, 0.0, 0.0, 1.0],
    };
    apply_swizzle(raw, img.swizzle, is_int)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn write_texel_with_fn_sample(
    img: &DescriptorImageBinding,
    write_fn: TexelWriteFn,
    mip: u32,
    layer: u32,
    sample: u32,
    x: i32,
    y: i32,
    z: i32,
    rgba: [f32; 4],
) {
    let Some(off) = texel_byte_offset_sample(img, mip, layer, sample, x, y, z) else {
        return;
    };
    write_fn(img.ptr.add(off), rgba);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn read_texel_with_fn(
    img: &DescriptorImageBinding,
    read_fn: TexelReadFn,
    is_int: bool,
    mip: u32,
    layer: u32,
    x: i32,
    y: i32,
    z: i32,
) -> [f32; 4] {
    read_texel_with_fn_sample(img, read_fn, is_int, mip, layer, 0, x, y, z)
}

#[inline(always)]
pub(super) fn fast_floor_i32(x: f32) -> i32 {
    let i = x as i32;
    i.saturating_sub((x < (i as f32)) as i32)
}

#[inline(always)]
pub(super) fn fast_ceil_i32(x: f32) -> i32 {
    let i = x as i32;
    i.saturating_add((x > (i as f32)) as i32)
}

/// Vulkan §16.9.2 nearest-mipmap level selection (`ceil(lod + 0.5) - 1`, clamped to `[0, max_mip_idx]`).
#[inline(always)]
pub(super) fn nearest_mip_from_lod(lod: f32, max_mip_idx: u32) -> u32 {
    (fast_ceil_i32(lod + 0.5).saturating_sub(1).max(0) as u32).min(max_mip_idx)
}

// A constant coordinate has lambda = -infinity before bias and sampler
// clamping. Starting at zero would let a positive bias select a coarser mip.
#[inline(always)]
pub(super) fn footprint_log2(rho: f32) -> f32 {
    if rho <= 0.0 {
        f32::NEG_INFINITY
    } else {
        fast_log2_f32(rho)
    }
}

/// Ratio of anisotropy `eta` for a footprint with major axis `p_max` and minor axis `p_min`.
#[inline(always)]
pub(super) fn aniso_ratio(p_max: f32, p_min: f32, max_aniso: f32) -> f32 {
    if p_min <= 1e-20 {
        if p_max <= 1e-20 {
            1.0
        } else {
            max_aniso
        }
    } else {
        (p_max / p_min).min(max_aniso)
    }
}

/// Fast IEEE-754 `log2(x)` for positive `x` (max error < 1e-4, ~6 cycles, zero libm FFI).
#[inline(always)]
pub(super) fn fast_log2_f32(x: f32) -> f32 {
    let bits = x.to_bits();
    let exp = ((bits >> 23) as i32 - 127) as f32;
    let t = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000) - 1.0;
    exp + t * (1.4384189 + t * (-0.6771900 + t * (0.3218538 - 0.0830827 * t)))
}

/// Fast wrap for `REPEAT` (power-of-two bitmask fast path) and `CLAMP_TO_EDGE` (returns `i32` in `0..size`).
#[inline(always)]
pub(super) fn wrap_fast_2d(c: i32, size: i32, is_pow2: bool, mode: u8) -> i32 {
    if mode == VK_SAMPLER_ADDRESS_MODE_REPEAT {
        if is_pow2 {
            c & (size - 1)
        } else {
            c.rem_euclid(size)
        }
    } else if mode == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE {
        c.clamp(0, size - 1)
    } else {
        wrap_texel_coord(c, size, mode).unwrap_or(0)
    }
}

/// Fast single-pixel RGBA8/BGRA8 bilinear/nearest fetch from pre-resolved mip pointer.
/// Uses baseline SSE2 on x86_64 to unpack and blend all 4 channels in parallel.
#[inline(always)]
pub(super) unsafe fn sample_rgba8_prepared<const BGRA: bool>(
    base_ptr: *const u8,
    mw: i32,
    mh: i32,
    stride: usize,
    pow2_w: bool,
    pow2_h: bool,
    addr_u: u8,
    addr_v: u8,
    u: f32,
    v: f32,
    linear: bool,
) -> [f32; 4] {
    let fu = u * (mw as f32);
    let fv = v * (mh as f32);
    const INV255: f32 = 1.0 / 255.0;

    if !linear {
        let x = wrap_fast_2d(fast_floor_i32(fu), mw, pow2_w, addr_u);
        let y = wrap_fast_2d(fast_floor_i32(fv), mh, pow2_h, addr_v);
        let p = core::ptr::read_unaligned(
            base_ptr.add((y as usize) * stride + (x as usize) * 4) as *const u32
        );
        return if BGRA {
            [
                ((p >> 16) & 0xFF) as f32 * INV255,
                ((p >> 8) & 0xFF) as f32 * INV255,
                (p & 0xFF) as f32 * INV255,
                (p >> 24) as f32 * INV255,
            ]
        } else {
            [
                (p & 0xFF) as f32 * INV255,
                ((p >> 8) & 0xFF) as f32 * INV255,
                ((p >> 16) & 0xFF) as f32 * INV255,
                (p >> 24) as f32 * INV255,
            ]
        };
    }

    let su = fu - 0.5;
    let sv = fv - 0.5;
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

    let row0 = base_ptr.add((y0 as usize) * stride);
    let row1 = base_ptr.add((y1 as usize) * stride);
    let p00 = core::ptr::read_unaligned(row0.add((x0 as usize) * 4) as *const u32);
    let p10 = core::ptr::read_unaligned(row0.add((x1 as usize) * 4) as *const u32);
    let p01 = core::ptr::read_unaligned(row1.add((x0 as usize) * 4) as *const u32);
    let p11 = core::ptr::read_unaligned(row1.add((x1 as usize) * 4) as *const u32);

    let w00 = (1.0 - fx) * (1.0 - fy) * INV255;
    let w10 = fx * (1.0 - fy) * INV255;
    let w01 = (1.0 - fx) * fy * INV255;
    let w11 = fx * fy * INV255;

    #[inline(always)]
    fn unpack_rgba8_f32<const BGRA: bool>(p: u32) -> [f32; 4] {
        if BGRA {
            [
                ((p >> 16) & 0xFF) as f32,
                ((p >> 8) & 0xFF) as f32,
                (p & 0xFF) as f32,
                (p >> 24) as f32,
            ]
        } else {
            [
                (p & 0xFF) as f32,
                ((p >> 8) & 0xFF) as f32,
                ((p >> 16) & 0xFF) as f32,
                (p >> 24) as f32,
            ]
        }
    }
    let c00 = unpack_rgba8_f32::<BGRA>(p00);
    let c10 = unpack_rgba8_f32::<BGRA>(p10);
    let c01 = unpack_rgba8_f32::<BGRA>(p01);
    let c11 = unpack_rgba8_f32::<BGRA>(p11);
    [
        c00[0].mul_add(w00, c10[0].mul_add(w10, c01[0].mul_add(w01, c11[0] * w11))),
        c00[1].mul_add(w00, c10[1].mul_add(w10, c01[1].mul_add(w01, c11[1] * w11))),
        c00[2].mul_add(w00, c10[2].mul_add(w10, c01[2].mul_add(w01, c11[2] * w11))),
        c00[3].mul_add(w00, c10[3].mul_add(w10, c01[3].mul_add(w01, c11[3] * w11))),
    ]
}

#[inline(always)]
pub(super) unsafe fn sample_rgba8_srgb_prepared<const BGRA: bool>(
    base_ptr: *const u8,
    mw: i32,
    mh: i32,
    stride: usize,
    pow2_w: bool,
    pow2_h: bool,
    addr_u: u8,
    addr_v: u8,
    u: f32,
    v: f32,
    linear: bool,
) -> [f32; 4] {
    const INV255: f32 = 1.0 / 255.0;
    let fu = u * (mw as f32);
    let fv = v * (mh as f32);
    let decode = |p: u32| -> [f32; 4] {
        let b0 = (p & 0xFF) as usize;
        let b1 = ((p >> 8) & 0xFF) as usize;
        let b2 = ((p >> 16) & 0xFF) as usize;
        let a = (p >> 24) as f32 * INV255;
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
    };
    if !linear {
        let x = wrap_fast_2d(fast_floor_i32(fu), mw, pow2_w, addr_u);
        let y = wrap_fast_2d(fast_floor_i32(fv), mh, pow2_h, addr_v);
        let p = core::ptr::read_unaligned(
            base_ptr.add((y as usize) * stride + (x as usize) * 4) as *const u32
        );
        return decode(p);
    }
    let su = fu - 0.5;
    let sv = fv - 0.5;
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
    let row0 = base_ptr.add((y0 as usize) * stride);
    let row1 = base_ptr.add((y1 as usize) * stride);
    let c00 = decode(core::ptr::read_unaligned(
        row0.add((x0 as usize) * 4) as *const u32
    ));
    let c10 = decode(core::ptr::read_unaligned(
        row0.add((x1 as usize) * 4) as *const u32
    ));
    let c01 = decode(core::ptr::read_unaligned(
        row1.add((x0 as usize) * 4) as *const u32
    ));
    let c11 = decode(core::ptr::read_unaligned(
        row1.add((x1 as usize) * 4) as *const u32
    ));
    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;
    [
        c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11,
        c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11,
        c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11,
        c00[3] * w00 + c10[3] * w10 + c01[3] * w01 + c11[3] * w11,
    ]
}

#[cfg(test)]
mod tests {
    use super::encode_ufloat_n;

    #[test]
    fn border_color_4444_opaque_black_custom_and_swizzle() {
        use super::border_color_for_image;
        use crate::abi::{DescriptorImageBinding, DescriptorSamplerBinding};

        // (format, packed bits for RGBA nibbles r=15, g=8, b=4, a=2)
        let cases = [
            (super::super::VK_FORMAT_R4G4B4A4_UNORM_PACK16, 0xF842u16),
            (super::super::VK_FORMAT_B4G4R4A4_UNORM_PACK16, 0x48F2u16),
            (super::super::VK_FORMAT_A4R4G4B4_UNORM_PACK16, 0x2F84u16),
            (super::super::VK_FORMAT_A4B4G4R4_UNORM_PACK16, 0x248Fu16),
        ];
        for (format, packed) in cases {
            // Round-trip: write then read returns the same RGBA nibbles and
            // the exact packed layout for this channel order.
            let mut texel = [0u8; 2];
            let write = super::resolve_texel_write_fn(format);
            let read = super::resolve_texel_read_fn(format);
            unsafe {
                write(
                    texel.as_mut_ptr(),
                    [1.0, 8.0 / 15.0, 4.0 / 15.0, 2.0 / 15.0],
                );
            }
            assert_eq!(u16::from_le_bytes(texel), packed, "format {format}");
            let got = unsafe { read(texel.as_ptr()) };
            for (got, want) in got.iter().zip([1.0, 8.0 / 15.0, 4.0 / 15.0, 2.0 / 15.0]) {
                assert!(
                    (got - want).abs() < 1e-6,
                    "format {format}: {got} != {want}"
                );
            }

            // Opaque black border: alpha stays in alpha, first channel stays
            // zero, for every 4444 channel order (no first/alpha swap).
            let img = DescriptorImageBinding {
                format,
                ..Default::default()
            };
            let samp = DescriptorSamplerBinding {
                border_color: 2, // VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK
                ..Default::default()
            };
            assert_eq!(
                border_color_for_image(&img, &samp),
                [0.0, 0.0, 0.0, 1.0],
                "format {format}"
            );

            // Custom float border with an identity view returns the color as
            // given; a BGRA view swizzle (5, 4, 3, 6) then remaps it once.
            let samp = DescriptorSamplerBinding {
                border_color: 1_000_287_003, // VK_BORDER_COLOR_FLOAT_CUSTOM_EXT
                custom_border: [
                    1.0f32.to_bits(),
                    0.5f32.to_bits(),
                    0.25f32.to_bits(),
                    0.75f32.to_bits(),
                ],
                ..Default::default()
            };
            assert_eq!(
                border_color_for_image(&img, &samp),
                [1.0, 0.5, 0.25, 0.75],
                "format {format}"
            );
            let img = DescriptorImageBinding {
                format,
                swizzle: [5, 4, 3, 6],
                ..Default::default()
            };
            assert_eq!(
                border_color_for_image(&img, &samp),
                [0.25, 0.5, 1.0, 0.75],
                "format {format}"
            );

            // Opaque black under an AAAA view swizzle replicates alpha; this
            // only holds if alpha was in the alpha channel before swizzling.
            let img = DescriptorImageBinding {
                format,
                swizzle: [6, 6, 6, 6],
                ..Default::default()
            };
            let samp = DescriptorSamplerBinding {
                border_color: 2,
                ..Default::default()
            };
            assert_eq!(
                border_color_for_image(&img, &samp),
                [1.0, 1.0, 1.0, 1.0],
                "format {format}"
            );
        }

        // Differential quad-sampler check: pin that fast-path selectors route
        // 4444 border sampling and gather (including `border_swizzle_enable = 1`)
        // through `border_color_for_image` without channel/alpha swaps.
        for format in [
            super::super::VK_FORMAT_R4G4B4A4_UNORM_PACK16,
            super::super::VK_FORMAT_B4G4R4A4_UNORM_PACK16,
        ] {
            let mut texels = [0xFFFFu16; 4];
            for (swizzle, border_color, border_swizzle_enable, border_swizzle) in [
                ([0u8; 4], 2u32, 0u8, [0u8; 4]),     // OPAQUE_BLACK, identity swizzle
                ([6, 6, 6, 6], 2u32, 0u8, [0u8; 4]), // OPAQUE_BLACK, AAAA swizzle
                ([5, 4, 3, 6], 2u32, 1u8, [5, 4, 3, 6]), // OPAQUE_BLACK, BGRA + border_swizzle_enable
                (
                    [5, 4, 3, 6],
                    1_000_287_003u32, // FLOAT_CUSTOM_EXT, BGRA + border_swizzle_enable
                    1u8,
                    [5, 4, 3, 6],
                ),
            ] {
                let mut desc = Box::new(crate::abi::DescriptorTable::default());
                let mut img = DescriptorImageBinding {
                    ptr: texels.as_mut_ptr().cast(),
                    size: core::mem::size_of_val(&texels) as u64,
                    width: 2,
                    height: 2,
                    depth: 1,
                    mip_count: 1,
                    layer_count: 1,
                    format,
                    bpp: 2,
                    samples: 1,
                    view_type: 1, // VK_IMAGE_VIEW_TYPE_2D
                    swizzle,
                    fmt_codec_id: super::resolve_fmt_codec_id(format, 0),
                    ..Default::default()
                };
                img.mip0_stride = 4;
                let samp = DescriptorSamplerBinding {
                    min_filter: 0,
                    mag_filter: 0,
                    mipmap_mode: 0,
                    address_u: 3, // VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
                    address_v: 3,
                    address_w: 3,
                    border_color,
                    custom_border: [
                        0.25f32.to_bits(),
                        0.5f32.to_bits(),
                        0.75f32.to_bits(),
                        1.0f32.to_bits(),
                    ],
                    border_swizzle_enable,
                    border_swizzle,
                    ..Default::default()
                };
                let want = border_color_for_image(&img, &samp);
                desc.images[0][0] = img;
                desc.samplers[0][0] = samp;

                // Out-of-bounds UV (-1.0, -1.0) hits border color on all 4 lanes.
                let u4 = [-1.0f32; 4];
                let v4 = [-1.0f32; 4];
                let mut out_sample = [f32::NAN; 16];
                super::super::scalar_ops::vrooom_sample_2d_quad(
                    &*desc,
                    0,
                    0,
                    u4.as_ptr(),
                    v4.as_ptr(),
                    core::ptr::null(),
                    0,
                    out_sample.as_mut_ptr(),
                );
                for ch in 0..4 {
                    for lane in 0..4 {
                        assert_eq!(
                            out_sample[ch * 4 + lane],
                            want[ch],
                            "sample_2d_quad format={format} swiz={swizzle:?} bc={border_color} bse={border_swizzle_enable} ch={ch} lane={lane}"
                        );
                    }
                }
                for comp in 0..4u32 {
                    let mut out_gather = [f32::NAN; 16];
                    super::super::scalar_ops::vrooom_image_gather_quad(
                        &*desc,
                        0,
                        0,
                        u4.as_ptr(),
                        v4.as_ptr(),
                        core::ptr::null(),
                        comp << 12,
                        out_gather.as_mut_ptr(),
                    );
                    for tap in 0..4 {
                        for lane in 0..4 {
                            assert_eq!(
                                out_gather[tap * 4 + lane],
                                want[comp as usize],
                                "gather_quad format={format} swiz={swizzle:?} bc={border_color} bse={border_swizzle_enable} comp={comp} tap={tap} lane={lane}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn encode_ufloat_n_saturates_finite_overflow() {
        // 11-bit (6 mantissa bits): max finite is 65024.0 (0x7BF), +Inf is 0x7C0.
        // 10-bit (5 mantissa bits): max finite is 64512.0 (0x3DF), +Inf is 0x3E0.
        // Finite values above max finite must saturate instead of overflowing to +Inf.
        assert_eq!(encode_ufloat_n(65024.0, 6), 0x7BF);
        assert_eq!(encode_ufloat_n(65519.0, 6), 0x7BF);
        assert_eq!(encode_ufloat_n(65520.0, 6), 0x7BF);
        assert_eq!(encode_ufloat_n(100000.0, 6), 0x7BF);
        assert_eq!(encode_ufloat_n(1e30, 6), 0x7BF);
        assert_eq!(encode_ufloat_n(f32::INFINITY, 6), 0x7C0);
        assert_eq!(encode_ufloat_n(f32::NAN, 6), 0x7E0);
        assert_eq!(encode_ufloat_n(f32::from_bits(0xFFC0_0000), 6), 0x7E0);
        assert_eq!(encode_ufloat_n(-1.0, 6), 0);
        assert_eq!(encode_ufloat_n(f32::NEG_INFINITY, 6), 0);
        assert_eq!(encode_ufloat_n(-0.0, 6), 0);
        assert_eq!(encode_ufloat_n(0.0, 6), 0);
        assert_eq!(encode_ufloat_n(1.0, 6), 0x3C0);

        assert_eq!(encode_ufloat_n(64512.0, 5), 0x3DF);
        assert_eq!(encode_ufloat_n(65519.0, 5), 0x3DF);
        assert_eq!(encode_ufloat_n(65520.0, 5), 0x3DF);
        assert_eq!(encode_ufloat_n(100000.0, 5), 0x3DF);
        assert_eq!(encode_ufloat_n(1e30, 5), 0x3DF);
        assert_eq!(encode_ufloat_n(f32::INFINITY, 5), 0x3E0);
        assert_eq!(encode_ufloat_n(f32::NAN, 5), 0x3F0);
        assert_eq!(encode_ufloat_n(f32::from_bits(0xFFC0_0000), 5), 0x3F0);
        assert_eq!(encode_ufloat_n(-1.0, 5), 0);
        assert_eq!(encode_ufloat_n(f32::NEG_INFINITY, 5), 0);
        assert_eq!(encode_ufloat_n(1.0, 5), 0x1E0);
    }
}
