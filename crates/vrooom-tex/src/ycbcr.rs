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

//! Software Vulkan Sampler Y'CbCr Conversion & Multi-Plane / Packed-422 Sampling
//! (Vulkan Specification §16.3.6).
//!
//! Supports:
//! - `VK_FORMAT_G8B8G8R8_422_UNORM` (1000156000)
//! - `VK_FORMAT_B8G8R8G8_422_UNORM` (1000156001)
//! - `VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM` (1000156002)
//! - `VK_FORMAT_G8_B8R8_2PLANE_420_UNORM` (1000156003)
//! - `VK_FORMAT_G8_B8_R8_3PLANE_422_UNORM` (1000156004)
//! - `VK_FORMAT_G8_B8R8_2PLANE_422_UNORM` (1000156005)
//! - `VK_FORMAT_G8_B8_R8_3PLANE_444_UNORM` (1000156006)
//! - Plus arbitrary single-plane formats sampled with an attached `VkSamplerYcbcrConversion`.

use crate::abi::{
    DescriptorImageBinding, DescriptorSamplerBinding, IMG_LAYOUT_YCBCR_MULTIPLANE,
    IMG_LAYOUT_YCBCR_PACKED422,
};

pub const VK_FORMAT_G8B8G8R8_422_UNORM: u32 = 1000156000;
pub const VK_FORMAT_B8G8R8G8_422_UNORM: u32 = 1000156001;
pub const VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM: u32 = 1000156002;
pub const VK_FORMAT_G8_B8R8_2PLANE_420_UNORM: u32 = 1000156003;
pub const VK_FORMAT_G8_B8_R8_3PLANE_422_UNORM: u32 = 1000156004;
pub const VK_FORMAT_G8_B8R8_2PLANE_422_UNORM: u32 = 1000156005;
pub const VK_FORMAT_G8_B8_R8_3PLANE_444_UNORM: u32 = 1000156006;
pub const VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16: u32 = 1000156013;

const VK_SAMPLER_YCBCR_MODEL_RGB_IDENTITY: u8 = 0;
const VK_SAMPLER_YCBCR_MODEL_YCBCR_IDENTITY: u8 = 1;
const VK_SAMPLER_YCBCR_MODEL_YCBCR_709: u8 = 2;
const VK_SAMPLER_YCBCR_MODEL_YCBCR_601: u8 = 3;
const VK_SAMPLER_YCBCR_MODEL_YCBCR_2020: u8 = 4;

const VK_SAMPLER_YCBCR_RANGE_ITU_FULL: u8 = 0;
const VK_CHROMA_LOCATION_COSITED_EVEN: u8 = 0;
const VK_FILTER_LINEAR: u8 = 1;

#[inline]
pub const fn is_supported_ycbcr_format(fmt: u32) -> bool {
    (fmt >= VK_FORMAT_G8B8G8R8_422_UNORM && fmt <= VK_FORMAT_G8_B8_R8_3PLANE_444_UNORM)
        || fmt == VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16
}

#[inline]
pub const fn ycbcr_plane_count(fmt: u32) -> u8 {
    match fmt {
        VK_FORMAT_G8_B8R8_2PLANE_420_UNORM
        | VK_FORMAT_G8_B8R8_2PLANE_422_UNORM
        | VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16 => 2,
        VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM
        | VK_FORMAT_G8_B8_R8_3PLANE_422_UNORM
        | VK_FORMAT_G8_B8_R8_3PLANE_444_UNORM => 3,
        _ => 1,
    }
}

/// Returns `(chroma_div_x, chroma_div_y)` (`1` or `2`).
#[inline]
pub const fn ycbcr_chroma_div(fmt: u32) -> (u8, u8) {
    match fmt {
        VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM
        | VK_FORMAT_G8_B8R8_2PLANE_420_UNORM
        | VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16 => (2, 2),
        VK_FORMAT_G8B8G8R8_422_UNORM
        | VK_FORMAT_B8G8R8G8_422_UNORM
        | VK_FORMAT_G8_B8_R8_3PLANE_422_UNORM
        | VK_FORMAT_G8_B8R8_2PLANE_422_UNORM => (2, 1),
        _ => (1, 1),
    }
}

#[inline]
fn wrap_clamp_or_mode(coord: i32, size: i32, mode: u8) -> i32 {
    if size <= 1 {
        return 0;
    }
    match mode {
        0 => coord.rem_euclid(size), // REPEAT
        1 => {
            // MIRRORED_REPEAT
            let period = size * 2;
            let m = coord.rem_euclid(period);
            if m < size {
                m
            } else {
                period - 1 - m
            }
        }
        4 => {
            // MIRROR_CLAMP_TO_EDGE
            let a = if coord < 0 { -1 - coord } else { coord };
            a.clamp(0, size - 1)
        }
        _ => coord.clamp(0, size - 1), // CLAMP_TO_EDGE (YCbCr samplers require CLAMP_TO_EDGE)
    }
}

#[inline]
fn channel_bit_depths(fmt: u32) -> [u32; 4] {
    match fmt {
        // R5G6B5 / B5G6R5
        4 | 5 => [5, 6, 5, 8],
        // R5G5B5A1 / B5G5R5A1 / A1R5G5B5 / A1B5G5R5
        6 | 7 | 8 | 1000470000 => [5, 5, 5, 1],
        // R4G4B4A4 / B4G4R4A4 / A4R4G4B4 / A4B4G4R4
        2 | 3 | 1000340000 | 1000340001 => [4, 4, 4, 4],
        // A2R10G10B10 / A2B10G10R10
        58 | 64 => [10, 10, 10, 2],
        // R16 / R16G16 / R16G16B16A16 UNORM
        70 | 77 | 91 => [16, 16, 16, 16],
        // P010 and R10X6 plane-compatible formats (10-bit values packed in upper 10 bits of 16-bit LE words)
        VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16
        | 1000156007 // VK_FORMAT_R10X6_UNORM_PACK16
        | 1000156008 // VK_FORMAT_R10X6G10X6_UNORM_2PACK16
        => [10, 10, 10, 10],
        _ => [8, 8, 8, 8],
    }
}

#[inline]
fn apply_ycbcr_swizzle(raw: [f32; 4], swz: [u8; 4]) -> [f32; 4] {
    let mut out = raw;
    for c in 0..4 {
        out[c] = match swz[c] {
            0 => raw[c],
            1 => 0.0,
            2 => 1.0,
            3 => raw[0],
            4 => raw[1],
            5 => raw[2],
            6 => raw[3],
            _ => raw[c],
        };
    }
    out
}

/// Applies Vulkan §16.3.6 Y'CbCr range expansion and color model conversion to
/// swizzled normalized `[Cr (R), Y (G), Cb (B), A]`.
#[inline]
pub fn convert_ycbcr_color(c: [f32; 4], model: u8, range: u8, bits: [u32; 4]) -> [f32; 4] {
    if model == VK_SAMPLER_YCBCR_MODEL_RGB_IDENTITY {
        return c;
    }

    // Range expansion (Vulkan spec §16.3.6):
    // Raw normalized value c_norm = c_int / (2^n - 1).
    let (cr, y, cb) = if range == VK_SAMPLER_YCBCR_RANGE_ITU_FULL {
        let expand_chroma = |v: f32, n: u32| -> f32 {
            let max_v = ((1u32 << n) - 1) as f32;
            let mid_v = (1u32 << (n - 1)) as f32;
            (v * max_v - mid_v) / max_v
        };
        (
            expand_chroma(c[0], bits[0]),
            c[1],
            expand_chroma(c[2], bits[2]),
        )
    } else {
        // ITU_NARROW
        let expand_y = |v: f32, n: u32| -> f32 {
            let max_v = ((1u32 << n) - 1) as f32;
            let shift = (1u32 << (n.saturating_sub(8))) as f32;
            (v * max_v - 16.0 * shift) / (219.0 * shift)
        };
        let expand_c = |v: f32, n: u32| -> f32 {
            let max_v = ((1u32 << n) - 1) as f32;
            let mid_v = (1u32 << (n - 1)) as f32;
            let shift = (1u32 << (n.saturating_sub(8))) as f32;
            (v * max_v - mid_v) / (224.0 * shift)
        };
        (
            expand_c(c[0], bits[0]),
            expand_y(c[1], bits[1]),
            expand_c(c[2], bits[2]),
        )
    };

    if model == VK_SAMPLER_YCBCR_MODEL_YCBCR_IDENTITY {
        return [cr, y, cb, c[3]];
    }

    let (kr, kb): (f32, f32) = match model {
        VK_SAMPLER_YCBCR_MODEL_YCBCR_709 => (0.2126, 0.0722),
        VK_SAMPLER_YCBCR_MODEL_YCBCR_601 => (0.299, 0.114),
        VK_SAMPLER_YCBCR_MODEL_YCBCR_2020 => (0.2627, 0.0593),
        _ => return [cr, y, cb, c[3]],
    };
    let kg = 1.0 - kr - kb;

    let r = y + 2.0 * (1.0 - kr) * cr;
    let b = y + 2.0 * (1.0 - kb) * cb;
    let g = y - (2.0 * kb * (1.0 - kb) / kg) * cb - (2.0 * kr * (1.0 - kr) / kg) * cr;
    [r, g, b, c[3]]
}

#[inline]
unsafe fn read_plane_u8(
    ptr: *const u8,
    size: u64,
    layer_stride: u64,
    row_stride: u32,
    layer: u32,
    x: i32,
    y: i32,
    bpp: usize,
    comp: usize,
) -> f32 {
    if ptr.is_null() {
        return 0.0;
    }
    let off = (layer as u64)
        .saturating_mul(layer_stride)
        .saturating_add((y as u64).saturating_mul(row_stride as u64))
        .saturating_add((x as u64).saturating_mul(bpp as u64))
        .saturating_add(comp as u64);
    if off >= size {
        return 0.0;
    }
    (*ptr.add(off as usize)) as f32 / 255.0
}

#[inline]
unsafe fn read_plane_u16_hi10(
    ptr: *const u8,
    size: u64,
    layer_stride: u64,
    row_stride: u32,
    layer: u32,
    x: i32,
    y: i32,
    pixel_stride: usize,
    comp_byte_off: usize,
) -> f32 {
    if ptr.is_null() {
        return 0.0;
    }
    let off = (layer as u64)
        .saturating_mul(layer_stride)
        .saturating_add((y as u64).saturating_mul(row_stride as u64))
        .saturating_add((x as u64).saturating_mul(pixel_stride as u64))
        .saturating_add(comp_byte_off as u64);
    if off.checked_add(2).is_none_or(|e| e > size) {
        return 0.0;
    }
    let lo = *ptr.add(off as usize);
    let hi = *ptr.add(off as usize + 1);
    let raw10 = u16::from_le_bytes([lo, hi]) >> 6;
    raw10 as f32 / 1023.0
}

#[inline]
unsafe fn fetch_raw_luma(
    img: &DescriptorImageBinding,
    abs_mip: usize,
    layer: u32,
    x: i32,
    y: i32,
    mw: i32,
    mh: i32,
    addr_u: u8,
    addr_v: u8,
) -> f32 {
    let wx = wrap_clamp_or_mode(x, mw, addr_u);
    let wy = wrap_clamp_or_mode(y, mh, addr_v);
    let abs_layer = (img.base_layer as u32) + layer;
    if img.layout_kind == IMG_LAYOUT_YCBCR_PACKED422 {
        let bx = wx >> 1;
        let stride = img.mip_stride(abs_mip as u32) as u64;
        let off = (abs_layer as u64)
            .saturating_mul(img.layer_stride)
            .saturating_add(img.mip_offset(abs_mip as u32))
            .saturating_add((wy as u64).saturating_mul(stride))
            .saturating_add((bx as u64) * 4);
        if img.ptr.is_null() || off.checked_add(4).is_none_or(|e| e > img.size) {
            return 0.0;
        }
        let p = img.ptr.add(off as usize);
        let byte = if img.format == VK_FORMAT_G8B8G8R8_422_UNORM {
            if (wx & 1) == 0 {
                *p
            } else {
                *p.add(2)
            }
        } else {
            if (wx & 1) == 0 {
                *p.add(1)
            } else {
                *p.add(3)
            }
        };
        byte as f32 / 255.0
    } else if img.format == VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16 {
        let pstride = if img.plane0_pixel_stride != 0 {
            img.plane0_pixel_stride as usize
        } else {
            2
        };
        read_plane_u16_hi10(
            img.ptr,
            img.size,
            img.layer_stride,
            img.mip0_stride,
            abs_layer,
            wx,
            wy,
            pstride,
            0,
        )
    } else {
        let pstride = if img.plane0_pixel_stride != 0 {
            img.plane0_pixel_stride as usize
        } else {
            1
        };
        read_plane_u8(
            img.ptr,
            img.size,
            img.layer_stride,
            img.mip0_stride,
            abs_layer,
            wx,
            wy,
            pstride,
            0,
        )
    }
}

/// Fetches raw `(Cr, Cb)` from chroma plane(s) at chroma texel `(cx, cy)`.
#[inline]
unsafe fn fetch_raw_chroma(
    img: &DescriptorImageBinding,
    abs_mip: usize,
    layer: u32,
    cx: i32,
    cy: i32,
    cw: i32,
    ch: i32,
    addr_u: u8,
    addr_v: u8,
) -> (f32, f32) {
    let wx = wrap_clamp_or_mode(cx, cw, addr_u);
    let wy = wrap_clamp_or_mode(cy, ch, addr_v);
    let abs_layer = (img.base_layer as u32) + layer;
    if img.layout_kind == IMG_LAYOUT_YCBCR_PACKED422 {
        let stride = img.mip_stride(abs_mip as u32) as u64;
        let off = (abs_layer as u64)
            .saturating_mul(img.layer_stride)
            .saturating_add(img.mip_offset(abs_mip as u32))
            .saturating_add((wy as u64).saturating_mul(stride))
            .saturating_add((wx as u64) * 4);
        if img.ptr.is_null() || off.checked_add(4).is_none_or(|e| e > img.size) {
            return (0.5, 0.5);
        }
        let p = img.ptr.add(off as usize);
        if img.format == VK_FORMAT_G8B8G8R8_422_UNORM {
            ((*p.add(3)) as f32 / 255.0, (*p.add(1)) as f32 / 255.0)
        } else {
            ((*p.add(2)) as f32 / 255.0, (*p) as f32 / 255.0)
        }
    } else if img.format == VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16 {
        let planes = (img.chroma_flags >> 2) & 0x3;
        if planes == 2 {
            let pstride = if img.plane_pixel_stride(1) != 0 {
                img.plane_pixel_stride(1) as usize
            } else {
                4
            };
            let cb = read_plane_u16_hi10(
                img.plane_ptr(0),
                img.plane_size(0),
                img.plane_layer_stride(0),
                img.plane_stride(0),
                abs_layer,
                wx,
                wy,
                pstride,
                0,
            );
            let cr = read_plane_u16_hi10(
                img.plane_ptr(0),
                img.plane_size(0),
                img.plane_layer_stride(0),
                img.plane_stride(0),
                abs_layer,
                wx,
                wy,
                pstride,
                2,
            );
            (cr, cb)
        } else {
            // 3-plane P010 descriptor (e.g. Android AHardwareBuffer_lockPlanes with
            // pixel_stride = [2, 4, 4] and distinct Cb / Cr base pointers).
            let ps_cb = if img.plane_pixel_stride(1) != 0 {
                img.plane_pixel_stride(1) as usize
            } else {
                2
            };
            let ps_cr = if img.plane_pixel_stride(2) != 0 {
                img.plane_pixel_stride(2) as usize
            } else {
                2
            };
            let cb = read_plane_u16_hi10(
                img.plane_ptr(0),
                img.plane_size(0),
                img.plane_layer_stride(0),
                img.plane_stride(0),
                abs_layer,
                wx,
                wy,
                ps_cb,
                0,
            );
            let cr = read_plane_u16_hi10(
                img.plane_ptr(1),
                img.plane_size(1),
                img.plane_layer_stride(1),
                img.plane_stride(1),
                abs_layer,
                wx,
                wy,
                ps_cr,
                0,
            );
            (cr, cb)
        }
    } else {
        let planes = (img.chroma_flags >> 2) & 0x3;
        if planes == 2 {
            // Plane 1 is B8R8 interleaved (byte 0 = Cb/B, byte 1 = Cr/R).
            let pstride = if img.plane_pixel_stride(1) != 0 {
                img.plane_pixel_stride(1) as usize
            } else {
                2
            };
            let cb = read_plane_u8(
                img.plane_ptr(0),
                img.plane_size(0),
                img.plane_layer_stride(0),
                img.plane_stride(0),
                abs_layer,
                wx,
                wy,
                pstride,
                0,
            );
            let cr = read_plane_u8(
                img.plane_ptr(0),
                img.plane_size(0),
                img.plane_layer_stride(0),
                img.plane_stride(0),
                abs_layer,
                wx,
                wy,
                pstride,
                1,
            );
            (cr, cb)
        } else {
            // Plane 1 = Cb/B, Plane 2 = Cr/R. Honor plane_pixel_strides so Android
            // AHardwareBuffer_lockPlanes semi-planar NV12/NV21 (pixel_stride = [1, 2, 2])
            // steps by 2 bytes per chroma sample instead of alternating Cb/Cr.
            let ps_cb = if img.plane_pixel_stride(1) != 0 {
                img.plane_pixel_stride(1) as usize
            } else {
                1
            };
            let ps_cr = if img.plane_pixel_stride(2) != 0 {
                img.plane_pixel_stride(2) as usize
            } else {
                1
            };
            let cb = read_plane_u8(
                img.plane_ptr(0),
                img.plane_size(0),
                img.plane_layer_stride(0),
                img.plane_stride(0),
                abs_layer,
                wx,
                wy,
                ps_cb,
                0,
            );
            let cr = read_plane_u8(
                img.plane_ptr(1),
                img.plane_size(1),
                img.plane_layer_stride(1),
                img.plane_stride(1),
                abs_layer,
                wx,
                wy,
                ps_cr,
                0,
            );
            (cr, cb)
        }
    }
}

#[inline]
unsafe fn reconstruct_chroma_explicit(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    abs_mip: usize,
    layer: u32,
    i: i32,
    j: i32,
    cw: i32,
    ch: i32,
    sub_x: bool,
    sub_y: bool,
) -> (f32, f32) {
    let addr_u = samp.address_u;
    let addr_v = samp.address_v;
    if samp.ycbcr_chroma_filter != VK_FILTER_LINEAR || (!sub_x && !sub_y) {
        let cx = if sub_x { i.div_euclid(2) } else { i };
        let cy = if sub_y { j.div_euclid(2) } else { j };
        return fetch_raw_chroma(img, abs_mip, layer, cx, cy, cw, ch, addr_u, addr_v);
    }

    let (sub_i, a) = if !sub_x {
        (i, 0.0f32)
    } else if samp.ycbcr_x_chroma_offset == VK_CHROMA_LOCATION_COSITED_EVEN {
        (i.div_euclid(2), if (i & 1) == 0 { 0.0 } else { 0.5 })
    } else {
        // MIDPOINT: luma i sits at (i + 0.5), chroma k sits at (2k + 1.0).
        // Even i=2k: between k-1 (dist 1.5 -> w=0.25) and k (dist 0.5 -> w=0.75) => a=0.75 for sub_i+1.
        // Odd i=2k+1: between k (dist 0.5 -> w=0.75) and k+1 (dist 1.5 -> w=0.25) => a=0.25 for sub_i+1.
        if (i & 1) == 0 {
            (i.div_euclid(2) - 1, 0.75)
        } else {
            (i.div_euclid(2), 0.25)
        }
    };

    if !sub_y {
        let c0 = fetch_raw_chroma(img, abs_mip, layer, sub_i, j, cw, ch, addr_u, addr_v);
        let c1 = fetch_raw_chroma(
            img,
            abs_mip,
            layer,
            sub_i.saturating_add(1),
            j,
            cw,
            ch,
            addr_u,
            addr_v,
        );
        return (c0.0 * (1.0 - a) + c1.0 * a, c0.1 * (1.0 - a) + c1.1 * a);
    }

    let (sub_j, b) = if samp.ycbcr_y_chroma_offset == VK_CHROMA_LOCATION_COSITED_EVEN {
        (j.div_euclid(2), if (j & 1) == 0 { 0.0 } else { 0.5 })
    } else if (j & 1) == 0 {
        (j.div_euclid(2) - 1, 0.75)
    } else {
        (j.div_euclid(2), 0.25)
    };

    let sub_i1 = sub_i.saturating_add(1);
    let sub_j1 = sub_j.saturating_add(1);
    let c00 = fetch_raw_chroma(img, abs_mip, layer, sub_i, sub_j, cw, ch, addr_u, addr_v);
    let c10 = fetch_raw_chroma(img, abs_mip, layer, sub_i1, sub_j, cw, ch, addr_u, addr_v);
    let c01 = fetch_raw_chroma(img, abs_mip, layer, sub_i, sub_j1, cw, ch, addr_u, addr_v);
    let c11 = fetch_raw_chroma(img, abs_mip, layer, sub_i1, sub_j1, cw, ch, addr_u, addr_v);
    let top_r = c00.0 * (1.0 - a) + c10.0 * a;
    let bot_r = c01.0 * (1.0 - a) + c11.0 * a;
    let top_b = c00.1 * (1.0 - a) + c10.1 * a;
    let bot_b = c01.1 * (1.0 - a) + c11.1 * a;
    (top_r * (1.0 - b) + bot_r * b, top_b * (1.0 - b) + bot_b * b)
}

#[inline]
unsafe fn sample_chroma_implicit(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    abs_mip: usize,
    layer: u32,
    fu: f32,
    fv: f32,
    cw: i32,
    ch: i32,
    sub_x: bool,
    sub_y: bool,
) -> (f32, f32) {
    let cu = if !sub_x {
        fu
    } else if samp.ycbcr_x_chroma_offset == VK_CHROMA_LOCATION_COSITED_EVEN {
        0.5 * (fu + 0.5)
    } else {
        0.5 * fu
    };
    let cv = if !sub_y {
        fv
    } else if samp.ycbcr_y_chroma_offset == VK_CHROMA_LOCATION_COSITED_EVEN {
        0.5 * (fv + 0.5)
    } else {
        0.5 * fv
    };
    let addr_u = samp.address_u;
    let addr_v = samp.address_v;
    if samp.ycbcr_chroma_filter != VK_FILTER_LINEAR {
        let cx = cu.floor() as i32;
        let cy = cv.floor() as i32;
        return fetch_raw_chroma(img, abs_mip, layer, cx, cy, cw, ch, addr_u, addr_v);
    }
    let su = cu - 0.5;
    let sv = cv - 0.5;
    let flu = su.floor();
    let flv = sv.floor();
    let x0 = flu as i32;
    let y0 = flv as i32;
    let fx = crate::texture::bilinear_frac(su, flu);
    let fy = crate::texture::bilinear_frac(sv, flv);
    let x1 = x0.saturating_add(1);
    let y1 = y0.saturating_add(1);
    let c00 = fetch_raw_chroma(img, abs_mip, layer, x0, y0, cw, ch, addr_u, addr_v);
    let c10 = fetch_raw_chroma(img, abs_mip, layer, x1, y0, cw, ch, addr_u, addr_v);
    let c01 = fetch_raw_chroma(img, abs_mip, layer, x0, y1, cw, ch, addr_u, addr_v);
    let c11 = fetch_raw_chroma(img, abs_mip, layer, x1, y1, cw, ch, addr_u, addr_v);
    let top_r = c00.0 * (1.0 - fx) + c10.0 * fx;
    let bot_r = c01.0 * (1.0 - fx) + c11.0 * fx;
    let top_b = c00.1 * (1.0 - fx) + c10.1 * fx;
    let bot_b = c01.1 * (1.0 - fx) + c11.1 * fx;
    (
        top_r * (1.0 - fy) + bot_r * fy,
        top_b * (1.0 - fy) + bot_b * fy,
    )
}

/// Samples a 2D / 2DArray image with Y'CbCr chroma reconstruction and color model conversion.
#[allow(clippy::too_many_arguments)]
pub unsafe fn sample_ycbcr_2d(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    mip: u32,
    layer: u32,
    u: f32,
    v: f32,
    ox: i32,
    oy: i32,
    linear: bool,
    fallback_single_plane: impl Fn(i32, i32) -> [f32; 4],
) -> [f32; 4] {
    let abs_mip = (img.base_mip as u32 + mip).min(15);
    let mw = ((img.width >> abs_mip).max(1)) as i32;
    let mh = ((img.height >> abs_mip).max(1)) as i32;
    let fu = if samp.unnormalized != 0 {
        u + ox as f32
    } else {
        u * mw as f32 + ox as f32
    };
    let fv = if samp.unnormalized != 0 {
        v + oy as f32
    } else {
        v * mh as f32 + oy as f32
    };

    let bits = channel_bit_depths(img.format);
    let is_ycbcr_layout = img.layout_kind == IMG_LAYOUT_YCBCR_MULTIPLANE
        || img.layout_kind == IMG_LAYOUT_YCBCR_PACKED422;

    if !is_ycbcr_layout {
        // Single-plane non-subsampled format with VkSamplerYcbcrConversion attached!
        let sample_texel = |ix: i32, iy: i32| -> [f32; 4] {
            let raw = fallback_single_plane(ix, iy);
            let swz = apply_ycbcr_swizzle(raw, samp.ycbcr_components);
            convert_ycbcr_color(swz, samp.ycbcr_model, samp.ycbcr_range, bits)
        };
        if !linear {
            return sample_texel(fu.floor() as i32, fv.floor() as i32);
        }
        let su = fu - 0.5;
        let sv = fv - 0.5;
        let flu = su.floor();
        let flv = sv.floor();
        let x0 = flu as i32;
        let y0 = flv as i32;
        let fx = crate::texture::bilinear_frac(su, flu);
        let fy = crate::texture::bilinear_frac(sv, flv);
        let x1 = x0.saturating_add(1);
        let y1 = y0.saturating_add(1);
        let c00 = sample_texel(x0, y0);
        let c10 = sample_texel(x1, y0);
        let c01 = sample_texel(x0, y1);
        let c11 = sample_texel(x1, y1);
        let mut out = [0.0f32; 4];
        for k in 0..4 {
            let top = c00[k] * (1.0 - fx) + c10[k] * fx;
            let bot = c01[k] * (1.0 - fx) + c11[k] * fx;
            out[k] = top * (1.0 - fy) + bot * fy;
        }
        return out;
    }

    let sub_x = (img.chroma_flags & 1) != 0;
    let sub_y = (img.chroma_flags & 2) != 0;
    let cw = if sub_x { (mw + 1) >> 1 } else { mw };
    let ch = if sub_y { (mh + 1) >> 1 } else { mh };

    let use_explicit = samp.ycbcr_force_explicit != 0 || (!sub_x && !sub_y);

    let abs_mip_idx = abs_mip as usize;
    if use_explicit {
        let fetch_explicit = |ix: i32, iy: i32| -> [f32; 4] {
            let y = fetch_raw_luma(
                img,
                abs_mip_idx,
                layer,
                ix,
                iy,
                mw,
                mh,
                samp.address_u,
                samp.address_v,
            );
            let (cr, cb) = reconstruct_chroma_explicit(
                img,
                samp,
                abs_mip_idx,
                layer,
                ix,
                iy,
                cw,
                ch,
                sub_x,
                sub_y,
            );
            let raw = [cr, y, cb, 1.0];
            let swz = apply_ycbcr_swizzle(raw, samp.ycbcr_components);
            convert_ycbcr_color(swz, samp.ycbcr_model, samp.ycbcr_range, bits)
        };
        if !linear {
            return fetch_explicit(fu.floor() as i32, fv.floor() as i32);
        }
        let su = fu - 0.5;
        let sv = fv - 0.5;
        let flu = su.floor();
        let flv = sv.floor();
        let x0 = flu as i32;
        let y0 = flv as i32;
        let fx = crate::texture::bilinear_frac(su, flu);
        let fy = crate::texture::bilinear_frac(sv, flv);
        let x1 = x0.saturating_add(1);
        let y1 = y0.saturating_add(1);
        let c00 = fetch_explicit(x0, y0);
        let c10 = fetch_explicit(x1, y0);
        let c01 = fetch_explicit(x0, y1);
        let c11 = fetch_explicit(x1, y1);
        let mut out = [0.0f32; 4];
        for k in 0..4 {
            let top = c00[k] * (1.0 - fx) + c10[k] * fx;
            let bot = c01[k] * (1.0 - fx) + c11[k] * fx;
            out[k] = top * (1.0 - fy) + bot * fy;
        }
        out
    } else {
        // Implicit chroma reconstruction: filter luma at (fu, fv), filter chroma at implicit (cu, cv).
        let y = if !linear {
            fetch_raw_luma(
                img,
                abs_mip_idx,
                layer,
                fu.floor() as i32,
                fv.floor() as i32,
                mw,
                mh,
                samp.address_u,
                samp.address_v,
            )
        } else {
            let su = fu - 0.5;
            let sv = fv - 0.5;
            let flu = su.floor();
            let flv = sv.floor();
            let x0 = flu as i32;
            let y0 = flv as i32;
            let fx = crate::texture::bilinear_frac(su, flu);
            let fy = crate::texture::bilinear_frac(sv, flv);
            let x1 = x0.saturating_add(1);
            let y1 = y0.saturating_add(1);
            let y00 = fetch_raw_luma(
                img,
                abs_mip_idx,
                layer,
                x0,
                y0,
                mw,
                mh,
                samp.address_u,
                samp.address_v,
            );
            let y10 = fetch_raw_luma(
                img,
                abs_mip_idx,
                layer,
                x1,
                y0,
                mw,
                mh,
                samp.address_u,
                samp.address_v,
            );
            let y01 = fetch_raw_luma(
                img,
                abs_mip_idx,
                layer,
                x0,
                y1,
                mw,
                mh,
                samp.address_u,
                samp.address_v,
            );
            let y11 = fetch_raw_luma(
                img,
                abs_mip_idx,
                layer,
                x1,
                y1,
                mw,
                mh,
                samp.address_u,
                samp.address_v,
            );
            let top = y00 * (1.0 - fx) + y10 * fx;
            let bot = y01 * (1.0 - fx) + y11 * fx;
            top * (1.0 - fy) + bot * fy
        };
        let (cr, cb) =
            sample_chroma_implicit(img, samp, abs_mip_idx, layer, fu, fv, cw, ch, sub_x, sub_y);
        let raw = [cr, y, cb, 1.0];
        let swz = apply_ycbcr_swizzle(raw, samp.ycbcr_components);
        convert_ycbcr_color(swz, samp.ycbcr_model, samp.ycbcr_range, bits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ycbcr_bt709_narrow_black_white_and_neutral() {
        // ITU_NARROW black: Y=16/255, Cb=128/255, Cr=128/255 -> RGB=(0,0,0)
        let black = convert_ycbcr_color(
            [128.0 / 255.0, 16.0 / 255.0, 128.0 / 255.0, 1.0],
            VK_SAMPLER_YCBCR_MODEL_YCBCR_709,
            1, // ITU_NARROW
            [8, 8, 8, 8],
        );
        assert!(black[0].abs() < 1e-5 && black[1].abs() < 1e-5 && black[2].abs() < 1e-5);

        // ITU_NARROW white: Y=235/255, Cb=128/255, Cr=128/255 -> RGB=(1,1,1)
        let white = convert_ycbcr_color(
            [128.0 / 255.0, 235.0 / 255.0, 128.0 / 255.0, 1.0],
            VK_SAMPLER_YCBCR_MODEL_YCBCR_709,
            1,
            [8, 8, 8, 8],
        );
        assert!(
            (white[0] - 1.0).abs() < 1e-5
                && (white[1] - 1.0).abs() < 1e-5
                && (white[2] - 1.0).abs() < 1e-5
        );
    }

    #[test]
    fn v5_21_ahb_semiplanar_nv12_pixel_strides_and_p010_sampling() {
        // 1. Android AHardwareBuffer_lockPlanes for Y8CB8CR8_420 returns 3 planes with
        // pixel_stride = [1, 2, 2] over an interleaved NV12 UV plane (Cb at +0, Cr at +1).
        let y_plane: [u8; 8] = [100, 100, 200, 200, 100, 100, 200, 200]; // 4x2
        let mut uv_interleaved: [u8; 4] = [30, 210, 60, 240]; // 2x1 chroma: (Cb=30,Cr=210), (Cb=60,Cr=240)
        let mut img_nv12 = DescriptorImageBinding::default();
        img_nv12.ptr = y_plane.as_ptr() as *mut u8;
        img_nv12.size = y_plane.len() as u64;
        img_nv12.width = 4;
        img_nv12.height = 2;
        img_nv12.format = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
        img_nv12.layout_kind = IMG_LAYOUT_YCBCR_MULTIPLANE;
        img_nv12.chroma_flags = 1 | 2 | (3 << 2); // 4:2:0, 3 AHB lockPlanes
        img_nv12.mip0_stride = 4;
        img_nv12.layer_stride = 8;
        img_nv12.set_ycbcr_planes(
            [uv_interleaved.as_mut_ptr(), unsafe {
                uv_interleaved.as_mut_ptr().add(1)
            }],
            [4, 3],
            [4, 4],
            [4, 4],
            [1, 2, 2],
        );

        let mut samp = DescriptorSamplerBinding::default();
        samp.unnormalized = 1;
        samp.ycbcr_model = VK_SAMPLER_YCBCR_MODEL_RGB_IDENTITY; // return raw [Cr, Y, Cb, 1]
        samp.ycbcr_range = VK_SAMPLER_YCBCR_RANGE_ITU_FULL;

        let p0 = unsafe {
            sample_ycbcr_2d(&img_nv12, &samp, 0, 0, 0.5, 0.5, 0, 0, false, |_, _| {
                [0.0; 4]
            })
        };
        let p1 = unsafe {
            sample_ycbcr_2d(&img_nv12, &samp, 0, 0, 2.5, 0.5, 0, 0, false, |_, _| {
                [0.0; 4]
            })
        };
        assert!(
            (p0[0] - 210.0 / 255.0).abs() < 1e-5,
            "chroma 0 Cr mismatch: {p0:?}"
        );
        assert!(
            (p0[1] - 100.0 / 255.0).abs() < 1e-5,
            "chroma 0 Y mismatch: {p0:?}"
        );
        assert!(
            (p0[2] - 30.0 / 255.0).abs() < 1e-5,
            "chroma 0 Cb mismatch: {p0:?}"
        );
        assert!(
            (p1[0] - 240.0 / 255.0).abs() < 1e-5,
            "chroma 1 Cr mismatch (must not alternate/stretch): {p1:?}"
        );
        assert!(
            (p1[1] - 200.0 / 255.0).abs() < 1e-5,
            "chroma 1 Y mismatch: {p1:?}"
        );
        assert!(
            (p1[2] - 60.0 / 255.0).abs() < 1e-5,
            "chroma 1 Cb mismatch (must not alternate/stretch): {p1:?}"
        );

        // 2. 16-bit LE P010 (upper 10 bits = val10 << 6): test both 2-plane and 3-plane AHB layouts.
        let mut y_p010 = Vec::new();
        for &v10 in &[64u16, 64, 940, 940, 64, 64, 940, 940] {
            y_p010.extend_from_slice(&(v10 << 6).to_le_bytes());
        }
        let mut uv_p010 = Vec::new();
        // chroma 0: Cb=512, Cr=512 (neutral); chroma 1: Cb=256, Cr=768
        for &v10 in &[512u16, 512, 256, 768] {
            uv_p010.extend_from_slice(&(v10 << 6).to_le_bytes());
        }
        for planes in [2u8, 3u8] {
            let mut img_p010 = DescriptorImageBinding::default();
            img_p010.ptr = y_p010.as_mut_ptr();
            img_p010.size = y_p010.len() as u64;
            img_p010.width = 4;
            img_p010.height = 2;
            img_p010.format = VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16;
            img_p010.layout_kind = IMG_LAYOUT_YCBCR_MULTIPLANE;
            img_p010.chroma_flags = 1 | 2 | (planes << 2);
            img_p010.mip0_stride = 8; // 4 * 2B
            img_p010.layer_stride = 16;
            img_p010.set_ycbcr_planes(
                if planes == 2 {
                    [uv_p010.as_mut_ptr(), core::ptr::null_mut()]
                } else {
                    [uv_p010.as_mut_ptr(), unsafe { uv_p010.as_mut_ptr().add(2) }]
                },
                if planes == 2 { [8, 0] } else { [8, 6] },
                [8, 8],
                [8, 8],
                if planes == 2 { [2, 4, 0] } else { [2, 4, 4] },
            );

            // Raw identity check on chroma 1 (Y=940, Cb=256, Cr=768 in 10-bit).
            samp.ycbcr_model = VK_SAMPLER_YCBCR_MODEL_RGB_IDENTITY;
            let raw1 = unsafe {
                sample_ycbcr_2d(&img_p010, &samp, 0, 0, 2.5, 0.5, 0, 0, false, |_, _| {
                    [0.0; 4]
                })
            };
            assert!(
                (raw1[0] - 768.0 / 1023.0).abs() < 1e-4,
                "P010 planes={planes} Cr: {raw1:?}"
            );
            assert!(
                (raw1[1] - 940.0 / 1023.0).abs() < 1e-4,
                "P010 planes={planes} Y: {raw1:?}"
            );
            assert!(
                (raw1[2] - 256.0 / 1023.0).abs() < 1e-4,
                "P010 planes={planes} Cb: {raw1:?}"
            );

            // ITU_NARROW BT.709 black (Y=64, Cb=512, Cr=512 in 10-bit -> RGB=(0,0,0)).
            samp.ycbcr_model = VK_SAMPLER_YCBCR_MODEL_YCBCR_709;
            samp.ycbcr_range = 1; // ITU_NARROW
            let blk = unsafe {
                sample_ycbcr_2d(&img_p010, &samp, 0, 0, 0.5, 0.5, 0, 0, false, |_, _| {
                    [0.0; 4]
                })
            };
            assert!(
                blk[0].abs() < 1e-4 && blk[1].abs() < 1e-4 && blk[2].abs() < 1e-4,
                "P010 planes={planes} ITU_NARROW black mismatch: {blk:?}"
            );
        }
    }

    #[test]
    fn packed_422_ycbcr_samples_mip1_offset_and_stride() {
        // 4x2 mip0 (stride 64, size 128) + 2x1 mip1 at offset 128 (stride 64).
        let mut buf = vec![0u8; 192];
        // Fill mip0 with G=20, B=30, G1=20, R=40.
        for row in 0..2 {
            for bx in 0..2 {
                let o = row * 64 + bx * 4;
                buf[o..o + 4].copy_from_slice(&[20, 30, 20, 40]);
            }
        }
        // Fill mip1 (2x1 = 1 block at offset 128) with G0=200, B=100, G1=220, R=150.
        buf[128..132].copy_from_slice(&[200, 100, 220, 150]);

        let mut img = DescriptorImageBinding::default();
        img.ptr = buf.as_mut_ptr();
        img.size = buf.len() as u64;
        img.width = 4;
        img.height = 2;
        img.format = VK_FORMAT_G8B8G8R8_422_UNORM;
        img.layout_kind = IMG_LAYOUT_YCBCR_PACKED422;
        img.chroma_flags = 1; // sub_x only
        img.mip_count = 2;
        img.block_w = 2;
        img.block_h = 1;
        img.bpp = 4;
        img.mip0_stride = 64;
        img.set_mip_offset(1, 128);
        img.layer_stride = 192;

        let mut samp = DescriptorSamplerBinding::default();
        samp.unnormalized = 1;
        samp.ycbcr_model = VK_SAMPLER_YCBCR_MODEL_RGB_IDENTITY;
        samp.ycbcr_force_explicit = 1;

        let m1_p0 =
            unsafe { sample_ycbcr_2d(&img, &samp, 1, 0, 0.5, 0.5, 0, 0, false, |_, _| [0.0; 4]) };
        let m1_p1 =
            unsafe { sample_ycbcr_2d(&img, &samp, 1, 0, 1.5, 0.5, 0, 0, false, |_, _| [0.0; 4]) };
        assert!(
            (m1_p0[0] - 150.0 / 255.0).abs() < 1e-4,
            "mip1 Cr: {m1_p0:?}"
        );
        assert!(
            (m1_p0[1] - 200.0 / 255.0).abs() < 1e-4,
            "mip1 Y0: {m1_p0:?}"
        );
        assert!(
            (m1_p0[2] - 100.0 / 255.0).abs() < 1e-4,
            "mip1 Cb: {m1_p0:?}"
        );
        assert!(
            (m1_p1[1] - 220.0 / 255.0).abs() < 1e-4,
            "mip1 Y1: {m1_p1:?}"
        );
    }
}
