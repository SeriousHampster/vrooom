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

//! Software BC1–BC7 (S3TC / RGTC / BPTC) 4×4 block texture decoders
//! (Khronos Data Format Specification §17).
//!
//! Supports all 16 Vulkan `textureCompressionBC` formats:
//! - `VK_FORMAT_BC1_RGB_UNORM_BLOCK` (131) / `_SRGB_BLOCK` (132)
//! - `VK_FORMAT_BC1_RGBA_UNORM_BLOCK` (133) / `_SRGB_BLOCK` (134)
//! - `VK_FORMAT_BC2_UNORM_BLOCK` (135) / `_SRGB_BLOCK` (136)
//! - `VK_FORMAT_BC3_UNORM_BLOCK` (137) / `_SRGB_BLOCK` (138)
//! - `VK_FORMAT_BC4_UNORM_BLOCK` (139) / `_SNORM_BLOCK` (140)
//! - `VK_FORMAT_BC5_UNORM_BLOCK` (141) / `_SNORM_BLOCK` (142)
//! - `VK_FORMAT_BC6H_UFLOAT_BLOCK` (143) / `_SFLOAT_BLOCK` (144)
//! - `VK_FORMAT_BC7_UNORM_BLOCK` (145) / `_SRGB_BLOCK` (146)

use std::cell::UnsafeCell;

use crate::texture::{f16_to_f32_bits, srgb_u8_to_linear};

pub const VK_FORMAT_BC1_RGB_UNORM_BLOCK: u32 = 131;
pub const VK_FORMAT_BC1_RGB_SRGB_BLOCK: u32 = 132;
pub const VK_FORMAT_BC1_RGBA_UNORM_BLOCK: u32 = 133;
pub const VK_FORMAT_BC1_RGBA_SRGB_BLOCK: u32 = 134;
pub const VK_FORMAT_BC2_UNORM_BLOCK: u32 = 135;
pub const VK_FORMAT_BC2_SRGB_BLOCK: u32 = 136;
pub const VK_FORMAT_BC3_UNORM_BLOCK: u32 = 137;
pub const VK_FORMAT_BC3_SRGB_BLOCK: u32 = 138;
pub const VK_FORMAT_BC4_UNORM_BLOCK: u32 = 139;
pub const VK_FORMAT_BC4_SNORM_BLOCK: u32 = 140;
pub const VK_FORMAT_BC5_UNORM_BLOCK: u32 = 141;
pub const VK_FORMAT_BC5_SNORM_BLOCK: u32 = 142;
pub const VK_FORMAT_BC6H_UFLOAT_BLOCK: u32 = 143;
pub const VK_FORMAT_BC6H_SFLOAT_BLOCK: u32 = 144;
pub const VK_FORMAT_BC7_UNORM_BLOCK: u32 = 145;
pub const VK_FORMAT_BC7_SRGB_BLOCK: u32 = 146;

#[inline]
pub const fn is_bc_format(fmt: u32) -> bool {
    fmt >= VK_FORMAT_BC1_RGB_UNORM_BLOCK && fmt <= VK_FORMAT_BC7_SRGB_BLOCK
}

#[inline]
pub const fn bc_block_bytes(fmt: u32) -> u32 {
    match fmt {
        VK_FORMAT_BC1_RGB_UNORM_BLOCK
        | VK_FORMAT_BC1_RGB_SRGB_BLOCK
        | VK_FORMAT_BC1_RGBA_UNORM_BLOCK
        | VK_FORMAT_BC1_RGBA_SRGB_BLOCK
        | VK_FORMAT_BC4_UNORM_BLOCK
        | VK_FORMAT_BC4_SNORM_BLOCK => 8,
        _ => 16,
    }
}

/// True for 8-bit RGBA BC formats (BC1/BC2/BC3/BC7) backed by `get_bc_8bit_block`.
#[inline]
pub const fn is_bc_8bit_format(fmt: u32) -> bool {
    (fmt >= VK_FORMAT_BC1_RGB_UNORM_BLOCK && fmt <= VK_FORMAT_BC3_SRGB_BLOCK)
        || fmt == VK_FORMAT_BC7_UNORM_BLOCK
        || fmt == VK_FORMAT_BC7_SRGB_BLOCK
}

#[inline]
pub const fn is_bc_srgb_format(fmt: u32) -> bool {
    matches!(
        fmt,
        VK_FORMAT_BC1_RGB_SRGB_BLOCK
            | VK_FORMAT_BC1_RGBA_SRGB_BLOCK
            | VK_FORMAT_BC2_SRGB_BLOCK
            | VK_FORMAT_BC3_SRGB_BLOCK
            | VK_FORMAT_BC7_SRGB_BLOCK
    )
}

#[inline(always)]
unsafe fn read_le_u64(ptr: *const u8) -> u64 {
    let mut buf = [0u8; 8];
    core::ptr::copy_nonoverlapping(ptr, buf.as_mut_ptr(), 8);
    u64::from_le_bytes(buf)
}

#[inline(always)]
fn pack_rgba8(r: u8, g: u8, b: u8, a: u8) -> u32 {
    (r as u32) | ((g as u32) << 8) | ((b as u32) << 16) | ((a as u32) << 24)
}

#[inline(always)]
fn unpack_rgb565(c: u16) -> [u32; 3] {
    let r5 = ((c >> 11) & 0x1F) as u32;
    let g6 = ((c >> 5) & 0x3F) as u32;
    let b5 = (c & 0x1F) as u32;
    [
        (r5 << 3) | (r5 >> 2),
        (g6 << 2) | (g6 >> 4),
        (b5 << 3) | (b5 >> 2),
    ]
}

// ============================================================================
// BC1 / BC2 / BC3 Decoders
// ============================================================================

#[inline]
fn decode_bc1_color_palette(
    c0_raw: u16,
    c1_raw: u16,
    force_4color: bool,
    has_alpha: bool,
) -> [u32; 4] {
    let c0 = unpack_rgb565(c0_raw);
    let c1 = unpack_rgb565(c1_raw);
    let p0 = pack_rgba8(c0[0] as u8, c0[1] as u8, c0[2] as u8, 255);
    let p1 = pack_rgba8(c1[0] as u8, c1[1] as u8, c1[2] as u8, 255);
    if force_4color || c0_raw > c1_raw {
        let p2 = pack_rgba8(
            ((2 * c0[0] + c1[0] + 1) / 3) as u8,
            ((2 * c0[1] + c1[1] + 1) / 3) as u8,
            ((2 * c0[2] + c1[2] + 1) / 3) as u8,
            255,
        );
        let p3 = pack_rgba8(
            ((c0[0] + 2 * c1[0] + 1) / 3) as u8,
            ((c0[1] + 2 * c1[1] + 1) / 3) as u8,
            ((c0[2] + 2 * c1[2] + 1) / 3) as u8,
            255,
        );
        [p0, p1, p2, p3]
    } else {
        let p2 = pack_rgba8(
            ((c0[0] + c1[0]) >> 1) as u8,
            ((c0[1] + c1[1]) >> 1) as u8,
            ((c0[2] + c1[2]) >> 1) as u8,
            255,
        );
        let p3 = if has_alpha {
            0u32
        } else {
            pack_rgba8(0, 0, 0, 255)
        };
        [p0, p1, p2, p3]
    }
}

fn decode_bc1_block_u32(w: u64, has_alpha: bool, out: &mut [u32; 16]) {
    let c0 = (w & 0xFFFF) as u16;
    let c1 = ((w >> 16) & 0xFFFF) as u16;
    let pal = decode_bc1_color_palette(c0, c1, false, has_alpha);
    let mut idxs = (w >> 32) as u32;
    for slot in out.iter_mut() {
        *slot = pal[(idxs & 3) as usize];
        idxs >>= 2;
    }
}

fn decode_bc2_block_u32(alpha_w: u64, color_w: u64, out: &mut [u32; 16]) {
    let c0 = (color_w & 0xFFFF) as u16;
    let c1 = ((color_w >> 16) & 0xFFFF) as u16;
    let pal = decode_bc1_color_palette(c0, c1, true, false);
    let mut idxs = (color_w >> 32) as u32;
    let mut aw = alpha_w;
    for slot in out.iter_mut() {
        let rgb = pal[(idxs & 3) as usize] & 0x00FF_FFFF;
        let a4 = (aw & 0xF) as u32;
        let a8 = (a4 << 4) | a4;
        *slot = rgb | (a8 << 24);
        idxs >>= 2;
        aw >>= 4;
    }
}

fn decode_bc3_block_u32(alpha_w: u64, color_w: u64, out: &mut [u32; 16]) {
    let c0 = (color_w & 0xFFFF) as u16;
    let c1 = ((color_w >> 16) & 0xFFFF) as u16;
    let pal = decode_bc1_color_palette(c0, c1, true, false);
    let a0 = (alpha_w & 0xFF) as u32;
    let a1 = ((alpha_w >> 8) & 0xFF) as u32;
    let apal: [u32; 8] = if a0 > a1 {
        [
            a0,
            a1,
            (6 * a0 + a1 + 3) / 7,
            (5 * a0 + 2 * a1 + 3) / 7,
            (4 * a0 + 3 * a1 + 3) / 7,
            (3 * a0 + 4 * a1 + 3) / 7,
            (2 * a0 + 5 * a1 + 3) / 7,
            (a0 + 6 * a1 + 3) / 7,
        ]
    } else {
        [
            a0,
            a1,
            (4 * a0 + a1 + 2) / 5,
            (3 * a0 + 2 * a1 + 2) / 5,
            (2 * a0 + 3 * a1 + 2) / 5,
            (a0 + 4 * a1 + 2) / 5,
            0,
            255,
        ]
    };
    let mut c_idxs = (color_w >> 32) as u32;
    let mut a_idxs = alpha_w >> 16;
    for slot in out.iter_mut() {
        let rgb = pal[(c_idxs & 3) as usize] & 0x00FF_FFFF;
        let a8 = apal[(a_idxs & 7) as usize];
        *slot = rgb | (a8 << 24);
        c_idxs >>= 2;
        a_idxs >>= 3;
    }
}

// ============================================================================
// BC4 / BC5 Decoders (UNORM / SNORM)
// ============================================================================

fn decode_bc4_channel_f32(w: u64, signed: bool) -> [f32; 16] {
    let mut pal = [0.0f32; 8];
    if signed {
        let r0_raw = (w & 0xFF) as u8 as i8;
        let r1_raw = ((w >> 8) & 0xFF) as u8 as i8;
        let f0 = ((r0_raw as i32).max(-127) as f32) / 127.0;
        let f1 = ((r1_raw as i32).max(-127) as f32) / 127.0;
        pal[0] = f0;
        pal[1] = f1;
        if r0_raw > r1_raw {
            for k in 1..=6 {
                pal[k + 1] = ((7 - k) as f32 * f0 + k as f32 * f1) / 7.0;
            }
        } else {
            for k in 1..=4 {
                pal[k + 1] = ((5 - k) as f32 * f0 + k as f32 * f1) / 5.0;
            }
            pal[6] = -1.0;
            pal[7] = 1.0;
        }
    } else {
        let r0 = (w & 0xFF) as u8;
        let r1 = ((w >> 8) & 0xFF) as u8;
        let f0 = (r0 as f32) / 255.0;
        let f1 = (r1 as f32) / 255.0;
        pal[0] = f0;
        pal[1] = f1;
        if r0 > r1 {
            for k in 1..=6 {
                pal[k + 1] = ((7 - k) as f32 * f0 + k as f32 * f1) / 7.0;
            }
        } else {
            for k in 1..=4 {
                pal[k + 1] = ((5 - k) as f32 * f0 + k as f32 * f1) / 5.0;
            }
            pal[6] = 0.0;
            pal[7] = 1.0;
        }
    }
    let mut out = [0.0f32; 16];
    let mut idxs = w >> 16;
    for slot in &mut out {
        *slot = pal[(idxs & 7) as usize];
        idxs >>= 3;
    }
    out
}

// ============================================================================
// Shared BPTC (BC6H / BC7) Interpolation Weights & Partition Tables
// ============================================================================

const AWEIGHT2: [i32; 4] = [0, 21, 43, 64];
const AWEIGHT3: [i32; 8] = [0, 9, 18, 27, 37, 46, 55, 64];
const AWEIGHT4: [i32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];

/// 2-subset partition table (Khronos DFS §17.6 / §17.7).
/// BC6H uses entries `0..32`; BC7 uses all `0..64`.
#[rustfmt::skip]
const BPTC_PARTITIONS_2: [[u8; 16]; 64] = [
    [0,0,1,1,0,0,1,1,0,0,1,1,0,0,1,1], [0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1],
    [0,1,1,1,0,1,1,1,0,1,1,1,0,1,1,1], [0,0,0,1,0,0,1,1,0,0,1,1,0,1,1,1],
    [0,0,0,0,0,0,0,1,0,0,0,1,0,0,1,1], [0,0,1,1,0,1,1,1,0,1,1,1,1,1,1,1],
    [0,0,0,1,0,0,1,1,0,1,1,1,1,1,1,1], [0,0,0,0,0,0,0,1,0,0,1,1,0,1,1,1],
    [0,0,0,0,0,0,0,0,0,0,0,1,0,0,1,1], [0,0,1,1,0,1,1,1,1,1,1,1,1,1,1,1],
    [0,0,0,0,0,0,0,1,0,1,1,1,1,1,1,1], [0,0,0,0,0,0,0,0,0,0,0,1,0,1,1,1],
    [0,0,0,1,0,1,1,1,1,1,1,1,1,1,1,1], [0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1],
    [0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1], [0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1],
    [0,0,0,0,1,0,0,0,1,1,1,0,1,1,1,1], [0,1,1,1,0,0,0,1,0,0,0,0,0,0,0,0],
    [0,0,0,0,0,0,0,0,1,0,0,0,1,1,1,0], [0,1,1,1,0,0,1,1,0,0,0,1,0,0,0,0],
    [0,0,1,1,0,0,0,1,0,0,0,0,0,0,0,0], [0,0,0,0,1,0,0,0,1,1,0,0,1,1,1,0],
    [0,0,0,0,0,0,0,0,1,0,0,0,1,1,0,0], [0,1,1,1,0,0,1,1,0,0,1,1,0,0,0,1],
    [0,0,1,1,0,0,0,1,0,0,0,1,0,0,0,0], [0,0,0,0,1,0,0,0,1,0,0,0,1,1,0,0],
    [0,1,1,0,0,1,1,0,0,1,1,0,0,1,1,0], [0,0,1,1,0,1,1,0,0,1,1,0,1,1,0,0],
    [0,0,0,1,0,1,1,1,1,1,1,0,1,0,0,0], [0,0,0,0,1,1,1,1,1,1,1,1,0,0,0,0],
    [0,1,1,1,0,0,0,1,1,0,0,0,1,1,1,0], [0,0,1,1,1,0,0,1,1,0,0,1,1,1,0,0],
    [0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1], [0,0,0,0,1,1,1,1,0,0,0,0,1,1,1,1],
    [0,1,0,1,1,0,1,0,0,1,0,1,1,0,1,0], [0,0,1,1,0,0,1,1,1,1,0,0,1,1,0,0],
    [0,0,1,1,1,1,0,0,0,0,1,1,1,1,0,0], [0,1,0,1,0,1,0,1,1,0,1,0,1,0,1,0],
    [0,1,1,0,1,0,0,1,0,1,1,0,1,0,0,1], [0,1,0,1,1,0,1,0,1,0,1,0,0,1,0,1],
    [0,1,1,1,0,0,1,1,1,1,0,0,1,1,1,0], [0,0,0,1,0,0,1,1,1,1,0,0,1,0,0,0],
    [0,0,1,1,0,0,1,0,0,1,0,0,1,1,0,0], [0,0,1,1,1,0,1,1,1,1,0,1,1,1,0,0],
    [0,1,1,0,1,0,0,1,1,0,0,1,0,1,1,0], [0,0,1,1,1,1,0,0,1,1,0,0,0,0,1,1],
    [0,1,1,0,0,1,1,0,1,0,0,1,1,0,0,1], [0,0,0,0,0,1,1,0,0,1,1,0,0,0,0,0],
    [0,1,0,0,1,1,1,0,0,1,0,0,0,0,0,0], [0,0,1,0,0,1,1,1,0,0,1,0,0,0,0,0],
    [0,0,0,0,0,0,1,0,0,1,1,1,0,0,1,0], [0,0,0,0,0,1,0,0,1,1,1,0,0,1,0,0],
    [0,1,1,0,1,1,0,0,1,0,0,1,0,0,1,1], [0,0,1,1,0,1,1,0,1,1,0,0,1,0,0,1],
    [0,1,1,0,0,0,1,1,1,0,0,1,1,1,0,0], [0,0,1,1,1,0,0,1,1,1,0,0,0,1,1,0],
    [0,1,1,0,1,1,0,0,1,1,0,0,1,0,0,1], [0,1,1,0,0,0,1,1,0,0,1,1,1,0,0,1],
    [0,1,1,1,1,1,1,0,1,0,0,0,0,0,0,1], [0,0,0,1,1,0,0,0,1,1,1,0,0,1,1,1],
    [0,0,0,0,1,1,1,1,0,0,1,1,0,0,1,1], [0,0,1,1,0,0,1,1,1,1,1,1,0,0,0,0],
    [0,0,1,0,0,0,1,0,1,1,1,0,1,1,1,0], [0,1,0,0,0,1,0,0,0,1,1,1,0,1,1,1],
];

/// BC7 3-subset partition table (Khronos DFS §17.7).
#[rustfmt::skip]
const BC7_PARTITIONS_3: [[u8; 16]; 64] = [
    [0,0,1,1,0,0,1,1,0,2,2,1,2,2,2,2], [0,0,0,1,0,0,1,1,2,2,1,1,2,2,2,1],
    [0,0,0,0,2,0,0,1,2,2,1,1,2,2,1,1], [0,2,2,2,0,0,2,2,0,0,1,1,0,1,1,1],
    [0,0,0,0,0,0,0,0,1,1,2,2,1,1,2,2], [0,0,1,1,0,0,1,1,0,0,2,2,0,0,2,2],
    [0,0,2,2,0,0,2,2,1,1,1,1,1,1,1,1], [0,0,1,1,0,0,1,1,2,2,1,1,2,2,1,1],
    [0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2], [0,0,0,0,1,1,1,1,1,1,1,1,2,2,2,2],
    [0,0,0,0,1,1,1,1,2,2,2,2,2,2,2,2], [0,0,1,2,0,0,1,2,0,0,1,2,0,0,1,2],
    [0,1,1,2,0,1,1,2,0,1,1,2,0,1,1,2], [0,1,2,2,0,1,2,2,0,1,2,2,0,1,2,2],
    [0,0,1,1,0,1,1,2,1,1,2,2,1,2,2,2], [0,0,1,1,2,0,0,1,2,2,0,0,2,2,2,0],
    [0,0,0,1,0,0,1,1,0,1,1,2,1,1,2,2], [0,1,1,1,0,0,1,1,2,0,0,1,2,2,0,0],
    [0,0,0,0,1,1,2,2,1,1,2,2,1,1,2,2], [0,0,2,2,0,0,2,2,0,0,2,2,1,1,1,1],
    [0,1,1,1,0,1,1,1,0,2,2,2,0,2,2,2], [0,0,0,1,0,0,0,1,2,2,2,1,2,2,2,1],
    [0,0,0,0,0,0,1,1,0,1,2,2,0,1,2,2], [0,0,0,0,1,1,0,0,2,2,1,0,2,2,1,0],
    [0,1,2,2,0,1,2,2,0,0,1,1,0,0,0,0], [0,0,1,2,0,0,1,2,1,1,2,2,2,2,2,2],
    [0,1,1,0,1,2,2,1,1,2,2,1,0,1,1,0], [0,0,0,0,0,1,1,0,1,2,2,1,1,2,2,1],
    [0,0,2,2,1,1,0,2,1,1,0,2,0,0,2,2], [0,1,1,0,0,1,1,0,2,0,0,2,2,2,2,2],
    [0,0,1,1,0,1,2,2,0,1,2,2,0,0,1,1], [0,0,0,0,2,0,0,0,2,2,1,1,2,2,2,1],
    [0,0,0,0,0,0,0,2,1,1,2,2,1,2,2,2], [0,2,2,2,0,0,2,2,0,0,1,2,0,0,1,1],
    [0,0,1,1,0,0,1,2,0,0,2,2,0,2,2,2], [0,1,2,0,0,1,2,0,0,1,2,0,0,1,2,0],
    [0,0,0,0,1,1,1,1,2,2,2,2,0,0,0,0], [0,1,2,0,1,2,0,1,2,0,1,2,0,1,2,0],
    [0,1,2,0,2,0,1,2,1,2,0,1,0,1,2,0], [0,0,1,1,2,2,0,0,1,1,2,2,0,0,1,1],
    [0,0,1,1,1,1,2,2,2,2,0,0,0,0,1,1], [0,1,0,1,0,1,0,1,2,2,2,2,2,2,2,2],
    [0,0,0,0,0,0,0,0,2,1,2,1,2,1,2,1], [0,0,2,2,1,1,2,2,0,0,2,2,1,1,2,2],
    [0,0,2,2,0,0,1,1,0,0,2,2,0,0,1,1], [0,2,2,0,1,2,2,1,0,2,2,0,1,2,2,1],
    [0,1,0,1,2,2,2,2,2,2,2,2,0,1,0,1], [0,0,0,0,2,1,2,1,2,1,2,1,2,1,2,1],
    [0,1,0,1,0,1,0,1,0,1,0,1,2,2,2,2], [0,2,2,2,0,1,1,1,0,2,2,2,0,1,1,1],
    [0,0,0,2,1,1,1,2,0,0,0,2,1,1,1,2], [0,0,0,0,2,1,1,2,2,1,1,2,2,1,1,2],
    [0,2,2,2,0,1,1,1,0,1,1,1,0,2,2,2], [0,0,0,2,1,1,1,2,1,1,1,2,0,0,0,2],
    [0,1,1,0,0,1,1,0,0,1,1,0,2,2,2,2], [0,0,0,0,0,0,0,0,2,1,1,2,2,1,1,2],
    [0,1,1,0,0,1,1,0,2,2,2,2,2,2,2,2], [0,0,2,2,0,0,1,1,0,0,1,1,0,0,2,2],
    [0,0,2,2,1,1,2,2,1,1,2,2,0,0,2,2], [0,0,0,0,0,0,0,0,0,0,0,0,2,1,1,2],
    [0,0,0,2,0,0,0,1,0,0,0,2,0,0,0,1], [0,2,2,2,1,2,2,2,0,2,2,2,1,2,2,2],
    [0,1,0,1,2,2,2,2,2,2,2,2,2,2,2,2], [0,1,1,1,2,0,1,1,2,2,0,1,2,2,2,0],
];

/// Anchor index for subset 1 in 2-subset partitions (BC6H uses `0..32`, BC7 uses `0..64`).
#[rustfmt::skip]
const BPTC_ANCHOR_2: [u8; 64] = [
    15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,
    15, 2, 8, 2, 2, 8, 8,15, 2, 8, 2, 2, 8, 8, 2, 2,
    15,15, 6, 8, 2, 8,15,15, 2, 8, 2, 2, 2,15,15, 6,
     6, 2, 6, 8,15,15, 2, 2,15,15,15,15,15, 2, 2,15,
];

/// Anchor index for subset 1 in BC7 3-subset partitions.
#[rustfmt::skip]
const BC7_ANCHOR_3A: [u8; 64] = [
     3, 3,15,15, 8, 3,15,15, 8, 8, 6, 6, 6, 5, 3, 3,
     3, 3, 8,15, 3, 3, 6,10, 5, 8, 8, 6, 8, 5,15,15,
     8,15, 3, 5, 6,10, 8,15,15, 3,15, 5,15,15,15,15,
     3,15, 5, 5, 5, 8, 5,10, 5,10, 8,13,15,12, 3, 3,
];

/// Anchor index for subset 2 in BC7 3-subset partitions.
#[rustfmt::skip]
const BC7_ANCHOR_3B: [u8; 64] = [
    15, 8, 8, 3,15,15, 3, 8,15,15,15,15,15,15,15, 8,
    15, 8,15, 3,15, 8,15, 8, 3,15, 6,10,15,15,10, 8,
    15, 3,15,10,10, 8, 9,10, 6,15, 8,15, 3, 6, 6, 8,
    15, 3,15,15,15,15,15,15,15,15,15,15, 3,15,15, 8,
];

#[inline(always)]
fn get_bits(v: u128, pos: u32, count: u32) -> u32 {
    ((v >> pos) & ((1u128 << count) - 1)) as u32
}

#[inline(always)]
fn sign_extend(v: i32, bits: u32) -> i32 {
    let shift = 32 - bits;
    (v << shift) >> shift
}

#[inline(always)]
fn reverse_bits(v: u32, count: u32) -> u32 {
    let mut r = 0u32;
    for i in 0..count {
        r = (r << 1) | ((v >> i) & 1);
    }
    r
}

// ============================================================================
// BC6H Decoder (UFLOAT / SFLOAT, Khronos DFS §17.6)
// ============================================================================

#[inline]
fn bc6h_unquantize(val: i32, bits: u32, signed: bool) -> i32 {
    if signed {
        if bits >= 16 {
            return val;
        }
        let neg = val < 0;
        let a = if neg { -val } else { val };
        let u = if a == 0 {
            0
        } else if a >= (1 << (bits - 1)) - 1 {
            0x7FFF
        } else {
            ((a << 15) + 0x4000) >> (bits - 1)
        };
        if neg {
            -u
        } else {
            u
        }
    } else {
        if bits >= 15 {
            return val;
        }
        if val == 0 {
            0
        } else if val == (1 << bits) - 1 {
            0xFFFF
        } else {
            ((val << 16) + 0x8000) >> bits
        }
    }
}

#[inline]
fn bc6h_finish_unquantize(comp: i32, signed: bool) -> f32 {
    let h_bits: u16 = if signed {
        if comp < 0 {
            let s = (((-comp).min(0x7FFF) * 31) >> 5) as u16;
            if s == 0 {
                0
            } else {
                s | 0x8000
            }
        } else {
            ((comp.min(0x7FFF) * 31) >> 5) as u16
        }
    } else {
        ((comp.clamp(0, 0xFFFF) * 31) >> 6) as u16
    };
    f16_to_f32_bits(h_bits)
}

fn decode_bc6h_block_f32(lo: u64, hi: u64, signed: bool, out: &mut [[f32; 4]; 16]) {
    let bits = (lo as u128) | ((hi as u128) << 64);
    let m2 = (lo & 0x3) as u32;
    let m5 = (lo & 0x1F) as u32;

    // Endpoints: [subset][endpoint 0/1][channel r/g/b]
    let mut ep = [[[0i32; 3]; 2]; 2];
    let ep_bits: u32;
    let delta_bits: [u32; 3];
    let transformed: bool;
    let two_subsets: bool;

    if m2 == 0 {
        // Mode 0: 2 subsets, transformed, 10b base + (5,5,5)
        two_subsets = true;
        transformed = true;
        ep_bits = 10;
        delta_bits = [5, 5, 5];
        ep[0][0][0] = get_bits(bits, 5, 10) as i32;
        ep[0][0][1] = get_bits(bits, 15, 10) as i32;
        ep[0][0][2] = get_bits(bits, 25, 10) as i32;
        ep[0][1][0] = get_bits(bits, 35, 5) as i32;
        ep[0][1][1] = get_bits(bits, 45, 5) as i32;
        ep[0][1][2] = get_bits(bits, 55, 5) as i32;
        ep[1][0][0] = get_bits(bits, 65, 5) as i32;
        ep[1][0][1] = (get_bits(bits, 41, 4) | (get_bits(bits, 2, 1) << 4)) as i32;
        ep[1][0][2] = (get_bits(bits, 61, 4) | (get_bits(bits, 3, 1) << 4)) as i32;
        ep[1][1][0] = get_bits(bits, 71, 5) as i32;
        ep[1][1][1] = (get_bits(bits, 51, 4) | (get_bits(bits, 40, 1) << 4)) as i32;
        ep[1][1][2] = (get_bits(bits, 50, 1)
            | (get_bits(bits, 60, 1) << 1)
            | (get_bits(bits, 70, 1) << 2)
            | (get_bits(bits, 76, 1) << 3)
            | (get_bits(bits, 4, 1) << 4)) as i32;
    } else if m2 == 1 {
        // Mode 1: 2 subsets, transformed, 7b base + (6,6,6)
        two_subsets = true;
        transformed = true;
        ep_bits = 7;
        delta_bits = [6, 6, 6];
        ep[0][0][0] = get_bits(bits, 5, 7) as i32;
        ep[0][0][1] = get_bits(bits, 15, 7) as i32;
        ep[0][0][2] = get_bits(bits, 25, 7) as i32;
        ep[0][1][0] = get_bits(bits, 35, 6) as i32;
        ep[0][1][1] = get_bits(bits, 45, 6) as i32;
        ep[0][1][2] = get_bits(bits, 55, 6) as i32;
        ep[1][0][0] = get_bits(bits, 65, 6) as i32;
        ep[1][0][1] = (get_bits(bits, 41, 4)
            | (get_bits(bits, 24, 1) << 4)
            | (get_bits(bits, 2, 1) << 5)) as i32;
        ep[1][0][2] = (get_bits(bits, 61, 4)
            | (get_bits(bits, 14, 1) << 4)
            | (get_bits(bits, 22, 1) << 5)) as i32;
        ep[1][1][0] = get_bits(bits, 71, 6) as i32;
        ep[1][1][1] = (get_bits(bits, 51, 4)
            | (get_bits(bits, 3, 1) << 4)
            | (get_bits(bits, 4, 1) << 5)) as i32;
        ep[1][1][2] = (get_bits(bits, 12, 2)
            | (get_bits(bits, 23, 1) << 2)
            | (get_bits(bits, 32, 1) << 3)
            | (get_bits(bits, 34, 1) << 4)
            | (get_bits(bits, 33, 1) << 5)) as i32;
    } else {
        match m5 {
            2 => {
                // Mode 2: 2 subsets, transformed, 11b + (5,4,4)
                two_subsets = true;
                transformed = true;
                ep_bits = 11;
                delta_bits = [5, 4, 4];
                ep[0][0][0] = (get_bits(bits, 5, 10) | (get_bits(bits, 40, 1) << 10)) as i32;
                ep[0][0][1] = (get_bits(bits, 15, 10) | (get_bits(bits, 49, 1) << 10)) as i32;
                ep[0][0][2] = (get_bits(bits, 25, 10) | (get_bits(bits, 59, 1) << 10)) as i32;
                ep[0][1][0] = get_bits(bits, 35, 5) as i32;
                ep[0][1][1] = get_bits(bits, 45, 4) as i32;
                ep[0][1][2] = get_bits(bits, 55, 4) as i32;
                ep[1][0][0] = get_bits(bits, 65, 5) as i32;
                ep[1][0][1] = get_bits(bits, 41, 4) as i32;
                ep[1][0][2] = get_bits(bits, 61, 4) as i32;
                ep[1][1][0] = get_bits(bits, 71, 5) as i32;
                ep[1][1][1] = get_bits(bits, 51, 4) as i32;
                ep[1][1][2] = (get_bits(bits, 50, 1)
                    | (get_bits(bits, 60, 1) << 1)
                    | (get_bits(bits, 70, 1) << 2)
                    | (get_bits(bits, 76, 1) << 3)) as i32;
            }
            6 => {
                // Mode 3: 2 subsets, transformed, 11b + (4,5,4)
                two_subsets = true;
                transformed = true;
                ep_bits = 11;
                delta_bits = [4, 5, 4];
                ep[0][0][0] = (get_bits(bits, 5, 10) | (get_bits(bits, 39, 1) << 10)) as i32;
                ep[0][0][1] = (get_bits(bits, 15, 10) | (get_bits(bits, 50, 1) << 10)) as i32;
                ep[0][0][2] = (get_bits(bits, 25, 10) | (get_bits(bits, 59, 1) << 10)) as i32;
                ep[0][1][0] = get_bits(bits, 35, 4) as i32;
                ep[0][1][1] = get_bits(bits, 45, 5) as i32;
                ep[0][1][2] = get_bits(bits, 55, 4) as i32;
                ep[1][0][0] = get_bits(bits, 65, 4) as i32;
                ep[1][0][1] = (get_bits(bits, 41, 4) | (get_bits(bits, 75, 1) << 4)) as i32;
                ep[1][0][2] = get_bits(bits, 61, 4) as i32;
                ep[1][1][0] = get_bits(bits, 71, 4) as i32;
                ep[1][1][1] = (get_bits(bits, 51, 4) | (get_bits(bits, 40, 1) << 4)) as i32;
                ep[1][1][2] = (get_bits(bits, 69, 1)
                    | (get_bits(bits, 60, 1) << 1)
                    | (get_bits(bits, 70, 1) << 2)
                    | (get_bits(bits, 76, 1) << 3)) as i32;
            }
            10 => {
                // Mode 4: 2 subsets, transformed, 11b + (4,4,5)
                two_subsets = true;
                transformed = true;
                ep_bits = 11;
                delta_bits = [4, 4, 5];
                ep[0][0][0] = (get_bits(bits, 5, 10) | (get_bits(bits, 39, 1) << 10)) as i32;
                ep[0][0][1] = (get_bits(bits, 15, 10) | (get_bits(bits, 49, 1) << 10)) as i32;
                ep[0][0][2] = (get_bits(bits, 25, 10) | (get_bits(bits, 60, 1) << 10)) as i32;
                ep[0][1][0] = get_bits(bits, 35, 4) as i32;
                ep[0][1][1] = get_bits(bits, 45, 4) as i32;
                ep[0][1][2] = get_bits(bits, 55, 5) as i32;
                ep[1][0][0] = get_bits(bits, 65, 4) as i32;
                ep[1][0][1] = get_bits(bits, 41, 4) as i32;
                ep[1][0][2] = (get_bits(bits, 61, 4) | (get_bits(bits, 40, 1) << 4)) as i32;
                ep[1][1][0] = get_bits(bits, 71, 4) as i32;
                ep[1][1][1] = get_bits(bits, 51, 4) as i32;
                ep[1][1][2] = (get_bits(bits, 50, 1)
                    | (get_bits(bits, 69, 1) << 1)
                    | (get_bits(bits, 70, 1) << 2)
                    | (get_bits(bits, 76, 1) << 3)
                    | (get_bits(bits, 75, 1) << 4)) as i32;
            }
            14 => {
                // Mode 5: 2 subsets, transformed, 9b + (5,5,5)
                two_subsets = true;
                transformed = true;
                ep_bits = 9;
                delta_bits = [5, 5, 5];
                ep[0][0][0] = get_bits(bits, 5, 9) as i32;
                ep[0][0][1] = get_bits(bits, 15, 9) as i32;
                ep[0][0][2] = get_bits(bits, 25, 9) as i32;
                ep[0][1][0] = get_bits(bits, 35, 5) as i32;
                ep[0][1][1] = get_bits(bits, 45, 5) as i32;
                ep[0][1][2] = get_bits(bits, 55, 5) as i32;
                ep[1][0][0] = get_bits(bits, 65, 5) as i32;
                ep[1][0][1] = (get_bits(bits, 41, 4) | (get_bits(bits, 24, 1) << 4)) as i32;
                ep[1][0][2] = (get_bits(bits, 61, 4) | (get_bits(bits, 14, 1) << 4)) as i32;
                ep[1][1][0] = get_bits(bits, 71, 5) as i32;
                ep[1][1][1] = (get_bits(bits, 51, 4) | (get_bits(bits, 40, 1) << 4)) as i32;
                ep[1][1][2] = (get_bits(bits, 50, 1)
                    | (get_bits(bits, 60, 1) << 1)
                    | (get_bits(bits, 70, 1) << 2)
                    | (get_bits(bits, 76, 1) << 3)
                    | (get_bits(bits, 34, 1) << 4)) as i32;
            }
            18 => {
                // Mode 6: 2 subsets, transformed, 8b + (6,5,5)
                two_subsets = true;
                transformed = true;
                ep_bits = 8;
                delta_bits = [6, 5, 5];
                ep[0][0][0] = get_bits(bits, 5, 8) as i32;
                ep[0][0][1] = get_bits(bits, 15, 8) as i32;
                ep[0][0][2] = get_bits(bits, 25, 8) as i32;
                ep[0][1][0] = get_bits(bits, 35, 6) as i32;
                ep[0][1][1] = get_bits(bits, 45, 5) as i32;
                ep[0][1][2] = get_bits(bits, 55, 5) as i32;
                ep[1][0][0] = get_bits(bits, 65, 6) as i32;
                ep[1][0][1] = (get_bits(bits, 41, 4) | (get_bits(bits, 24, 1) << 4)) as i32;
                ep[1][0][2] = (get_bits(bits, 61, 4) | (get_bits(bits, 14, 1) << 4)) as i32;
                ep[1][1][0] = get_bits(bits, 71, 6) as i32;
                ep[1][1][1] = (get_bits(bits, 51, 4) | (get_bits(bits, 13, 1) << 4)) as i32;
                ep[1][1][2] = (get_bits(bits, 50, 1)
                    | (get_bits(bits, 60, 1) << 1)
                    | (get_bits(bits, 23, 1) << 2)
                    | (get_bits(bits, 33, 1) << 3)
                    | (get_bits(bits, 34, 1) << 4)) as i32;
            }
            22 => {
                // Mode 7: 2 subsets, transformed, 8b + (5,6,5)
                two_subsets = true;
                transformed = true;
                ep_bits = 8;
                delta_bits = [5, 6, 5];
                ep[0][0][0] = get_bits(bits, 5, 8) as i32;
                ep[0][0][1] = get_bits(bits, 15, 8) as i32;
                ep[0][0][2] = get_bits(bits, 25, 8) as i32;
                ep[0][1][0] = get_bits(bits, 35, 5) as i32;
                ep[0][1][1] = get_bits(bits, 45, 6) as i32;
                ep[0][1][2] = get_bits(bits, 55, 5) as i32;
                ep[1][0][0] = get_bits(bits, 65, 5) as i32;
                ep[1][0][1] = (get_bits(bits, 41, 4)
                    | (get_bits(bits, 24, 1) << 4)
                    | (get_bits(bits, 23, 1) << 5)) as i32;
                ep[1][0][2] = (get_bits(bits, 61, 4) | (get_bits(bits, 14, 1) << 4)) as i32;
                ep[1][1][0] = get_bits(bits, 71, 5) as i32;
                ep[1][1][1] = (get_bits(bits, 51, 4)
                    | (get_bits(bits, 40, 1) << 4)
                    | (get_bits(bits, 33, 1) << 5)) as i32;
                ep[1][1][2] = (get_bits(bits, 13, 1)
                    | (get_bits(bits, 60, 1) << 1)
                    | (get_bits(bits, 70, 1) << 2)
                    | (get_bits(bits, 76, 1) << 3)
                    | (get_bits(bits, 34, 1) << 4)) as i32;
            }
            26 => {
                // Mode 8: 2 subsets, transformed, 8b + (5,5,6)
                two_subsets = true;
                transformed = true;
                ep_bits = 8;
                delta_bits = [5, 5, 6];
                ep[0][0][0] = get_bits(bits, 5, 8) as i32;
                ep[0][0][1] = get_bits(bits, 15, 8) as i32;
                ep[0][0][2] = get_bits(bits, 25, 8) as i32;
                ep[0][1][0] = get_bits(bits, 35, 5) as i32;
                ep[0][1][1] = get_bits(bits, 45, 5) as i32;
                ep[0][1][2] = get_bits(bits, 55, 6) as i32;
                ep[1][0][0] = get_bits(bits, 65, 5) as i32;
                ep[1][0][1] = (get_bits(bits, 41, 4) | (get_bits(bits, 24, 1) << 4)) as i32;
                ep[1][0][2] = (get_bits(bits, 61, 4)
                    | (get_bits(bits, 14, 1) << 4)
                    | (get_bits(bits, 23, 1) << 5)) as i32;
                ep[1][1][0] = get_bits(bits, 71, 5) as i32;
                ep[1][1][1] = (get_bits(bits, 51, 4) | (get_bits(bits, 40, 1) << 4)) as i32;
                ep[1][1][2] = (get_bits(bits, 50, 1)
                    | (get_bits(bits, 13, 1) << 1)
                    | (get_bits(bits, 70, 1) << 2)
                    | (get_bits(bits, 76, 1) << 3)
                    | (get_bits(bits, 34, 1) << 4)
                    | (get_bits(bits, 33, 1) << 5)) as i32;
            }
            30 => {
                // Mode 9: 2 subsets, untransformed, 6b all
                two_subsets = true;
                transformed = false;
                ep_bits = 6;
                delta_bits = [6, 6, 6];
                ep[0][0][0] = get_bits(bits, 5, 6) as i32;
                ep[0][0][1] = get_bits(bits, 15, 6) as i32;
                ep[0][0][2] = get_bits(bits, 25, 6) as i32;
                ep[0][1][0] = get_bits(bits, 35, 6) as i32;
                ep[0][1][1] = get_bits(bits, 45, 6) as i32;
                ep[0][1][2] = get_bits(bits, 55, 6) as i32;
                ep[1][0][0] = get_bits(bits, 65, 6) as i32;
                ep[1][0][1] = (get_bits(bits, 41, 4)
                    | (get_bits(bits, 24, 1) << 4)
                    | (get_bits(bits, 21, 1) << 5)) as i32;
                ep[1][0][2] = (get_bits(bits, 61, 4)
                    | (get_bits(bits, 14, 1) << 4)
                    | (get_bits(bits, 22, 1) << 5)) as i32;
                ep[1][1][0] = get_bits(bits, 71, 6) as i32;
                ep[1][1][1] = (get_bits(bits, 51, 4)
                    | (get_bits(bits, 11, 1) << 4)
                    | (get_bits(bits, 31, 1) << 5)) as i32;
                ep[1][1][2] = (get_bits(bits, 12, 2)
                    | (get_bits(bits, 23, 1) << 2)
                    | (get_bits(bits, 32, 1) << 3)
                    | (get_bits(bits, 34, 1) << 4)
                    | (get_bits(bits, 33, 1) << 5)) as i32;
            }
            3 => {
                // Mode 10: 1 subset, untransformed, 10b
                two_subsets = false;
                transformed = false;
                ep_bits = 10;
                delta_bits = [10, 10, 10];
                ep[0][0][0] = get_bits(bits, 5, 10) as i32;
                ep[0][0][1] = get_bits(bits, 15, 10) as i32;
                ep[0][0][2] = get_bits(bits, 25, 10) as i32;
                ep[0][1][0] = get_bits(bits, 35, 10) as i32;
                ep[0][1][1] = get_bits(bits, 45, 10) as i32;
                ep[0][1][2] = get_bits(bits, 55, 10) as i32;
            }
            7 => {
                // Mode 11: 1 subset, transformed, 11b + (9,9,9)
                two_subsets = false;
                transformed = true;
                ep_bits = 11;
                delta_bits = [9, 9, 9];
                ep[0][0][0] = (get_bits(bits, 5, 10) | (get_bits(bits, 44, 1) << 10)) as i32;
                ep[0][0][1] = (get_bits(bits, 15, 10) | (get_bits(bits, 54, 1) << 10)) as i32;
                ep[0][0][2] = (get_bits(bits, 25, 10) | (get_bits(bits, 64, 1) << 10)) as i32;
                ep[0][1][0] = get_bits(bits, 35, 9) as i32;
                ep[0][1][1] = get_bits(bits, 45, 9) as i32;
                ep[0][1][2] = get_bits(bits, 55, 9) as i32;
            }
            11 => {
                // Mode 12: 1 subset, transformed, 12b + (8,8,8)
                two_subsets = false;
                transformed = true;
                ep_bits = 12;
                delta_bits = [8, 8, 8];
                ep[0][0][0] =
                    (get_bits(bits, 5, 10) | (reverse_bits(get_bits(bits, 43, 2), 2) << 10)) as i32;
                ep[0][0][1] = (get_bits(bits, 15, 10)
                    | (reverse_bits(get_bits(bits, 53, 2), 2) << 10))
                    as i32;
                ep[0][0][2] = (get_bits(bits, 25, 10)
                    | (reverse_bits(get_bits(bits, 63, 2), 2) << 10))
                    as i32;
                ep[0][1][0] = get_bits(bits, 35, 8) as i32;
                ep[0][1][1] = get_bits(bits, 45, 8) as i32;
                ep[0][1][2] = get_bits(bits, 55, 8) as i32;
            }
            15 => {
                // Mode 13: 1 subset, transformed, 16b + (4,4,4)
                two_subsets = false;
                transformed = true;
                ep_bits = 16;
                delta_bits = [4, 4, 4];
                ep[0][0][0] =
                    (get_bits(bits, 5, 10) | (reverse_bits(get_bits(bits, 39, 6), 6) << 10)) as i32;
                ep[0][0][1] = (get_bits(bits, 15, 10)
                    | (reverse_bits(get_bits(bits, 49, 6), 6) << 10))
                    as i32;
                ep[0][0][2] = (get_bits(bits, 25, 10)
                    | (reverse_bits(get_bits(bits, 59, 6), 6) << 10))
                    as i32;
                ep[0][1][0] = get_bits(bits, 35, 4) as i32;
                ep[0][1][1] = get_bits(bits, 45, 4) as i32;
                ep[0][1][2] = get_bits(bits, 55, 4) as i32;
            }
            _ => {
                // Reserved BC6H mode: Khronos DFS §17.6 defines decoded color as (0, 0, 0, 1).
                for slot in out.iter_mut() {
                    *slot = [0.0, 0.0, 0.0, 1.0];
                }
                return;
            }
        }
    }

    let num_subsets = if two_subsets { 2 } else { 1 };
    let mask = (1i32 << ep_bits) - 1;
    if signed {
        ep[0][0][0] = sign_extend(ep[0][0][0], ep_bits);
        ep[0][0][1] = sign_extend(ep[0][0][1], ep_bits);
        ep[0][0][2] = sign_extend(ep[0][0][2], ep_bits);
    }
    if transformed {
        for s in 0..num_subsets {
            let start_e = if s == 0 { 1 } else { 0 };
            for e in start_e..2 {
                for c in 0..3 {
                    let d = sign_extend(ep[s][e][c], delta_bits[c]);
                    let sum = (ep[0][0][c].wrapping_add(d)) & mask;
                    ep[s][e][c] = if signed {
                        sign_extend(sum, ep_bits)
                    } else {
                        sum
                    };
                }
            }
        }
    } else if signed {
        for s in 0..num_subsets {
            let start_e = if s == 0 { 1 } else { 0 };
            for e in start_e..2 {
                for c in 0..3 {
                    ep[s][e][c] = sign_extend(ep[s][e][c], ep_bits);
                }
            }
        }
    }

    for s in 0..num_subsets {
        for e in 0..2 {
            for c in 0..3 {
                ep[s][e][c] = bc6h_unquantize(ep[s][e][c], ep_bits, signed);
            }
        }
    }

    if two_subsets {
        let part = get_bits(bits, 77, 5) as usize;
        let anchor1 = BPTC_ANCHOR_2[part] as usize;
        let mut bit_pos = 82u32;
        for i in 0..16 {
            let subset = BPTC_PARTITIONS_2[part][i] as usize;
            let idx_bits = if i == 0 || i == anchor1 { 2 } else { 3 };
            let idx = get_bits(bits, bit_pos, idx_bits) as usize;
            bit_pos += idx_bits;
            let w = AWEIGHT3[idx];
            let iw = 64 - w;
            let mut rgb = [0.0f32; 3];
            for c in 0..3 {
                let comp = (iw * ep[subset][0][c] + w * ep[subset][1][c] + 32) >> 6;
                rgb[c] = bc6h_finish_unquantize(comp, signed);
            }
            out[i] = [rgb[0], rgb[1], rgb[2], 1.0];
        }
    } else {
        let mut bit_pos = 65u32;
        for i in 0..16 {
            let idx_bits = if i == 0 { 3 } else { 4 };
            let idx = get_bits(bits, bit_pos, idx_bits) as usize;
            bit_pos += idx_bits;
            let w = AWEIGHT4[idx];
            let iw = 64 - w;
            let mut rgb = [0.0f32; 3];
            for c in 0..3 {
                let comp = (iw * ep[0][0][c] + w * ep[0][1][c] + 32) >> 6;
                rgb[c] = bc6h_finish_unquantize(comp, signed);
            }
            out[i] = [rgb[0], rgb[1], rgb[2], 1.0];
        }
    }
}

// ============================================================================
// BC7 Decoder (UNORM / SRGB, Khronos DFS §17.7)
// ============================================================================

struct Bc7ModeInfo {
    ns: usize,
    pb: u32,
    rb: u32,
    isb: u32,
    cb: u32,
    ab: u32,
    epb: bool,
    spb: bool,
    ib: u32,
    ib2: u32,
}

const BC7_MODES: [Bc7ModeInfo; 8] = [
    Bc7ModeInfo {
        ns: 3,
        pb: 4,
        rb: 0,
        isb: 0,
        cb: 4,
        ab: 0,
        epb: true,
        spb: false,
        ib: 3,
        ib2: 0,
    },
    Bc7ModeInfo {
        ns: 2,
        pb: 6,
        rb: 0,
        isb: 0,
        cb: 6,
        ab: 0,
        epb: false,
        spb: true,
        ib: 3,
        ib2: 0,
    },
    Bc7ModeInfo {
        ns: 3,
        pb: 6,
        rb: 0,
        isb: 0,
        cb: 5,
        ab: 0,
        epb: false,
        spb: false,
        ib: 2,
        ib2: 0,
    },
    Bc7ModeInfo {
        ns: 2,
        pb: 6,
        rb: 0,
        isb: 0,
        cb: 7,
        ab: 0,
        epb: true,
        spb: false,
        ib: 2,
        ib2: 0,
    },
    Bc7ModeInfo {
        ns: 1,
        pb: 0,
        rb: 2,
        isb: 1,
        cb: 5,
        ab: 6,
        epb: false,
        spb: false,
        ib: 2,
        ib2: 3,
    },
    Bc7ModeInfo {
        ns: 1,
        pb: 0,
        rb: 2,
        isb: 0,
        cb: 7,
        ab: 8,
        epb: false,
        spb: false,
        ib: 2,
        ib2: 2,
    },
    Bc7ModeInfo {
        ns: 1,
        pb: 0,
        rb: 0,
        isb: 0,
        cb: 7,
        ab: 7,
        epb: true,
        spb: false,
        ib: 4,
        ib2: 0,
    },
    Bc7ModeInfo {
        ns: 2,
        pb: 6,
        rb: 0,
        isb: 0,
        cb: 5,
        ab: 5,
        epb: true,
        spb: false,
        ib: 2,
        ib2: 0,
    },
];

#[inline(always)]
fn bc7_expand_to_8(v: u32, prec: u32) -> i32 {
    if prec >= 8 {
        (v & 0xFF) as i32
    } else {
        let shift = 8 - prec;
        ((v << shift) | (v >> (prec - shift))) as i32
    }
}

#[inline(always)]
fn bc7_weight(idx_bits: u32, idx: usize) -> i32 {
    match idx_bits {
        2 => AWEIGHT2[idx],
        3 => AWEIGHT3[idx],
        _ => AWEIGHT4[idx],
    }
}

fn decode_bc7_block_u32(lo: u64, hi: u64, out: &mut [u32; 16]) {
    let b0 = (lo & 0xFF) as u8;
    if b0 == 0 {
        // Invalid BC7 mode: Khronos DFS §17.7 defines all texels as (0, 0, 0, 0).
        *out = [0u32; 16];
        return;
    }
    let mode = b0.trailing_zeros() as usize;
    let info = &BC7_MODES[mode];
    let bits = (lo as u128) | ((hi as u128) << 64);
    let mut pos = (mode as u32) + 1;

    let part = if info.pb > 0 {
        let p = get_bits(bits, pos, info.pb) as usize;
        pos += info.pb;
        p
    } else {
        0
    };
    let rot = if info.rb > 0 {
        let r = get_bits(bits, pos, info.rb);
        pos += info.rb;
        r
    } else {
        0
    };
    let isb = if info.isb > 0 {
        let s = get_bits(bits, pos, 1);
        pos += 1;
        s != 0
    } else {
        false
    };

    let ns = info.ns;
    // Endpoints stored as [subset][ep 0/1][r, g, b, a]
    let mut ep = [[[0u32; 4]; 2]; 3];
    for c in 0..3 {
        for s in 0..ns {
            for e in 0..2 {
                ep[s][e][c] = get_bits(bits, pos, info.cb);
                pos += info.cb;
            }
        }
    }
    if info.ab > 0 {
        for s in 0..ns {
            for e in 0..2 {
                ep[s][e][3] = get_bits(bits, pos, info.ab);
                pos += info.ab;
            }
        }
    }

    let c_prec = info.cb + u32::from(info.epb || info.spb);
    let a_prec = if info.ab > 0 {
        info.ab + u32::from(info.epb || info.spb)
    } else {
        0
    };

    if info.epb {
        for s in 0..ns {
            for e in 0..2 {
                let p = get_bits(bits, pos, 1);
                pos += 1;
                for c in 0..3 {
                    ep[s][e][c] = (ep[s][e][c] << 1) | p;
                }
                if info.ab > 0 {
                    ep[s][e][3] = (ep[s][e][3] << 1) | p;
                }
            }
        }
    } else if info.spb {
        for s in 0..ns {
            let p = get_bits(bits, pos, 1);
            pos += 1;
            for e in 0..2 {
                for c in 0..3 {
                    ep[s][e][c] = (ep[s][e][c] << 1) | p;
                }
            }
        }
    }

    let mut ep8 = [[[255i32; 4]; 2]; 3];
    for s in 0..ns {
        for e in 0..2 {
            for c in 0..3 {
                ep8[s][e][c] = bc7_expand_to_8(ep[s][e][c], c_prec);
            }
            if info.ab > 0 {
                ep8[s][e][3] = bc7_expand_to_8(ep[s][e][3], a_prec);
            }
        }
    }

    let anchor1 = match ns {
        2 => BPTC_ANCHOR_2[part] as usize,
        3 => BC7_ANCHOR_3A[part] as usize,
        _ => usize::MAX,
    };
    let anchor2 = if ns == 3 {
        BC7_ANCHOR_3B[part] as usize
    } else {
        usize::MAX
    };

    let mut idx1 = [0usize; 16];
    for i in 0..16 {
        let is_anchor = i == 0 || i == anchor1 || i == anchor2;
        let nb = if is_anchor { info.ib - 1 } else { info.ib };
        idx1[i] = get_bits(bits, pos, nb) as usize;
        pos += nb;
    }

    let mut idx2 = [0usize; 16];
    if info.ib2 > 0 {
        for i in 0..16 {
            let nb = if i == 0 { info.ib2 - 1 } else { info.ib2 };
            idx2[i] = get_bits(bits, pos, nb) as usize;
            pos += nb;
        }
    }

    for i in 0..16 {
        let s = match ns {
            1 => 0,
            2 => BPTC_PARTITIONS_2[part][i] as usize,
            _ => BC7_PARTITIONS_3[part][i] as usize,
        };
        let (wc, wa) = if info.ib2 == 0 {
            let w = bc7_weight(info.ib, idx1[i]);
            (w, w)
        } else if !isb {
            (bc7_weight(info.ib, idx1[i]), bc7_weight(info.ib2, idx2[i]))
        } else {
            (bc7_weight(info.ib2, idx2[i]), bc7_weight(info.ib, idx1[i]))
        };
        let iwc = 64 - wc;
        let iwa = 64 - wa;
        let mut r = ((iwc * ep8[s][0][0] + wc * ep8[s][1][0] + 32) >> 6) as u8;
        let mut g = ((iwc * ep8[s][0][1] + wc * ep8[s][1][1] + 32) >> 6) as u8;
        let mut b = ((iwc * ep8[s][0][2] + wc * ep8[s][1][2] + 32) >> 6) as u8;
        let mut a = if info.ab > 0 {
            ((iwa * ep8[s][0][3] + wa * ep8[s][1][3] + 32) >> 6) as u8
        } else {
            255u8
        };
        match rot {
            1 => core::mem::swap(&mut a, &mut r),
            2 => core::mem::swap(&mut a, &mut g),
            3 => core::mem::swap(&mut a, &mut b),
            _ => {}
        }
        out[i] = pack_rgba8(r, g, b, a);
    }
}

// ============================================================================
// Thread-Local Content-Tagged Decoded Block Caches (Zero Stack Bloat)
// ============================================================================

const BC_8BIT_SETS: usize = 512;
const BC_F32_SETS: usize = 256;

#[inline(always)]
fn hash_bc_key(lo: u64, hi: u64, fmt: u32) -> usize {
    let mut h = lo ^ hi.rotate_left(29) ^ ((fmt as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h as usize
}

#[repr(C)]
struct Bc8Entry {
    lo: u64,
    hi: u64,
    fmt: u32,
    _pad: u32,
    px: [u32; 16],
}

struct BcBlock8Cache {
    entries: [Bc8Entry; BC_8BIT_SETS * 2],
    victim: [u8; BC_8BIT_SETS],
}

impl BcBlock8Cache {
    fn new_boxed() -> Box<Self> {
        unsafe {
            let layout = std::alloc::Layout::new::<Self>();
            let ptr = std::alloc::alloc_zeroed(layout) as *mut Self;
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(ptr)
        }
    }
}

#[repr(C)]
struct BcF32Entry {
    lo: u64,
    hi: u64,
    fmt: u32,
    _pad: u32,
    px: [[f32; 4]; 16],
}

struct BcBlockF32Cache {
    entries: [BcF32Entry; BC_F32_SETS * 2],
    victim: [u8; BC_F32_SETS],
}

impl BcBlockF32Cache {
    fn new_boxed() -> Box<Self> {
        unsafe {
            let layout = std::alloc::Layout::new::<Self>();
            let ptr = std::alloc::alloc_zeroed(layout) as *mut Self;
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(ptr)
        }
    }
}

thread_local! {
    static BC_8BIT_CACHE: UnsafeCell<Option<Box<BcBlock8Cache>>> = const { UnsafeCell::new(None) };
    static BC_F32_CACHE: UnsafeCell<Option<Box<BcBlockF32Cache>>> = const { UnsafeCell::new(None) };
}

/// Looks up (or decodes and caches) a packed RGBA8 `[u32; 16]` 4×4 BC block
/// (BC1, BC2, BC3, or BC7). Returned pointer remains valid until the next call
/// to `get_bc_8bit_block` on this thread.
///
/// # Safety
/// `block_ptr` must point to at least `bc_block_bytes(fmt)` readable bytes.
#[inline(always)]
pub unsafe fn get_bc_8bit_block(fmt: u32, block_ptr: *const u8) -> *const u32 {
    let is_16b = bc_block_bytes(fmt) == 16;
    let lo = read_le_u64(block_ptr);
    let hi = if is_16b {
        read_le_u64(block_ptr.add(8))
    } else {
        0
    };
    // Normalize UNORM/SRGB cache keys because the decoded 8-bit values are identical.
    let key_fmt = match fmt {
        VK_FORMAT_BC1_RGB_SRGB_BLOCK => VK_FORMAT_BC1_RGB_UNORM_BLOCK,
        VK_FORMAT_BC1_RGBA_SRGB_BLOCK => VK_FORMAT_BC1_RGBA_UNORM_BLOCK,
        VK_FORMAT_BC2_SRGB_BLOCK => VK_FORMAT_BC2_UNORM_BLOCK,
        VK_FORMAT_BC3_SRGB_BLOCK => VK_FORMAT_BC3_UNORM_BLOCK,
        VK_FORMAT_BC7_SRGB_BLOCK => VK_FORMAT_BC7_UNORM_BLOCK,
        other => other,
    };
    let set = hash_bc_key(lo, hi, key_fmt) & (BC_8BIT_SETS - 1);
    BC_8BIT_CACHE.with(|cell| {
        let opt = &mut *cell.get();
        let cache = opt.get_or_insert_with(BcBlock8Cache::new_boxed);
        let base = set << 1;
        let e0 = &cache.entries[base];
        if e0.lo == lo && e0.hi == hi && e0.fmt == key_fmt {
            cache.victim[set] = 1;
            return e0.px.as_ptr();
        }
        let e1 = &cache.entries[base + 1];
        if e1.lo == lo && e1.hi == hi && e1.fmt == key_fmt {
            cache.victim[set] = 0;
            return e1.px.as_ptr();
        }
        let way = cache.victim[set] as usize;
        cache.victim[set] = (way ^ 1) as u8;
        let dst = &mut cache.entries[base + way];
        dst.lo = lo;
        dst.hi = hi;
        dst.fmt = key_fmt;
        match key_fmt {
            VK_FORMAT_BC1_RGB_UNORM_BLOCK => decode_bc1_block_u32(lo, false, &mut dst.px),
            VK_FORMAT_BC1_RGBA_UNORM_BLOCK => decode_bc1_block_u32(lo, true, &mut dst.px),
            VK_FORMAT_BC2_UNORM_BLOCK => decode_bc2_block_u32(lo, hi, &mut dst.px),
            VK_FORMAT_BC3_UNORM_BLOCK => decode_bc3_block_u32(lo, hi, &mut dst.px),
            VK_FORMAT_BC7_UNORM_BLOCK => decode_bc7_block_u32(lo, hi, &mut dst.px),
            _ => dst.px = [0u32; 16],
        }
        dst.px.as_ptr()
    })
}

/// Decodes a single texel `(lx, ly)` in `0..4 × 0..4` from any BC1–BC7 block using
/// the thread-local content-tagged decoded block cache.
///
/// # Safety
/// `block_ptr` must point to at least `bc_block_bytes(fmt)` readable bytes.
#[inline]
pub unsafe fn decode_bc_texel(fmt: u32, block_ptr: *const u8, lx: u32, ly: u32) -> [f32; 4] {
    let idx = ((ly & 3) * 4 + (lx & 3)) as usize;
    if is_bc_8bit_format(fmt) {
        let p = *get_bc_8bit_block(fmt, block_ptr).add(idx);
        const INV255: f32 = 1.0 / 255.0;
        let r = (p & 0xFF) as u8;
        let g = ((p >> 8) & 0xFF) as u8;
        let b = ((p >> 16) & 0xFF) as u8;
        let a = (p >> 24) as f32 * INV255;
        return if is_bc_srgb_format(fmt) {
            [
                srgb_u8_to_linear(r),
                srgb_u8_to_linear(g),
                srgb_u8_to_linear(b),
                a,
            ]
        } else {
            [r as f32 * INV255, g as f32 * INV255, b as f32 * INV255, a]
        };
    }

    let is_16b = bc_block_bytes(fmt) == 16;
    let lo = read_le_u64(block_ptr);
    let hi = if is_16b {
        read_le_u64(block_ptr.add(8))
    } else {
        0
    };
    let set = hash_bc_key(lo, hi, fmt) & (BC_F32_SETS - 1);
    BC_F32_CACHE.with(|cell| {
        let opt = &mut *cell.get();
        let cache = opt.get_or_insert_with(BcBlockF32Cache::new_boxed);
        let base = set << 1;
        let e0 = &cache.entries[base];
        if e0.lo == lo && e0.hi == hi && e0.fmt == fmt {
            cache.victim[set] = 1;
            return e0.px[idx];
        }
        let e1 = &cache.entries[base + 1];
        if e1.lo == lo && e1.hi == hi && e1.fmt == fmt {
            cache.victim[set] = 0;
            return e1.px[idx];
        }
        let way = cache.victim[set] as usize;
        cache.victim[set] = (way ^ 1) as u8;
        let dst = &mut cache.entries[base + way];
        dst.lo = lo;
        dst.hi = hi;
        dst.fmt = fmt;
        match fmt {
            VK_FORMAT_BC4_UNORM_BLOCK | VK_FORMAT_BC4_SNORM_BLOCK => {
                let r = decode_bc4_channel_f32(lo, fmt == VK_FORMAT_BC4_SNORM_BLOCK);
                for i in 0..16 {
                    dst.px[i] = [r[i], 0.0, 0.0, 1.0];
                }
            }
            VK_FORMAT_BC5_UNORM_BLOCK | VK_FORMAT_BC5_SNORM_BLOCK => {
                let signed = fmt == VK_FORMAT_BC5_SNORM_BLOCK;
                let r = decode_bc4_channel_f32(lo, signed);
                let g = decode_bc4_channel_f32(hi, signed);
                for i in 0..16 {
                    dst.px[i] = [r[i], g[i], 0.0, 1.0];
                }
            }
            VK_FORMAT_BC6H_UFLOAT_BLOCK => decode_bc6h_block_f32(lo, hi, false, &mut dst.px),
            VK_FORMAT_BC6H_SFLOAT_BLOCK => decode_bc6h_block_f32(lo, hi, true, &mut dst.px),
            _ => dst.px = [[0.0, 0.0, 0.0, 1.0]; 16],
        }
        dst.px[idx]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bc1_rgb_and_rgba_opaque_and_punchthrough() {
        // c0 = pure red (0xF800), c1 = pure blue (0x001F), c0 > c1 -> 4-color mode
        // Texels 0..4 use indices 0, 1, 2, 3.
        let w = 0xF800u64 | (0x001Fu64 << 16) | ((0u64 | (1 << 2) | (2 << 4) | (3 << 6)) << 32);
        let blk = w.to_le_bytes();
        let p0 = unsafe { decode_bc_texel(VK_FORMAT_BC1_RGB_UNORM_BLOCK, blk.as_ptr(), 0, 0) };
        let p1 = unsafe { decode_bc_texel(VK_FORMAT_BC1_RGB_UNORM_BLOCK, blk.as_ptr(), 1, 0) };
        let p2 = unsafe { decode_bc_texel(VK_FORMAT_BC1_RGB_UNORM_BLOCK, blk.as_ptr(), 2, 0) };
        let p3 = unsafe { decode_bc_texel(VK_FORMAT_BC1_RGB_UNORM_BLOCK, blk.as_ptr(), 3, 0) };
        assert_eq!(p0, [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(p1, [0.0, 0.0, 1.0, 1.0]);
        assert!((p2[0] - 2.0 / 3.0).abs() < 0.01 && (p2[2] - 1.0 / 3.0).abs() < 0.01);
        assert!((p3[0] - 1.0 / 3.0).abs() < 0.01 && (p3[2] - 2.0 / 3.0).abs() < 0.01);

        // c0 <= c1: index 3 -> (0,0,0,1) for BC1_RGB, (0,0,0,0) for BC1_RGBA
        let w_pt = 0x001Fu64 | (0xF800u64 << 16) | (3u64 << 32);
        let blk_pt = w_pt.to_le_bytes();
        let rgb3 = unsafe { decode_bc_texel(VK_FORMAT_BC1_RGB_UNORM_BLOCK, blk_pt.as_ptr(), 0, 0) };
        let rgba3 =
            unsafe { decode_bc_texel(VK_FORMAT_BC1_RGBA_UNORM_BLOCK, blk_pt.as_ptr(), 0, 0) };
        assert_eq!(rgb3, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(rgba3, [0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn bc2_and_bc3_alpha_and_forced_4color_mode() {
        // c0 == 0, c1 == 0xFFFF (c0 < c1, yet BC2/BC3 MUST use 4-color mode, NOT transparent!).
        let color_w = (0xFFFFu64 << 16) | (3u64 << 32);
        // BC2: texel 0 has 4-bit alpha = 0x8 -> 0x88 (136/255)
        let mut blk2 = [0u8; 16];
        blk2[0..8].copy_from_slice(&0x8u64.to_le_bytes());
        blk2[8..16].copy_from_slice(&color_w.to_le_bytes());
        let p2 = unsafe { decode_bc_texel(VK_FORMAT_BC2_UNORM_BLOCK, blk2.as_ptr(), 0, 0) };
        assert!((p2[0] - 170.0 / 255.0).abs() < 1e-4);
        assert!((p2[3] - 136.0 / 255.0).abs() < 1e-4);

        // BC3: a0 = 0, a1 = 255 (6-value mode), index 7 -> 255, index 6 -> 0
        let alpha_w = (255u64 << 8) | (7u64 << 16) | (6u64 << 19);
        let mut blk3 = [0u8; 16];
        blk3[0..8].copy_from_slice(&alpha_w.to_le_bytes());
        blk3[8..16].copy_from_slice(&color_w.to_le_bytes());
        let p3_0 = unsafe { decode_bc_texel(VK_FORMAT_BC3_UNORM_BLOCK, blk3.as_ptr(), 0, 0) };
        let p3_1 = unsafe { decode_bc_texel(VK_FORMAT_BC3_UNORM_BLOCK, blk3.as_ptr(), 1, 0) };
        assert!((p3_0[3] - 1.0).abs() < 1e-6);
        assert_eq!(p3_1[3], 0.0);
    }

    #[test]
    fn bc4_and_bc5_unorm_and_snorm_edge_cases() {
        // BC4 SNORM: r0 = -127 (0x81), r1 = -128 (0x80) -> raw r0 > r1 (8-value mode),
        // both clamp to -1.0, so index 2 must be -1.0 (NOT 6-value mode!).
        let w_s = 0x81u64 | (0x80u64 << 8) | (2u64 << 16);
        let blk_s = w_s.to_le_bytes();
        let ps = unsafe { decode_bc_texel(VK_FORMAT_BC4_SNORM_BLOCK, blk_s.as_ptr(), 0, 0) };
        assert!((ps[0] + 1.0).abs() < 1e-6);
        assert_eq!(ps[1], 0.0);
        assert_eq!(ps[3], 1.0);

        // BC5 UNORM: R=255, G=128
        let mut blk5 = [0u8; 16];
        blk5[0..8].copy_from_slice(&255u64.to_le_bytes());
        blk5[8..16].copy_from_slice(&128u64.to_le_bytes());
        let p5 = unsafe { decode_bc_texel(VK_FORMAT_BC5_UNORM_BLOCK, blk5.as_ptr(), 0, 0) };
        assert!((p5[0] - 1.0).abs() < 1e-6);
        assert!((p5[1] - 128.0 / 255.0).abs() < 1e-6);
        assert_eq!(p5[2], 0.0);
        assert_eq!(p5[3], 1.0);
    }

    #[test]
    fn bc6h_mode10_and_reserved_mode() {
        // Mode 10 (m5 = 3): 1 subset, untransformed, 10b endpoints.
        // Set rw = 0x3FF (max -> 0xFFFF -> f16 0x7BFF = 65504.0), gw = 0, bw = 0; all indices 0.
        let lo = 3u64 | (0x3FFu64 << 5);
        let mut blk = [0u8; 16];
        blk[0..8].copy_from_slice(&lo.to_le_bytes());
        let p = unsafe { decode_bc_texel(VK_FORMAT_BC6H_UFLOAT_BLOCK, blk.as_ptr(), 0, 0) };
        assert_eq!(p, [65504.0, 0.0, 0.0, 1.0]);

        // Reserved mode (m5 = 31) -> (0, 0, 0, 1)
        let mut rblk = [0u8; 16];
        rblk[0] = 0x1F;
        let pr = unsafe { decode_bc_texel(VK_FORMAT_BC6H_SFLOAT_BLOCK, rblk.as_ptr(), 2, 2) };
        assert_eq!(pr, [0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn bc7_mode6_and_invalid_mode0() {
        // Invalid mode (byte0 == 0) -> (0, 0, 0, 0)
        let zblk = [0u8; 16];
        let pz = unsafe { decode_bc_texel(VK_FORMAT_BC7_UNORM_BLOCK, zblk.as_ptr(), 1, 1) };
        assert_eq!(pz, [0.0, 0.0, 0.0, 0.0]);

        // Mode 6 (byte0 = 0b0100_0000 = 0x40, pos=7): 1 subset, 7b RGBA + 1 epb = 8b exact.
        // Set ep0 = (255, 0, 128, 255): R0=0x7F, G0=0, B0=0x40, A0=0x7F, p0=1; index 0 -> ep0.
        let mut bits: u128 = 1u128 << 6;
        bits |= 0x7Fu128 << 7; // R0 = 127
        bits |= 0x40u128 << 35; // B0 = 64
        bits |= 0x7Fu128 << 49; // A0 = 127
        bits |= 1u128 << 63; // p0 = 1 -> R0=255, G0=1, B0=129, A0=255
        let blk = bits.to_le_bytes();
        let p = unsafe { decode_bc_texel(VK_FORMAT_BC7_UNORM_BLOCK, blk.as_ptr(), 0, 0) };
        assert!((p[0] - 1.0).abs() < 1e-6);
        assert!((p[1] - 1.0 / 255.0).abs() < 1e-6);
        assert!((p[2] - 129.0 / 255.0).abs() < 1e-6);
        assert!((p[3] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn bc_mismatched_block_bytes_does_not_oob_and_border_channels_exact() {
        use crate::abi::{
            DescriptorImageBinding, DescriptorSamplerBinding, DescriptorTable, IMG_LAYOUT_BC,
        };
        use crate::texture::{vrooom_image_fetch_quad, vrooom_sample_2d_quad};

        // Regression test for NEW-BC-1: 8-byte BC1 buffer reinterpreted as 16-byte BC7
        // must fail the `block_bytes < req_bytes` check cleanly without an 8-byte OOB read.
        let mut small_buf = [0xAAu8; 8];
        let mut img = DescriptorImageBinding {
            ptr: small_buf.as_mut_ptr(),
            size: 8,
            width: 4,
            height: 4,
            depth: 1,
            format: VK_FORMAT_BC7_UNORM_BLOCK,
            bpp: 8,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
            view_type: 1,
            block_w: 4,
            block_h: 4,
            layout_kind: IMG_LAYOUT_BC,
            ..Default::default()
        };
        img.mip0_stride = 8;
        let samp = DescriptorSamplerBinding {
            address_u: 3, // CLAMP_TO_BORDER
            address_v: 3,
            border_color: 2, // FLOAT_OPAQUE_BLACK
            ..Default::default()
        };
        let mut desc = DescriptorTable::default();
        desc.images[0][0] = img;
        desc.samplers[0][0] = samp;

        let u4 = [0.5f32; 4];
        let v4 = [0.5f32; 4];
        let zero4 = [0.0f32; 4];
        let mut out_rgba = [9.0f32; 16];
        vrooom_sample_2d_quad(
            &desc,
            0,
            0,
            u4.as_ptr(),
            v4.as_ptr(),
            zero4.as_ptr(),
            0,
            out_rgba.as_mut_ptr(),
        );
        assert_eq!(&out_rgba[0..4], &[0.0; 4]);
        assert_eq!(&out_rgba[12..16], &[1.0; 4]);

        let coords_x = [0i32; 4];
        let coords_y = [0i32; 4];
        let coords_z = [0i32; 4];
        out_rgba = [9.0f32; 16];
        vrooom_image_fetch_quad(
            &desc,
            0,
            coords_x.as_ptr(),
            coords_y.as_ptr(),
            coords_z.as_ptr(),
            0,
            out_rgba.as_mut_ptr(),
        );
        assert_eq!(&out_rgba[0..4], &[0.0; 4]);
        assert_eq!(&out_rgba[12..16], &[1.0; 4]);

        // Also check BC4 (1-ch) and BC1_RGB (3-ch) CLAMP_TO_BORDER opaque white leaves missing
        // channels at (0, 0, 1) per Vulkan §16.8.1.
        let mut bc4_buf = [0u8; 8];
        let mut img_bc4 = DescriptorImageBinding {
            ptr: bc4_buf.as_mut_ptr(),
            size: 8,
            width: 4,
            height: 4,
            depth: 1,
            format: VK_FORMAT_BC4_UNORM_BLOCK,
            bpp: 8,
            mip_count: 1,
            layer_count: 1,
            view_type: 1,
            block_w: 4,
            block_h: 4,
            layout_kind: IMG_LAYOUT_BC,
            ..Default::default()
        };
        img_bc4.mip0_stride = 8;
        let samp_white = DescriptorSamplerBinding {
            address_u: 3, // CLAMP_TO_BORDER
            address_v: 3,
            border_color: 4, // FLOAT_OPAQUE_WHITE
            ..Default::default()
        };
        desc.images[0][0] = img_bc4;
        desc.samplers[0][0] = samp_white;
        let oob = [2.0f32; 4];
        out_rgba = [9.0f32; 16];
        vrooom_sample_2d_quad(
            &desc,
            0,
            0,
            oob.as_ptr(),
            oob.as_ptr(),
            zero4.as_ptr(),
            0,
            out_rgba.as_mut_ptr(),
        );
        assert_eq!(out_rgba[0], 1.0);
        assert_eq!(
            out_rgba[4], 0.0,
            "BC4 border G must be 0.0 (1-channel format)"
        );
        assert_eq!(
            out_rgba[8], 0.0,
            "BC4 border B must be 0.0 (1-channel format)"
        );
        assert_eq!(out_rgba[12], 1.0);

        // Defense-in-depth: mismatched ASTC_12x12 backing (block_w=12, block_h=12) viewed as
        // ASTC_4x4_SRGB must be rejected before indexing the 64-texel AstcSrgb8Entry cache!
        let mut astc_buf = [0u8; 64];
        let mut img_astc_bad = DescriptorImageBinding {
            ptr: astc_buf.as_mut_ptr(),
            size: 64,
            width: 12,
            height: 12,
            depth: 1,
            format: 158, // VK_FORMAT_ASTC_4x4_SRGB_BLOCK
            bpp: 16,
            mip_count: 1,
            layer_count: 1,
            view_type: 1,
            block_w: 12,
            block_h: 12,
            layout_kind: crate::abi::IMG_LAYOUT_ASTC_LDR,
            ..Default::default()
        };
        img_astc_bad.mip0_stride = 16;
        desc.images[0][0] = img_astc_bad;
        desc.samplers[0][0] = DescriptorSamplerBinding::default();
        let hi_uv = [0.95f32; 4]; // lands on (lx=11, ly=11) -> index 143 if unguarded
        out_rgba = [9.0f32; 16];
        vrooom_sample_2d_quad(
            &desc,
            0,
            0,
            hi_uv.as_ptr(),
            hi_uv.as_ptr(),
            zero4.as_ptr(),
            0,
            out_rgba.as_mut_ptr(),
        );
        assert_eq!(&out_rgba[0..4], &[0.0; 4]);
        // ASTC 4x4 SRGB has an alpha channel, so VK_KHR_robustness2 OOB returns [0, 0, 0, 0].
        assert_eq!(&out_rgba[12..16], &[0.0; 4]);
    }
}
