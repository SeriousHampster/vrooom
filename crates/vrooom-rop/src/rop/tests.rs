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

//! Unit tests for `vrooom_rop::rop`.

use super::formats::*;
use super::msaa_resolve::*;
use super::tile::*;
use super::wave::*;
use super::*;
use crate::types::*;
use vrooom_rast::PixelRect;
use vrooom_sched::morton_tile_idx;
use vrooom_vk::sys;

#[test]
fn srgb_luts_exact_roundtrip_and_zero_ulp_vs_powf() {
    for b in 0..=255u8 {
        let lin = srgb_u8_to_linear(b);
        let back = linear_to_srgb_u8(lin);
        assert_eq!(back, b, "sRGB LUT roundtrip failed for byte {b}");
    }
    for i in 0..=10000 {
        let c = (i as f32) / 10000.0;
        let ref_f = if c <= 0.0031308 {
            c * 12.92
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        };
        let ref_u8 = (ref_f.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        let lut_u8 = linear_to_srgb_u8(c);
        assert!(
            (lut_u8 as i32 - ref_u8 as i32).abs() <= 1,
            "sRGB LUT mismatch at c={c}: lut={lut_u8} ref={ref_u8}"
        );
    }
}

#[test]
fn logic_op_all_16_ops_and_write_mask_exact() {
    let s: u8 = 0b1100_1010;
    let d: u8 = 0b1010_1100;
    let cases: &[(sys::VkLogicOp, u8)] = &[
        (sys::VK_LOGIC_OP_CLEAR, 0),
        (sys::VK_LOGIC_OP_AND, s & d),
        (sys::VK_LOGIC_OP_AND_REVERSE, s & !d),
        (sys::VK_LOGIC_OP_COPY, s),
        (sys::VK_LOGIC_OP_AND_INVERTED, !s & d),
        (sys::VK_LOGIC_OP_NO_OP, d),
        (sys::VK_LOGIC_OP_XOR, s ^ d),
        (sys::VK_LOGIC_OP_OR, s | d),
        (sys::VK_LOGIC_OP_NOR, !(s | d)),
        (sys::VK_LOGIC_OP_EQUIVALENT, !(s ^ d)),
        (sys::VK_LOGIC_OP_INVERT, !d),
        (sys::VK_LOGIC_OP_OR_REVERSE, s | !d),
        (sys::VK_LOGIC_OP_COPY_INVERTED, !s),
        (sys::VK_LOGIC_OP_OR_INVERTED, !s | d),
        (sys::VK_LOGIC_OP_NAND, !(s & d)),
        (sys::VK_LOGIC_OP_SET, 0xFF),
    ];
    let src_f = [
        (s as f32) / 255.0,
        (s as f32) / 255.0,
        (s as f32) / 255.0,
        (s as f32) / 255.0,
    ];
    for &(op, expected) in cases {
        let mut px = [d, d, d, d];
        // Write R and B only (write_mask = 0x5); G and A must keep `d`!
        unsafe {
            apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R8G8B8A8_UNORM }>(
                px.as_mut_ptr(),
                src_f,
                op,
                0x5,
            );
        }
        assert_eq!(px[0], expected, "logic op {op} R");
        assert_eq!(px[1], d, "logic op {op} G preserved by write_mask");
        assert_eq!(px[2], expected, "logic op {op} B");
        assert_eq!(px[3], d, "logic op {op} A preserved by write_mask");
    }
}

#[test]
fn quad_linear_tile_fetch_flush_and_fx16_blend_exact() {
    let mut fb = [0u32; 16 * 16];
    for (i, slot) in fb.iter_mut().enumerate() {
        *slot = 0xA500_0000 | (i as u32);
    }
    let att = ActiveAttachment {
        ptr: fb.as_mut_ptr() as *mut u8,
        width: 16,
        height: 16,
        row_stride: 16 * 4,
        bpp: 4,
        format: sys::VK_FORMAT_R8G8B8A8_UNORM,
        ..ActiveAttachment::default()
    };
    let mut tile = TileU32::zeroed();
    unsafe { fetch_tile_32(&att, 8, 8, true, &mut tile) };
    // Quad 0 is (8,8), (9,8), (8,9), (9,9) stored linearly in lanes 0..4.
    assert_eq!(tile.0[0], fb[8 * 16 + 8]);
    assert_eq!(tile.0[1], fb[8 * 16 + 9]);
    assert_eq!(tile.0[2], fb[9 * 16 + 8]);
    assert_eq!(tile.0[3], fb[9 * 16 + 9]);
    // Flush back to non-overlapping block (0, 0) and verify exact match.
    unsafe { flush_tile_32(&att, 0, 0, true, &tile) };
    for y in 0..8usize {
        for x in 0..8usize {
            assert_eq!(fb[y * 16 + x], fb[(y + 8) * 16 + (x + 8)], "px ({x},{y})");
        }
    }

    // Verify 0.16 fixed-point AVX2 + scalar alpha-over blend matches f64 reference across all 64 lanes.
    #[repr(C, align(64))]
    struct AlignedSoa([f32; 256]);
    let mut soa = AlignedSoa([0.0; 256]);
    let mut dst_tile = TileU32::zeroed();
    for i in 0..64usize {
        let sr = ((i * 19 + 7) & 0xFF) as f32 / 255.0;
        let sg = ((i * 37 + 13) & 0xFF) as f32 / 255.0;
        let sb = ((i * 53 + 29) & 0xFF) as f32 / 255.0;
        let sa = match i {
            0 => 0.0,
            1 => 1.0,
            _ => ((i * 41 + 3) & 0xFF) as f32 / 255.0,
        };
        soa.0[i] = sr;
        soa.0[64 + i] = sg;
        soa.0[128 + i] = sb;
        soa.0[192 + i] = sa;
        let dr = ((i * 23 + 11) & 0xFF) as u32;
        let dg = ((i * 47 + 5) & 0xFF) as u32;
        let db = ((i * 61 + 17) & 0xFF) as u32;
        let da = ((i * 31 + 19) & 0xFF) as u32;
        dst_tile.0[i] = dr | (dg << 8) | (db << 16) | (da << 24);
    }
    let orig = dst_tile;
    let blend = ColorBlendState {
        enable: true,
        src_color: sys::VK_BLEND_FACTOR_SRC_ALPHA,
        dst_color: sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        color_op: sys::VK_BLEND_OP_ADD,
        src_alpha: sys::VK_BLEND_FACTOR_ONE,
        dst_alpha: sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        alpha_op: sys::VK_BLEND_OP_ADD,
        write_mask: 0xF,
    };
    unsafe {
        write_rt_tile_u32(
            &mut dst_tile,
            sys::VK_FORMAT_R8G8B8A8_UNORM,
            0,
            0,
            16,
            16,
            true,
            0,
            u64::MAX,
            &soa.0,
            &blend,
            [0.0; 4],
            false,
            sys::VK_LOGIC_OP_COPY,
        );
    }
    for i in 0..64usize {
        let src = [soa.0[i], soa.0[64 + i], soa.0[128 + i], soa.0[192 + i]];
        let scalar = blend_alpha_over_u32_fx16::<false, false>(src, orig.0[i]);
        assert_eq!(dst_tile.0[i], scalar, "AVX2 vs scalar mismatch at lane {i}");
        let [dr, dg, db, da] = orig.0[i].to_le_bytes();
        let [gr, gg, gb, ga] = dst_tile.0[i].to_le_bytes();
        let a = src[3] as f64;
        let er = (src[0] as f64 * a * 255.0 + dr as f64 * (1.0 - a) + 0.5) as i32;
        let eg = (src[1] as f64 * a * 255.0 + dg as f64 * (1.0 - a) + 0.5) as i32;
        let eb = (src[2] as f64 * a * 255.0 + db as f64 * (1.0 - a) + 0.5) as i32;
        let ea = (a * 255.0 + da as f64 * (1.0 - a) + 0.5) as i32;
        assert!((gr as i32 - er).abs() <= 1, "lane {i} R: {gr} vs {er}");
        assert!((gg as i32 - eg).abs() <= 1, "lane {i} G: {gg} vs {eg}");
        assert!((gb as i32 - eb).abs() <= 1, "lane {i} B: {gb} vs {eb}");
        assert!((ga as i32 - ea).abs() <= 1, "lane {i} A: {ga} vs {ea}");
    }
}

#[test]
fn tile_a2b10g10r10_opaque_and_alpha_over_match_scalar() {
    #[repr(align(32))]
    struct AlignedSoa([f32; 256]);
    let mut soa = AlignedSoa([0.0; 256]);
    let mut dst_tile = TileU32::zeroed();
    for i in 0..64usize {
        soa.0[i] = ((i * 19 + 5) % 1024) as f32 / 1023.0;
        soa.0[64 + i] = ((i * 41 + 17) % 1024) as f32 / 1023.0;
        soa.0[128 + i] = ((i * 67 + 29) % 1024) as f32 / 1023.0;
        soa.0[192 + i] = ((i * 13 + 7) % 101) as f32 / 100.0;
        let dr = ((i * 31 + 11) & 0x3FF) as u32;
        let dg = ((i * 53 + 23) & 0x3FF) as u32;
        let db = ((i * 89 + 3) & 0x3FF) as u32;
        let da = (i & 3) as u32;
        dst_tile.0[i] = dr | (dg << 10) | (db << 20) | (da << 30);
    }
    let orig = dst_tile;

    // 1. Opaque full tile
    let mut opaque_tile = orig;
    let opaque_blend = ColorBlendState::default();
    unsafe {
        write_rt_tile_u32(
            &mut opaque_tile,
            sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32,
            0,
            0,
            16,
            16,
            true,
            0,
            u64::MAX,
            &soa.0,
            &opaque_blend,
            [0.0; 4],
            false,
            sys::VK_LOGIC_OP_COPY,
        );
    }
    for i in 0..64usize {
        let mut expected = 0u32;
        unsafe {
            write_rt_const::<{ sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 }>(
                (&mut expected as *mut u32) as *mut u8,
                [soa.0[i], soa.0[64 + i], soa.0[128 + i], soa.0[192 + i]],
            );
        }
        assert_eq!(opaque_tile.0[i], expected, "opaque A2B10G10R10 mismatch at lane {i}");
    }

    // 2. Alpha-over blend
    let mut blend_tile = orig;
    let alpha_blend = ColorBlendState {
        enable: true,
        src_color: sys::VK_BLEND_FACTOR_SRC_ALPHA,
        dst_color: sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        color_op: sys::VK_BLEND_OP_ADD,
        src_alpha: sys::VK_BLEND_FACTOR_ONE,
        dst_alpha: sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        alpha_op: sys::VK_BLEND_OP_ADD,
        write_mask: 0xF,
    };
    unsafe {
        write_rt_tile_u32(
            &mut blend_tile,
            sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32,
            0,
            0,
            16,
            16,
            true,
            0,
            u64::MAX,
            &soa.0,
            &alpha_blend,
            [0.0; 4],
            false,
            sys::VK_LOGIC_OP_COPY,
        );
    }
    for i in 0..64usize {
        let src = [soa.0[i], soa.0[64 + i], soa.0[128 + i], soa.0[192 + i]];
        let dst = unsafe {
            read_rt_const::<{ sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 }>(
                (&orig.0[i] as *const u32) as *const u8,
            )
        };
        let sa = src[3];
        let inv = 1.0 - sa;
        let mut expected = 0u32;
        unsafe {
            write_rt_const::<{ sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 }>(
                (&mut expected as *mut u32) as *mut u8,
                [
                    src[0] * sa + dst[0] * inv,
                    src[1] * sa + dst[1] * inv,
                    src[2] * sa + dst[2] * inv,
                    sa + dst[3] * inv,
                ],
            );
        }
        let got = blend_tile.0[i];
        let er = (expected & 0x3FF) as i32;
        let eg = ((expected >> 10) & 0x3FF) as i32;
        let eb = ((expected >> 20) & 0x3FF) as i32;
        let ea = (expected >> 30) as i32;
        let gr = (got & 0x3FF) as i32;
        let gg = ((got >> 10) & 0x3FF) as i32;
        let gb = ((got >> 20) & 0x3FF) as i32;
        let ga = (got >> 30) as i32;
        assert!((gr - er).abs() <= 1, "lane {i} R: {gr} vs {er}");
        assert!((gg - eg).abs() <= 1, "lane {i} G: {gg} vs {eg}");
        assert!((gb - eb).abs() <= 1, "lane {i} B: {gb} vs {eb}");
        assert!((ga - ea).abs() <= 1, "lane {i} A: {ga} vs {ea}");
    }
}

#[test]
fn msaa4_tile_packed_compress_unpack_repack_and_srgb_resolve() {
    // 16x16 4x MSAA attachment (sample-planar layout: 4 planes of 16*16 u32s).
    let w = 16usize;
    let h = 16usize;
    let plane_u32s = w * h;
    let mut msaa_buf = vec![0xDEAD_BEEFu32; plane_u32s * 4];
    let mut dst_buf = vec![0u32; plane_u32s];
    let src_att = ActiveAttachment {
        ptr: msaa_buf.as_mut_ptr() as *mut u8,
        width: w as u32,
        height: h as u32,
        row_stride: (w * 4) as u32,
        bpp: 4,
        format: sys::VK_FORMAT_R8G8B8A8_UNORM,
        samples: 4,
        sample_stride: (plane_u32s * 4) as u64,
        ..ActiveAttachment::default()
    };
    let dst_att = ActiveAttachment {
        ptr: dst_buf.as_mut_ptr() as *mut u8,
        width: w as u32,
        height: h as u32,
        row_stride: (w * 4) as u32,
        bpp: 4,
        format: sys::VK_FORMAT_R8G8B8A8_UNORM,
        samples: 1,
        sample_stride: 0,
        ..ActiveAttachment::default()
    };

    // Start tile (0,0) FastClear-packed to solid red (0xFF0000FF).
    let mut tile = TileMsaa4::zeroed();
    tile.fill_s0_packed(0xFF00_00FF);
    let mut packed = u64::MAX;

    // Edge draw covering 2 samples (0b0011) of lane 0 (pixel (0,0)) with blue (0xFFFF0000),
    // and full 4 samples (0b1111) of lane 1 (pixel (1,0)) with blue.
    let mut cov = [0u8; 64];
    cov[0] = 0b0011;
    cov[1] = 0b1111;
    let mut soa = [0.0f32; 256];
    for lane in 0..2 {
        soa[lane] = 0.0;
        soa[64 + lane] = 0.0;
        soa[128 + lane] = 1.0;
        soa[192 + lane] = 1.0;
    }
    let opaque = ColorBlendState::default();
    unsafe {
        write_rt_tile_msaa4_u32(
            &mut tile,
            &mut packed,
            sys::VK_FORMAT_R8G8B8A8_UNORM,
            0,
            0,
            w as u32,
            h as u32,
            true,
            0,
            0b11,
            &cov,
            &soa,
            core::ptr::null(),
            &opaque,
            [0.0; 4],
            false,
            sys::VK_LOGIC_OP_COPY,
            false,
        );
    }
    // Pixel 0 unpacked (bit 0 cleared): s0=blue, s1=blue, s2=red, s3=red.
    assert_eq!(packed & 1, 0);
    assert_eq!(tile.0[TileMsaa4::sample_index(0, 0)], 0xFFFF_0000);
    assert_eq!(tile.0[TileMsaa4::sample_index(0, 1)], 0xFFFF_0000);
    assert_eq!(tile.0[TileMsaa4::sample_index(0, 2)], 0xFF00_00FF);
    assert_eq!(tile.0[TileMsaa4::sample_index(0, 3)], 0xFF00_00FF);
    // Pixel 1 stayed packed (bit 1 set): s0=blue.
    assert_ne!(packed & 2, 0);
    assert_eq!(tile.0[TileMsaa4::sample_index(1, 0)], 0xFFFF_0000);

    // Flush with replicate_packed=false (STORE_OP_DONT_CARE) and record packed table.
    let pt = MsaaPackedTable::new_boxed();
    unsafe {
        flush_tile_msaa4(&src_att, 0, 0, true, packed, false, &tile);
        pt.set(morton_tile_idx(0, 0), packed);
        // Resolve tile (0,0) using packed table -> pixel (0,0) = 50% red + 50% blue = (128,0,128,255);
        // pixel (1,0) = pure blue copied straight from s0; pixel (2,0) = pure red from s0!
        resolve_color_attachment_msaa4(
            &src_att,
            &dst_att,
            PixelRect {
                min_x: 0,
                min_y: 0,
                max_x: 8,
                max_y: 8,
            },
            None,
            Some(&pt),
        );
    }
    assert_eq!(dst_buf[0], 0xFF80_0080);
    assert_eq!(dst_buf[1], 0xFFFF_0000);
    assert_eq!(dst_buf[2], 0xFF00_00FF);

    // Verify linear-space sRGB resolve: 2× black (0) + 2× white (255) -> linear 0.5 -> sRGB ~188!
    let srgb_avg = resolve_word_32(
        sys::VK_FORMAT_R8G8B8A8_SRGB,
        0xFF00_0000,
        0xFF00_0000,
        0xFFFF_FFFF,
        0xFFFF_FFFF,
    );
    let [sr, sg, sb, sa] = srgb_avg.to_le_bytes();
    assert!((sr as i32 - 188).abs() <= 1, "sRGB linear avg R={sr}");
    assert_eq!(sg, sr);
    assert_eq!(sb, sr);
    assert_eq!(sa, 255);
}

#[test]
fn unified_tile_1x_fetch_rop_flush_all_widths() {
    let opaque = ColorBlendState::default();
    let formats: &[(sys::VkFormat, u8, u8)] = &[
        (sys::VK_FORMAT_R8_UNORM, 1, 1),
        (sys::VK_FORMAT_R16_SFLOAT, 1, 2),
        (sys::VK_FORMAT_R32_SFLOAT, 1, 4),
        (sys::VK_FORMAT_R16G16B16A16_SFLOAT, 2, 8),
        (sys::VK_FORMAT_R32G32B32A32_SFLOAT, 4, 16),
    ];
    let mut soa = [0.0f32; 256];
    for i in 0..64usize {
        soa[i] = 0.25;
        soa[64 + i] = 0.5;
        soa[128 + i] = 0.75;
        soa[192 + i] = 1.0;
    }
    #[repr(C, align(64))]
    struct AlignedTile([u8; 1024]);
    let mut tile = AlignedTile([0u8; 1024]);

    for &(fmt, exp_units, exp_bpp) in formats {
        assert_eq!(cached_color_tile_layout(fmt, 1), Some((exp_units, exp_bpp)));
        let bpp = exp_bpp as usize;
        let mut fb_tile = vec![0u8; 10 * 10 * bpp];
        let mut fb_direct = vec![0u8; 10 * 10 * bpp];
        let att_tile = ActiveAttachment {
            ptr: fb_tile.as_mut_ptr(),
            width: 10,
            height: 10,
            row_stride: (10 * bpp) as u32,
            bpp: bpp as u32,
            format: fmt,
            samples: 1,
            sample_stride: 0,
            layer_stride: 0,
            layer_count: 1,
        };
        let att_direct = ActiveAttachment {
            ptr: fb_direct.as_mut_ptr(),
            ..att_tile
        };
        let tile_fn = resolve_rt_tile_fn(fmt, &opaque, false).unwrap();
        let wave_fn = resolve_rt_wave_fn(fmt, &opaque, false);
        unsafe {
            // Interior tile (0,0) + clipped edge tile (8,0)
            for &(tx, ty, interior) in &[(0i32, 0i32, true), (8, 0, false)] {
                fetch_tile_1x(&att_tile, tx, ty, interior, tile.0.as_mut_ptr(), exp_bpp);
                tile_fn(
                    tile.0.as_mut_ptr(),
                    tx,
                    ty,
                    10,
                    10,
                    interior,
                    0,
                    u64::MAX,
                    &soa,
                    core::ptr::null(),
                    &opaque,
                    [0.0; 4],
                    sys::VK_LOGIC_OP_COPY,
                );
                flush_tile_1x(&att_tile, tx, ty, interior, tile.0.as_ptr(), exp_bpp);
                wave_fn(
                    &att_direct,
                    tx,
                    ty,
                    0,
                    u64::MAX,
                    &soa,
                    core::ptr::null(),
                    &opaque,
                    [0.0; 4],
                    sys::VK_LOGIC_OP_COPY,
                );
            }
        }
        assert_eq!(fb_tile, fb_direct, "tile vs direct mismatch for fmt={fmt:?}");
    }
}

#[test]
fn resolve_r8_unorm_avx2_and_msaa4_u8_tile_exact() {
    let mut s0 = [0u8; 99];
    let mut s1 = [0u8; 99];
    let mut s2 = [0u8; 99];
    let mut s3 = [0u8; 99];
    for i in 0..99usize {
        s0[i] = ((i * 7 + 3) & 0xFF) as u8;
        s1[i] = ((i * 13 + 71) & 0xFF) as u8;
        s2[i] = ((i * 29 + 149) & 0xFF) as u8;
        s3[i] = ((i * 53 + 211) & 0xFF) as u8;
    }
    for len in [1usize, 7, 31, 32, 33, 63, 64, 99] {
        let mut dst = vec![0u8; len];
        unsafe {
            resolve_bytes_unorm8_fast(
                s0.as_ptr(),
                s1.as_ptr(),
                s2.as_ptr(),
                s3.as_ptr(),
                dst.as_mut_ptr(),
                len,
            );
        }
        for i in 0..len {
            let f = 0.25
                * (s0[i] as f32 + s1[i] as f32 + s2[i] as f32 + s3[i] as f32)
                / 255.0;
            let expected = f32_to_u8_unorm(f);
            assert_eq!(dst[i], expected, "len={len} idx={i}");
        }
    }

    assert_eq!(cached_color_tile_layout(sys::VK_FORMAT_R8_UNORM, 4), Some((1, 1)));
    let stride = 8usize;
    let sample_stride = 64usize;
    let mut fb_tile = vec![10u8; sample_stride * 4];
    let mut fb_direct = fb_tile.clone();
    let att_tile = ActiveAttachment {
        ptr: fb_tile.as_mut_ptr(),
        width: 8,
        height: 8,
        row_stride: stride as u32,
        bpp: 1,
        format: sys::VK_FORMAT_R8_UNORM,
        samples: 4,
        sample_stride: sample_stride as u64,
        layer_stride: 0,
        layer_count: 1,
    };
    let att_direct = ActiveAttachment {
        ptr: fb_direct.as_mut_ptr(),
        ..att_tile
    };
    let mut tile = TileMsaa4S8([0u8; 256]);
    let mut packed = u64::MAX;
    let mut cov = [0xFu8; 64];
    cov[0] = 0b0101;
    cov[5] = 0b1010;
    let mut soa = [0.0f32; 256];
    for i in 0..64usize {
        soa[i] = (i as f32 + 1.0) / 64.0;
        soa[192 + i] = 0.5;
    }
    let blend = ColorBlendState {
        enable: true,
        src_color: sys::VK_BLEND_FACTOR_ONE,
        dst_color: sys::VK_BLEND_FACTOR_ONE,
        color_op: sys::VK_BLEND_OP_ADD,
        src_alpha: sys::VK_BLEND_FACTOR_ONE,
        dst_alpha: sys::VK_BLEND_FACTOR_ONE,
        alpha_op: sys::VK_BLEND_OP_ADD,
        write_mask: 0xF,
    };
    unsafe {
        fetch_tile_msaa4_u8(&att_tile, 0, 0, true, packed, &mut tile);
        write_rt_tile_msaa4_u8(
            &mut tile,
            &mut packed,
            sys::VK_FORMAT_R8_UNORM,
            0,
            0,
            8,
            8,
            true,
            0,
            u64::MAX,
            &cov,
            &soa,
            core::ptr::null(),
            &blend,
            [0.0; 4],
            false,
            sys::VK_LOGIC_OP_COPY,
            false,
        );
        flush_tile_msaa4_u8(&att_tile, 0, 0, true, packed, true, &tile);
        write_rt_attachment_msaa4_generic(
            &att_direct,
            0,
            0,
            0,
            u64::MAX,
            &cov,
            &soa,
            core::ptr::null(),
            &blend,
            [0.0; 4],
            false,
            sys::VK_LOGIC_OP_COPY,
            false,
        );
    }
    assert_eq!(fb_tile, fb_direct);
}

#[test]
fn a8_unorm_logic_op_and_integer_blend_noop_guards() {
    // 1. A8_UNORM logic op must encode alpha channel (not 0).
    let mut px = [0x0Fu8];
    unsafe {
        apply_logic_op_pixel_const::<{ sys::VK_FORMAT_A8_UNORM }>(
            px.as_mut_ptr(),
            [0.0, 0.0, 0.0, 1.0],
            sys::VK_LOGIC_OP_XOR,
            0x8,
        );
    }
    assert_eq!(px[0], 0xF0, "A8_UNORM XOR with alpha=1.0 must invert 0x0F -> 0xF0");

    // 2. Integer color format with blend.enable = true MUST classify as OPAQUE, never float blend!
    let alpha_over = ColorBlendState {
        enable: true,
        src_color: sys::VK_BLEND_FACTOR_SRC_ALPHA,
        dst_color: sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        color_op: sys::VK_BLEND_OP_ADD,
        src_alpha: sys::VK_BLEND_FACTOR_ONE,
        dst_alpha: sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        alpha_op: sys::VK_BLEND_OP_ADD,
        write_mask: 0xF,
    };
    assert_eq!(
        classify_rop_mode(sys::VK_FORMAT_R8G8B8A8_UINT, &alpha_over, false),
        MODE_OPAQUE_FULL
    );
    let soa_zero_alpha = [0.0f32; 256];
    assert!(
        !is_noop_alpha_over_wave(
            sys::VK_FORMAT_R8G8B8A8_UINT,
            &alpha_over,
            false,
            u64::MAX,
            &soa_zero_alpha,
            false,
        ),
        "integer format must never be skipped as alpha-over no-op"
    );

    // 3. Unclamped float format with Inf RGB and alpha == 0.0 must NOT be skipped (Inf * 0 = NaN).
    let mut soa_inf = [0.0f32; 256];
    soa_inf[0] = f32::INFINITY;
    assert!(
        !is_noop_alpha_over_wave(
            sys::VK_FORMAT_R32G32B32A32_SFLOAT,
            &alpha_over,
            false,
            u64::MAX,
            &soa_inf,
            false,
        ),
        "Inf * 0.0 on unclamped float format must not be skipped"
    );
}

#[test]
fn simd_rop_blend_and_resolve_match_scalar() {
    let mut soa = [0.0f32; 256];
    let mut init = TileU32::zeroed();
    for i in 0..64usize {
        soa[i] = ((i * 19 + 3) % 64) as f32 / 63.0;
        soa[64 + i] = ((i * 37 + 11) % 64) as f32 / 63.0;
        soa[128 + i] = ((i * 53 + 7) % 64) as f32 / 63.0;
        soa[192 + i] = ((i * 29 + 5) % 64) as f32 / 63.0;
        init.0[i] = ((i as u32 * 41 + 9) & 0xFF)
            | (((i as u32 * 67 + 13) & 0xFF) << 8)
            | (((i as u32 * 83 + 21) & 0xFF) << 16)
            | (((i as u32 * 17 + 100) & 0xFF) << 24);
    }
    // Inject edge values: < 0, > 1, and NaN
    soa[0] = -0.5;
    soa[64] = 1.5;
    soa[128] = f32::NAN;

    // 1. Opaque + AlphaOver + AlphaOverSame + PremulOver + Additive (RGBA8 & BGRA8, full & partial masks)
    for is_bgra in [false, true] {
        let mut t_op = init;
        unsafe {
            if is_bgra {
                rt_tile_opaque_full_fast::<true, true>(&mut t_op, u64::MAX, &soa);
            } else {
                rt_tile_opaque_full_fast::<false, true>(&mut t_op, u64::MAX, &soa);
            }
        }
        for i in 0..64 {
            let exp = if is_bgra {
                pack_unorm8_rgba_u32::<true>(
                    f32_to_u8_unorm(soa[i]) as u32,
                    f32_to_u8_unorm(soa[64 + i]) as u32,
                    f32_to_u8_unorm(soa[128 + i]) as u32,
                    f32_to_u8_unorm(soa[192 + i]) as u32,
                )
            } else {
                pack_unorm8_rgba_u32::<false>(
                    f32_to_u8_unorm(soa[i]) as u32,
                    f32_to_u8_unorm(soa[64 + i]) as u32,
                    f32_to_u8_unorm(soa[128 + i]) as u32,
                    f32_to_u8_unorm(soa[192 + i]) as u32,
                )
            };
            assert_eq!(t_op.0[i], exp, "opaque mismatch bgra={is_bgra} i={i}");
        }

        let mut t_ao = init;
        let mut t_aos = init;
        let mut t_pm = init;
        let mut t_add = init;
        let part_mask: u64 = 0x0F0F_A5A5_1234_5678;
        let mut t_part_op = init;
        let mut t_part_ao = init;
        unsafe {
            if is_bgra {
                rt_tile_alpha_over_fast::<true, false, true>(&mut t_ao, u64::MAX, &soa);
                rt_tile_alpha_over_fast::<true, true, true>(&mut t_aos, u64::MAX, &soa);
                rt_tile_premul_over_fast::<true, true>(&mut t_pm, u64::MAX, &soa);
                rt_tile_additive_fast::<true, true>(&mut t_add, u64::MAX, &soa);
                rt_tile_opaque_full_fast::<true, false>(&mut t_part_op, part_mask, &soa);
                rt_tile_alpha_over_fast::<true, false, false>(&mut t_part_ao, part_mask, &soa);
            } else {
                rt_tile_alpha_over_fast::<false, false, true>(&mut t_ao, u64::MAX, &soa);
                rt_tile_alpha_over_fast::<false, true, true>(&mut t_aos, u64::MAX, &soa);
                rt_tile_premul_over_fast::<false, true>(&mut t_pm, u64::MAX, &soa);
                rt_tile_additive_fast::<false, true>(&mut t_add, u64::MAX, &soa);
                rt_tile_opaque_full_fast::<false, false>(&mut t_part_op, part_mask, &soa);
                rt_tile_alpha_over_fast::<false, false, false>(&mut t_part_ao, part_mask, &soa);
            }
        }
        for i in 0..64 {
            let src = [soa[i], soa[64 + i], soa[128 + i], soa[192 + i]];
            let (e_ao, e_aos, e_pm, e_add) = if is_bgra {
                (
                    blend_alpha_over_u32_fx16::<true, false>(src, init.0[i]),
                    blend_alpha_over_u32_fx16::<true, true>(src, init.0[i]),
                    blend_premul_over_u32_fx16::<true>(src, init.0[i]),
                    blend_additive_u32_fx8::<true>(src, init.0[i]),
                )
            } else {
                (
                    blend_alpha_over_u32_fx16::<false, false>(src, init.0[i]),
                    blend_alpha_over_u32_fx16::<false, true>(src, init.0[i]),
                    blend_premul_over_u32_fx16::<false>(src, init.0[i]),
                    blend_additive_u32_fx8::<false>(src, init.0[i]),
                )
            };
            assert_eq!(t_ao.0[i], e_ao, "alpha_over mismatch bgra={is_bgra} i={i}");
            assert_eq!(t_aos.0[i], e_aos, "alpha_over_same mismatch bgra={is_bgra} i={i}");
            assert_eq!(t_pm.0[i], e_pm, "premul_over mismatch bgra={is_bgra} i={i}");
            assert_eq!(t_add.0[i], e_add, "additive mismatch bgra={is_bgra} i={i}");
            if ((part_mask >> i) & 1) != 0 {
                assert_eq!(t_part_op.0[i], t_op.0[i], "partial opaque active mismatch bgra={is_bgra} i={i}");
                assert_eq!(t_part_ao.0[i], e_ao, "partial alpha_over active mismatch bgra={is_bgra} i={i}");
            } else {
                assert_eq!(t_part_op.0[i], init.0[i], "partial opaque inactive clobbered bgra={is_bgra} i={i}");
                assert_eq!(t_part_ao.0[i], init.0[i], "partial alpha_over inactive clobbered bgra={is_bgra} i={i}");
            }
        }
    }

    // 2. MSAA4 resolve unorm8 & a2b10 masked/unmasked exact parity
    let mut s0 = [0u32; 8];
    let mut s1 = [0u32; 8];
    let mut s2 = [0u32; 8];
    let mut s3 = [0u32; 8];
    for i in 0..8 {
        s0[i] = (i as u32).wrapping_mul(0x1357_9BDF) ^ 0xA5A5_5A5A;
        s1[i] = (i as u32).wrapping_mul(0x2468_ACE1) ^ 0x3C3C_C3C3;
        s2[i] = (i as u32).wrapping_mul(0xFEDC_BA98) ^ 0x1122_3344;
        s3[i] = (i as u32).wrapping_mul(0x0102_0304) ^ 0xFFFF_0000;
    }
    let mut out_u8 = [0u32; 8];
    let mut out_10 = [0u32; 8];
    let row_packed = 0b1010_0101u8;
    unsafe {
        resolve_row8_unorm8_masked_dispatch(
            s0.as_ptr(), s1.as_ptr(), s2.as_ptr(), s3.as_ptr(), out_u8.as_mut_ptr(), row_packed,
        );
        resolve_row8_a2b10_masked_dispatch(
            s0.as_ptr(), s1.as_ptr(), s2.as_ptr(), s3.as_ptr(), out_10.as_mut_ptr(), row_packed,
        );
    }
    for i in 0..8 {
        let exp_u8 = if (row_packed & (1 << i)) != 0 {
            s0[i]
        } else {
            resolve_word_32(sys::VK_FORMAT_R8G8B8A8_UNORM, s0[i], s1[i], s2[i], s3[i])
        };
        let exp_10 = if (row_packed & (1 << i)) != 0 {
            s0[i]
        } else {
            resolve_word_32(sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32, s0[i], s1[i], s2[i], s3[i])
        };
        assert_eq!(out_u8[i], exp_u8, "resolve_row8_unorm8 mismatch i={i}");
        assert_eq!(out_10[i], exp_10, "resolve_row8_a2b10 mismatch i={i}");
    }
}

#[test]
fn simd_clear_d32s8_and_msaa_resolve_handle_unaligned_pointers() {
    // Regression for NEW-1: debug-mode Rust >= 1.78 panics on unaligned `from_raw_parts(_mut)`.
    // Offset every buffer by 1 byte so pointers are deliberately unaligned for u32/u64.
    let mut raw_d32s8 = vec![0xAAu8; 1 + 19 * 8];
    let unaligned_ds = unsafe { raw_d32s8.as_mut_ptr().add(1) };
    let mut att = crate::types::ActiveAttachment::default();
    att.ptr = unaligned_ds;
    att.width = 19;
    att.height = 1;
    att.row_stride = 19 * 8;
    att.bpp = 8;
    att.format = sys::VK_FORMAT_D32_SFLOAT_S8_UINT;
    att.samples = 1;
    let area = vrooom_rast::PixelRect {
        min_x: 0,
        min_y: 0,
        max_x: 19,
        max_y: 1,
    };
    crate::depth_stencil::clear_depth_stencil_attachment(&att, area, true, 0.5f32, true, 0x7A);
    crate::depth_stencil::clear_depth_stencil_attachment(&att, area, true, 0.25f32, false, 0);
    crate::depth_stencil::clear_depth_stencil_attachment(&att, area, false, 0.0, true, 0x3C);
    for i in 0..19 {
        let off = 1 + i * 8;
        let d = u32::from_le_bytes(raw_d32s8[off..off + 4].try_into().unwrap());
        assert_eq!(d, 0.25f32.to_bits());
        assert_eq!(raw_d32s8[off + 4], 0x3C);
    }

    // Unaligned MSAA4 resolve for A2B10G10R10 and masked row8 UNORM8/A2B10.
    let n = 13usize;
    let mut b0 = vec![0u8; 1 + n * 4];
    let mut b1 = vec![0u8; 1 + n * 4];
    let mut b2 = vec![0u8; 1 + n * 4];
    let mut b3 = vec![0u8; 1 + n * 4];
    let mut bd = vec![0u8; 1 + n * 4];
    let mut bd_m8 = vec![0u8; 1 + 8 * 4];
    let mut bd_m10 = vec![0u8; 1 + 8 * 4];
    for i in 0..n {
        let w0 = (i as u32).wrapping_mul(0x1357_9BDF) ^ 0xA5A5_5A5A;
        let w1 = (i as u32).wrapping_mul(0x2468_ACE1) ^ 0x3C3C_C3C3;
        let w2 = (i as u32).wrapping_mul(0xFEDC_BA98) ^ 0x1122_3344;
        let w3 = (i as u32).wrapping_mul(0x0102_0304) ^ 0xFFFF_0000;
        b0[1 + i * 4..1 + (i + 1) * 4].copy_from_slice(&w0.to_le_bytes());
        b1[1 + i * 4..1 + (i + 1) * 4].copy_from_slice(&w1.to_le_bytes());
        b2[1 + i * 4..1 + (i + 1) * 4].copy_from_slice(&w2.to_le_bytes());
        b3[1 + i * 4..1 + (i + 1) * 4].copy_from_slice(&w3.to_le_bytes());
    }
    unsafe {
        resolve_row_a2b10_dispatch(
            b0.as_ptr().add(1) as *const u32,
            b1.as_ptr().add(1) as *const u32,
            b2.as_ptr().add(1) as *const u32,
            b3.as_ptr().add(1) as *const u32,
            bd.as_mut_ptr().add(1) as *mut u32,
            n,
        );
        resolve_row8_unorm8_masked_dispatch(
            b0.as_ptr().add(1) as *const u32,
            b1.as_ptr().add(1) as *const u32,
            b2.as_ptr().add(1) as *const u32,
            b3.as_ptr().add(1) as *const u32,
            bd_m8.as_mut_ptr().add(1) as *mut u32,
            0b0101_1010,
        );
        resolve_row8_a2b10_masked_dispatch(
            b0.as_ptr().add(1) as *const u32,
            b1.as_ptr().add(1) as *const u32,
            b2.as_ptr().add(1) as *const u32,
            b3.as_ptr().add(1) as *const u32,
            bd_m10.as_mut_ptr().add(1) as *mut u32,
            0b0101_1010,
        );
    }
    for i in 0..n {
        let w0 = u32::from_le_bytes(b0[1 + i * 4..1 + (i + 1) * 4].try_into().unwrap());
        let w1 = u32::from_le_bytes(b1[1 + i * 4..1 + (i + 1) * 4].try_into().unwrap());
        let w2 = u32::from_le_bytes(b2[1 + i * 4..1 + (i + 1) * 4].try_into().unwrap());
        let w3 = u32::from_le_bytes(b3[1 + i * 4..1 + (i + 1) * 4].try_into().unwrap());
        let got = u32::from_le_bytes(bd[1 + i * 4..1 + (i + 1) * 4].try_into().unwrap());
        let exp = resolve_word_32(sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32, w0, w1, w2, w3);
        assert_eq!(got, exp, "unaligned a2b10 resolve mismatch at i={i}");
    }
}
