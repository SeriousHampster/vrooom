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

//! Unit tests for `vrooom_tex::texture` (cross-arch SIMD parity, sRGB LUT/poly accuracy,
//! seamless cubemaps, and 64 KiB tile-cached external texture sampling).

use super::formats::*;
use super::quad_fast::*;
use super::scalar_ops::*;
use super::wave_simd::*;
use super::*;
use crate::abi::{
    DescriptorImageBinding, DescriptorSamplerBinding, TexWaveRequest, IMG_CHROMA_UNCACHED_RO,
};

fn fill_rgba8_64b_mips(base_size: usize, mips: usize) -> (Vec<u8>, DescriptorImageBinding) {
    let mut data = Vec::new();
    let mut img = DescriptorImageBinding::default();
    img.width = base_size as u32;
    img.height = base_size as u32;
    img.depth = 1;
    img.format = VK_FORMAT_R8G8B8A8_UNORM;
    img.bpp = 4;
    img.mip_count = mips as u8;
    img.layer_count = 1;
    img.view_type = 1;
    for mip in 0..mips {
        let size = (base_size >> mip).max(1);
        let stride = ((size * 4) + 63) & !63;
        let off = data.len();
        if mip == 0 {
            img.mip0_stride = stride as u32;
        } else {
            img.set_mip_offset(mip as u32, off as u64);
        }
        data.resize(off + size * stride, 0);
        let px = [51 * mip as u8, 0, 0, 255];
        for y in 0..size {
            for x in 0..size {
                let o = off + y * stride + x * 4;
                data[o..o + 4].copy_from_slice(&px);
            }
        }
    }
    img.ptr = data.as_mut_ptr();
    img.size = data.len() as u64;
    img.layer_stride = img.size;
    (data, img)
}

#[test]
fn compressed_wave_bias_varies_within_the_second_quad() {
    // One BC1 block per mip (64-byte aligned mips/strides matching ImageState::new),
    // red at 4x4 (offset 0) and blue at 2x2 (offset 64).
    let mut blocks = [0u8; 128];
    blocks[0..2].copy_from_slice(&[0x00, 0xf8]);
    blocks[64..66].copy_from_slice(&[0x1f, 0x00]);
    let mut img = DescriptorImageBinding::default();
    img.ptr = blocks.as_mut_ptr().cast();
    img.size = blocks.len() as u64;
    img.width = 4;
    img.height = 4;
    img.depth = 1;
    img.format = crate::bc::VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
    img.layout_kind = crate::abi::IMG_LAYOUT_BC;
    img.block_w = 4;
    img.block_h = 4;
    img.bpp = 8;
    img.layer_count = 1;
    img.view_type = 1;
    img.mip_count = 2;
    img.mip0_stride = 64;
    img.set_mip_offset(1, 64);
    img.layer_stride = blocks.len() as u64;

    let mut samp = DescriptorSamplerBinding::default();
    samp.max_lod = 1.0;
    let mut req = TexWaveRequest {
        img: &img,
        samp: &samp,
        flags: SAMPLE_FLAG_BIAS,
        lane_count: 8,
        active_quad_mask: 3,
        lod_offset: 0.0,
        _pad0: 0,
        _pad: [0; 8],
        data: [[0.0; 64]; 4],
    };
    for base in [0, 4] {
        req.data[0][base..base + 4].copy_from_slice(&[0.125, 0.375, 0.125, 0.375]);
        req.data[1][base..base + 4].copy_from_slice(&[0.125, 0.125, 0.375, 0.375]);
    }
    let biases = [1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    req.data[3][..8].copy_from_slice(&biases);
    unsafe { select_wave_compressed_bc_8bit(false)(&mut req) };
    for (lane, bias) in biases.into_iter().enumerate() {
        assert_eq!(req.data[0][lane], 1.0 - bias, "red at lane {lane}");
        assert_eq!(req.data[2][lane], bias, "blue at lane {lane}");
    }
}

#[test]
fn constant_uv_bias_respects_magnification_and_min_lod() {
    // Red 2x2 base level (2 rows * 64B = 128B), blue 1x1 mip at offset 128 (64B).
    let mut pixels = [0u8; 192];
    for y in 0..2 {
        for x in 0..2 {
            pixels[y * 64 + x * 4..y * 64 + x * 4 + 4].copy_from_slice(&[255, 0, 0, 255]);
        }
    }
    pixels[128..132].copy_from_slice(&[0, 0, 255, 255]);
    let mut img = DescriptorImageBinding::default();
    img.ptr = pixels.as_mut_ptr();
    img.size = pixels.len() as u64;
    img.width = 2;
    img.height = 2;
    img.depth = 1;
    img.format = VK_FORMAT_R8G8B8A8_UNORM;
    img.bpp = 4;
    img.layer_count = 1;
    img.view_type = 1;
    img.mip_count = 2;
    img.mip0_stride = 64;
    img.set_mip_offset(1, 128);
    img.layer_stride = pixels.len() as u64;

    let mut samp = DescriptorSamplerBinding::default();
    samp.mip_lod_bias = 1.0;
    samp.max_lod = 1.0;
    samp.min_filter = VK_FILTER_LINEAR;
    let v = [0.25; 4];
    for (step, min_lod, mip) in [(0.0, 0.0, 0), (1e-12, 0.0, 0), (0.5, 0.0, 1), (0.0, 1.0, 1)] {
        samp.min_lod = min_lod;
        let u = [0.0, step, 0.0, step];
        let sample = |sampler: &DescriptorSamplerBinding, flags| {
            let mut out = [0.0; 16];
            sample_2d_quad_resolved::<false>(
                &img,
                sampler,
                u.as_ptr(),
                v.as_ptr(),
                [0.0; 4].as_ptr(),
                flags,
                out.as_mut_ptr(),
            );
            // Linear filtering may introduce a small rounding error on solid colors.
            assert!((out[0] + out[8] - 1.0).abs() < 1e-5);
            u32::from(out[8] > 0.5)
        };
        assert_eq!(sample(&samp, 0), mip, "step={step}, min_lod={min_lod}");
        // Explicit LOD zero still gets the sampler bias.
        assert_eq!(sample(&samp, SAMPLE_FLAG_EXPLICIT_LOD), 1);
        if step == 0.0 {
            samp.anisotropy_enable = 1;
            samp.max_anisotropy = 4.0;
            assert_eq!(sample(&samp, 0), mip);
            samp.anisotropy_enable = 0;
        }

        let plan = unsafe {
            resolve_wave_lod_for_req(
                &img,
                &samp,
                0,
                0.0,
                u.as_ptr(),
                v.as_ptr(),
                std::ptr::null(),
                4,
                1,
                false,
                false,
                true,
            )
        }
        .unwrap()
        .unwrap();
        assert_eq!((plan.m0[0], plan.lin[0]), (mip, mip == 1));
    }
}

#[test]
fn robust_oob_alpha_depends_on_format_components() {
    let mut img = DescriptorImageBinding::default();
    img.format = VK_FORMAT_R8G8B8A8_UNORM;
    assert_eq!(robust_oob_texel(&img, false), [0.0, 0.0, 0.0, 0.0]);
    img.format = VK_FORMAT_R8_UNORM;
    assert_eq!(robust_oob_texel(&img, false), [0.0, 0.0, 0.0, 1.0]);
    img.format = VK_FORMAT_R8G8_UNORM;
    assert_eq!(robust_oob_texel(&img, false), [0.0, 0.0, 0.0, 1.0]);
    img.format = VK_FORMAT_A8_UNORM;
    assert_eq!(robust_oob_texel(&img, false), [0.0, 0.0, 0.0, 0.0]);
    img.format = VK_FORMAT_R8G8B8A8_UINT;
    assert_eq!(robust_oob_texel(&img, true), [0.0, 0.0, 0.0, 0.0]);
    img.format = VK_FORMAT_R8_UINT;
    assert_eq!(
        robust_oob_texel(&img, true),
        [0.0, 0.0, 0.0, f32::from_bits(1)]
    );
}

#[test]
fn simd_srgb_ch_accuracy_and_roundtrip() {
    let mut out = [0.0f32; 256];
    test_srgb_ch_all_256(&mut out);
    assert_eq!(out[0], 0.0, "sRGB 0 must decode to exact 0.0");
    assert_eq!(out[255], 1.0, "sRGB 255 must decode to exact 1.0");
    let mut max_lin_err = 0.0f32;
    let mut max_srgb_lsb = 0.0f32;
    for i in 0..256usize {
        let v = out[i];
        let exact = SRGB_TO_LINEAR_TABLE[i];
        max_lin_err = max_lin_err.max((v - exact).abs());
        let l = v.clamp(0.0, 1.0);
        let srgb_f = if l <= 0.0031308 {
            l * 12.92
        } else {
            1.055 * l.powf(1.0 / 2.4) - 0.055
        } * 255.0;
        max_srgb_lsb = max_srgb_lsb.max((srgb_f - i as f32).abs());
        assert_eq!(
            srgb_f.round() as usize,
            i,
            "sRGB roundtrip mismatch at {i}: decoded={v}, exact={exact}, reencoded={srgb_f}"
        );
    }
    assert!(max_lin_err < 3.5e-4, "max_lin_err={max_lin_err}");
    assert!(max_srgb_lsb < 0.2, "max_srgb_lsb={max_srgb_lsb}");
}

#[test]
fn nearest_mip_ties_choose_lower_level_for_rgba8_and_bc1() {
    // Red 2x2 base level, green 1x1 mip (64-byte aligned mips/strides).
    let mut rgba = [0u8; 192];
    for y in 0..2 {
        for x in 0..2 {
            rgba[y * 64 + x * 4..y * 64 + x * 4 + 4].copy_from_slice(&[255, 0, 0, 255]);
        }
    }
    rgba[128..132].copy_from_slice(&[0, 255, 0, 255]);
    let mut bc = [0u8; 128];
    bc[0..8].copy_from_slice(&0xf800u64.to_le_bytes());
    bc[64..72].copy_from_slice(&0x07e0u64.to_le_bytes());
    for compressed in [false, true] {
        let mut img = DescriptorImageBinding::default();
        img.width = 2;
        img.height = 2;
        img.depth = 1;
        img.view_type = 1;
        img.layer_count = 1;
        img.mip_count = 2;
        img.mip0_stride = 64;
        if compressed {
            img.ptr = bc.as_mut_ptr();
            img.size = bc.len() as u64;
            img.format = crate::bc::VK_FORMAT_BC1_RGB_UNORM_BLOCK;
            img.layout_kind = crate::abi::IMG_LAYOUT_BC;
            img.block_w = 4;
            img.block_h = 4;
            img.bpp = 8;
            img.set_mip_offset(1, 64);
        } else {
            img.ptr = rgba.as_mut_ptr();
            img.size = rgba.len() as u64;
            img.format = VK_FORMAT_R8G8B8A8_UNORM;
            img.bpp = 4;
            img.set_mip_offset(1, 128);
        }
        img.layer_stride = img.size;
        let uv = [0.25; 4];
        for (lod, red) in [(0.25, 1.0), (0.5, 1.0), (0.75, 0.0)] {
            // Pin the LOD so the half-level tie is exact regardless of derivatives.
            let mut samp = DescriptorSamplerBinding::default();
            samp.min_lod = lod;
            samp.max_lod = lod;
            let sample = |flags| {
                let mut out = [0.0; 16];
                sample_2d_quad_resolved::<false>(
                    &img,
                    &samp,
                    uv.as_ptr(),
                    uv.as_ptr(),
                    [0.0; 4].as_ptr(),
                    flags,
                    out.as_mut_ptr(),
                );
                out
            };
            // A zero bias forces per-lane sampling without changing the LOD.
            let scalar = sample(SAMPLE_FLAG_BIAS);
            assert_eq!(
                &scalar[..4],
                &[red; 4],
                "scalar compressed={compressed} lod={lod}"
            );
            assert_eq!(&scalar[4..8], &[1.0 - red; 4]);
            assert_eq!(sample(0), scalar, "quad compressed={compressed} lod={lod}");

            if compressed {
                let mut req = TexWaveRequest {
                    img: &img,
                    samp: &samp,
                    flags: 0,
                    lane_count: 4,
                    active_quad_mask: 1,
                    lod_offset: 0.0,
                    _pad0: 0,
                    _pad: [0; 8],
                    data: [[0.25; 64]; 4],
                };
                unsafe { select_wave_compressed_bc_8bit(false)(&mut req) };
                for (channel, expected) in req.data.iter().zip(scalar.as_chunks::<4>().0) {
                    assert_eq!(&channel[..4], expected, "BC1 wave lod={lod}");
                }
            }
        }
    }
}

#[test]
fn simd_a2b10g10r10_wave_matches_scalar_reference() {
    let w = 8u32;
    let h = 8u32;
    let mut texels = vec![0u32; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let r = (x * 137 + y * 53) & 0x3FF;
            let g = (x * 71 + y * 199) & 0x3FF;
            let b = (x * 211 + y * 97) & 0x3FF;
            let a = (x + y) & 0x3;
            texels[(y * w + x) as usize] = r | (g << 10) | (b << 20) | (a << 30);
        }
    }
    let mut img = DescriptorImageBinding::default();
    img.ptr = texels.as_ptr() as *mut u8;
    img.size = (w * h * 4) as u64;
    img.width = w;
    img.height = h;
    img.depth = 1;
    img.format = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    img.bpp = 4;
    img.mip_count = 1;
    img.layer_count = 1;
    img.view_type = 1;
    img.mip0_stride = w * 4;
    img.layer_stride = (w * h * 4) as u64;

    for linear in [false, true] {
        for addr in [
            VK_SAMPLER_ADDRESS_MODE_REPEAT,
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        ] {
            let mut samp = DescriptorSamplerBinding::default();
            samp.mag_filter = u8::from(linear);
            samp.min_filter = u8::from(linear);
            samp.address_u = addr;
            samp.address_v = addr;
            samp.max_lod = 0.0;

            let mut req_simd = TexWaveRequest {
                img: &img,
                samp: &samp,
                flags: 0,
                lane_count: 16,
                active_quad_mask: 0x000F,
                lod_offset: 0.0,
                _pad0: 0,
                _pad: [0; 8],
                data: [[0.0; 64]; 4],
            };
            for lane in 0..16usize {
                req_simd.data[0][lane] = (lane as f32) * 0.137 - 0.25;
                req_simd.data[1][lane] = (lane as f32) * 0.193 - 0.15;
            }
            let mut req_ref = TexWaveRequest {
                img: req_simd.img,
                samp: req_simd.samp,
                flags: req_simd.flags,
                lane_count: req_simd.lane_count,
                active_quad_mask: req_simd.active_quad_mask,
                lod_offset: req_simd.lod_offset,
                _pad0: 0,
                _pad: [0; 8],
                data: req_simd.data,
            };
            let addr_mode = if addr == VK_SAMPLER_ADDRESS_MODE_REPEAT {
                0
            } else {
                1
            };
            let f = select_wave_2d_single_a2b10g10r10(linear, addr_mode);
            unsafe {
                f(&mut req_simd);
                vrooom_sample_wave_fallback(&mut req_ref);
            }
            for lane in 0..16usize {
                for c in 0..4usize {
                    let diff = (req_simd.data[c][lane] - req_ref.data[c][lane]).abs();
                    assert!(
                        diff <= 1e-5,
                        "A2B10G10R10 mismatch linear={linear} addr={addr} lane={lane} c={c}: simd={} ref={}",
                        req_simd.data[c][lane],
                        req_ref.data[c][lane]
                    );
                }
            }
        }
    }
}

#[test]
fn simd_r8_and_a8_wave_matches_scalar_reference() {
    let w = 13u32;
    let h = 9u32;
    let mut texels = vec![0u8; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            texels[(y * w + x) as usize] = ((x * 29 + y * 53 + 7) & 0xFF) as u8;
        }
    }
    for (fmt, is_alpha) in [(VK_FORMAT_R8_UNORM, false), (VK_FORMAT_A8_UNORM, true)] {
        let mut img = DescriptorImageBinding::default();
        img.ptr = texels.as_mut_ptr();
        img.size = (w * h) as u64;
        img.width = w;
        img.height = h;
        img.depth = 1;
        img.format = fmt;
        img.bpp = 1;
        img.view_type = 1;
        img.mip_count = 1;
        img.layer_count = 1;
        img.mip0_stride = w;
        img.layer_stride = (w * h) as u64;
        for linear in [false, true] {
            for (addr, addr_mode) in [
                (VK_SAMPLER_ADDRESS_MODE_REPEAT, 0u8),
                (VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 1u8),
                (VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT, 2u8),
            ] {
                let mut samp = DescriptorSamplerBinding::default();
                samp.mag_filter = u8::from(linear);
                samp.min_filter = u8::from(linear);
                samp.address_u = addr;
                samp.address_v = addr;
                samp.max_lod = 0.0;
                let mut req_simd = TexWaveRequest {
                    img: &img,
                    samp: &samp,
                    flags: 0,
                    lane_count: 64,
                    active_quad_mask: 0xFFFF,
                    lod_offset: 0.0,
                    _pad0: 0,
                    _pad: [0; 8],
                    data: [[0.0; 64]; 4],
                };
                for lane in 0..64usize {
                    req_simd.data[0][lane] = (lane as f32) * 0.041 - 0.35;
                    req_simd.data[1][lane] = (lane as f32) * 0.037 - 0.25;
                }
                req_simd.data[0][0] = 0.0;
                req_simd.data[1][0] = 0.0;
                req_simd.data[0][1] = 1.0;
                req_simd.data[1][1] = 1.0;
                req_simd.data[0][2] = 0.99999;
                req_simd.data[1][2] = 0.99999;
                let mut req_ref = TexWaveRequest {
                    img: req_simd.img,
                    samp: req_simd.samp,
                    flags: req_simd.flags,
                    lane_count: req_simd.lane_count,
                    active_quad_mask: req_simd.active_quad_mask,
                    lod_offset: req_simd.lod_offset,
                    _pad0: 0,
                    _pad: [0; 8],
                    data: req_simd.data,
                };
                let f = select_wave_2d_single_r8(is_alpha, linear, addr_mode);
                unsafe {
                    f(&mut req_simd);
                    vrooom_sample_wave_fallback(&mut req_ref);
                }
                for lane in 0..64usize {
                    for c in 0..4usize {
                        let diff = (req_simd.data[c][lane] - req_ref.data[c][lane]).abs();
                        assert!(
                            diff <= 1e-5,
                            "R8/A8 mismatch fmt={fmt} linear={linear} addr={addr} lane={lane} c={c}: simd={} ref={}",
                            req_simd.data[c][lane],
                            req_ref.data[c][lane]
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn linear_to_srgb_lut_half_ulp_and_d16s8_exact_stencil_bound() {
    let mut max_err = 0i32;
    for i in 0..=4096 {
        let x = (i as f32) / 4096.0;
        let exact = if x <= 0.0031308 {
            x * 12.92
        } else {
            1.055 * x.powf(1.0 / 2.4) - 0.055
        };
        let expected_u8 = (exact.clamp(0.0, 1.0) * 255.0 + 0.5) as i32;
        let got_u8 = linear_to_srgb_u8(x) as i32;
        max_err = max_err.max((got_u8 - expected_u8).abs());
    }
    assert!(
        max_err <= 1,
        "sRGB LUT max 8-bit rounding error too high: {max_err}"
    );

    let buf = [0x11u8, 0x22, 0xA7];
    let out = unsafe { read_texel_stencil_d16s8(buf.as_ptr()) };
    assert_eq!(out[0].to_bits(), 0xA7);
}

#[test]
fn simd_rgba8_bgra8_srgb_and_cube_match_scalar() {
    let w = 8u32;
    let h = 8u32;
    let mut texels = vec![0u32; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let r = ((x * 37 + y * 19 + 11) & 0xFF) as u32;
            let g = ((x * 73 + y * 41 + 23) & 0xFF) as u32;
            let b = ((x * 13 + y * 97 + 5) & 0xFF) as u32;
            let a = ((x * 59 + y * 29 + 128) & 0xFF) as u32;
            texels[(y * w + x) as usize] = r | (g << 8) | (b << 16) | (a << 24);
        }
    }
    for (fmt, bgra, srgb) in [
        (VK_FORMAT_R8G8B8A8_UNORM, false, false),
        (VK_FORMAT_B8G8R8A8_UNORM, true, false),
        (VK_FORMAT_R8G8B8A8_SRGB, false, true),
        (VK_FORMAT_B8G8R8A8_SRGB, true, true),
    ] {
        let mut img = DescriptorImageBinding::default();
        img.ptr = texels.as_ptr() as *mut u8;
        img.size = (w * h * 4) as u64;
        img.width = w;
        img.height = h;
        img.depth = 1;
        img.format = fmt;
        img.bpp = 4;
        img.mip_count = 1;
        img.layer_count = 1;
        img.view_type = 1;
        img.mip0_stride = w * 4;
        img.layer_stride = (w * h * 4) as u64;
        for linear in [false, true] {
            for (addr, addr_mode) in [
                (VK_SAMPLER_ADDRESS_MODE_REPEAT, 0u8),
                (VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 1u8),
                (VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT, 2u8),
            ] {
                let mut samp = DescriptorSamplerBinding::default();
                samp.mag_filter = u8::from(linear);
                samp.min_filter = u8::from(linear);
                samp.address_u = addr;
                samp.address_v = addr;
                samp.max_lod = 0.0;
                let mut req_neon = crate::abi::TexWaveRequest {
                    img: &img,
                    samp: &samp,
                    flags: 0,
                    lane_count: 64,
                    active_quad_mask: 0xFFFF,
                    lod_offset: 0.0,
                    _pad0: 0,
                    _pad: [0; 8],
                    data: [[0.0; 64]; 4],
                };
                for lane in 0..64usize {
                    req_neon.data[0][lane] = (lane as f32) * 0.043 - 0.31;
                    req_neon.data[1][lane] = (lane as f32) * 0.039 - 0.27;
                }
                let mut req_ref = crate::abi::TexWaveRequest {
                    img: req_neon.img,
                    samp: req_neon.samp,
                    flags: req_neon.flags,
                    lane_count: req_neon.lane_count,
                    active_quad_mask: req_neon.active_quad_mask,
                    lod_offset: req_neon.lod_offset,
                    _pad0: 0,
                    _pad: [0; 8],
                    data: req_neon.data,
                };
                let f = select_wave_2d_single(bgra, srgb, linear, addr_mode);
                unsafe {
                    f(&mut req_neon);
                    vrooom_sample_wave_fallback(&mut req_ref);
                }
                let tol = if srgb { 4e-4 } else { 2e-4 };
                for lane in 0..64usize {
                    for c in 0..4usize {
                        let diff = (req_neon.data[c][lane] - req_ref.data[c][lane]).abs();
                        assert!(
                            diff <= tol,
                            "NEON RGBA8 mismatch fmt={fmt} linear={linear} addr={addr} lane={lane} c={c}: neon={} ref={}",
                            req_neon.data[c][lane],
                            req_ref.data[c][lane]
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn simd_r8_a8_a2b10_and_f16_wave_match_scalar() {
    // R8 / A8 on non-power-of-two texture
    let w = 13u32;
    let h = 9u32;
    let mut r8 = vec![0u8; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            r8[(y * w + x) as usize] = ((x * 29 + y * 53 + 7) & 0xFF) as u8;
        }
    }
    for (fmt, is_alpha) in [(VK_FORMAT_R8_UNORM, false), (VK_FORMAT_A8_UNORM, true)] {
        let mut img = DescriptorImageBinding::default();
        img.ptr = r8.as_mut_ptr();
        img.size = (w * h) as u64;
        img.width = w;
        img.height = h;
        img.depth = 1;
        img.format = fmt;
        img.bpp = 1;
        img.view_type = 1;
        img.mip_count = 1;
        img.layer_count = 1;
        img.mip0_stride = w;
        img.layer_stride = (w * h) as u64;
        for linear in [false, true] {
            let mut samp = DescriptorSamplerBinding::default();
            samp.mag_filter = u8::from(linear);
            samp.min_filter = u8::from(linear);
            samp.address_u = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            samp.address_v = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            samp.max_lod = 0.0;
            let mut req_neon = crate::abi::TexWaveRequest {
                img: &img,
                samp: &samp,
                flags: 0,
                lane_count: 16,
                active_quad_mask: 0x000F,
                lod_offset: 0.0,
                _pad0: 0,
                _pad: [0; 8],
                data: [[0.0; 64]; 4],
            };
            for lane in 0..16usize {
                req_neon.data[0][lane] = (lane as f32) * 0.071 - 0.1;
                req_neon.data[1][lane] = (lane as f32) * 0.067 - 0.05;
            }
            let mut req_ref = crate::abi::TexWaveRequest {
                img: req_neon.img,
                samp: req_neon.samp,
                flags: req_neon.flags,
                lane_count: req_neon.lane_count,
                active_quad_mask: req_neon.active_quad_mask,
                lod_offset: req_neon.lod_offset,
                _pad0: 0,
                _pad: [0; 8],
                data: req_neon.data,
            };
            let f = select_wave_2d_single_r8(is_alpha, linear, 1);
            unsafe {
                f(&mut req_neon);
                vrooom_sample_wave_fallback(&mut req_ref);
            }
            for lane in 0..16usize {
                for c in 0..4usize {
                    let diff = (req_neon.data[c][lane] - req_ref.data[c][lane]).abs();
                    assert!(
                        diff <= 1e-5,
                        "NEON R8/A8 mismatch fmt={fmt} linear={linear} lane={lane} c={c}: neon={} ref={}",
                        req_neon.data[c][lane],
                        req_ref.data[c][lane]
                    );
                }
            }
        }
    }

    // RGBA16F (exercises hardware ARMv8.0-A `fcvtl` instruction!)
    let mut f16_tex = vec![0u16; (8 * 8 * 4) as usize];
    for i in 0..f16_tex.len() {
        // Mix positive, negative, subnormal, zero, and normal half-floats
        let v = match i % 7 {
            0 => 0x0000u16, // +0.0
            1 => 0x3C00u16, // 1.0
            2 => 0xBC00u16, // -1.0
            3 => 0x3800u16, // 0.5
            4 => 0x0001u16, // smallest positive subnormal
            5 => 0x4200u16, // 3.0
            _ => 0x3555u16, // ~0.33325
        };
        f16_tex[i] = v;
    }
    let mut img_f16 = DescriptorImageBinding::default();
    img_f16.ptr = f16_tex.as_mut_ptr() as *mut u8;
    img_f16.size = (8 * 8 * 8) as u64;
    img_f16.width = 8;
    img_f16.height = 8;
    img_f16.depth = 1;
    img_f16.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    img_f16.bpp = 8;
    img_f16.view_type = 1;
    img_f16.mip_count = 1;
    img_f16.layer_count = 1;
    img_f16.mip0_stride = 8 * 8;
    img_f16.layer_stride = (8 * 8 * 8) as u64;
    let mut samp = DescriptorSamplerBinding::default();
    samp.mag_filter = VK_FILTER_LINEAR;
    samp.min_filter = VK_FILTER_LINEAR;
    samp.address_u = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samp.address_v = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samp.max_lod = 0.0;
    let mut req_neon = crate::abi::TexWaveRequest {
        img: &img_f16,
        samp: &samp,
        flags: 0,
        lane_count: 16,
        active_quad_mask: 0x000F,
        lod_offset: 0.0,
        _pad0: 0,
        _pad: [0; 8],
        data: [[0.0; 64]; 4],
    };
    for lane in 0..16usize {
        req_neon.data[0][lane] = (lane as f32) * 0.113 + 0.03;
        req_neon.data[1][lane] = (lane as f32) * 0.097 + 0.07;
    }
    let mut req_ref = crate::abi::TexWaveRequest {
        img: req_neon.img,
        samp: req_neon.samp,
        flags: req_neon.flags,
        lane_count: req_neon.lane_count,
        active_quad_mask: req_neon.active_quad_mask,
        lod_offset: req_neon.lod_offset,
        _pad0: 0,
        _pad: [0; 8],
        data: req_neon.data,
    };
    let f = select_wave_2d_generic_fmt(VK_FORMAT_R16G16B16A16_SFLOAT, false).unwrap();
    unsafe {
        f(&mut req_neon);
        vrooom_sample_wave_fallback(&mut req_ref);
    }
    for lane in 0..16usize {
        for c in 0..4usize {
            let diff = (req_neon.data[c][lane] - req_ref.data[c][lane]).abs();
            assert!(
                diff <= 1e-5,
                "NEON RGBA16F mismatch lane={lane} c={c}: neon={} ref={}",
                req_neon.data[c][lane],
                req_ref.data[c][lane]
            );
        }
    }
}

#[test]
fn integer_cube_gather_averages_texels_not_float_bit_patterns() {
    // One texel per face, in +X, -X, +Y, -Y, +Z, -Z order.
    let mut desc = Box::new(crate::DescriptorTable::default());
    let mut gather = |format, mut faces: [u32; 6]| {
        let img = &mut desc.images[0][0];
        img.ptr = faces.as_mut_ptr().cast();
        img.size = core::mem::size_of_val(&faces) as u64;
        img.width = 1;
        img.height = 1;
        img.depth = 1;
        img.format = format;
        img.bpp = 4;
        img.mip_count = 1;
        img.mip0_stride = 4;
        img.layer_count = 6;
        img.layer_stride = 4;
        img.view_type = VK_IMAGE_VIEW_TYPE_CUBE;

        // Visit all four corners of +X without a major-axis tie.
        let x = [1.0; 4];
        let y = [0.75, 0.75, -0.75, -0.75];
        let mut out = [0.0; 16];
        out[..4].copy_from_slice(&[0.75, -0.75, 0.75, -0.75]);
        vrooom_image_gather_quad(
            &*desc,
            0,
            0,
            x.as_ptr(),
            y.as_ptr(),
            core::ptr::null(),
            SAMPLE_FLAG_DIM_CUBE,
            out.as_mut_ptr(),
        );
        out.map(f32::to_bits)
    };

    // Adding three of these as floats would overflow. All taps must agree.
    let equal = 0x7f7f_ffff;
    assert_eq!(gather(VK_FORMAT_R32_UINT, [equal; 6]), [equal; 16]);

    // The first lane sees +Z, +X, +Y, then their synthesized corner.
    let signed = gather(VK_FORMAT_R32_SINT, [-9i32 as u32, 0, 3, 0, 0, 0]);
    assert_eq!(
        [signed[0], signed[4], signed[8], signed[12]],
        [0, -9i32 as u32, 3, -2i32 as u32]
    );
    let unsigned = gather(VK_FORMAT_R32_UINT, [u32::MAX, 0, u32::MAX, 0, 0, 0]);
    assert_eq!(unsigned[12], 0xaaaa_aaaa);
}

#[test]
fn cube_edge_remap_symmetry_and_corners() {
    for size in [1i32, 4, 8] {
        for face in 0..6u32 {
            // Corners return None
            assert_eq!(remap_cube_edge_coords(face, -1, -1, size), None);
            assert_eq!(remap_cube_edge_coords(face, size, -1, size), None);
            assert_eq!(remap_cube_edge_coords(face, -1, size, size), None);
            assert_eq!(remap_cube_edge_coords(face, size, size, size), None);

            // Every edge step maps strictly onto a DIFFERENT face with valid in-bounds coords.
            for k in 0..size {
                for (x, y) in [(-1, k), (size, k), (k, -1), (k, size)] {
                    let (rf, rx, ry) =
                        remap_cube_edge_coords(face, x, y, size).expect("edge must remap");
                    assert_ne!(rf, face, "edge must leave face {face} for ({x},{y})");
                    assert!(rx >= 0 && rx < size && ry >= 0 && ry < size);
                }
            }
        }
    }
    // Check known Vulkan §16.5.4 seam: +X (0) left edge x=-1 meets +Z (4) right edge x=size-1
    assert_eq!(remap_cube_edge_coords(0, -1, 3, 8), Some((4, 7, 3)));
    // +X (0) right edge x=8 meets -Z (5) left edge x=0
    assert_eq!(remap_cube_edge_coords(0, 8, 3, 8), Some((5, 0, 3)));
    // +X (0) top edge y=-1 meets +Y (2) right edge x=7, y=7-cx
    assert_eq!(remap_cube_edge_coords(0, 2, -1, 8), Some((2, 7, 5)));
}

#[test]
fn cube_seamless_linear_edge_corner_and_continuous_3d_derivs() {
    // 6 faces × 4×4 RGBA8: each face filled with a distinct constant color
    let size = 4u32;
    let face_colors: [[u8; 4]; 6] = [
        [255, 0, 0, 255],   // +X red
        [0, 255, 0, 255],   // -X green
        [0, 0, 255, 255],   // +Y blue
        [255, 255, 0, 255], // -Y yellow
        [0, 255, 255, 255], // +Z cyan
        [255, 0, 255, 255], // -Z magenta
    ];
    let layer_bytes = (size * size * 4) as usize;
    let mut buf = vec![0u8; layer_bytes * 6];
    for f in 0..6usize {
        for px in 0..(size * size) as usize {
            let off = f * layer_bytes + px * 4;
            buf[off..off + 4].copy_from_slice(&face_colors[f]);
        }
    }
    let mut img = DescriptorImageBinding::default();
    img.ptr = buf.as_mut_ptr();
    img.size = buf.len() as u64;
    img.width = size;
    img.height = size;
    img.depth = 1;
    img.format = VK_FORMAT_R8G8B8A8_UNORM;
    img.bpp = 4;
    img.mip_count = 1;
    img.layer_count = 6;
    img.view_type = VK_IMAGE_VIEW_TYPE_CUBE;
    img.mip0_stride = size * 4;
    img.layer_stride = layer_bytes as u64;

    let mut samp = DescriptorSamplerBinding::default();
    samp.mag_filter = VK_FILTER_LINEAR;
    samp.min_filter = VK_FILTER_LINEAR;
    // Even with REPEAT / CLAMP_TO_BORDER, cubemap MUST ignore address mode and blend seamlessly!
    samp.address_u = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    samp.address_v = VK_SAMPLER_ADDRESS_MODE_REPEAT;

    // 1. Mid-edge between +X (red) and +Z (cyan): exact 50/50 blend -> (0.5, 0.5, 0.5, 1.0)
    let edge_px = unsafe { sample_level_cube_seamless(&img, &samp, 0, 0, 0.0, 0.5, true, None) };
    assert!((edge_px[0] - 0.5).abs() < 1e-4, "edge_px={edge_px:?}");
    assert!((edge_px[1] - 0.5).abs() < 1e-4, "edge_px={edge_px:?}");
    assert!((edge_px[2] - 0.5).abs() < 1e-4, "edge_px={edge_px:?}");

    // 2. Corner (+X red, +Y blue, +Z cyan) at (u=0, v=0) on +X:
    // 3 valid taps = (+X, +Z, +Y), 4th corner tap = avg(+X,+Z,+Y) -> overall average = (1/3, 1/3, 2/3, 1.0)
    let corner_px = unsafe { sample_level_cube_seamless(&img, &samp, 0, 0, 0.0, 0.0, true, None) };
    assert!(
        (corner_px[0] - 1.0 / 3.0).abs() < 1e-4,
        "corner_px={corner_px:?}"
    );
    assert!(
        (corner_px[1] - 1.0 / 3.0).abs() < 1e-4,
        "corner_px={corner_px:?}"
    );
    assert!(
        (corner_px[2] - 2.0 / 3.0).abs() < 1e-4,
        "corner_px={corner_px:?}"
    );

    // 3. Continuous 3D derivatives across +X / +Z seam: no LOD spike!
    let (du0, dv0) = cube_uv_derivs_from_3d(0, 1.0, 0.0, 0.99, -0.02, 0.0, 0.02, 64.0);
    let (du1, dv1) = cube_uv_derivs_from_3d(4, 0.98, 0.0, 1.01, -0.02, 0.0, 0.02, 64.0);
    assert!(du0.abs() < 2.0 && du1.abs() < 2.0, "du0={du0} du1={du1}");
    assert!(
        (du0.abs() - du1.abs()).abs() < 0.1,
        "seam deriv mismatch: du0={du0} du1={du1}"
    );
    assert_eq!(dv0, 0.0);
    assert_eq!(dv1, 0.0);

    // 4. Single-mip (maxLevel = 0) minification must still select minFilter (LINEAR),
    //    not magFilter (NEAREST), so edge pixels blend seamlessly across cube faces.
    samp.mag_filter = 0; // VK_FILTER_NEAREST
    samp.min_filter = VK_FILTER_LINEAR;
    samp.min_lod = 0.0;
    samp.max_lod = 1000.0;
    // Large screen-space delta on +X right at the +X/+Z edge (u = 0, v = 0.5) => lambda' > 0.
    let u4 = [1.0f32, 1.0, 1.0, 1.0];
    let v4 = [0.0f32, 0.0, 0.5, 0.5];
    let mut out = [0.0f32; 16];
    out[0..4].copy_from_slice(&[1.0, 0.0, 1.0, 0.0]); // rz: lane0 at (+1,0,+1) seam, lane1 at (+1,0,0) => |du/dx| = 2 texels
    let extra4 = [0.0f32; 4];
    sample_2d_quad_resolved::<false>(
        &img,
        &samp,
        u4.as_ptr(),
        v4.as_ptr(),
        extra4.as_ptr(),
        SAMPLE_FLAG_DIM_CUBE,
        out.as_mut_ptr(),
    );
    // Lane 0 is on the +X (red) / +Z (cyan) seam with minFilter=LINEAR => (0.5, 0.5, 0.5, 1.0).
    assert!(
        (out[0] - 0.5).abs() < 1e-4 && (out[4] - 0.5).abs() < 1e-4,
        "minFilter not selected on maxLevel=0: r={} g={}",
        out[0],
        out[4]
    );

    // 5. Cube-array out-of-range array layer must clamp cube index to (layer_count/6 - 1)
    //    WITHOUT corrupting the face index to face 5 (-Z).
    let mut arr_buf = vec![0u8; layer_bytes * 12]; // 2 cubes
    for c_idx in 0..2usize {
        for f in 0..6usize {
            let col = if c_idx == 1 && f == 0 {
                [10, 20, 30, 255] // cube 1, +X face
            } else {
                [200, 200, 200, 255]
            };
            for px in 0..(size * size) as usize {
                let off = (c_idx * 6 + f) * layer_bytes + px * 4;
                arr_buf[off..off + 4].copy_from_slice(&col);
            }
        }
    }
    let mut arr_img = img;
    arr_img.ptr = arr_buf.as_mut_ptr();
    arr_img.size = arr_buf.len() as u64;
    arr_img.layer_count = 12;
    arr_img.view_type = VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
    samp.mag_filter = 0; // VK_FILTER_NEAREST
    samp.min_filter = 0; // VK_FILTER_NEAREST
    let u4 = [1.0f32; 4];
    let v4 = [0.0f32; 4];
    let mut out_arr = [0.0f32; 16];
    out_arr[0..4].copy_from_slice(&[0.0; 4]); // +X center
    out_arr[4..8].copy_from_slice(&[9.0; 4]); // way past max cube (1) -> must clamp to cube 1, face 0 (+X)
    sample_2d_quad_resolved::<false>(
        &arr_img,
        &samp,
        u4.as_ptr(),
        v4.as_ptr(),
        extra4.as_ptr(),
        SAMPLE_FLAG_DIM_CUBE | SAMPLE_FLAG_ARRAYED,
        out_arr.as_mut_ptr(),
    );
    assert!(
        (out_arr[0] - 10.0 / 255.0).abs() < 1e-3,
        "cube_array clamp corrupted face: r={}",
        out_arr[0]
    );
    assert!(
        (out_arr[4] - 20.0 / 255.0).abs() < 1e-3,
        "cube_array clamp corrupted face: g={}",
        out_arr[4]
    );
    assert!(
        (out_arr[8] - 30.0 / 255.0).abs() < 1e-3,
        "cube_array clamp corrupted face: b={}",
        out_arr[8]
    );
}

#[test]
fn wave_cached_rgba8_simd_matches_scalar_single_and_straddling_tiles() {
    let w = 256u32;
    let h = 256u32;
    let stride = (w as usize) * 4;
    let mut tex = vec![0u8; stride * (h as usize)];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let off = y * stride + x * 4;
            tex[off] = ((x * 7 + y * 3) & 0xFF) as u8;
            tex[off + 1] = ((x * 5 + y * 11 + 40) & 0xFF) as u8;
            tex[off + 2] = ((x * 13 + y * 17 + 90) & 0xFF) as u8;
            tex[off + 3] = ((x * 3 + y * 19 + 128) & 0xFF) as u8;
        }
    }
    let mut img = DescriptorImageBinding::default();
    img.ptr = tex.as_mut_ptr();
    img.size = tex.len() as u64;
    img.width = w;
    img.height = h;
    img.depth = 1;
    img.bpp = 4;
    img.mip_count = 1;
    img.layer_count = 1;
    img.view_type = 1; // VK_IMAGE_VIEW_TYPE_2D
    img.mip0_stride = stride as u32;
    img.chroma_flags = IMG_CHROMA_UNCACHED_RO;

    // 3 UV scenarios:
    // 0: strictly inside tile (0,0) (adjacent + interior)
    // 1: clamped at right/bottom edge (lx0 == lx1)
    // 2: straddling 128x128 tile boundary around (128, 128)
    let scenarios: [([f32; 64], [f32; 64], u16); 3] = [
        (
            core::array::from_fn(|i| (10.25 + (i % 8) as f32 * 1.37) / (w as f32)),
            core::array::from_fn(|i| (14.60 + (i / 8) as f32 * 1.19) / (h as f32)),
            0xFFFF,
        ),
        (
            core::array::from_fn(|i| (254.2 + (i % 8) as f32 * 0.45) / (w as f32)),
            core::array::from_fn(|i| (254.1 + (i / 8) as f32 * 0.45) / (h as f32)),
            0b0101_0010_1001_0110,
        ),
        (
            core::array::from_fn(|i| (124.3 + (i % 8) as f32 * 1.25) / (w as f32)),
            core::array::from_fn(|i| (124.7 + (i / 8) as f32 * 1.25) / (h as f32)),
            0b1011_1101_0110_1001,
        ),
    ];

    for &(addr_u, addr_v, addr_mode) in &[
        (
            VK_SAMPLER_ADDRESS_MODE_REPEAT,
            VK_SAMPLER_ADDRESS_MODE_REPEAT,
            0u8,
        ),
        (
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            1u8,
        ),
        (
            VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT,
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            2u8,
        ),
    ] {
        for bgra in [false, true] {
            for srgb in [false, true] {
                for linear in [false, true] {
                    let mut samp = DescriptorSamplerBinding::default();
                    samp.mag_filter = if linear { VK_FILTER_LINEAR } else { 0 };
                    samp.min_filter = samp.mag_filter;
                    samp.address_u = addr_u;
                    samp.address_v = addr_v;
                    let simd_fn = select_wave_cached_rgba8(bgra, srgb, linear, addr_mode);
                    let scalar_fn: crate::abi::WaveSampleFn = match (bgra, srgb, linear) {
                        (false, false, false) => {
                            vrooom_sample_wave_cached_rgba8::<false, false, false>
                        }
                        (false, false, true) => {
                            vrooom_sample_wave_cached_rgba8::<false, false, true>
                        }
                        (true, false, false) => {
                            vrooom_sample_wave_cached_rgba8::<true, false, false>
                        }
                        (true, false, true) => vrooom_sample_wave_cached_rgba8::<true, false, true>,
                        (false, true, false) => {
                            vrooom_sample_wave_cached_rgba8::<false, true, false>
                        }
                        (false, true, true) => vrooom_sample_wave_cached_rgba8::<false, true, true>,
                        (true, true, false) => vrooom_sample_wave_cached_rgba8::<true, true, false>,
                        (true, true, true) => vrooom_sample_wave_cached_rgba8::<true, true, true>,
                    };
                    let tol = if srgb { 4e-4 } else { 3.5e-5 };

                    for (sc_idx, (us, vs, qmask)) in scenarios.iter().enumerate() {
                        let mut req_simd = TexWaveRequest {
                            img: &img,
                            samp: &samp,
                            flags: 0,
                            lane_count: 64,
                            active_quad_mask: *qmask,
                            lod_offset: 0.0,
                            _pad0: 0,
                            _pad: [0; 8],
                            data: [*us, *vs, [7.5; 64], [-3.25; 64]],
                        };
                        let mut req_ref = TexWaveRequest {
                            img: req_simd.img,
                            samp: req_simd.samp,
                            flags: req_simd.flags,
                            lane_count: req_simd.lane_count,
                            active_quad_mask: req_simd.active_quad_mask,
                            lod_offset: req_simd.lod_offset,
                            _pad0: 0,
                            _pad: [0; 8],
                            data: req_simd.data,
                        };

                        unsafe {
                            simd_fn(&mut req_simd);
                            scalar_fn(&mut req_ref);
                        }

                        for q in 0..16usize {
                            let active = ((*qmask >> q) & 1) != 0;
                            for l in (q * 4)..(q * 4 + 4) {
                                if active {
                                    for c in 0..4 {
                                        let got = req_simd.data[c][l];
                                        let exp = req_ref.data[c][l];
                                        assert!(
                                            (got - exp).abs() <= tol,
                                            "cached rgba8 mismatch sc={sc_idx} addr={addr_mode} bgra={bgra} srgb={srgb} lin={linear} lane={l} ch={c}: got={got} exp={exp}"
                                        );
                                    }
                                } else {
                                    // Inactive quads must never be clobbered.
                                    assert_eq!(req_simd.data[2][l], 7.5, "inactive lane clobbered");
                                    assert_eq!(
                                        req_simd.data[3][l], -3.25,
                                        "inactive lane clobbered"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn cubearray_dref_explicit_lod_preserves_layer_and_lod() {
    // 2 cube layers (12 faces), 2 mip levels (2x2 + 1x1) of D32_SFLOAT.
    // Mip 0 holds 0.75 for cube 0 and 0.85 for cube 1; mip 1 holds 0.25 for cube 0 and 0.15 for cube 1.
    // With dref = 0.5 and VK_COMPARE_OP_LESS (dref < texel): mip 0 => 1.0, mip 1 => 0.0.
    // Distinguish cube 0 vs cube 1 with dref = 0.80 on mip 0 (0.75 => 0.0, 0.85 => 1.0)
    // and dref = 0.20 on mip 1 (0.25 => 1.0, 0.15 => 0.0).
    let layer_stride_f32 = 48usize; // mip 0: 2 rows * 16 f32 (128B) + mip 1: 1 row * 16 f32 (64B)
    let mut data = vec![0.0f32; 12 * layer_stride_f32];
    for face in 0..6 {
        let base0 = face * layer_stride_f32;
        data[base0..base0 + 2].fill(0.75);
        data[base0 + 16..base0 + 18].fill(0.75);
        data[base0 + 32] = 0.25;
        let base1 = (6 + face) * layer_stride_f32;
        data[base1..base1 + 2].fill(0.85);
        data[base1 + 16..base1 + 18].fill(0.85);
        data[base1 + 32] = 0.15;
    }

    let mut img = DescriptorImageBinding::default();
    img.ptr = data.as_ptr() as *mut u8;
    img.size = (data.len() * 4) as u64;
    img.width = 2;
    img.height = 2;
    img.depth = 1;
    img.format = VK_FORMAT_D32_SFLOAT;
    img.bpp = 4;
    img.mip_count = 2;
    img.layer_count = 12;
    img.view_type = VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
    img.mip0_stride = 64;
    img.set_mip_offset(1, 128);
    img.layer_stride = (layer_stride_f32 * 4) as u64;

    let mut samp = DescriptorSamplerBinding::default();
    samp.address_u = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samp.address_v = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samp.address_w = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samp.compare_enable = 1;
    samp.compare_op = 1; // VK_COMPARE_OP_LESS
    samp.max_lod = 1.0;

    let mut desc = Box::new(crate::DescriptorTable::default());
    desc.images[0][0] = img;
    desc.samplers[0][0] = samp;

    let flags =
        SAMPLE_FLAG_EXPLICIT_LOD | SAMPLE_FLAG_DREF | SAMPLE_FLAG_ARRAYED | SAMPLE_FLAG_DIM_CUBE;
    let u4 = [1.0f32; 4];
    let v4 = [0.0f32; 4];
    let cases = [
        // (cube_layer, lod, dref, expected_compare)
        (0.0f32, 0.0f32, 0.80f32, 0.0f32), // cube 0 mip 0 = 0.75: 0.80 < 0.75 -> 0
        (1.0f32, 0.0f32, 0.80f32, 1.0f32), // cube 1 mip 0 = 0.85: 0.80 < 0.85 -> 1
        (0.0f32, 1.0f32, 0.20f32, 1.0f32), // cube 0 mip 1 = 0.25: 0.20 < 0.25 -> 1
        (1.0f32, 1.0f32, 0.20f32, 0.0f32), // cube 1 mip 1 = 0.15: 0.20 < 0.15 -> 0
    ];
    for (layer, lod, dref, expected) in cases {
        let extra4 = [dref; 4];
        let mut out = [0.0f32; 64];
        // out[0..4] = w, out[4..8] = cube_layer, out[12..16] = explicit_lod
        out[4..8].fill(layer);
        out[12..16].fill(lod);
        vrooom_sample_2d_quad(
            &*desc,
            0,
            0,
            u4.as_ptr(),
            v4.as_ptr(),
            extra4.as_ptr(),
            flags,
            out.as_mut_ptr(),
        );
        for lane in 0..4 {
            assert_eq!(
                out[lane], expected,
                "layer={layer} lod={lod} dref={dref} lane={lane}"
            );
        }
    }
}

#[test]
fn robust_image_fetch_quad() {
    let mut table = crate::abi::DescriptorTable::default();
    let mut data = [0xffu8; 8];
    let fetch = |table: &crate::abi::DescriptorTable, flags, extra: [i32; 4]| {
        let mut out = [f32::NAN; 16];
        vrooom_image_fetch_quad(
            table,
            0,
            [0, -1, 1, 0].as_ptr(),
            [0, 0, 0, 1].as_ptr(),
            extra.as_ptr(),
            flags,
            out.as_mut_ptr(),
        );
        out
    };
    for (format, bpp) in [
        (VK_FORMAT_R8G8B8A8_UNORM, 4),
        (VK_FORMAT_A8B8G8R8_UNORM_PACK32, 4),
        (VK_FORMAT_B8G8R8A8_UNORM, 4),
        (VK_FORMAT_A2B10G10R10_UNORM_PACK32, 4),
        (VK_FORMAT_R16G16B16A16_SFLOAT, 8),
    ] {
        let img = &mut table.images[0][0];
        img.ptr = data.as_mut_ptr();
        img.size = data.len() as u64;
        img.width = 1;
        img.height = 1;
        img.depth = 1;
        img.view_type = 1;
        img.format = format;
        img.bpp = bpp;
        img.mip0_stride = bpp as u32;
        if bpp == 8 {
            data[6..].copy_from_slice(&0x3c00u16.to_ne_bytes());
        }
        let out = fetch(&table, 0, [0; 4]);
        assert_eq!(&out[12..], &[1.0, 0.0, 0.0, 0.0], "format {format}");
    }
    for flags in [
        SAMPLE_FLAG_EXPLICIT_LOD,
        SAMPLE_FLAG_ARRAYED,
        SAMPLE_FLAG_HAS_SAMPLE,
    ] {
        table.images[0][0].swizzle = [2, 0, 0, 0]; // ONE, G, B, A
        let out = fetch(&table, flags, [-1, 1, 1, -1]);
        assert_eq!(out[..4], [1.0; 4]);
        assert_eq!(out[4..], [0.0; 12]);
    }
}

#[test]
fn robustness2_ycbcr_implicit_alpha() {
    for format in (1000156000..=1000156008)
        .chain(1000156010..=1000156018)
        .chain(1000156020..=1000156033)
        .chain(1000330000..=1000330003)
    {
        let img = DescriptorImageBinding {
            format,
            ..Default::default()
        };
        assert_eq!(
            robust_oob_texel(&img, false),
            [0.0, 0.0, 0.0, 1.0],
            "YCbCr/plane format {format} has no alpha component"
        );
    }
}

#[test]
fn robustness2_null_image_queries_and_sampling() {
    let table = crate::abi::DescriptorTable::default();
    let mut size = [-1; 4];
    vrooom_image_query_size(&table, 0, i32::MAX, size.as_mut_ptr());
    assert_eq!(size, [0; 4]);
    assert_eq!(vrooom_image_query_samples(&table, 0), 0);
    let uv = [0.0; 4];
    let mut out = [f32::NAN; 16];
    unsafe {
        vrooom_sample_2d_single_mip_fast::<false, false, false>(
            &table,
            0,
            0,
            uv.as_ptr(),
            uv.as_ptr(),
            core::ptr::null(),
            0,
            out.as_mut_ptr(),
        );
    }
    assert_eq!(out, [0.0; 16]);
    let mut req = TexWaveRequest {
        img: &table.images[0][0],
        samp: &table.samplers[0][0],
        lane_count: 4,
        active_quad_mask: 1,
        data: [[1.0; 64]; 4],
        ..unsafe { core::mem::zeroed() }
    };
    unsafe { vrooom_sample_wave_fallback(&mut req) };
    for channel in req.data {
        assert_eq!(channel[..4], [0.0; 4]);
    }
}

#[test]
fn v5_12_unsupported_1_and_3_byte_formats_do_not_oob_read_or_write() {
    use crate::texture::formats::{resolve_texel_read_fn, resolve_texel_write_fn};
    // Exact 1-byte and 3-byte heap allocations so Valgrind/ASan immediately catches any
    // 4-byte _ => RGBA8 fallback OOB read or write.
    let mut b1 = vec![0xA5u8; 1];
    let mut b3 = vec![0x11u8, 0x22u8, 0x33u8];

    // S8_UINT (127): 1-byte read succeeds safely; unsupported write must be a no-op (no 4B OOB).
    let rfn_s8 = resolve_texel_read_fn(127);
    let wfn_s8 = resolve_texel_write_fn(127);
    let s8_rgba = unsafe { rfn_s8(b1.as_ptr()) };
    assert_eq!(s8_rgba[0].to_bits(), 0xA5);
    unsafe { wfn_s8(b1.as_mut_ptr(), [1.0, 0.5, 0.25, 1.0]) };
    assert_eq!(b1[0], 0xA5);

    // R8_USCALED (11): unsupported 1-byte read/write must not fall back to 4B RGBA8.
    let rfn1 = resolve_texel_read_fn(11);
    let wfn1 = resolve_texel_write_fn(11);
    let rgba1 = unsafe { rfn1(b1.as_ptr()) };
    assert_eq!(rgba1, [0.0, 0.0, 0.0, 1.0]);
    unsafe { wfn1(b1.as_mut_ptr(), [1.0, 0.5, 0.25, 1.0]) };
    assert_eq!(b1[0], 0xA5);

    let rfn3 = resolve_texel_read_fn(23); // VK_FORMAT_R8G8B8_UNORM
    let wfn3 = resolve_texel_write_fn(23);
    let rgba3 = unsafe { rfn3(b3.as_ptr()) };
    assert_eq!(rgba3, [0.0, 0.0, 0.0, 1.0]);
    unsafe { wfn3(b3.as_mut_ptr(), [1.0, 0.5, 0.25, 1.0]) };
    assert_eq!(b3, [0x11, 0x22, 0x33]);

    // P010 plane-compatible R10X6_UNORM_PACK16 / R10X6G10X6_UNORM_2PACK16 roundtrip.
    let mut r10 = [0u8; 2];
    let w_r10 = resolve_texel_write_fn(1000156007);
    let r_r10 = resolve_texel_read_fn(1000156007);
    unsafe { w_r10(r10.as_mut_ptr(), [512.0 / 1023.0, 0.0, 0.0, 1.0]) };
    assert_eq!(u16::from_le_bytes(r10), 512u16 << 6);
    let got_r10 = unsafe { r_r10(r10.as_ptr()) };
    assert!((got_r10[0] - 512.0 / 1023.0).abs() < 1e-5 && got_r10[3] == 1.0);

    let mut rg10 = [0u8; 4];
    let w_rg10 = resolve_texel_write_fn(1000156008);
    let r_rg10 = resolve_texel_read_fn(1000156008);
    unsafe {
        w_rg10(
            rg10.as_mut_ptr(),
            [256.0 / 1023.0, 768.0 / 1023.0, 0.0, 1.0],
        )
    };
    let got_rg10 = unsafe { r_rg10(rg10.as_ptr()) };
    assert!(
        (got_rg10[0] - 256.0 / 1023.0).abs() < 1e-5 && (got_rg10[1] - 768.0 / 1023.0).abs() < 1e-5
    );
}

#[test]
fn sampler_lod_bias_clamped_to_max_sampler_lod_bias() {
    // 2x2 mip 0 = red (1, 0, 0, 1) (2 rows * 64B = 128B), 1x1 mip 1 = blue (0, 0, 1, 1) at +128B.
    let mut pixels = [0u32; 48];
    pixels[0..2].fill(0xFF00_00FF); // row 0 red
    pixels[16..18].fill(0xFF00_00FF); // row 1 red
    pixels[32] = 0xFFFF_0000; // mip 1 blue

    let mut img = DescriptorImageBinding::default();
    img.ptr = pixels.as_ptr() as *mut u8;
    img.size = (pixels.len() * 4) as u64;
    img.width = 2;
    img.height = 2;
    img.depth = 1;
    img.format = VK_FORMAT_R8G8B8A8_UNORM;
    img.bpp = 4;
    img.mip_count = 2;
    img.layer_count = 1;
    img.view_type = 1;
    img.mip0_stride = 64;
    img.set_mip_offset(1, 128);
    img.layer_stride = (pixels.len() * 4) as u64;

    let mut samp = DescriptorSamplerBinding::default();
    samp.address_u = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samp.address_v = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samp.mip_lod_bias = 8.0;
    samp.max_lod = 1.0;

    let mut desc = Box::new(crate::DescriptorTable::default());
    desc.images[0][0] = img;
    desc.samplers[0][0] = samp;

    // du = 2^-20 * 2 = 2^-19 => base_lambda = -19.0.
    // With mip_lod_bias = 8 and shader_bias = 12 or 100, combined bias must clamp to 16.0,
    // yielding lambda = -3.0 -> mip 0 (red). Unclamped would select mip 1 (blue).
    let step = 2.0f32.powi(-20);
    let u4 = [0.25, 0.25 + step, 0.25, 0.25 + step];
    let v4 = [0.25, 0.25, 0.25 + step, 0.25 + step];
    for shader_bias in [8.0f32, 12.0, 100.0] {
        let extra4 = [shader_bias; 4];
        let mut out = [0.0f32; 64];
        vrooom_sample_2d_quad(
            &*desc,
            0,
            0,
            u4.as_ptr(),
            v4.as_ptr(),
            extra4.as_ptr(),
            SAMPLE_FLAG_BIAS,
            out.as_mut_ptr(),
        );
        assert!(
            out[0] > 0.9 && out[8] < 0.1,
            "quad bias={shader_bias}: r={} b={}",
            out[0],
            out[8]
        );

        // Also exercise the wave RGBA8 fast path with uniform and per-lane bias.
        for uniform_flag in [SAMPLE_FLAG_UNIFORM_LOD_OFFSET, 0] {
            let mut req = crate::abi::TexWaveRequest {
                img: &img,
                samp: &samp,
                flags: SAMPLE_FLAG_BIAS | uniform_flag,
                lane_count: 4,
                active_quad_mask: 1,
                lod_offset: shader_bias,
                _pad0: 0,
                _pad: [0; 8],
                data: [[0.0; 64]; 4],
            };
            for l in 0..4 {
                req.data[0][l] = u4[l];
                req.data[1][l] = v4[l];
                req.data[3][l] = shader_bias;
            }
            let wave_fn = select_wave_2d_mip(false, false, false, 1);
            unsafe { wave_fn(&mut req) };
            assert!(
                req.data[0][0] > 0.9 && req.data[2][0] < 0.1,
                "wave bias={shader_bias} uniform={uniform_flag}: r={} b={}",
                req.data[0][0],
                req.data[2][0]
            );
        }
    }

    // Positive control: du = 2^-16 * 2 = 2^-15 => base_lambda = -15.0; +16.0 => +1.0 -> mip 1 (blue).
    let step_mip1 = 2.0f32.powi(-16);
    let u4_m1 = [0.25, 0.25 + step_mip1, 0.25, 0.25 + step_mip1];
    let v4_m1 = [0.25, 0.25, 0.25 + step_mip1, 0.25 + step_mip1];
    let extra4 = [8.0f32; 4];
    let mut out = [0.0f32; 64];
    vrooom_sample_2d_quad(
        &*desc,
        0,
        0,
        u4_m1.as_ptr(),
        v4_m1.as_ptr(),
        extra4.as_ptr(),
        SAMPLE_FLAG_BIAS,
        out.as_mut_ptr(),
    );
    assert!(
        out[0] < 0.1 && out[8] > 0.9,
        "control mip 1: r={} b={}",
        out[0],
        out[8]
    );
}

#[test]
fn truncated_backing_wave_oob_and_compressed_divergent_bias_and_nearest_mip_halfway() {
    // 1. Nearest-mip half-integer tie-break (Vulkan §16.9.2): ceil(lod + 0.5) - 1.
    assert_eq!(formats::nearest_mip_from_lod(0.0, 3), 0);
    assert_eq!(formats::nearest_mip_from_lod(0.5, 3), 0);
    assert_eq!(formats::nearest_mip_from_lod(0.5001, 3), 1);
    assert_eq!(formats::nearest_mip_from_lod(1.5, 3), 1);
    assert_eq!(formats::nearest_mip_from_lod(1.5001, 3), 2);

    // 2. Truncated backing (non-null ptr, size == 0) in wave_simd must write robust_oob_texel
    //    and NEVER leak pre-existing UV / junk values from the in-place TexWaveRequest buffer.
    let dummy = [0xAAu8; 4];
    let mut img = DescriptorImageBinding::default();
    img.ptr = dummy.as_ptr() as *mut u8;
    img.size = 0; // truncated backing -> wave_level_info returns None!
    img.width = 4;
    img.height = 4;
    img.depth = 1;
    img.mip_count = 3;
    img.layer_count = 1;
    img.view_type = 1;
    img.format = VK_FORMAT_R8G8B8A8_UNORM;
    img.bpp = 4;
    img.mip0_stride = 64;
    img.set_mip_offset(1, 256);
    img.set_mip_offset(2, 384);

    let mut samp = DescriptorSamplerBinding::default();
    samp.mag_filter = VK_FILTER_LINEAR;
    samp.min_filter = VK_FILTER_LINEAR;
    samp.mipmap_mode = 0; // VK_SAMPLER_MIPMAP_MODE_NEAREST
    samp.address_u = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samp.address_v = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samp.max_lod = 1000.0;

    for (mip_linear, mode) in [(false, 0u8), (true, VK_SAMPLER_MIPMAP_MODE_LINEAR)] {
        samp.mipmap_mode = mode;
        let mut req = TexWaveRequest {
            img: &img,
            samp: &samp,
            lane_count: 8,
            active_quad_mask: 0b11,
            flags: 0,
            lod_offset: 0.0,
            _pad0: 0,
            _pad: [0; 8],
            data: [[0.0; 64]; 4],
        };
        // Quad 0 at mip 0, Quad 1 with large derivative -> divergent mips when !mip_linear/mip_linear.
        for l in 0..8 {
            req.data[0][l] = if l < 4 { 0.25 } else { (l as f32) * 0.75 };
            req.data[1][l] = 0.77;
            req.data[2][l] = 0.99;
            req.data[3][l] = 0.88;
        }
        let wave_fn = select_wave_2d_mip(false, false, mip_linear, 1);
        unsafe { wave_fn(&mut req) };
        let expected = formats::robust_oob_texel(&img, false);
        for l in 0..8 {
            let got = [
                req.data[0][l],
                req.data[1][l],
                req.data[2][l],
                req.data[3][l],
            ];
            assert_eq!(
                got, expected,
                "truncated backing leaked stale data on mip_linear={mip_linear} lane={l}: got {got:?}"
            );
        }
    }

    // 3. Compressed BC1 wave sampler with divergent per-lane Bias must match scalar fallback.
    //    Mip 0 (4x4): 1 BC1 block filled with solid red (RGB565 0xF800);
    //    Mip 1 (2x2): 1 BC1 block filled with solid blue (RGB565 0x001F).
    let mut bc1_data = [0u8; 128];
    // Mip 0 block (offset 0..8): c0=0xF800 (red), c1=0x0000, idx=0 (all c0)
    bc1_data[0..2].copy_from_slice(&0xF800u16.to_le_bytes());
    // Mip 1 block (offset 64..72): c0=0x001F (blue), c1=0x0000, idx=0 (all c0)
    bc1_data[64..66].copy_from_slice(&0x001Fu16.to_le_bytes());
    let mut cimg = DescriptorImageBinding::default();
    cimg.ptr = bc1_data.as_mut_ptr();
    cimg.size = bc1_data.len() as u64;
    cimg.width = 4;
    cimg.height = 4;
    cimg.depth = 1;
    cimg.mip_count = 2;
    cimg.layer_count = 1;
    cimg.view_type = 1;
    cimg.format = crate::bc::VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
    cimg.bpp = 8;
    cimg.block_w = 4;
    cimg.block_h = 4;
    cimg.layout_kind = crate::IMG_LAYOUT_BC;
    cimg.mip0_stride = 64;
    cimg.set_mip_offset(1, 64);

    let mut csamp = DescriptorSamplerBinding::default();
    csamp.mag_filter = 0; // VK_FILTER_NEAREST
    csamp.min_filter = 0; // VK_FILTER_NEAREST
    csamp.mipmap_mode = 0; // VK_SAMPLER_MIPMAP_MODE_NEAREST
    csamp.address_u = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    csamp.address_v = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    csamp.max_lod = 1000.0;

    let make_req = || {
        let mut req = TexWaveRequest {
            img: &cimg,
            samp: &csamp,
            lane_count: 4,
            active_quad_mask: 0b1,
            flags: SAMPLE_FLAG_BIAS,
            lod_offset: 0.0,
            _pad0: 0,
            _pad: [0; 8],
            data: [[0.0; 64]; 4],
        };
        // Constant UV (base_lambda = -inf) or small step so base_lambda = 0.0:
        req.data[0][0..4].copy_from_slice(&[0.25, 0.50, 0.25, 0.50]);
        req.data[1][0..4].copy_from_slice(&[0.25, 0.25, 0.50, 0.50]);
        // Divergent per-lane bias: lanes 0,2 -> bias -2.0 (mip 0 red), lanes 1,3 -> bias +4.0 (mip 1 blue)
        req.data[3][0..4].copy_from_slice(&[-2.0, 4.0, -2.0, 4.0]);
        req
    };
    let mut req_fast = make_req();
    let mut req_ref = make_req();
    unsafe {
        quad_fast::vrooom_sample_wave_compressed_8bit::<COMPRESSED_CODEC_BC, false>(&mut req_fast);
        quad_fast::vrooom_sample_wave_fallback(&mut req_ref);
    }
    for l in 0..4 {
        for c in 0..4 {
            assert!(
                (req_fast.data[c][l] - req_ref.data[c][l]).abs() < 1e-5,
                "BC1 divergent bias mismatch lane={l} ch={c}: fast={} ref={}",
                req_fast.data[c][l],
                req_ref.data[c][l]
            );
        }
    }
    // Sanity check lane 0 is red and lane 1 is blue.
    assert!(req_fast.data[0][0] > 0.9 && req_fast.data[2][0] < 0.1);
    assert!(req_fast.data[0][1] < 0.1 && req_fast.data[2][1] > 0.9);
}

#[test]
fn wave_simd_large_inf_nan_coords_and_d24_exactness_and_oob_alpha_parity() {
    // 1. Differential test: wave_simd (nearest & bilinear, CLAMP_TO_EDGE) vs fallback on
    //    `±Inf`, `±2^30`, and `NaN` coords.
    let mut rgba_tex = [0u8; 4 * 4 * 4];
    for y in 0..4usize {
        for x in 0..4usize {
            let i = (y * 4 + x) * 4;
            rgba_tex[i] = (x * 80 + 15) as u8;
            rgba_tex[i + 1] = (y * 80 + 15) as u8;
            rgba_tex[i + 2] = 0x99;
            rgba_tex[i + 3] = 0xCC;
        }
    }
    let mut img = DescriptorImageBinding::default();
    img.ptr = rgba_tex.as_mut_ptr();
    img.size = rgba_tex.len() as u64;
    img.width = 4;
    img.height = 4;
    img.depth = 1;
    img.mip_count = 1;
    img.layer_count = 1;
    img.view_type = 1;
    img.format = VK_FORMAT_R8G8B8A8_UNORM;
    img.bpp = 4;
    img.mip0_stride = 16;

    for linear in [false, true] {
        let mut samp = DescriptorSamplerBinding::default();
        samp.mag_filter = if linear { 1 } else { 0 };
        samp.min_filter = samp.mag_filter;
        samp.address_u = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        samp.address_v = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        let make_req = || {
            let mut req = TexWaveRequest {
                img: &img,
                samp: &samp,
                lane_count: 8,
                active_quad_mask: 0b11,
                flags: 0,
                lod_offset: 0.0,
                _pad0: 0,
                _pad: [0; 8],
                data: [[0.0; 64]; 4],
            };
            req.data[0][0..8].copy_from_slice(&[
                f32::INFINITY,
                f32::NEG_INFINITY,
                1073741824.0, // 2^30
                -1073741824.0,
                f32::NAN,
                0.0,
                1.0,
                0.5,
            ]);
            req.data[1][0..8].copy_from_slice(&[
                f32::INFINITY,
                f32::NEG_INFINITY,
                1073741824.0,
                -1073741824.0,
                0.5,
                f32::NAN,
                0.25,
                0.75,
            ]);
            req
        };
        let mut req_fast = make_req();
        let mut req_cached = make_req();
        let mut req_ref = make_req();
        let fast_fn = super::select_wave_2d_single(false, false, linear, 1);
        let cached_fn = super::select_wave_cached_rgba8(false, false, linear, 1);
        unsafe {
            fast_fn(&mut req_fast);
            cached_fn(&mut req_cached);
            quad_fast::vrooom_sample_wave_fallback(&mut req_ref);
        }
        for l in 0..8 {
            // All 8 lanes (including ±Inf, NaN, and ±2^30) must produce finite, matching texels.
            for c in 0..4 {
                let a = req_fast.data[c][l];
                let ac = req_cached.data[c][l];
                let b = req_ref.data[c][l];
                assert!(
                    !a.is_nan(),
                    "fast sampler produced NaN linear={linear} lane={l} ch={c}"
                );
                assert!(
                    !ac.is_nan(),
                    "cached sampler produced NaN linear={linear} lane={l} ch={c}"
                );
                assert!(
                    !b.is_nan(),
                    "scalar ref produced NaN linear={linear} lane={l} ch={c}"
                );
                assert!(
                    (a - b).abs() < 1e-4,
                    "large/inf/nan coord mismatch linear={linear} lane={l} ch={c}: fast={a} ref={b}"
                );
                assert!(
                    (ac - b).abs() < 1e-4,
                    "cached large/inf/nan coord mismatch linear={linear} lane={l} ch={c}: cached={ac} ref={b}"
                );
            }
        }
    }

    // 2. Truncated backing OOB alpha: RGBA8 returns alpha=0.0, R8 returns alpha=1.0.
    let mut trunc_rgba = img;
    trunc_rgba.size = 0;
    let mut samp = DescriptorSamplerBinding::default();
    samp.address_u = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samp.address_v = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    let mut req_rgba = TexWaveRequest {
        img: &trunc_rgba,
        samp: &samp,
        lane_count: 4,
        active_quad_mask: 0b1,
        flags: 0,
        lod_offset: 0.0,
        _pad0: 0,
        _pad: [0; 8],
        data: [[0.5; 64]; 4],
    };
    let fast_rgba = super::select_wave_2d_single(false, false, false, 1);
    unsafe { fast_rgba(&mut req_rgba) };
    for l in 0..4 {
        assert_eq!(
            [
                req_rgba.data[0][l],
                req_rgba.data[1][l],
                req_rgba.data[2][l],
                req_rgba.data[3][l]
            ],
            [0.0, 0.0, 0.0, 0.0],
            "truncated RGBA8 must return alpha=0.0"
        );
    }

    let mut trunc_r8 = img;
    trunc_r8.format = VK_FORMAT_R8_UNORM;
    trunc_r8.bpp = 1;
    trunc_r8.size = 0;
    let mut req_r8 = TexWaveRequest {
        img: &trunc_r8,
        samp: &samp,
        lane_count: 4,
        active_quad_mask: 0b1,
        flags: 0,
        lod_offset: 0.0,
        _pad0: 0,
        _pad: [0; 8],
        data: [[0.5; 64]; 4],
    };
    let fast_r8 = super::select_wave_2d_single_r8(false, false, 1);
    unsafe { fast_r8(&mut req_r8) };
    for l in 0..4 {
        assert_eq!(
            [
                req_r8.data[0][l],
                req_r8.data[1][l],
                req_r8.data[2][l],
                req_r8.data[3][l]
            ],
            [0.0, 0.0, 0.0, 1.0],
            "truncated R8 must return alpha=1.0"
        );
    }

    // 3. D24_UNORM_S8_UINT `0x00FF_FFFE` must decode to `< 1.0` (`0.99999994`), not double-round to `1.0`.
    let mut d24_word = [0x00FF_FFFEu32; 4];
    let mut d24_img = DescriptorImageBinding::default();
    d24_img.ptr = d24_word.as_mut_ptr() as *mut u8;
    d24_img.size = core::mem::size_of_val(&d24_word) as u64;
    d24_img.width = 2;
    d24_img.height = 2;
    d24_img.depth = 1;
    d24_img.mip_count = 1;
    d24_img.layer_count = 1;
    d24_img.view_type = 1;
    d24_img.format = VK_FORMAT_D24_UNORM_S8_UINT;
    d24_img.bpp = 4;
    d24_img.mip0_stride = 8;
    let mut dt = Box::new(crate::abi::DescriptorTable::default());
    dt.images[0][0] = d24_img;
    let x4 = [0i32; 4];
    let y4 = [0i32; 4];
    let e4 = [0i32; 4];
    let mut out = [0.0f32; 16];
    super::vrooom_image_fetch_quad(
        &*dt,
        0,
        x4.as_ptr(),
        y4.as_ptr(),
        e4.as_ptr(),
        0,
        out.as_mut_ptr(),
    );
    let expected = ((0x00FF_FFFEu32 as f64) / 16_777_215.0) as f32;
    assert_eq!(
        out[0].to_bits(),
        expected.to_bits(),
        "D24 fetch double-rounded: {}",
        out[0]
    );
    assert!(out[0] < 1.0);
}

#[test]
fn mip_dim_overflow_and_query_size_lod_oob() {
    assert_eq!(mip_dim(1024, 0), 1024);
    assert_eq!(mip_dim(1024, 31), 1);
    assert_eq!(mip_dim(1024, 32), 1);
    assert_eq!(mip_dim(1024, 255), 1);

    let mut img = DescriptorImageBinding::default();
    img.ptr = 0x1000 as *mut u8;
    img.size = 4096;
    img.width = 16;
    img.height = 8;
    img.depth = 1;
    img.base_mip = 0;
    img.mip_count = 2;
    img.layer_count = 1;
    img.view_type = 1; // 2D
    let mut dt = Box::new(crate::abi::DescriptorTable::default());
    dt.images[0][0] = img;

    let mut whdl = [-1i32; 4];
    super::vrooom_image_query_size(&*dt, 0, 0, whdl.as_mut_ptr());
    assert_eq!(whdl[0..2], [16, 8]);
    super::vrooom_image_query_size(&*dt, 0, 1, whdl.as_mut_ptr());
    assert_eq!(whdl[0..2], [8, 4]);
    super::vrooom_image_query_size(&*dt, 0, -1, whdl.as_mut_ptr());
    assert_eq!(whdl[0..3], [0, 0, 0], "negative LOD size must return 0");
    assert_eq!(whdl[3], 2, "mip_count slot remains intact");
    super::vrooom_image_query_size(&*dt, 0, 2, whdl.as_mut_ptr());
    assert_eq!(whdl[0..3], [0, 0, 0], "LOD >= mip_count size must return 0");
    assert_eq!(whdl[3], 2, "mip_count slot remains intact");
}

#[test]
fn nearest_mip_from_lod_handles_nan_and_extreme_values() {
    use crate::texture::formats::nearest_mip_from_lod;
    assert_eq!(nearest_mip_from_lod(f32::NAN, 7), 0);
    assert_eq!(nearest_mip_from_lod(f32::NEG_INFINITY, 7), 0);
    assert_eq!(nearest_mip_from_lod(-1e30, 7), 0);
    assert_eq!(nearest_mip_from_lod(-0.5, 7), 0);
    assert_eq!(nearest_mip_from_lod(0.0, 7), 0);
    assert_eq!(nearest_mip_from_lod(0.5, 7), 0);
    assert_eq!(nearest_mip_from_lod(0.501, 7), 1);
    assert_eq!(nearest_mip_from_lod(1.5, 7), 1);
    assert_eq!(nearest_mip_from_lod(1.501, 7), 2);
    assert_eq!(nearest_mip_from_lod(1e30, 7), 7);
    assert_eq!(nearest_mip_from_lod(f32::INFINITY, 7), 7);
}

#[test]
fn query_lod_matches_anisotropic_sampler() {
    // 16x16 with 5 mips. Every texel of mip N has red = 51 * N, so with linear mip
    // filtering `red * 5` is the LOD the sampler used.
    let (_pixels, mut img) = fill_rgba8_64b_mips(16, 5);

    // View type, anisotropyEnable, texels per pixel in x and y, maxAnisotropy, expected
    // log2(rho_max / eta).
    let view_2d = 1;
    for (view_type, enable, dx, dy, max_anisotropy, lod) in [
        (view_2d, 0, 16.0f32, 1.0f32, 16.0f32, 4.0f32),
        (view_2d, 1, 16.0, 1.0, 4.0, 2.0),
        (view_2d, 1, 16.0, 1.0, 16.0, 0.0),
        (view_2d, 1, 1.0, 16.0, 4.0, 2.0),
        (view_2d, 1, 8.0, 2.0, 16.0, 1.0),
        (view_2d, 1, 4.0, 4.0, 16.0, 2.0),
        (view_2d, 1, 16.0, 0.0, 4.0, 2.0),
        (VK_IMAGE_VIEW_TYPE_2D_ARRAY, 1, 16.0, 1.0, 4.0, 2.0),
        // These views are sampled isotropically.
        (VK_IMAGE_VIEW_TYPE_1D, 1, 16.0, 1.0, 4.0, 4.0),
        (VK_IMAGE_VIEW_TYPE_3D, 1, 16.0, 1.0, 4.0, 4.0),
        // On the +Z face a texel is 2/16 wide, so this is a 4 x 0.5 texel footprint.
        (VK_IMAGE_VIEW_TYPE_CUBE, 1, 8.0, 1.0, 4.0, 2.0),
    ] {
        let case = format!("view={view_type} enable={enable} d=({dx}, {dy}) max={max_anisotropy}");
        let mut desc = Box::new(crate::DescriptorTable::default());
        img.view_type = view_type;
        desc.images[0][0] = img;
        let samp = &mut desc.samplers[0][0];
        samp.mag_filter = VK_FILTER_LINEAR;
        samp.min_filter = VK_FILTER_LINEAR;
        samp.mipmap_mode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        samp.anisotropy_enable = enable;
        samp.max_anisotropy = max_anisotropy;

        let u = [0.0, dx / 16.0, 0.0, dx / 16.0];
        let v = [0.0, 0.0, dy / 16.0, dy / 16.0];
        // Slots 0..4 of the output hold the third coordinate on input.
        let mut query = [1.0f32; 8];
        vrooom_image_query_lod_quad(&*desc, 0, 0, u.as_ptr(), v.as_ptr(), query.as_mut_ptr());
        assert_eq!(query, [lod; 8], "query {case}");

        let check = |path: &str, red: &[f32]| {
            for r in &red[..4] {
                assert!(
                    (r * 5.0 - lod).abs() < 1e-3,
                    "{path} lod={} {case}",
                    r * 5.0
                );
            }
        };
        let (u4, v4, extra4) = (u.as_ptr(), v.as_ptr(), [0.0f32; 4]);
        // The (zero) offset forces the generic path.
        for (path, flags) in [("quad", 0), ("generic", SAMPLE_FLAG_CONST_OFFSET)] {
            let mut out = [1.0f32; 64];
            vrooom_sample_2d_quad(
                &*desc,
                0,
                0,
                u4,
                v4,
                extra4.as_ptr(),
                flags,
                out.as_mut_ptr(),
            );
            check(path, &out);
        }
        // The fast 2D kernels; the wave one is only selected with anisotropy enabled.
        if view_type == view_2d && enable == 1 {
            let mut out = [0.0f32; 64];
            let quad_fast = vrooom_sample_2d_mip_rgba8_fast::<false, false>;
            unsafe { quad_fast(&*desc, 0, 0, u4, v4, extra4.as_ptr(), 0, out.as_mut_ptr()) };
            check("quad fast", &out);

            let mut req = TexWaveRequest {
                img: &desc.images[0][0],
                samp: &desc.samplers[0][0],
                flags: 0,
                lane_count: 4,
                active_quad_mask: 1,
                lod_offset: 0.0,
                _pad0: 0,
                _pad: [0; 8],
                data: [[0.0; 64]; 4],
            };
            req.data[0][..4].copy_from_slice(&u);
            req.data[1][..4].copy_from_slice(&v);
            unsafe { select_wave_rgba8_aniso(false, false)(&mut req) };
            check("wave", &req.data[0]);
        }
    }
}

#[test]
fn border_color_swizzle_applies_sampler_and_image_mapping() {
    let mut img = DescriptorImageBinding::default();
    img.format = VK_FORMAT_R8G8B8A8_UNORM;
    img.swizzle = [6, 5, 4, 3]; // A, B, G, R
    let mut samp = DescriptorSamplerBinding::default();
    samp.border_color = 2; // VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK -> (0, 0, 0, 1)

    // Without explicit sampler border swizzle, uses image view's swizzle (borderColorSwizzleFromImage).
    assert_eq!(border_color_for_image(&img, &samp), [1.0, 0.0, 0.0, 0.0]);

    // With explicit VkSamplerBorderColorComponentMappingCreateInfoEXT, applies sampler mapping:
    // (G=0, A=1, ONE=1, ZERO=0) -> [0.0, 1.0, 1.0, 0.0].
    samp.border_swizzle_enable = 1;
    samp.border_swizzle = [4, 6, 2, 1]; // G, A, ONE, ZERO
    assert_eq!(border_color_for_image(&img, &samp), [0.0, 1.0, 1.0, 0.0]);
}

#[test]
fn fast_and_wave_samplers_use_coarse_derivatives_consistent_with_query_and_scalar() {
    use crate::DescriptorTable;
    let (_pixels, img) = fill_rgba8_64b_mips(16, 5);
    let mut desc = Box::new(DescriptorTable::default());
    desc.images[0][0] = img;
    // Non-affine quad: top row du=4 texels, bottom row du=12, dv/dy=2, dv/dx=0.
    // Coarse P0 derivatives give du/dx=4, dv/dy=2:
    //  - anisotropic (max_aniso=16): eta=4/2=2, rho=4/2=2 -> lod=1.0
    //  - isotropic (anisotropy_enable=0): rho=max(4,2)=4 -> lod=2.0
    let u = [0.0f32, 0.25, 0.0, 0.75];
    let v = [0.0f32, 0.0, 0.125, 0.125];
    let extra = [0.0f32; 4];
    for (aniso_enable, expected_lod) in [(1u8, 1.0f32), (0u8, 2.0f32)] {
        {
            let s = &mut desc.samplers[0][0];
            s.mag_filter = VK_FILTER_LINEAR;
            s.min_filter = VK_FILTER_LINEAR;
            s.mipmap_mode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
            s.anisotropy_enable = aniso_enable;
            s.max_anisotropy = 16.0;
        }
        let mut q = [1.0f32; 8];
        vrooom_image_query_lod_quad(&*desc, 0, 0, u.as_ptr(), v.as_ptr(), q.as_mut_ptr());
        let mut sc = [0.0f32; 64];
        vrooom_sample_2d_quad(
            &*desc,
            0,
            0,
            u.as_ptr(),
            v.as_ptr(),
            extra.as_ptr(),
            SAMPLE_FLAG_CONST_OFFSET,
            sc.as_mut_ptr(),
        );
        let mut ff = [0.0f32; 64];
        unsafe {
            vrooom_sample_2d_mip_rgba8_fast::<false, false>(
                &*desc,
                0,
                0,
                u.as_ptr(),
                v.as_ptr(),
                extra.as_ptr(),
                0,
                ff.as_mut_ptr(),
            );
        }
        let mut req = TexWaveRequest {
            img: &desc.images[0][0],
            samp: &desc.samplers[0][0],
            flags: 0,
            lane_count: 4,
            active_quad_mask: 1,
            lod_offset: 0.0,
            _pad0: 0,
            _pad: [0; 8],
            data: [[0.0; 64]; 4],
        };
        req.data[0][..4].copy_from_slice(&u);
        req.data[1][..4].copy_from_slice(&v);
        if aniso_enable != 0 {
            unsafe { select_wave_rgba8_aniso(false, false)(&mut req) };
        } else {
            unsafe { select_wave_2d_mip(false, false, true, wave_simd::ADDR_REPEAT)(&mut req) };
        }
        for l in 0..4 {
            assert!(
                (q[l] - expected_lod).abs() < 0.02,
                "aniso={aniso_enable} query.x lane {l} = {}",
                q[l]
            );
            assert!(
                (q[4 + l] - expected_lod).abs() < 0.02,
                "aniso={aniso_enable} query.y lane {l} = {}",
                q[4 + l]
            );
            assert!(
                (sc[l] * 5.0 - expected_lod).abs() < 0.1,
                "aniso={aniso_enable} scalar lane {l} = {}",
                sc[l] * 5.0
            );
            assert!(
                (ff[l] * 5.0 - expected_lod).abs() < 0.1,
                "aniso={aniso_enable} fast lane {l} = {}",
                ff[l] * 5.0
            );
            assert!(
                (req.data[0][l] * 5.0 - expected_lod).abs() < 0.1,
                "aniso={aniso_enable} wave lane {l} = {}",
                req.data[0][l] * 5.0
            );
        }
    }
}

#[test]
fn cubemap_non_affine_quad_derivatives_match_query_scalar_and_wave() {
    use crate::DescriptorTable;
    let (face_mips, mut img) = fill_rgba8_64b_mips(16, 5);
    let layer_bytes = face_mips.len() as u64;
    let mut pixels = Vec::with_capacity(face_mips.len() * 6);
    for _ in 0..6 {
        pixels.extend_from_slice(&face_mips);
    }
    img.ptr = pixels.as_mut_ptr();
    img.size = pixels.len() as u64;
    img.layer_stride = layer_bytes;
    img.view_type = VK_IMAGE_VIEW_TYPE_CUBE;
    img.layer_count = 6;

    let mut desc = Box::new(DescriptorTable::default());
    desc.images[0][0] = img;
    {
        let s = &mut desc.samplers[0][0];
        s.mag_filter = VK_FILTER_LINEAR;
        s.min_filter = VK_FILTER_LINEAR;
        s.mipmap_mode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        s.address_u = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        s.address_v = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    }

    // Uniform +X face non-affine quad (all interior so wave stays on fast path):
    // For +X, u = 0.5*(-rz/rx) + 0.5, v = 0.5*(-ry/rx) + 0.5:
    //   u = [0.25, 0.50, 0.25, 0.75] (top du = 4 texels, bottom du = 8 texels)
    //   v = [0.50, 0.50, 0.625, 0.625] (dv/dy = 2 texels)
    // Coarse P0 derivatives give rho = max(4, 2) = 4 -> lod = 2.0 on all 4 lanes.
    let rx = [1.0f32; 4];
    let ry = [0.0f32, 0.0, -0.25, -0.25];
    let rz = [0.5f32, 0.0, 0.5, -0.5];
    let extra = [0.0f32; 4];

    let mut q = [0.0f32; 8];
    q[..4].copy_from_slice(&rz);
    vrooom_image_query_lod_quad(&*desc, 0, 0, rx.as_ptr(), ry.as_ptr(), q.as_mut_ptr());

    let mut sc = [0.0f32; 64];
    sc[..4].copy_from_slice(&rz);
    vrooom_sample_2d_quad(
        &*desc,
        0,
        0,
        rx.as_ptr(),
        ry.as_ptr(),
        extra.as_ptr(),
        SAMPLE_FLAG_DIM_CUBE,
        sc.as_mut_ptr(),
    );

    let mut req = TexWaveRequest {
        img: &desc.images[0][0],
        samp: &desc.samplers[0][0],
        flags: SAMPLE_FLAG_DIM_CUBE,
        lane_count: 4,
        active_quad_mask: 1,
        lod_offset: 0.0,
        _pad0: 0,
        _pad: [0; 8],
        data: [[0.0; 64]; 4],
    };
    req.data[0][..4].copy_from_slice(&rx);
    req.data[1][..4].copy_from_slice(&ry);
    req.data[2][..4].copy_from_slice(&rz);
    unsafe { select_wave_cube(false, false, true)(&mut req) };

    for l in 0..4 {
        assert!(
            (q[l] - 2.0).abs() < 0.02,
            "cube query.x lane {l} = {}",
            q[l]
        );
        assert!(
            (q[4 + l] - 2.0).abs() < 0.02,
            "cube query.y lane {l} = {}",
            q[4 + l]
        );
        assert!(
            (sc[l] * 5.0 - 2.0).abs() < 0.1,
            "cube scalar lane {l} = {}",
            sc[l] * 5.0
        );
        assert!(
            (req.data[0][l] * 5.0 - 2.0).abs() < 0.1,
            "cube wave lane {l} = {}",
            req.data[0][l] * 5.0
        );
        assert!(
            (sc[l] - req.data[0][l]).abs() < 1e-4,
            "cube scalar vs wave lane {l}: {} vs {}",
            sc[l],
            req.data[0][l]
        );
    }
}

#[test]
fn explicit_and_implicit_lod_apply_clamped_mip_lod_bias() {
    use crate::DescriptorTable;
    // 5 mip levels (16x16..1x1): mip `m` stores red = m / 5.0 (RGBA8) and r = m (RG16F).
    let (_rgba_pixels, img_rgba) = fill_rgba8_64b_mips(16, 5);
    let mut rg16f_bytes: Vec<u8> = Vec::new();
    let mut img_rg16f = DescriptorImageBinding::default();
    img_rg16f.width = 16;
    img_rg16f.height = 16;
    img_rg16f.depth = 1;
    img_rg16f.view_type = 1;
    img_rg16f.format = VK_FORMAT_R16G16_SFLOAT;
    img_rg16f.bpp = 4;
    img_rg16f.mip_count = 5;
    img_rg16f.layer_count = 1;
    for mip in 0..5usize {
        let size = 16usize >> mip;
        let stride = ((size * 4) + 63) & !63;
        let off = rg16f_bytes.len();
        if mip == 0 {
            img_rg16f.mip0_stride = stride as u32;
        } else {
            img_rg16f.set_mip_offset(mip as u32, off as u64);
        }
        rg16f_bytes.resize(off + size * stride, 0);
        let h = f32_to_f16_bits(mip as f32).to_le_bytes();
        for y in 0..size {
            for x in 0..size {
                let o = off + y * stride + x * 4;
                rg16f_bytes[o..o + 2].copy_from_slice(&h);
            }
        }
    }
    img_rg16f.ptr = rg16f_bytes.as_mut_ptr();
    img_rg16f.size = rg16f_bytes.len() as u64;
    img_rg16f.layer_stride = img_rg16f.size;

    let mut desc = Box::new(DescriptorTable::default());
    desc.images[0][0] = img_rgba;
    desc.images[0][1] = img_rg16f;
    // Implicit quad step: du/dx = 4 texels -> base_lambda = log2(4) = 2.0.
    let u = [0.25f32, 0.5, 0.25, 0.5];
    let v = [0.25f32, 0.25, 0.5, 0.5];
    let explicit_lod = [2.0f32; 4];

    // Vulkan §16.7.1: BOTH implicit and explicit LOD add clamp(sampler.mipLodBias, -16, +16)
    // (with NaN sanitized to 0).
    for (bias, expected_mip) in [
        (1.0f32, 3.0f32),
        (-1.0, 1.0),
        (100.0, 4.0),  // clamped to +16 -> 2 + 16 = 18 -> mip 4
        (-100.0, 0.0), // clamped to -16 -> 2 - 16 = -14 -> mip 0
        (f32::NAN, 2.0),
    ] {
        {
            let s = &mut desc.samplers[0][0];
            *s = DescriptorSamplerBinding::default();
            s.mag_filter = 0; // VK_FILTER_NEAREST
            s.min_filter = 0; // VK_FILTER_NEAREST
            s.mipmap_mode = 0; // VK_SAMPLER_MIPMAP_MODE_NEAREST
            s.address_u = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            s.address_v = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            s.mip_lod_bias = bias;
            s.min_lod = 0.0;
            s.max_lod = 1000.0;
        }
        // Implicit vs explicit RGBA8 scalar, quad_fast, and wave paths must all agree.
        for (mode, flags, extra) in [
            ("implicit", 0u32, [0.0f32; 4]),
            ("explicit", SAMPLE_FLAG_EXPLICIT_LOD, explicit_lod),
        ] {
            let mut sc = [0.0f32; 64];
            vrooom_sample_2d_quad(
                &*desc,
                0,
                0,
                u.as_ptr(),
                v.as_ptr(),
                extra.as_ptr(),
                flags | SAMPLE_FLAG_CONST_OFFSET,
                sc.as_mut_ptr(),
            );
            let mut ff = [0.0f32; 64];
            unsafe {
                vrooom_sample_2d_mip_rgba8_fast::<false, false>(
                    &*desc,
                    0,
                    0,
                    u.as_ptr(),
                    v.as_ptr(),
                    extra.as_ptr(),
                    flags,
                    ff.as_mut_ptr(),
                );
            }
            let mut req = TexWaveRequest {
                img: &desc.images[0][0],
                samp: &desc.samplers[0][0],
                flags,
                lane_count: 4,
                active_quad_mask: 1,
                lod_offset: 0.0,
                _pad0: 0,
                _pad: [0; 8],
                data: [[0.0; 64]; 4],
            };
            req.data[0][..4].copy_from_slice(&u);
            req.data[1][..4].copy_from_slice(&v);
            req.data[3][..4].copy_from_slice(&extra);
            unsafe { select_wave_2d_mip(false, false, false, wave_simd::ADDR_CLAMP)(&mut req) };

            for l in 0..4 {
                assert!(
                    (sc[l] * 5.0 - expected_mip).abs() < 0.05,
                    "bias={bias:?} {mode} scalar lane {l} = {}",
                    sc[l] * 5.0
                );
                assert!(
                    (ff[l] * 5.0 - expected_mip).abs() < 0.05,
                    "bias={bias:?} {mode} quad_fast lane {l} = {}",
                    ff[l] * 5.0
                );
                assert!(
                    (req.data[0][l] * 5.0 - expected_mip).abs() < 0.05,
                    "bias={bias:?} {mode} wave lane {l} = {}",
                    req.data[0][l] * 5.0
                );
            }
        }
        // RG16F explicit-LOD fast path in `sample_2d_quad_resolved`.
        let mut rg = [0.0f32; 64];
        sample_2d_quad_resolved::<false>(
            &desc.images[0][1],
            &desc.samplers[0][0],
            u.as_ptr(),
            v.as_ptr(),
            explicit_lod.as_ptr(),
            SAMPLE_FLAG_EXPLICIT_LOD,
            rg.as_mut_ptr(),
        );
        for l in 0..4 {
            assert!(
                (rg[l] - expected_mip).abs() < 0.05,
                "bias={bias:?} rg16f explicit lane {l} = {}",
                rg[l]
            );
        }
    }
}

#[test]
fn trilinear_wave_simd_truncated_paired_mip_matches_scalar() {
    use crate::abi::DescriptorTable;
    // Allocate only mip 0 (8x8 = 256 bytes); mip 1 offset sits at 256 so mip 1 is truncated (OOB).
    // Trilinear sampling at LOD 0.5 must interpolate valid mip 0 with `robust_oob_texel` rather
    // than discarding mip 0 and filling the whole output with OOB.
    let mut mip0_data = [0u8; 8 * 8 * 4];
    for px in mip0_data.as_chunks_mut::<4>().0 {
        px.copy_from_slice(&[200, 100, 50, 240]);
    }
    let mut desc = Box::new(DescriptorTable::default());
    let mut img = DescriptorImageBinding::default();
    img.ptr = mip0_data.as_mut_ptr();
    img.size = mip0_data.len() as u64; // covers mip 0 only, NOT mip 1
    img.width = 8;
    img.height = 8;
    img.depth = 1;
    img.mip_count = 2;
    img.layer_count = 1;
    img.format = VK_FORMAT_R8G8B8A8_UNORM;
    img.bpp = 4;
    img.mip0_stride = 8 * 4;
    img.set_mip_offset(1, 256);
    img.layer_stride = 256 + 64 * 4;
    desc.images[0][0] = img;

    let mut samp = DescriptorSamplerBinding::default();
    samp.mag_filter = VK_FILTER_LINEAR;
    samp.min_filter = VK_FILTER_LINEAR;
    samp.mipmap_mode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    samp.address_u = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samp.address_v = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samp.max_lod = 4.0;
    desc.samplers[0][0] = samp;

    // Test both uniform-mip wave (all quads at LOD 0.5) and divergent-mip wave (quad 0 at LOD 0.0,
    // quad 1 at LOD 0.5, quad 2 at LOD 1.0 -> exercises both HAS_QUAD4_FAST and generic divergent).
    for (case_name, quad_lods) in [
        ("uniform_trilinear", [0.5f32, 0.5, 0.5, 0.5]),
        ("divergent_trilinear", [0.0f32, 0.5, 1.0, 0.25]),
    ] {
        let mut req = TexWaveRequest {
            img: &desc.images[0][0],
            samp: &desc.samplers[0][0],
            flags: SAMPLE_FLAG_EXPLICIT_LOD,
            lane_count: 16,
            active_quad_mask: 0xF,
            lod_offset: 0.0,
            _pad0: 0,
            _pad: [0; 8],
            data: [[0.0; 64]; 4],
        };
        for q in 0..4usize {
            for l in 0..4usize {
                req.data[0][q * 4 + l] = 0.25 + (l as f32) * 0.1;
                req.data[1][q * 4 + l] = 0.25 + (q as f32) * 0.1;
                req.data[3][q * 4 + l] = quad_lods[q];
            }
        }
        let u_copy = req.data[0];
        let v_copy = req.data[1];
        let lod_copy = req.data[3];
        unsafe { select_wave_2d_mip(false, false, true, wave_simd::ADDR_CLAMP)(&mut req) };

        for q in 0..4usize {
            let b = q * 4;
            let mut sc = [0.0f32; 16];
            vrooom_sample_2d_quad(
                &*desc,
                0,
                0,
                u_copy[b..b + 4].as_ptr(),
                v_copy[b..b + 4].as_ptr(),
                lod_copy[b..b + 4].as_ptr(),
                SAMPLE_FLAG_EXPLICIT_LOD | SAMPLE_FLAG_CONST_OFFSET,
                sc.as_mut_ptr(),
            );
            for l in 0..4usize {
                for ch in 0..4usize {
                    let got = req.data[ch][b + l];
                    let exp = sc[ch * 4 + l];
                    assert!(
                        (got - exp).abs() < 1e-3,
                        "{case_name} q={q} l={l} ch={ch}: wave={got} vs scalar={exp}"
                    );
                }
            }
        }
    }
}

#[test]
fn compressed_2d_truncated_alpha_and_wave_block_cache_parity() {
    use crate::abi::DescriptorTable;
    use crate::bc::{
        VK_FORMAT_BC1_RGBA_UNORM_BLOCK, VK_FORMAT_BC1_RGB_UNORM_BLOCK, VK_FORMAT_BC3_UNORM_BLOCK,
    };
    use crate::etc2::VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK;
    use vrooom_vk::sys::{VK_FORMAT_ASTC_4x4_SRGB_BLOCK, VK_FORMAT_ASTC_4x4_UNORM_BLOCK};
    // 1. Truncated 4-channel compressed textures must return robust_oob_texel alpha = 0.0
    //    (whereas 3-channel BC1_RGB returns alpha = 1.0).
    let mut dummy = [0u8; 4]; // smaller than any 8/16-byte block -> triggers truncated OOB path
    let samp = DescriptorSamplerBinding {
        mag_filter: 0,
        min_filter: 0,
        mipmap_mode: 0,
        address_u: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        address_v: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        max_lod: 4.0,
        ..Default::default()
    };
    let u4 = [0.25f32; 4];
    let v4 = [0.25f32; 4];
    for &(fmt, bpp, bw, bh, expected_alpha) in &[
        (
            VK_FORMAT_ASTC_4x4_UNORM_BLOCK as u32,
            16u8,
            4u8,
            4u8,
            0.0f32,
        ),
        (VK_FORMAT_ASTC_4x4_SRGB_BLOCK as u32, 16, 4, 4, 0.0),
        (VK_FORMAT_BC3_UNORM_BLOCK, 16, 4, 4, 0.0),
        (VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK, 16, 4, 4, 0.0),
        (VK_FORMAT_BC1_RGB_UNORM_BLOCK, 8, 4, 4, 1.0),
    ] {
        let img = DescriptorImageBinding {
            ptr: dummy.as_mut_ptr(),
            size: dummy.len() as u64,
            width: 4,
            height: 4,
            depth: 1,
            mip_count: 1,
            layer_count: 1,
            format: fmt,
            bpp,
            block_w: bw,
            block_h: bh,
            mip0_stride: bpp as u32,
            layer_stride: bpp as u64,
            ..Default::default()
        };
        let out = unsafe {
            if fmt == VK_FORMAT_ASTC_4x4_UNORM_BLOCK as u32 {
                quad_fast::sample_quad_astc_unorm_soa(&img, &samp, 0, 0, &u4, &v4, false)
            } else if fmt == VK_FORMAT_ASTC_4x4_SRGB_BLOCK as u32 {
                quad_fast::sample_quad_compressed_8bit_soa::<
                    { quad_fast::COMPRESSED_CODEC_ASTC },
                    true,
                >(&img, &samp, 0, 0, &u4, &v4, false)
            } else if fmt == VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK {
                quad_fast::sample_quad_compressed_8bit_soa::<
                    { quad_fast::COMPRESSED_CODEC_ETC2 },
                    false,
                >(&img, &samp, 0, 0, &u4, &v4, false)
            } else {
                quad_fast::sample_quad_compressed_8bit_soa::<
                    { quad_fast::COMPRESSED_CODEC_BC },
                    false,
                >(&img, &samp, 0, 0, &u4, &v4, false)
            }
        };
        assert_eq!(
            out[3], [expected_alpha; 4],
            "truncated compressed format {fmt} returned wrong alpha {:?}",
            out[3]
        );
    }

    // 2. Multi-quad wave block cache reuse across multiple blocks & mip levels (BC1_RGBA_UNORM)
    //    must match per-quad scalar sampling bit-for-bit.
    // 8x8 mip 0 (2x2 blocks, 64B stride -> 128B) + 4x4 mip 1 (1 block at +128B, 64B) = 192B.
    let mut bc_data = [0u8; 192];
    let blk_offs = [0usize, 8, 64, 72, 128];
    for (idx, &o) in blk_offs.iter().enumerate() {
        let blk = &mut bc_data[o..o + 8];
        let c0: u16 = ((idx as u16 * 7 + 5) << 11) | ((idx as u16 * 11 + 3) << 5) | 0x1F;
        let c1: u16 = ((idx as u16 * 3 + 1) << 11) | 0x0010;
        blk[0..2].copy_from_slice(&c0.to_le_bytes());
        blk[2..4].copy_from_slice(&c1.to_le_bytes());
        blk[4..8].copy_from_slice(&(0xE4E4_1B1Bu32 ^ ((idx as u32) * 0x1111_1111)).to_le_bytes());
    }
    let mut desc = Box::new(DescriptorTable::default());
    let mut img = DescriptorImageBinding {
        ptr: bc_data.as_mut_ptr(),
        size: bc_data.len() as u64,
        width: 8,
        height: 8,
        depth: 1,
        mip_count: 2,
        layer_count: 1,
        format: VK_FORMAT_BC1_RGBA_UNORM_BLOCK,
        bpp: 8,
        block_w: 4,
        block_h: 4,
        layout_kind: crate::abi::IMG_LAYOUT_BC,
        layer_stride: 192,
        mip0_stride: 64,
        ..Default::default()
    };
    img.set_mip_offset(1, 128);
    desc.images[0][0] = img;
    let mut samp_lin = samp;
    samp_lin.mag_filter = VK_FILTER_LINEAR;
    samp_lin.min_filter = VK_FILTER_LINEAR;
    samp_lin.mipmap_mode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    desc.samplers[0][0] = samp_lin;

    let mut req = TexWaveRequest {
        img: &desc.images[0][0],
        samp: &desc.samplers[0][0],
        flags: 0,
        lane_count: 64,
        active_quad_mask: 0xFFFF,
        lod_offset: 0.0,
        _pad0: 0,
        _pad: [0; 8],
        data: [[0.0; 64]; 4],
    };
    for q in 0..16usize {
        // Alternate small and large footprints across quads so block & mip cache switch cleanly.
        let step = if q % 3 == 0 { 0.05 } else { 0.25 };
        let u0 = ((q & 3) as f32) * 0.25 + 0.05;
        let v0 = ((q >> 2) as f32) * 0.25 + 0.05;
        let b = q * 4;
        req.data[0][b..b + 4].copy_from_slice(&[u0, u0 + step, u0, u0 + step]);
        req.data[1][b..b + 4].copy_from_slice(&[v0, v0, v0 + step, v0 + step]);
    }
    let u_copy = req.data[0];
    let v_copy = req.data[1];
    unsafe { select_wave_compressed_bc_8bit(false)(&mut req) };

    let zero4 = [0.0f32; 4];
    for q in 0..16usize {
        let b = q * 4;
        let mut sc = [0.0f32; 16];
        vrooom_sample_2d_quad(
            &*desc,
            0,
            0,
            u_copy[b..b + 4].as_ptr(),
            v_copy[b..b + 4].as_ptr(),
            zero4.as_ptr(),
            SAMPLE_FLAG_CONST_OFFSET,
            sc.as_mut_ptr(),
        );
        for l in 0..4usize {
            for ch in 0..4usize {
                assert!(
                    (req.data[ch][b + l] - sc[ch * 4 + l]).abs() < 1e-4,
                    "BC wave cache mismatch q={q} l={l} ch={ch}: wave={} vs scalar={}",
                    req.data[ch][b + l],
                    sc[ch * 4 + l]
                );
            }
        }
    }
}

#[test]
fn codec_table_matches_resolve_texel_read_and_write_fns() {
    let formats: &[u32] = &[
        VK_FORMAT_R8_UNORM,
        VK_FORMAT_R8_SNORM,
        VK_FORMAT_R8_UINT,
        VK_FORMAT_R8_SINT,
        VK_FORMAT_R8_SRGB,
        VK_FORMAT_R8G8_UNORM,
        VK_FORMAT_R8G8_SNORM,
        VK_FORMAT_R8G8_UINT,
        VK_FORMAT_R8G8_SINT,
        VK_FORMAT_R8G8_SRGB,
        VK_FORMAT_R8G8B8A8_UNORM,
        VK_FORMAT_A8B8G8R8_UNORM_PACK32,
        VK_FORMAT_R8G8B8A8_SNORM,
        VK_FORMAT_A8B8G8R8_SNORM_PACK32,
        VK_FORMAT_R8G8B8A8_SRGB,
        VK_FORMAT_A8B8G8R8_SRGB_PACK32,
        VK_FORMAT_R8G8B8A8_UINT,
        VK_FORMAT_A8B8G8R8_UINT_PACK32,
        VK_FORMAT_R8G8B8A8_SINT,
        VK_FORMAT_A8B8G8R8_SINT_PACK32,
        VK_FORMAT_B8G8R8A8_UNORM,
        VK_FORMAT_B8G8R8A8_SNORM,
        VK_FORMAT_B8G8R8A8_SRGB,
        VK_FORMAT_A8_UNORM,
        VK_FORMAT_R4G4B4A4_UNORM_PACK16,
        VK_FORMAT_B4G4R4A4_UNORM_PACK16,
        VK_FORMAT_A4R4G4B4_UNORM_PACK16,
        VK_FORMAT_A4B4G4R4_UNORM_PACK16,
        VK_FORMAT_R5G6B5_UNORM_PACK16,
        VK_FORMAT_B5G6R5_UNORM_PACK16,
        VK_FORMAT_R5G5B5A1_UNORM_PACK16,
        VK_FORMAT_B5G5R5A1_UNORM_PACK16,
        VK_FORMAT_A1R5G5B5_UNORM_PACK16,
        VK_FORMAT_A1B5G5R5_UNORM_PACK16,
        VK_FORMAT_A2B10G10R10_UNORM_PACK32,
        VK_FORMAT_A2B10G10R10_UINT_PACK32,
        VK_FORMAT_A2R10G10B10_UNORM_PACK32,
        VK_FORMAT_A2R10G10B10_UINT_PACK32,
        VK_FORMAT_B10G11R11_UFLOAT_PACK32,
        VK_FORMAT_E5B9G9R9_UFLOAT_PACK32,
        VK_FORMAT_R16_UNORM,
        VK_FORMAT_R10X6_UNORM_PACK16,
        VK_FORMAT_R10X6G10X6_UNORM_2PACK16,
        VK_FORMAT_R16_SNORM,
        VK_FORMAT_R16_UINT,
        VK_FORMAT_R16_SINT,
        VK_FORMAT_R16_SFLOAT,
        VK_FORMAT_R16G16_UNORM,
        VK_FORMAT_R16G16_SNORM,
        VK_FORMAT_R16G16_UINT,
        VK_FORMAT_R16G16_SINT,
        VK_FORMAT_R16G16_SFLOAT,
        VK_FORMAT_R16G16B16A16_UNORM,
        VK_FORMAT_R16G16B16A16_SNORM,
        VK_FORMAT_R16G16B16A16_UINT,
        VK_FORMAT_R16G16B16A16_SINT,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_FORMAT_R32_SFLOAT,
        VK_FORMAT_R32_UINT,
        VK_FORMAT_R32_SINT,
        VK_FORMAT_R32G32_SFLOAT,
        VK_FORMAT_R32G32_UINT,
        VK_FORMAT_R32G32_SINT,
        VK_FORMAT_R32G32B32A32_SFLOAT,
        VK_FORMAT_R32G32B32A32_UINT,
        VK_FORMAT_R32G32B32A32_SINT,
        VK_FORMAT_D16_UNORM,
        VK_FORMAT_D16_UNORM_S8_UINT,
        VK_FORMAT_D24_UNORM_S8_UINT,
        VK_FORMAT_X8_D24_UNORM_PACK32,
        VK_FORMAT_D32_SFLOAT,
        VK_FORMAT_D32_SFLOAT_S8_UINT,
        VK_FORMAT_S8_UINT,
        0,  // UNDEFINED
        23, // R8G8B8_UNORM (unsupported)
    ];
    for &fmt in formats {
        for &aspect in &[0u32, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_ASPECT_STENCIL_BIT] {
            let id = resolve_fmt_codec_id(fmt, aspect);
            assert_ne!(id, CODEC_ID_UNRESOLVED, "fmt={fmt} aspect={aspect}");
            let entry = CODEC_TABLE[id as usize];
            assert_eq!(
                entry.read_fn as usize,
                resolve_texel_read_fn_with_aspect(fmt, aspect) as usize,
                "read_fn mismatch for fmt={fmt} aspect={aspect}"
            );
            // Depth/stencil formats are read-only; writable color formats match resolve_texel_write_fn.
            if !is_stencil_aspect(fmt, aspect) {
                assert_eq!(
                    entry.write_fn as usize,
                    resolve_texel_write_fn(fmt) as usize,
                    "write_fn mismatch for fmt={fmt} aspect={aspect}"
                );
            }
        }
    }
    // Verify POD ABI sizes and tagged union isolation.
    assert_eq!(core::mem::size_of::<DescriptorImageBinding>(), 128);
    assert_eq!(core::mem::size_of::<DescriptorSamplerBinding>(), 64);
}

#[test]
fn phase2_dynamic_quad_and_wave_dispatch_matches_reference() {
    let px_red: [u32; 4] = [0xFF00_00FF; 4]; // R=1,G=0,B=0,A=1
    let px_green: [u32; 4] = [0xFF00_FF00; 4]; // R=0,G=1,B=0,A=1

    let make_img = |px: &[u32; 4], fmt: u32, swizzle: [u8; 4]| {
        let mut img = DescriptorImageBinding::default();
        img.ptr = px.as_ptr() as *mut u8;
        img.size = 16;
        img.width = 2;
        img.height = 2;
        img.depth = 1;
        img.mip_count = 1;
        img.layer_count = 1;
        img.bpp = 4;
        img.format = fmt;
        img.view_type = 1;
        img.samples = 1;
        img.swizzle = swizzle;
        img.mip0_stride = 8;
        img.fmt_codec_id = resolve_fmt_codec_id(fmt, 0);
        img
    };

    let img_red = make_img(&px_red, VK_FORMAT_R8G8B8A8_UNORM, [0; 4]);
    let img_green_swiz = make_img(&px_green, VK_FORMAT_R8G8B8A8_UNORM, [4, 3, 5, 6]); // G,R,B,A -> red!
    let mut samp = DescriptorSamplerBinding::default();
    samp.mag_filter = VK_FILTER_LINEAR;
    samp.min_filter = VK_FILTER_LINEAR;
    samp.address_u = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samp.address_v = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;

    // Build 2-page extended table: slot 2 on Page 0 (img_red), slot 300 on Page 1 (img_green_swiz).
    let mut img_p0 = vec![DescriptorImageBinding::default(); crate::DESC_PAGE_SIZE];
    let mut img_p1 = vec![DescriptorImageBinding::default(); crate::DESC_PAGE_SIZE];
    img_p0[2] = img_red;
    img_p1[300 & crate::DESC_PAGE_MASK] = img_green_swiz;
    let img_dir = [img_p0.as_ptr(), img_p1.as_ptr()];

    let mut samp_p0 = vec![DescriptorSamplerBinding::default(); crate::DESC_PAGE_SIZE];
    let mut samp_p1 = vec![DescriptorSamplerBinding::default(); crate::DESC_PAGE_SIZE];
    samp_p0[2] = samp;
    samp_p1[300 & crate::DESC_PAGE_MASK] = samp;
    let samp_dir = [samp_p0.as_ptr(), samp_p1.as_ptr()];

    let mut desc = crate::DescriptorTable::default();
    desc.set_ext[0].images_dir = img_dir.as_ptr();
    desc.set_ext[0].images_len = 512;
    desc.set_ext[0].samplers_dir = samp_dir.as_ptr();
    desc.set_ext[0].samplers_len = 512;

    let u4 = [0.25f32, 0.75, 0.25, 0.75];
    let v4 = [0.25f32, 0.25, 0.75, 0.75];
    let extra4 = [0.0f32; 4];

    // 1. Uniform dynamic dispatch on Page 1 swizzled image matches reference bit-for-bit.
    let mut out_ref = [0.0f32; 16];
    let mut out_uni = [0.0f32; 16];
    let mut out_ptr = [0.0f32; 16];
    vrooom_sample_2d_quad(
        &desc,
        300,
        300,
        u4.as_ptr(),
        v4.as_ptr(),
        extra4.as_ptr(),
        0,
        out_ref.as_mut_ptr(),
    );
    unsafe {
        vrooom_sample_2d_quad_uniform_dyn(
            &desc,
            300,
            300,
            u4.as_ptr(),
            v4.as_ptr(),
            extra4.as_ptr(),
            0,
            out_uni.as_mut_ptr(),
        );
        vrooom_sample_2d_quad_fast_ptr(
            &img_green_swiz,
            &samp,
            u4.as_ptr(),
            v4.as_ptr(),
            extra4.as_ptr(),
            0,
            out_ptr.as_mut_ptr(),
        );
    }
    assert_eq!(out_uni, out_ref);
    assert_eq!(out_ptr, out_ref);
    assert_eq!(out_uni[0], 1.0); // G swizzled into R -> 1.0
    assert_eq!(out_uni[4], 0.0); // R swizzled into G -> 0.0

    // 2. Non-uniform quad: uniform active shortcut (with inactive lane 3 zeroed) & divergent split.
    let isbs_uni = [2u32, 2, 2, 99999];
    let ssbs_uni = [2u32, 2, 2, 99999];
    let mask_partial = [-1i32, -1, -1, 0];
    let mut out_nu = [9.0f32; 16];
    vrooom_sample_2d_quad_nu(
        &desc,
        isbs_uni.as_ptr(),
        ssbs_uni.as_ptr(),
        mask_partial.as_ptr(),
        u4.as_ptr(),
        v4.as_ptr(),
        extra4.as_ptr(),
        0,
        out_nu.as_mut_ptr(),
    );
    assert_eq!(
        [out_nu[0], out_nu[1], out_nu[2], out_nu[3]],
        [1.0, 1.0, 1.0, 0.0]
    );
    assert_eq!(
        [out_nu[12], out_nu[13], out_nu[14], out_nu[15]],
        [1.0, 1.0, 1.0, 0.0]
    );

    // Divergent lanes: lane 0 -> slot 2 (red), lane 1 -> slot 300 (green swizzled to red),
    // lane 2 -> OOB 9999 (zeros), lane 3 -> inactive (zeros).
    let isbs_div = [2u32, 300, 9999, 2];
    let ssbs_div = [2u32, 300, 9999, 2];
    let mut out_div = [0.0f32; 16];
    vrooom_sample_2d_quad_nu(
        &desc,
        isbs_div.as_ptr(),
        ssbs_div.as_ptr(),
        mask_partial.as_ptr(),
        u4.as_ptr(),
        v4.as_ptr(),
        extra4.as_ptr(),
        0,
        out_div.as_mut_ptr(),
    );
    assert_eq!(
        [out_div[0], out_div[1], out_div[2], out_div[3]],
        [1.0, 1.0, 0.0, 0.0]
    );
    assert_eq!(
        [out_div[12], out_div[13], out_div[14], out_div[15]],
        [1.0, 1.0, 0.0, 0.0]
    );

    // 3. Dynamic 64-lane wave dispatcher matches fallback on single-mip RGBA8.
    let make_req = || {
        let mut req: crate::TexWaveRequest = unsafe { core::mem::zeroed() };
        req.img = &img_red;
        req.samp = &samp;
        req.lane_count = 4;
        req.active_quad_mask = 1;
        req.data[0][..4].copy_from_slice(&u4);
        req.data[1][..4].copy_from_slice(&v4);
        req
    };
    let mut req_dyn = make_req();
    let mut req_fb = make_req();
    unsafe {
        vrooom_sample_wave_dynamic(&mut req_dyn);
        vrooom_sample_wave_fallback(&mut req_fb);
    }
    for ch in 0..4 {
        assert_eq!(req_dyn.data[ch][..4], req_fb.data[ch][..4]);
    }
}

#[test]
fn sanitize_db_image_clamps_forged_buffer_view_and_preserves_ahb_3plane_and_2x_msaa() {
    let mut mem = [0xFFu8; 256];
    let base = mem.as_mut_ptr();
    let allow_all =
        |ptr: u64, size: u64| ptr >= base as u64 && ptr.saturating_add(size) <= (base as u64) + 256;

    // 1. Forged VIEW_TYPE_BUFFER with width/height = u32::MAX must clamp cleanly and never
    //    panic when sampled as R16G16_SFLOAT.
    let mut forged = DescriptorImageBinding::default();
    forged.ptr = base;
    forged.size = 16;
    forged.view_type = crate::abi::VIEW_TYPE_BUFFER;
    forged.width = u32::MAX;
    forged.height = u32::MAX;
    forged.depth = u32::MAX;
    forged.format = VK_FORMAT_R16G16_SFLOAT;
    let san = unsafe { crate::texture::sanitize_db_image_copy(&forged, allow_all) }
        .expect("valid backing range");
    assert_eq!(san.width, 4); // 16 bytes / 4 bpp
    assert_eq!(san.height, 1);
    assert_eq!(san.depth, 1);

    let mut samp = DescriptorSamplerBinding::default();
    samp.address_u = 2; // CLAMP_TO_EDGE
    samp.address_v = 2;
    let mut out = [0.0f32; 16];
    unsafe {
        crate::texture::vrooom_sample_2d_quad_fast_ptr(
            &san,
            &samp,
            [0.5; 4].as_ptr(),
            [0.5; 4].as_ptr(),
            [0.0; 4].as_ptr(),
            SAMPLE_FLAG_EXPLICIT_LOD,
            out.as_mut_ptr(),
        );
    }

    // 2. 2× MSAA sample count must be preserved (not coerced to 4×).
    let mut ms2 = DescriptorImageBinding::default();
    ms2.ptr = base;
    ms2.size = 64;
    ms2.width = 2;
    ms2.height = 2;
    ms2.depth = 1;
    ms2.samples = 2;
    ms2.format = VK_FORMAT_R8G8B8A8_UNORM;
    let san_ms2 =
        unsafe { crate::texture::sanitize_db_image_copy(&ms2, allow_all) }.expect("2x MSAA valid");
    assert_eq!(san_ms2.samples, 2);

    // 3. Android AHB 3-lockPlane NV12 (chroma_flags planes=3) preserves Cr plane pointer,
    //    and interleaved single-plane chroma view preserves plane0_pixel_stride > bpp.
    let mut ahb_nv12 = DescriptorImageBinding::default();
    ahb_nv12.ptr = base;
    ahb_nv12.size = 64;
    ahb_nv12.width = 4;
    ahb_nv12.height = 4;
    ahb_nv12.depth = 1;
    ahb_nv12.format = crate::ycbcr::VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
    ahb_nv12.chroma_flags = (3 << 2) | 0x3 | crate::abi::IMG_CHROMA_UNCACHED_RO;
    unsafe {
        ahb_nv12.aux.ycbcr.plane_ptrs = [base.add(64), base.add(128)];
        ahb_nv12.aux.ycbcr.plane_sizes = [64, 64];
        ahb_nv12.aux.ycbcr.plane_strides = [4, 4];
        ahb_nv12.aux.ycbcr.plane_pixel_strides = [2, 2];
    }
    let san_nv12 = unsafe { crate::texture::sanitize_db_image_copy(&ahb_nv12, allow_all) }
        .expect("3-lockPlane NV12 valid");
    assert_eq!(
        san_nv12.chroma_flags & crate::abi::IMG_CHROMA_UNCACHED_RO,
        0
    );
    assert_eq!((san_nv12.chroma_flags >> 2) & 0x3, 3);
    unsafe {
        assert_eq!(san_nv12.aux.ycbcr.plane_ptrs[1], base.add(128));
        assert_eq!(san_nv12.aux.ycbcr.plane_sizes[1], 64);
    }

    let mut interleaved = DescriptorImageBinding::default();
    interleaved.ptr = base;
    interleaved.size = 64;
    interleaved.width = 4;
    interleaved.height = 4;
    interleaved.depth = 1;
    interleaved.format = VK_FORMAT_R8_UNORM;
    interleaved.plane0_pixel_stride = 2;
    let san_il = unsafe { crate::texture::sanitize_db_image_copy(&interleaved, allow_all) }
        .expect("interleaved R8 valid");
    assert_eq!(san_il.plane0_pixel_stride, 2);
}

#[test]
fn sanitize_db_image_preserves_depth_stencil_in_memory_bpp_and_wave_allowlist() {
    let allow_all = |_: u64, _: u64| true;

    // 1. D16_UNORM_S8_UINT uses 4 B/texel in memory ([d16_lo, d16_hi, stencil, pad]),
    //    NOT Vulkan's packed block_size == 3.
    let mut d16s8_mem = [0u8; 8];
    d16s8_mem[0..2].copy_from_slice(&0x0000u16.to_le_bytes());
    d16s8_mem[2] = 0x11;
    d16s8_mem[4..6].copy_from_slice(&0x8000u16.to_le_bytes());
    d16s8_mem[6] = 0x5A;
    let mut d16_img = DescriptorImageBinding::default();
    d16_img.ptr = d16s8_mem.as_mut_ptr();
    d16_img.size = d16s8_mem.len() as u64;
    d16_img.width = 2;
    d16_img.height = 1;
    d16_img.depth = 1;
    d16_img.mip_count = 1;
    d16_img.layer_count = 1;
    d16_img.view_type = 1;
    d16_img.format = VK_FORMAT_D16_UNORM_S8_UINT;
    d16_img.aspect_mask = VK_IMAGE_ASPECT_DEPTH_BIT as u8;
    d16_img.mip0_stride = 8;
    let san_d16_depth = unsafe { crate::texture::sanitize_db_image_copy(&d16_img, allow_all) }
        .expect("D16S8 depth valid");
    assert_eq!(san_d16_depth.bpp, 4);
    let mut samp = DescriptorSamplerBinding::default();
    samp.address_u = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samp.address_v = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samp.address_w = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    let u = [0.75f32; 4];
    let v = [0.5f32; 4];
    let lod = [0.0f32; 4];
    let mut out = [0.0f32; 16];
    unsafe {
        crate::texture::vrooom_sample_2d_quad_fast_ptr(
            &san_d16_depth,
            &samp,
            u.as_ptr(),
            v.as_ptr(),
            lod.as_ptr(),
            SAMPLE_FLAG_EXPLICIT_LOD,
            out.as_mut_ptr(),
        );
    }
    assert!(
        (out[0] - (0x8000 as f32 / 65535.0)).abs() < 1e-4,
        "D16S8 depth texel (1,0) expected ~0.5, got {}",
        out[0]
    );

    d16_img.aspect_mask = VK_IMAGE_ASPECT_STENCIL_BIT as u8;
    let san_d16_stencil = unsafe { crate::texture::sanitize_db_image_copy(&d16_img, allow_all) }
        .expect("D16S8 stencil valid");
    assert_eq!(san_d16_stencil.bpp, 4);
    unsafe {
        crate::texture::vrooom_sample_2d_quad_fast_ptr(
            &san_d16_stencil,
            &samp,
            u.as_ptr(),
            v.as_ptr(),
            lod.as_ptr(),
            SAMPLE_FLAG_EXPLICIT_LOD,
            out.as_mut_ptr(),
        );
    }
    assert_eq!(out[0].to_bits(), 0x5A);

    // 2. D32_SFLOAT_S8_UINT uses 8 B/texel in memory ([f32, stencil, pad3]),
    //    NOT Vulkan's packed block_size == 5.
    let mut d32s8_mem = [0u8; 16];
    d32s8_mem[0..4].copy_from_slice(&0.125f32.to_le_bytes());
    d32s8_mem[4] = 0x22;
    d32s8_mem[8..12].copy_from_slice(&0.75f32.to_le_bytes());
    d32s8_mem[12] = 0xA5;
    let mut d32_img = DescriptorImageBinding::default();
    d32_img.ptr = d32s8_mem.as_mut_ptr();
    d32_img.size = d32s8_mem.len() as u64;
    d32_img.width = 2;
    d32_img.height = 1;
    d32_img.depth = 1;
    d32_img.mip_count = 1;
    d32_img.layer_count = 1;
    d32_img.view_type = 1;
    d32_img.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
    d32_img.aspect_mask = VK_IMAGE_ASPECT_DEPTH_BIT as u8;
    d32_img.mip0_stride = 16;
    let san_d32_depth = unsafe { crate::texture::sanitize_db_image_copy(&d32_img, allow_all) }
        .expect("D32FS8 depth valid");
    assert_eq!(san_d32_depth.bpp, 8);
    unsafe {
        crate::texture::vrooom_sample_2d_quad_fast_ptr(
            &san_d32_depth,
            &samp,
            u.as_ptr(),
            v.as_ptr(),
            lod.as_ptr(),
            SAMPLE_FLAG_EXPLICIT_LOD,
            out.as_mut_ptr(),
        );
    }
    assert!(
        (out[0] - 0.75).abs() < 1e-6,
        "D32FS8 depth texel (1,0) expected 0.75, got {}",
        out[0]
    );

    d32_img.aspect_mask = VK_IMAGE_ASPECT_STENCIL_BIT as u8;
    let san_d32_stencil = unsafe { crate::texture::sanitize_db_image_copy(&d32_img, allow_all) }
        .expect("D32FS8 stencil valid");
    assert_eq!(san_d32_stencil.bpp, 8);
    unsafe {
        crate::texture::vrooom_sample_2d_quad_fast_ptr(
            &san_d32_stencil,
            &samp,
            u.as_ptr(),
            v.as_ptr(),
            lod.as_ptr(),
            SAMPLE_FLAG_EXPLICIT_LOD,
            out.as_mut_ptr(),
        );
    }
    assert_eq!(out[0].to_bits(), 0xA5);

    // 3. Positive allowlist guards in `select_wave_sampler_for_binding`: mismatched `bpp`
    //    or stencil aspect must fall back to `vrooom_sample_wave_fallback`.
    let fallback_ptr = crate::texture::vrooom_sample_wave_fallback as *const () as usize;
    let mut base_img = DescriptorImageBinding::default();
    base_img.ptr = d32s8_mem.as_mut_ptr();
    base_img.size = d32s8_mem.len() as u64;
    base_img.width = 2;
    base_img.height = 1;
    base_img.depth = 1;
    base_img.mip_count = 1;
    base_img.layer_count = 1;
    base_img.view_type = 1;
    base_img.layout_kind = crate::IMG_LAYOUT_LINEAR;
    base_img.aspect_mask = vrooom_vk::sys::VK_IMAGE_ASPECT_COLOR_BIT as u8;

    let mut rgba_bad_bpp = base_img;
    rgba_bad_bpp.format = VK_FORMAT_R8G8B8A8_UNORM;
    rgba_bad_bpp.bpp = 1;
    assert_eq!(
        crate::texture::select_wave_sampler_for_binding(&rgba_bad_bpp, &samp, 0) as usize,
        fallback_ptr
    );

    let mut rgba_stencil = base_img;
    rgba_stencil.format = VK_FORMAT_R8G8B8A8_UNORM;
    rgba_stencil.bpp = 4;
    rgba_stencil.aspect_mask = VK_IMAGE_ASPECT_STENCIL_BIT as u8;
    assert_eq!(
        crate::texture::select_wave_sampler_for_binding(&rgba_stencil, &samp, 0) as usize,
        fallback_ptr
    );
    // Also verify `vrooom_sample_2d_quad_fast_ptr` does not re-enter `fast_rgba8` inside
    // `sample_2d_quad_resolved` when `STENCIL_BIT` is set (reads raw stencil byte, not UNORM float).
    let mut stencil_px = [0x3Cu8, 0x00, 0x00, 0x00, 0x42, 0x00, 0x00, 0x00];
    rgba_stencil.ptr = stencil_px.as_mut_ptr();
    rgba_stencil.size = stencil_px.len() as u64;
    rgba_stencil.mip0_stride = 8;
    unsafe {
        crate::texture::vrooom_sample_2d_quad_fast_ptr(
            &rgba_stencil,
            &samp,
            u.as_ptr(),
            v.as_ptr(),
            lod.as_ptr(),
            SAMPLE_FLAG_EXPLICIT_LOD,
            out.as_mut_ptr(),
        );
    }
    assert_eq!(out[0].to_bits(), 0x42);

    let mut r8_bad_bpp = base_img;
    r8_bad_bpp.format = VK_FORMAT_R8_UNORM;
    r8_bad_bpp.bpp = 4;
    assert_eq!(
        crate::texture::select_wave_sampler_for_binding(&r8_bad_bpp, &samp, 0) as usize,
        fallback_ptr
    );

    let mut a2b10_bad_bpp = base_img;
    a2b10_bad_bpp.format = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    a2b10_bad_bpp.bpp = 2;
    assert_eq!(
        crate::texture::select_wave_sampler_for_binding(&a2b10_bad_bpp, &samp, 0) as usize,
        fallback_ptr
    );

    let mut r32f_bad_bpp = base_img;
    r32f_bad_bpp.format = VK_FORMAT_R32_SFLOAT;
    r32f_bad_bpp.bpp = 2;
    assert_eq!(
        crate::texture::select_wave_sampler_for_binding(&r32f_bad_bpp, &samp, 0) as usize,
        fallback_ptr
    );
}
