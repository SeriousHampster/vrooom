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

#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use vrooom_tex::abi::{DescriptorImageBinding, DescriptorSamplerBinding};
use vrooom_tex::{astc, bc, etc2, ycbcr};

#[derive(Arbitrary, Debug)]
struct TexDecodeInput {
    codec: u8,
    fmt_idx: u8,
    lx: u8,
    ly: u8,
    block: [u8; 16],
    ycbcr_u: f32,
    ycbcr_v: f32,
    ycbcr_linear: bool,
    ycbcr_chroma_linear: bool,
    ycbcr_force_explicit: bool,
    ycbcr_x_chroma_midpoint: bool,
    ycbcr_y_chroma_midpoint: bool,
    ycbcr_model: u8,
    ycbcr_range: u8,
    ycbcr_data: [u8; 96],
}

const BC_FORMATS: &[u32] = &[
    bc::VK_FORMAT_BC1_RGB_UNORM_BLOCK,
    bc::VK_FORMAT_BC1_RGB_SRGB_BLOCK,
    bc::VK_FORMAT_BC1_RGBA_UNORM_BLOCK,
    bc::VK_FORMAT_BC1_RGBA_SRGB_BLOCK,
    bc::VK_FORMAT_BC2_UNORM_BLOCK,
    bc::VK_FORMAT_BC2_SRGB_BLOCK,
    bc::VK_FORMAT_BC3_UNORM_BLOCK,
    bc::VK_FORMAT_BC3_SRGB_BLOCK,
    bc::VK_FORMAT_BC4_UNORM_BLOCK,
    bc::VK_FORMAT_BC4_SNORM_BLOCK,
    bc::VK_FORMAT_BC5_UNORM_BLOCK,
    bc::VK_FORMAT_BC5_SNORM_BLOCK,
    bc::VK_FORMAT_BC6H_UFLOAT_BLOCK,
    bc::VK_FORMAT_BC6H_SFLOAT_BLOCK,
    bc::VK_FORMAT_BC7_UNORM_BLOCK,
    bc::VK_FORMAT_BC7_SRGB_BLOCK,
];

const ETC2_FORMATS: &[u32] = &[
    147, // ETC2_R8G8B8_UNORM
    148, // ETC2_R8G8B8_SRGB
    149, // ETC2_R8G8B8A1_UNORM
    150, // ETC2_R8G8B8A1_SRGB
    151, // ETC2_R8G8B8A8_UNORM
    152, // ETC2_R8G8B8A8_SRGB
    153, // EAC_R11_UNORM
    154, // EAC_R11_SNORM
    155, // EAC_R11G11_UNORM
    156, // EAC_R11G11_SNORM
];

const YCBCR_FORMATS: &[u32] = &[
    ycbcr::VK_FORMAT_G8B8G8R8_422_UNORM,
    ycbcr::VK_FORMAT_B8G8R8G8_422_UNORM,
    ycbcr::VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM,
    ycbcr::VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
    ycbcr::VK_FORMAT_G8_B8_R8_3PLANE_422_UNORM,
    ycbcr::VK_FORMAT_G8_B8R8_2PLANE_422_UNORM,
    ycbcr::VK_FORMAT_G8_B8_R8_3PLANE_444_UNORM,
    ycbcr::VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16, // P010
];

fuzz_target!(|input: TexDecodeInput| {
    match input.codec % 4 {
        0 => {
            // BC1-BC7 block decode + cached 8-bit block decode.
            let fmt = BC_FORMATS[(input.fmt_idx as usize) % BC_FORMATS.len()];
            let lx = (input.lx & 3) as u32;
            let ly = (input.ly & 3) as u32;
            unsafe {
                let _ = bc::decode_bc_texel(fmt, input.block.as_ptr(), lx, ly);
                if bc::is_bc_8bit_format(fmt) {
                    let _ = bc::get_bc_8bit_block(fmt, input.block.as_ptr());
                }
            }
        }
        1 => {
            // ASTC LDR (all 14 block sizes, UNORM and sRGB).
            let fmt = astc::VK_FORMAT_ASTC_4X4_UNORM_BLOCK
                + ((input.fmt_idx as u32)
                    % (astc::VK_FORMAT_ASTC_12X12_SRGB_BLOCK
                        - astc::VK_FORMAT_ASTC_4X4_UNORM_BLOCK
                        + 1));
            if let Some((bw, bh, _)) = astc::astc_ldr_info(fmt) {
                let lx = (input.lx as u32) % bw;
                let ly = (input.ly as u32) % bh;
                unsafe {
                    let _ = astc::decode_astc_ldr_texel(fmt, input.block.as_ptr(), lx, ly);
                    if astc::is_astc_srgb_le8_format(fmt) {
                        let _ = astc::get_astc_srgb_le8_block(fmt, input.block.as_ptr());
                    }
                    let _ = astc::get_astc_gen16_block(fmt, input.block.as_ptr());
                }
            }
        }
        2 => {
            // ETC2 / EAC.
            let fmt = ETC2_FORMATS[(input.fmt_idx as usize) % ETC2_FORMATS.len()];
            let lx = (input.lx & 3) as u32;
            let ly = (input.ly & 3) as u32;
            unsafe {
                let _ = etc2::decode_etc2_eac_texel(fmt, input.block.as_ptr(), lx, ly);
                if etc2::is_etc2_8bit_format(fmt) {
                    let _ = etc2::get_etc2_8bit_block(fmt, input.block.as_ptr());
                }
            }
        }
        _ => {
            // YCbCr 422 packed, 2-plane NV12/P010, 3-plane I420/I422/I444.
            let fmt = YCBCR_FORMATS[(input.fmt_idx as usize) % YCBCR_FORMATS.len()];
            let is_p010 = fmt == ycbcr::VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16;
            let mut img = DescriptorImageBinding::default();
            let mut buf = input.ycbcr_data;
            let planes = ycbcr::ycbcr_plane_count(fmt);
            let (dx, dy) = ycbcr::ycbcr_chroma_div(fmt);
            let base = buf.as_mut_ptr();
            img.ptr = base;
            img.size = buf.len() as u64;
            img.width = 4;
            img.height = 4;
            img.depth = 1;
            img.mip_count = 1;
            img.layer_count = 1;
            img.format = fmt;
            img.bpp = if planes == 1 {
                4
            } else if is_p010 {
                2
            } else {
                1
            };
            img.mip0_stride = if planes == 1 || is_p010 { 8 } else { 4 };
            img.layer_stride = if planes == 1 || is_p010 { 32 } else { 16 };
            img.layout_kind = if planes == 1 {
                vrooom_tex::abi::IMG_LAYOUT_YCBCR_PACKED422
            } else {
                vrooom_tex::abi::IMG_LAYOUT_YCBCR_MULTIPLANE
            };
            img.chroma_flags = (planes << 2) | u8::from(dx > 1) | (u8::from(dy > 1) << 1);
            img.plane0_pixel_stride = if planes == 1 {
                4
            } else if is_p010 {
                2
            } else {
                1
            };
            unsafe {
                if planes >= 2 {
                    if is_p010 {
                        img.aux.ycbcr.plane_ptrs[0] = base.add(32);
                        img.aux.ycbcr.plane_sizes[0] = 64;
                        img.aux.ycbcr.plane_strides[0] = 8;
                        img.aux.ycbcr.plane_pixel_strides[0] = 4;
                        img.aux.ycbcr.plane_layer_strides[0] = 16;
                    } else {
                        img.aux.ycbcr.plane_ptrs[0] = base.add(16);
                        img.aux.ycbcr.plane_sizes[0] = 24;
                        img.aux.ycbcr.plane_strides[0] = 4;
                        img.aux.ycbcr.plane_pixel_strides[0] = if planes == 2 { 2 } else { 1 };
                        img.aux.ycbcr.plane_layer_strides[0] = 16;
                    }
                }
                if planes >= 3 {
                    img.aux.ycbcr.plane_ptrs[1] = base.add(40);
                    img.aux.ycbcr.plane_sizes[1] = 24;
                    img.aux.ycbcr.plane_strides[1] = 4;
                    img.aux.ycbcr.plane_pixel_strides[1] = 1;
                    img.aux.ycbcr.plane_layer_strides[1] = 16;
                }
            }

            let mut samp = DescriptorSamplerBinding::default();
            samp.mag_filter = if input.ycbcr_linear { 1 } else { 0 };
            samp.min_filter = samp.mag_filter;
            samp.address_u = 2; // CLAMP_TO_EDGE
            samp.address_v = 2;
            samp.ycbcr_enable = 1;
            samp.ycbcr_model = input.ycbcr_model % 5;
            samp.ycbcr_range = input.ycbcr_range % 2;
            samp.ycbcr_chroma_filter = if input.ycbcr_chroma_linear { 1 } else { 0 };
            samp.ycbcr_force_explicit = u8::from(input.ycbcr_force_explicit);
            samp.ycbcr_x_chroma_offset = u8::from(input.ycbcr_x_chroma_midpoint);
            samp.ycbcr_y_chroma_offset = u8::from(input.ycbcr_y_chroma_midpoint);

            unsafe {
                let c = ycbcr::sample_ycbcr_2d(
                    &img,
                    &samp,
                    0,
                    0,
                    input.ycbcr_u,
                    input.ycbcr_v,
                    0,
                    0,
                    input.ycbcr_linear,
                    |_, _| [0.0; 4],
                );
                for ch in 0..4 {
                    assert!(
                        c[ch].is_finite(),
                        "YCbCr produced non-finite output {c:?} for u={} v={}",
                        input.ycbcr_u,
                        input.ycbcr_v
                    );
                }
            }
        }
    }
});
