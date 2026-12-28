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

//! Image/buffer copies, blits (`vrooom_rop::blit`), and color/depth image clears.

use super::*;

// ============================================================================
// ROP Format Pack/Unpack & Attachment Clear Forwarding (backed by `rop.rs`)
// ============================================================================

#[inline]
pub(super) fn read_color_pixel(ptr: *const u8, format: sys::VkFormat) -> [f32; 4] {
    read_color_pixel_fast(ptr, format)
}

#[inline]
pub(super) fn write_color_pixel(ptr: *mut u8, format: sys::VkFormat, rgba: [f32; 4]) {
    write_color_pixel_fast(ptr, format, rgba)
}

pub fn clear_color_attachment(att: &ActiveAttachment, area: PixelRect, rgba: [f32; 4]) {
    clear_color_attachment_fast(att, area, rgba)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum DsCopyAspect {
    Whole,
    D24S8Depth,
    D24S8Stencil,
    D32S8Depth,
    D32S8Stencil,
    D16S8Depth,
    D16S8Stencil,
}

#[inline]
pub(super) fn classify_ds_copy_aspect(
    format: sys::VkFormat,
    aspect_mask: u32,
) -> (DsCopyAspect, usize) {
    let is_depth = (aspect_mask & sys::VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
    let is_stencil = (aspect_mask & sys::VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
    match (format, is_depth, is_stencil) {
        (sys::VK_FORMAT_D24_UNORM_S8_UINT, false, true) => (DsCopyAspect::D24S8Stencil, 1),
        (sys::VK_FORMAT_D24_UNORM_S8_UINT, true, false) => (DsCopyAspect::D24S8Depth, 4),
        (sys::VK_FORMAT_D32_SFLOAT_S8_UINT, false, true) => (DsCopyAspect::D32S8Stencil, 1),
        (sys::VK_FORMAT_D32_SFLOAT_S8_UINT, true, false) => (DsCopyAspect::D32S8Depth, 4),
        (sys::VK_FORMAT_D16_UNORM_S8_UINT, false, true) => (DsCopyAspect::D16S8Stencil, 1),
        (sys::VK_FORMAT_D16_UNORM_S8_UINT, true, false) => (DsCopyAspect::D16S8Depth, 2),
        _ => (DsCopyAspect::Whole, 0),
    }
}

pub fn copy_image_to_buffer(img: &ImageState, dst: &BufferState, p: &CmdCopyImageToBufferPayload) {
    if dst.bound_ptr.is_null() {
        return;
    }
    let mip = p.mip_level.min(img.mip_levels.saturating_sub(1));
    let (
        img_ptr,
        img_size,
        mw,
        mh,
        md,
        stride,
        img_bpp,
        img_pstride,
        bw,
        bh,
        layer_stride,
        mip_off,
    ) = if img.plane_count > 1 {
        let pl = ImageState::plane_index_from_aspect(p.aspect_mask)
            .unwrap_or(0)
            .min((img.plane_count - 1) as usize);
        let (pw, ph) = img.plane_dims(pl);
        let pbpp = img.plane_bpps[pl].max(1) as usize;
        let pstride = (img.plane_pixel_strides[pl] as usize).max(pbpp);
        (
            img.plane_ptrs[pl],
            img.plane_sizes[pl] as usize,
            pw as usize,
            ph as usize,
            1usize,
            img.plane_strides[pl] as usize,
            pbpp,
            pstride,
            1usize,
            1usize,
            img.plane_layer_strides[pl] as usize,
            0usize,
        )
    } else {
        (
            img.bound_ptr,
            img.bound_size as usize,
            ImageState::mip_dim(img.width, mip) as usize,
            ImageState::mip_dim(img.height, mip) as usize,
            ImageState::mip_dim(img.depth, mip) as usize,
            img.mip_stride(mip) as usize,
            img.bpp as usize,
            img.bpp as usize,
            img.block_w.max(1) as usize,
            img.block_h.max(1) as usize,
            img.layer_stride as usize,
            img.mip_offsets[(mip as usize).min(MAX_MIP_LEVELS - 1)] as usize,
        )
    };
    if img_ptr.is_null() {
        return;
    }
    let m_by = mh.div_ceil(bh);
    let slice_stride = m_by * stride;
    let (ds_aspect, aspect_bpp) = classify_ds_copy_aspect(img.format, p.aspect_mask);
    let buf_bpp = if aspect_bpp != 0 { aspect_bpp } else { img_bpp };
    let w = p.image_extent[0] as usize;
    let h = p.image_extent[1] as usize;
    let d = p.image_extent[2].max(1) as usize;
    let ox = p.image_offset[0].max(0) as usize;
    let oy = p.image_offset[1].max(0) as usize;
    let oz = p.image_offset[2].max(0) as usize;
    if ox >= mw || oy >= mh || oz >= md {
        return;
    }
    let copy_w = w.min(mw - ox);
    let copy_h = h.min(mh - oy);
    let copy_d = d.min(md - oz);
    let copy_bx = copy_w.div_ceil(bw);
    let copy_by = copy_h.div_ceil(bh);
    let obx = ox / bw;
    let oby = oy / bh;
    let dst_row_blocks = if p.buffer_row_length == 0 {
        w.div_ceil(bw)
    } else {
        (p.buffer_row_length as usize).div_ceil(bw)
    };
    let dst_img_block_rows = if p.buffer_image_height == 0 {
        h.div_ceil(bh)
    } else {
        (p.buffer_image_height as usize).div_ceil(bh)
    };
    let Some(dst_row_bytes) = dst_row_blocks.checked_mul(buf_bpp) else {
        return;
    };
    let Some(dst_slice_bytes) = dst_row_bytes.checked_mul(dst_img_block_rows) else {
        return;
    };
    let Some(copy_img_row_bytes) = (if copy_bx == 0 {
        Some(0usize)
    } else if img_pstride == img_bpp {
        copy_bx.checked_mul(img_bpp)
    } else {
        (copy_bx - 1)
            .checked_mul(img_pstride)
            .and_then(|v| v.checked_add(img_bpp))
    }) else {
        return;
    };
    let Some(copy_buf_row_bytes) = copy_bx.checked_mul(buf_bpp) else {
        return;
    };
    let Ok(buf_base_off) = usize::try_from(p.buffer_offset) else {
        return;
    };
    let dst_bound_size = dst.bound_size as usize;
    let layers = p
        .layer_count
        .max(1)
        .min(img.array_layers.saturating_sub(p.base_array_layer));

    let mut buf_slice_idx = 0usize;
    for l in 0..layers {
        let Some(base_off) = ((p.base_array_layer + l) as usize)
            .checked_mul(layer_stride)
            .and_then(|v| v.checked_add(mip_off))
        else {
            break;
        };
        for z in 0..copy_d {
            let Some(img_slice_off) = (oz + z)
                .checked_mul(slice_stride)
                .and_then(|v| base_off.checked_add(v))
            else {
                break;
            };
            let Some(buf_slice_off) = buf_slice_idx
                .checked_mul(dst_slice_bytes)
                .and_then(|v| buf_base_off.checked_add(v))
            else {
                break;
            };
            buf_slice_idx += 1;
            for row in 0..copy_by {
                let Some(src_off) = (oby + row)
                    .checked_mul(stride)
                    .and_then(|v| img_slice_off.checked_add(v))
                    .and_then(|v| obx.checked_mul(img_pstride).and_then(|x| v.checked_add(x)))
                else {
                    break;
                };
                let Some(dst_off) = row
                    .checked_mul(dst_row_bytes)
                    .and_then(|v| buf_slice_off.checked_add(v))
                else {
                    break;
                };
                if src_off
                    .checked_add(copy_img_row_bytes)
                    .is_some_and(|e| e <= img_size)
                    && dst_off
                        .checked_add(copy_buf_row_bytes)
                        .is_some_and(|e| e <= dst_bound_size)
                {
                    unsafe {
                        let s_ptr = img_ptr.add(src_off);
                        let d_ptr = dst.bound_ptr.add(dst_off);
                        match ds_aspect {
                            DsCopyAspect::Whole => {
                                if img_pstride == img_bpp {
                                    core::ptr::copy(s_ptr, d_ptr, copy_buf_row_bytes);
                                } else {
                                    for x in 0..copy_bx {
                                        core::ptr::copy(
                                            s_ptr.add(x * img_pstride),
                                            d_ptr.add(x * img_bpp),
                                            img_bpp,
                                        );
                                    }
                                }
                            }
                            DsCopyAspect::D24S8Stencil => {
                                for x in 0..copy_w {
                                    *d_ptr.add(x) = *s_ptr.add(x * 4 + 3);
                                }
                            }
                            DsCopyAspect::D24S8Depth => {
                                for x in 0..copy_w {
                                    let v =
                                        core::ptr::read_unaligned(s_ptr.add(x * 4) as *const u32);
                                    core::ptr::write_unaligned(
                                        d_ptr.add(x * 4) as *mut u32,
                                        v & 0x00FF_FFFF,
                                    );
                                }
                            }
                            DsCopyAspect::D32S8Stencil => {
                                for x in 0..copy_w {
                                    *d_ptr.add(x) = *s_ptr.add(x * 8 + 4);
                                }
                            }
                            DsCopyAspect::D32S8Depth => {
                                for x in 0..copy_w {
                                    let v =
                                        core::ptr::read_unaligned(s_ptr.add(x * 8) as *const u32);
                                    core::ptr::write_unaligned(d_ptr.add(x * 4) as *mut u32, v);
                                }
                            }
                            DsCopyAspect::D16S8Stencil => {
                                for x in 0..copy_w {
                                    *d_ptr.add(x) = *s_ptr.add(x * 4 + 2);
                                }
                            }
                            DsCopyAspect::D16S8Depth => {
                                for x in 0..copy_w {
                                    let v =
                                        core::ptr::read_unaligned(s_ptr.add(x * 4) as *const u16);
                                    core::ptr::write_unaligned(d_ptr.add(x * 2) as *mut u16, v);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

pub fn copy_buffer_to_image(src: &BufferState, dst: &ImageState, p: &CmdCopyBufferToImagePayload) {
    if src.bound_ptr.is_null() {
        return;
    }
    let mip = p.mip_level.min(dst.mip_levels.saturating_sub(1));
    let (
        img_ptr,
        img_size,
        mw,
        mh,
        md,
        stride,
        img_bpp,
        img_pstride,
        bw,
        bh,
        layer_stride,
        mip_off,
    ) = if dst.plane_count > 1 {
        let pl = ImageState::plane_index_from_aspect(p.aspect_mask)
            .unwrap_or(0)
            .min((dst.plane_count - 1) as usize);
        let (pw, ph) = dst.plane_dims(pl);
        let pbpp = dst.plane_bpps[pl].max(1) as usize;
        let pstride = (dst.plane_pixel_strides[pl] as usize).max(pbpp);
        (
            dst.plane_ptrs[pl],
            dst.plane_sizes[pl] as usize,
            pw as usize,
            ph as usize,
            1usize,
            dst.plane_strides[pl] as usize,
            pbpp,
            pstride,
            1usize,
            1usize,
            dst.plane_layer_strides[pl] as usize,
            0usize,
        )
    } else {
        (
            dst.bound_ptr,
            dst.bound_size as usize,
            ImageState::mip_dim(dst.width, mip) as usize,
            ImageState::mip_dim(dst.height, mip) as usize,
            ImageState::mip_dim(dst.depth, mip) as usize,
            dst.mip_stride(mip) as usize,
            dst.bpp as usize,
            dst.bpp as usize,
            dst.block_w.max(1) as usize,
            dst.block_h.max(1) as usize,
            dst.layer_stride as usize,
            dst.mip_offsets[(mip as usize).min(MAX_MIP_LEVELS - 1)] as usize,
        )
    };
    if img_ptr.is_null() {
        return;
    }
    let m_by = mh.div_ceil(bh);
    let slice_stride = m_by * stride;
    let (ds_aspect, aspect_bpp) = classify_ds_copy_aspect(dst.format, p.aspect_mask);
    let buf_bpp = if aspect_bpp != 0 { aspect_bpp } else { img_bpp };
    let w = p.image_extent[0] as usize;
    let h = p.image_extent[1] as usize;
    let d = p.image_extent[2].max(1) as usize;
    let ox = p.image_offset[0].max(0) as usize;
    let oy = p.image_offset[1].max(0) as usize;
    let oz = p.image_offset[2].max(0) as usize;
    if ox >= mw || oy >= mh || oz >= md {
        return;
    }
    let copy_w = w.min(mw - ox);
    let copy_h = h.min(mh - oy);
    let copy_d = d.min(md - oz);
    let copy_bx = copy_w.div_ceil(bw);
    let copy_by = copy_h.div_ceil(bh);
    let obx = ox / bw;
    let oby = oy / bh;
    let src_row_blocks = if p.buffer_row_length == 0 {
        w.div_ceil(bw)
    } else {
        (p.buffer_row_length as usize).div_ceil(bw)
    };
    let src_img_block_rows = if p.buffer_image_height == 0 {
        h.div_ceil(bh)
    } else {
        (p.buffer_image_height as usize).div_ceil(bh)
    };
    let Some(src_row_bytes) = src_row_blocks.checked_mul(buf_bpp) else {
        return;
    };
    let Some(src_slice_bytes) = src_row_bytes.checked_mul(src_img_block_rows) else {
        return;
    };
    let Some(copy_buf_row_bytes) = copy_bx.checked_mul(buf_bpp) else {
        return;
    };
    let Some(copy_img_row_bytes) = (if copy_bx == 0 {
        Some(0usize)
    } else if img_pstride == img_bpp {
        copy_bx.checked_mul(img_bpp)
    } else {
        (copy_bx - 1)
            .checked_mul(img_pstride)
            .and_then(|v| v.checked_add(img_bpp))
    }) else {
        return;
    };
    let Ok(buf_base_off) = usize::try_from(p.buffer_offset) else {
        return;
    };
    let src_bound_size = src.bound_size as usize;
    let layers = p
        .layer_count
        .max(1)
        .min(dst.array_layers.saturating_sub(p.base_array_layer));

    let mut buf_slice_idx = 0usize;
    let contiguous_whole = ds_aspect == DsCopyAspect::Whole
        && img_pstride == img_bpp
        && obx == 0
        && copy_buf_row_bytes == stride
        && src_row_bytes == stride;
    for l in 0..layers {
        let Some(base_off) = ((p.base_array_layer + l) as usize)
            .checked_mul(layer_stride)
            .and_then(|v| v.checked_add(mip_off))
        else {
            break;
        };
        for z in 0..copy_d {
            let Some(img_slice_off) = (oz + z)
                .checked_mul(slice_stride)
                .and_then(|v| base_off.checked_add(v))
            else {
                break;
            };
            let Some(buf_slice_off) = buf_slice_idx
                .checked_mul(src_slice_bytes)
                .and_then(|v| buf_base_off.checked_add(v))
            else {
                break;
            };
            buf_slice_idx += 1;
            if contiguous_whole && copy_by > 0 {
                if let (Some(dst_off), Some(total_bytes)) = (
                    oby.checked_mul(stride)
                        .and_then(|v| img_slice_off.checked_add(v)),
                    copy_by.checked_mul(stride),
                ) {
                    if buf_slice_off
                        .checked_add(total_bytes)
                        .is_some_and(|e| e <= src_bound_size)
                        && dst_off
                            .checked_add(total_bytes)
                            .is_some_and(|e| e <= img_size)
                    {
                        unsafe {
                            core::ptr::copy(
                                src.bound_ptr.add(buf_slice_off),
                                img_ptr.add(dst_off),
                                total_bytes,
                            );
                        }
                        continue;
                    }
                }
            }
            for row in 0..copy_by {
                let Some(src_off) = row
                    .checked_mul(src_row_bytes)
                    .and_then(|v| buf_slice_off.checked_add(v))
                else {
                    break;
                };
                let Some(dst_off) = (oby + row)
                    .checked_mul(stride)
                    .and_then(|v| img_slice_off.checked_add(v))
                    .and_then(|v| obx.checked_mul(img_pstride).and_then(|x| v.checked_add(x)))
                else {
                    break;
                };
                if src_off
                    .checked_add(copy_buf_row_bytes)
                    .is_some_and(|e| e <= src_bound_size)
                    && dst_off
                        .checked_add(copy_img_row_bytes)
                        .is_some_and(|e| e <= img_size)
                {
                    unsafe {
                        let s_ptr = src.bound_ptr.add(src_off);
                        let d_ptr = img_ptr.add(dst_off);
                        match ds_aspect {
                            DsCopyAspect::Whole => {
                                if img_pstride == img_bpp {
                                    core::ptr::copy(s_ptr, d_ptr, copy_buf_row_bytes);
                                } else {
                                    for x in 0..copy_bx {
                                        core::ptr::copy(
                                            s_ptr.add(x * img_bpp),
                                            d_ptr.add(x * img_pstride),
                                            img_bpp,
                                        );
                                    }
                                }
                            }
                            DsCopyAspect::D24S8Stencil => {
                                for x in 0..copy_w {
                                    *d_ptr.add(x * 4 + 3) = *s_ptr.add(x);
                                }
                            }
                            DsCopyAspect::D24S8Depth => {
                                for x in 0..copy_w {
                                    let cur =
                                        core::ptr::read_unaligned(d_ptr.add(x * 4) as *const u32);
                                    let dval =
                                        core::ptr::read_unaligned(s_ptr.add(x * 4) as *const u32);
                                    core::ptr::write_unaligned(
                                        d_ptr.add(x * 4) as *mut u32,
                                        (cur & 0xFF00_0000) | (dval & 0x00FF_FFFF),
                                    );
                                }
                            }
                            DsCopyAspect::D32S8Stencil => {
                                for x in 0..copy_w {
                                    *d_ptr.add(x * 8 + 4) = *s_ptr.add(x);
                                }
                            }
                            DsCopyAspect::D32S8Depth => {
                                for x in 0..copy_w {
                                    let dval =
                                        core::ptr::read_unaligned(s_ptr.add(x * 4) as *const u32);
                                    core::ptr::write_unaligned(d_ptr.add(x * 8) as *mut u32, dval);
                                }
                            }
                            DsCopyAspect::D16S8Stencil => {
                                for x in 0..copy_w {
                                    *d_ptr.add(x * 4 + 2) = *s_ptr.add(x);
                                }
                            }
                            DsCopyAspect::D16S8Depth => {
                                for x in 0..copy_w {
                                    let dval =
                                        core::ptr::read_unaligned(s_ptr.add(x * 2) as *const u16);
                                    core::ptr::write_unaligned(d_ptr.add(x * 4) as *mut u16, dval);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[inline]
pub(super) fn image_aspect_byte_slice(
    format: sys::VkFormat,
    aspect_mask: u32,
    bpp: usize,
) -> (usize, usize) {
    let is_depth = (aspect_mask & sys::VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
    let is_stencil = (aspect_mask & sys::VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
    match (format, is_depth, is_stencil) {
        (sys::VK_FORMAT_D16_UNORM_S8_UINT, true, false) => (0, 2),
        (sys::VK_FORMAT_D16_UNORM_S8_UINT, false, true) => (2, 1),
        (sys::VK_FORMAT_D24_UNORM_S8_UINT, true, false) => (0, 3),
        (sys::VK_FORMAT_D24_UNORM_S8_UINT, false, true) => (3, 1),
        (sys::VK_FORMAT_D32_SFLOAT_S8_UINT, true, false) => (0, 4),
        (sys::VK_FORMAT_D32_SFLOAT_S8_UINT, false, true) => (4, 1),
        _ => (0, bpp),
    }
}

pub fn copy_image(src: &ImageState, dst: &ImageState, p: &CmdCopyImagePayload) {
    // Handle whole multi-plane <-> multi-plane copy when COLOR_BIT (not specific PLANE_n_BIT) is given.
    let src_pl_opt = ImageState::plane_index_from_aspect(p.src_aspect_mask as u32);
    let dst_pl_opt = ImageState::plane_index_from_aspect(p.dst_aspect_mask as u32);
    if src.plane_count > 1 && dst.plane_count > 1 && src_pl_opt.is_none() && dst_pl_opt.is_none() {
        let n_planes = src.plane_count.min(dst.plane_count) as usize;
        for pl in 0..n_planes {
            let mut sub_p = *p;
            let bit = (sys::VK_IMAGE_ASPECT_PLANE_0_BIT << pl) as u16;
            sub_p.src_aspect_mask = bit;
            sub_p.dst_aspect_mask = bit;
            if pl > 0 {
                let dx = src.chroma_div_x.max(1) as i32;
                let dy = src.chroma_div_y.max(1) as i32;
                sub_p.src_offset[0] /= dx;
                sub_p.src_offset[1] /= dy;
                sub_p.dst_offset[0] /= dx;
                sub_p.dst_offset[1] /= dy;
                sub_p.extent[0] = sub_p.extent[0].div_ceil(dx as u32);
                sub_p.extent[1] = sub_p.extent[1].div_ceil(dy as u32);
            }
            copy_image(src, dst, &sub_p);
        }
        return;
    }

    let src_mip = p.src_mip_level.min(src.mip_levels.saturating_sub(1));
    let dst_mip = p.dst_mip_level.min(dst.mip_levels.saturating_sub(1));

    let (
        s_ptr,
        s_size,
        sw,
        sh,
        sd,
        s_stride,
        s_bpp,
        s_pstride,
        s_bw,
        s_bh,
        s_layer_stride,
        s_mip_off,
    ) = if src.plane_count > 1 {
        let pl = src_pl_opt.unwrap_or(0).min((src.plane_count - 1) as usize);
        let (pw, ph) = src.plane_dims(pl);
        let pbpp = src.plane_bpps[pl].max(1) as usize;
        let pstride = (src.plane_pixel_strides[pl] as usize).max(pbpp);
        (
            src.plane_ptrs[pl],
            src.plane_sizes[pl] as usize,
            pw as usize,
            ph as usize,
            1usize,
            src.plane_strides[pl] as usize,
            pbpp,
            pstride,
            1usize,
            1usize,
            src.plane_layer_strides[pl] as usize,
            0usize,
        )
    } else {
        (
            src.bound_ptr,
            src.bound_size as usize,
            ImageState::mip_dim(src.width, src_mip) as usize,
            ImageState::mip_dim(src.height, src_mip) as usize,
            ImageState::mip_dim(src.depth, src_mip) as usize,
            src.mip_stride(src_mip) as usize,
            src.bpp as usize,
            src.bpp as usize,
            src.block_w.max(1) as usize,
            src.block_h.max(1) as usize,
            src.layer_stride as usize,
            src.mip_offsets[(src_mip as usize).min(MAX_MIP_LEVELS - 1)] as usize,
        )
    };
    let (
        d_ptr,
        d_size,
        dw,
        dh,
        dd,
        d_stride,
        d_bpp,
        d_pstride,
        d_bw,
        d_bh,
        d_layer_stride,
        d_mip_off,
    ) = if dst.plane_count > 1 {
        let pl = dst_pl_opt.unwrap_or(0).min((dst.plane_count - 1) as usize);
        let (pw, ph) = dst.plane_dims(pl);
        let pbpp = dst.plane_bpps[pl].max(1) as usize;
        let pstride = (dst.plane_pixel_strides[pl] as usize).max(pbpp);
        (
            dst.plane_ptrs[pl],
            dst.plane_sizes[pl] as usize,
            pw as usize,
            ph as usize,
            1usize,
            dst.plane_strides[pl] as usize,
            pbpp,
            pstride,
            1usize,
            1usize,
            dst.plane_layer_strides[pl] as usize,
            0usize,
        )
    } else {
        (
            dst.bound_ptr,
            dst.bound_size as usize,
            ImageState::mip_dim(dst.width, dst_mip) as usize,
            ImageState::mip_dim(dst.height, dst_mip) as usize,
            ImageState::mip_dim(dst.depth, dst_mip) as usize,
            dst.mip_stride(dst_mip) as usize,
            dst.bpp as usize,
            dst.bpp as usize,
            dst.block_w.max(1) as usize,
            dst.block_h.max(1) as usize,
            dst.layer_stride as usize,
            dst.mip_offsets[(dst_mip as usize).min(MAX_MIP_LEVELS - 1)] as usize,
        )
    };
    if s_ptr.is_null() || d_ptr.is_null() {
        return;
    }

    let sx = p.src_offset[0].max(0) as usize;
    let sy = p.src_offset[1].max(0) as usize;
    let sz = p.src_offset[2].max(0) as usize;
    let dx = p.dst_offset[0].max(0) as usize;
    let dy = p.dst_offset[1].max(0) as usize;
    let dz = p.dst_offset[2].max(0) as usize;
    if sx >= sw || sy >= sh || sz >= sd || dx >= dw || dy >= dh || dz >= dd {
        return;
    }
    // Vulkan §19.3: `extent` is always expressed in `srcImage` texels.
    let s_bx = sx / s_bw;
    let s_by = sy / s_bh;
    let d_bx = dx / d_bw;
    let d_by = dy / d_bh;
    let copy_bx = (p.extent[0] as usize)
        .min(sw - sx)
        .div_ceil(s_bw)
        .min((dw.div_ceil(d_bw)).saturating_sub(d_bx));
    let copy_by = (p.extent[1] as usize)
        .min(sh - sy)
        .div_ceil(s_bh)
        .min((dh.div_ceil(d_bh)).saturating_sub(d_by));
    let (s_asp_off, s_asp_len) =
        image_aspect_byte_slice(src.format, p.src_aspect_mask as u32, s_bpp);
    let (d_asp_off, d_asp_len) =
        image_aspect_byte_slice(dst.format, p.dst_aspect_mask as u32, d_bpp);
    let whole_pixel_copy = s_asp_off == 0
        && d_asp_off == 0
        && s_asp_len == s_bpp
        && d_asp_len == d_bpp
        && s_bpp == d_bpp
        && s_pstride == s_bpp
        && d_pstride == d_bpp;
    let elem_bytes = s_asp_len.min(d_asp_len);
    let bpp = s_bpp.min(d_bpp);
    let row_bytes = match copy_bx.checked_mul(bpp) {
        Some(v) => v,
        None => return,
    };
    let s_slice_stride = match sh.div_ceil(s_bh).checked_mul(s_stride) {
        Some(v) => v,
        None => return,
    };
    let d_slice_stride = match dh.div_ceil(d_bh).checked_mul(d_stride) {
        Some(v) => v,
        None => return,
    };
    let contiguous_copy =
        whole_pixel_copy && s_bx == 0 && d_bx == 0 && s_stride == d_stride && row_bytes == s_stride;
    let copy_samples = src.samples.min(dst.samples).max(1) as usize;
    let s_sample_stride = src.sample_stride as usize;
    let d_sample_stride = dst.sample_stride as usize;

    let copy_2d_slice = |s_slice: usize, d_slice: usize| {
        if !whole_pixel_copy {
            for row in 0..copy_by {
                let (Some(s_row), Some(d_row)) = (
                    s_by.checked_add(row)
                        .and_then(|r| r.checked_mul(s_stride))
                        .and_then(|o| s_slice.checked_add(o)),
                    d_by.checked_add(row)
                        .and_then(|r| r.checked_mul(d_stride))
                        .and_then(|o| d_slice.checked_add(o)),
                ) else {
                    continue;
                };
                for col in 0..copy_bx {
                    let (Some(s_off), Some(d_off)) = (
                        s_bx.checked_add(col)
                            .and_then(|c| c.checked_mul(s_pstride))
                            .and_then(|o| s_row.checked_add(o))
                            .and_then(|o| o.checked_add(s_asp_off)),
                        d_bx.checked_add(col)
                            .and_then(|c| c.checked_mul(d_pstride))
                            .and_then(|o| d_row.checked_add(o))
                            .and_then(|o| o.checked_add(d_asp_off)),
                    ) else {
                        continue;
                    };
                    if s_off.checked_add(elem_bytes).is_some_and(|e| e <= s_size)
                        && d_off.checked_add(elem_bytes).is_some_and(|e| e <= d_size)
                    {
                        unsafe {
                            core::ptr::copy(s_ptr.add(s_off), d_ptr.add(d_off), elem_bytes);
                        }
                    }
                }
            }
            return;
        }
        if contiguous_copy && copy_by > 0 {
            if let (Some(s_off), Some(d_off), Some(total_bytes)) = (
                s_by.checked_mul(s_stride)
                    .and_then(|o| s_slice.checked_add(o)),
                d_by.checked_mul(d_stride)
                    .and_then(|o| d_slice.checked_add(o)),
                copy_by.checked_mul(s_stride),
            ) {
                if s_off.checked_add(total_bytes).is_some_and(|e| e <= s_size)
                    && d_off.checked_add(total_bytes).is_some_and(|e| e <= d_size)
                {
                    unsafe {
                        core::ptr::copy(s_ptr.add(s_off), d_ptr.add(d_off), total_bytes);
                    }
                    return;
                }
            }
        }
        for row in 0..copy_by {
            let (Some(s_off), Some(d_off)) = (
                s_by.checked_add(row)
                    .and_then(|r| r.checked_mul(s_stride))
                    .and_then(|o| s_slice.checked_add(o))
                    .and_then(|o| s_bx.checked_mul(s_bpp).and_then(|x| o.checked_add(x))),
                d_by.checked_add(row)
                    .and_then(|r| r.checked_mul(d_stride))
                    .and_then(|o| d_slice.checked_add(o))
                    .and_then(|o| d_bx.checked_mul(d_bpp).and_then(|x| o.checked_add(x))),
            ) else {
                continue;
            };
            if s_off.checked_add(row_bytes).is_some_and(|e| e <= s_size)
                && d_off.checked_add(row_bytes).is_some_and(|e| e <= d_size)
            {
                unsafe {
                    core::ptr::copy(s_ptr.add(s_off), d_ptr.add(d_off), row_bytes);
                }
            }
        }
    };

    let src_rem_layers = src.array_layers.saturating_sub(p.src_base_layer);
    let dst_rem_layers = dst.array_layers.saturating_sub(p.dst_base_layer);
    let src_req_layers = if p.layer_count == u32::MAX {
        src_rem_layers
    } else {
        p.layer_count.max(1).min(src_rem_layers)
    };
    let dst_req_layers = if p.dst_layer_count == u32::MAX {
        dst_rem_layers
    } else {
        p.dst_layer_count.max(1).min(dst_rem_layers)
    };

    // Vulkan 1.1 (VK_KHR_maintenance1): copying between 3D and 2D array images maps
    // 3D depth slices to 2D array layers.
    if src.image_type == sys::VK_IMAGE_TYPE_3D && dst.image_type == sys::VK_IMAGE_TYPE_2D {
        let n_slices = (p.extent[2].max(1) as usize)
            .min(sd - sz)
            .min(dst_req_layers as usize);
        let s_base = s_mip_off;
        for i in 0..n_slices {
            if let (Some(s_slice), Some(d_base)) = (
                sz.checked_add(i)
                    .and_then(|z| z.checked_mul(s_slice_stride))
                    .and_then(|o| s_base.checked_add(o)),
                (p.dst_base_layer as usize)
                    .checked_add(i)
                    .and_then(|l| l.checked_mul(d_layer_stride))
                    .and_then(|o| o.checked_add(d_mip_off)),
            ) {
                copy_2d_slice(s_slice, d_base);
            }
        }
        return;
    }
    if src.image_type == sys::VK_IMAGE_TYPE_2D && dst.image_type == sys::VK_IMAGE_TYPE_3D {
        let n_slices = (p.extent[2].max(1) as usize)
            .min(dd - dz)
            .min(src_req_layers as usize);
        let d_base = d_mip_off;
        for i in 0..n_slices {
            if let (Some(s_base), Some(d_slice)) = (
                (p.src_base_layer as usize)
                    .checked_add(i)
                    .and_then(|l| l.checked_mul(s_layer_stride))
                    .and_then(|o| o.checked_add(s_mip_off)),
                dz.checked_add(i)
                    .and_then(|z| z.checked_mul(d_slice_stride))
                    .and_then(|o| d_base.checked_add(o)),
            ) {
                copy_2d_slice(s_base, d_slice);
            }
        }
        return;
    }

    let copy_d = (p.extent[2].max(1) as usize).min(sd - sz).min(dd - dz);
    let layers = src_req_layers.min(dst_req_layers);
    for l in 0..layers {
        let (Some(s_layer_base), Some(d_layer_base)) = (
            (p.src_base_layer as usize)
                .checked_add(l as usize)
                .and_then(|ly| ly.checked_mul(s_layer_stride))
                .and_then(|o| o.checked_add(s_mip_off)),
            (p.dst_base_layer as usize)
                .checked_add(l as usize)
                .and_then(|ly| ly.checked_mul(d_layer_stride))
                .and_then(|o| o.checked_add(d_mip_off)),
        ) else {
            continue;
        };
        for sample in 0..copy_samples {
            let (Some(s_base), Some(d_base)) = (
                sample
                    .checked_mul(s_sample_stride)
                    .and_then(|o| s_layer_base.checked_add(o)),
                sample
                    .checked_mul(d_sample_stride)
                    .and_then(|o| d_layer_base.checked_add(o)),
            ) else {
                continue;
            };
            for z in 0..copy_d {
                if let (Some(s_slice), Some(d_slice)) = (
                    sz.checked_add(z)
                        .and_then(|zz| zz.checked_mul(s_slice_stride))
                        .and_then(|o| s_base.checked_add(o)),
                    dz.checked_add(z)
                        .and_then(|zz| zz.checked_mul(d_slice_stride))
                        .and_then(|o| d_base.checked_add(o)),
                ) {
                    copy_2d_slice(s_slice, d_slice);
                }
            }
        }
    }
}

/// Fast RGBA8 <-> BGRA8 row swizzle (delegated to `vrooom-rop`'s portable `fearless_simd` kernel).
#[inline]
pub(super) unsafe fn swap_rb_row_u32(src: *const u8, dst: *mut u8, count_px: usize) {
    vrooom_rop::blit::swap_rb_row_u32(src, dst, count_px);
}

pub fn blit_image(src: &ImageState, dst: &ImageState, p: &CmdBlitImagePayload) {
    if src.bound_ptr.is_null() || dst.bound_ptr.is_null() {
        return;
    }
    let src_mip = p.src_mip_level.min(src.mip_levels.saturating_sub(1));
    let dst_mip = p.dst_mip_level.min(dst.mip_levels.saturating_sub(1));
    let sw = ImageState::mip_dim(src.width, src_mip).min(i32::MAX as u32) as i32;
    let sh = ImageState::mip_dim(src.height, src_mip).min(i32::MAX as u32) as i32;
    let sd = ImageState::mip_dim(src.depth, src_mip).min(i32::MAX as u32) as i32;
    let dw = ImageState::mip_dim(dst.width, dst_mip).min(i32::MAX as u32) as i32;
    let dh = ImageState::mip_dim(dst.height, dst_mip).min(i32::MAX as u32) as i32;
    let dd = ImageState::mip_dim(dst.depth, dst_mip).min(i32::MAX as u32) as i32;
    let s_stride = src.mip_stride(src_mip) as usize;
    let d_stride = dst.mip_stride(dst_mip) as usize;
    let Some(s_slice_stride) = (sh as usize)
        .div_ceil(src.block_h.max(1) as usize)
        .checked_mul(s_stride)
    else {
        return;
    };
    let Some(d_slice_stride) = (dh as usize).checked_mul(d_stride) else {
        return;
    };

    let sx0 = p.src_offsets[0][0] as f32;
    let sy0 = p.src_offsets[0][1] as f32;
    let sz0 = p.src_offsets[0][2] as f32;
    let sx1 = p.src_offsets[1][0] as f32;
    let sy1 = p.src_offsets[1][1] as f32;
    let sz1 = p.src_offsets[1][2] as f32;

    let dx0 = p.dst_offsets[0][0];
    let dy0 = p.dst_offsets[0][1];
    let dz0 = p.dst_offsets[0][2];
    let dx1 = p.dst_offsets[1][0];
    let dy1 = p.dst_offsets[1][1];
    let dz1 = p.dst_offsets[1][2];
    let dw_clamped = (dw as u32).min(i32::MAX as u32) as i32;
    let dh_clamped = (dh as u32).min(i32::MAX as u32) as i32;
    let dd_clamped = (dd as u32).min(i32::MAX as u32) as i32;
    let dst_span_x = (dx1 as i64 - dx0 as i64) as f32;
    let dst_span_y = (dy1 as i64 - dy0 as i64) as f32;
    let is_3d = src.image_type == sys::VK_IMAGE_TYPE_3D || dst.image_type == sys::VK_IMAGE_TYPE_3D;
    let dst_span_z = if is_3d {
        (dz1 as i64 - dz0 as i64) as f32
    } else {
        1.0
    };
    if dst_span_x.abs() < 1e-6 || dst_span_y.abs() < 1e-6 || (is_3d && dst_span_z.abs() < 1e-6) {
        return;
    }

    let d_min_x = dx0.min(dx1).clamp(0, dw_clamped);
    let d_max_x = dx0.max(dx1).clamp(0, dw_clamped);
    let d_min_y = dy0.min(dy1).clamp(0, dh_clamped);
    let d_max_y = dy0.max(dy1).clamp(0, dh_clamped);
    let (d_min_z, d_max_z) = if is_3d {
        (
            dz0.min(dz1).clamp(0, dd_clamped),
            dz0.max(dz1).clamp(0, dd_clamped),
        )
    } else {
        (0, 1)
    };
    let linear = p.filter == sys::VK_FILTER_LINEAR as u32;
    let layers = p
        .layer_count
        .max(1)
        .min(src.array_layers.saturating_sub(p.src_base_layer))
        .min(dst.array_layers.saturating_sub(p.dst_base_layer));

    let is_rgba8 = |f: sys::VkFormat| {
        matches!(
            f,
            sys::VK_FORMAT_R8G8B8A8_UNORM
                | sys::VK_FORMAT_R8G8B8A8_SRGB
                | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32
                | sys::VK_FORMAT_A8B8G8R8_SRGB_PACK32
        )
    };
    let is_bgra8 = |f: sys::VkFormat| {
        matches!(
            f,
            sys::VK_FORMAT_B8G8R8A8_UNORM | sys::VK_FORMAT_B8G8R8A8_SRGB
        )
    };
    let is_srgb = |f: sys::VkFormat| {
        matches!(
            f,
            sys::VK_FORMAT_R8G8B8A8_SRGB
                | sys::VK_FORMAT_A8B8G8R8_SRGB_PACK32
                | sys::VK_FORMAT_B8G8R8A8_SRGB
        )
    };

    // Fast path 1: 1:1 unscaled blit (including Y-flip, e.g. ANGLE/WebGL swapchain present!)
    let src_dx = p.src_offsets[1][0] as i64 - p.src_offsets[0][0] as i64;
    let src_dy = p.src_offsets[1][1] as i64 - p.src_offsets[0][1] as i64;
    let dst_dx = dx1 as i64 - dx0 as i64;
    let dst_dy = dy1 as i64 - dy0 as i64;
    let exact_1to1_x = src_dx == dst_dx && dst_dx > 0;
    let exact_1to1_y = src_dy.abs() == dst_dy.abs() && dst_dy != 0;
    // A depth/stencil blit uses matching formats, aspects and nearest filtering.
    let depth_stencil =
        p.aspect_mask & (sys::VK_IMAGE_ASPECT_DEPTH_BIT | sys::VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
    let (start, count) = image_aspect_byte_slice(src.format, p.aspect_mask, src.bpp as usize);
    if depth_stencil
        && (src.format != dst.format || src.bpp != dst.bpp || start + count > src.bpp as usize)
    {
        return;
    }
    let same_fmt_exact = src.format == dst.format && count == src.bpp as usize;
    let swap_rb_exact = ((is_rgba8(src.format) && is_bgra8(dst.format))
        || (is_bgra8(src.format) && is_rgba8(dst.format)))
        && is_srgb(src.format) == is_srgb(dst.format);

    // Compute byte-range overlap across the backing allocations upfront (covering distinct
    // `VkImage`s aliased onto overlapping ranges of the same `VkDeviceMemory`) so neither
    // Fast Path 1 (`swap_rb_row_u32` / row-direction copy) nor Fast Path 1b (`downsample_2x2`)
    // can ever alias `&[u8]`/`&mut [u8]` or overwrite uncopied rows.
    let s_addr_lo = src.bound_ptr as usize;
    let s_addr_hi = s_addr_lo.saturating_add(src.bound_size as usize);
    let d_addr_lo = dst.bound_ptr as usize;
    let d_addr_hi = d_addr_lo.saturating_add(dst.bound_size as usize);
    let backing_overlaps = s_addr_lo < d_addr_hi && d_addr_lo < s_addr_hi;

    if !is_3d
        && src.layout_kind == IMG_LAYOUT_LINEAR
        && dst.layout_kind == IMG_LAYOUT_LINEAR
        && exact_1to1_x
        && exact_1to1_y
        && (same_fmt_exact || swap_rb_exact)
    {
        let flip_y = (src_dy > 0) != (dst_dy > 0);
        let s_x_start = p.src_offsets[0][0];
        let s_y_min = p.src_offsets[0][1].min(p.src_offsets[1][1]);
        let s_y_max = p.src_offsets[0][1].max(p.src_offsets[1][1]);
        if s_x_start >= 0
            && (s_x_start as i64) + dst_dx <= sw as i64
            && s_y_min >= 0
            && s_y_max <= sh
            && d_min_x == dx0
            && d_max_x == dx1
            && d_min_y == dy0.min(dy1)
            && d_max_y == dy0.max(dy1)
            && (!backing_overlaps || (!flip_y && same_fmt_exact && s_stride == d_stride))
        {
            let bpp = src.bpp as usize;
            let copy_w = (d_max_x - d_min_x) as usize;
            let row_bytes = copy_w * bpp;
            let rows = (d_max_y - d_min_y) as usize;
            let contiguous_blit = same_fmt_exact
                && !flip_y
                && s_x_start == 0
                && d_min_x == 0
                && s_stride == d_stride
                && row_bytes == s_stride;
            for l in 0..layers {
                let s_base = src.subresource_offset(src_mip, p.src_base_layer + l) as usize;
                let d_base = dst.subresource_offset(dst_mip, p.dst_base_layer + l) as usize;
                let s_first_addr = s_addr_lo
                    .saturating_add(s_base)
                    .saturating_add((s_y_min as usize).saturating_mul(s_stride));
                let d_first_addr = d_addr_lo
                    .saturating_add(d_base)
                    .saturating_add((d_min_y as usize).saturating_mul(d_stride));
                let reverse_rows = backing_overlaps && !flip_y && d_first_addr > s_first_addr;
                if contiguous_blit && rows > 0 {
                    let s_off = (s_y_min as usize)
                        .checked_mul(s_stride)
                        .and_then(|o| s_base.checked_add(o));
                    let d_off = (d_min_y as usize)
                        .checked_mul(d_stride)
                        .and_then(|o| d_base.checked_add(o));
                    let total_bytes = rows.checked_mul(s_stride);
                    if let (Some(s_off), Some(d_off), Some(total_bytes)) =
                        (s_off, d_off, total_bytes)
                    {
                        if s_off
                            .checked_add(total_bytes)
                            .is_some_and(|e| e <= src.bound_size as usize)
                            && d_off
                                .checked_add(total_bytes)
                                .is_some_and(|e| e <= dst.bound_size as usize)
                        {
                            unsafe {
                                core::ptr::copy(
                                    src.bound_ptr.add(s_off),
                                    dst.bound_ptr.add(d_off),
                                    total_bytes,
                                );
                            }
                            continue;
                        }
                    }
                }
                for step in 0..rows {
                    let r = if reverse_rows { rows - 1 - step } else { step };
                    let dy = (d_min_y as usize) + r;
                    let sy = if flip_y {
                        (s_y_max as usize) - 1 - r
                    } else {
                        (s_y_min as usize) + r
                    };
                    let s_off = sy
                        .checked_mul(s_stride)
                        .and_then(|o| s_base.checked_add(o))
                        .and_then(|o| {
                            (s_x_start as usize)
                                .checked_mul(bpp)
                                .and_then(|x| o.checked_add(x))
                        });
                    let d_off = dy
                        .checked_mul(d_stride)
                        .and_then(|o| d_base.checked_add(o))
                        .and_then(|o| {
                            (d_min_x as usize)
                                .checked_mul(bpp)
                                .and_then(|x| o.checked_add(x))
                        });
                    if let (Some(s_off), Some(d_off)) = (s_off, d_off) {
                        if s_off
                            .checked_add(row_bytes)
                            .is_some_and(|e| e <= src.bound_size as usize)
                            && d_off
                                .checked_add(row_bytes)
                                .is_some_and(|e| e <= dst.bound_size as usize)
                        {
                            unsafe {
                                let sp = src.bound_ptr.add(s_off);
                                let dp = dst.bound_ptr.add(d_off);
                                if same_fmt_exact {
                                    core::ptr::copy(sp, dp, row_bytes);
                                } else {
                                    swap_rb_row_u32(sp, dp, copy_w);
                                }
                            }
                        }
                    }
                }
            }
            return;
        }
    }

    // Fast path 1b: exact 2×2 box linear downsample for RGBA8/BGRA8 UNORM (e.g. vkQuake mipmaps!)
    let fast_unorm8 = (src.format == sys::VK_FORMAT_R8G8B8A8_UNORM
        || src.format == sys::VK_FORMAT_B8G8R8A8_UNORM)
        && (dst.format == sys::VK_FORMAT_R8G8B8A8_UNORM
            || dst.format == sys::VK_FORMAT_B8G8R8A8_UNORM);
    let self_overlap_1b = if !backing_overlaps || layers == 0 {
        false
    } else {
        let mut ranges_overlap = false;
        let last_l = layers - 1;
        let s_lo =
            s_addr_lo.saturating_add(src.subresource_offset(src_mip, p.src_base_layer) as usize);
        let s_hi_off = (src.subresource_offset(src_mip, p.src_base_layer + last_l) as usize)
            .saturating_add((p.src_offsets[1][1].max(0) as usize).saturating_mul(s_stride));
        let s_hi = s_addr_lo.saturating_add(s_hi_off).min(s_addr_hi);
        let d_lo =
            d_addr_lo.saturating_add(dst.subresource_offset(dst_mip, p.dst_base_layer) as usize);
        let d_hi_off = (dst.subresource_offset(dst_mip, p.dst_base_layer + last_l) as usize)
            .saturating_add((d_max_y.max(0) as usize).saturating_mul(d_stride));
        let d_hi = d_addr_lo.saturating_add(d_hi_off).min(d_addr_hi);
        if s_lo < d_hi && d_lo < s_hi {
            // Same backing pointer & identical mip layout with disjoint layers or XY rects
            // is still safe; any other byte-range overlap (including aliased distinct images)
            // falls back to the generic blit path.
            let same_layout_disjoint = src.bound_ptr == dst.bound_ptr
                && src.bound_size == dst.bound_size
                && src_mip == dst_mip
                && s_stride == d_stride
                && src.layer_stride == dst.layer_stride
                && src.mip_offsets[(src_mip as usize).min(src.mip_offsets.len() - 1)]
                    == dst.mip_offsets[(dst_mip as usize).min(dst.mip_offsets.len() - 1)]
                && (p.src_base_layer >= p.dst_base_layer.saturating_add(layers)
                    || p.dst_base_layer >= p.src_base_layer.saturating_add(layers)
                    || p.src_offsets[0][0] >= d_max_x
                    || d_min_x >= p.src_offsets[1][0]
                    || p.src_offsets[0][1] >= d_max_y
                    || d_min_y >= p.src_offsets[1][1]);
            ranges_overlap = !same_layout_disjoint;
        }
        ranges_overlap
    };
    if !is_3d
        && linear
        && fast_unorm8
        && !self_overlap_1b
        && src.layout_kind == IMG_LAYOUT_LINEAR
        && dst.layout_kind == IMG_LAYOUT_LINEAR
        && dst_dx > 0
        && dst_dy > 0
        && src_dx == dst_dx * 2
        && src_dy == dst_dy * 2
        && p.src_offsets[0][0] >= 0
        && p.src_offsets[1][0] <= sw
        && p.src_offsets[0][1] >= 0
        && p.src_offsets[1][1] <= sh
        && d_min_x == dx0
        && d_max_x == dx1
        && d_min_y == dy0
        && d_max_y == dy1
    {
        let swap_rb = src.format != dst.format;
        let sx_base = p.src_offsets[0][0] as usize;
        let sy_base = p.src_offsets[0][1] as usize;
        let out_w = dst_dx as usize;
        let out_h = dst_dy as usize;
        for l in 0..layers {
            let s_base = src.subresource_offset(src_mip, p.src_base_layer + l) as usize;
            let d_base = dst.subresource_offset(dst_mip, p.dst_base_layer + l) as usize;
            let s_end = src.bound_size as usize;
            let d_end = dst.bound_size as usize;
            let s_ok = out_h
                .checked_mul(2)
                .and_then(|h2| sy_base.checked_add(h2))
                .map(|y| y.saturating_sub(1))
                .and_then(|y| y.checked_mul(s_stride))
                .and_then(|ro| {
                    out_w
                        .checked_mul(2)
                        .and_then(|w2| sx_base.checked_add(w2))
                        .and_then(|x| x.checked_mul(4))
                        .and_then(|xo| ro.checked_add(xo))
                })
                .and_then(|tot| s_base.checked_add(tot))
                .is_some_and(|end| end <= s_end);
            let d_ok = (d_min_y as usize)
                .checked_add(out_h)
                .map(|y| y.saturating_sub(1))
                .and_then(|y| y.checked_mul(d_stride))
                .and_then(|ro| {
                    (d_min_x as usize)
                        .checked_add(out_w)
                        .and_then(|x| x.checked_mul(4))
                        .and_then(|xo| ro.checked_add(xo))
                })
                .and_then(|tot| d_base.checked_add(tot))
                .is_some_and(|end| end <= d_end);
            if !s_ok || !d_ok {
                break;
            }
            unsafe {
                let s_ptr = src.bound_ptr.add(s_base);
                let d_ptr = dst.bound_ptr.add(d_base);
                for r in 0..out_h {
                    let r0 = s_ptr.add((sy_base + r * 2) * s_stride + sx_base * 4);
                    let r1 = s_ptr.add((sy_base + r * 2 + 1) * s_stride + sx_base * 4);
                    let dp =
                        d_ptr.add(((d_min_y as usize) + r) * d_stride + (d_min_x as usize) * 4);
                    vrooom_rop::blit::downsample_2x2_row_unorm8(r0, r1, dp, out_w, swap_rb);
                }
            }
        }
        return;
    }

    // Fast path 2: scaled linear/nearest blit between linear UNORM RGBA8/BGRA8 formats
    if !is_3d && fast_unorm8 {
        #[inline(always)]
        fn fast_floor_i32(x: f32) -> i32 {
            let i = x as i32;
            i.saturating_sub((x < (i as f32)) as i32)
        }
        let swap_rb = src.format != dst.format;
        // Map each pixel center independently: repeated f32 additions drift across wide rows.
        let inv_dx = (sx1 - sx0) / dst_span_x;
        let inv_dy = (sy1 - sy0) / dst_span_y;
        let max_sx = sw - 1;
        let max_sy = sh - 1;
        for l in 0..layers {
            let s_base = src.subresource_offset(src_mip, p.src_base_layer + l) as usize;
            let d_base = dst.subresource_offset(dst_mip, p.dst_base_layer + l) as usize;
            let s_end = src.bound_size as usize;
            let d_end = dst.bound_size as usize;
            let s_ok = (sh as usize)
                .saturating_sub(1)
                .checked_mul(s_stride)
                .and_then(|ro| {
                    (sw as usize)
                        .checked_mul(4)
                        .and_then(|xo| ro.checked_add(xo))
                })
                .and_then(|tot| s_base.checked_add(tot))
                .is_some_and(|end| end <= s_end);
            let d_ok = (d_max_y as usize)
                .saturating_sub(1)
                .checked_mul(d_stride)
                .and_then(|ro| {
                    (d_max_x as usize)
                        .checked_mul(4)
                        .and_then(|xo| ro.checked_add(xo))
                })
                .and_then(|tot| d_base.checked_add(tot))
                .is_some_and(|end| end <= d_end);
            if !s_ok || !d_ok {
                break;
            }
            unsafe {
                let s_ptr = src.bound_ptr.add(s_base);
                let d_ptr = dst.bound_ptr.add(d_base);
                for dy in d_min_y..d_max_y {
                    let sy_f = sy0 + ((dy as f32 + 0.5) - dy0 as f32) * inv_dy;
                    let d_row = d_ptr.add((dy as usize) * d_stride) as *mut u32;
                    if !linear {
                        let sy = fast_floor_i32(sy_f).clamp(0, max_sy) as usize;
                        let s_row = s_ptr.add(sy * s_stride) as *const u32;
                        for dx in d_min_x..d_max_x {
                            let sx_f = sx0 + ((dx as f32 + 0.5) - dx0 as f32) * inv_dx;
                            let sx = fast_floor_i32(sx_f).clamp(0, max_sx) as usize;
                            let mut px = core::ptr::read_unaligned(s_row.add(sx));
                            if swap_rb {
                                px = (px & 0xFF00_FF00)
                                    | ((px & 0x00FF_0000) >> 16)
                                    | ((px & 0x0000_00FF) << 16);
                            }
                            core::ptr::write_unaligned(d_row.add(dx as usize), px);
                        }
                    } else {
                        let v = sy_f - 0.5;
                        let y0_i = fast_floor_i32(v);
                        let fy = ((v - y0_i as f32).clamp(0.0, 1.0) * 256.0 + 0.5) as u32;
                        let iy0 = y0_i.clamp(0, max_sy) as usize;
                        let iy1 = y0_i.saturating_add(1).clamp(0, max_sy) as usize;
                        let s_row0 = s_ptr.add(iy0 * s_stride) as *const u32;
                        let s_row1 = s_ptr.add(iy1 * s_stride) as *const u32;
                        let ify = 256 - fy;
                        for dx in d_min_x..d_max_x {
                            let u = sx0 + ((dx as f32 + 0.5) - dx0 as f32) * inv_dx - 0.5;
                            let x0_i = fast_floor_i32(u);
                            let fx = ((u - x0_i as f32).clamp(0.0, 1.0) * 256.0 + 0.5) as u32;
                            let ifx = 256 - fx;
                            let ix0 = x0_i.clamp(0, max_sx) as usize;
                            let ix1 = x0_i.saturating_add(1).clamp(0, max_sx) as usize;
                            let p00 = core::ptr::read_unaligned(s_row0.add(ix0));
                            let p10 = core::ptr::read_unaligned(s_row0.add(ix1));
                            let p01 = core::ptr::read_unaligned(s_row1.add(ix0));
                            let p11 = core::ptr::read_unaligned(s_row1.add(ix1));
                            let w00 = (ifx * ify) as u64;
                            let w10 = (fx * ify) as u64;
                            let w01 = (ifx * fy) as u64;
                            let w11 = (fx * fy) as u64;
                            let unpack_rb =
                                |p: u32| ((p & 0xFF) as u64) | ((((p >> 16) & 0xFF) as u64) << 32);
                            let unpack_ga =
                                |p: u32| (((p >> 8) & 0xFF) as u64) | (((p >> 24) as u64) << 32);
                            let rb = (unpack_rb(p00) * w00
                                + unpack_rb(p10) * w10
                                + unpack_rb(p01) * w01
                                + unpack_rb(p11) * w11
                                + 0x0000_8000_0000_8000)
                                >> 16;
                            let ga = (unpack_ga(p00) * w00
                                + unpack_ga(p10) * w10
                                + unpack_ga(p01) * w01
                                + unpack_ga(p11) * w11
                                + 0x0000_8000_0000_8000)
                                >> 16;
                            let mut px = (rb as u32 & 0xFF)
                                | ((ga as u32 & 0xFF) << 8)
                                | (((rb >> 32) as u32 & 0xFF) << 16)
                                | (((ga >> 32) as u32 & 0xFF) << 24);
                            if swap_rb {
                                px = (px & 0xFF00_FF00)
                                    | ((px & 0x00FF_0000) >> 16)
                                    | ((px & 0x0000_00FF) << 16);
                            }
                            core::ptr::write_unaligned(d_row.add(dx as usize), px);
                        }
                    }
                }
            }
        }
        return;
    }

    for l in 0..layers {
        let s_base = src.subresource_offset(src_mip, p.src_base_layer + l) as usize;
        let d_base = dst.subresource_offset(dst_mip, p.dst_base_layer + l) as usize;

        let source_offset = |cx: usize, cy: usize, cz: usize| {
            let z = cz.checked_mul(s_slice_stride)?;
            let y = cy.checked_mul(s_stride)?;
            let x = cx.checked_mul(src.bpp as usize)?;
            let off = s_base.checked_add(z)?.checked_add(y)?.checked_add(x)?;
            (off.checked_add(src.bpp as usize)? <= src.bound_size as usize).then_some(off)
        };
        let read_src = |ix: i32, iy: i32, iz: i32| -> [f32; 4] {
            let cx = ix.clamp(0, sw - 1) as usize;
            let cy = iy.clamp(0, sh - 1) as usize;
            let cz = iz.clamp(0, sd - 1) as usize;
            if src.layout_kind != IMG_LAYOUT_LINEAR {
                let bw = src.block_w.max(1) as usize;
                let bh = src.block_h.max(1) as usize;
                let bx = cx / bw;
                let by = cy / bh;
                let lx = (cx % bw) as u32;
                let ly = (cy % bh) as u32;
                let off = cz
                    .checked_mul(s_slice_stride)
                    .and_then(|z| by.checked_mul(s_stride).and_then(|y| z.checked_add(y)))
                    .and_then(|zy| {
                        bx.checked_mul(src.bpp as usize)
                            .and_then(|x| zy.checked_add(x))
                    })
                    .and_then(|zyx| s_base.checked_add(zyx));
                if let Some(off) = off {
                    if off
                        .checked_add(src.bpp as usize)
                        .is_some_and(|end| end <= src.bound_size as usize)
                    {
                        let p = unsafe { src.bound_ptr.add(off) };
                        return match src.layout_kind {
                            IMG_LAYOUT_ETC2_EAC => unsafe {
                                etc2::decode_etc2_eac_texel(src.format as u32, p, lx, ly)
                            },
                            IMG_LAYOUT_ASTC_LDR => unsafe {
                                astc::decode_astc_ldr_texel(src.format as u32, p, lx, ly)
                            },
                            IMG_LAYOUT_BC => unsafe {
                                bc::decode_bc_texel(src.format as u32, p, lx, ly)
                            },
                            _ => [0.0, 0.0, 0.0, 1.0],
                        };
                    }
                }
                return [0.0, 0.0, 0.0, 1.0];
            }
            if let Some(off) = source_offset(cx, cy, cz) {
                return read_color_pixel(unsafe { src.bound_ptr.add(off) }, src.format);
            }
            [0.0, 0.0, 0.0, 1.0]
        };

        for dz in d_min_z..d_max_z {
            let sz_f = if is_3d {
                let tz = ((dz as f32 + 0.5) - dz0 as f32) / dst_span_z;
                sz0 + tz * (sz1 - sz0)
            } else {
                0.0
            };
            let Some(d_slice_off) = (dz as usize)
                .checked_mul(d_slice_stride)
                .and_then(|z| d_base.checked_add(z))
            else {
                break;
            };
            for dy in d_min_y..d_max_y {
                let ty = ((dy as f32 + 0.5) - dy0 as f32) / dst_span_y;
                let sy_f = sy0 + ty * (sy1 - sy0);
                for dx in d_min_x..d_max_x {
                    let tx = ((dx as f32 + 0.5) - dx0 as f32) / dst_span_x;
                    let sx_f = sx0 + tx * (sx1 - sx0);

                    let Some(d_off) = (dy as usize)
                        .checked_mul(d_stride)
                        .and_then(|y| (dx as usize).checked_mul(dst.bpp as usize)?.checked_add(y))
                        .and_then(|yx| d_slice_off.checked_add(yx))
                        .filter(|off| {
                            off.checked_add(dst.bpp as usize)
                                .is_some_and(|end| end <= dst.bound_size as usize)
                        })
                    else {
                        continue;
                    };
                    if depth_stencil {
                        let x = (sx_f.floor() as i32).clamp(0, sw - 1) as usize;
                        let y = (sy_f.floor() as i32).clamp(0, sh - 1) as usize;
                        let z = (sz_f.floor() as i32).clamp(0, sd - 1) as usize;
                        if let Some(off) = source_offset(x, y, z) {
                            unsafe {
                                core::ptr::copy(
                                    src.bound_ptr.add(off + start),
                                    dst.bound_ptr.add(d_off + start),
                                    count,
                                );
                            }
                        }
                        continue;
                    }
                    let rgba = if !linear {
                        read_src(
                            sx_f.floor() as i32,
                            sy_f.floor() as i32,
                            sz_f.floor() as i32,
                        )
                    } else {
                        let u = sx_f - 0.5;
                        let v = sy_f - 0.5;
                        let ux = u.floor();
                        let vy = v.floor();
                        let x0 = ux as i32;
                        let y0 = vy as i32;
                        let fx = u - ux;
                        let fy = v - vy;
                        let sample_slice = |iz: i32| -> [f32; 4] {
                            let c00 = read_src(x0, y0, iz);
                            let c10 = read_src(x0.saturating_add(1), y0, iz);
                            let c01 = read_src(x0, y0.saturating_add(1), iz);
                            let c11 = read_src(x0.saturating_add(1), y0.saturating_add(1), iz);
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
                        };
                        if !is_3d || sd <= 1 {
                            sample_slice(0)
                        } else {
                            let w = sz_f - 0.5;
                            let wz = w.floor();
                            let z0 = wz as i32;
                            let fz = w - wz;
                            let s0 = sample_slice(z0);
                            let s1 = sample_slice(z0.saturating_add(1));
                            let om = 1.0 - fz;
                            [
                                s0[0] * om + s1[0] * fz,
                                s0[1] * om + s1[1] * fz,
                                s0[2] * om + s1[2] * fz,
                                s0[3] * om + s1[3] * fz,
                            ]
                        }
                    };

                    let out_rgba = clamp_int_for_blit(dst.format, rgba);
                    write_color_pixel(unsafe { dst.bound_ptr.add(d_off) }, dst.format, out_rgba);
                }
            }
        }
    }
}

/// Clamp integer channels to the destination format's representable range per Vulkan §19.5
/// (`vkCmdBlitImage`). Non-integer and 32-bit integer formats pass through unchanged.
#[inline(always)]
pub(super) fn clamp_int_for_blit(dst_format: sys::VkFormat, rgba: [f32; 4]) -> [f32; 4] {
    match dst_format {
        sys::VK_FORMAT_R8_UINT
        | sys::VK_FORMAT_R8G8_UINT
        | sys::VK_FORMAT_R8G8B8A8_UINT
        | sys::VK_FORMAT_A8B8G8R8_UINT_PACK32
        | sys::VK_FORMAT_B8G8R8A8_UINT => [
            f32::from_bits(rgba[0].to_bits().min(255)),
            f32::from_bits(rgba[1].to_bits().min(255)),
            f32::from_bits(rgba[2].to_bits().min(255)),
            f32::from_bits(rgba[3].to_bits().min(255)),
        ],
        sys::VK_FORMAT_R8_SINT
        | sys::VK_FORMAT_R8G8_SINT
        | sys::VK_FORMAT_R8G8B8A8_SINT
        | sys::VK_FORMAT_A8B8G8R8_SINT_PACK32
        | sys::VK_FORMAT_B8G8R8A8_SINT => [
            f32::from_bits((rgba[0].to_bits() as i32).clamp(-128, 127) as u32),
            f32::from_bits((rgba[1].to_bits() as i32).clamp(-128, 127) as u32),
            f32::from_bits((rgba[2].to_bits() as i32).clamp(-128, 127) as u32),
            f32::from_bits((rgba[3].to_bits() as i32).clamp(-128, 127) as u32),
        ],
        sys::VK_FORMAT_R16_UINT | sys::VK_FORMAT_R16G16_UINT | sys::VK_FORMAT_R16G16B16A16_UINT => {
            [
                f32::from_bits(rgba[0].to_bits().min(65_535)),
                f32::from_bits(rgba[1].to_bits().min(65_535)),
                f32::from_bits(rgba[2].to_bits().min(65_535)),
                f32::from_bits(rgba[3].to_bits().min(65_535)),
            ]
        }
        sys::VK_FORMAT_R16_SINT | sys::VK_FORMAT_R16G16_SINT | sys::VK_FORMAT_R16G16B16A16_SINT => {
            [
                f32::from_bits((rgba[0].to_bits() as i32).clamp(-32_768, 32_767) as u32),
                f32::from_bits((rgba[1].to_bits() as i32).clamp(-32_768, 32_767) as u32),
                f32::from_bits((rgba[2].to_bits() as i32).clamp(-32_768, 32_767) as u32),
                f32::from_bits((rgba[3].to_bits() as i32).clamp(-32_768, 32_767) as u32),
            ]
        }
        sys::VK_FORMAT_A2B10G10R10_UINT_PACK32 | sys::VK_FORMAT_A2R10G10B10_UINT_PACK32 => [
            f32::from_bits(rgba[0].to_bits().min(1023)),
            f32::from_bits(rgba[1].to_bits().min(1023)),
            f32::from_bits(rgba[2].to_bits().min(1023)),
            f32::from_bits(rgba[3].to_bits().min(3)),
        ],
        _ => rgba,
    }
}

pub fn clear_color_image(img: &ImageState, p: &CmdClearColorImagePayload) {
    if img.bound_ptr.is_null() {
        return;
    }
    let base_mip = p.base_mip_level.min(img.mip_levels.saturating_sub(1));
    let rem_mips = img.mip_levels.saturating_sub(base_mip);
    let mips = if p.level_count == u32::MAX {
        rem_mips
    } else {
        p.level_count.min(rem_mips)
    };
    let base_layer = p.base_array_layer.min(img.array_layers.saturating_sub(1));
    let rem_layers = img.array_layers.saturating_sub(base_layer);
    let layers = if p.layer_count == u32::MAX {
        rem_layers
    } else {
        p.layer_count.min(rem_layers)
    };
    for l in base_layer..base_layer + layers {
        for m in base_mip..base_mip + mips {
            let off = img.subresource_offset(m, l) as usize;
            if off >= img.bound_size as usize {
                continue;
            }
            let mw = ImageState::mip_dim(img.width, m);
            let mh = ImageState::mip_dim(img.height, m);
            let md = ImageState::mip_dim(img.depth, m);
            let row_stride = img.mip_stride(m);
            let Some(slice_stride) = (mh as usize).checked_mul(row_stride as usize) else {
                continue;
            };
            let Some(required_span) = (if img.samples > 1 {
                ((img.samples as usize) - 1)
                    .checked_mul(img.sample_stride as usize)
                    .and_then(|s| s.checked_add(slice_stride))
            } else {
                Some(slice_stride)
            }) else {
                continue;
            };
            for z in 0..md as usize {
                let Some(z_off) = z
                    .checked_mul(slice_stride)
                    .and_then(|dz| off.checked_add(dz))
                else {
                    break;
                };
                if z_off
                    .checked_add(required_span)
                    .is_none_or(|end| end > img.bound_size as usize)
                {
                    break;
                }
                let att = ActiveAttachment {
                    ptr: unsafe { img.bound_ptr.add(z_off) },
                    width: mw,
                    height: mh,
                    row_stride,
                    bpp: img.bpp,
                    format: img.format,
                    samples: img.samples,
                    sample_stride: img.sample_stride,
                    ..ActiveAttachment::default()
                };
                clear_color_attachment(
                    &att,
                    PixelRect {
                        min_x: 0,
                        min_y: 0,
                        max_x: mw as i32,
                        max_y: mh as i32,
                    },
                    p.color,
                );
            }
        }
    }
}

pub fn clear_depth_stencil_image(img: &ImageState, p: &CmdClearDepthStencilImagePayload) {
    if img.bound_ptr.is_null() {
        return;
    }
    let clear_d = (p.aspect_mask & sys::VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
    let clear_s = (p.aspect_mask & sys::VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
    let base_mip = p.base_mip_level.min(img.mip_levels.saturating_sub(1));
    let rem_mips = img.mip_levels.saturating_sub(base_mip);
    let mips = if p.level_count == u32::MAX {
        rem_mips
    } else {
        p.level_count.min(rem_mips)
    };
    let base_layer = p.base_array_layer.min(img.array_layers.saturating_sub(1));
    let rem_layers = img.array_layers.saturating_sub(base_layer);
    let layers = if p.layer_count == u32::MAX {
        rem_layers
    } else {
        p.layer_count.min(rem_layers)
    };
    for l in base_layer..base_layer + layers {
        for m in base_mip..base_mip + mips {
            let off = img.subresource_offset(m, l) as usize;
            if off >= img.bound_size as usize {
                continue;
            }
            let mw = ImageState::mip_dim(img.width, m);
            let mh = ImageState::mip_dim(img.height, m);
            let md = ImageState::mip_dim(img.depth, m);
            let row_stride = img.mip_stride(m);
            let Some(slice_stride) = (mh as usize).checked_mul(row_stride as usize) else {
                continue;
            };
            let Some(required_span) = (if img.samples > 1 {
                ((img.samples as usize) - 1)
                    .checked_mul(img.sample_stride as usize)
                    .and_then(|s| s.checked_add(slice_stride))
            } else {
                Some(slice_stride)
            }) else {
                continue;
            };
            for z in 0..md as usize {
                let Some(z_off) = z
                    .checked_mul(slice_stride)
                    .and_then(|dz| off.checked_add(dz))
                else {
                    break;
                };
                if z_off
                    .checked_add(required_span)
                    .is_none_or(|end| end > img.bound_size as usize)
                {
                    break;
                }
                let att = ActiveAttachment {
                    ptr: unsafe { img.bound_ptr.add(z_off) },
                    width: mw,
                    height: mh,
                    row_stride,
                    bpp: img.bpp,
                    format: img.format,
                    samples: img.samples,
                    sample_stride: img.sample_stride,
                    ..ActiveAttachment::default()
                };
                clear_depth_stencil_attachment(
                    &att,
                    PixelRect {
                        min_x: 0,
                        min_y: 0,
                        max_x: mw as i32,
                        max_y: mh as i32,
                    },
                    clear_d,
                    p.depth,
                    clear_s,
                    p.stencil,
                );
            }
        }
    }
}
