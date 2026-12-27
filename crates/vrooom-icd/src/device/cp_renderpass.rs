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

//! Command Processor render pass, dynamic rendering, subpass resolve, parallel transfer,
//! and attachment clear execution.
//!
//! ## Sections
//! - `resolve_image_cmd_parallel` / `resolve_image_view` / `bind_subpass_attachments`:
//!   MSAA resolve & subpass attachment setup
//! - `dispatch_parallel_transfer`: parallel band transfer dispatch
//! - `flush_screen_tile_caches` / `resolve_active_subpass` / `advance_subpass`:
//!   tile-cache flush, subpass MSAA/external-YCbCr resolve, and subpass progression
//! - `begin_render_pass` / `begin_rendering`: pass lifecycle & load/store ops
//! - `try_in_band_clear_attachments` / `clear_attachments`: fast & direct clears

use super::*;

impl CpTokenSink<'_> {
    /// Execute `vkCmdResolveImage` / `vkCmdResolveImage2` with parallel worker bands on large regions.
    pub(super) fn resolve_image_cmd_parallel(
        &self,
        src: &ImageState,
        dst: &ImageState,
        p: &CmdResolveImagePayload,
    ) {
        if src.bound_ptr.is_null() || dst.bound_ptr.is_null() {
            return;
        }
        let src_mip = p.src_mip_level.min(src.mip_levels.saturating_sub(1));
        let dst_mip = p.dst_mip_level.min(dst.mip_levels.saturating_sub(1));
        let sw = ImageState::mip_dim(src.width, src_mip) as usize;
        let sh = ImageState::mip_dim(src.height, src_mip) as usize;
        let sd = ImageState::mip_dim(src.depth, src_mip) as usize;
        let dw = ImageState::mip_dim(dst.width, dst_mip) as usize;
        let dh = ImageState::mip_dim(dst.height, dst_mip) as usize;
        let dd = ImageState::mip_dim(dst.depth, dst_mip) as usize;
        let sx = p.src_offset[0].max(0) as usize;
        let sy = p.src_offset[1].max(0) as usize;
        let sz = p.src_offset[2].max(0) as usize;
        let dx = p.dst_offset[0].max(0) as usize;
        let dy = p.dst_offset[1].max(0) as usize;
        let dz = p.dst_offset[2].max(0) as usize;
        if sx >= sw || sy >= sh || sz >= sd || dx >= dw || dy >= dh || dz >= dd {
            return;
        }
        let copy_w = (p.extent[0] as usize).min(sw - sx).min(dw - dx);
        let copy_h = (p.extent[1] as usize).min(sh - sy).min(dh - dy);
        let copy_d = (p.extent[2].max(1) as usize).min(sd - sz).min(dd - dz);
        if copy_w == 0 || copy_h == 0 || copy_d == 0 {
            return;
        }
        let s_stride = src.mip_stride(src_mip) as usize;
        let d_stride = dst.mip_stride(dst_mip) as usize;
        let s_slice_stride = sh * s_stride;
        let d_slice_stride = dh * d_stride;
        let layers = p
            .layer_count
            .max(1)
            .min(src.array_layers.saturating_sub(p.src_base_layer))
            .min(dst.array_layers.saturating_sub(p.dst_base_layer));
        let band_rect = PixelRect {
            min_x: 0,
            min_y: 0,
            max_x: copy_w as i32,
            max_y: copy_h as i32,
        };
        let is_ds =
            depth_stencil_bpp(src.format).is_some() && depth_stencil_bpp(dst.format).is_some();
        let custom_color_mode = !is_ds
            && p.resolve_mode != 0
            && p.resolve_mode != sys::VK_RESOLVE_MODE_AVERAGE_BIT as u32;
        let n_samples = src.samples.clamp(1, 4) as usize;
        let src_bpp = src.bpp as usize;
        let dst_bpp = dst.bpp as usize;
        let src_sample_stride = src.sample_stride as usize;
        if copy_w == 0 || copy_h == 0 || copy_d == 0 || src_bpp == 0 || dst_bpp == 0 {
            return;
        }
        // Compute checked relative byte end within one 2D slice for both src (including all
        // MSAA sample planes) and dst so no resolve path can read/write past `bound_size`.
        let src_rect_end = (sy.checked_add(copy_h - 1))
            .and_then(|y| y.checked_mul(s_stride))
            .and_then(|ro| {
                sx.checked_add(copy_w)
                    .and_then(|x| x.checked_mul(src_bpp))
                    .and_then(|co| ro.checked_add(co))
            })
            .and_then(|s0_end| {
                if n_samples > 1 {
                    (n_samples - 1)
                        .checked_mul(src_sample_stride)
                        .and_then(|sp| sp.checked_add(s0_end))
                } else {
                    Some(s0_end)
                }
            });
        let dst_rect_end = (dy.checked_add(copy_h - 1))
            .and_then(|y| y.checked_mul(d_stride))
            .and_then(|ro| {
                dx.checked_add(copy_w)
                    .and_then(|x| x.checked_mul(dst_bpp))
                    .and_then(|co| ro.checked_add(co))
            });
        let (Some(src_rect_end), Some(dst_rect_end)) = (src_rect_end, dst_rect_end) else {
            return;
        };
        for l in 0..layers {
            let s_base = src.subresource_offset(src_mip, p.src_base_layer + l) as usize;
            let d_base = dst.subresource_offset(dst_mip, p.dst_base_layer + l) as usize;
            for z in 0..copy_d {
                let Some(s_slice) = sz
                    .checked_add(z)
                    .and_then(|zs| zs.checked_mul(s_slice_stride))
                    .and_then(|zo| s_base.checked_add(zo))
                else {
                    continue;
                };
                let Some(d_slice) = dz
                    .checked_add(z)
                    .and_then(|zs| zs.checked_mul(d_slice_stride))
                    .and_then(|zo| d_base.checked_add(zo))
                else {
                    continue;
                };
                if s_slice
                    .checked_add(src_rect_end)
                    .is_none_or(|end| end as u64 > src.bound_size)
                    || d_slice
                        .checked_add(dst_rect_end)
                        .is_none_or(|end| end as u64 > dst.bound_size)
                {
                    continue;
                }
                if is_ds {
                    let has_d = (p.aspect_mask == 0
                        || (p.aspect_mask & sys::VK_IMAGE_ASPECT_DEPTH_BIT) != 0)
                        && format_has_depth(src.format)
                        && format_has_depth(dst.format);
                    let has_s = (p.aspect_mask == 0
                        || (p.aspect_mask & sys::VK_IMAGE_ASPECT_STENCIL_BIT) != 0)
                        && format_has_stencil(src.format)
                        && format_has_stencil(dst.format);
                    let d_mode = if has_d {
                        if p.resolve_mode != 0 {
                            p.resolve_mode as sys::VkResolveModeFlagBits
                        } else {
                            sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT
                        }
                    } else {
                        sys::VK_RESOLVE_MODE_NONE
                    };
                    let s_mode = if has_s {
                        if p.stencil_resolve_mode != 0 {
                            p.stencil_resolve_mode as sys::VkResolveModeFlagBits
                        } else {
                            sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT
                        }
                    } else {
                        sys::VK_RESOLVE_MODE_NONE
                    };
                    let do_d = d_mode != sys::VK_RESOLVE_MODE_NONE;
                    let do_s = s_mode != sys::VK_RESOLVE_MODE_NONE;
                    if !do_d && !do_s {
                        continue;
                    }
                    let src_att = ActiveAttachment {
                        ptr: unsafe { src.bound_ptr.add(s_slice) },
                        width: sw as u32,
                        height: sh as u32,
                        row_stride: s_stride as u32,
                        bpp: src.bpp,
                        format: src.format,
                        samples: src.samples,
                        sample_stride: src.sample_stride,
                        ..ActiveAttachment::default()
                    };
                    let dst_att = ActiveAttachment {
                        ptr: unsafe { dst.bound_ptr.add(d_slice) },
                        width: dw as u32,
                        height: dh as u32,
                        row_stride: d_stride as u32,
                        bpp: dst.bpp,
                        format: dst.format,
                        samples: 1,
                        sample_stride: 0,
                        ..ActiveAttachment::default()
                    };
                    unsafe {
                        for ry in 0..copy_h {
                            let sy_u = (sy + ry) as u32;
                            let dy_u = (dy + ry) as u32;
                            for rx in 0..copy_w {
                                let sx_u = (sx + rx) as u32;
                                let dx_u = (dx + rx) as u32;
                                let (d0, s0) = read_depth_stencil_sample(&src_att, sx_u, sy_u, 0);
                                let mut out_d = d0;
                                let mut out_s = s0;
                                if n_samples > 1 {
                                    if do_d && d_mode != sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT {
                                        let mut sum = d0;
                                        let d0_q = if d0.is_nan() { f32::NAN } else { d0 };
                                        let mut mn = d0_q;
                                        let mut mx = d0_q;
                                        for s in 1..n_samples {
                                            let (ds, _) =
                                                read_depth_stencil_sample(&src_att, sx_u, sy_u, s);
                                            sum += ds;
                                            let ds_q = if ds.is_nan() { f32::NAN } else { ds };
                                            mn = mn.min(ds_q);
                                            mx = mx.max(ds_q);
                                        }
                                        out_d = match d_mode {
                                            sys::VK_RESOLVE_MODE_AVERAGE_BIT => {
                                                sum / (n_samples as f32)
                                            }
                                            sys::VK_RESOLVE_MODE_MIN_BIT => mn,
                                            sys::VK_RESOLVE_MODE_MAX_BIT => mx,
                                            _ => d0,
                                        };
                                    }
                                    if do_s && s_mode != sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT {
                                        let mut mn = s0;
                                        let mut mx = s0;
                                        for s in 1..n_samples {
                                            let (_, ss) =
                                                read_depth_stencil_sample(&src_att, sx_u, sy_u, s);
                                            mn = mn.min(ss);
                                            mx = mx.max(ss);
                                        }
                                        out_s = match s_mode {
                                            sys::VK_RESOLVE_MODE_MIN_BIT => mn,
                                            sys::VK_RESOLVE_MODE_MAX_BIT => mx,
                                            _ => s0,
                                        };
                                    }
                                }
                                write_depth_stencil_sample(
                                    &dst_att, dx_u, dy_u, 0, do_d, out_d, do_s, out_s,
                                );
                            }
                        }
                    }
                    continue;
                }
                if custom_color_mode {
                    let s_ptr = unsafe { src.bound_ptr.add(s_slice) };
                    let d_ptr = unsafe { dst.bound_ptr.add(d_slice) };
                    let mode = p.resolve_mode as sys::VkResolveModeFlagBits;
                    let s_ss = src.sample_stride as usize;
                    unsafe {
                        for ry in 0..copy_h {
                            for rx in 0..copy_w {
                                let soff = (sy + ry) * s_stride + (sx + rx) * (src.bpp as usize);
                                let doff = (dy + ry) * d_stride + (dx + rx) * (dst.bpp as usize);
                                let mut acc = read_color_pixel_fast(s_ptr.add(soff), src.format);
                                if n_samples > 1 && mode != sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT {
                                    for s in 1..n_samples {
                                        let c = read_color_pixel_fast(
                                            s_ptr.add(s * s_ss + soff),
                                            src.format,
                                        );
                                        acc = combine_resolve_min_max(src.format, mode, acc, c);
                                    }
                                }
                                write_color_pixel_fast(d_ptr.add(doff), dst.format, acc);
                            }
                        }
                    }
                    continue;
                }
                self.dispatch_parallel_transfer(
                    TransferTask::ResolveImageRegion {
                        src_ptr: unsafe { src.bound_ptr.add(s_slice) },
                        src_stride: s_stride,
                        src_sample_stride: src.sample_stride as usize,
                        src_samples: src.samples,
                        src_format: src.format,
                        src_bpp: src.bpp as usize,
                        src_x0: sx,
                        src_y0: sy,
                        dst_ptr: unsafe { dst.bound_ptr.add(d_slice) },
                        dst_stride: d_stride,
                        dst_format: dst.format,
                        dst_bpp: dst.bpp as usize,
                        dst_x0: dx,
                        dst_y0: dy,
                        width: copy_w,
                        height: copy_h,
                    },
                    band_rect,
                );
            }
        }
    }

    pub(super) fn resolve_image_view(&self, view_h: GenHandle) -> ActiveAttachment {
        if !view_h.matches_kind(HandleKind::ImageView) {
            return ActiveAttachment::default();
        }
        let view_opt = {
            let views = self.shared.pools.image_views.lock().unpoisoned();
            views.get(view_h.slot(), view_h.generation()).copied()
        };
        let Some(view) = view_opt else {
            return ActiveAttachment::default();
        };
        let img_opt = {
            let imgs = self.shared.pools.images.lock().unpoisoned();
            imgs.get(view.image.slot(), view.image.generation())
                .copied()
        };
        let Some(img) = img_opt else {
            return ActiveAttachment::default();
        };
        let mip = view.base_mip.min(img.mip_levels.saturating_sub(1));
        let fmt = if view.format != sys::VK_FORMAT_UNDEFINED {
            view.format
        } else {
            img.format
        };
        if img.plane_count > 1 {
            if let Some(p) = ImageState::plane_index_from_aspect(view.aspect_mask) {
                let p = p.min((img.plane_count - 1) as usize);
                let (pw, ph) = img.plane_dims(p);
                let layer = view.base_layer.min(img.array_layers.saturating_sub(1));
                let rem = img.array_layers.saturating_sub(layer).max(1);
                let layer_count = if view.layer_count == u32::MAX || view.layer_count == 0 {
                    rem
                } else {
                    view.layer_count.min(rem)
                };
                let layer_off = (layer as u64).saturating_mul(img.plane_layer_strides[p]);
                let plane_bpp = img.plane_bpps[p].max(1) as u64;
                let plane_span = (ph as u64)
                    .saturating_sub(1)
                    .saturating_mul(img.plane_strides[p] as u64)
                    .saturating_add((pw as u64).saturating_mul(plane_bpp));
                let span_ok = layer_off
                    .checked_add(plane_span)
                    .is_some_and(|end| end <= img.plane_sizes[p]);
                let ptr = if img.plane_ptrs[p].is_null() || !span_ok {
                    core::ptr::null_mut()
                } else {
                    unsafe { img.plane_ptrs[p].add(layer_off as usize) }
                };
                return ActiveAttachment {
                    ptr,
                    width: pw,
                    height: ph,
                    row_stride: img.plane_strides[p],
                    bpp: img.plane_bpps[p].max(1) as u32,
                    format: fmt,
                    layer_stride: img.plane_layer_strides[p],
                    layer_count,
                    samples: 1,
                    sample_stride: 0,
                };
            }
        }
        let (mw, mh) = if img.is_block_texel_view(fmt) {
            (
                ImageState::mip_dim(img.width, mip).div_ceil(img.block_w.max(1) as u32),
                ImageState::mip_dim(img.height, mip).div_ceil(img.block_h.max(1) as u32),
            )
        } else {
            (
                ImageState::mip_dim(img.width, mip),
                ImageState::mip_dim(img.height, mip),
            )
        };
        let row_stride = img.mip_stride(mip);
        let (sub_off, layer_stride, layer_count) =
            if img.depth > 1 || view.view_type == sys::VK_IMAGE_VIEW_TYPE_3D {
                let md = ImageState::mip_dim(img.depth, mip);
                let base_z = view.base_layer.min(md.saturating_sub(1));
                let slice_stride = (row_stride as u64).saturating_mul(mh as u64);
                let off = img
                    .subresource_offset(mip, 0)
                    .saturating_add((base_z as u64).saturating_mul(slice_stride));
                let rem_z = md.saturating_sub(base_z).max(1);
                let cnt = if view.view_type == sys::VK_IMAGE_VIEW_TYPE_3D
                    || view.layer_count == u32::MAX
                    || view.layer_count == 0
                {
                    rem_z
                } else {
                    view.layer_count.min(rem_z)
                };
                (off, slice_stride, cnt)
            } else {
                let layer = view.base_layer.min(img.array_layers.saturating_sub(1));
                let off = img.subresource_offset(mip, layer);
                let rem = img.array_layers.saturating_sub(layer).max(1);
                let cnt = if view.layer_count == u32::MAX || view.layer_count == 0 {
                    rem
                } else {
                    view.layer_count.min(rem)
                };
                (off, img.layer_stride, cnt)
            };
        let att_row_bytes = (mw as u64).checked_mul(img.bpp as u64);
        let att_span = if mh > 0 && mw > 0 {
            att_row_bytes.and_then(|rb| {
                ((mh as u64) - 1)
                    .checked_mul(row_stride as u64)
                    .and_then(|v| v.checked_add(rb))
            })
        } else {
            Some(0)
        };
        let extra_layers_span = (layer_count.saturating_sub(1) as u64).checked_mul(layer_stride);
        let extra_samples_span = if img.samples > 1 {
            (img.samples.saturating_sub(1) as u64).checked_mul(img.sample_stride)
        } else {
            Some(0)
        };
        let total_end = att_span
            .and_then(|s| extra_layers_span.and_then(|l| s.checked_add(l)))
            .and_then(|s| extra_samples_span.and_then(|ms| s.checked_add(ms)))
            .and_then(|s| sub_off.checked_add(s));
        let ptr = if img.bound_ptr.is_null()
            || att_row_bytes.is_none_or(|rb| rb > (row_stride as u64))
            || total_end.is_none_or(|end| end > img.bound_size)
        {
            core::ptr::null_mut()
        } else {
            unsafe { img.bound_ptr.add(sub_off as usize) }
        };
        ActiveAttachment {
            ptr,
            width: mw,
            height: mh,
            row_stride,
            bpp: img.bpp,
            format: fmt,
            layer_stride,
            layer_count,
            samples: img.samples,
            sample_stride: img.sample_stride,
        }
    }

    pub(super) fn resolve_view_image(&self, view_h: GenHandle) -> Option<ImageState> {
        if view_h == GenHandle::NULL {
            return None;
        }
        let view = {
            let views = self.shared.pools.image_views.lock().unpoisoned();
            views.get(view_h.slot(), view_h.generation()).copied()
        }?;
        let imgs = self.shared.pools.images.lock().unpoisoned();
        imgs.get(view.image.slot(), view.image.generation())
            .copied()
    }

    pub(super) fn is_multiplane_or_external_view(&self, view_h: GenHandle) -> bool {
        self.resolve_view_image(view_h)
            .is_some_and(|img| img.external_format != 0 || img.plane_count > 1)
    }

    pub(super) fn sync_active_attachment_dmabufs(&self, end: bool) {
        #[cfg(target_os = "android")]
        {
            let sync_img = |im: ImageState| {
                let mem_handles = im.unique_bound_mems();
                let mut fds = [None; 5];
                {
                    let mems = self.shared.pools.memories.lock().unpoisoned();
                    for (slot, mh) in mem_handles.into_iter().enumerate() {
                        if let Some(mh) = mh {
                            fds[slot] = mems.get(mh.slot(), mh.generation()).and_then(|m| m.fd);
                        }
                    }
                }
                for fd in fds.into_iter().flatten() {
                    unsafe { crate::android::dmabuf_sync_fd(fd, end) };
                }
            };
            for loc in 0..self.state.active_color_count {
                if let Some(im) = self.resolve_view_image(self.state.active_color_views[loc]) {
                    sync_img(im);
                }
                if let Some(im) =
                    self.resolve_view_image(self.state.active_color_resolve_views[loc])
                {
                    sync_img(im);
                }
            }
        }
        #[cfg(not(target_os = "android"))]
        let _ = end;
    }

    pub(super) fn bind_subpass_attachments(
        &mut self,
        rp: &RenderPassState,
        fb: &FramebufferState,
        sp_idx: usize,
    ) {
        self.state.active_colors = [ActiveAttachment::default(); MAX_COLOR_ATTACHMENTS];
        self.state.active_color_views = [GenHandle::NULL; MAX_COLOR_ATTACHMENTS];
        self.state.active_color_resolves = [ActiveAttachment::default(); MAX_COLOR_ATTACHMENTS];
        self.state.active_color_resolve_views = [GenHandle::NULL; MAX_COLOR_ATTACHMENTS];
        self.state.active_color_resolve_modes = [sys::VK_RESOLVE_MODE_NONE; MAX_COLOR_ATTACHMENTS];
        self.state.active_color_cache_plans = [ColorCachePlan::UNCACHED; MAX_COLOR_ATTACHMENTS];
        self.state.active_depth_cache_disabled = false;
        self.state.active_has_uncached_rt = false;
        self.state.active_color_count = 0;
        self.state.active_depth = ActiveAttachment::default();
        self.state.active_depth_enabled = false;
        self.state.active_stencil_enabled = false;
        self.state.active_depth_resolve = ActiveAttachment::default();
        self.state.active_stencil_resolve = ActiveAttachment::default();
        self.state.active_depth_resolve_mode = sys::VK_RESOLVE_MODE_NONE;
        self.state.active_stencil_resolve_mode = sys::VK_RESOLVE_MODE_NONE;
        if sp_idx >= rp.subpass_count {
            return;
        }
        let sp = &rp.subpasses[sp_idx];
        self.state.active_view_mask = sp.view_mask;
        self.state.active_color_count = sp.color_count.min(MAX_COLOR_ATTACHMENTS);
        let mut transient_mask = 0u8;
        let mut clear_mask = 0u8;
        for loc in 0..self.state.active_color_count {
            let att_idx = sp.color_attachment_indices[loc] as usize;
            if att_idx < fb.attachment_count {
                let cview = fb.attachments[att_idx];
                self.state.active_colors[loc] = self.resolve_image_view(cview);
                self.state.active_color_views[loc] = cview;
                if self
                    .resolve_view_image(cview)
                    .is_some_and(|im| im.is_uncached_external)
                {
                    self.state.active_has_uncached_rt = true;
                }
                if att_idx < rp.attachment_count {
                    if rp.attachment_store_ops[att_idx] == sys::VK_ATTACHMENT_STORE_OP_DONT_CARE {
                        transient_mask |= 1u8 << loc;
                    }
                    if rp.attachment_load_ops[att_idx] == sys::VK_ATTACHMENT_LOAD_OP_CLEAR {
                        clear_mask |= 1u8 << loc;
                    }
                }
            }
            let res_idx = sp.resolve_attachment_indices[loc] as usize;
            if res_idx < fb.attachment_count {
                let res_view = fb.attachments[res_idx];
                self.state.active_color_resolves[loc] = self.resolve_image_view(res_view);
                self.state.active_color_resolve_views[loc] = res_view;
                let res_img = self.resolve_view_image(res_view);
                if res_img.is_some_and(|im| im.is_uncached_external) {
                    self.state.active_has_uncached_rt = true;
                }
                let is_ext_res = res_img.is_some_and(|im| im.external_format != 0);
                self.state.active_color_resolve_modes[loc] = if is_ext_res {
                    sys::VK_RESOLVE_MODE_EXTERNAL_FORMAT_DOWNSAMPLE_ANDROID
                } else {
                    sys::VK_RESOLVE_MODE_AVERAGE_BIT
                };
                transient_mask |= 1u8 << loc;
            }
        }
        if let Some(ds_idx_u32) = sp.depth_attachment_index {
            let ds_idx = ds_idx_u32 as usize;
            if ds_idx < fb.attachment_count {
                let dv = fb.attachments[ds_idx];
                self.state.active_depth = self.resolve_image_view(dv);
                self.state.active_depth_enabled = !self.state.active_depth.ptr.is_null();
                self.state.active_stencil_enabled = !self.state.active_depth.ptr.is_null();
                if self
                    .resolve_view_image(dv)
                    .is_some_and(|im| im.is_uncached_external)
                {
                    self.state.active_has_uncached_rt = true;
                }
            }
        }
        if let Some(dr_idx_u32) = sp.depth_resolve_attachment_index {
            let dr_idx = dr_idx_u32 as usize;
            if dr_idx < fb.attachment_count {
                let drv = fb.attachments[dr_idx];
                self.state.active_depth_resolve = self.resolve_image_view(drv);
                self.state.active_stencil_resolve = self.state.active_depth_resolve;
                if self
                    .resolve_view_image(drv)
                    .is_some_and(|im| im.is_uncached_external)
                {
                    self.state.active_has_uncached_rt = true;
                }
                self.state.active_depth_resolve_mode = sp.depth_resolve_mode;
                self.state.active_stencil_resolve_mode = sp.stencil_resolve_mode;
            }
        }
        let (plans, depth_aliased) = plan_subpass_color_cache(
            &self.state.active_colors,
            self.state.active_color_count,
            &self.state.active_depth,
            transient_mask,
            clear_mask,
        );
        self.state.active_color_cache_plans = plans;
        self.state.active_depth_cache_disabled = depth_aliased;
        let cur_ep = self.shared.graphics_arena.current_track_epoch();
        self.state.active_subpass_inputs_use_dirty_mask = self.state.active_fb_layers == 1
            && self.state.active_view_mask == 0
            && sp.input_count > 0
            && (0..sp.input_count).all(|ii| {
                let ia = sp.input_attachment_indices[ii] as usize;
                if ia >= fb.attachment_count {
                    return false;
                }
                let ia_att = self.resolve_image_view(fb.attachments[ia]);
                self.shared
                    .graphics_arena
                    .subpass_dirty
                    .matches_tracked_input(&ia_att, self.state.render_area, cur_ep)
            });
        self.sync_active_attachment_dmabufs(false);
    }

    /// Dispatch a band-decomposed `TransferTask` across all worker threads (+ CP participation)
    /// when the area is large enough to amortize wakeup overhead; tiny targets execute inline.
    pub(super) fn dispatch_parallel_transfer(&self, task: TransferTask, area: PixelRect) {
        let worker_threads = self.shared.scheduler.config.worker_threads;
        let w = (area.max_x - area.min_x).max(0) as u64;
        let h = (area.max_y - area.min_y).max(0);
        let too_small = match task {
            TransferTask::ClearColor { att, .. }
            | TransferTask::ClearColorDirtyTiles { att, .. }
            | TransferTask::ClearStencilDirtyTiles { att, .. }
            | TransferTask::ClearDepthStencil { att, .. } => {
                let bytes = w
                    .saturating_mul(h as u64)
                    .saturating_mul(att.bpp.max(1) as u64)
                    .saturating_mul(att.samples.max(1) as u64);
                bytes < 256 * 1024
            }
            TransferTask::ResolveImageRegion {
                src_format,
                dst_format,
                ..
            } => {
                let px = w.saturating_mul(h as u64);
                if crate::rop::is_byte_unorm_resolve_format(src_format) && src_format == dst_format
                {
                    px < 131_072
                } else {
                    px < 32_768
                }
            }
            _ => w.saturating_mul(h as u64) < 16_384,
        };
        if worker_threads <= 1 || h <= 16 || too_small {
            match task {
                TransferTask::None => {}
                TransferTask::ResolveColor {
                    src,
                    dst,
                    area,
                    use_fc,
                    use_pt,
                } => unsafe {
                    resolve_color_attachment_msaa4(
                        &src,
                        &dst,
                        area,
                        if use_fc {
                            Some(&self.shared.graphics_arena.fast_clear.color)
                        } else {
                            None
                        },
                        if use_pt {
                            Some(&self.shared.graphics_arena.color_packed)
                        } else {
                            None
                        },
                    );
                },
                TransferTask::ResolveImageRegion {
                    src_ptr,
                    src_stride,
                    src_sample_stride,
                    src_samples,
                    src_format,
                    src_bpp,
                    src_x0,
                    src_y0,
                    dst_ptr,
                    dst_stride,
                    dst_format,
                    dst_bpp,
                    dst_x0,
                    dst_y0,
                    width,
                    height,
                } => unsafe {
                    resolve_image_region_msaa4(
                        src_ptr,
                        src_stride,
                        src_sample_stride,
                        src_samples,
                        src_format,
                        src_bpp,
                        src_x0,
                        src_y0,
                        dst_ptr,
                        dst_stride,
                        dst_format,
                        dst_bpp,
                        dst_x0,
                        dst_y0,
                        width,
                        height,
                    );
                },
                TransferTask::ResolveDepthStencil {
                    src,
                    dst,
                    area,
                    depth_mode,
                    stencil_mode,
                    use_fc,
                } => unsafe {
                    resolve_depth_stencil_attachment_msaa4(
                        &src,
                        &dst,
                        area,
                        depth_mode,
                        stencil_mode,
                        if use_fc {
                            Some(&self.shared.graphics_arena.fast_clear.depth)
                        } else {
                            None
                        },
                    );
                },
                TransferTask::ClearColor { att, area, rgba } => {
                    clear_color_attachment(&att, area, rgba);
                }
                TransferTask::ClearColorDirtyTiles { att, area, rgba } => unsafe {
                    self.shared
                        .graphics_arena
                        .subpass_dirty
                        .clear_dirty_tiles_in_band(&att, area, rgba);
                },
                TransferTask::ClearStencilDirtyTiles { att, area, stencil } => unsafe {
                    self.shared
                        .graphics_arena
                        .stencil_dirty
                        .clear_dirty_tiles_in_band(&att, area, stencil);
                },
                TransferTask::ResolveFastClear { is_depth, area } => unsafe {
                    if is_depth {
                        self.shared
                            .graphics_arena
                            .fast_clear
                            .depth
                            .resolve_band(area);
                    } else {
                        self.shared
                            .graphics_arena
                            .fast_clear
                            .color
                            .resolve_band(area);
                    }
                },
                TransferTask::ClearDepthStencil {
                    att,
                    area,
                    clear_depth,
                    depth,
                    clear_stencil,
                    stencil,
                } => {
                    clear_depth_stencil_attachment(
                        &att,
                        area,
                        clear_depth,
                        depth,
                        clear_stencil,
                        stencil,
                    );
                }
                TransferTask::FlushScreenTileCaches { opts } => unsafe {
                    self.shared
                        .graphics_arena
                        .screen_cache
                        .flush_all_inline(opts);
                },
            }
            return;
        }

        // Align band height to multiples of 8px so every 8×8 tile stays wholly inside one band.
        let target_bands = ((worker_threads * 2).clamp(4, 64)) as i32;
        let band_rows = (((h + target_bands - 1) / target_bands + 7) & !7).max(16);
        let num_bands = ((h + band_rows - 1) / band_rows) as u32;
        let tb = &self.shared.graphics_arena.transfer_batch;
        let gen = tb.next_gen_counter.fetch_add(1, Ordering::Relaxed).max(1);
        unsafe {
            *tb.task.get() = task;
            *tb.band_rows.get() = band_rows;
            *tb.num_bands.get() = num_bands;
        }
        tb.next_band.store(0, Ordering::Release);
        tb.remaining_bands.store(num_bands, Ordering::Release);
        tb.active_gen.store(gen, Ordering::Release);

        let helper_jobs = num_bands.saturating_sub(1).min(worker_threads as u32);
        let existing = self.shared.scheduler.transfer.approx_len();
        let to_enqueue = (helper_jobs as usize).saturating_sub(existing);
        for _ in 0..to_enqueue {
            let _ = self.shared.scheduler.enqueue(StageJob {
                stage: PipelineStage::Transfer,
                epoch: self.state.epoch,
                payload_index: gen,
                count: 1,
            });
        }
        if helper_jobs > 0 {
            self.shared.scheduler.wake_all();
        }

        self.shared.graphics_arena.run_transfer_bands_inner();
        let mut spin = 0u32;
        while tb.remaining_bands.load(Ordering::Acquire) > 0 {
            spin = spin.wrapping_add(1);
            if spin < 256 {
                core::hint::spin_loop();
            } else {
                thread::yield_now();
            }
        }
        tb.active_gen.store(0, Ordering::SeqCst);
        let mut hspin = 0u32;
        while tb.active_helpers.load(Ordering::SeqCst) > 0 {
            hspin = hspin.wrapping_add(1);
            if hspin < 256 {
                core::hint::spin_loop();
            } else {
                thread::yield_now();
            }
        }
    }

    /// Flush all resident persistent screen-tile RT caches in parallel across workers (or inline
    /// when `<= 4` super-tiles are resident). Caller MUST have already drained all raster workers.
    pub(super) fn flush_screen_tile_caches(&self, opts: ScreenCacheFlushOpts) {
        let ga = &self.shared.graphics_arena;
        if !ga.screen_cache.has_dirty() {
            return;
        }
        let prof_t0 = if crate::stats::profile_enabled() {
            Some(Instant::now())
        } else {
            None
        };
        let tb = &ga.transfer_batch;
        let count = unsafe {
            ga.screen_cache
                .collect_dirty_supertiles(tb.flush_st_indices.as_ptr() as *mut u16)
        };
        if count == 0 {
            return;
        }
        let worker_threads = self.shared.scheduler.config.worker_threads;
        if worker_threads <= 1 || count <= 4 {
            for i in 0..count {
                let st_idx = unsafe { *tb.flush_st_indices[i].get() } as usize;
                unsafe {
                    ga.screen_cache.flush_slot(st_idx, opts);
                }
            }
            if let Some(t0) = prof_t0 {
                crate::stats::PROF
                    .cp_flush_cache_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                crate::stats::PROF
                    .cp_flush_cache_calls
                    .fetch_add(1, Ordering::Relaxed);
            }
            return;
        }
        let target_chunks = (worker_threads * 2).clamp(4, 128);
        let chunk_size = count.div_ceil(target_chunks).clamp(1, 8) as u32;
        let num_bands = (count as u32).div_ceil(chunk_size);
        let gen = tb.next_gen_counter.fetch_add(1, Ordering::Relaxed).max(1);
        unsafe {
            *tb.task.get() = TransferTask::FlushScreenTileCaches { opts };
            *tb.flush_count.get() = count as u32;
            *tb.flush_chunk_size.get() = chunk_size;
            *tb.num_bands.get() = num_bands;
        }
        tb.next_band.store(0, Ordering::Release);
        tb.remaining_bands.store(num_bands, Ordering::Release);
        tb.active_gen.store(gen, Ordering::Release);

        let helper_jobs = num_bands.saturating_sub(1).min(worker_threads as u32);
        let existing = self.shared.scheduler.transfer.approx_len();
        let to_enqueue = (helper_jobs as usize).saturating_sub(existing);
        for _ in 0..to_enqueue {
            let _ = self.shared.scheduler.enqueue(StageJob {
                stage: PipelineStage::Transfer,
                epoch: self.state.epoch,
                payload_index: gen,
                count: 1,
            });
        }
        if helper_jobs > 0 {
            self.shared.scheduler.wake_all();
        }

        ga.run_transfer_bands_inner();
        let mut spin = 0u32;
        while tb.remaining_bands.load(Ordering::Acquire) > 0 {
            spin = spin.wrapping_add(1);
            if spin < 256 {
                core::hint::spin_loop();
            } else {
                thread::yield_now();
            }
        }
        tb.active_gen.store(0, Ordering::SeqCst);
        let mut hspin = 0u32;
        while tb.active_helpers.load(Ordering::SeqCst) > 0 {
            hspin = hspin.wrapping_add(1);
            if hspin < 256 {
                core::hint::spin_loop();
            } else {
                thread::yield_now();
            }
        }
        if let Some(t0) = prof_t0 {
            crate::stats::PROF
                .cp_flush_cache_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            crate::stats::PROF
                .cp_flush_cache_calls
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    /// True when the active pass qualifies for bit-exact direct-from-cache 4× MSAA resolve of
    /// color0 straight into its 1× resolve target (zero reads/writes to the 4× MSAA DRAM buffer).
    pub(super) fn compute_direct_resolve_c0_ok(&self) -> bool {
        if !self.state.active_color0_discard_on_end
            || self.state.active_view_mask != 0
            || self.state.active_fb_layers != 1
            || self.state.active_color_count == 0
        {
            return false;
        }
        let c0 = &self.state.active_colors[0];
        let r0 = &self.state.active_color_resolves[0];
        if c0.ptr.is_null()
            || r0.ptr.is_null()
            || c0.samples != 4
            || r0.samples > 1
            || c0.format != r0.format
            || !is_cached_color_32_format(c0.format)
        {
            return false;
        }
        let mode = self.state.active_color_resolve_modes[0];
        if mode == sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT
            || mode == sys::VK_RESOLVE_MODE_MIN_BIT
            || mode == sys::VK_RESOLVE_MODE_MAX_BIT
            || mode == sys::VK_RESOLVE_MODE_EXTERNAL_FORMAT_DOWNSAMPLE_ANDROID
        {
            return false;
        }
        if self
            .resolve_view_image(self.state.active_color_resolve_views[0])
            .is_some_and(|im| im.external_format != 0)
        {
            return false;
        }
        let plan = self.state.active_color_cache_plans[0];
        plan.is_cached() && plan.is_msaa && self.shared.graphics_arena.fast_clear.color.is_active()
    }

    /// Returns a bitmask of color attachment locations `loc` in `subpass_idx` whose MSAA color
    /// resolve is guaranteed to be completely overwritten by a subsequent subpass resolving the
    /// same `(src, dst)` attachment pair before `dst` is ever read or written by any intermediate
    /// subpass (e.g. vkQuake's `SUBPASS_OIT_RESOLVE -> SUBPASS_FTE_PARTICLES`).
    pub(super) fn redundant_color_resolve_mask(rp: &RenderPassState, subpass_idx: usize) -> u8 {
        if subpass_idx + 1 >= rp.subpass_count {
            return 0;
        }
        let sp = &rp.subpasses[subpass_idx];
        let mut mask = 0u8;
        for loc in 0..sp.color_count.min(MAX_COLOR_ATTACHMENTS) {
            let src_att = sp.color_attachment_indices[loc];
            let dst_att = sp.resolve_attachment_indices[loc];
            if src_att == sys::VK_ATTACHMENT_UNUSED as u32
                || dst_att == sys::VK_ATTACHMENT_UNUSED as u32
            {
                continue;
            }
            let mut overwritten = false;
            for k in (subpass_idx + 1)..rp.subpass_count {
                let nsp = &rp.subpasses[k];
                // Bail if `dst_att` is read/written as color, input, or depth/stencil in subpass k.
                let mut dst_used = false;
                for c in 0..nsp.color_count.min(MAX_COLOR_ATTACHMENTS) {
                    if nsp.color_attachment_indices[c] == dst_att {
                        dst_used = true;
                        break;
                    }
                }
                if !dst_used {
                    for i in 0..nsp.input_count.min(MAX_COLOR_ATTACHMENTS) {
                        if nsp.input_attachment_indices[i] == dst_att {
                            dst_used = true;
                            break;
                        }
                    }
                }
                if !dst_used
                    && (nsp.depth_attachment_index == Some(dst_att)
                        || nsp.depth_resolve_attachment_index == Some(dst_att))
                {
                    dst_used = true;
                }
                if dst_used {
                    break;
                }
                if nsp.view_mask == sp.view_mask {
                    for c in 0..nsp.color_count.min(MAX_COLOR_ATTACHMENTS) {
                        if nsp.color_attachment_indices[c] == src_att
                            && nsp.resolve_attachment_indices[c] == dst_att
                        {
                            overwritten = true;
                            break;
                        }
                    }
                    if overwritten {
                        break;
                    }
                }
            }
            if overwritten {
                mask |= 1u8 << (loc as u8);
            }
        }
        mask
    }

    /// Resolve active subpass / dynamic-rendering MSAA color & depth/stencil resolve targets
    /// in parallel across all worker threads via `PipelineStage::Transfer`.
    /// Caller MUST have already drained all workers (`wait_all_work_idle`) and MUST call this
    /// BEFORE discarding or resolving `fast_clear`.
    pub(super) fn resolve_active_subpass(&self, skip_color_mask: u8) {
        let fb_layers = self.state.active_fb_layers.max(1);
        let vm = self.state.active_view_mask;
        for loc in 0..self.state.active_color_count {
            if (skip_color_mask & (1u8 << (loc as u8))) != 0 {
                continue;
            }
            let src = &self.state.active_colors[loc];
            let dst = &self.state.active_color_resolves[loc];
            if src.ptr.is_null() || dst.ptr.is_null() {
                continue;
            }
            let res_img = self.resolve_view_image(self.state.active_color_resolve_views[loc]);
            let res_mode = self.state.active_color_resolve_modes[loc];
            let ext_downsample = res_mode
                == sys::VK_RESOLVE_MODE_EXTERNAL_FORMAT_DOWNSAMPLE_ANDROID
                || res_img.is_some_and(|im| im.external_format != 0);
            let sample_zero_only = res_mode == sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
            let min_max_mode = res_mode == sys::VK_RESOLVE_MODE_MIN_BIT
                || res_mode == sys::VK_RESOLVE_MODE_MAX_BIT;
            if ext_downsample {
                // Materialize any deferred fast-clear on color0 so clear-only passes have valid pixels in src.ptr.
                if loc == 0 && self.shared.graphics_arena.fast_clear.color.is_active() {
                    unsafe {
                        self.shared.graphics_arena.fast_clear.resolve_all();
                    }
                }
                let w = src.width.min(dst.width);
                let h = src.height.min(dst.height);
                let bounds = self.state.render_area.intersect(PixelRect {
                    min_x: 0,
                    min_y: 0,
                    max_x: w as i32,
                    max_y: h as i32,
                });
                if !bounds.is_empty() && src.bpp == 4 {
                    let dst_is_p010 = dst.format
                        == sys::VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16
                        || res_img.is_some_and(|im| {
                            im.external_format as u32
                                == crate::android::AHARDWAREBUFFER_FORMAT_YCBCR_P010
                        });
                    let comp_bytes: usize = if dst_is_p010 { 2 } else { 1 };
                    let cw = (w as usize).div_ceil(2);
                    let resolve_planes = res_img.and_then(|im| {
                        if im.plane_count >= 3
                            && !im.plane_ptrs[0].is_null()
                            && !im.plane_ptrs[1].is_null()
                            && !im.plane_ptrs[2].is_null()
                        {
                            Some((
                                im.plane_ptrs,
                                [
                                    im.plane_sizes[0] as usize,
                                    im.plane_sizes[1] as usize,
                                    im.plane_sizes[2] as usize,
                                ],
                                [
                                    im.plane_strides[0] as usize,
                                    im.plane_strides[1] as usize,
                                    im.plane_strides[2] as usize,
                                ],
                                [
                                    im.plane_pixel_strides[0].max(comp_bytes as u32) as usize,
                                    im.plane_pixel_strides[1].max(comp_bytes as u32) as usize,
                                    im.plane_pixel_strides[2].max(comp_bytes as u32) as usize,
                                ],
                            ))
                        } else if im.plane_count == 2
                            && !im.plane_ptrs[0].is_null()
                            && !im.plane_ptrs[1].is_null()
                            && (im.plane_sizes[1] as usize) >= comp_bytes * 2
                            && cw
                                .checked_mul(comp_bytes * 2)
                                .is_some_and(|min_uv| (im.plane_strides[1] as usize) >= min_uv)
                        {
                            Some((
                                [im.plane_ptrs[0], im.plane_ptrs[1], unsafe {
                                    im.plane_ptrs[1].add(comp_bytes)
                                }],
                                [
                                    im.plane_sizes[0] as usize,
                                    im.plane_sizes[1] as usize,
                                    (im.plane_sizes[1] as usize).saturating_sub(comp_bytes),
                                ],
                                [
                                    im.plane_strides[0] as usize,
                                    im.plane_strides[1] as usize,
                                    im.plane_strides[1] as usize,
                                ],
                                [
                                    im.plane_pixel_strides[0].max(comp_bytes as u32) as usize,
                                    comp_bytes * 2,
                                    comp_bytes * 2,
                                ],
                            ))
                        } else {
                            None
                        }
                    });
                    if let Some((ptrs, sizes, rstrides, pstrides)) = resolve_planes {
                        unsafe {
                            crate::android::resolve_color_to_external_ycbcr_planes(
                                src.ptr,
                                src.row_stride as usize,
                                src.format,
                                ptrs,
                                sizes,
                                rstrides,
                                pstrides,
                                dst_is_p010,
                                w,
                                h,
                                bounds.min_x.max(0) as u32,
                                bounds.min_y.max(0) as u32,
                                bounds.max_x.max(0) as u32,
                                bounds.max_y.max(0) as u32,
                            );
                        }
                    }
                }
                continue;
            }
            for l in 0..fb_layers {
                if vm != 0 && (vm & (1u32.checked_shl(l).unwrap_or(0))) == 0 {
                    continue;
                }
                let mut s_layer = offset_attachment_layer(src, l);
                if sample_zero_only {
                    s_layer.samples = 1;
                    s_layer.sample_stride = 0;
                }
                let d_layer = offset_attachment_layer(dst, l);
                let bounds = self.state.render_area.intersect(PixelRect {
                    min_x: 0,
                    min_y: 0,
                    max_x: s_layer.width.min(d_layer.width) as i32,
                    max_y: s_layer.height.min(d_layer.height) as i32,
                });
                if bounds.is_empty() {
                    continue;
                }
                let cur_ep = self.shared.graphics_arena.current_track_epoch();
                let use_fc = vm == 0 && fb_layers == 1 && loc == 0;
                if use_fc
                    && (sample_zero_only || min_max_mode)
                    && self.shared.graphics_arena.fast_clear.color.is_active()
                {
                    unsafe {
                        self.shared.graphics_arena.fast_clear.color.resolve();
                    }
                }
                if min_max_mode {
                    if vm == 0
                        && fb_layers == 1
                        && loc == 0
                        && self.state.active_color0_discard_on_end
                        && s_layer.samples > 1
                        && is_cached_color_32_format(s_layer.format)
                        && self
                            .shared
                            .graphics_arena
                            .color_packed
                            .matches_owner(&s_layer, bounds, cur_ep)
                    {
                        unsafe {
                            replicate_packed_tiles_msaa4(
                                &s_layer,
                                bounds,
                                &self.shared.graphics_arena.color_packed,
                            );
                        }
                    }
                    let n_samples = s_layer.samples.max(1) as usize;
                    let s_ss = s_layer.sample_stride as usize;
                    let s_stride = s_layer.row_stride as usize;
                    let d_stride = d_layer.row_stride as usize;
                    let s_bpp = s_layer.bpp as usize;
                    let d_bpp = d_layer.bpp as usize;
                    unsafe {
                        for py in bounds.min_y.max(0) as usize..bounds.max_y.max(0) as usize {
                            for px in bounds.min_x.max(0) as usize..bounds.max_x.max(0) as usize {
                                let soff = py * s_stride + px * s_bpp;
                                let doff = py * d_stride + px * d_bpp;
                                let mut acc =
                                    read_color_pixel_fast(s_layer.ptr.add(soff), s_layer.format);
                                for s in 1..n_samples {
                                    let c = read_color_pixel_fast(
                                        s_layer.ptr.add(s * s_ss + soff),
                                        s_layer.format,
                                    );
                                    acc = combine_resolve_min_max(s_layer.format, res_mode, acc, c);
                                }
                                write_color_pixel_fast(d_layer.ptr.add(doff), d_layer.format, acc);
                            }
                        }
                    }
                    continue;
                }
                let use_pt = vm == 0
                    && fb_layers == 1
                    && loc == 0
                    && !sample_zero_only
                    && self
                        .shared
                        .graphics_arena
                        .color_packed
                        .matches_owner(&s_layer, bounds, cur_ep);
                #[cfg(feature = "workload-hist")]
                {
                    let px = ((bounds.max_x - bounds.min_x).max(0) as u64)
                        * ((bounds.max_y - bounds.min_y).max(0) as u64);
                    let fast_res = (is_cached_color_32_format(s_layer.format)
                        || s_layer.format == sys::VK_FORMAT_R8_UNORM)
                        && s_layer.format == d_layer.format;
                    vrooom_jit::hist::record_fb_op(
                        vrooom_jit::hist::FbOpKind::ResolveColor,
                        if fast_res {
                            vrooom_jit::hist::FbPath::ResolveFast
                        } else {
                            vrooom_jit::hist::FbPath::ResolveGeneric
                        },
                        s_layer.format,
                        s_layer.samples.max(1),
                        0,
                        self.state.active_has_uncached_rt,
                        use_pt,
                        1,
                        px,
                    );
                }
                self.dispatch_parallel_transfer(
                    TransferTask::ResolveColor {
                        src: s_layer,
                        dst: d_layer,
                        area: bounds,
                        use_fc,
                        use_pt,
                    },
                    bounds,
                );
            }
        }
        if !self.state.active_depth.ptr.is_null() {
            let same_ds_resolve = !self.state.active_depth_resolve.ptr.is_null()
                && self.state.active_depth_resolve.ptr == self.state.active_stencil_resolve.ptr
                && self.state.active_depth_resolve.format
                    == self.state.active_stencil_resolve.format;
            if same_ds_resolve {
                for l in 0..fb_layers {
                    if vm != 0 && (vm & (1u32.checked_shl(l).unwrap_or(0))) == 0 {
                        continue;
                    }
                    let s_layer = offset_attachment_layer(&self.state.active_depth, l);
                    let d_layer = offset_attachment_layer(&self.state.active_depth_resolve, l);
                    self.shared
                        .graphics_arena
                        .stencil_dirty
                        .invalidate_ptr(d_layer.ptr);
                    let bounds = self.state.render_area.intersect(PixelRect {
                        min_x: 0,
                        min_y: 0,
                        max_x: s_layer.width.min(d_layer.width) as i32,
                        max_y: s_layer.height.min(d_layer.height) as i32,
                    });
                    if bounds.is_empty() {
                        continue;
                    }
                    #[cfg(feature = "workload-hist")]
                    {
                        let px = ((bounds.max_x - bounds.min_x).max(0) as u64)
                            * ((bounds.max_y - bounds.min_y).max(0) as u64);
                        vrooom_jit::hist::record_fb_op(
                            vrooom_jit::hist::FbOpKind::ResolveDs,
                            vrooom_jit::hist::FbPath::ResolveFast,
                            s_layer.format,
                            s_layer.samples.max(1),
                            0,
                            self.state.active_has_uncached_rt,
                            false,
                            1,
                            px,
                        );
                    }
                    self.dispatch_parallel_transfer(
                        TransferTask::ResolveDepthStencil {
                            src: s_layer,
                            dst: d_layer,
                            area: bounds,
                            depth_mode: self.state.active_depth_resolve_mode,
                            stencil_mode: self.state.active_stencil_resolve_mode,
                            use_fc: vm == 0 && fb_layers == 1,
                        },
                        bounds,
                    );
                }
            } else {
                if !self.state.active_depth_resolve.ptr.is_null()
                    && self.state.active_depth_resolve_mode != sys::VK_RESOLVE_MODE_NONE
                {
                    for l in 0..fb_layers {
                        if vm != 0 && (vm & (1u32.checked_shl(l).unwrap_or(0))) == 0 {
                            continue;
                        }
                        let s_layer = offset_attachment_layer(&self.state.active_depth, l);
                        let d_layer = offset_attachment_layer(&self.state.active_depth_resolve, l);
                        self.shared
                            .graphics_arena
                            .stencil_dirty
                            .invalidate_ptr(d_layer.ptr);
                        let bounds = self.state.render_area.intersect(PixelRect {
                            min_x: 0,
                            min_y: 0,
                            max_x: s_layer.width.min(d_layer.width) as i32,
                            max_y: s_layer.height.min(d_layer.height) as i32,
                        });
                        if bounds.is_empty() {
                            continue;
                        }
                        self.dispatch_parallel_transfer(
                            TransferTask::ResolveDepthStencil {
                                src: s_layer,
                                dst: d_layer,
                                area: bounds,
                                depth_mode: self.state.active_depth_resolve_mode,
                                stencil_mode: sys::VK_RESOLVE_MODE_NONE,
                                use_fc: vm == 0 && fb_layers == 1,
                            },
                            bounds,
                        );
                    }
                }
                if !self.state.active_stencil_resolve.ptr.is_null()
                    && self.state.active_stencil_resolve_mode != sys::VK_RESOLVE_MODE_NONE
                {
                    for l in 0..fb_layers {
                        if vm != 0 && (vm & (1u32.checked_shl(l).unwrap_or(0))) == 0 {
                            continue;
                        }
                        let s_layer = offset_attachment_layer(&self.state.active_depth, l);
                        let d_layer =
                            offset_attachment_layer(&self.state.active_stencil_resolve, l);
                        self.shared
                            .graphics_arena
                            .stencil_dirty
                            .invalidate_ptr(d_layer.ptr);
                        let bounds = self.state.render_area.intersect(PixelRect {
                            min_x: 0,
                            min_y: 0,
                            max_x: s_layer.width.min(d_layer.width) as i32,
                            max_y: s_layer.height.min(d_layer.height) as i32,
                        });
                        if bounds.is_empty() {
                            continue;
                        }
                        self.dispatch_parallel_transfer(
                            TransferTask::ResolveDepthStencil {
                                src: s_layer,
                                dst: d_layer,
                                area: bounds,
                                depth_mode: sys::VK_RESOLVE_MODE_NONE,
                                stencil_mode: self.state.active_stencil_resolve_mode,
                                use_fc: vm == 0 && fb_layers == 1,
                            },
                            bounds,
                        );
                    }
                }
            }
        }
    }

    pub(super) fn advance_subpass(&mut self) {
        self.invalidate_gfx_state_slot();
        self.flush_pending_rast();
        self.shared.graphics_arena.flush_worker_caches(CP_WORKER_ID);
        let prof_t0 = if crate::stats::profile_enabled() {
            Some(Instant::now())
        } else {
            None
        };
        {
            let _trace_wb = crate::perfetto::scope_frame(
                crate::perfetto::Category::Cp,
                crate::perfetto::EventName::WaitBarrier,
            );
            self.shared.wait_all_work_idle();
        }
        if let Some(t0) = prof_t0 {
            crate::stats::PROF
                .cp_wait_barrier_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            crate::stats::PROF
                .cp_wait_barrier_calls
                .fetch_add(1, Ordering::Relaxed);
        }
        self.flush_screen_tile_caches(ScreenCacheFlushOpts::default());
        self.state.active_color0_direct_resolve_ok = false;
        let skip_mask = self
            .state
            .active_rp
            .as_ref()
            .map(|rp| Self::redundant_color_resolve_mask(rp, self.state.active_subpass))
            .unwrap_or(0);
        self.resolve_active_subpass(skip_mask);
        unsafe {
            self.shared.graphics_arena.fast_clear.resolve_all();
        }
        if self.state.active_has_uncached_rt
            || self.state.async_mem_write_dirty
            || self.state.sync_tex_write_dirty
        {
            vrooom_jit::SharedCachePool::invalidate_textures_if_init();
            self.state.sync_tex_write_dirty = false;
        }
        self.state.gpu_work_dirty = false;
        self.state.async_mem_write_dirty = false;
        let (Some(rp), Some(fb)) = (self.state.active_rp.clone(), self.state.active_fb.clone())
        else {
            return;
        };
        let next = self.state.active_subpass + 1;
        if next < rp.subpass_count {
            self.state.active_subpass = next;
            self.bind_subpass_attachments(&rp, &fb, next);
            let is_last = next + 1 == rp.subpass_count;
            let sp = &rp.subpasses[next];
            self.state.active_color0_discard_on_end = is_last
                && sp.color_count > 0
                && (sp.color_attachment_indices[0] as usize) < rp.attachment_count
                && rp.attachment_store_ops[sp.color_attachment_indices[0] as usize]
                    == sys::VK_ATTACHMENT_STORE_OP_DONT_CARE;
            self.state.active_depth_discard_on_end = is_last
                && sp.depth_attachment_index.is_some_and(|i| {
                    let idx = i as usize;
                    if idx >= rp.attachment_count {
                        return false;
                    }
                    let depth_discard = !format_has_depth(self.state.active_depth.format)
                        || rp.attachment_store_ops[idx] == sys::VK_ATTACHMENT_STORE_OP_DONT_CARE;
                    let stencil_discard = !format_has_stencil(self.state.active_depth.format)
                        || rp.attachment_stencil_store_ops[idx]
                            == sys::VK_ATTACHMENT_STORE_OP_DONT_CARE;
                    depth_discard && stencil_discard
                });
            self.shared.graphics_arena.screen_cache.clear_overflow();
            self.state.active_color0_direct_resolve_ok = false;
            self.shared
                .graphics_arena
                .screen_cache
                .set_pass_active(self.state.active_has_uncached_rt);
            // Preserve Hi-Z / MSAA packed tables across subpasses whenever the underlying attachment
            // still matches the tracked owner (e.g. SUBPASS_WBOIT uses RGBA16F OIT_ACCUM which is
            // not a 32bpp packed-table format, so scene color0's `color_packed` survives untouched
            // straight into SUBPASS_OIT_RESOLVE and final ResolveColor!).
            let cur_ep = self.shared.graphics_arena.current_track_epoch();
            let area = self.state.render_area;
            let (c0_aliased, ds_aliased) = self.packed_attachment_aliasing();
            if !self.state.active_depth.ptr.is_null() {
                if ds_aliased {
                    self.shared.graphics_arena.hiz.reset_area(
                        area,
                        f32::NEG_INFINITY,
                        f32::INFINITY,
                    );
                    self.shared.graphics_arena.hiz.invalidate_all();
                } else if !self.shared.graphics_arena.hiz.matches_owner(
                    &self.state.active_depth,
                    area,
                    cur_ep,
                ) {
                    self.shared.graphics_arena.hiz.reset_area(
                        area,
                        f32::NEG_INFINITY,
                        f32::INFINITY,
                    );
                    if self.state.active_fb_layers == 1 {
                        self.shared.graphics_arena.hiz.set_owner(
                            &self.state.active_depth,
                            area,
                            cur_ep,
                        );
                    } else {
                        self.shared.graphics_arena.hiz.invalidate_all();
                    }
                }
                if self.state.active_depth.samples > 1 {
                    let ds_att = &self.state.active_depth;
                    if ds_aliased {
                        self.shared.graphics_arena.depth_packed.reset_area(
                            area,
                            ds_att.width,
                            ds_att.height,
                            0,
                        );
                        self.shared
                            .graphics_arena
                            .depth_packed
                            .invalidate_ptr(ds_att.ptr);
                    } else if !self
                        .shared
                        .graphics_arena
                        .depth_packed
                        .matches_owner(ds_att, area, cur_ep)
                    {
                        self.shared.graphics_arena.depth_packed.reset_area(
                            area,
                            ds_att.width,
                            ds_att.height,
                            0,
                        );
                        if self.state.active_fb_layers == 1 {
                            self.shared
                                .graphics_arena
                                .depth_packed
                                .set_owner(ds_att, area, cur_ep);
                        } else {
                            self.shared.graphics_arena.depth_packed.invalidate_all();
                        }
                    }
                }
            }
            if self.state.active_color_count > 0
                && self.state.active_colors[0].samples > 1
                && is_cached_color_32_format(self.state.active_colors[0].format)
            {
                let c0_att = &self.state.active_colors[0];
                if c0_aliased {
                    self.shared.graphics_arena.color_packed.reset_area(
                        area,
                        c0_att.width,
                        c0_att.height,
                        0,
                    );
                    self.shared
                        .graphics_arena
                        .color_packed
                        .invalidate_ptr(c0_att.ptr);
                } else if !self
                    .shared
                    .graphics_arena
                    .color_packed
                    .matches_owner(c0_att, area, cur_ep)
                {
                    self.shared.graphics_arena.color_packed.reset_area(
                        area,
                        c0_att.width,
                        c0_att.height,
                        0,
                    );
                    if self.state.active_fb_layers == 1 {
                        self.shared
                            .graphics_arena
                            .color_packed
                            .set_owner(c0_att, area, cur_ep);
                    } else {
                        self.shared.graphics_arena.color_packed.invalidate_all();
                    }
                }
            }
            for i in 0..self.state.active_color_count {
                let att = &self.state.active_colors[i];
                if att.samples > 1 && (i > 0 || !is_cached_color_32_format(att.format)) {
                    if self.state.active_color_count > 0
                        && !att.ptr.is_null()
                        && att.ptr == self.state.active_colors[0].ptr
                    {
                        self.shared
                            .graphics_arena
                            .color_packed
                            .reset_area(area, att.width, att.height, 0);
                    }
                    self.shared
                        .graphics_arena
                        .color_packed
                        .invalidate_ptr(att.ptr);
                }
            }
        }
    }

    /// Returns `(c0_aliased, ds_aliased)` when `active_colors[0]` or `active_depth` aliases
    /// another active color/depth attachment in the current subpass.
    #[inline]
    pub(super) fn packed_attachment_aliasing(&self) -> (bool, bool) {
        let c0_aliased = self.state.active_color_count > 0
            && !self.state.active_colors[0].ptr.is_null()
            && ((1..self.state.active_color_count)
                .any(|j| self.state.active_colors[j].ptr == self.state.active_colors[0].ptr)
                || self.state.active_depth.ptr == self.state.active_colors[0].ptr);
        let ds_aliased = !self.state.active_depth.ptr.is_null()
            && (0..self.state.active_color_count)
                .any(|j| self.state.active_colors[j].ptr == self.state.active_depth.ptr);
        (c0_aliased, ds_aliased)
    }

    #[inline]
    fn hiz_clear_bounds(clear_depth: f32) -> (f32, f32) {
        let cd = clear_depth.clamp(0.0, 1.0);
        if cd.is_finite() {
            (cd, cd)
        } else {
            (f32::NEG_INFINITY, f32::INFINITY)
        }
    }

    pub(super) fn begin_render_pass(&mut self, p: CmdBeginRenderPassPayload, extra: &[u8]) {
        let _trace_brp = crate::perfetto::scope_frame(
            crate::perfetto::Category::Cp,
            crate::perfetto::EventName::BeginRenderPass,
        );
        if crate::perfetto::gpu_stages_enabled()
            || crate::perfetto::level_enabled(crate::perfetto::TraceLevel::Frame)
        {
            self.state.trace_rp_start_ns = crate::perfetto::now_ns();
            self.state.trace_rp_draws = 0;
            self.state.trace_rp_handle = p.render_pass;
        }
        crate::stats::STATS
            .render_passes
            .fetch_add(1, Ordering::Relaxed);
        self.invalidate_gfx_state_slot();
        self.flush_and_wait_idle();
        self.state.dynamic_color_att_locations = None;
        let rp_h = GenHandle(p.render_pass);
        let fb_h = GenHandle(p.framebuffer);
        let rp = {
            let rps = self.shared.pools.render_passes.lock().unpoisoned();
            rps.get(rp_h.slot(), rp_h.generation()).cloned()
        };
        let fb_orig = {
            let fbs = self.shared.pools.framebuffers.lock().unpoisoned();
            fbs.get(fb_h.slot(), fb_h.generation()).cloned()
        };
        let (Some(rp), Some(fb_orig)) = (rp, fb_orig) else {
            return;
        };
        let fb = if p.override_attachment_count > 0 {
            const MAX_RP_ATTACHMENTS: usize = 1024;
            let cnt = (p.override_attachment_count as usize).min(MAX_RP_ATTACHMENTS);
            let mut fb_mod = (*fb_orig).clone();
            fb_mod.attachments.clear();
            if fb_mod.attachments.try_reserve_exact(cnt).is_err() {
                return;
            }
            fb_mod.attachments.resize(cnt, GenHandle::NULL);
            fb_mod.attachment_count = cnt;
            for i in 0..cnt.min(16) {
                fb_mod.attachments[i] = GenHandle(p.override_attachments[i]);
            }
            if cnt > 16 {
                let base_off = (p.clear_value_count as usize)
                    .min(MAX_RP_ATTACHMENTS)
                    .saturating_sub(16)
                    .saturating_mul(16);
                for i in 16..cnt {
                    let off = base_off.saturating_add((i - 16).saturating_mul(8));
                    if off.checked_add(8).is_some_and(|end| end <= extra.len()) {
                        fb_mod.attachments[i] =
                            GenHandle(u64::from_ne_bytes(extra[off..off + 8].try_into().unwrap()));
                    }
                }
            }
            Arc::new(fb_mod)
        } else {
            fb_orig
        };
        let read_clear_val = |idx: usize| -> [u32; 4] {
            if idx < 16 {
                p.clear_values[idx]
            } else {
                let off = (idx - 16) * 16;
                if off + 16 <= extra.len() {
                    [
                        u32::from_ne_bytes(extra[off..off + 4].try_into().unwrap()),
                        u32::from_ne_bytes(extra[off + 4..off + 8].try_into().unwrap()),
                        u32::from_ne_bytes(extra[off + 8..off + 12].try_into().unwrap()),
                        u32::from_ne_bytes(extra[off + 12..off + 16].try_into().unwrap()),
                    ]
                } else {
                    [0; 4]
                }
            }
        };

        let area = PixelRect {
            min_x: p.render_area[0],
            min_y: p.render_area[1],
            max_x: p.render_area[0].saturating_add(p.render_area[2].max(0)),
            max_y: p.render_area[1].saturating_add(p.render_area[3].max(0)),
        };
        self.state.render_area = if area.is_empty() {
            PixelRect {
                min_x: 0,
                min_y: 0,
                max_x: fb.width as i32,
                max_y: fb.height as i32,
            }
        } else {
            area
        };

        let rp_all_views_mask = rp.subpasses[..rp.subpass_count]
            .iter()
            .fold(0u32, |m, sp| m | sp.view_mask);
        let mv_layers = if rp_all_views_mask != 0 {
            32 - rp_all_views_mask.leading_zeros()
        } else {
            1
        };
        let fb_layers = fb.layers.max(mv_layers).max(1);
        self.state.active_fb_layers = fb_layers;

        // Clear every attachment with LOAD_OP_CLEAR once at render-pass begin, deferring
        // unaliased subpass-0 cached 32bpp RT0 color and depth/stencil clears per 8×8 tile
        // (single-layer passes only; multi-layer passes clear every layer eagerly).
        let mut subpass0_clear_d: Option<f32> = None;
        let att_n = rp.attachment_count.min(fb.attachment_count);
        let (subpass0_c0, subpass0_ds) = if rp.subpass_count > 0 {
            let sp0 = &rp.subpasses[0];
            let c0 = if sp0.color_count > 0 && (sp0.color_attachment_indices[0] as usize) < att_n {
                Some(sp0.color_attachment_indices[0])
            } else {
                None
            };
            let ds = sp0.depth_attachment_index.filter(|&i| (i as usize) < att_n);
            (c0, ds)
        } else {
            (None, None)
        };
        let is_fb_att_aliased = |idx: usize, ptr: *mut u8| -> bool {
            !ptr.is_null()
                && (0..att_n)
                    .any(|oi| oi != idx && self.resolve_image_view(fb.attachments[oi]).ptr == ptr)
        };
        let cur_ep_clear = self.shared.graphics_arena.current_track_epoch();
        let mut new_dirty_group = [TrackedCleanColor::default(); 4];
        let mut new_dirty_count = 0usize;
        for att_idx in 0..att_n {
            if !rp.attachment_used[att_idx] {
                continue;
            }
            let has_cv = att_idx < (p.clear_value_count as usize);
            if rp.attachment_is_depth_stencil[att_idx] {
                let clear_d =
                    rp.attachment_load_ops[att_idx] == sys::VK_ATTACHMENT_LOAD_OP_CLEAR && has_cv;
                let clear_s = rp.attachment_stencil_load_ops[att_idx]
                    == sys::VK_ATTACHMENT_LOAD_OP_CLEAR
                    && has_cv;
                if clear_d || clear_s {
                    let att = self.resolve_image_view(fb.attachments[att_idx]);
                    let raw = read_clear_val(att_idx);
                    let (cd, cs) = (f32::from_bits(raw[0]), raw[1]);
                    let clear_s_eff = clear_s
                        || (clear_d
                            && rp.attachment_stencil_load_ops[att_idx]
                                == sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE);
                    let cs_eff = if clear_s { cs } else { 0 };
                    let can_defer = rp_all_views_mask == 0
                        && fb_layers == 1
                        && subpass0_ds == Some(att_idx as u32)
                        && !is_fb_att_aliased(att_idx, att.ptr);
                    let deferred = can_defer
                        && unsafe {
                            self.shared.graphics_arena.fast_clear.try_arm_depth(
                                &att,
                                self.state.render_area,
                                clear_d,
                                cd,
                                clear_s_eff,
                                cs_eff,
                            )
                        };
                    let bounds = if !att.ptr.is_null() {
                        self.state.render_area.intersect(PixelRect {
                            min_x: 0,
                            min_y: 0,
                            max_x: att.width as i32,
                            max_y: att.height as i32,
                        })
                    } else {
                        PixelRect::default()
                    };
                    let stencil_track_ok = clear_s_eff
                        && format_has_stencil(att.format)
                        && rp_all_views_mask == 0
                        && fb_layers == 1
                        && !is_fb_att_aliased(att_idx, att.ptr)
                        && !bounds.is_empty()
                        && bounds.min_x >= 0
                        && bounds.min_y >= 0
                        && bounds.max_x <= 8192
                        && bounds.max_y <= 8192;
                    #[cfg(feature = "workload-hist")]
                    let mut ds_hist_path = if deferred {
                        vrooom_jit::hist::FbPath::FastClearArm
                    } else {
                        vrooom_jit::hist::FbPath::EagerClearPar
                    };
                    if deferred {
                        if stencil_track_ok {
                            unsafe {
                                self.shared.graphics_arena.stencil_dirty.reset_clean(
                                    &att,
                                    bounds,
                                    (cs_eff & 0xFF) as u8,
                                    cur_ep_clear,
                                );
                            }
                        } else if clear_s_eff {
                            self.shared
                                .graphics_arena
                                .stencil_dirty
                                .invalidate_ptr(att.ptr);
                        }
                    } else if !att.ptr.is_null() && !bounds.is_empty() {
                        if !clear_d
                            && stencil_track_ok
                            && self
                                .shared
                                .graphics_arena
                                .stencil_dirty
                                .matches_clean_clear(
                                    &att,
                                    bounds,
                                    (cs_eff & 0xFF) as u8,
                                    cur_ep_clear,
                                )
                        {
                            let any_dirty = unsafe {
                                self.shared
                                    .graphics_arena
                                    .stencil_dirty
                                    .has_any_dirty_in_area(bounds)
                            };
                            if any_dirty {
                                self.dispatch_parallel_transfer(
                                    TransferTask::ClearStencilDirtyTiles {
                                        att,
                                        area: bounds,
                                        stencil: cs_eff,
                                    },
                                    bounds,
                                );
                                unsafe {
                                    self.shared.graphics_arena.stencil_dirty.reset_clean(
                                        &att,
                                        bounds,
                                        (cs_eff & 0xFF) as u8,
                                        cur_ep_clear,
                                    );
                                }
                                #[cfg(feature = "workload-hist")]
                                {
                                    ds_hist_path = vrooom_jit::hist::FbPath::DirtyClearPar;
                                }
                            } else {
                                #[cfg(feature = "workload-hist")]
                                {
                                    ds_hist_path = vrooom_jit::hist::FbPath::StencilSkip;
                                }
                            }
                        } else {
                            for l in 0..fb_layers {
                                if rp_all_views_mask != 0
                                    && (rp_all_views_mask & (1u32.checked_shl(l).unwrap_or(0))) == 0
                                {
                                    continue;
                                }
                                let layer_att = offset_attachment_layer(&att, l);
                                self.dispatch_parallel_transfer(
                                    TransferTask::ClearDepthStencil {
                                        att: layer_att,
                                        area: bounds,
                                        clear_depth: clear_d,
                                        depth: cd,
                                        clear_stencil: clear_s_eff,
                                        stencil: cs_eff,
                                    },
                                    bounds,
                                );
                            }
                            if stencil_track_ok {
                                unsafe {
                                    self.shared.graphics_arena.stencil_dirty.reset_clean(
                                        &att,
                                        bounds,
                                        (cs_eff & 0xFF) as u8,
                                        cur_ep_clear,
                                    );
                                }
                            } else if clear_s_eff
                                || rp.attachment_stencil_load_ops[att_idx]
                                    == sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE
                            {
                                self.shared
                                    .graphics_arena
                                    .stencil_dirty
                                    .invalidate_ptr(att.ptr);
                            }
                        }
                    }
                    #[cfg(feature = "workload-hist")]
                    if !att.ptr.is_null() {
                        let px = ((bounds.max_x - bounds.min_x).max(0) as u64)
                            * ((bounds.max_y - bounds.min_y).max(0) as u64);
                        let aspect_mode = match (clear_d, clear_s_eff) {
                            (true, true) => 4,
                            (true, false) => 2,
                            (false, true) => 3,
                            _ => 0,
                        };
                        vrooom_jit::hist::record_fb_op(
                            vrooom_jit::hist::FbOpKind::ClearDs,
                            ds_hist_path,
                            att.format,
                            att.samples.max(1),
                            aspect_mode,
                            self.state.active_has_uncached_rt,
                            ds_hist_path.is_fast(),
                            1,
                            px,
                        );
                    }
                    if clear_d && subpass0_ds == Some(att_idx as u32) {
                        subpass0_clear_d = Some(cd);
                    }
                } else if rp.attachment_stencil_load_ops[att_idx]
                    == sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE
                {
                    let att = self.resolve_image_view(fb.attachments[att_idx]);
                    self.shared
                        .graphics_arena
                        .stencil_dirty
                        .invalidate_ptr(att.ptr);
                }
            } else if rp.attachment_load_ops[att_idx] == sys::VK_ATTACHMENT_LOAD_OP_CLEAR
                && has_cv
                && !self.is_multiplane_or_external_view(fb.attachments[att_idx])
            {
                let att = self.resolve_image_view(fb.attachments[att_idx]);
                self.shared
                    .graphics_arena
                    .stencil_dirty
                    .invalidate_ptr(att.ptr);
                let raw = read_clear_val(att_idx);
                let cc = [
                    f32::from_bits(raw[0]),
                    f32::from_bits(raw[1]),
                    f32::from_bits(raw[2]),
                    f32::from_bits(raw[3]),
                ];
                let can_defer = rp_all_views_mask == 0
                    && fb_layers == 1
                    && subpass0_c0 == Some(att_idx as u32)
                    && !is_fb_att_aliased(att_idx, att.ptr);
                let deferred = can_defer
                    && unsafe {
                        self.shared.graphics_arena.fast_clear.try_arm_color(
                            &att,
                            self.state.render_area,
                            cc,
                        )
                    };
                #[cfg(feature = "workload-hist")]
                let mut used_dirty_clear = false;
                if !deferred && !att.ptr.is_null() {
                    let bounds = self.state.render_area.intersect(PixelRect {
                        min_x: 0,
                        min_y: 0,
                        max_x: att.width as i32,
                        max_y: att.height as i32,
                    });
                    if !bounds.is_empty() {
                        let track_ok = rp_all_views_mask == 0
                            && fb_layers == 1
                            && !is_fb_att_aliased(att_idx, att.ptr)
                            && bounds.min_x >= 0
                            && bounds.min_y >= 0
                            && bounds.max_x <= 8192
                            && bounds.max_y <= 8192;
                        if track_ok
                            && self
                                .shared
                                .graphics_arena
                                .subpass_dirty
                                .matches_clean_clear(&att, bounds, cc, cur_ep_clear)
                        {
                            #[cfg(feature = "workload-hist")]
                            {
                                used_dirty_clear = true;
                            }
                            if unsafe {
                                self.shared
                                    .graphics_arena
                                    .subpass_dirty
                                    .has_any_dirty_in_area(bounds)
                            } {
                                self.dispatch_parallel_transfer(
                                    TransferTask::ClearColorDirtyTiles {
                                        att,
                                        area: bounds,
                                        rgba: cc,
                                    },
                                    bounds,
                                );
                            }
                            if new_dirty_count < 4 {
                                new_dirty_group[new_dirty_count] =
                                    TrackedCleanColor::new(&att, bounds, cc, cur_ep_clear);
                                new_dirty_count += 1;
                            }
                        } else {
                            if !track_ok {
                                self.shared
                                    .graphics_arena
                                    .subpass_dirty
                                    .invalidate_ptr(att.ptr);
                            }
                            for l in 0..fb_layers {
                                if rp_all_views_mask != 0
                                    && (rp_all_views_mask & (1u32.checked_shl(l).unwrap_or(0))) == 0
                                {
                                    continue;
                                }
                                let layer_att = offset_attachment_layer(&att, l);
                                self.dispatch_parallel_transfer(
                                    TransferTask::ClearColor {
                                        att: layer_att,
                                        area: bounds,
                                        rgba: cc,
                                    },
                                    bounds,
                                );
                            }
                            if track_ok && new_dirty_count < 4 {
                                new_dirty_group[new_dirty_count] =
                                    TrackedCleanColor::new(&att, bounds, cc, cur_ep_clear);
                                new_dirty_count += 1;
                            }
                        }
                    }
                }
                #[cfg(feature = "workload-hist")]
                if !att.ptr.is_null() {
                    let bounds = self.state.render_area.intersect(PixelRect {
                        min_x: 0,
                        min_y: 0,
                        max_x: att.width as i32,
                        max_y: att.height as i32,
                    });
                    let px = ((bounds.max_x - bounds.min_x).max(0) as u64)
                        * ((bounds.max_y - bounds.min_y).max(0) as u64);
                    let path = if deferred {
                        vrooom_jit::hist::FbPath::FastClearArm
                    } else if used_dirty_clear {
                        vrooom_jit::hist::FbPath::DirtyClearPar
                    } else {
                        vrooom_jit::hist::FbPath::EagerClearPar
                    };
                    vrooom_jit::hist::record_fb_op(
                        vrooom_jit::hist::FbOpKind::ClearColor,
                        path,
                        att.format,
                        att.samples.max(1),
                        1,
                        self.state.active_has_uncached_rt,
                        deferred || used_dirty_clear,
                        1,
                        px,
                    );
                }
            }
        }
        if new_dirty_count > 0 {
            unsafe {
                self.shared
                    .graphics_arena
                    .subpass_dirty
                    .reset_dirty_and_set_group(&new_dirty_group, self.state.render_area);
            }
        }

        self.state.active_rp = Some(Arc::clone(&rp));
        self.state.active_fb = Some(Arc::clone(&fb));
        self.state.active_subpass = 0;
        self.state.subpass_sample_locations = [None; MAX_SUBPASSES];
        if p.has_subpass_sample_locations != 0 {
            for si in 0..p.subpass_sample_locs.len().min(MAX_SUBPASSES) {
                if (p.subpass_sample_loc_mask & (1u32 << si)) != 0 {
                    let n = p.subpass_sample_locs_count[si].clamp(1, 4);
                    let raw = &p.subpass_sample_locs[si];
                    let coords = [
                        (raw[0][0], raw[0][1]),
                        (raw[1][0], raw[1][1]),
                        (raw[2][0], raw[2][1]),
                        (raw[3][0], raw[3][1]),
                    ];
                    self.state.subpass_sample_locations[si] =
                        Some(SampleLocations::from_f32(n, &coords[..n as usize]));
                }
            }
        }
        self.bind_subpass_attachments(&rp, &fb, 0);
        self.state.active_color0_discard_on_end = rp.subpass_count == 1
            && subpass0_c0.is_some_and(|i| {
                rp.attachment_store_ops[i as usize] == sys::VK_ATTACHMENT_STORE_OP_DONT_CARE
            });
        self.state.active_depth_discard_on_end = rp.subpass_count == 1
            && subpass0_ds.is_some_and(|i| {
                let idx = i as usize;
                let depth_discard = !format_has_depth(self.state.active_depth.format)
                    || rp.attachment_store_ops[idx] == sys::VK_ATTACHMENT_STORE_OP_DONT_CARE;
                let stencil_discard = !format_has_stencil(self.state.active_depth.format)
                    || rp.attachment_stencil_store_ops[idx]
                        == sys::VK_ATTACHMENT_STORE_OP_DONT_CARE;
                depth_discard && stencil_discard
            });
        self.shared.graphics_arena.screen_cache.clear_overflow();
        self.state.active_color0_direct_resolve_ok = self.compute_direct_resolve_c0_ok();
        self.shared.graphics_arena.screen_cache.set_pass_active(
            self.state.active_color0_direct_resolve_ok || self.state.active_has_uncached_rt,
        );

        let cur_ep = self.shared.graphics_arena.current_track_epoch();
        let area = self.state.render_area;
        let (c0_aliased, ds_aliased) = self.packed_attachment_aliasing();
        if self.state.active_color_count > 0
            && self.state.active_colors[0].samples > 1
            && is_cached_color_32_format(self.state.active_colors[0].format)
        {
            let c0_att = &self.state.active_colors[0];
            if c0_aliased {
                self.shared.graphics_arena.color_packed.reset_area(
                    area,
                    c0_att.width,
                    c0_att.height,
                    0,
                );
                self.shared
                    .graphics_arena
                    .color_packed
                    .invalidate_ptr(c0_att.ptr);
            } else {
                let c0_load = subpass0_c0.map(|i| rp.attachment_load_ops[i as usize]);
                let c0_packed_init = fb_layers == 1
                    && matches!(
                        c0_load,
                        Some(
                            sys::VK_ATTACHMENT_LOAD_OP_CLEAR | sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE
                        )
                    );
                if c0_packed_init {
                    self.shared.graphics_arena.color_packed.reset_area(
                        area,
                        c0_att.width,
                        c0_att.height,
                        u64::MAX,
                    );
                    self.shared
                        .graphics_arena
                        .color_packed
                        .set_owner(c0_att, area, cur_ep);
                } else if fb_layers == 1
                    && c0_load == Some(sys::VK_ATTACHMENT_LOAD_OP_LOAD)
                    && self
                        .shared
                        .graphics_arena
                        .color_packed
                        .matches_owner(c0_att, area, cur_ep)
                {
                    // Preserve valid per-pixel MSAA packed table across LOAD_OP_LOAD passes!
                } else {
                    self.shared.graphics_arena.color_packed.reset_area(
                        area,
                        c0_att.width,
                        c0_att.height,
                        0,
                    );
                    if fb_layers == 1 {
                        self.shared
                            .graphics_arena
                            .color_packed
                            .set_owner(c0_att, area, cur_ep);
                    } else {
                        self.shared.graphics_arena.color_packed.invalidate_all();
                    }
                }
            }
        }
        for i in 0..self.state.active_color_count {
            let att = &self.state.active_colors[i];
            if att.samples > 1 && (i > 0 || !is_cached_color_32_format(att.format)) {
                if self.state.active_color_count > 0
                    && !att.ptr.is_null()
                    && att.ptr == self.state.active_colors[0].ptr
                {
                    self.shared
                        .graphics_arena
                        .color_packed
                        .reset_area(area, att.width, att.height, 0);
                }
                self.shared
                    .graphics_arena
                    .color_packed
                    .invalidate_ptr(att.ptr);
            }
        }
        if !self.state.active_depth.ptr.is_null() && self.state.active_depth.samples > 1 {
            let ds_att = &self.state.active_depth;
            if ds_aliased {
                self.shared.graphics_arena.depth_packed.reset_area(
                    area,
                    ds_att.width,
                    ds_att.height,
                    0,
                );
                self.shared
                    .graphics_arena
                    .depth_packed
                    .invalidate_ptr(ds_att.ptr);
            } else {
                let ds_packed_init = fb_layers == 1
                    && subpass0_ds.is_some_and(|i| {
                        let idx = i as usize;
                        let d_ok = !format_has_depth(ds_att.format)
                            || matches!(
                                rp.attachment_load_ops[idx],
                                sys::VK_ATTACHMENT_LOAD_OP_CLEAR
                                    | sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE
                            );
                        let s_ok = !format_has_stencil(ds_att.format)
                            || matches!(
                                rp.attachment_stencil_load_ops[idx],
                                sys::VK_ATTACHMENT_LOAD_OP_CLEAR
                                    | sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE
                            );
                        d_ok && s_ok
                    });
                let ds_preserve_ok = fb_layers == 1
                    && subpass0_ds.is_some_and(|i| {
                        let idx = i as usize;
                        let d_pres = !format_has_depth(ds_att.format)
                            || rp.attachment_load_ops[idx] == sys::VK_ATTACHMENT_LOAD_OP_LOAD;
                        let s_pres = !format_has_stencil(ds_att.format)
                            || matches!(
                                rp.attachment_stencil_load_ops[idx],
                                sys::VK_ATTACHMENT_LOAD_OP_LOAD | sys::VK_ATTACHMENT_LOAD_OP_CLEAR
                            );
                        d_pres && s_pres
                    });
                if ds_packed_init {
                    self.shared.graphics_arena.depth_packed.reset_area(
                        area,
                        ds_att.width,
                        ds_att.height,
                        u64::MAX,
                    );
                    self.shared
                        .graphics_arena
                        .depth_packed
                        .set_owner(ds_att, area, cur_ep);
                } else if ds_preserve_ok
                    && self
                        .shared
                        .graphics_arena
                        .depth_packed
                        .matches_owner(ds_att, area, cur_ep)
                {
                    // Preserve valid MSAA depth/stencil packed table across LOAD (or depth-LOAD + uniform stencil-CLEAR)!
                } else {
                    self.shared.graphics_arena.depth_packed.reset_area(
                        area,
                        ds_att.width,
                        ds_att.height,
                        0,
                    );
                    if fb_layers == 1 {
                        self.shared
                            .graphics_arena
                            .depth_packed
                            .set_owner(ds_att, area, cur_ep);
                    } else {
                        self.shared.graphics_arena.depth_packed.invalidate_all();
                    }
                }
            }
        }

        if let Some(ds_i) = subpass0_ds {
            let ds_att = &self.state.active_depth;
            if ds_aliased {
                self.shared
                    .graphics_arena
                    .hiz
                    .reset_area(area, f32::NEG_INFINITY, f32::INFINITY);
                self.shared.graphics_arena.hiz.invalidate_all();
            } else if let Some(cd) = subpass0_clear_d {
                let (zlo, zhi) = Self::hiz_clear_bounds(cd);
                self.shared.graphics_arena.hiz.reset_area(area, zlo, zhi);
                if fb_layers == 1 && !ds_att.ptr.is_null() {
                    self.shared
                        .graphics_arena
                        .hiz
                        .set_owner(ds_att, area, cur_ep);
                } else {
                    self.shared.graphics_arena.hiz.invalidate_all();
                }
            } else if fb_layers == 1
                && rp.attachment_load_ops[ds_i as usize] == sys::VK_ATTACHMENT_LOAD_OP_LOAD
                && self
                    .shared
                    .graphics_arena
                    .hiz
                    .matches_owner(ds_att, area, cur_ep)
            {
                // Preserve valid Hi-Z bounds across depth LOAD_OP_LOAD passes!
            } else {
                self.shared
                    .graphics_arena
                    .hiz
                    .reset_area(area, f32::NEG_INFINITY, f32::INFINITY);
                if fb_layers == 1 && !ds_att.ptr.is_null() {
                    self.shared
                        .graphics_arena
                        .hiz
                        .set_owner(ds_att, area, cur_ep);
                } else {
                    self.shared.graphics_arena.hiz.invalidate_all();
                }
            }
        }
    }

    pub(super) fn begin_rendering(&mut self, p: CmdBeginRenderingPayload) {
        let _trace_br = crate::perfetto::scope_frame(
            crate::perfetto::Category::Cp,
            crate::perfetto::EventName::BeginRendering,
        );
        if crate::perfetto::gpu_stages_enabled()
            || crate::perfetto::level_enabled(crate::perfetto::TraceLevel::Frame)
        {
            self.state.trace_rp_start_ns = crate::perfetto::now_ns();
            self.state.trace_rp_draws = 0;
            self.state.trace_rp_handle = 0;
        }
        self.invalidate_gfx_state_slot();
        self.flush_and_wait_idle();
        let is_suspending = (p.rendering_flags & sys::VK_RENDERING_SUSPENDING_BIT) != 0;
        let is_resuming = (p.rendering_flags & sys::VK_RENDERING_RESUMING_BIT) != 0;
        self.state.dynamic_color_att_locations = None;
        self.state.subpass_sample_locations = [None; MAX_SUBPASSES];
        self.state.active_colors = [ActiveAttachment::default(); MAX_COLOR_ATTACHMENTS];
        self.state.active_color_views = [GenHandle::NULL; MAX_COLOR_ATTACHMENTS];
        self.state.active_color_resolves = [ActiveAttachment::default(); MAX_COLOR_ATTACHMENTS];
        self.state.active_color_resolve_views = [GenHandle::NULL; MAX_COLOR_ATTACHMENTS];
        self.state.active_color_resolve_modes = [sys::VK_RESOLVE_MODE_NONE; MAX_COLOR_ATTACHMENTS];
        self.state.active_color_count = (p.color_count as usize).min(MAX_COLOR_ATTACHMENTS);
        let mut max_w = 0u32;
        let mut max_h = 0u32;
        let mut has_uncached_rt = false;
        for i in 0..self.state.active_color_count {
            if p.color_image_views[i] != 0 {
                let cvh = GenHandle(p.color_image_views[i]);
                let att = self.resolve_image_view(cvh);
                max_w = max_w.max(att.width);
                max_h = max_h.max(att.height);
                self.state.active_colors[i] = att;
                self.state.active_color_views[i] = cvh;
                if self
                    .resolve_view_image(cvh)
                    .is_some_and(|im| im.is_uncached_external)
                {
                    has_uncached_rt = true;
                }
            }
            if !is_suspending
                && p.color_resolve_views[i] != 0
                && p.color_resolve_modes[i] != sys::VK_RESOLVE_MODE_NONE as u32
            {
                let res_vh = GenHandle(p.color_resolve_views[i]);
                self.state.active_color_resolves[i] = self.resolve_image_view(res_vh);
                self.state.active_color_resolve_views[i] = res_vh;
                self.state.active_color_resolve_modes[i] =
                    p.color_resolve_modes[i] as sys::VkResolveModeFlagBits;
                if self
                    .resolve_view_image(res_vh)
                    .is_some_and(|im| im.is_uncached_external)
                {
                    has_uncached_rt = true;
                }
            }
        }
        let has_ds_view = p.has_depth != 0 || p.has_stencil != 0;
        self.state.active_depth = if has_ds_view {
            let dvh = GenHandle(p.depth_image_view);
            let att = self.resolve_image_view(dvh);
            max_w = max_w.max(att.width);
            max_h = max_h.max(att.height);
            if self
                .resolve_view_image(dvh)
                .is_some_and(|im| im.is_uncached_external)
            {
                has_uncached_rt = true;
            }
            att
        } else {
            ActiveAttachment::default()
        };
        self.state.active_depth_enabled =
            p.has_depth != 0 && !self.state.active_depth.ptr.is_null();
        self.state.active_stencil_enabled =
            p.has_stencil != 0 && !self.state.active_depth.ptr.is_null();
        self.state.active_depth_resolve = ActiveAttachment::default();
        self.state.active_stencil_resolve = ActiveAttachment::default();
        self.state.active_depth_resolve_mode = sys::VK_RESOLVE_MODE_NONE;
        self.state.active_stencil_resolve_mode = sys::VK_RESOLVE_MODE_NONE;
        if !is_suspending
            && p.depth_resolve_view != 0
            && p.depth_resolve_mode != sys::VK_RESOLVE_MODE_NONE as u32
        {
            let drvh = GenHandle(p.depth_resolve_view);
            self.state.active_depth_resolve = self.resolve_image_view(drvh);
            if self
                .resolve_view_image(drvh)
                .is_some_and(|im| im.is_uncached_external)
            {
                has_uncached_rt = true;
            }
            self.state.active_depth_resolve_mode =
                p.depth_resolve_mode as sys::VkResolveModeFlagBits;
        }
        if !is_suspending
            && p.stencil_resolve_view != 0
            && p.stencil_resolve_mode != sys::VK_RESOLVE_MODE_NONE as u32
        {
            let srvh = GenHandle(p.stencil_resolve_view);
            self.state.active_stencil_resolve = self.resolve_image_view(srvh);
            if self
                .resolve_view_image(srvh)
                .is_some_and(|im| im.is_uncached_external)
            {
                has_uncached_rt = true;
            }
            self.state.active_stencil_resolve_mode =
                p.stencil_resolve_mode as sys::VkResolveModeFlagBits;
        }
        self.state.active_has_uncached_rt = has_uncached_rt;

        self.state.active_color0_discard_on_end = !is_suspending
            && self.state.active_color_count > 0
            && p.color_image_views[0] != 0
            && p.color_store_ops[0] == sys::VK_ATTACHMENT_STORE_OP_DONT_CARE as u32;
        self.state.active_depth_discard_on_end = !is_suspending
            && has_ds_view
            && (!format_has_depth(self.state.active_depth.format)
                || (self.state.active_depth_enabled
                    && p.depth_store_op == sys::VK_ATTACHMENT_STORE_OP_DONT_CARE as u32))
            && (!format_has_stencil(self.state.active_depth.format)
                || (self.state.active_stencil_enabled
                    && p.stencil_store_op == sys::VK_ATTACHMENT_STORE_OP_DONT_CARE as u32));
        let mut dyn_transient_mask = 0u8;
        let mut dyn_clear_mask = 0u8;
        for i in 0..self.state.active_color_count {
            if p.color_image_views[i] != 0 {
                if !is_suspending
                    && (p.color_store_ops[i] == sys::VK_ATTACHMENT_STORE_OP_DONT_CARE as u32
                        || !self.state.active_color_resolves[i].ptr.is_null())
                {
                    dyn_transient_mask |= 1u8 << i;
                }
                if !is_resuming && p.color_load_ops[i] == sys::VK_ATTACHMENT_LOAD_OP_CLEAR as u32 {
                    dyn_clear_mask |= 1u8 << i;
                }
            }
        }
        let (plans, depth_aliased) = plan_subpass_color_cache(
            &self.state.active_colors,
            self.state.active_color_count,
            &self.state.active_depth,
            dyn_transient_mask,
            dyn_clear_mask,
        );
        self.state.active_color_cache_plans = plans;
        self.state.active_depth_cache_disabled = depth_aliased;
        self.sync_active_attachment_dmabufs(false);

        let area = PixelRect {
            min_x: p.render_area[0],
            min_y: p.render_area[1],
            max_x: p.render_area[0].saturating_add(p.render_area[2].max(0)),
            max_y: p.render_area[1].saturating_add(p.render_area[3].max(0)),
        };
        self.state.render_area = if area.is_empty() {
            PixelRect {
                min_x: 0,
                min_y: 0,
                max_x: max_w as i32,
                max_y: max_h as i32,
            }
        } else {
            area
        };

        let mv_layers = if p.view_mask != 0 {
            32 - p.view_mask.leading_zeros()
        } else {
            1
        };
        let fb_layers = p.layer_count.max(mv_layers).max(1);
        self.state.active_fb_layers = fb_layers;
        self.state.active_view_mask = p.view_mask;

        let cur_ep = self.shared.graphics_arena.current_track_epoch();
        let area = self.state.render_area;
        let (c0_aliased, ds_aliased) = self.packed_attachment_aliasing();
        if self.state.active_color_count > 0
            && self.state.active_colors[0].samples > 1
            && is_cached_color_32_format(self.state.active_colors[0].format)
        {
            let c0_att = &self.state.active_colors[0];
            if c0_aliased {
                self.shared.graphics_arena.color_packed.reset_area(
                    area,
                    c0_att.width,
                    c0_att.height,
                    0,
                );
                self.shared
                    .graphics_arena
                    .color_packed
                    .invalidate_ptr(c0_att.ptr);
            } else {
                let c0_packed_init = !is_resuming
                    && p.view_mask == 0
                    && fb_layers == 1
                    && (p.color_load_ops[0] == sys::VK_ATTACHMENT_LOAD_OP_CLEAR as u32
                        || p.color_load_ops[0] == sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE as u32);
                let c0_preserve = p.view_mask == 0
                    && fb_layers == 1
                    && (is_resuming
                        || p.color_load_ops[0] == sys::VK_ATTACHMENT_LOAD_OP_LOAD as u32)
                    && self
                        .shared
                        .graphics_arena
                        .color_packed
                        .matches_owner(c0_att, area, cur_ep);
                if c0_packed_init {
                    self.shared.graphics_arena.color_packed.reset_area(
                        area,
                        c0_att.width,
                        c0_att.height,
                        u64::MAX,
                    );
                    self.shared
                        .graphics_arena
                        .color_packed
                        .set_owner(c0_att, area, cur_ep);
                } else if !c0_preserve {
                    self.shared.graphics_arena.color_packed.reset_area(
                        area,
                        c0_att.width,
                        c0_att.height,
                        0,
                    );
                    if p.view_mask == 0 && fb_layers == 1 {
                        self.shared
                            .graphics_arena
                            .color_packed
                            .set_owner(c0_att, area, cur_ep);
                    } else {
                        self.shared.graphics_arena.color_packed.invalidate_all();
                    }
                }
            }
        }
        for i in 0..self.state.active_color_count {
            let att = &self.state.active_colors[i];
            if att.samples > 1 && (i > 0 || !is_cached_color_32_format(att.format)) {
                if self.state.active_color_count > 0
                    && !att.ptr.is_null()
                    && att.ptr == self.state.active_colors[0].ptr
                {
                    self.shared
                        .graphics_arena
                        .color_packed
                        .reset_area(area, att.width, att.height, 0);
                }
                self.shared
                    .graphics_arena
                    .color_packed
                    .invalidate_ptr(att.ptr);
            }
        }
        if !self.state.active_depth.ptr.is_null() && self.state.active_depth.samples > 1 {
            let ds_att = &self.state.active_depth;
            if ds_aliased {
                self.shared.graphics_arena.depth_packed.reset_area(
                    area,
                    ds_att.width,
                    ds_att.height,
                    0,
                );
                self.shared
                    .graphics_arena
                    .depth_packed
                    .invalidate_ptr(ds_att.ptr);
            } else {
                let eff_d_load = if self.state.active_depth_enabled {
                    p.depth_load_op
                } else {
                    sys::VK_ATTACHMENT_LOAD_OP_LOAD as u32
                };
                let eff_s_load = if self.state.active_stencil_enabled {
                    p.stencil_load_op
                } else {
                    sys::VK_ATTACHMENT_LOAD_OP_LOAD as u32
                };
                let ds_packed_init = !is_resuming
                    && p.view_mask == 0
                    && fb_layers == 1
                    && (!format_has_depth(ds_att.format)
                        || eff_d_load == sys::VK_ATTACHMENT_LOAD_OP_CLEAR as u32
                        || eff_d_load == sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE as u32)
                    && (!format_has_stencil(ds_att.format)
                        || eff_s_load == sys::VK_ATTACHMENT_LOAD_OP_CLEAR as u32
                        || eff_s_load == sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE as u32);
                let ds_preserve = p.view_mask == 0
                    && fb_layers == 1
                    && (is_resuming
                        || ((!format_has_depth(ds_att.format)
                            || eff_d_load == sys::VK_ATTACHMENT_LOAD_OP_LOAD as u32)
                            && (!format_has_stencil(ds_att.format)
                                || eff_s_load == sys::VK_ATTACHMENT_LOAD_OP_LOAD as u32
                                || eff_s_load == sys::VK_ATTACHMENT_LOAD_OP_CLEAR as u32)))
                    && self
                        .shared
                        .graphics_arena
                        .depth_packed
                        .matches_owner(ds_att, area, cur_ep);
                if ds_packed_init {
                    self.shared.graphics_arena.depth_packed.reset_area(
                        area,
                        ds_att.width,
                        ds_att.height,
                        u64::MAX,
                    );
                    self.shared
                        .graphics_arena
                        .depth_packed
                        .set_owner(ds_att, area, cur_ep);
                } else if !ds_preserve {
                    self.shared.graphics_arena.depth_packed.reset_area(
                        area,
                        ds_att.width,
                        ds_att.height,
                        0,
                    );
                    if p.view_mask == 0 && fb_layers == 1 {
                        self.shared
                            .graphics_arena
                            .depth_packed
                            .set_owner(ds_att, area, cur_ep);
                    } else {
                        self.shared.graphics_arena.depth_packed.invalidate_all();
                    }
                }
            }
        }

        for i in 0..self.state.active_color_count {
            if !is_resuming
                && p.color_image_views[i] != 0
                && p.color_load_ops[i] == sys::VK_ATTACHMENT_LOAD_OP_CLEAR as u32
                && !self.is_multiplane_or_external_view(GenHandle(p.color_image_views[i]))
            {
                let deferred = p.view_mask == 0
                    && fb_layers == 1
                    && i == 0
                    && !c0_aliased
                    && unsafe {
                        self.shared.graphics_arena.fast_clear.try_arm_color(
                            &self.state.active_colors[0],
                            self.state.render_area,
                            p.clear_colors[0],
                        )
                    };
                let att = self.state.active_colors[i];
                #[cfg(feature = "workload-hist")]
                if !att.ptr.is_null() {
                    let bounds = self.state.render_area.intersect(PixelRect {
                        min_x: 0,
                        min_y: 0,
                        max_x: att.width as i32,
                        max_y: att.height as i32,
                    });
                    let px = ((bounds.max_x - bounds.min_x).max(0) as u64)
                        * ((bounds.max_y - bounds.min_y).max(0) as u64);
                    vrooom_jit::hist::record_fb_op(
                        vrooom_jit::hist::FbOpKind::ClearColor,
                        if deferred {
                            vrooom_jit::hist::FbPath::FastClearArm
                        } else {
                            vrooom_jit::hist::FbPath::EagerClearPar
                        },
                        att.format,
                        att.samples.max(1),
                        1,
                        self.state.active_has_uncached_rt,
                        deferred,
                        1,
                        px,
                    );
                }
                if !deferred && !att.ptr.is_null() {
                    let bounds = self.state.render_area.intersect(PixelRect {
                        min_x: 0,
                        min_y: 0,
                        max_x: att.width as i32,
                        max_y: att.height as i32,
                    });
                    if !bounds.is_empty() {
                        for l in 0..fb_layers {
                            if p.view_mask != 0
                                && (p.view_mask & (1u32.checked_shl(l).unwrap_or(0))) == 0
                            {
                                continue;
                            }
                            let layer_att = offset_attachment_layer(&att, l);
                            self.dispatch_parallel_transfer(
                                TransferTask::ClearColor {
                                    att: layer_att,
                                    area: bounds,
                                    rgba: p.clear_colors[i],
                                },
                                bounds,
                            );
                        }
                    }
                }
            }
        }
        if has_ds_view {
            let clear_d = !is_resuming
                && p.has_depth != 0
                && p.depth_load_op == sys::VK_ATTACHMENT_LOAD_OP_CLEAR as u32;
            let clear_s = !is_resuming
                && p.has_stencil != 0
                && p.stencil_load_op == sys::VK_ATTACHMENT_LOAD_OP_CLEAR as u32;
            if clear_d || clear_s {
                let clear_s_eff = clear_s
                    || (clear_d
                        && p.has_stencil != 0
                        && p.stencil_load_op == sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE as u32);
                let cs_eff = if clear_s { p.clear_stencil } else { 0 };
                let deferred = p.view_mask == 0
                    && fb_layers == 1
                    && !ds_aliased
                    && unsafe {
                        self.shared.graphics_arena.fast_clear.try_arm_depth(
                            &self.state.active_depth,
                            self.state.render_area,
                            clear_d,
                            p.clear_depth,
                            clear_s_eff,
                            cs_eff,
                        )
                    };
                let att = self.state.active_depth;
                let bounds = if !att.ptr.is_null() {
                    self.state.render_area.intersect(PixelRect {
                        min_x: 0,
                        min_y: 0,
                        max_x: att.width as i32,
                        max_y: att.height as i32,
                    })
                } else {
                    PixelRect::default()
                };
                let stencil_track_ok = clear_s_eff
                    && format_has_stencil(att.format)
                    && p.view_mask == 0
                    && fb_layers == 1
                    && !ds_aliased
                    && !bounds.is_empty()
                    && bounds.min_x >= 0
                    && bounds.min_y >= 0
                    && bounds.max_x <= 8192
                    && bounds.max_y <= 8192;
                #[cfg(feature = "workload-hist")]
                let mut ds_hist_path = if deferred {
                    vrooom_jit::hist::FbPath::FastClearArm
                } else {
                    vrooom_jit::hist::FbPath::EagerClearPar
                };
                if deferred {
                    if stencil_track_ok {
                        unsafe {
                            self.shared.graphics_arena.stencil_dirty.reset_clean(
                                &att,
                                bounds,
                                (cs_eff & 0xFF) as u8,
                                cur_ep,
                            );
                        }
                    } else if clear_s_eff {
                        self.shared
                            .graphics_arena
                            .stencil_dirty
                            .invalidate_ptr(att.ptr);
                    }
                } else if !att.ptr.is_null() && !bounds.is_empty() {
                    if !clear_d
                        && stencil_track_ok
                        && self
                            .shared
                            .graphics_arena
                            .stencil_dirty
                            .matches_clean_clear(&att, bounds, (cs_eff & 0xFF) as u8, cur_ep)
                    {
                        let any_dirty = unsafe {
                            self.shared
                                .graphics_arena
                                .stencil_dirty
                                .has_any_dirty_in_area(bounds)
                        };
                        if any_dirty {
                            self.dispatch_parallel_transfer(
                                TransferTask::ClearStencilDirtyTiles {
                                    att,
                                    area: bounds,
                                    stencil: cs_eff,
                                },
                                bounds,
                            );
                            unsafe {
                                self.shared.graphics_arena.stencil_dirty.reset_clean(
                                    &att,
                                    bounds,
                                    (cs_eff & 0xFF) as u8,
                                    cur_ep,
                                );
                            }
                            #[cfg(feature = "workload-hist")]
                            {
                                ds_hist_path = vrooom_jit::hist::FbPath::DirtyClearPar;
                            }
                        } else {
                            #[cfg(feature = "workload-hist")]
                            {
                                ds_hist_path = vrooom_jit::hist::FbPath::StencilSkip;
                            }
                        }
                    } else {
                        for l in 0..fb_layers {
                            if p.view_mask != 0
                                && (p.view_mask & (1u32.checked_shl(l).unwrap_or(0))) == 0
                            {
                                continue;
                            }
                            let layer_att = offset_attachment_layer(&att, l);
                            self.dispatch_parallel_transfer(
                                TransferTask::ClearDepthStencil {
                                    att: layer_att,
                                    area: bounds,
                                    clear_depth: clear_d,
                                    depth: p.clear_depth,
                                    clear_stencil: clear_s_eff,
                                    stencil: cs_eff,
                                },
                                bounds,
                            );
                        }
                        if stencil_track_ok {
                            unsafe {
                                self.shared.graphics_arena.stencil_dirty.reset_clean(
                                    &att,
                                    bounds,
                                    (cs_eff & 0xFF) as u8,
                                    cur_ep,
                                );
                            }
                        } else if clear_s_eff
                            || p.stencil_load_op == sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE as u32
                        {
                            self.shared
                                .graphics_arena
                                .stencil_dirty
                                .invalidate_ptr(att.ptr);
                        }
                    }
                }
                #[cfg(feature = "workload-hist")]
                if !att.ptr.is_null() {
                    let px = ((bounds.max_x - bounds.min_x).max(0) as u64)
                        * ((bounds.max_y - bounds.min_y).max(0) as u64);
                    let aspect_mode = match (clear_d, clear_s_eff) {
                        (true, true) => 4,
                        (true, false) => 2,
                        (false, true) => 3,
                        _ => 0,
                    };
                    vrooom_jit::hist::record_fb_op(
                        vrooom_jit::hist::FbOpKind::ClearDs,
                        ds_hist_path,
                        att.format,
                        att.samples.max(1),
                        aspect_mode,
                        self.state.active_has_uncached_rt,
                        ds_hist_path.is_fast(),
                        1,
                        px,
                    );
                }
            } else if !is_resuming
                && self.state.active_stencil_enabled
                && p.stencil_load_op == sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE as u32
            {
                self.shared
                    .graphics_arena
                    .stencil_dirty
                    .invalidate_ptr(self.state.active_depth.ptr);
            }
            if ds_aliased {
                self.shared.graphics_arena.hiz.reset_area(
                    self.state.render_area,
                    f32::NEG_INFINITY,
                    f32::INFINITY,
                );
                self.shared.graphics_arena.hiz.invalidate_all();
            } else if clear_d {
                let (zlo, zhi) = Self::hiz_clear_bounds(p.clear_depth);
                self.shared
                    .graphics_arena
                    .hiz
                    .reset_area(self.state.render_area, zlo, zhi);
                if p.view_mask == 0 && fb_layers == 1 && !self.state.active_depth.ptr.is_null() {
                    self.shared.graphics_arena.hiz.set_owner(
                        &self.state.active_depth,
                        self.state.render_area,
                        cur_ep,
                    );
                } else {
                    self.shared.graphics_arena.hiz.invalidate_all();
                }
            } else if p.view_mask == 0
                && fb_layers == 1
                && (is_resuming
                    || !self.state.active_depth_enabled
                    || p.depth_load_op == sys::VK_ATTACHMENT_LOAD_OP_LOAD as u32)
                && self.shared.graphics_arena.hiz.matches_owner(
                    &self.state.active_depth,
                    self.state.render_area,
                    cur_ep,
                )
            {
                // Preserve valid Hi-Z across resuming / LOAD_OP_LOAD / stencil-only dynamic rendering!
            } else {
                self.shared.graphics_arena.hiz.reset_area(
                    self.state.render_area,
                    f32::NEG_INFINITY,
                    f32::INFINITY,
                );
                if p.view_mask == 0 && fb_layers == 1 && !self.state.active_depth.ptr.is_null() {
                    self.shared.graphics_arena.hiz.set_owner(
                        &self.state.active_depth,
                        self.state.render_area,
                        cur_ep,
                    );
                } else {
                    self.shared.graphics_arena.hiz.invalidate_all();
                }
            }
        }
        for i in 0..self.state.active_color_count {
            self.shared
                .graphics_arena
                .subpass_dirty
                .invalidate_ptr(self.state.active_colors[i].ptr);
            self.shared
                .graphics_arena
                .stencil_dirty
                .invalidate_ptr(self.state.active_colors[i].ptr);
        }
        self.state.active_subpass_inputs_use_dirty_mask = false;
        self.shared.graphics_arena.screen_cache.clear_overflow();
        self.state.active_color0_direct_resolve_ok = self.compute_direct_resolve_c0_ok();
        self.shared.graphics_arena.screen_cache.set_pass_active(
            self.state.active_color0_direct_resolve_ok || self.state.active_has_uncached_rt,
        );
    }

    pub(super) fn alloc_clear_slot(&mut self) -> u32 {
        if let Some(idx) = self
            .shared
            .graphics_arena
            .clear_pool
            .alloc_local(CP_WORKER_ID)
        {
            return idx;
        }
        if self.state.cp_dirty_count > 0 {
            self.flush_pending_rast();
        }
        self.shared.graphics_arena.flush_worker_caches(CP_WORKER_ID);
        let mut stalls = 0u32;
        loop {
            if let Some(idx) = self
                .shared
                .graphics_arena
                .clear_pool
                .alloc_local(CP_WORKER_ID)
            {
                return idx;
            }
            if stalls == 0 || (stalls & 63) == 0 {
                self.shared.scheduler.wake_all();
            }
            stalls = stalls.wrapping_add(1);
            if stalls < 64 {
                core::hint::spin_loop();
            } else if stalls < 512 || !self.shared.graphics_arena.run_one_supertile(CP_WORKER_ID) {
                thread::yield_now();
            }
        }
    }

    pub(super) fn try_in_band_clear_attachments(&mut self, p: &CmdClearAttachmentsPayload) -> bool {
        let has_pending_work = self.state.gpu_work_dirty
            || self.state.cp_dirty_count > 0
            || self.state.cp_published_since_wake > 0
            || self.shared.graphics_arena.screen_cache.has_dirty();
        if !has_pending_work {
            return false;
        }
        if self.state.active_view_mask != 0 || self.state.active_fb_layers != 1 {
            return false;
        }
        let att_n = (p.attachment_count as usize).min(p.attachments.len());
        let rect_n = (p.rect_count as usize).min(p.rects.len());
        if att_n == 0 || rect_n == 0 {
            return true;
        }
        // Verify every (rect, attachment) pair is single-layer 1x non-aliased and cache-supported.
        for ri in 0..rect_n {
            if p.rect_layers[ri][0] != 0 || p.rect_layers[ri][1].max(1) != 1 {
                return false;
            }
        }
        for ai in 0..att_n {
            let entry = &p.attachments[ai];
            let do_c = (entry.aspect_mask & sys::VK_IMAGE_ASPECT_COLOR_BIT) != 0;
            let do_ds = (entry.aspect_mask
                & (sys::VK_IMAGE_ASPECT_DEPTH_BIT | sys::VK_IMAGE_ASPECT_STENCIL_BIT))
                != 0;
            if do_c {
                let loc = entry.color_attachment as usize;
                if loc < self.state.active_color_count {
                    let att = &self.state.active_colors[loc];
                    if !att.ptr.is_null() {
                        if att.samples > 1
                            || loc >= crate::graphics::MAX_CACHED_COLOR_SLOTS
                            || crate::rop::cached_color_tile_layout(att.format, 1).is_none()
                            || self
                                .shared
                                .graphics_arena
                                .subpass_dirty
                                .has_tracked_ptr(att.ptr)
                        {
                            return false;
                        }
                        let aliased = (0..self.state.active_color_count)
                            .any(|j| j != loc && self.state.active_colors[j].ptr == att.ptr)
                            || self.state.active_depth.ptr == att.ptr;
                        if aliased {
                            return false;
                        }
                    }
                }
            }
            if do_ds && !self.state.active_depth.ptr.is_null() {
                let att = &self.state.active_depth;
                if att.samples > 1
                    || crate::depth_stencil::cached_depth_tile_layout(att.format, 1).is_none()
                {
                    return false;
                }
                let d_aliased = (0..self.state.active_color_count)
                    .any(|j| self.state.active_colors[j].ptr == att.ptr);
                if d_aliased {
                    return false;
                }
            }
        }

        let st_px = self.shared.graphics_arena.st_size.px();
        let st_shift = self.shared.graphics_arena.st_size.px_shift();
        let st_grid = self.shared.graphics_arena.st_size.grid_dim() as i32;

        for ri in 0..rect_n {
            let r = p.rects[ri];
            let rect = PixelRect {
                min_x: r[0],
                min_y: r[1],
                max_x: r[0].saturating_add(r[2].max(0)),
                max_y: r[1].saturating_add(r[3].max(0)),
            }
            .intersect(self.state.render_area);
            if rect.is_empty() {
                continue;
            }
            for ai in 0..att_n {
                let entry = &p.attachments[ai];
                if (entry.aspect_mask & sys::VK_IMAGE_ASPECT_COLOR_BIT) != 0 {
                    let loc = entry.color_attachment as usize;
                    if loc < self.state.active_color_count {
                        let att = self.state.active_colors[loc];
                        if !att.ptr.is_null() {
                            let bounds = rect.intersect(PixelRect {
                                min_x: 0,
                                min_y: 0,
                                max_x: att.width as i32,
                                max_y: att.height as i32,
                            });
                            if !bounds.is_empty() {
                                let stx0 = (bounds.min_x >> st_shift).clamp(0, st_grid);
                                let sty0 = (bounds.min_y >> st_shift).clamp(0, st_grid);
                                let stx1 =
                                    ((bounds.max_x + (st_px - 1)) >> st_shift).clamp(0, st_grid);
                                let sty1 =
                                    ((bounds.max_y + (st_px - 1)) >> st_shift).clamp(0, st_grid);
                                let n_st =
                                    ((stx1 - stx0).max(0) as u32) * ((sty1 - sty0).max(0) as u32);
                                if n_st > 0 {
                                    let slot = self.alloc_clear_slot();
                                    unsafe {
                                        let c = self.shared.graphics_arena.clear_pool.get_mut(slot);
                                        c.rect = bounds;
                                        c.att = att;
                                        c.aspect_mask = sys::VK_IMAGE_ASPECT_COLOR_BIT;
                                        c.color_slot = loc as u8;
                                        c.clear_color = entry.clear_color;
                                        c.refcount.store(n_st, Ordering::Release);
                                    }
                                    for sty in sty0..sty1 {
                                        for stx in stx0..stx1 {
                                            let st_idx = morton_st_idx(stx as u32, sty as u32);
                                            self.append_to_supertile(
                                                st_idx,
                                                crate::graphics::IN_BAND_CLEAR_TRI_IDX,
                                                slot,
                                            );
                                        }
                                    }
                                    self.state.gpu_work_dirty = true;
                                }
                            }
                        }
                    }
                }
                let mut ds_mask = entry.aspect_mask
                    & (sys::VK_IMAGE_ASPECT_DEPTH_BIT | sys::VK_IMAGE_ASPECT_STENCIL_BIT);
                if !self.state.active_depth_enabled
                    || !format_has_depth(self.state.active_depth.format)
                {
                    ds_mask &= !sys::VK_IMAGE_ASPECT_DEPTH_BIT;
                }
                if !self.state.active_stencil_enabled
                    || !format_has_stencil(self.state.active_depth.format)
                {
                    ds_mask &= !sys::VK_IMAGE_ASPECT_STENCIL_BIT;
                }
                if ds_mask != 0 && !self.state.active_depth.ptr.is_null() {
                    let att = self.state.active_depth;
                    let bounds = rect.intersect(PixelRect {
                        min_x: 0,
                        min_y: 0,
                        max_x: att.width as i32,
                        max_y: att.height as i32,
                    });
                    if !bounds.is_empty() {
                        let stx0 = (bounds.min_x >> st_shift).clamp(0, st_grid);
                        let sty0 = (bounds.min_y >> st_shift).clamp(0, st_grid);
                        let stx1 = ((bounds.max_x + (st_px - 1)) >> st_shift).clamp(0, st_grid);
                        let sty1 = ((bounds.max_y + (st_px - 1)) >> st_shift).clamp(0, st_grid);
                        let n_st = ((stx1 - stx0).max(0) as u32) * ((sty1 - sty0).max(0) as u32);
                        if n_st > 0 {
                            let slot = self.alloc_clear_slot();
                            unsafe {
                                let c = self.shared.graphics_arena.clear_pool.get_mut(slot);
                                c.rect = bounds;
                                c.att = att;
                                c.aspect_mask = ds_mask;
                                c.clear_depth = entry.clear_depth;
                                c.clear_stencil = (entry.clear_stencil & 0xFF) as u8;
                                c.refcount.store(n_st, Ordering::Release);
                            }
                            for sty in sty0..sty1 {
                                for stx in stx0..stx1 {
                                    let st_idx = morton_st_idx(stx as u32, sty as u32);
                                    self.append_to_supertile(
                                        st_idx,
                                        crate::graphics::IN_BAND_CLEAR_TRI_IDX,
                                        slot,
                                    );
                                }
                            }
                            self.state.gpu_work_dirty = true;
                        }
                    }
                }
            }
        }
        true
    }

    pub(super) fn clear_attachments(&mut self, p: CmdClearAttachmentsPayload) {
        if self.try_in_band_clear_attachments(&p) {
            return;
        }
        self.flush_and_wait_idle();
        let att_n = (p.attachment_count as usize).min(p.attachments.len());
        let rect_n = (p.rect_count as usize).min(p.rects.len());
        for ri in 0..rect_n {
            let r = p.rects[ri];
            let rect = PixelRect {
                min_x: r[0],
                min_y: r[1],
                max_x: r[0].saturating_add(r[2].max(0)),
                max_y: r[1].saturating_add(r[3].max(0)),
            }
            .intersect(self.state.render_area);
            if rect.is_empty() {
                continue;
            }
            let vm = self.state.active_view_mask;
            let base_layer = if vm != 0 { 0 } else { p.rect_layers[ri][0] };
            let layer_cnt = if vm != 0 {
                self.state.active_fb_layers.max(1)
            } else {
                p.rect_layers[ri][1].max(1)
            };
            let is_single_layer0 =
                vm == 0 && self.state.active_fb_layers == 1 && base_layer == 0 && layer_cnt == 1;
            for ai in 0..att_n {
                let entry = &p.attachments[ai];
                if (entry.aspect_mask & sys::VK_IMAGE_ASPECT_COLOR_BIT) != 0 {
                    let loc = entry.color_attachment as usize;
                    if loc < self.state.active_color_count {
                        let att = &self.state.active_colors[loc];
                        if loc > 0 && att.samples > 1 {
                            self.shared
                                .graphics_arena
                                .color_packed
                                .invalidate_ptr(att.ptr);
                        }
                        self.shared
                            .graphics_arena
                            .subpass_dirty
                            .invalidate_ptr(att.ptr);
                        let c0_aliased = loc == 0
                            && !att.ptr.is_null()
                            && ((1..self.state.active_color_count)
                                .any(|j| self.state.active_colors[j].ptr == att.ptr)
                                || self.state.active_depth.ptr == att.ptr);
                        let deferred = is_single_layer0
                            && loc == 0
                            && !c0_aliased
                            && unsafe {
                                self.shared.graphics_arena.fast_clear.try_arm_color(
                                    att,
                                    rect,
                                    entry.clear_color,
                                )
                            };
                        if !deferred {
                            if loc == 0
                                && base_layer == 0
                                && self.shared.graphics_arena.fast_clear.color.is_active()
                            {
                                unsafe {
                                    self.shared.graphics_arena.fast_clear.color.resolve();
                                }
                            }
                            if loc == 0
                                && is_single_layer0
                                && att.samples > 1
                                && is_cached_color_32_format(att.format)
                            {
                                let cur_ep = self.shared.graphics_arena.current_track_epoch();
                                let tile_aligned = (rect.min_x & 7) == 0
                                    && (rect.min_y & 7) == 0
                                    && ((rect.max_x & 7) == 0 || rect.max_x >= att.width as i32)
                                    && ((rect.max_y & 7) == 0 || rect.max_y >= att.height as i32);
                                if !tile_aligned
                                    && self.state.active_color0_discard_on_end
                                    && self.shared.graphics_arena.color_packed.matches_owner(
                                        att,
                                        self.state.render_area,
                                        cur_ep,
                                    )
                                {
                                    unsafe {
                                        replicate_packed_tiles_msaa4(
                                            att,
                                            rect,
                                            &self.shared.graphics_arena.color_packed,
                                        );
                                    }
                                }
                                if self.shared.graphics_arena.color_packed.matches_owner(
                                    att,
                                    self.state.render_area,
                                    cur_ep,
                                ) {
                                    self.shared.graphics_arena.color_packed.reset_area(
                                        rect,
                                        att.width,
                                        att.height,
                                        if tile_aligned { u64::MAX } else { 0 },
                                    );
                                }
                            }
                            let end_layer = base_layer
                                .saturating_add(layer_cnt)
                                .min(self.state.active_fb_layers.max(1));
                            let bounds = rect.intersect(PixelRect {
                                min_x: 0,
                                min_y: 0,
                                max_x: att.width as i32,
                                max_y: att.height as i32,
                            });
                            if !bounds.is_empty() {
                                for l in base_layer..end_layer {
                                    if vm != 0 && (vm & (1u32.checked_shl(l).unwrap_or(0))) == 0 {
                                        continue;
                                    }
                                    let layer_att = offset_attachment_layer(att, l);
                                    self.dispatch_parallel_transfer(
                                        TransferTask::ClearColor {
                                            att: layer_att,
                                            area: bounds,
                                            rgba: entry.clear_color,
                                        },
                                        bounds,
                                    );
                                }
                            }
                        } else if loc == 0
                            && att.samples > 1
                            && is_cached_color_32_format(att.format)
                            && self.shared.graphics_arena.color_packed.matches_owner(
                                att,
                                self.state.render_area,
                                self.shared.graphics_arena.current_track_epoch(),
                            )
                        {
                            self.shared.graphics_arena.color_packed.reset_area(
                                rect,
                                att.width,
                                att.height,
                                u64::MAX,
                            );
                        }
                    }
                }
                let do_d = (entry.aspect_mask & sys::VK_IMAGE_ASPECT_DEPTH_BIT) != 0
                    && self.state.active_depth_enabled
                    && format_has_depth(self.state.active_depth.format);
                let do_s = (entry.aspect_mask & sys::VK_IMAGE_ASPECT_STENCIL_BIT) != 0
                    && self.state.active_stencil_enabled
                    && format_has_stencil(self.state.active_depth.format);
                if (do_d || do_s) && !self.state.active_depth.ptr.is_null() {
                    let d_ptr = self.state.active_depth.ptr;
                    if do_s {
                        self.shared
                            .graphics_arena
                            .stencil_dirty
                            .invalidate_ptr(d_ptr);
                    }
                    let d_aliased = (0..self.state.active_color_count)
                        .any(|j| self.state.active_colors[j].ptr == d_ptr);
                    let deferred = is_single_layer0
                        && !d_aliased
                        && unsafe {
                            self.shared.graphics_arena.fast_clear.try_arm_depth(
                                &self.state.active_depth,
                                rect,
                                do_d,
                                entry.clear_depth,
                                do_s,
                                entry.clear_stencil,
                            )
                        };
                    if !deferred {
                        if base_layer == 0
                            && self.shared.graphics_arena.fast_clear.depth.is_active()
                        {
                            unsafe {
                                self.shared.graphics_arena.fast_clear.depth.resolve();
                            }
                        }
                        if is_single_layer0 && self.state.active_depth.samples > 1 {
                            let cur_ep = self.shared.graphics_arena.current_track_epoch();
                            let full_aspects = (!format_has_depth(self.state.active_depth.format)
                                || do_d)
                                && (!format_has_stencil(self.state.active_depth.format) || do_s);
                            let tile_aligned = full_aspects
                                && (rect.min_x & 7) == 0
                                && (rect.min_y & 7) == 0
                                && ((rect.max_x & 7) == 0
                                    || rect.max_x >= self.state.active_depth.width as i32)
                                && ((rect.max_y & 7) == 0
                                    || rect.max_y >= self.state.active_depth.height as i32);
                            let owns_dp = self.shared.graphics_arena.depth_packed.matches_owner(
                                &self.state.active_depth,
                                self.state.render_area,
                                cur_ep,
                            );
                            if !tile_aligned && self.state.active_depth_discard_on_end && owns_dp {
                                unsafe {
                                    replicate_packed_tiles_msaa4(
                                        &self.state.active_depth,
                                        rect,
                                        &self.shared.graphics_arena.depth_packed,
                                    );
                                }
                            }
                            if owns_dp {
                                self.shared.graphics_arena.depth_packed.reset_area(
                                    rect,
                                    self.state.active_depth.width,
                                    self.state.active_depth.height,
                                    if tile_aligned { u64::MAX } else { 0 },
                                );
                            }
                        }
                        let end_layer = base_layer
                            .saturating_add(layer_cnt)
                            .min(self.state.active_fb_layers.max(1));
                        let bounds = rect.intersect(PixelRect {
                            min_x: 0,
                            min_y: 0,
                            max_x: self.state.active_depth.width as i32,
                            max_y: self.state.active_depth.height as i32,
                        });
                        if !bounds.is_empty() {
                            for l in base_layer..end_layer {
                                if vm != 0 && (vm & (1u32.checked_shl(l).unwrap_or(0))) == 0 {
                                    continue;
                                }
                                let layer_att =
                                    offset_attachment_layer(&self.state.active_depth, l);
                                self.dispatch_parallel_transfer(
                                    TransferTask::ClearDepthStencil {
                                        att: layer_att,
                                        area: bounds,
                                        clear_depth: do_d,
                                        depth: entry.clear_depth,
                                        clear_stencil: do_s,
                                        stencil: entry.clear_stencil,
                                    },
                                    bounds,
                                );
                            }
                        }
                    } else if self.state.active_depth.samples > 1
                        && self.shared.graphics_arena.depth_packed.matches_owner(
                            &self.state.active_depth,
                            self.state.render_area,
                            self.shared.graphics_arena.current_track_epoch(),
                        )
                    {
                        self.shared.graphics_arena.depth_packed.reset_area(
                            rect,
                            self.state.active_depth.width,
                            self.state.active_depth.height,
                            u64::MAX,
                        );
                    }
                    if do_d {
                        // Reset Hi-Z conservatively to [0, 1] for partial-tile clears so no
                        // untouched neighbor pixels in a shared 8x8 tile can ever false-reject!
                        let tile_aligned = (rect.min_x & 7) == 0
                            && (rect.min_y & 7) == 0
                            && ((rect.max_x & 7) == 0
                                || rect.max_x >= self.state.active_depth.width as i32)
                            && ((rect.max_y & 7) == 0
                                || rect.max_y >= self.state.active_depth.height as i32);
                        if tile_aligned {
                            let (zlo, zhi) = Self::hiz_clear_bounds(entry.clear_depth);
                            self.shared.graphics_arena.hiz.reset_area(rect, zlo, zhi);
                        } else {
                            self.shared.graphics_arena.hiz.reset_area(
                                rect,
                                f32::NEG_INFINITY,
                                f32::INFINITY,
                            );
                        }
                    }
                }
            }
        }
    }
}
