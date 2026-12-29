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

//! Command Processor geometry shader execution, transform feedback, indirect draws,
//! and compute dispatch.

use super::cp_draw::read_index_val;
use super::*;

/// Resolved array of up to `MAX_VIEWPORTS` (16) viewports and intersected scissor/render-area
/// clip rects for one draw call.
#[derive(Copy, Clone)]
pub(super) struct ActiveViewports {
    pub(super) viewports: [Viewport; MAX_VIEWPORTS],
    pub(super) clip_rects: [PixelRect; MAX_VIEWPORTS],
    pub(super) count: usize,
}

impl ActiveViewports {
    #[inline(always)]
    pub(super) fn get(&self, vp_idx: u32) -> (&Viewport, PixelRect) {
        let i = if (vp_idx as usize) < self.count {
            vp_idx as usize
        } else {
            0
        };
        (&self.viewports[i], self.clip_rects[i])
    }

    #[inline(always)]
    pub(super) fn all_empty(&self) -> bool {
        !(0..self.count).any(|i| !self.clip_rects[i].is_empty())
    }
}

impl CpTokenSink<'_> {
    /// Populate a `GraphicsDrawState` ring slot in-place for a specific framebuffer `layer`
    /// (`layer == 0` uses the base attachment pointers; `layer > 0` offsets every color/depth
    /// attachment by `layer * layer_stride`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn acquire_layer_state_slot(
        &mut self,
        layer: u32,
        layer_slots: &mut [usize; 64],
        extra_layer_slots: &mut HashMap<u32, usize>,
        pipe: &Arc<GraphicsPipelineState>,
        eff_blend_constants: [f32; 4],
        eff_depth_test: bool,
        eff_depth_write: bool,
        eff_depth_cmp: sys::VkCompareOp,
        eff_stencil_test: bool,
        eff_stencil_front: StencilFaceState,
        eff_stencil_back: StencilFaceState,
        active_vps: &ActiveViewports,
        wave_width: u32,
        is_line_draw: bool,
    ) -> usize {
        if (layer as usize) < layer_slots.len() {
            let cached = layer_slots[layer as usize];
            if cached != usize::MAX {
                return cached;
            }
        } else if let Some(&cached) = extra_layer_slots.get(&layer) {
            return cached;
        }

        if self.state.next_gfx_state_slot >= GRAPHICS_STATE_RING_CAP {
            self.flush_and_wait_idle();
            if self.state.gfx_has_desc_refs {
                unsafe {
                    self.shared
                        .graphics_arena
                        .clear_desc_refs_prefix(self.state.gfx_desc_ref_hwm);
                }
                self.state.gfx_has_desc_refs = false;
                self.state.gfx_desc_ref_hwm = 0;
            }
            self.state.next_gfx_state_slot = 0;
            self.invalidate_gfx_state_slot();
            layer_slots.fill(usize::MAX);
            extra_layer_slots.clear();
        }
        let slot = self.state.next_gfx_state_slot;
        self.state.next_gfx_state_slot += 1;

        let eff_color_locs = self
            .state
            .dynamic_color_att_locations
            .or(pipe.color_attachment_locations);
        let non_identity_locs = eff_color_locs.is_some_and(|locs| {
            let cnt = self.state.active_color_count.min(MAX_COLOR_ATTACHMENTS);
            (0..cnt).any(|i| locs[i] != i as u32)
        });
        let dm = pipe.dynamic_state_mask;
        let eff_stipple_enable = is_line_draw
            && if (dm & DYN_LINE_STIPPLE_ENABLE_EXT) != 0 {
                self.state
                    .dynamic_line_stipple_enable
                    .unwrap_or(pipe.stippled_line_enable)
            } else {
                pipe.stippled_line_enable
            };
        let (eff_stipple_factor, eff_stipple_pattern) = if (dm & DYN_LINE_STIPPLE) != 0 {
            self.state
                .dynamic_line_stipple
                .unwrap_or((pipe.line_stipple_factor, pipe.line_stipple_pattern))
        } else {
            (pipe.line_stipple_factor, pipe.line_stipple_pattern)
        };

        let eff_blends = self.effective_color_blends(pipe);
        let eff_multisample = self.effective_multisample(pipe);

        unsafe {
            let dst_state = self.shared.graphics_arena.state_mut(slot);
            dst_state.pipeline = Some(Arc::clone(pipe));
            let has_refs = if pipe.is_descriptor_buffer {
                let db_refs = self.populate_db_descriptor_table(
                    &self.state.gfx_db_sets,
                    &self.state.gfx_db_embedded,
                    &pipe.db_immutable_samplers,
                    &mut dst_state.descriptors,
                    &mut dst_state.db_embedded_refs,
                );
                let push_refs = if self.state.push_desc_mask_gfx != 0 {
                    const EMPTY_SETS: [GenHandle; MAX_DESCRIPTOR_SETS] =
                        [GenHandle::NULL; MAX_DESCRIPTOR_SETS];
                    self.populate_descriptor_table(
                        &EMPTY_SETS,
                        &self.state.bound_graphics_dyn_offsets,
                        self.state.push_desc_mask_gfx,
                        &self.state.push_desc_gfx,
                        &mut dst_state.descriptors,
                        &mut dst_state.populated_buf_masks,
                        &mut dst_state.populated_img_masks,
                        &mut dst_state.populated_samp_masks,
                        &mut dst_state.ext_desc_refs,
                        &mut dst_state.ext_dyn_page0,
                        &mut dst_state.inline_ubo_refs,
                    )
                } else {
                    clear_populated_traditional_descriptors(
                        &mut dst_state.descriptors,
                        &mut dst_state.populated_buf_masks,
                        &mut dst_state.populated_img_masks,
                        &mut dst_state.populated_samp_masks,
                        &mut dst_state.ext_desc_refs,
                        &mut dst_state.inline_ubo_refs,
                    );
                    false
                };
                db_refs || push_refs
            } else {
                clear_db_descriptors(&mut dst_state.descriptors, &mut dst_state.db_embedded_refs);
                self.populate_descriptor_table(
                    &self.state.bound_graphics_sets,
                    &self.state.bound_graphics_dyn_offsets,
                    self.state.push_desc_mask_gfx,
                    &self.state.push_desc_gfx,
                    &mut dst_state.descriptors,
                    &mut dst_state.populated_buf_masks,
                    &mut dst_state.populated_img_masks,
                    &mut dst_state.populated_samp_masks,
                    &mut dst_state.ext_desc_refs,
                    &mut dst_state.ext_dyn_page0,
                    &mut dst_state.inline_ubo_refs,
                )
            };
            if has_refs {
                self.state.gfx_has_desc_refs = true;
                self.state.gfx_desc_ref_hwm = self.state.gfx_desc_ref_hwm.max(slot + 1);
            }
            dst_state.push_constants = self.state.push_constants;
            dst_state.push_constants_size = self.state.push_constants_size;
            let rt_cnt = self.state.active_color_count.min(MAX_COLOR_ATTACHMENTS);
            dst_state.depth_target = offset_attachment_layer(&self.state.active_depth, layer);
            dst_state.blend_constants = eff_blend_constants;
            dst_state.line_stipple_enable = eff_stipple_enable;
            dst_state.line_stipple_factor = eff_stipple_factor.max(1);
            dst_state.line_stipple_pattern = eff_stipple_pattern;
            dst_state.logic_op_enable = self.effective_logic_op_enable(pipe);
            dst_state.logic_op = if (pipe.dynamic_state_mask & DYN_LOGIC_OP_EXT) != 0 {
                self.state.dynamic_logic_op.unwrap_or(pipe.logic_op)
            } else {
                pipe.logic_op
            };
            dst_state.depth_test_enable = eff_depth_test && self.state.active_depth_enabled;
            dst_state.depth_write_enable = eff_depth_write && self.state.active_depth_enabled;
            dst_state.depth_compare_op = eff_depth_cmp;
            dst_state.depth_bounds = self.effective_depth_bounds(pipe.as_ref());
            dst_state.stencil_test_enable = eff_stencil_test && self.state.active_stencil_enabled;
            dst_state.stencil_front = eff_stencil_front;
            dst_state.stencil_back = eff_stencil_back;
            let view_ord = self.state.current_view_ord;
            dst_state.view_index = self.state.current_view_index;
            (
                dst_state.occlusion_query_counter,
                dst_state.occlusion_query_pool,
            ) = if let Some((ref qp, qidx)) = self.state.active_occlusion_query {
                let qi = (qidx + view_ord) as usize;
                if qi < qp.values.len() {
                    (&qp.values[qi] as *const AtomicU64, Some(Arc::clone(qp)))
                } else {
                    (core::ptr::null(), None)
                }
            } else {
                (core::ptr::null(), None)
            };
            (
                dst_state.fs_invocations_counter,
                dst_state.fs_invocations_pool,
            ) = if let Some((ref qp, qidx)) = self.state.active_pipe_stats_query {
                match qp.stat_counter(
                    qidx + view_ord,
                    sys::VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT,
                ) {
                    Some(c) => (c as *const AtomicU64, Some(Arc::clone(qp))),
                    None => (core::ptr::null(), None),
                }
            } else {
                (core::ptr::null(), None)
            };
            dst_state.early_z_fn = if !dst_state.depth_target.ptr.is_null() {
                Some(resolve_early_z_fn(
                    dst_state.depth_target.format,
                    eff_depth_cmp,
                ))
            } else {
                None
            };
            dst_state.ds_wave_fn = if !dst_state.depth_target.ptr.is_null() {
                resolve_ds_wave_fn(
                    dst_state.depth_target.format,
                    dst_state.depth_test_enable,
                    dst_state.depth_write_enable,
                    eff_depth_cmp,
                    dst_state.stencil_test_enable,
                )
            } else {
                None
            };
            dst_state.rt_wave_fns = [None; MAX_COLOR_ATTACHMENTS];
            dst_state.rt_tile_fns = [None; MAX_COLOR_ATTACHMENTS];
            dst_state.depth_cache_disabled = self.state.active_depth_cache_disabled;
            dst_state.color_targets = [ActiveAttachment::default(); MAX_COLOR_ATTACHMENTS];
            if non_identity_locs {
                let locs = eff_color_locs.unwrap();
                dst_state.color_blends =
                    [crate::graphics::ColorBlendState::default(); MAX_COLOR_ATTACHMENTS];
                dst_state.color_cache_plans = [ColorCachePlan::UNCACHED; MAX_COLOR_ATTACHMENTS];
                let mut max_loc = 0usize;
                for att_i in 0..rt_cnt {
                    let loc = locs[att_i];
                    if loc != sys::VK_ATTACHMENT_UNUSED as u32
                        && (loc as usize) < MAX_COLOR_ATTACHMENTS
                    {
                        let dst_rt = loc as usize;
                        dst_state.color_targets[dst_rt] =
                            offset_attachment_layer(&self.state.active_colors[att_i], layer);
                        dst_state.color_blends[dst_rt] = eff_blends[att_i];
                        max_loc = max_loc.max(dst_rt + 1);
                    }
                }
                dst_state.color_target_count = max_loc;
                for rt in 0..max_loc {
                    if !dst_state.color_targets[rt].ptr.is_null() {
                        dst_state.rt_wave_fns[rt] = Some(resolve_rt_wave_fn(
                            dst_state.color_targets[rt].format,
                            &dst_state.color_blends[rt],
                            dst_state.logic_op_enable,
                        ));
                    }
                }
            } else {
                dst_state.color_target_count = rt_cnt;
                dst_state.color_blends = eff_blends;
                dst_state.color_cache_plans = self.state.active_color_cache_plans;
                for rt in 0..rt_cnt {
                    dst_state.color_targets[rt] =
                        offset_attachment_layer(&self.state.active_colors[rt], layer);
                    if !dst_state.color_targets[rt].ptr.is_null() {
                        dst_state.rt_wave_fns[rt] = Some(resolve_rt_wave_fn(
                            dst_state.color_targets[rt].format,
                            &dst_state.color_blends[rt],
                            dst_state.logic_op_enable,
                        ));
                        if dst_state.color_cache_plans[rt].is_cached()
                            && !dst_state.color_cache_plans[rt].is_msaa
                        {
                            dst_state.rt_tile_fns[rt] = resolve_rt_tile_fn(
                                dst_state.color_targets[rt].format,
                                &dst_state.color_blends[rt],
                                dst_state.logic_op_enable,
                            );
                        }
                    }
                }
            }
            let (mut eff_sample_locs, mut sample_locs_custom) =
                self.resolve_draw_sample_locations(pipe);
            if is_line_draw && pipe.line_rasterization_mode == 2 && pipe.rasterization_samples == 4
            {
                eff_sample_locs = SampleLocations::from_f32(4, &[(0.5, 0.5); 4]);
                sample_locs_custom = true;
            }
            dst_state.clip_rect = active_vps.clip_rects[0];
            dst_state.clip_rects = active_vps.clip_rects;
            dst_state.viewport_count = active_vps.count as u8;
            dst_state.wave_width = wave_width;
            dst_state.disable_hiz = self.state.active_fb_layers > 1;
            dst_state.rasterization_samples = pipe.rasterization_samples;
            dst_state.sample_locations = eff_sample_locs;
            dst_state.sample_locations_custom = sample_locs_custom;
            dst_state.sample_shading_enable = pipe.sample_shading_enable;
            dst_state.min_sample_shading = pipe.min_sample_shading;
            (
                dst_state.sample_mask,
                dst_state.alpha_to_coverage_enable,
                dst_state.alpha_to_one_enable,
            ) = eff_multisample;
            dst_state.color0_replicate_packed =
                !self.state.active_color0_discard_on_end || self.state.active_fb_layers > 1;
            dst_state.depth_replicate_packed = !self.state.active_depth_discard_on_end
                || !self.state.active_depth_resolve.ptr.is_null()
                || !self.state.active_stencil_resolve.ptr.is_null()
                || self.state.active_fb_layers > 1;
            let (c0_aliased, ds_aliased) = self.packed_attachment_aliasing();
            dst_state.disable_packed_table =
                self.state.active_fb_layers > 1 || non_identity_locs || c0_aliased || ds_aliased;
            let mut any_tracked_rt = false;
            for rt in 0..dst_state.color_target_count.min(MAX_COLOR_ATTACHMENTS) {
                let p = dst_state.color_targets[rt].ptr;
                if self.shared.graphics_arena.subpass_dirty.has_tracked_ptr(p) {
                    if self.state.active_fb_layers == 1 && self.state.active_view_mask == 0 {
                        any_tracked_rt = true;
                    } else {
                        self.shared.graphics_arena.subpass_dirty.invalidate_ptr(p);
                    }
                }
            }
            dst_state.track_subpass_dirty = any_tracked_rt;
            let ds_p = dst_state.depth_target.ptr;
            let stencil_may_write = dst_state.stencil_test_enable
                && ((dst_state.stencil_front.write_mask & 0xFF) != 0
                    || (dst_state.stencil_back.write_mask & 0xFF) != 0);
            let mut track_s_dirty = false;
            if stencil_may_write
                && self
                    .shared
                    .graphics_arena
                    .stencil_dirty
                    .has_tracked_ptr(ds_p)
            {
                if self.state.active_fb_layers == 1 && self.state.active_view_mask == 0 {
                    track_s_dirty = true;
                } else {
                    self.shared
                        .graphics_arena
                        .stencil_dirty
                        .invalidate_ptr(ds_p);
                }
            }
            dst_state.track_stencil_dirty = track_s_dirty;
            dst_state.subpass_inputs_use_dirty_mask =
                self.state.active_subpass_inputs_use_dirty_mask;
            if let Some(ref fs) = pipe.fs {
                fs.resolve_sampler_sites(&mut dst_state.descriptors, &self.shared.sampler_cache);
            }
        }

        if (layer as usize) < layer_slots.len() {
            layer_slots[layer as usize] = slot;
        } else {
            extra_layer_slots.insert(layer, slot);
        }
        slot
    }

    #[inline]
    pub(super) fn gs_out_to_clip_vertex(
        v: &GsOutVertex,
        active_varyings: usize,
        clip_dist_count: usize,
        cull_dist_count: usize,
    ) -> ClipVertex {
        let mut cv = ClipVertex {
            pos: v.pos,
            point_size: v.point_size,
            viewport_index: v.viewport_index,
            layer: v.layer,
            ..ClipVertex::default()
        };
        if active_varyings > 0 {
            cv.varyings[..active_varyings].copy_from_slice(&v.attrs[..active_varyings]);
        }
        if clip_dist_count > 0 {
            cv.clip_dist[..clip_dist_count].copy_from_slice(&v.clip_dist[..clip_dist_count]);
        }
        if cull_dist_count > 0 {
            cv.cull_dist[..cull_dist_count].copy_from_slice(&v.cull_dist[..cull_dist_count]);
        }
        if active_varyings > CLIP_DIST_VARYING_BASE {
            for c in 0..clip_dist_count {
                let s = CLIP_DIST_VARYING_BASE + c;
                if s < active_varyings {
                    cv.varyings[s] = cv.clip_dist[c];
                }
            }
            if active_varyings > CULL_DIST_VARYING_BASE {
                for c in 0..cull_dist_count {
                    let s = CULL_DIST_VARYING_BASE + c;
                    if s < active_varyings {
                        cv.varyings[s] = cv.cull_dist[c];
                    }
                }
            }
        }
        cv
    }

    /// Clip, cull, setup, and bin one triangle (with full polygon-mode, clip/cull-distance,
    /// and depth-bias support) into `target_slot`. Shared by general VS and GS paths.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub(super) fn submit_clipped_triangle(
        &mut self,
        tv0: &ClipVertex,
        tv1: &ClipVertex,
        tv2: &ClipVertex,
        pipe: &GraphicsPipelineState,
        viewport: &Viewport,
        clip_rect: PixelRect,
        cull_mode: CullMode,
        front_face: FrontFace,
        eff_line_width: f32,
        active_varyings: usize,
        clip_dist_count: usize,
        cull_dist_count: usize,
        rast_opts: &RasterOptions,
        target_slot: usize,
        clip_poly: &mut [ClipVertex],
        stats_on: bool,
        eff_polygon_mode: sys::VkPolygonMode,
        eff_depth_clamp_enable: bool,
    ) {
        if stats_on {
            crate::stats::STATS.tris_in.fetch_add(1, Ordering::Relaxed);
        }
        let oc0 = clip_outcode_opts(
            tv0.pos,
            eff_depth_clamp_enable,
            viewport.negative_one_to_one,
        );
        let oc1 = clip_outcode_opts(
            tv1.pos,
            eff_depth_clamp_enable,
            viewport.negative_one_to_one,
        );
        let oc2 = clip_outcode_opts(
            tv2.pos,
            eff_depth_clamp_enable,
            viewport.negative_one_to_one,
        );
        let trivially_out = (oc0 & oc1 & oc2) != 0
            || (0..cull_dist_count).any(|k| {
                tv0.cull_dist[k] < 0.0 && tv1.cull_dist[k] < 0.0 && tv2.cull_dist[k] < 0.0
            });
        if trivially_out {
            if stats_on {
                crate::stats::STATS
                    .tris_clipped_out
                    .fetch_add(1, Ordering::Relaxed);
            }
            return;
        }
        if (oc0 | oc1 | oc2) == 0
            && (0..clip_dist_count).all(|k| {
                tv0.clip_dist[k] >= 0.0 && tv1.clip_dist[k] >= 0.0 && tv2.clip_dist[k] >= 0.0
            })
            && eff_polygon_mode == sys::VK_POLYGON_MODE_FILL
        {
            if let Some(pre) = precheck_triangle(
                tv0.pos, tv1.pos, tv2.pos, viewport, clip_rect, cull_mode, front_face,
            ) {
                let tri_idx = self.alloc_tri_slot();
                unsafe {
                    self.shared
                        .graphics_arena
                        .tri_pool
                        .get_mut(tri_idx)
                        .fill_from_prechecked(
                            &pre,
                            &tv0.varyings[..active_varyings],
                            &tv1.varyings[..active_varyings],
                            &tv2.varyings[..active_varyings],
                            viewport,
                            rast_opts,
                        );
                }
                if stats_on {
                    crate::stats::STATS
                        .tris_survived
                        .fetch_add(1, Ordering::Relaxed);
                }
                self.submit_tri_slot(tri_idx, target_slot);
            } else if stats_on {
                crate::stats::STATS
                    .tris_culled_or_empty
                    .fetch_add(1, Ordering::Relaxed);
            }
            return;
        }

        let (flat_mask, nopersp_mask) = pipe
            .fs
            .as_ref()
            .map(|fs| (fs.flat_varying_mask, fs.nopersp_varying_mask))
            .unwrap_or((0, 0));
        // Outline modes need the clipped polygon itself, not the guard-band one.
        let poly_n = if eff_polygon_mode == sys::VK_POLYGON_MODE_FILL {
            clip_triangle_vulkan_guard_band(
                tv0,
                tv1,
                tv2,
                active_varyings,
                eff_depth_clamp_enable,
                viewport.negative_one_to_one,
                clip_dist_count,
                cull_dist_count,
                flat_mask,
                nopersp_mask,
                clip_poly,
            )
        } else {
            clip_polygon_outline_vulkan(
                tv0,
                tv1,
                tv2,
                active_varyings,
                viewport,
                eff_depth_clamp_enable,
                clip_dist_count,
                cull_dist_count,
                flat_mask,
                nopersp_mask,
                clip_poly,
            )
        };
        if poly_n == 0 {
            if stats_on {
                crate::stats::STATS
                    .tris_clipped_out
                    .fetch_add(1, Ordering::Relaxed);
            }
            return;
        }
        if eff_polygon_mode == sys::VK_POLYGON_MODE_FILL {
            for fi in 1..(poly_n - 1) {
                if let Some(pre) = precheck_triangle(
                    clip_poly[0].pos,
                    clip_poly[fi].pos,
                    clip_poly[fi + 1].pos,
                    viewport,
                    clip_rect,
                    cull_mode,
                    front_face,
                ) {
                    let tri_idx = self.alloc_tri_slot();
                    unsafe {
                        self.shared
                            .graphics_arena
                            .tri_pool
                            .get_mut(tri_idx)
                            .fill_from_prechecked(
                                &pre,
                                &clip_poly[0].varyings[..active_varyings],
                                &clip_poly[fi].varyings[..active_varyings],
                                &clip_poly[fi + 1].varyings[..active_varyings],
                                viewport,
                                rast_opts,
                            );
                    }
                    if stats_on {
                        crate::stats::STATS
                            .tris_survived
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    self.submit_tri_slot(tri_idx, target_slot);
                } else if stats_on {
                    crate::stats::STATS
                        .tris_culled_or_empty
                        .fetch_add(1, Ordering::Relaxed);
                }
            }
        } else {
            // Facing comes from the unclipped triangle: clipping can leave a segment or a point,
            // which has no area of its own.
            let is_front =
                triangle_is_front_facing(tv0.pos, tv1.pos, tv2.pos, viewport, front_face);
            let culled = match cull_mode {
                CullMode::None => false,
                CullMode::Front => is_front,
                CullMode::Back => !is_front,
                CullMode::FrontAndBack => true,
            };
            if !culled {
                let poly = &clip_poly[..poly_n];
                let poly_bias = clipped_polygon_depth_bias(poly, viewport, rast_opts);
                let quad_opts = RasterOptions {
                    depth_bias_enable: false,
                    ..*rast_opts
                };
                if eff_polygon_mode == sys::VK_POLYGON_MODE_LINE {
                    for i in 0..clipped_polygon_edge_count(poly_n) {
                        if let Some((mut q, _)) = expand_outline_edge_vulkan(
                            &poly[i],
                            &poly[(i + 1) % poly_n],
                            active_varyings,
                            viewport,
                            eff_line_width,
                            pipe.line_rasterization_mode,
                            0.0,
                            flat_mask,
                            nopersp_mask,
                        ) {
                            q.is_front_facing = is_front;
                            if poly_bias != 0.0 {
                                for c in &mut q.corners {
                                    c[2] += poly_bias;
                                }
                            }
                            self.submit_expanded_quad(
                                &q,
                                viewport,
                                clip_rect,
                                active_varyings,
                                &quad_opts,
                                target_slot,
                            );
                        }
                    }
                } else {
                    for pv in poly {
                        // Vulkan §26.7 / §27.1 / §26.9.2: `poly` was clipped only against `w`, Z,
                        // and user `ClipDistance` planes (never XY viewport borders), so filter
                        // out-of-frustum XY vertices without synthesizing viewport-border points
                        // and keep `cz` unclamped so `poly_bias` adds before depth clamping.
                        if let Some(mut q) = expand_outline_point_vulkan(pv, viewport) {
                            q.is_front_facing = is_front;
                            if poly_bias != 0.0 {
                                for c in &mut q.corners {
                                    c[2] += poly_bias;
                                }
                            }
                            self.submit_expanded_quad(
                                &q,
                                viewport,
                                clip_rect,
                                active_varyings,
                                &quad_opts,
                                target_slot,
                            );
                        }
                    }
                }
            }
        }
    }

    /// Execute `gs.invocations` Geometry Shader invocations on a single assembled input primitive
    /// and submit all emitted output primitives (Points / LineStrip / TriangleStrip) with layered
    /// framebuffer routing.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_gs_on_primitive(
        &mut self,
        prim_verts: &[GsInVertex],
        in_prim_id: u32,
        pipe: &Arc<GraphicsPipelineState>,
        gs: &CompiledGeometryShader,
        desc_ptr_for_gs: *const DescriptorTable,
        out_verts: &mut [GsOutVertex],
        layer_slots: &mut [usize; 64],
        extra_layer_slots: &mut HashMap<u32, usize>,
        eff_rasterizer_discard: bool,
        eff_polygon_mode: sys::VkPolygonMode,
        eff_depth_clamp_enable: bool,
        eff_line_width: f32,
        eff_depth_bias_enable: bool,
        eff_bias_const: f32,
        eff_bias_clamp: f32,
        eff_bias_slope: f32,
        eff_blend_constants: [f32; 4],
        eff_depth_test: bool,
        eff_depth_write: bool,
        eff_depth_cmp: sys::VkCompareOp,
        eff_stencil_test: bool,
        eff_stencil_front: StencilFaceState,
        eff_stencil_back: StencilFaceState,
        active_vps: &ActiveViewports,
        cull_mode: CullMode,
        front_face: FrontFace,
        depth_res_r: f32,
        active_varyings: usize,
        clip_dist_count: usize,
        cull_dist_count: usize,
        wave_width: u32,
        clip_poly: &mut [ClipVertex],
        stats_on: bool,
    ) {
        let fb_layers = self.state.active_fb_layers.max(1);
        let is_line_draw = eff_polygon_mode == sys::VK_POLYGON_MODE_LINE
            || matches!(gs.output_topology, GeomOutputTopology::LineStrip);
        let invocations = gs
            .invocations
            .clamp(1, vrooom_spirv::MAX_GEOMETRY_INVOCATIONS);
        let max_vertices = gs
            .max_vertices
            .min(vrooom_spirv::MAX_GEOMETRY_OUTPUT_VERTICES);
        let mut gs_ctx = GeometryWaveContext::default();
        gs_ctx.in_verts = prim_verts.as_ptr();
        gs_ctx.in_vert_count = prim_verts.len() as u32;
        gs_ctx.in_prim_id = in_prim_id;
        gs_ctx.max_vertices = max_vertices;
        gs_ctx.out_varying_count = active_varyings as u32;
        gs_ctx.out_buf = out_verts.as_mut_ptr();
        gs_ctx.out_cap = out_verts.len().min(u32::MAX as usize) as u32;
        gs_ctx.descriptors = desc_ptr_for_gs;
        gs_ctx.push_constants = self.state.push_constants.as_ptr();
        gs_ctx.push_constants_size = self.state.push_constants_size;
        gs_ctx.view_index = if pipe.pre_raster_view_index_from_device_index {
            0
        } else {
            self.state.current_view_index
        };
        let default_gs_layer = if self.state.active_view_mask != 0 {
            self.state.current_view_index
        } else {
            0
        };

        for inv_id in 0..invocations {
            gs_ctx.invocation_id = inv_id;
            gs_ctx.out_len = 0;
            gs_ctx.emitted_verts = 0;
            gs_ctx.cur_pos = [0.0, 0.0, 0.0, 1.0];
            if active_varyings > 0 {
                gs_ctx.cur_attrs[..active_varyings].fill(0.0);
            }
            gs_ctx.cur_clip_dist = [0.0; 8];
            gs_ctx.cur_cull_dist = [0.0; 8];
            gs_ctx.cur_point_size = 1.0;
            gs_ctx.cur_prim_id = 0;
            gs_ctx.cur_layer = default_gs_layer;
            gs_ctx.cur_viewport_index = 0;

            unsafe {
                (gs.entry_fn)(&mut gs_ctx);
            }

            let view_ord = self.state.current_view_ord;
            if let Some((ref qp, qidx)) = self.state.active_pipe_stats_query {
                qp.add_stat(
                    qidx + view_ord,
                    sys::VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_INVOCATIONS_BIT,
                    1,
                );
            }

            let xfb_or_query_active = self.state.xfb_active || self.state.has_xfb_or_pgq_queries();
            let skip_rast = eff_rasterizer_discard || active_vps.all_empty();
            let rast_stream = pipe.rasterization_stream as usize;
            if gs_ctx.out_len == 0
                || (skip_rast
                    && !xfb_or_query_active
                    && self.state.active_pipe_stats_query.is_none())
            {
                continue;
            }
            let emitted = &out_verts[..(gs_ctx.out_len as usize).min(out_verts.len())];
            let mut total_gs_prims = 0u64;
            let mut rast_stream_prims = 0u64;
            match gs.output_topology {
                GeomOutputTopology::Points => {
                    for v in emitted {
                        if v.is_end_prim != 0 {
                            continue;
                        }
                        let s = (v.stream as usize).min(3);
                        total_gs_prims += 1;
                        if xfb_or_query_active {
                            self.record_xfb_gs_verts(&gs.xfb, s, &[v]);
                        }
                        if s == rast_stream && !eff_rasterizer_discard {
                            rast_stream_prims += 1;
                        }
                        if s == rast_stream && !skip_rast {
                            let (vp, cr) = active_vps.get(v.viewport_index);
                            if v.layer < fb_layers && !cr.is_empty() {
                                let target_slot = self.acquire_layer_state_slot(
                                    v.layer,
                                    layer_slots,
                                    extra_layer_slots,
                                    pipe,
                                    eff_blend_constants,
                                    eff_depth_test,
                                    eff_depth_write,
                                    eff_depth_cmp,
                                    eff_stencil_test,
                                    eff_stencil_front,
                                    eff_stencil_back,
                                    active_vps,
                                    wave_width,
                                    is_line_draw,
                                );
                                let cv = Self::gs_out_to_clip_vertex(
                                    v,
                                    active_varyings,
                                    clip_dist_count,
                                    cull_dist_count,
                                );
                                let rast_opts = RasterOptions {
                                    depth_clamp: eff_depth_clamp_enable,
                                    depth_bias_enable: false,
                                    depth_bias_constant: 0.0,
                                    depth_bias_slope: 0.0,
                                    depth_bias_clamp: 0.0,
                                    depth_res_r,
                                    prim_id: v.prim_id,
                                    layer: v.layer,
                                    viewport_index: v.viewport_index,
                                };
                                if let Some(q) = expand_point_vulkan(
                                    &cv,
                                    vp,
                                    eff_depth_clamp_enable,
                                    clip_dist_count,
                                    cull_dist_count,
                                ) {
                                    self.submit_expanded_quad(
                                        &q,
                                        vp,
                                        cr,
                                        active_varyings,
                                        &rast_opts,
                                        target_slot,
                                    );
                                }
                            }
                        }
                    }
                }
                GeomOutputTopology::LineStrip => {
                    let mut prev_by_stream: [Option<&GsOutVertex>; 4] = [None; 4];
                    let mut gs_stipple = 0.0f32;
                    for v in emitted {
                        let s = (v.stream as usize).min(3);
                        if v.is_end_prim != 0 {
                            prev_by_stream[s] = None;
                            if s == rast_stream {
                                gs_stipple = 0.0;
                            }
                            continue;
                        }
                        if let Some(p0) = prev_by_stream[s] {
                            total_gs_prims += 1;
                            if xfb_or_query_active {
                                self.record_xfb_gs_verts(&gs.xfb, s, &[p0, v]);
                            }
                            if s == rast_stream && !eff_rasterizer_discard {
                                rast_stream_prims += 1;
                            }
                            if s == rast_stream && !skip_rast {
                                // Keep `(p0, v)` in draw order so line stipple always advances
                                // forward along the segment; apply `provoking_vertex_last` by
                                // sourcing viewport/layer/prim_id and flat varyings from `v`.
                                let prov = if pipe.provoking_vertex_last { v } else { p0 };
                                let (vp, cr) = active_vps.get(prov.viewport_index);
                                if prov.layer < fb_layers && !cr.is_empty() {
                                    let target_slot = self.acquire_layer_state_slot(
                                        prov.layer,
                                        layer_slots,
                                        extra_layer_slots,
                                        pipe,
                                        eff_blend_constants,
                                        eff_depth_test,
                                        eff_depth_write,
                                        eff_depth_cmp,
                                        eff_stencil_test,
                                        eff_stencil_front,
                                        eff_stencil_back,
                                        active_vps,
                                        wave_width,
                                        is_line_draw,
                                    );
                                    let mut la = Self::gs_out_to_clip_vertex(
                                        p0,
                                        active_varyings,
                                        clip_dist_count,
                                        cull_dist_count,
                                    );
                                    let lb = Self::gs_out_to_clip_vertex(
                                        v,
                                        active_varyings,
                                        clip_dist_count,
                                        cull_dist_count,
                                    );
                                    let rast_opts = RasterOptions {
                                        depth_clamp: eff_depth_clamp_enable,
                                        depth_bias_enable: false,
                                        depth_bias_constant: 0.0,
                                        depth_bias_slope: 0.0,
                                        depth_bias_clamp: 0.0,
                                        depth_res_r,
                                        prim_id: prov.prim_id,
                                        layer: prov.layer,
                                        viewport_index: prov.viewport_index,
                                    };
                                    let (flat_mask, nopersp_mask) = pipe
                                        .fs
                                        .as_ref()
                                        .map(|fs| (fs.flat_varying_mask, fs.nopersp_varying_mask))
                                        .unwrap_or((0, 0));
                                    if pipe.provoking_vertex_last && flat_mask != 0 {
                                        let n_user = active_varyings.min(CLIP_DIST_VARYING_BASE);
                                        let mut fm = flat_mask;
                                        while fm != 0 {
                                            let c = fm.trailing_zeros() as usize;
                                            fm &= fm - 1;
                                            if c < n_user {
                                                la.varyings[c] = lb.varyings[c];
                                            }
                                        }
                                    }
                                    if let Some((q, next_stip)) =
                                        clip_and_expand_line_vulkan_with_interp(
                                            &la,
                                            &lb,
                                            active_varyings,
                                            vp,
                                            eff_line_width,
                                            eff_depth_clamp_enable,
                                            clip_dist_count,
                                            cull_dist_count,
                                            pipe.line_rasterization_mode,
                                            gs_stipple,
                                            flat_mask,
                                            nopersp_mask,
                                        )
                                    {
                                        gs_stipple = next_stip;
                                        self.submit_expanded_quad(
                                            &q,
                                            vp,
                                            cr,
                                            active_varyings,
                                            &rast_opts,
                                            target_slot,
                                        );
                                    }
                                }
                            }
                        }
                        prev_by_stream[s] = Some(v);
                    }
                }
                GeomOutputTopology::TriangleStrip => {
                    let mut tri_prev2: [Option<&GsOutVertex>; 4] = [None; 4];
                    let mut tri_prev1: [Option<&GsOutVertex>; 4] = [None; 4];
                    let mut tri_run_len: [usize; 4] = [0; 4];
                    for v in emitted {
                        let s = (v.stream as usize).min(3);
                        if v.is_end_prim != 0 {
                            tri_run_len[s] = 0;
                            tri_prev2[s] = None;
                            tri_prev1[s] = None;
                            continue;
                        }
                        let rl = tri_run_len[s];
                        if rl >= 2 {
                            let k = rl - 2;
                            let p0 = tri_prev2[s].unwrap();
                            let p1 = tri_prev1[s].unwrap();
                            let (a, b, c) = if (k & 1) == 0 {
                                if pipe.provoking_vertex_last {
                                    (v, p0, p1)
                                } else {
                                    (p0, p1, v)
                                }
                            } else if pipe.provoking_vertex_last {
                                (v, p1, p0)
                            } else {
                                (p0, v, p1)
                            };
                            total_gs_prims += 1;
                            if xfb_or_query_active {
                                let xfb_verts = if pipe.provoking_vertex_last {
                                    [b, c, a]
                                } else {
                                    [a, b, c]
                                };
                                self.record_xfb_gs_verts(&gs.xfb, s, &xfb_verts);
                            }
                            if s == rast_stream && !eff_rasterizer_discard {
                                rast_stream_prims += 1;
                            }
                            if s == rast_stream && !skip_rast {
                                let (vp, cr) = active_vps.get(a.viewport_index);
                                if a.layer < fb_layers && !cr.is_empty() {
                                    let target_slot = self.acquire_layer_state_slot(
                                        a.layer,
                                        layer_slots,
                                        extra_layer_slots,
                                        pipe,
                                        eff_blend_constants,
                                        eff_depth_test,
                                        eff_depth_write,
                                        eff_depth_cmp,
                                        eff_stencil_test,
                                        eff_stencil_front,
                                        eff_stencil_back,
                                        active_vps,
                                        wave_width,
                                        is_line_draw,
                                    );
                                    let tv0 = Self::gs_out_to_clip_vertex(
                                        a,
                                        active_varyings,
                                        clip_dist_count,
                                        cull_dist_count,
                                    );
                                    let tv1 = Self::gs_out_to_clip_vertex(
                                        b,
                                        active_varyings,
                                        clip_dist_count,
                                        cull_dist_count,
                                    );
                                    let tv2 = Self::gs_out_to_clip_vertex(
                                        c,
                                        active_varyings,
                                        clip_dist_count,
                                        cull_dist_count,
                                    );
                                    let rast_opts = RasterOptions {
                                        depth_clamp: eff_depth_clamp_enable,
                                        depth_bias_enable: eff_depth_bias_enable,
                                        depth_bias_constant: eff_bias_const,
                                        depth_bias_slope: eff_bias_slope,
                                        depth_bias_clamp: eff_bias_clamp,
                                        depth_res_r,
                                        prim_id: a.prim_id,
                                        layer: a.layer,
                                        viewport_index: a.viewport_index,
                                    };
                                    self.submit_clipped_triangle(
                                        &tv0,
                                        &tv1,
                                        &tv2,
                                        pipe,
                                        vp,
                                        cr,
                                        cull_mode,
                                        front_face,
                                        eff_line_width,
                                        active_varyings,
                                        clip_dist_count,
                                        cull_dist_count,
                                        &rast_opts,
                                        target_slot,
                                        clip_poly,
                                        stats_on,
                                        eff_polygon_mode,
                                        eff_depth_clamp_enable,
                                    );
                                }
                            }
                        }
                        tri_prev2[s] = tri_prev1[s];
                        tri_prev1[s] = Some(v);
                        tri_run_len[s] = rl + 1;
                    }
                }
            }
            if let Some((ref qp, qidx)) = self.state.active_pipe_stats_query {
                let qi = qidx + view_ord;
                qp.add_stat(
                    qi,
                    sys::VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_PRIMITIVES_BIT,
                    total_gs_prims,
                );
                if !eff_rasterizer_discard && rast_stream_prims > 0 {
                    qp.add_stat(
                        qi,
                        sys::VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT,
                        rast_stream_prims,
                    );
                    qp.add_stat(
                        qi,
                        sys::VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT,
                        rast_stream_prims,
                    );
                }
            }
        }
    }

    /// Execute a full draw call through VS -> Input Primitive Assembly (all 10 Vulkan topologies
    /// including adjacency + primitive restart) -> GS (`invocations` × `EmitVertex`/`EndPrimitive`)
    /// -> Output Primitive Assembly -> Clip/Setup/Layered Binning.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_draw_with_gs(
        &mut self,
        pipe: &Arc<GraphicsPipelineState>,
        gs: &CompiledGeometryShader,
        state_slot: usize,
        desc_ptr_for_vs: *const DescriptorTable,
        vbs: &[ResolvedVertexBuffer; 16],
        ib_ptr: *const u8,
        ib_size: u64,
        indexed: bool,
        count: u32,
        instance_count: u32,
        first_elem: u32,
        vertex_offset: i32,
        first_instance: u32,
        draw_index: u32,
        base_vertex: i32,
        eff_topology: sys::VkPrimitiveTopology,
        eff_prim_restart: bool,
        eff_rasterizer_discard: bool,
        eff_polygon_mode: sys::VkPolygonMode,
        eff_depth_clamp_enable: bool,
        eff_line_width: f32,
        eff_depth_bias_enable: bool,
        eff_bias_const: f32,
        eff_bias_clamp: f32,
        eff_bias_slope: f32,
        eff_blend_constants: [f32; 4],
        eff_depth_test: bool,
        eff_depth_write: bool,
        eff_depth_cmp: sys::VkCompareOp,
        eff_stencil_test: bool,
        eff_stencil_front: StencilFaceState,
        eff_stencil_back: StencilFaceState,
        active_vps: &ActiveViewports,
        cull_mode: CullMode,
        front_face: FrontFace,
        depth_res_r: f32,
        active_varyings: usize,
        clip_dist_count: usize,
        cull_dist_count: usize,
        wave_width: u32,
        kill: crate::stats::KillStage,
        stats_on: bool,
    ) {
        let ib_is_u16 = self.state.bound_ib_type == sys::VK_INDEX_TYPE_UINT16 as u32;
        let ib_is_u8 = self.state.bound_ib_type == sys::VK_INDEX_TYPE_UINT8 as u32;
        let desc_ptr_for_gs: *const DescriptorTable =
            &*self.state.vs_scratch.gs_descriptors as *const DescriptorTable;
        let vs_to_gs_varyings = pipe.vs.output_varying_scalars.min(MAX_VARYING_SCALARS);
        let vs_clip_n = pipe.vs.clip_distance_count.min(8);
        let vs_cull_n = pipe.vs.cull_distance_count.min(8);

        let mut run_verts = core::mem::take(&mut self.state.vs_scratch.gs_run_verts);
        let mut out_verts = core::mem::take(&mut self.state.vs_scratch.gs_out_verts);
        let clamped_max_verts =
            gs.max_vertices
                .min(vrooom_spirv::MAX_GEOMETRY_OUTPUT_VERTICES) as usize;
        let needed_out_cap = clamped_max_verts
            .saturating_mul(3)
            .saturating_add(16)
            .max(32);
        if out_verts.len() < needed_out_cap {
            let add = needed_out_cap - out_verts.len();
            if out_verts.try_reserve(add).is_ok() {
                out_verts.resize(needed_out_cap, GsOutVertex::default());
            }
        }

        let mut layer_slots = [usize::MAX; 64];
        let base_layer = self.state.current_view_index as usize;
        if base_layer < layer_slots.len() {
            layer_slots[base_layer] = state_slot;
        }
        let mut extra_layer_slots: HashMap<u32, usize> = HashMap::new();
        let cp_clip_ptr = get_cp_clip_scratch();
        let clip_poly: &mut [ClipVertex] = unsafe { &mut (*cp_clip_ptr).clip_poly };

        // Helper closure-style macro to flush one contiguous vertex run (between restarts/instances)
        // through Vulkan §21.1 input primitive assembly and GS invocations.
        macro_rules! flush_gs_run {
            ($in_prim_id:expr) => {{
                let n = run_verts.len();
                if n > 0 && kill != crate::stats::KillStage::AfterVs {
                    match eff_topology {
                        sys::VK_PRIMITIVE_TOPOLOGY_POINT_LIST => {
                            for i in 0..n {
                                let prim = [run_verts[i]];
                                self.run_gs_on_primitive(
                                    &prim,
                                    $in_prim_id,
                                    pipe,
                                    gs,
                                    desc_ptr_for_gs,
                                    &mut out_verts,
                                    &mut layer_slots,
                                    &mut extra_layer_slots,
                                    eff_rasterizer_discard,
                                    eff_polygon_mode,
                                    eff_depth_clamp_enable,
                                    eff_line_width,
                                    eff_depth_bias_enable,
                                    eff_bias_const,
                                    eff_bias_clamp,
                                    eff_bias_slope,
                                    eff_blend_constants,
                                    eff_depth_test,
                                    eff_depth_write,
                                    eff_depth_cmp,
                                    eff_stencil_test,
                                    eff_stencil_front,
                                    eff_stencil_back,
                                    active_vps,
                                    cull_mode,
                                    front_face,
                                    depth_res_r,
                                    active_varyings,
                                    clip_dist_count,
                                    cull_dist_count,
                                    wave_width,
                                    clip_poly,
                                    stats_on,
                                );
                                $in_prim_id = $in_prim_id.wrapping_add(1);
                            }
                        }
                        sys::VK_PRIMITIVE_TOPOLOGY_LINE_LIST => {
                            let mut i = 0;
                            while i + 1 < n {
                                let prim = [run_verts[i], run_verts[i + 1]];
                                self.run_gs_on_primitive(
                                    &prim,
                                    $in_prim_id,
                                    pipe,
                                    gs,
                                    desc_ptr_for_gs,
                                    &mut out_verts,
                                    &mut layer_slots,
                                    &mut extra_layer_slots,
                                    eff_rasterizer_discard,
                                    eff_polygon_mode,
                                    eff_depth_clamp_enable,
                                    eff_line_width,
                                    eff_depth_bias_enable,
                                    eff_bias_const,
                                    eff_bias_clamp,
                                    eff_bias_slope,
                                    eff_blend_constants,
                                    eff_depth_test,
                                    eff_depth_write,
                                    eff_depth_cmp,
                                    eff_stencil_test,
                                    eff_stencil_front,
                                    eff_stencil_back,
                                    active_vps,
                                    cull_mode,
                                    front_face,
                                    depth_res_r,
                                    active_varyings,
                                    clip_dist_count,
                                    cull_dist_count,
                                    wave_width,
                                    clip_poly,
                                    stats_on,
                                );
                                $in_prim_id = $in_prim_id.wrapping_add(1);
                                i += 2;
                            }
                        }
                        sys::VK_PRIMITIVE_TOPOLOGY_LINE_STRIP => {
                            for i in 0..n.saturating_sub(1) {
                                let prim = [run_verts[i], run_verts[i + 1]];
                                self.run_gs_on_primitive(
                                    &prim,
                                    $in_prim_id,
                                    pipe,
                                    gs,
                                    desc_ptr_for_gs,
                                    &mut out_verts,
                                    &mut layer_slots,
                                    &mut extra_layer_slots,
                                    eff_rasterizer_discard,
                                    eff_polygon_mode,
                                    eff_depth_clamp_enable,
                                    eff_line_width,
                                    eff_depth_bias_enable,
                                    eff_bias_const,
                                    eff_bias_clamp,
                                    eff_bias_slope,
                                    eff_blend_constants,
                                    eff_depth_test,
                                    eff_depth_write,
                                    eff_depth_cmp,
                                    eff_stencil_test,
                                    eff_stencil_front,
                                    eff_stencil_back,
                                    active_vps,
                                    cull_mode,
                                    front_face,
                                    depth_res_r,
                                    active_varyings,
                                    clip_dist_count,
                                    cull_dist_count,
                                    wave_width,
                                    clip_poly,
                                    stats_on,
                                );
                                $in_prim_id = $in_prim_id.wrapping_add(1);
                            }
                        }
                        sys::VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY => {
                            let mut i = 0;
                            while i + 3 < n {
                                let prim = [
                                    run_verts[i],
                                    run_verts[i + 1],
                                    run_verts[i + 2],
                                    run_verts[i + 3],
                                ];
                                self.run_gs_on_primitive(
                                    &prim,
                                    $in_prim_id,
                                    pipe,
                                    gs,
                                    desc_ptr_for_gs,
                                    &mut out_verts,
                                    &mut layer_slots,
                                    &mut extra_layer_slots,
                                    eff_rasterizer_discard,
                                    eff_polygon_mode,
                                    eff_depth_clamp_enable,
                                    eff_line_width,
                                    eff_depth_bias_enable,
                                    eff_bias_const,
                                    eff_bias_clamp,
                                    eff_bias_slope,
                                    eff_blend_constants,
                                    eff_depth_test,
                                    eff_depth_write,
                                    eff_depth_cmp,
                                    eff_stencil_test,
                                    eff_stencil_front,
                                    eff_stencil_back,
                                    active_vps,
                                    cull_mode,
                                    front_face,
                                    depth_res_r,
                                    active_varyings,
                                    clip_dist_count,
                                    cull_dist_count,
                                    wave_width,
                                    clip_poly,
                                    stats_on,
                                );
                                $in_prim_id = $in_prim_id.wrapping_add(1);
                                i += 4;
                            }
                        }
                        sys::VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY => {
                            for i in 0..n.saturating_sub(3) {
                                let prim = [
                                    run_verts[i],
                                    run_verts[i + 1],
                                    run_verts[i + 2],
                                    run_verts[i + 3],
                                ];
                                self.run_gs_on_primitive(
                                    &prim,
                                    $in_prim_id,
                                    pipe,
                                    gs,
                                    desc_ptr_for_gs,
                                    &mut out_verts,
                                    &mut layer_slots,
                                    &mut extra_layer_slots,
                                    eff_rasterizer_discard,
                                    eff_polygon_mode,
                                    eff_depth_clamp_enable,
                                    eff_line_width,
                                    eff_depth_bias_enable,
                                    eff_bias_const,
                                    eff_bias_clamp,
                                    eff_bias_slope,
                                    eff_blend_constants,
                                    eff_depth_test,
                                    eff_depth_write,
                                    eff_depth_cmp,
                                    eff_stencil_test,
                                    eff_stencil_front,
                                    eff_stencil_back,
                                    active_vps,
                                    cull_mode,
                                    front_face,
                                    depth_res_r,
                                    active_varyings,
                                    clip_dist_count,
                                    cull_dist_count,
                                    wave_width,
                                    clip_poly,
                                    stats_on,
                                );
                                $in_prim_id = $in_prim_id.wrapping_add(1);
                            }
                        }
                        sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST => {
                            let mut i = 0;
                            while i + 2 < n {
                                let prim = [run_verts[i], run_verts[i + 1], run_verts[i + 2]];
                                self.run_gs_on_primitive(
                                    &prim,
                                    $in_prim_id,
                                    pipe,
                                    gs,
                                    desc_ptr_for_gs,
                                    &mut out_verts,
                                    &mut layer_slots,
                                    &mut extra_layer_slots,
                                    eff_rasterizer_discard,
                                    eff_polygon_mode,
                                    eff_depth_clamp_enable,
                                    eff_line_width,
                                    eff_depth_bias_enable,
                                    eff_bias_const,
                                    eff_bias_clamp,
                                    eff_bias_slope,
                                    eff_blend_constants,
                                    eff_depth_test,
                                    eff_depth_write,
                                    eff_depth_cmp,
                                    eff_stencil_test,
                                    eff_stencil_front,
                                    eff_stencil_back,
                                    active_vps,
                                    cull_mode,
                                    front_face,
                                    depth_res_r,
                                    active_varyings,
                                    clip_dist_count,
                                    cull_dist_count,
                                    wave_width,
                                    clip_poly,
                                    stats_on,
                                );
                                $in_prim_id = $in_prim_id.wrapping_add(1);
                                i += 3;
                            }
                        }
                        sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP => {
                            for p in 0..n.saturating_sub(2) {
                                // Vulkan §21.1.7: even -> (p, p+1, p+2), odd -> (p+1, p, p+2).
                                let prim = if (p & 1) == 0 {
                                    [run_verts[p], run_verts[p + 1], run_verts[p + 2]]
                                } else {
                                    [run_verts[p + 1], run_verts[p], run_verts[p + 2]]
                                };
                                self.run_gs_on_primitive(
                                    &prim,
                                    $in_prim_id,
                                    pipe,
                                    gs,
                                    desc_ptr_for_gs,
                                    &mut out_verts,
                                    &mut layer_slots,
                                    &mut extra_layer_slots,
                                    eff_rasterizer_discard,
                                    eff_polygon_mode,
                                    eff_depth_clamp_enable,
                                    eff_line_width,
                                    eff_depth_bias_enable,
                                    eff_bias_const,
                                    eff_bias_clamp,
                                    eff_bias_slope,
                                    eff_blend_constants,
                                    eff_depth_test,
                                    eff_depth_write,
                                    eff_depth_cmp,
                                    eff_stencil_test,
                                    eff_stencil_front,
                                    eff_stencil_back,
                                    active_vps,
                                    cull_mode,
                                    front_face,
                                    depth_res_r,
                                    active_varyings,
                                    clip_dist_count,
                                    cull_dist_count,
                                    wave_width,
                                    clip_poly,
                                    stats_on,
                                );
                                $in_prim_id = $in_prim_id.wrapping_add(1);
                            }
                        }
                        sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN => {
                            for p in 0..n.saturating_sub(2) {
                                // Vulkan §21.1.8: triangle p uses (p+1, p+2, 0).
                                let prim = [run_verts[p + 1], run_verts[p + 2], run_verts[0]];
                                self.run_gs_on_primitive(
                                    &prim,
                                    $in_prim_id,
                                    pipe,
                                    gs,
                                    desc_ptr_for_gs,
                                    &mut out_verts,
                                    &mut layer_slots,
                                    &mut extra_layer_slots,
                                    eff_rasterizer_discard,
                                    eff_polygon_mode,
                                    eff_depth_clamp_enable,
                                    eff_line_width,
                                    eff_depth_bias_enable,
                                    eff_bias_const,
                                    eff_bias_clamp,
                                    eff_bias_slope,
                                    eff_blend_constants,
                                    eff_depth_test,
                                    eff_depth_write,
                                    eff_depth_cmp,
                                    eff_stencil_test,
                                    eff_stencil_front,
                                    eff_stencil_back,
                                    active_vps,
                                    cull_mode,
                                    front_face,
                                    depth_res_r,
                                    active_varyings,
                                    clip_dist_count,
                                    cull_dist_count,
                                    wave_width,
                                    clip_poly,
                                    stats_on,
                                );
                                $in_prim_id = $in_prim_id.wrapping_add(1);
                            }
                        }
                        sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY => {
                            let mut i = 0;
                            while i + 5 < n {
                                let prim = [
                                    run_verts[i],
                                    run_verts[i + 1],
                                    run_verts[i + 2],
                                    run_verts[i + 3],
                                    run_verts[i + 4],
                                    run_verts[i + 5],
                                ];
                                self.run_gs_on_primitive(
                                    &prim,
                                    $in_prim_id,
                                    pipe,
                                    gs,
                                    desc_ptr_for_gs,
                                    &mut out_verts,
                                    &mut layer_slots,
                                    &mut extra_layer_slots,
                                    eff_rasterizer_discard,
                                    eff_polygon_mode,
                                    eff_depth_clamp_enable,
                                    eff_line_width,
                                    eff_depth_bias_enable,
                                    eff_bias_const,
                                    eff_bias_clamp,
                                    eff_bias_slope,
                                    eff_blend_constants,
                                    eff_depth_test,
                                    eff_depth_write,
                                    eff_depth_cmp,
                                    eff_stencil_test,
                                    eff_stencil_front,
                                    eff_stencil_back,
                                    active_vps,
                                    cull_mode,
                                    front_face,
                                    depth_res_r,
                                    active_varyings,
                                    clip_dist_count,
                                    cull_dist_count,
                                    wave_width,
                                    clip_poly,
                                    stats_on,
                                );
                                $in_prim_id = $in_prim_id.wrapping_add(1);
                                i += 6;
                            }
                        }
                        sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY if n >= 6 => {
                            let num_tris = (n - 4) / 2;
                            for p in 0..num_tris {
                                let i = 2 * p;
                                let v0 = i;
                                let v2 = i + 2;
                                let v4 = i + 4;
                                let a01 = if p == 0 { 1 } else { i - 2 };
                                let a12 = if i + 7 < n { i + 6 } else { i + 5 };
                                let a20 = i + 3;
                                // Vulkan §21.1.12 Table "Triangle Strips With Adjacency".
                                let prim = if (p & 1) == 0 {
                                    [
                                        run_verts[v0],
                                        run_verts[a01],
                                        run_verts[v2],
                                        run_verts[a12],
                                        run_verts[v4],
                                        run_verts[a20],
                                    ]
                                } else {
                                    [
                                        run_verts[v2],
                                        run_verts[a01],
                                        run_verts[v0],
                                        run_verts[a20],
                                        run_verts[v4],
                                        run_verts[a12],
                                    ]
                                };
                                self.run_gs_on_primitive(
                                    &prim,
                                    $in_prim_id,
                                    pipe,
                                    gs,
                                    desc_ptr_for_gs,
                                    &mut out_verts,
                                    &mut layer_slots,
                                    &mut extra_layer_slots,
                                    eff_rasterizer_discard,
                                    eff_polygon_mode,
                                    eff_depth_clamp_enable,
                                    eff_line_width,
                                    eff_depth_bias_enable,
                                    eff_bias_const,
                                    eff_bias_clamp,
                                    eff_bias_slope,
                                    eff_blend_constants,
                                    eff_depth_test,
                                    eff_depth_write,
                                    eff_depth_cmp,
                                    eff_stencil_test,
                                    eff_stencil_front,
                                    eff_stencil_back,
                                    active_vps,
                                    cull_mode,
                                    front_face,
                                    depth_res_r,
                                    active_varyings,
                                    clip_dist_count,
                                    cull_dist_count,
                                    wave_width,
                                    clip_poly,
                                    stats_on,
                                );
                                $in_prim_id = $in_prim_id.wrapping_add(1);
                            }
                        }
                        _ => {}
                    }
                }
                run_verts.clear();
            }};
        }

        for inst_off in 0..instance_count {
            let instance_idx = first_instance.wrapping_add(inst_off);
            let mut in_prim_id = 0u32;
            run_verts.clear();

            let mut elem = 0u32;
            while elem < count {
                let lanes = ((count - elem) as usize).min(wave_width as usize);
                let mut exec_mask = if lanes == 64 {
                    u64::MAX
                } else {
                    (1u64 << lanes) - 1
                };
                let mut restart_mask = 0u64;

                for lane in 0..lanes {
                    let e = (first_elem as u64) + (elem as u64) + (lane as u64);
                    let vidx = if indexed {
                        let raw_u32 =
                            unsafe { read_index_val(ib_ptr, ib_size, e, ib_is_u16, ib_is_u8) };
                        let is_restart = eff_prim_restart
                            && ((ib_is_u16 && raw_u32 == 0xFFFF)
                                || (ib_is_u8 && raw_u32 == 0xFF)
                                || (!ib_is_u16 && !ib_is_u8 && raw_u32 == 0xFFFF_FFFF));
                        if is_restart {
                            restart_mask |= 1u64 << lane;
                            exec_mask &= !(1u64 << lane);
                            0i64
                        } else {
                            (raw_u32 as i64) + (vertex_offset as i64)
                        }
                    } else {
                        e as i64
                    };
                    self.state.vs_scratch.vertex_indices.0[lane] = vidx as i32;
                    self.state.vs_scratch.fetch_indices[lane] = vidx;
                    self.state.vs_scratch.out_point_size.0[lane] = 1.0;
                    self.state.vs_scratch.out_layer.0[lane] = 0;
                }

                let t_vs = if stats_on { Some(Instant::now()) } else { None };
                let mut gs_vb_scratch = core::mem::MaybeUninit::uninit();
                let (eff_vbindings, eff_vattrs, eff_vattr_count) =
                    self.resolve_vertex_input(pipe, &mut gs_vb_scratch);
                let gs_vb_ptr = eff_vbindings as *const [Option<VertexBindingDesc>; 16];
                let gs_va_ptr = eff_vattrs as *const [Option<VertexAttrDesc>; 16];
                gather_vertex_inputs_soa_descs(
                    unsafe { &*gs_vb_ptr },
                    unsafe { &*gs_va_ptr },
                    eff_vattr_count,
                    vbs,
                    &self.state.vs_scratch.fetch_indices,
                    lanes,
                    first_instance,
                    inst_off,
                    pipe.vs.input_loc_mask,
                    pipe.vs.input_int_loc_mask,
                    &mut self.state.vs_scratch.in_attrs.0,
                );

                if exec_mask != 0 {
                    let view_idx = if pipe.pre_raster_view_index_from_device_index {
                        0
                    } else {
                        self.state.current_view_index
                    };
                    self.run_cp_vs_wave(
                        pipe,
                        wave_width,
                        instance_idx,
                        exec_mask,
                        desc_ptr_for_vs,
                        base_vertex,
                        first_instance,
                        draw_index,
                        false,
                        view_idx,
                    );
                }
                if let Some(t0) = t_vs {
                    crate::stats::STATS
                        .verts
                        .fetch_add(lanes as u64, Ordering::Relaxed);
                    crate::stats::STATS
                        .cp_vs_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }

                for lane in 0..lanes {
                    if (restart_mask & (1u64 << lane)) != 0 {
                        flush_gs_run!(in_prim_id);
                        continue;
                    }
                    let mut gv = GsInVertex {
                        pos: [
                            self.state.vs_scratch.out_pos.0[lane],
                            self.state.vs_scratch.out_pos.0[64 + lane],
                            self.state.vs_scratch.out_pos.0[128 + lane],
                            self.state.vs_scratch.out_pos.0[192 + lane],
                        ],
                        point_size: self.state.vs_scratch.out_point_size.0[lane],
                        layer: if pipe.vs.writes_layer {
                            self.state.vs_scratch.out_layer.0[lane]
                        } else {
                            0
                        },
                        ..GsInVertex::default()
                    };
                    for c in 0..vs_to_gs_varyings {
                        gv.attrs[c] = self.state.vs_scratch.out_attrs.0[c * 64 + lane];
                    }
                    for c in 0..vs_clip_n {
                        gv.clip_dist[c] = self.state.vs_scratch.out_clip_dist.0[c * 64 + lane];
                    }
                    for c in 0..vs_cull_n {
                        gv.cull_dist[c] = self.state.vs_scratch.out_cull_dist.0[c * 64 + lane];
                    }
                    run_verts.push(gv);
                }

                elem += lanes as u32;
            }
            flush_gs_run!(in_prim_id);
        }

        self.state.vs_scratch.gs_run_verts = run_verts;
        self.state.vs_scratch.gs_out_verts = out_verts;
    }

    /// Publish all staged 64×64 super-tile `BinBlock`s to the lock-free `SuperTileScheduler`
    /// in one batched pass (single `in_flight` update + single `wake_all`).
    pub(super) fn flush_pending_rast(&mut self) {
        let dirty_n = self.state.cp_dirty_count;
        if dirty_n == 0 {
            if self.state.cp_published_since_wake > 0 {
                self.state.cp_published_since_wake = 0;
                self.shared.scheduler.wake_all();
            }
            return;
        }
        let t_bin = if crate::stats::enabled() {
            Some(Instant::now())
        } else {
            None
        };

        // First count non-empty open blocks and add in-flight work BEFORE enqueuing so
        // `in_flight_tile_waves` can never momentarily hit 0 mid-flush.
        let mut published = 0u64;
        for i in 0..dirty_n {
            let st_idx = self.state.cp_dirty_sts[i] as usize;
            if self.state.cp_open_blocks[st_idx] != NONE_IDX {
                published += 1;
            }
        }
        if published > 0 {
            self.shared.graphics_arena.add_in_flight_work(published);
        }
        for i in 0..dirty_n {
            let st_idx = self.state.cp_dirty_sts[i] as usize;
            self.state.cp_dirty_bits[st_idx >> 6] &= !(1u64 << (st_idx & 63));
            let blk_idx = self.state.cp_open_blocks[st_idx];
            if blk_idx != NONE_IDX {
                self.state.cp_open_blocks[st_idx] = NONE_IDX;
                self.shared
                    .graphics_arena
                    .st_sched
                    .enqueue_block(st_idx, blk_idx);
            }
        }
        self.state.cp_dirty_count = 0;
        let wake = published > 0 || self.state.cp_published_since_wake > 0;
        self.state.cp_published_since_wake = 0;
        self.state.cp_staged_tris = 0;
        if wake {
            self.shared.scheduler.wake_all();
        }
        if let Some(t0) = t_bin {
            crate::stats::STATS
                .cp_bin_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }

    pub(super) fn record_xfb_primitive<F>(
        &mut self,
        layout: &XfbLayout,
        stream: usize,
        vert_count: usize,
        read_u32: F,
    ) where
        F: Fn(usize, XfbSource) -> u32,
    {
        if stream >= 4 {
            return;
        }
        let view_ord = self.state.current_view_ord as usize;
        if let Some((ref qp, qidx)) = self.state.active_prim_gen_queries[stream] {
            let qi = qidx as usize + view_ord;
            if qi < qp.values.len() {
                qp.values[qi].fetch_add(1, Ordering::Relaxed);
            }
        }
        if let Some((ref qp, qidx)) = self.state.active_xfb_queries[stream] {
            let base = (qidx as usize + view_ord) * 2;
            if base + 1 < qp.values.len() {
                qp.values[base + 1].fetch_add(1, Ordering::Relaxed);
            }
        }
        if !self.state.xfb_active || !layout.active {
            return;
        }
        let mut any_buf = false;
        for b in 0..4usize {
            if layout.buffer_used[b]
                && layout.buffer_stream[b] as usize == stream
                && layout.buffer_strides[b] > 0
            {
                any_buf = true;
                let need = (vert_count as u64).saturating_mul(layout.buffer_strides[b] as u64);
                if self.state.xfb_ptrs[b].is_null()
                    || self.state.xfb_cursors[b].saturating_add(need) > self.state.xfb_sizes[b]
                {
                    return;
                }
            }
        }
        if !any_buf {
            return;
        }
        for vi in 0..vert_count {
            for e in &layout.entries {
                if e.stream as usize != stream {
                    continue;
                }
                let b = e.buffer as usize;
                let stride = layout.buffer_strides[b] as u64;
                if stride == 0 {
                    continue;
                }
                let dst_off = self.state.xfb_cursors[b]
                    .saturating_add((vi as u64).saturating_mul(stride))
                    .saturating_add(e.offset as u64);
                if dst_off.saturating_add(e.size as u64) <= self.state.xfb_sizes[b] {
                    let bits = read_u32(vi, e.source);
                    unsafe {
                        let ptr = self.state.xfb_ptrs[b].add(dst_off as usize);
                        if e.size == 2 {
                            core::ptr::write_unaligned(ptr as *mut u16, bits as u16);
                        } else {
                            core::ptr::write_unaligned(ptr as *mut u32, bits);
                        }
                    }
                }
            }
        }
        for b in 0..4usize {
            if layout.buffer_used[b]
                && layout.buffer_stream[b] as usize == stream
                && layout.buffer_strides[b] > 0
            {
                self.state.xfb_cursors[b] = self.state.xfb_cursors[b].saturating_add(
                    (vert_count as u64).saturating_mul(layout.buffer_strides[b] as u64),
                );
            }
        }
        if let Some((ref qp, qidx)) = self.state.active_xfb_queries[stream] {
            let base = (qidx as usize + view_ord) * 2;
            if base < qp.values.len() {
                qp.values[base].fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    pub(super) fn record_xfb_clip_verts(
        &mut self,
        layout: &XfbLayout,
        stream: usize,
        verts: &[&ClipVertex],
        prim_id: u32,
    ) {
        self.record_xfb_primitive(layout, stream, verts.len(), |vi, src| {
            let v = verts[vi];
            match src {
                XfbSource::Varying(s) => {
                    v.varyings.get(s as usize).copied().unwrap_or(0.0).to_bits()
                }
                XfbSource::Position(c) => v.pos[c as usize].to_bits(),
                XfbSource::PointSize => v.point_size.to_bits(),
                XfbSource::ClipDistance(c) => v.clip_dist[c as usize].to_bits(),
                XfbSource::CullDistance(c) => v.cull_dist[c as usize].to_bits(),
                XfbSource::PrimitiveId => prim_id,
                XfbSource::Layer => v.layer,
                XfbSource::ViewportIndex => v.viewport_index,
            }
        });
    }

    pub(super) fn record_xfb_gs_verts(
        &mut self,
        layout: &XfbLayout,
        stream: usize,
        verts: &[&GsOutVertex],
    ) {
        self.record_xfb_primitive(layout, stream, verts.len(), |vi, src| {
            let v = verts[vi];
            match src {
                XfbSource::Varying(s) => v.attrs.get(s as usize).copied().unwrap_or(0.0).to_bits(),
                XfbSource::Position(c) => v.pos[c as usize].to_bits(),
                XfbSource::PointSize => v.point_size.to_bits(),
                XfbSource::ClipDistance(c) => v.clip_dist[c as usize].to_bits(),
                XfbSource::CullDistance(c) => v.cull_dist[c as usize].to_bits(),
                XfbSource::PrimitiveId => v.prim_id,
                XfbSource::Layer => v.layer,
                XfbSource::ViewportIndex => v.viewport_index,
            }
        });
    }

    pub(super) fn execute_draw_indirect(
        &mut self,
        indexed: bool,
        buffer_raw: u64,
        offset: u64,
        draw_count: u32,
        stride: u32,
    ) {
        if draw_count == 0 {
            return;
        }
        if self.state.async_mem_write_dirty {
            self.flush_and_wait_idle();
        }
        let buf_h = GenHandle(buffer_raw);
        let (buf_ptr, buf_size) = {
            let bufs = self.shared.pools.buffers.lock().unpoisoned();
            match bufs.get(buf_h.slot(), buf_h.generation()) {
                Some(b) if !b.bound_ptr.is_null() => (b.bound_ptr as *const u8, b.bound_size),
                _ => return,
            }
        };
        self.execute_draw_indirect_ptr(
            indexed,
            buf_ptr,
            buf_size,
            offset,
            draw_count,
            stride as u64,
        );
    }

    pub(super) fn execute_draw_indirect_ptr(
        &mut self,
        indexed: bool,
        buf_ptr: *const u8,
        buf_size: u64,
        offset: u64,
        draw_count: u32,
        stride: u64,
    ) {
        let cmd_size: u64 = if indexed { 20 } else { 16 };
        let step = stride.max(cmd_size);
        for d in 0..draw_count {
            let Some(off) = (d as u64)
                .checked_mul(step)
                .and_then(|s| offset.checked_add(s))
            else {
                break;
            };
            if off.checked_add(cmd_size).is_none_or(|end| end > buf_size) {
                break;
            }
            if indexed {
                let cmd = unsafe {
                    core::ptr::read_unaligned(
                        buf_ptr.add(off as usize) as *const sys::VkDrawIndexedIndirectCommand
                    )
                };
                self.execute_draw(
                    true,
                    cmd.indexCount,
                    cmd.instanceCount,
                    cmd.firstIndex,
                    cmd.vertexOffset,
                    cmd.firstInstance,
                    d,
                );
            } else {
                let cmd = unsafe {
                    core::ptr::read_unaligned(
                        buf_ptr.add(off as usize) as *const sys::VkDrawIndirectCommand
                    )
                };
                self.execute_draw(
                    false,
                    cmd.vertexCount,
                    cmd.instanceCount,
                    cmd.firstVertex,
                    0,
                    cmd.firstInstance,
                    d,
                );
            }
        }
    }

    pub(super) fn dispatch_compute_base(&mut self, base_wg: [u32; 3], p: CmdDispatchPayload) {
        if p.group_count_x == 0 || p.group_count_y == 0 || p.group_count_z == 0 {
            return;
        }
        let Some(shader) = self.state.bound_compute_pipeline.clone() else {
            return;
        };
        self.state.gpu_work_dirty = true;
        self.state.async_mem_write_dirty = true;

        // Fast path: reuse the previously populated `ComputeDispatchState` slot when it has
        // already finished (`!slot_in_flight`) and pipeline, descriptors (lock-free
        // `update_version` check), buffer bindings, and push constants are unchanged.
        let cur_desc_epoch = self.shared.pools.combined_descriptor_epoch();
        let cur_buf_epoch = self.shared.pools.buffer_epoch.load(Ordering::Acquire);
        let mut cur_set_versions = [0u64; MAX_DESCRIPTOR_SETS];
        let mut sets_unchanged = cur_desc_epoch == self.state.cached_comp_desc_epoch;
        for s in 0..MAX_DESCRIPTOR_SETS {
            if (self.state.push_desc_mask_comp & (1u8 << s)) == 0 {
                let h = self.state.bound_compute_sets[s];
                if h.matches_kind(HandleKind::DescriptorSet) {
                    let v = unsafe {
                        self.shared
                            .pools
                            .desc_sets
                            .get_ref_lockfree(h.slot(), h.generation())
                            .map_or(u64::MAX, |slot| slot.update_version.load(Ordering::Acquire))
                    };
                    cur_set_versions[s] = v;
                    if v == u64::MAX || v != self.state.cached_comp_set_versions[s] {
                        sets_unchanged = false;
                    }
                }
            }
        }
        let reused_slot = if !self.state.comp_state_dirty
            && sets_unchanged
            && cur_buf_epoch == self.state.cached_comp_buf_epoch
        {
            self.state
                .last_comp_state_slot
                .filter(|&prev| !unsafe { self.shared.arena.slot_in_flight(prev) })
        } else {
            None
        };

        let (state_slot, need_populate) = if let Some(prev) = reused_slot {
            (prev, false)
        } else {
            // Wrap cleanly around the compute state ring using per-slot completion tracking:
            // only wait if this specific oldest slot still has active jobs, avoiding a full
            // multi-core pipeline bubble every STATE_RING_CAP (256) dispatches.
            let slot = self.state.next_state_slot % STATE_RING_CAP;
            self.state.next_state_slot = slot + 1;
            while unsafe { self.shared.arena.slot_in_flight(slot) } {
                if let Some(j) = self.shared.scheduler.backend_shader.try_pop() {
                    self.shared
                        .arena
                        .execute_backend_job(self.shared.arena.cp_cu_id(), j.payload_index);
                    self.shared.scheduler.finish_inline_job();
                } else {
                    self.shared.scheduler.wake_all();
                    core::hint::spin_loop();
                    if unsafe { self.shared.arena.slot_in_flight(slot) } {
                        thread::yield_now();
                    }
                }
            }
            (slot, true)
        };

        let wave_width = self.shared.wave_width.lanes() as u32;
        let local_size = shader.local_size;
        let wg_invocations = local_size[0]
            .saturating_mul(local_size[1])
            .saturating_mul(local_size[2])
            .max(1);
        let total_wgs = (p.group_count_x as u64)
            .saturating_mul(p.group_count_y as u64)
            .saturating_mul(p.group_count_z as u64);
        let _trace_cd = crate::perfetto::scope_frame_args(
            crate::perfetto::Category::Cp,
            crate::perfetto::EventName::ComputeDispatch,
            total_wgs,
            0,
        );
        if crate::stats::profile_enabled() {
            crate::stats::record_compute_dispatch(
                shader.entry_fn as usize,
                local_size,
                shader.has_control_barrier,
                shader.spill_frame_bytes as u32,
                total_wgs,
            );
        }
        if let Some((ref qp, qidx)) = self.state.active_pipe_stats_query {
            qp.add_stat(
                qidx,
                sys::VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT,
                total_wgs.saturating_mul(wg_invocations as u64),
            );
        }

        unsafe {
            let dst_state = self.shared.arena.state_mut(state_slot);
            if need_populate {
                dst_state.shader = Some(Arc::clone(&shader));
                let has_refs = if self.state.bound_compute_is_db {
                    let db_refs = self.populate_db_descriptor_table(
                        &self.state.comp_db_sets,
                        &self.state.comp_db_embedded,
                        &self.state.bound_compute_db_immutable_samplers,
                        &mut dst_state.descriptors,
                        &mut dst_state.db_embedded_refs,
                    );
                    let push_refs = if self.state.push_desc_mask_comp != 0 {
                        const EMPTY_SETS: [GenHandle; MAX_DESCRIPTOR_SETS] =
                            [GenHandle::NULL; MAX_DESCRIPTOR_SETS];
                        self.populate_descriptor_table(
                            &EMPTY_SETS,
                            &self.state.bound_compute_dyn_offsets,
                            self.state.push_desc_mask_comp,
                            &self.state.push_desc_comp,
                            &mut dst_state.descriptors,
                            &mut dst_state.populated_buf_masks,
                            &mut dst_state.populated_img_masks,
                            &mut dst_state.populated_samp_masks,
                            &mut dst_state.ext_desc_refs,
                            &mut dst_state.ext_dyn_page0,
                            &mut dst_state.inline_ubo_refs,
                        )
                    } else {
                        clear_populated_traditional_descriptors(
                            &mut dst_state.descriptors,
                            &mut dst_state.populated_buf_masks,
                            &mut dst_state.populated_img_masks,
                            &mut dst_state.populated_samp_masks,
                            &mut dst_state.ext_desc_refs,
                            &mut dst_state.inline_ubo_refs,
                        );
                        false
                    };
                    db_refs || push_refs
                } else {
                    clear_db_descriptors(
                        &mut dst_state.descriptors,
                        &mut dst_state.db_embedded_refs,
                    );
                    self.populate_descriptor_table(
                        &self.state.bound_compute_sets,
                        &self.state.bound_compute_dyn_offsets,
                        self.state.push_desc_mask_comp,
                        &self.state.push_desc_comp,
                        &mut dst_state.descriptors,
                        &mut dst_state.populated_buf_masks,
                        &mut dst_state.populated_img_masks,
                        &mut dst_state.populated_samp_masks,
                        &mut dst_state.ext_desc_refs,
                        &mut dst_state.ext_dyn_page0,
                        &mut dst_state.inline_ubo_refs,
                    )
                };
                if has_refs {
                    self.state.comp_has_desc_refs = true;
                    self.state.comp_desc_ref_hwm = self.state.comp_desc_ref_hwm.max(state_slot + 1);
                }
                if !shader.sample_sites.is_empty() {
                    shader.resolve_sampler_sites(
                        &mut dst_state.descriptors,
                        &self.shared.sampler_cache,
                    );
                }
                dst_state.push_constants = self.state.push_constants_compute;
                dst_state.push_constants_size = self.state.push_constants_compute_size;
                self.state.comp_state_dirty = false;
                self.state.last_comp_state_slot = Some(state_slot);
                self.state.cached_comp_desc_epoch = cur_desc_epoch;
                self.state.cached_comp_buf_epoch = cur_buf_epoch;
                self.state.cached_comp_set_versions = cur_set_versions;
            }
            let comp_bm = dst_state.populated_buf_masks;
            let comp_im = dst_state.populated_img_masks;
            // Invalidate tracked color_packed/depth_packed/hiz if this compute dispatch may write
            // memory and binds an image/buffer (inline 0..16 or paged extended) overlapping any
            // tracked attachment (depth/stencil images cannot be written via storage images).
            let c_owner = self.shared.graphics_arena.color_packed.owner_ptr();
            let d_owner = self.shared.graphics_arena.depth_packed.owner_ptr();
            let h_owner = self.shared.graphics_arena.hiz.owner_ptr();
            let sd_any = self.shared.graphics_arena.subpass_dirty.any_tracked();
            let st_any = self.shared.graphics_arena.stencil_dirty.any_tracked();
            if shader.has_mem_writes && ((c_owner | d_owner | h_owner) != 0 || sd_any || st_any) {
                if self.state.bound_compute_is_db {
                    if c_owner != 0 {
                        self.shared.graphics_arena.color_packed.invalidate_all();
                    }
                    if d_owner != 0 {
                        self.shared.graphics_arena.depth_packed.invalidate_all();
                    }
                    if h_owner != 0 {
                        self.shared.graphics_arena.hiz.invalidate_all();
                    }
                    if sd_any {
                        self.shared
                            .graphics_arena
                            .subpass_dirty
                            .invalidate_range(0, usize::MAX);
                    }
                    if st_any {
                        self.shared
                            .graphics_arena
                            .stencil_dirty
                            .invalidate_range(0, usize::MAX);
                    }
                } else {
                    let check_img = |img: &DescriptorImageBinding| {
                        let ip = img.ptr as usize;
                        if ip != 0 && vrooom_jit::has_write_texel(img) {
                            if ip == c_owner {
                                self.shared.graphics_arena.color_packed.invalidate_all();
                            }
                            if sd_any {
                                self.shared
                                    .graphics_arena
                                    .subpass_dirty
                                    .invalidate_ptr(img.ptr);
                            }
                        }
                    };
                    let check_buf = |buf: &DescriptorBufferBinding| {
                        let bp = buf.ptr as usize;
                        let bend = bp.saturating_add(buf.size as usize);
                        if bp != 0 {
                            if c_owner >= bp && c_owner < bend {
                                self.shared.graphics_arena.color_packed.invalidate_all();
                            }
                            if d_owner >= bp && d_owner < bend {
                                self.shared.graphics_arena.depth_packed.invalidate_all();
                            }
                            if h_owner >= bp && h_owner < bend {
                                self.shared.graphics_arena.hiz.invalidate_all();
                            }
                            if sd_any {
                                self.shared
                                    .graphics_arena
                                    .subpass_dirty
                                    .invalidate_range(bp, bend);
                            }
                            if st_any {
                                self.shared
                                    .graphics_arena
                                    .stencil_dirty
                                    .invalidate_range(bp, bend);
                            }
                        }
                    };
                    for s in 0..MAX_DESCRIPTOR_SETS {
                        let mut im = comp_im[s];
                        while im != 0 {
                            let b = im.trailing_zeros() as usize;
                            im &= im - 1;
                            check_img(&dst_state.descriptors.images[s][b]);
                        }
                        let mut bm = comp_bm[s];
                        while bm != 0 {
                            let b = bm.trailing_zeros() as usize;
                            bm &= bm - 1;
                            check_buf(&dst_state.descriptors.buffers[s][b]);
                        }
                        if let Some(ref ext) = dst_state.ext_desc_refs[s] {
                            for (p_idx, page_opt) in ext.images.pages.iter().enumerate() {
                                let Some(page) = page_opt else {
                                    continue;
                                };
                                if !page.has_writable {
                                    continue;
                                }
                                if !sd_any
                                    && !page.overlaps_va(
                                        c_owner as u64,
                                        (c_owner as u64).saturating_add(1),
                                    )
                                {
                                    continue;
                                }
                                let start = if p_idx == 0 { MAX_BINDINGS_PER_SET } else { 0 };
                                let end = ((ext.images.len as usize)
                                    .saturating_sub(p_idx << DESC_PAGE_SHIFT))
                                .min(DESC_PAGE_SIZE);
                                for img in &page.slots[start..end] {
                                    check_img(img);
                                }
                            }
                            let has_p0_override =
                                !dst_state.descriptors.set_ext[s].buffers_page0.is_null();
                            if has_p0_override {
                                if let Some(ref p0) = dst_state.ext_dyn_page0[s] {
                                    let end = (ext.buffers.len as usize).min(DESC_PAGE_SIZE);
                                    for buf in &p0[MAX_BINDINGS_PER_SET..end] {
                                        check_buf(buf);
                                    }
                                }
                            }
                            for (p_idx, page_opt) in ext.buffers.pages.iter().enumerate() {
                                if p_idx == 0 && has_p0_override {
                                    continue;
                                }
                                let Some(page) = page_opt else {
                                    continue;
                                };
                                if !sd_any && !st_any {
                                    let c_hit = c_owner != 0
                                        && page.overlaps_va(
                                            c_owner as u64,
                                            (c_owner as u64).saturating_add(1),
                                        );
                                    let d_hit = d_owner != 0
                                        && page.overlaps_va(
                                            d_owner as u64,
                                            (d_owner as u64).saturating_add(1),
                                        );
                                    let h_hit = h_owner != 0
                                        && page.overlaps_va(
                                            h_owner as u64,
                                            (h_owner as u64).saturating_add(1),
                                        );
                                    if !(c_hit || d_hit || h_hit) {
                                        continue;
                                    }
                                }
                                let start = if p_idx == 0 { MAX_BINDINGS_PER_SET } else { 0 };
                                let end = ((ext.buffers.len as usize)
                                    .saturating_sub(p_idx << DESC_PAGE_SHIFT))
                                .min(DESC_PAGE_SIZE);
                                for buf in &page.slots[start..end] {
                                    check_buf(buf);
                                }
                            }
                        }
                    }
                }
            }
            dst_state.base_workgroups = base_wg;
            dst_state.num_workgroups = [p.group_count_x, p.group_count_y, p.group_count_z];
            dst_state.total_wgs = total_wgs;
            dst_state.wg_invocations = wg_invocations;
            dst_state.wave_width = wave_width;
            dst_state.next_wg.store(0, Ordering::Release);
        }

        let num_workers = self.shared.arena.num_workers();

        // Tier 0 wave fan-out: when there are fewer workgroups than worker cores AND the shader
        // uses neither coroutines (`OpControlBarrier` / cross-strip subgroups) nor Workgroup LDS,
        // fan out individual waves across CUs.
        let use_tier0_wave_fanout = !shader.needs_coroutine()
            && shader.workgroup_mem_bytes == 0
            && total_wgs < (num_workers as u64)
            && wg_invocations > wave_width;

        if !use_tier0_wave_fanout {
            // Fast path for single-workgroup dispatches:
            // - Tiny coroutine-free 1-wave dispatches always run inline on CP's dedicated CU.
            // - Any 1-WG dispatch (including barrier/subgroup reductions like RMSNorm/Softmax)
            //   runs inline when no other worker jobs are in flight, avoiding MPMC enqueue +
            //   futex wakeup + barrier spin round-trip latency with zero parallelism loss.
            if total_wgs == 1
                && ((wg_invocations <= wave_width && !shader.needs_coroutine())
                    || self.shared.scheduler.in_flight_count() == 0)
            {
                unsafe {
                    self.shared
                        .arena
                        .slot_active_jobs(state_slot)
                        .store(1, Ordering::Release);
                }
                self.shared
                    .arena
                    .execute_cu_workgroups(self.shared.arena.cp_cu_id(), state_slot);
                return;
            }
            // Dedicated CU workgroup-pull: enqueue at most `min(total_wgs, num_workers)` CU jobs.
            // Each worker pulls workgroups atomically from `state.next_wg` with O(1) queue pressure.
            let cu_jobs = (total_wgs as usize).min(num_workers).max(1);
            let active_jobs = unsafe { self.shared.arena.slot_active_jobs(state_slot) };
            active_jobs.store(cu_jobs as u32, Ordering::Release);
            struct UnenqueuedGuard<'a> {
                active: &'a AtomicU32,
                remaining: u32,
            }
            impl Drop for UnenqueuedGuard<'_> {
                fn drop(&mut self) {
                    if self.remaining > 0 {
                        self.active.fetch_sub(self.remaining, Ordering::AcqRel);
                    }
                }
            }
            let mut guard = UnenqueuedGuard {
                active: active_jobs,
                remaining: cu_jobs as u32,
            };
            for _ in 0..cu_jobs {
                let mut stage_job = StageJob {
                    epoch: self.state.epoch,
                    stage: PipelineStage::BackendShader,
                    payload_index: CU_WORKGROUP_JOB_TAG | (state_slot as u32),
                    count: 1,
                };
                loop {
                    match self.shared.scheduler.enqueue(stage_job) {
                        Ok(()) => {
                            guard.remaining -= 1;
                            break;
                        }
                        Err(returned) => {
                            stage_job = returned;
                            self.shared.scheduler.wake_all();
                            if let Some(j) = self.shared.scheduler.backend_shader.try_pop() {
                                self.shared.arena.execute_backend_job(
                                    self.shared.arena.cp_cu_id(),
                                    j.payload_index,
                                );
                                self.shared.scheduler.finish_inline_job();
                            } else {
                                thread::yield_now();
                            }
                        }
                    }
                }
            }
            self.shared.scheduler.wake_n(cu_jobs);
            return;
        }

        let mut pushed_since_wake = 0u32;
        for wz in 0..p.group_count_z {
            for wy in 0..p.group_count_y {
                for wx in 0..p.group_count_x {
                    let mut base = 0u32;
                    while base < wg_invocations {
                        let lanes = (wg_invocations - base).min(wave_width);
                        let exec_mask = if lanes == 64 {
                            u64::MAX
                        } else {
                            (1u64 << lanes) - 1
                        };
                        let wave_job = ComputeWaveJob {
                            state_slot: state_slot as u32,
                            workgroup_id: [
                                base_wg[0].wrapping_add(wx),
                                base_wg[1].wrapping_add(wy),
                                base_wg[2].wrapping_add(wz),
                            ],
                            local_linear_base: base,
                            exec_mask,
                        };

                        // Acquire a free wave slot; under backpressure help drain a job inline!
                        let slot = loop {
                            if let Some(s) = self.shared.arena.alloc_wave(wave_job) {
                                break s;
                            }
                            if let Some(j) = self.shared.scheduler.backend_shader.try_pop() {
                                self.shared.arena.execute_backend_job(
                                    self.shared.arena.cp_cu_id(),
                                    j.payload_index,
                                );
                                self.shared.scheduler.finish_inline_job();
                            } else {
                                thread::yield_now();
                            }
                        };

                        let mut stage_job = StageJob {
                            epoch: self.state.epoch,
                            stage: PipelineStage::BackendShader,
                            payload_index: slot,
                            count: 1,
                        };
                        unsafe {
                            self.shared
                                .arena
                                .slot_active_jobs(state_slot)
                                .fetch_add(1, Ordering::Release);
                        }
                        loop {
                            match self.shared.scheduler.enqueue(stage_job) {
                                Ok(()) => break,
                                Err(returned) => {
                                    stage_job = returned;
                                    self.shared.scheduler.wake_all();
                                    thread::yield_now();
                                }
                            }
                        }

                        pushed_since_wake += 1;
                        if pushed_since_wake >= 16 {
                            self.shared.scheduler.wake_all();
                            pushed_since_wake = 0;
                        }
                        base = base.saturating_add(wave_width);
                    }
                }
            }
        }
        if pushed_since_wake > 0 {
            self.shared.scheduler.wake_all();
        }
    }
}
