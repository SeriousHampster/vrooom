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

//! Command Processor draw execution (`execute_draw` and `execute_draw_one_view`).

use super::*;

impl CpTokenSink<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_draw(
        &mut self,
        indexed: bool,
        count: u32,
        instance_count: u32,
        first_elem: u32,
        vertex_offset: i32,
        first_instance: u32,
        draw_index: u32,
    ) {
        let prof_t0 = if crate::stats::profile_enabled() {
            Some(Instant::now())
        } else {
            None
        };
        let vm = self.state.active_view_mask;
        if vm == 0 {
            self.state.current_view_index = 0;
            self.state.current_view_ord = 0;
            self.execute_draw_one_view(
                indexed,
                count,
                instance_count,
                first_elem,
                vertex_offset,
                first_instance,
                draw_index,
            );
            if let Some(t0) = prof_t0 {
                crate::stats::PROF
                    .cp_draw_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                crate::stats::PROF.cp_draws.fetch_add(1, Ordering::Relaxed);
            }
            return;
        }
        let mut m = vm;
        let mut ord = 0u32;
        while m != 0 {
            let v = m.trailing_zeros();
            m &= m - 1;
            self.state.current_view_index = v;
            self.state.current_view_ord = ord;
            self.execute_draw_one_view(
                indexed,
                count,
                instance_count,
                first_elem,
                vertex_offset,
                first_instance,
                draw_index,
            );
            ord += 1;
        }
        self.state.current_view_index = 0;
        self.state.current_view_ord = 0;
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_draw_one_view(
        &mut self,
        indexed: bool,
        count: u32,
        instance_count: u32,
        first_elem: u32,
        vertex_offset: i32,
        first_instance: u32,
        draw_index: u32,
    ) {
        if count == 0 || instance_count == 0 {
            return;
        }
        self.state.trace_rp_draws = self.state.trace_rp_draws.wrapping_add(1);
        let _trace_draw = crate::perfetto::scope_tile(
            crate::perfetto::Category::Cp,
            crate::perfetto::EventName::Draw,
            (count as u64).saturating_mul(instance_count as u64) / 3,
            count as u64,
        );
        let stats_on = crate::stats::enabled();
        if stats_on {
            crate::stats::STATS.draws.fetch_add(1, Ordering::Relaxed);
            if indexed {
                crate::stats::STATS
                    .indexed_draws
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
        let Some(pipe) = self.state.bound_graphics_pipeline.clone() else {
            if stats_on {
                crate::stats::STATS
                    .draws_skipped_pipe
                    .fetch_add(1, Ordering::Relaxed);
            }
            return;
        };

        // Resolve vertex buffers & optional index buffer via CP cache (lock-free when unchanged).
        let cur_buf_epoch = self.shared.pools.buffer_epoch.load(Ordering::Acquire);
        if cur_buf_epoch != self.state.cached_buf_epoch {
            self.state.vb_dirty_mask = u16::MAX;
            self.state.ib_dirty = true;
            self.state.cached_buf_epoch = cur_buf_epoch;
        }
        let need_ib_resolve = indexed && self.state.ib_dirty;
        if self.state.vb_dirty_mask != 0 || need_ib_resolve {
            let bufs = self.shared.pools.buffers.lock().unwrap();
            let mut m = self.state.vb_dirty_mask;
            while m != 0 {
                let b = m.trailing_zeros() as usize;
                m &= m - 1;
                let mut resolved = ResolvedVertexBuffer::default();
                let h = self.state.bound_vb_handles[b];
                if h.matches_kind(HandleKind::Buffer) {
                    if let Some(buf) = bufs.get(h.slot(), h.generation()) {
                        let off = self.state.bound_vb_offsets[b];
                        if !buf.bound_ptr.is_null() && off <= buf.bound_size {
                            let avail = buf.bound_size - off;
                            let req_sz = self.state.bound_vb_sizes[b];
                            let eff_size = if req_sz == u64::MAX {
                                avail
                            } else {
                                avail.min(req_sz)
                            };
                            resolved = ResolvedVertexBuffer {
                                ptr: unsafe { buf.bound_ptr.add(off as usize) },
                                size: eff_size,
                            };
                        }
                    }
                } else if self.state.bound_vb_addrs[b] != 0
                    && vrooom_jit::validate_device_addr_range(
                        self.state.bound_vb_addrs[b],
                        self.state.bound_vb_sizes[b],
                    )
                {
                    resolved = ResolvedVertexBuffer {
                        ptr: self.state.bound_vb_addrs[b] as *const u8,
                        size: self.state.bound_vb_sizes[b],
                    };
                }
                self.state.cached_vbs[b] = resolved;
            }
            self.state.vb_dirty_mask = 0;
            if need_ib_resolve {
                let mut resolved = ResolvedVertexBuffer::default();
                let h = self.state.bound_ib_handle;
                if h.matches_kind(HandleKind::Buffer) {
                    if let Some(buf) = bufs.get(h.slot(), h.generation()) {
                        let off = self.state.bound_ib_offset;
                        if !buf.bound_ptr.is_null() && off <= buf.bound_size {
                            let avail = buf.bound_size - off;
                            let eff_sz = if self.state.bound_ib_size == u64::MAX {
                                avail
                            } else {
                                avail.min(self.state.bound_ib_size)
                            };
                            resolved = ResolvedVertexBuffer {
                                ptr: unsafe { buf.bound_ptr.add(off as usize) },
                                size: eff_sz,
                            };
                        }
                    }
                } else if self.state.bound_ib_addr != 0
                    && vrooom_jit::validate_device_addr_range(
                        self.state.bound_ib_addr,
                        self.state.bound_ib_size,
                    )
                {
                    resolved = ResolvedVertexBuffer {
                        ptr: self.state.bound_ib_addr as *const u8,
                        size: self.state.bound_ib_size,
                    };
                }
                self.state.cached_ib = resolved;
                self.state.ib_dirty = false;
            }
        }
        let vbs = self.state.cached_vbs;
        let ib_ptr: *const u8 = if indexed { self.state.cached_ib.ptr } else { core::ptr::null() };
        let ib_size: u64 = if indexed { self.state.cached_ib.size } else { 0 };
        if indexed && ib_ptr.is_null() {
            if stats_on {
                crate::stats::STATS
                    .draws_skipped_ib
                    .fetch_add(1, Ordering::Relaxed);
            }
            return;
        }

        // Resolve static vs dynamic pipeline state (up to MAX_VIEWPORTS = 16).
        let dm = pipe.dynamic_state_mask;
        let render_area = self.state.render_area;
        let active_vps = {
            let vp_count = if (dm & DYN_VIEWPORT_WITH_COUNT) != 0 {
                self.state.dynamic_viewport_count
            } else {
                pipe.static_viewport_count as usize
            }
            .clamp(1, MAX_VIEWPORTS);
            let sc_count = if (dm & DYN_SCISSOR_WITH_COUNT) != 0 {
                self.state.dynamic_scissor_count
            } else {
                pipe.static_scissor_count as usize
            }
            .clamp(1, MAX_VIEWPORTS);
            let default_vp = Viewport {
                x: render_area.min_x as f32,
                y: render_area.min_y as f32,
                width: (render_area.max_x - render_area.min_x).max(0) as f32,
                height: (render_area.max_y - render_area.min_y).max(0) as f32,
                min_depth: 0.0,
                max_depth: 1.0,
                negative_one_to_one: pipe.negative_one_to_one,
            };
            let mut vps = [default_vp; MAX_VIEWPORTS];
            let mut crs = [PixelRect::default(); MAX_VIEWPORTS];
            for i in 0..vp_count {
                let mut vp = if (dm & DYN_VIEWPORT) != 0 {
                    self.state.dynamic_viewports[i]
                } else {
                    pipe.static_viewports[i].or(self.state.dynamic_viewports[i])
                }
                .unwrap_or(default_vp);
                vp.negative_one_to_one = pipe.negative_one_to_one;
                let si = i.min(sc_count - 1);
                let sc = if (dm & DYN_SCISSOR) != 0 {
                    self.state.dynamic_scissors[si]
                } else {
                    pipe.static_scissors[si].or(self.state.dynamic_scissors[si])
                }
                .unwrap_or(render_area);
                vps[i] = vp;
                crs[i] = vp.pixel_rect().intersect(sc).intersect(render_area);
            }
            super::cp_gs_compute::ActiveViewports {
                viewports: vps,
                clip_rects: crs,
                count: vp_count,
            }
        };
        let viewport = active_vps.viewports[0];
        let neg1_to_1 = pipe.negative_one_to_one;
        let clip_rect = active_vps.clip_rects[0];

        let cull_mode = if (dm & DYN_CULL_MODE) != 0 {
            self.state.dynamic_cull_mode.unwrap_or(pipe.cull_mode)
        } else {
            pipe.cull_mode
        };
        let front_face = if (dm & DYN_FRONT_FACE) != 0 {
            self.state.dynamic_front_face.unwrap_or(pipe.front_face)
        } else {
            pipe.front_face
        };
        let eff_topology = if (dm & DYN_PRIMITIVE_TOPOLOGY) != 0 {
            self.state.dynamic_topology.unwrap_or(pipe.topology)
        } else {
            pipe.topology
        };
        let eff_prim_restart = if (dm & DYN_PRIMITIVE_RESTART_ENABLE) != 0 {
            self.state
                .dynamic_primitive_restart_enable
                .unwrap_or(pipe.primitive_restart_enable)
        } else {
            pipe.primitive_restart_enable
        };
        let eff_rasterizer_discard = if (dm & DYN_RASTERIZER_DISCARD_ENABLE) != 0 {
            self.state
                .dynamic_rasterizer_discard_enable
                .unwrap_or(pipe.rasterizer_discard_enable)
        } else {
            pipe.rasterizer_discard_enable
        };
        let eff_line_width = if (dm & DYN_LINE_WIDTH) != 0 {
            self.state.dynamic_line_width.unwrap_or(pipe.line_width)
        } else {
            pipe.line_width
        };
        let eff_depth_bias_enable = if (dm & DYN_DEPTH_BIAS_ENABLE) != 0 {
            self.state
                .dynamic_depth_bias_enable
                .unwrap_or(pipe.depth_bias_enable)
        } else {
            pipe.depth_bias_enable
        };
        let (eff_bias_const, eff_bias_clamp, eff_bias_slope) = if (dm & DYN_DEPTH_BIAS) != 0 {
            self.state.dynamic_depth_bias.unwrap_or((
                pipe.depth_bias_constant,
                pipe.depth_bias_clamp,
                pipe.depth_bias_slope,
            ))
        } else {
            (
                pipe.depth_bias_constant,
                pipe.depth_bias_clamp,
                pipe.depth_bias_slope,
            )
        };
        let eff_depth_test = if (dm & DYN_DEPTH_TEST_ENABLE) != 0 {
            self.state
                .dynamic_depth_test_enable
                .unwrap_or(pipe.depth_test_enable)
        } else {
            pipe.depth_test_enable
        };
        let eff_depth_write = if (dm & DYN_DEPTH_WRITE_ENABLE) != 0 {
            self.state
                .dynamic_depth_write_enable
                .unwrap_or(pipe.depth_write_enable)
        } else {
            pipe.depth_write_enable
        };
        let eff_depth_cmp = if (dm & DYN_DEPTH_COMPARE_OP) != 0 {
            self.state
                .dynamic_depth_compare_op
                .unwrap_or(pipe.depth_compare_op)
        } else {
            pipe.depth_compare_op
        };
        let eff_stencil_test = if (dm & DYN_STENCIL_TEST_ENABLE) != 0 {
            self.state
                .dynamic_stencil_test_enable
                .unwrap_or(pipe.stencil_test_enable)
        } else {
            pipe.stencil_test_enable
        };
        let mut eff_stencil_front = pipe.stencil_front;
        let mut eff_stencil_back = pipe.stencil_back;
        if (dm & DYN_STENCIL_COMPARE_MASK) != 0 {
            if let Some(v) = self.state.dynamic_stencil_cmp_mask_front {
                eff_stencil_front.compare_mask = v;
            }
            if let Some(v) = self.state.dynamic_stencil_cmp_mask_back {
                eff_stencil_back.compare_mask = v;
            }
        }
        if (dm & DYN_STENCIL_WRITE_MASK) != 0 {
            if let Some(v) = self.state.dynamic_stencil_write_mask_front {
                eff_stencil_front.write_mask = v;
            }
            if let Some(v) = self.state.dynamic_stencil_write_mask_back {
                eff_stencil_back.write_mask = v;
            }
        }
        if (dm & DYN_STENCIL_REFERENCE) != 0 {
            if let Some(v) = self.state.dynamic_stencil_ref_front {
                eff_stencil_front.reference = v;
            }
            if let Some(v) = self.state.dynamic_stencil_ref_back {
                eff_stencil_back.reference = v;
            }
        }
        if (dm & DYN_STENCIL_OP) != 0 {
            if let Some((f, p, df, cmp)) = self.state.dynamic_stencil_op_front {
                eff_stencil_front.fail_op = f;
                eff_stencil_front.pass_op = p;
                eff_stencil_front.depth_fail_op = df;
                eff_stencil_front.compare_op = cmp;
            }
            if let Some((f, p, df, cmp)) = self.state.dynamic_stencil_op_back {
                eff_stencil_back.fail_op = f;
                eff_stencil_back.pass_op = p;
                eff_stencil_back.depth_fail_op = df;
                eff_stencil_back.compare_op = cmp;
            }
        }

        let xfb_or_query_active =
            self.state.xfb_active || self.state.has_xfb_or_pgq_queries();
        let may_use_multi_vp = pipe.gs.is_some() || pipe.vs.writes_viewport_index;
        let all_clips_empty = if may_use_multi_vp {
            active_vps.all_empty()
        } else {
            clip_rect.is_empty()
        };
        if !eff_rasterizer_discard && !xfb_or_query_active && all_clips_empty {
            if stats_on {
                crate::stats::STATS
                    .draws_skipped_clip
                    .fetch_add(1, Ordering::Relaxed);
            }
            return;
        }
        let skip_rast = eff_rasterizer_discard || all_clips_empty;

        let depth_res_r = match self.state.active_depth.format {
            sys::VK_FORMAT_D16_UNORM | sys::VK_FORMAT_D16_UNORM_S8_UINT => 1.0 / 65_535.0,
            sys::VK_FORMAT_D32_SFLOAT | sys::VK_FORMAT_D32_SFLOAT_S8_UINT => 0.0,
            _ => 1.0 / 16_777_215.0,
        };
        let pre_rast_view_idx = if pipe.pre_raster_view_index_from_device_index {
            0
        } else {
            self.state.current_view_index
        };

        let wave_width = self.shared.wave_width.lanes() as u32;
        let pre_fs_varyings = pipe
            .gs
            .as_ref()
            .map_or(pipe.vs.output_varying_scalars, |g| g.output_varying_scalars);
        let active_varyings = pipe
            .fs
            .as_ref()
            .map(|fs| fs.input_varying_scalars)
            .unwrap_or(0)
            .max(pre_fs_varyings)
            .min(MAX_VARYING_SCALARS);
        let clip_dist_count = pipe
            .gs
            .as_ref()
            .map_or(pipe.vs.clip_distance_count, |g| g.clip_distance_count);
        let cull_dist_count = pipe
            .gs
            .as_ref()
            .map_or(pipe.vs.cull_distance_count, |g| g.cull_distance_count);
        let mut vb_scratch = core::mem::MaybeUninit::uninit();
        let (eff_vbindings_ref, eff_vattrs_ref, eff_vattr_count) =
            self.resolve_vertex_input(&pipe, &mut vb_scratch);
        let eff_vbindings_ptr = eff_vbindings_ref as *const [Option<VertexBindingDesc>; 16];
        let eff_vattrs_ptr = eff_vattrs_ref as *const [Option<VertexAttrDesc>; 16];

        // Fast path: reuse the previously populated `GraphicsDrawState` slot when pipeline,
        // descriptors (including per-set lock-free update_version), dynamic FS/ROP/clip state,
        // render targets, and view did not change!
        let cur_desc_epoch = self.shared.pools.combined_descriptor_epoch();
        let mut cur_set_versions = [0u64; MAX_DESCRIPTOR_SETS];
        let mut sets_unchanged = cur_desc_epoch == self.state.cached_desc_epoch;
        for s in 0..MAX_DESCRIPTOR_SETS {
            if (self.state.push_desc_mask_gfx & (1u8 << s)) == 0 {
                let h = self.state.bound_graphics_sets[s];
                if h.matches_kind(HandleKind::DescriptorSet) {
                    let v = unsafe {
                        self.shared
                            .pools
                            .desc_sets
                            .get_ref_lockfree(h.slot(), h.generation())
                            .map_or(0, |slot| slot.update_version.load(Ordering::Acquire))
                    };
                    cur_set_versions[s] = v;
                    if v != self.state.cached_gfx_set_versions[s] {
                        sets_unchanged = false;
                    }
                }
            }
        }
        let can_reuse_slot = !self.state.gfx_state_dirty
            && pipe.gs.is_none()
            && sets_unchanged
            && cur_buf_epoch == self.state.cached_desc_buf_epoch
            && self.state.current_view_index == self.state.last_gfx_view_index
            && self.state.current_view_ord == self.state.last_gfx_view_ord;

        let (state_slot, desc_ptr_for_vs): (usize, *const DescriptorTable) =
            if let (true, Some(prev_slot)) = (can_reuse_slot, self.state.last_gfx_state_slot) {
                if crate::stats::profile_enabled() {
                    crate::stats::PROF
                        .draw_state_reuse_hits
                        .fetch_add(1, Ordering::Relaxed);
                }
                let dp = if !pipe.vs.sample_sites.is_empty() {
                    &*self.state.vs_scratch.vs_descriptors as *const DescriptorTable
                } else {
                    unsafe {
                        &self.shared.graphics_arena.state_ref(prev_slot).descriptors
                            as *const DescriptorTable
                    }
                };
                (prev_slot, dp)
            } else {
                if crate::stats::profile_enabled() {
                    crate::stats::PROF
                        .draw_state_reuse_misses
                        .fetch_add(1, Ordering::Relaxed);
                }
                // Acquire a GraphicsDrawState slot (drain if ring wrapped).
                if self.state.next_gfx_state_slot >= GRAPHICS_STATE_RING_CAP {
                    self.flush_and_wait_idle();
                    self.state.next_gfx_state_slot = 0;
                    self.state.last_gfx_state_slot = None;
                }
                let state_slot = self.state.next_gfx_state_slot;
                self.state.next_gfx_state_slot += 1;

                let eff_blend_constants = if (dm & DYN_BLEND_CONSTANTS) != 0 {
                    self.state.dynamic_blend_constants.unwrap_or([0.0; 4])
                } else {
                    pipe.static_blend_constants
                        .or(self.state.dynamic_blend_constants)
                        .unwrap_or([0.0; 4])
                };
                let eff_logic_op = if (dm & DYN_LOGIC_OP_EXT) != 0 {
                    self.state.dynamic_logic_op.unwrap_or(pipe.logic_op)
                } else {
                    pipe.logic_op
                };
                let is_line_draw = pipe.polygon_mode == sys::VK_POLYGON_MODE_LINE
                    || matches!(
                        eff_topology,
                        sys::VK_PRIMITIVE_TOPOLOGY_LINE_LIST
                            | sys::VK_PRIMITIVE_TOPOLOGY_LINE_STRIP
                            | sys::VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY
                            | sys::VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY
                    )
                    || pipe
                        .gs
                        .as_ref()
                        .is_some_and(|g| matches!(g.output_topology, GeomOutputTopology::LineStrip));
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
                let eff_color_locs = self
                    .state
                    .dynamic_color_att_locations
                    .or(pipe.color_attachment_locations);
                let non_identity_locs = eff_color_locs.is_some_and(|locs| {
                    let cnt = self.state.active_color_count.min(MAX_COLOR_ATTACHMENTS);
                    (0..cnt).any(|i| locs[i] != i as u32)
                });
                if non_identity_locs {
                    if self.state.gpu_work_dirty
                        || self.shared.graphics_arena.fast_clear.color.is_active()
                    {
                        self.flush_and_wait_idle();
                    }
                    let cur_ep = self.shared.graphics_arena.current_track_epoch();
                    if self.state.active_color_count > 0
                        && self.state.active_colors[0].samples > 1
                        && is_cached_color_32_format(self.state.active_colors[0].format)
                        && self.shared.graphics_arena.color_packed.matches_owner(
                            &self.state.active_colors[0],
                            self.state.render_area,
                            cur_ep,
                        )
                    {
                        unsafe {
                            replicate_packed_tiles_msaa4(
                                &self.state.active_colors[0],
                                self.state.render_area,
                                &self.shared.graphics_arena.color_packed,
                            );
                        }
                        self.shared
                            .graphics_arena
                            .color_packed
                            .reset_area(self.state.render_area, 0);
                    }
                }

                // Populate GraphicsDrawState IN-PLACE inside the pre-allocated arena slot (0 stack copy!).
                let t_desc = if stats_on { Some(Instant::now()) } else { None };
                let dp: *const DescriptorTable = unsafe {
                    let dst_state = self.shared.graphics_arena.state_mut(state_slot);
                    dst_state.pipeline = Some(Arc::clone(&pipe));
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
                        &mut dst_state.inline_ubo_refs,
                    );
                    let view_idx = self.state.current_view_index;
                    let view_ord = self.state.current_view_ord;
                    dst_state.view_index = view_idx;
                    dst_state.push_constants = self.state.push_constants;
                    dst_state.push_constants_size = self.state.push_constants_size;
                    dst_state.depth_target = if view_idx == 0 {
                        self.state.active_depth
                    } else {
                        offset_attachment_layer(&self.state.active_depth, view_idx)
                    };
                    dst_state.blend_constants = eff_blend_constants;
                    dst_state.line_stipple_enable = eff_stipple_enable;
                    dst_state.line_stipple_factor = eff_stipple_factor.max(1);
                    dst_state.line_stipple_pattern = eff_stipple_pattern;
                    dst_state.logic_op = eff_logic_op;
                    dst_state.depth_test_enable = eff_depth_test && self.state.active_depth_enabled;
                    dst_state.depth_write_enable =
                        eff_depth_write && self.state.active_depth_enabled;
                    dst_state.depth_compare_op = eff_depth_cmp;
                    dst_state.stencil_test_enable =
                        eff_stencil_test && self.state.active_stencil_enabled;
                    dst_state.stencil_front = eff_stencil_front;
                    dst_state.stencil_back = eff_stencil_back;
                    (dst_state.occlusion_query_counter, dst_state.occlusion_query_pool) =
                        if let Some((ref qp, qidx)) = self.state.active_occlusion_query {
                            let qi = (qidx + view_ord) as usize;
                            if qi < qp.values.len() {
                                (&qp.values[qi] as *const AtomicU64, Some(Arc::clone(qp)))
                            } else {
                                (core::ptr::null(), None)
                            }
                        } else {
                            (core::ptr::null(), None)
                        };
                    (dst_state.fs_invocations_counter, dst_state.fs_invocations_pool) =
                        if let Some((ref qp, qidx)) = self.state.active_pipe_stats_query {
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
                    dst_state.early_z_fn = if !self.state.active_depth.ptr.is_null() {
                        Some(resolve_early_z_fn(
                            self.state.active_depth.format,
                            eff_depth_cmp,
                        ))
                    } else {
                        None
                    };
                    dst_state.ds_wave_fn = if !self.state.active_depth.ptr.is_null() {
                        resolve_ds_wave_fn(
                            self.state.active_depth.format,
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
                    if non_identity_locs {
                        let locs = eff_color_locs.unwrap();
                        dst_state.color_targets = [ActiveAttachment::default(); MAX_COLOR_ATTACHMENTS];
                        dst_state.color_blends =
                            [crate::graphics::ColorBlendState::default(); MAX_COLOR_ATTACHMENTS];
                        dst_state.color_cache_plans =
                            [ColorCachePlan::UNCACHED; MAX_COLOR_ATTACHMENTS];
                        let att_cnt = self.state.active_color_count.min(MAX_COLOR_ATTACHMENTS);
                        let mut max_loc = 0usize;
                        for att_i in 0..att_cnt {
                            let loc = locs[att_i];
                            if loc != sys::VK_ATTACHMENT_UNUSED as u32
                                && (loc as usize) < MAX_COLOR_ATTACHMENTS
                            {
                                let dst_rt = loc as usize;
                                dst_state.color_targets[dst_rt] = if view_idx == 0 {
                                    self.state.active_colors[att_i]
                                } else {
                                    offset_attachment_layer(
                                        &self.state.active_colors[att_i],
                                        view_idx,
                                    )
                                };
                                dst_state.color_blends[dst_rt] = pipe.blends[att_i];
                                max_loc = max_loc.max(dst_rt + 1);
                            }
                        }
                        dst_state.color_target_count = max_loc;
                        for rt in 0..max_loc {
                            if !dst_state.color_targets[rt].ptr.is_null() {
                                dst_state.rt_wave_fns[rt] = Some(resolve_rt_wave_fn(
                                    dst_state.color_targets[rt].format,
                                    &dst_state.color_blends[rt],
                                    pipe.logic_op_enable,
                                ));
                            }
                        }
                    } else {
                        if view_idx == 0 {
                            dst_state.color_targets = self.state.active_colors;
                        } else {
                            dst_state.color_targets =
                                [ActiveAttachment::default(); MAX_COLOR_ATTACHMENTS];
                            let rt_cnt = self.state.active_color_count.min(MAX_COLOR_ATTACHMENTS);
                            for rt in 0..rt_cnt {
                                dst_state.color_targets[rt] =
                                    offset_attachment_layer(&self.state.active_colors[rt], view_idx);
                            }
                        }
                        dst_state.color_blends = pipe.blends;
                        dst_state.color_target_count = self.state.active_color_count;
                        dst_state.color_cache_plans = self.state.active_color_cache_plans;
                        let rt_cnt = self.state.active_color_count.min(MAX_COLOR_ATTACHMENTS);
                        for rt in 0..rt_cnt {
                            if !self.state.active_colors[rt].ptr.is_null() {
                                dst_state.rt_wave_fns[rt] = Some(resolve_rt_wave_fn(
                                    self.state.active_colors[rt].format,
                                    &dst_state.color_blends[rt],
                                    pipe.logic_op_enable,
                                ));
                                if dst_state.color_cache_plans[rt].is_cached()
                                    && !dst_state.color_cache_plans[rt].is_msaa
                                {
                                    dst_state.rt_tile_fns[rt] = resolve_rt_tile_fn(
                                        self.state.active_colors[rt].format,
                                        &dst_state.color_blends[rt],
                                        pipe.logic_op_enable,
                                    );
                                }
                            }
                        }
                    }
                    let (mut eff_sample_locs, mut sample_locs_custom) =
                        self.resolve_draw_sample_locations(&pipe);
                    if is_line_draw
                        && pipe.line_rasterization_mode == 2
                        && pipe.rasterization_samples == 4
                    {
                        // Vulkan §25.5.1.2: Bresenham lines are rasterized without multisample AA.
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
                    dst_state.sample_mask = pipe.sample_mask;
                    dst_state.alpha_to_coverage_enable = pipe.alpha_to_coverage_enable;
                    dst_state.alpha_to_one_enable = pipe.alpha_to_one_enable;
                    dst_state.color0_replicate_packed =
                        !self.state.active_color0_discard_on_end || self.state.active_fb_layers > 1;
                    dst_state.depth_replicate_packed = !self.state.active_depth_discard_on_end
                        || !self.state.active_depth_resolve.ptr.is_null()
                        || !self.state.active_stencil_resolve.ptr.is_null()
                        || self.state.active_fb_layers > 1;
                    dst_state.disable_packed_table =
                        self.state.active_fb_layers > 1 || non_identity_locs;
                    let mut any_tracked_rt = false;
                    for rt in 0..dst_state.color_target_count.min(MAX_COLOR_ATTACHMENTS) {
                        let p = dst_state.color_targets[rt].ptr;
                        if self.shared.graphics_arena.subpass_dirty.has_tracked_ptr(p) {
                            if self.state.active_fb_layers == 1 && self.state.active_view_mask == 0
                            {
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
                        && self.shared.graphics_arena.stencil_dirty.has_tracked_ptr(ds_p)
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

                    if let Some(ref gs) = pipe.gs {
                        // Keep independent VS & GS descriptor copies in `vs_scratch` so multi-layer
                        // state-ring wraps can never invalidate VS/GS descriptor pointers mid-draw.
                        *self.state.vs_scratch.vs_descriptors = dst_state.descriptors;
                        if !pipe.vs.sample_sites.is_empty() {
                            pipe.vs.resolve_sampler_sites(
                                &mut self.state.vs_scratch.vs_descriptors,
                                &self.shared.sampler_cache,
                            );
                        }
                        *self.state.vs_scratch.gs_descriptors = dst_state.descriptors;
                        if !gs.sample_sites.is_empty() {
                            gs.resolve_sampler_sites(
                                &mut self.state.vs_scratch.gs_descriptors,
                                &self.shared.sampler_cache,
                            );
                        }
                        if let Some(ref fs) = pipe.fs {
                            fs.resolve_sampler_sites(
                                &mut dst_state.descriptors,
                                &self.shared.sampler_cache,
                            );
                        }
                        &*self.state.vs_scratch.vs_descriptors as *const DescriptorTable
                    } else {
                        if let Some(ref fs) = pipe.fs {
                            fs.resolve_sampler_sites(
                                &mut dst_state.descriptors,
                                &self.shared.sampler_cache,
                            );
                        }
                        if !pipe.vs.sample_sites.is_empty() {
                            *self.state.vs_scratch.vs_descriptors = dst_state.descriptors;
                            pipe.vs.resolve_sampler_sites(
                                &mut self.state.vs_scratch.vs_descriptors,
                                &self.shared.sampler_cache,
                            );
                            &*self.state.vs_scratch.vs_descriptors as *const DescriptorTable
                        } else {
                            &dst_state.descriptors as *const DescriptorTable
                        }
                    }
                };
                if let Some(t0) = t_desc {
                    crate::stats::STATS
                        .cp_desc_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                if !non_identity_locs && pipe.gs.is_none() {
                    self.state.gfx_state_dirty = false;
                    self.state.last_gfx_state_slot = Some(state_slot);
                    self.state.last_gfx_view_index = self.state.current_view_index;
                    self.state.last_gfx_view_ord = self.state.current_view_ord;
                    self.state.cached_desc_epoch = cur_desc_epoch;
                    self.state.cached_desc_buf_epoch = cur_buf_epoch;
                    self.state.cached_gfx_set_versions = cur_set_versions;
                } else {
                    self.state.gfx_state_dirty = true;
                    self.state.last_gfx_state_slot = None;
                }
                (state_slot, dp)
            };

        let kill = crate::stats::kill_stage();
        if kill == crate::stats::KillStage::AfterDraw {
            return;
        }
        self.state.gpu_work_dirty = true;
        if pipe.fs.as_ref().is_some_and(|fs| fs.has_mem_writes) {
            self.state.async_mem_write_dirty = true;
        }

        let base_vertex = if indexed { vertex_offset } else { first_elem as i32 };
        if crate::stats::profile_enabled() {
            let p = &crate::stats::PROF;
            if pipe.rasterization_samples > 1 {
                p.draw_msaa4.fetch_add(1, Ordering::Relaxed);
            }
            if eff_stencil_test {
                p.draw_stencil.fetch_add(1, Ordering::Relaxed);
            }
            if eff_depth_test {
                p.draw_depth.fetch_add(1, Ordering::Relaxed);
            }
            if instance_count > 1 {
                p.draw_instanced.fetch_add(1, Ordering::Relaxed);
                p.draw_total_instances
                    .fetch_add(instance_count as u64, Ordering::Relaxed);
            }
            if pipe.fs.is_none() {
                p.draw_no_fs.fetch_add(1, Ordering::Relaxed);
            }
            if !self.state.active_depth.ptr.is_null() {
                match self.state.active_depth.format {
                    sys::VK_FORMAT_S8_UINT => {
                        p.draw_s8_only.fetch_add(1, Ordering::Relaxed);
                    }
                    sys::VK_FORMAT_D24_UNORM_S8_UINT => {
                        p.draw_d24s8.fetch_add(1, Ordering::Relaxed);
                    }
                    sys::VK_FORMAT_D32_SFLOAT_S8_UINT => {
                        p.draw_d32s8.fetch_add(1, Ordering::Relaxed);
                    }
                    _ => {}
                }
            }
            match eff_topology {
                sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST => {
                    p.draw_tri_list.fetch_add(1, Ordering::Relaxed);
                }
                sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP => {
                    p.draw_tri_strip.fetch_add(1, Ordering::Relaxed);
                }
                sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN => {
                    p.draw_tri_fan.fetch_add(1, Ordering::Relaxed);
                }
                _ => {}
            }
            if eff_prim_restart {
                p.draw_prim_restart.fetch_add(1, Ordering::Relaxed);
            }
        }

        // Record pipeline statistics counters (zero cost when inactive).
        // Primitives-generated and transform-feedback stream queries are counted exactly
        // during primitive assembly (handling primitive restart and multi-stream GS).
        if self.state.active_pipe_stats_query.is_some() {
            let ia_verts = (count as u64).saturating_mul(instance_count as u64);
            let prims_per_inst: u64 = match eff_topology {
                sys::VK_PRIMITIVE_TOPOLOGY_POINT_LIST => count as u64,
                sys::VK_PRIMITIVE_TOPOLOGY_LINE_LIST => (count / 2) as u64,
                sys::VK_PRIMITIVE_TOPOLOGY_LINE_STRIP => count.saturating_sub(1) as u64,
                sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST => (count / 3) as u64,
                sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP
                | sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN => count.saturating_sub(2) as u64,
                sys::VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY => (count / 4) as u64,
                sys::VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY => {
                    count.saturating_sub(3) as u64
                }
                sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY => (count / 6) as u64,
                sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY => {
                    if count >= 6 {
                        ((count - 4) / 2) as u64
                    } else {
                        0
                    }
                }
                _ => 0,
            };
            let ia_prims = prims_per_inst.saturating_mul(instance_count as u64);
            let view_ord = self.state.current_view_ord;
            if let Some((ref qp, qidx)) = self.state.active_pipe_stats_query {
                let qi = qidx + view_ord;
                qp.add_stat(
                    qi,
                    sys::VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT,
                    ia_verts,
                );
                qp.add_stat(
                    qi,
                    sys::VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT,
                    ia_prims,
                );
                qp.add_stat(
                    qi,
                    sys::VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT,
                    ia_verts,
                );
                if pipe.gs.is_none() && !eff_rasterizer_discard {
                    qp.add_stat(
                        qi,
                        sys::VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT,
                        ia_prims,
                    );
                    qp.add_stat(
                        qi,
                        sys::VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT,
                        ia_prims,
                    );
                }
            }
        }

        if let Some(ref gs) = pipe.gs {
            self.execute_draw_with_gs(
                &pipe,
                gs,
                state_slot,
                desc_ptr_for_vs,
                &vbs,
                ib_ptr,
                ib_size,
                indexed,
                count,
                instance_count,
                first_elem,
                vertex_offset,
                first_instance,
                draw_index,
                base_vertex,
                eff_topology,
                eff_prim_restart,
                eff_rasterizer_discard,
                eff_line_width,
                eff_depth_bias_enable,
                eff_bias_const,
                eff_bias_clamp,
                eff_bias_slope,
                unsafe { self.shared.graphics_arena.state_ref(state_slot).blend_constants },
                eff_depth_test,
                eff_depth_write,
                eff_depth_cmp,
                eff_stencil_test,
                eff_stencil_front,
                eff_stencil_back,
                &active_vps,
                cull_mode,
                front_face,
                depth_res_r,
                active_varyings,
                clip_dist_count,
                cull_dist_count,
                wave_width,
                kill,
                stats_on,
            );
            return;
        }

        // Parallel Multi-Threaded Geometry (Phase A: VS + Clip + Direct tri_pool Setup + 32-bucket
        // pre-bin; Phase B: 32-way parallel BinBlock packing & enqueue) on PipelineStage::Geometry!
        // Preserves exact per-super-tile Vulkan draw order with zero intermediate TriangleSetup copy.
        let worker_threads = self.shared.scheduler.config.worker_threads;
        let is_tri_list = eff_topology == sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        let is_tri_strip = eff_topology == sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
        let tris_per_inst = if is_tri_list {
            count / 3
        } else if is_tri_strip && !eff_prim_restart && count >= 3 {
            count - 2
        } else {
            0
        };
        let ww_serial = (wave_width as usize).min(64);
        let fast_wave_batched_inst = instance_count > 1
            && !pipe.vs.uses_instance_index
            && !eff_prim_restart
            && count >= 3
            && (count as usize) <= ww_serial / 2;
        let par_total_tris = tris_per_inst.saturating_mul(instance_count);
        let par_min_tris = if fast_wave_batched_inst {
            2048
        } else {
            // Single-instance (`Design` 1024-tri glyph batches are ~2× faster in parallel)
            // and >32-vert instanced draws (`Canvas Arcs` strokes).
            1024
        };
        let use_parallel_geom = worker_threads > 1
            && !skip_rast
            && !xfb_or_query_active
            && !pipe.vs.writes_viewport_index
            && clip_dist_count == 0
            && cull_dist_count == 0
            && pipe.polygon_mode == sys::VK_POLYGON_MODE_FILL
            && par_total_tris >= par_min_tris
            && tris_per_inst > 0
            && (is_tri_list || is_tri_strip)
            && !(indexed && eff_prim_restart);

        let prof_on = crate::stats::profile_enabled();
        if prof_on && instance_count > 1 {
            if pipe.vs.uses_instance_index {
                crate::stats::PROF
                    .draw_inst_uses_ii
                    .fetch_add(1, Ordering::Relaxed);
            }
            if (count as usize) > ww_serial / 2 {
                crate::stats::PROF
                    .draw_inst_big_vpi
                    .fetch_add(1, Ordering::Relaxed);
            }
        }

        if use_parallel_geom {
            let t_path = if prof_on { Some(Instant::now()) } else { None };
            // Flush any open blocks from earlier small draws so Phase B preserves strict draw order.
            self.flush_pending_rast();
            let gb = &self.shared.graphics_arena.geom_batch;
            // Provably deadlock-free macro-chunk cap: worst-case 7 clipped tris/input tri plus
            // per-worker 128-slot magazine headroom always stays strictly below TRI_POOL_CAP.
            let max_chunk_tris = GEOM_MACRO_CHUNK_TRIS
                .min(((TRI_POOL_CAP.saturating_sub((worker_threads + 1) * 128)) / 7) as u32)
                .max(1024);
            let kill_after_vs = kill == crate::stats::KillStage::AfterVs;
            let kill_after_setup = kill == crate::stats::KillStage::AfterSetup;
            let use_inst_sharding = instance_count >= 4 && tris_per_inst <= max_chunk_tris;

            let dispatch_geom_chunk = |instanced_mode: bool,
                                       inst_offset: u32,
                                       chunk_base: u32,
                                       chunk_units: u32,
                                       chunk_tris_stat: u32,
                                       num_shards: u32| {
                let shard_units = (chunk_units + num_shards - 1) / num_shards;
                let actual_shards = (chunk_units + shard_units - 1) / shard_units;
                let gen = gb
                    .next_gen_counter
                    .fetch_add(1, Ordering::Relaxed)
                    .max(1);
                unsafe {
                    *gb.params.get() = GeomBatchParams {
                        state_slot,
                        desc_ptr_for_vs,
                        vbs,
                        vertex_bindings: *eff_vbindings_ptr,
                        vertex_attrs: *eff_vattrs_ptr,
                        vertex_attr_count: eff_vattr_count,
                        ib_ptr,
                        ib_size,
                        ib_type: self.state.bound_ib_type,
                        indexed,
                        is_strip: is_tri_strip,
                        prim_restart: eff_prim_restart,
                        first_elem,
                        base_vertex,
                        first_instance,
                        inst_offset,
                        draw_index,
                        instanced_mode,
                        verts_per_inst: count,
                        tris_per_inst,
                        chunk_tri_base: chunk_base,
                        chunk_tri_count: chunk_units,
                        shard_tris: shard_units,
                        num_shards: actual_shards,
                        viewport,
                        clip_rect,
                        cull_mode,
                        front_face,
                        active_varyings,
                        depth_clamp: pipe.depth_clamp_enable,
                        depth_bias_enable: eff_depth_bias_enable,
                        depth_bias_constant: eff_bias_const,
                        depth_bias_slope: eff_bias_slope,
                        depth_bias_clamp: eff_bias_clamp,
                        depth_res_r,
                        provoking_vertex_last: pipe.provoking_vertex_last,
                        kill_after_vs,
                        kill_after_setup,
                    };
                }
                gb.next_shard.store(0, Ordering::Release);
                gb.remaining_shards.store(actual_shards, Ordering::Release);
                gb.next_bin_bucket.store(0, Ordering::Release);
                gb.remaining_bin_buckets
                    .store(NUM_BIN_BUCKETS as u32, Ordering::Release);
                gb.active_gen.store(gen, Ordering::Release);

                // Wake worker helpers on PipelineStage::Geometry; CP itself joins both Phase A & B!
                // Cap enqueued tokens by actual_shards (and existing ring depth) so small/medium
                // batches don't wake idle workers or pile up stale tokens across chunks.
                let helper_jobs = actual_shards
                    .saturating_sub(1)
                    .min(worker_threads as u32);
                let existing_geom = self.shared.scheduler.geometry.approx_len();
                let to_enqueue = (helper_jobs as usize).saturating_sub(existing_geom);
                for _ in 0..to_enqueue {
                    let _ = self.shared.scheduler.enqueue(StageJob {
                        stage: PipelineStage::Geometry,
                        epoch: self.state.epoch,
                        payload_index: gen,
                        count: 1,
                    });
                }
                if helper_jobs > 0 {
                    self.shared.scheduler.wake_all();
                }

                // CP participates in stealing Phase A shards + Phase B bin buckets (zero deadlock).
                self.shared
                    .graphics_arena
                    .run_geom_shards_inner(CP_WORKER_ID);

                if kill_after_vs || kill_after_setup {
                    let mut spin = 0u32;
                    while gb.remaining_shards.load(Ordering::Acquire) > 0 {
                        spin = spin.wrapping_add(1);
                        if spin < 256 {
                            for _ in 0..8 {
                                core::hint::spin_loop();
                            }
                        } else {
                            for _ in 0..16 {
                                core::hint::spin_loop();
                            }
                            thread::yield_now();
                        }
                    }
                } else {
                    let t_wb = if prof_on { Some(Instant::now()) } else { None };
                    let mut bspin = 0u32;
                    while gb.remaining_bin_buckets.load(Ordering::Acquire) > 0 {
                        bspin = bspin.wrapping_add(1);
                        if bspin < 256 {
                            for _ in 0..8 {
                                core::hint::spin_loop();
                            }
                        } else if self.shared.graphics_arena.st_sched.blocks.free_count() < 2048 {
                            if !self.shared.graphics_arena.run_one_supertile(CP_WORKER_ID) {
                                for _ in 0..16 {
                                    core::hint::spin_loop();
                                }
                                thread::yield_now();
                            }
                        } else {
                            for _ in 0..16 {
                                core::hint::spin_loop();
                            }
                            thread::yield_now();
                        }
                    }
                    if let Some(t0) = t_wb {
                        crate::stats::PROF
                            .cp_par_wait_bkt_ns
                            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                }
                // Seal this generation (SeqCst Dekker pair with worker active_helpers.fetch_add)
                // and wait for any active helper to leave before mutating params.
                gb.active_gen.store(0, Ordering::SeqCst);
                let t_wh = if prof_on { Some(Instant::now()) } else { None };
                let mut hspin = 0u32;
                while gb.active_helpers.load(Ordering::SeqCst) > 0 {
                    hspin = hspin.wrapping_add(1);
                    if hspin < 256 {
                        for _ in 0..8 {
                            core::hint::spin_loop();
                        }
                    } else {
                        for _ in 0..16 {
                            core::hint::spin_loop();
                        }
                        thread::yield_now();
                    }
                }
                if let Some(t0) = t_wh {
                    crate::stats::PROF
                        .cp_par_wait_hlp_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                if !kill_after_vs && !kill_after_setup {
                    self.shared.scheduler.wake_all();
                }

                if stats_on {
                    let mut v_sum = 0u64;
                    let mut co_sum = 0u64;
                    let mut ce_sum = 0u64;
                    let mut sv_sum = 0u64;
                    for s in 0..actual_shards as usize {
                        let st = unsafe { *gb.stats[s].get() };
                        v_sum += st[0];
                        co_sum += st[1];
                        ce_sum += st[2];
                        sv_sum += st[3];
                    }
                    crate::stats::STATS.verts.fetch_add(v_sum, Ordering::Relaxed);
                    crate::stats::STATS
                        .tris_in
                        .fetch_add(chunk_tris_stat as u64, Ordering::Relaxed);
                    crate::stats::STATS
                        .tris_clipped_out
                        .fetch_add(co_sum, Ordering::Relaxed);
                    crate::stats::STATS
                        .tris_culled_or_empty
                        .fetch_add(ce_sum, Ordering::Relaxed);
                    crate::stats::STATS
                        .tris_survived
                        .fetch_add(sv_sum, Ordering::Relaxed);
                }
            };

            if use_inst_sharding {
                let max_chunk_insts = (max_chunk_tris / tris_per_inst).max(1);
                let mut inst_base = 0u32;
                while inst_base < instance_count {
                    let chunk_insts = (instance_count - inst_base).min(max_chunk_insts);
                    let chunk_tris = chunk_insts.saturating_mul(tris_per_inst);
                    let num_shards = if chunk_tris >= 4096 {
                        (worker_threads.max(32))
                            .min(MAX_GEOM_SHARDS)
                            .min(chunk_insts as usize) as u32
                    } else {
                        (chunk_tris / 128)
                            .clamp(2, (worker_threads as u32).min(MAX_GEOM_SHARDS as u32))
                            .min(chunk_insts)
                    }
                    .max(1);
                    dispatch_geom_chunk(true, 0, inst_base, chunk_insts, chunk_tris, num_shards);
                    inst_base += chunk_insts;
                }
            } else {
                for inst_off in 0..instance_count {
                    let mut macro_base = 0u32;
                    while macro_base < tris_per_inst {
                        let chunk_tris = (tris_per_inst - macro_base).min(max_chunk_tris);
                        let num_shards = if chunk_tris >= 1024 {
                            (worker_threads.max(32)).min(MAX_GEOM_SHARDS) as u32
                        } else {
                            (chunk_tris / 64)
                                .clamp(2, (worker_threads as u32).min(MAX_GEOM_SHARDS as u32))
                        };
                        dispatch_geom_chunk(
                            false,
                            inst_off,
                            macro_base,
                            chunk_tris,
                            chunk_tris,
                            num_shards,
                        );
                        macro_base += chunk_tris;
                    }
                }
            }
            if let Some(t0) = t_path {
                crate::stats::PROF
                    .draw_par_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                crate::stats::PROF
                    .draw_par_cnt
                    .fetch_add(1, Ordering::Relaxed);
                crate::stats::PROF
                    .draw_par_tris
                    .fetch_add(par_total_tris as u64, Ordering::Relaxed);
            }
            return;
        }

        let (flat_mask, nopersp_mask) = pipe
            .fs
            .as_ref()
            .map(|fs| (fs.flat_varying_mask, fs.nopersp_varying_mask))
            .unwrap_or((0, 0));
        // Persistent CP-thread initialized clip scratch (zero 6+ KiB per-draw memset, zero UB).
        let cp_clip_ptr = get_cp_clip_scratch();
        let clip_poly: &mut [ClipVertex] = unsafe { &mut (*cp_clip_ptr).clip_poly };
        let mut prim_id = 0u32;
        let ib_is_u16 = self.state.bound_ib_type == sys::VK_INDEX_TYPE_UINT16 as u32;
        let ib_is_u8 = self.state.bound_ib_type == sys::VK_INDEX_TYPE_UINT8 as u32;

        #[inline(always)]
        unsafe fn read_index_val(
            ib_ptr: *const u8,
            ib_size: u64,
            e: u32,
            ib_is_u16: bool,
            ib_is_u8: bool,
        ) -> u32 {
            if ib_is_u16 {
                let byte_off = (e as u64) * 2;
                if byte_off + 2 <= ib_size {
                    core::ptr::read_unaligned(ib_ptr.add(byte_off as usize) as *const u16) as u32
                } else {
                    0
                }
            } else if ib_is_u8 {
                let byte_off = e as u64;
                if byte_off < ib_size {
                    *ib_ptr.add(byte_off as usize) as u32
                } else {
                    0
                }
            } else {
                let byte_off = (e as u64) * 4;
                if byte_off + 4 <= ib_size {
                    core::ptr::read_unaligned(ib_ptr.add(byte_off as usize) as *const u32)
                } else {
                    0
                }
            }
        }

        // Fast path: small-to-medium instanced draws (`count <= wave_width`).
        // Packs `wave_width / count` whole instances (`>= 2` when `count <= ww/2 && !uses_instance_index`,
        // `1` when `ww/2 < count <= ww`) into ONE 64-lane AVX2 VS wave and gathers per-vertex
        // attributes only ONCE per draw!
        let use_serial_multi_inst_fast = instance_count > 1
            && !eff_prim_restart
            && !skip_rast
            && !xfb_or_query_active
            && !pipe.vs.writes_viewport_index
            && clip_dist_count == 0
            && cull_dist_count == 0
            && pipe.polygon_mode == sys::VK_POLYGON_MODE_FILL
            && (is_tri_list || is_tri_strip)
            && count >= 3
            && (count as usize) <= ww_serial
            && tris_per_inst > 0;

        if use_serial_multi_inst_fast {
            let t_path = if prof_on { Some(Instant::now()) } else { None };
            let vpi = count as usize;
            let tpi = tris_per_inst as usize;
            let max_batch = if !pipe.vs.uses_instance_index && vpi <= ww_serial / 2 {
                (ww_serial / vpi).max(1)
            } else {
                1
            };
            let mut base_vidxs = [0i32; 64];
            for v in 0..vpi {
                let e = first_elem.wrapping_add(v as u32);
                base_vidxs[v] = if indexed {
                    let raw = unsafe { read_index_val(ib_ptr, ib_size, e, ib_is_u16, ib_is_u8) };
                    (raw as i32).wrapping_add(vertex_offset)
                } else {
                    e as i32
                };
            }
            for bi in 0..max_batch {
                let off = bi * vpi;
                for v in 0..vpi {
                    self.state.vs_scratch.vertex_indices.0[off + v] = base_vidxs[v];
                }
            }
            let mut per_vertex_ready = false;
            let mut cur_inst = 0u32;
            while cur_inst < instance_count {
                let batch_insts = ((instance_count - cur_inst) as usize).min(max_batch);
                let lanes = batch_insts * vpi;
                let t_vs = if stats_on { Some(Instant::now()) } else { None };
                gather_vertex_inputs_soa_descs_multi_inst(
                    unsafe { &*eff_vbindings_ptr },
                    unsafe { &*eff_vattrs_ptr },
                    eff_vattr_count,
                    &vbs,
                    &base_vidxs[..vpi],
                    vpi,
                    batch_insts,
                    if !per_vertex_ready { max_batch } else { batch_insts },
                    first_instance,
                    cur_inst,
                    !per_vertex_ready,
                    pipe.vs.input_loc_mask,
                    pipe.vs.input_int_loc_mask,
                    &mut self.state.vs_scratch.in_attrs.0,
                );
                per_vertex_ready = true;
                let exec_mask = if lanes == 64 {
                    u64::MAX
                } else {
                    (1u64 << lanes) - 1
                };
                let mut vs_ctx = VertexWaveContext {
                    wave_width,
                    instance_index: first_instance.wrapping_add(cur_inst),
                    exec_mask,
                    vertex_indices: self.state.vs_scratch.vertex_indices.0.as_ptr(),
                    in_attrs: self.state.vs_scratch.in_attrs.0.as_ptr(),
                    out_pos: self.state.vs_scratch.out_pos.0.as_mut_ptr(),
                    out_attrs: self.state.vs_scratch.out_attrs.0.as_mut_ptr(),
                    descriptors: desc_ptr_for_vs,
                    push_constants: self.state.push_constants.as_ptr(),
                    push_constants_size: self.state.push_constants_size,
                    base_vertex,
                    base_instance: first_instance,
                    draw_index,
                    out_point_size: self.state.vs_scratch.out_point_size.0.as_mut_ptr(),
                    out_clip_dist: self.state.vs_scratch.out_clip_dist.0.as_mut_ptr(),
                    out_cull_dist: self.state.vs_scratch.out_cull_dist.0.as_mut_ptr(),
                    out_viewport_index: core::ptr::null_mut(),
                    view_index: pre_rast_view_idx,
                };
                unsafe { (pipe.vs.entry_fn)(&mut vs_ctx) };
                if let Some(t0) = t_vs {
                    crate::stats::STATS.verts.fetch_add(lanes as u64, Ordering::Relaxed);
                    crate::stats::STATS
                        .cp_vs_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                if kill == crate::stats::KillStage::AfterVs {
                    cur_inst += batch_insts as u32;
                    continue;
                }
                let t_setup = if stats_on { Some(Instant::now()) } else { None };
                let bin_ns_before = if stats_on {
                    crate::stats::STATS.cp_bin_ns.load(Ordering::Relaxed)
                } else {
                    0
                };
                let mut n_clip_out = 0u64;
                let mut n_cull_empty = 0u64;
                let mut n_surv = 0u64;
                pretransform_wave_soa(
                    &self.state.vs_scratch.out_pos.0,
                    lanes,
                    &viewport,
                    pipe.depth_clamp_enable,
                    neg1_to_1,
                    &mut self.state.vs_scratch.pre_wave,
                );
                for bi in 0..batch_insts {
                    let base_l = bi * vpi;
                    for t in 0..tpi {
                        let (l0, l1, l2) = if is_tri_strip {
                            let a = base_l + t;
                            let b = base_l + t + 1;
                            let c = base_l + t + 2;
                            if (t & 1) == 0 {
                                if pipe.provoking_vertex_last { (c, a, b) } else { (a, b, c) }
                            } else if pipe.provoking_vertex_last {
                                (c, b, a)
                            } else {
                                (a, c, b)
                            }
                        } else {
                            let a = base_l + t * 3;
                            if pipe.provoking_vertex_last {
                                (a + 2, a, a + 1)
                            } else {
                                (a, a + 1, a + 2)
                            }
                        };
                        let oc0 = self.state.vs_scratch.pre_wave.oc[l0];
                        let oc1 = self.state.vs_scratch.pre_wave.oc[l1];
                        let oc2 = self.state.vs_scratch.pre_wave.oc[l2];
                        if (oc0 & oc1 & oc2) != 0 {
                            n_clip_out += 1;
                            continue;
                        }
                        if (oc0 | oc1 | oc2) == 0 {
                            let Some(pre) = precheck_triangle_from_wave(
                                &self.state.vs_scratch.pre_wave,
                                l0,
                                l1,
                                l2,
                                clip_rect,
                                cull_mode,
                                front_face,
                            ) else {
                                n_cull_empty += 1;
                                continue;
                            };
                            let rast_opts = RasterOptions {
                                depth_clamp: pipe.depth_clamp_enable,
                                depth_bias_enable: eff_depth_bias_enable,
                                depth_bias_constant: eff_bias_const,
                                depth_bias_slope: eff_bias_slope,
                                depth_bias_clamp: eff_bias_clamp,
                                depth_res_r,
                                prim_id: t as u32,
                                layer: 0,
                                viewport_index: 0,
                            };
                            let tri_idx = self.alloc_tri_slot();
                            unsafe {
                                self.shared
                                    .graphics_arena
                                    .tri_pool
                                    .get_mut(tri_idx)
                                    .fill_from_prechecked_soa(
                                        &pre,
                                        &self.state.vs_scratch.out_attrs.0,
                                        l0,
                                        l1,
                                        l2,
                                        active_varyings,
                                        &viewport,
                                        &rast_opts,
                                    );
                            }
                            n_surv += 1;
                            self.submit_tri_slot(tri_idx, state_slot);
                        } else {
                            let p0 = [
                                self.state.vs_scratch.out_pos.0[l0],
                                self.state.vs_scratch.out_pos.0[64 + l0],
                                self.state.vs_scratch.out_pos.0[128 + l0],
                                self.state.vs_scratch.out_pos.0[192 + l0],
                            ];
                            let p1 = [
                                self.state.vs_scratch.out_pos.0[l1],
                                self.state.vs_scratch.out_pos.0[64 + l1],
                                self.state.vs_scratch.out_pos.0[128 + l1],
                                self.state.vs_scratch.out_pos.0[192 + l1],
                            ];
                            let p2 = [
                                self.state.vs_scratch.out_pos.0[l2],
                                self.state.vs_scratch.out_pos.0[64 + l2],
                                self.state.vs_scratch.out_pos.0[128 + l2],
                                self.state.vs_scratch.out_pos.0[192 + l2],
                            ];
                            let rast_opts = RasterOptions {
                                depth_clamp: pipe.depth_clamp_enable,
                                depth_bias_enable: eff_depth_bias_enable,
                                depth_bias_constant: eff_bias_const,
                                depth_bias_slope: eff_bias_slope,
                                depth_bias_clamp: eff_bias_clamp,
                                depth_res_r,
                                prim_id: t as u32,
                                layer: 0,
                                viewport_index: 0,
                            };
                            let mut c0 = ClipVertex { pos: p0, ..ClipVertex::default() };
                            let mut c1 = ClipVertex { pos: p1, ..ClipVertex::default() };
                            let mut c2 = ClipVertex { pos: p2, ..ClipVertex::default() };
                            for c in 0..active_varyings {
                                c0.varyings[c] = self.state.vs_scratch.out_attrs.0[c * 64 + l0];
                                c1.varyings[c] = self.state.vs_scratch.out_attrs.0[c * 64 + l1];
                                c2.varyings[c] = self.state.vs_scratch.out_attrs.0[c * 64 + l2];
                            }
                            let poly_n = clip_triangle_vulkan_guard_band(
                                &c0,
                                &c1,
                                &c2,
                                active_varyings,
                                pipe.depth_clamp_enable,
                                neg1_to_1,
                                0,
                                0,
                                flat_mask,
                                nopersp_mask,
                                clip_poly,
                            );
                            if poly_n < 3 {
                                n_clip_out += 1;
                            } else {
                                for fi in 1..(poly_n - 1) {
                                    let Some(pre) = precheck_triangle(
                                        clip_poly[0].pos,
                                        clip_poly[fi].pos,
                                        clip_poly[fi + 1].pos,
                                        &viewport,
                                        clip_rect,
                                        cull_mode,
                                        front_face,
                                    ) else {
                                        n_cull_empty += 1;
                                        continue;
                                    };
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
                                                &viewport,
                                                &rast_opts,
                                            );
                                    }
                                    n_surv += 1;
                                    self.submit_tri_slot(tri_idx, state_slot);
                                }
                            }
                        }
                    }
                }
                if let Some(t0) = t_setup {
                    crate::stats::STATS
                        .tris_in
                        .fetch_add((batch_insts * tpi) as u64, Ordering::Relaxed);
                    crate::stats::STATS
                        .tris_clipped_out
                        .fetch_add(n_clip_out, Ordering::Relaxed);
                    crate::stats::STATS
                        .tris_culled_or_empty
                        .fetch_add(n_cull_empty, Ordering::Relaxed);
                    crate::stats::STATS
                        .tris_survived
                        .fetch_add(n_surv, Ordering::Relaxed);
                    let bin_ns_delta = crate::stats::STATS
                        .cp_bin_ns
                        .load(Ordering::Relaxed)
                        .saturating_sub(bin_ns_before);
                    let setup_only_ns =
                        (t0.elapsed().as_nanos() as u64).saturating_sub(bin_ns_delta);
                    crate::stats::STATS
                        .cp_setup_ns
                        .fetch_add(setup_only_ns, Ordering::Relaxed);
                }
                cur_inst += batch_insts as u32;
            }
            if let Some(t0) = t_path {
                crate::stats::PROF
                    .draw_ser_multi_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                crate::stats::PROF
                    .draw_ser_multi_cnt
                    .fetch_add(1, Ordering::Relaxed);
                crate::stats::PROF
                    .draw_ser_multi_tris
                    .fetch_add(par_total_tris as u64, Ordering::Relaxed);
            }
            return;
        }

        // Fast path: indexed TRIANGLE_LIST + FILL + no user clip/cull distances (supports prim restart!).
        // Uses 2048-entry post-transform vertex cache + 7-bit outcode reject + zero-copy SOA setup!
        let use_indexed_tri_fast = indexed
            && eff_topology == sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST
            && pipe.polygon_mode == sys::VK_POLYGON_MODE_FILL
            && !skip_rast
            && !xfb_or_query_active
            && !pipe.vs.writes_viewport_index
            && clip_dist_count == 0
            && cull_dist_count == 0;

        if use_indexed_tri_fast {
            let t_path = if prof_on { Some(Instant::now()) } else { None };
            let restart_val: u32 = if ib_is_u16 {
                0xFFFF
            } else if ib_is_u8 {
                0xFF
            } else {
                0xFFFF_FFFF
            };
            const CHUNK_MAX_TRIS: usize = 64;
            let mut chunk_tris = [(0u16, 0u16, 0u16); CHUNK_MAX_TRIS];
            let mut miss_slots = [0u16; 64];
            let max_misses = (wave_width as usize).min(64);

            for inst_off in 0..instance_count {
                let instance_idx = first_instance.wrapping_add(inst_off);
                self.state.vs_scratch.vert_cache.begin_instance();
                let inst_gen = self.state.vs_scratch.vert_cache.gen;

                let mut elem_cursor = 0u32;
                while elem_cursor + 3 <= count {
                    let cur_pin = self.state.vs_scratch.vert_cache.next_pin();
                    let mut chunk_tri_count = 0usize;
                    let mut miss_count = 0usize;

                    while elem_cursor + 3 <= count && chunk_tri_count < CHUNK_MAX_TRIS {
                        let e0 = first_elem + elem_cursor;
                        let r0 =
                            unsafe { read_index_val(ib_ptr, ib_size, e0, ib_is_u16, ib_is_u8) };
                        if eff_prim_restart && r0 == restart_val {
                            elem_cursor += 1;
                            continue;
                        }
                        let r1 =
                            unsafe { read_index_val(ib_ptr, ib_size, e0 + 1, ib_is_u16, ib_is_u8) };
                        if eff_prim_restart && r1 == restart_val {
                            elem_cursor += 2;
                            continue;
                        }
                        let r2 =
                            unsafe { read_index_val(ib_ptr, ib_size, e0 + 2, ib_is_u16, ib_is_u8) };
                        if eff_prim_restart && r2 == restart_val {
                            elem_cursor += 3;
                            continue;
                        }
                        let v0 = (r0 as i32).wrapping_add(vertex_offset);
                        let v1 = (r1 as i32).wrapping_add(vertex_offset);
                        let v2 = (r2 as i32).wrapping_add(vertex_offset);
                        let s0 = (v0 as usize) & VERT_CACHE_MASK;
                        let s1 = (v1 as usize) & VERT_CACHE_MASK;
                        let s2 = (v2 as usize) & VERT_CACHE_MASK;

                        // Degenerate stride-2048 self-collision inside a single triangle: skip fast cache for this tri.
                        if (s0 == s1 && v0 != v1) || (s0 == s2 && v0 != v2) || (s1 == s2 && v1 != v2)
                        {
                            if chunk_tri_count > 0 {
                                break;
                            }
                            // Shade 3 vertices directly in scratch and emit single triangle.
                            self.state.vs_scratch.vertex_indices.0[0] = v0;
                            self.state.vs_scratch.vertex_indices.0[1] = v1;
                            self.state.vs_scratch.vertex_indices.0[2] = v2;
                            gather_vertex_inputs_soa_descs(
                                unsafe { &*eff_vbindings_ptr },
                                unsafe { &*eff_vattrs_ptr },
                                eff_vattr_count,
                                &vbs,
                                &self.state.vs_scratch.vertex_indices.0,
                                3,
                                first_instance,
                                inst_off,
                                pipe.vs.input_loc_mask,
                                pipe.vs.input_int_loc_mask,
                                &mut self.state.vs_scratch.in_attrs.0,
                            );
                            let mut vs_ctx = VertexWaveContext {
                                wave_width,
                                instance_index: instance_idx,
                                exec_mask: 0b111,
                                vertex_indices: self.state.vs_scratch.vertex_indices.0.as_ptr(),
                                in_attrs: self.state.vs_scratch.in_attrs.0.as_ptr(),
                                out_pos: self.state.vs_scratch.out_pos.0.as_mut_ptr(),
                                out_attrs: self.state.vs_scratch.out_attrs.0.as_mut_ptr(),
                                descriptors: desc_ptr_for_vs,
                                push_constants: self.state.push_constants.as_ptr(),
                                push_constants_size: self.state.push_constants_size,
                                base_vertex,
                                base_instance: first_instance,
                                draw_index,
                                out_point_size: self.state.vs_scratch.out_point_size.0.as_mut_ptr(),
                                out_clip_dist: self.state.vs_scratch.out_clip_dist.0.as_mut_ptr(),
                                out_cull_dist: self.state.vs_scratch.out_cull_dist.0.as_mut_ptr(),
                                out_viewport_index: core::ptr::null_mut(),
                                view_index: pre_rast_view_idx,
                            };
                            unsafe {
                                (pipe.vs.entry_fn)(&mut vs_ctx);
                            }
                            let mut cvs = [ClipVertex::default(); 3];
                            for l in 0..3 {
                                cvs[l].pos = [
                                    self.state.vs_scratch.out_pos.0[l],
                                    self.state.vs_scratch.out_pos.0[64 + l],
                                    self.state.vs_scratch.out_pos.0[128 + l],
                                    self.state.vs_scratch.out_pos.0[192 + l],
                                ];
                                for c in 0..active_varyings {
                                    cvs[l].varyings[c] =
                                        self.state.vs_scratch.out_attrs.0[c * 64 + l];
                                }
                            }
                            let (a, b, c_idx) = if pipe.provoking_vertex_last {
                                (2, 0, 1)
                            } else {
                                (0, 1, 2)
                            };
                            let rast_opts = RasterOptions {
                                depth_clamp: pipe.depth_clamp_enable,
                                depth_bias_enable: eff_depth_bias_enable,
                                depth_bias_constant: eff_bias_const,
                                depth_bias_slope: eff_bias_slope,
                                depth_bias_clamp: eff_bias_clamp,
                                depth_res_r,
                                prim_id,
                                layer: 0,
                                viewport_index: 0,
                            };
                            prim_id = prim_id.wrapping_add(1);
                            let poly_n = clip_triangle_vulkan_guard_band(
                                &cvs[a],
                                &cvs[b],
                                &cvs[c_idx],
                                active_varyings,
                                pipe.depth_clamp_enable,
                                neg1_to_1,
                                0,
                                0,
                                flat_mask,
                                nopersp_mask,
                                clip_poly,
                            );
                            for fi in 1..poly_n.saturating_sub(1) {
                                let tri_idx = self.alloc_tri_slot();
                                let survived = unsafe {
                                    self.shared
                                        .graphics_arena
                                        .tri_pool
                                        .get_mut(tri_idx)
                                        .build_with_opts(
                                            &clip_poly[0],
                                            &clip_poly[fi],
                                            &clip_poly[fi + 1],
                                            &viewport,
                                            clip_rect,
                                            cull_mode,
                                            front_face,
                                            active_varyings,
                                            &rast_opts,
                                        )
                                };
                                if survived {
                                    self.submit_tri_slot(tri_idx, state_slot);
                                } else {
                                    self.shared
                                        .graphics_arena
                                        .tri_pool
                                        .free_local(CP_WORKER_ID, tri_idx);
                                }
                            }
                            elem_cursor += 3;
                            continue;
                        }

                        // Dry-run check whether all 3 vertices fit into this chunk without evicting a pinned slot.
                        let vc = &mut self.state.vs_scratch.vert_cache;
                        let tri_verts = [(v0, s0), (v1, s1), (v2, s2)];
                        let mut needed_misses = 0usize;
                        let mut conflict = false;
                        for (idx_k, &(vk, sk)) in tri_verts.iter().enumerate() {
                            // Deduplicate within the same triangle.
                            let dup_in_tri = (0..idx_k).any(|j| tri_verts[j].0 == vk);
                            if dup_in_tri {
                                continue;
                            }
                            if vc.tag_gen[sk] == inst_gen && vc.tag_vidx[sk] == vk {
                                continue;
                            }
                            if vc.pin_gen[sk] == cur_pin {
                                conflict = true;
                                break;
                            }
                            needed_misses += 1;
                        }
                        if conflict || miss_count + needed_misses > max_misses {
                            break;
                        }

                        // Commit triangle to chunk and queue any cache misses.
                        for &(vk, sk) in &tri_verts {
                            if vc.tag_gen[sk] == inst_gen && vc.tag_vidx[sk] == vk {
                                vc.pin_gen[sk] = cur_pin;
                            } else {
                                vc.tag_gen[sk] = inst_gen;
                                vc.tag_vidx[sk] = vk;
                                vc.pin_gen[sk] = cur_pin;
                                self.state.vs_scratch.vertex_indices.0[miss_count] = vk;
                                miss_slots[miss_count] = sk as u16;
                                miss_count += 1;
                            }
                        }
                        chunk_tris[chunk_tri_count] = if pipe.provoking_vertex_last {
                            (s2 as u16, s0 as u16, s1 as u16)
                        } else {
                            (s0 as u16, s1 as u16, s2 as u16)
                        };
                        chunk_tri_count += 1;
                        elem_cursor += 3;
                    }

                    // Run VS ONCE for ONLY the unique cache-miss vertices in this chunk!
                    if miss_count > 0 {
                        let t_vs = if stats_on { Some(Instant::now()) } else { None };
                        let exec_mask = if miss_count == 64 {
                            u64::MAX
                        } else {
                            (1u64 << miss_count) - 1
                        };
                        gather_vertex_inputs_soa_descs(
                            unsafe { &*eff_vbindings_ptr },
                            unsafe { &*eff_vattrs_ptr },
                            eff_vattr_count,
                            &vbs,
                            &self.state.vs_scratch.vertex_indices.0,
                            miss_count,
                            first_instance,
                            inst_off,
                            pipe.vs.input_loc_mask,
                            pipe.vs.input_int_loc_mask,
                            &mut self.state.vs_scratch.in_attrs.0,
                        );
                        let mut vs_ctx = VertexWaveContext {
                            wave_width,
                            instance_index: instance_idx,
                            exec_mask,
                            vertex_indices: self.state.vs_scratch.vertex_indices.0.as_ptr(),
                            in_attrs: self.state.vs_scratch.in_attrs.0.as_ptr(),
                            out_pos: self.state.vs_scratch.out_pos.0.as_mut_ptr(),
                            out_attrs: self.state.vs_scratch.out_attrs.0.as_mut_ptr(),
                            descriptors: desc_ptr_for_vs,
                            push_constants: self.state.push_constants.as_ptr(),
                            push_constants_size: self.state.push_constants_size,
                            base_vertex,
                            base_instance: first_instance,
                            draw_index,
                            out_point_size: self.state.vs_scratch.out_point_size.0.as_mut_ptr(),
                            out_clip_dist: self.state.vs_scratch.out_clip_dist.0.as_mut_ptr(),
                            out_cull_dist: self.state.vs_scratch.out_cull_dist.0.as_mut_ptr(),
                            out_viewport_index: core::ptr::null_mut(),
                            view_index: pre_rast_view_idx,
                        };
                        unsafe {
                            (pipe.vs.entry_fn)(&mut vs_ctx);
                        }
                        pretransform_wave_soa(
                            &self.state.vs_scratch.out_pos.0,
                            miss_count,
                            &viewport,
                            pipe.depth_clamp_enable,
                            neg1_to_1,
                            &mut self.state.vs_scratch.pre_wave,
                        );
                        let out_pos = &self.state.vs_scratch.out_pos.0;
                        let out_attrs = &self.state.vs_scratch.out_attrs.0;
                        let pw = &self.state.vs_scratch.pre_wave;
                        let vc = &mut self.state.vs_scratch.vert_cache;
                        for l in 0..miss_count {
                            let s = miss_slots[l] as usize;
                            let oc = pw.oc[l];
                            vc.outcode[s] = oc;
                            if oc == 0 {
                                vc.screen[s] = CachedScreenVert {
                                    fx: pw.fx[l],
                                    fy: pw.fy[l],
                                    z: pw.z[l],
                                    q: pw.q[l],
                                };
                            }
                            vc.pos[s] = [
                                out_pos[l],
                                out_pos[64 + l],
                                out_pos[128 + l],
                                out_pos[192 + l],
                            ];
                            let dst_v = &mut vc.varyings[s];
                            for c in 0..active_varyings {
                                dst_v[c] = out_attrs[c * 64 + l];
                            }
                        }
                        if let Some(t0) = t_vs {
                            crate::stats::STATS
                                .verts
                                .fetch_add(miss_count as u64, Ordering::Relaxed);
                            crate::stats::STATS
                                .cp_vs_ns
                                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        }
                    }

                    if kill == crate::stats::KillStage::AfterVs {
                        continue;
                    }

                    // Assemble, outcode-reject, backface-cull, and setup all chunk triangles!
                    let t_setup = if stats_on { Some(Instant::now()) } else { None };
                    let bin_ns_before = if stats_on {
                        crate::stats::STATS.cp_bin_ns.load(Ordering::Relaxed)
                    } else {
                        0
                    };
                    let mut n_clip_out = 0u64;
                    let mut n_cull_empty = 0u64;
                    let mut n_surv = 0u64;
                    if stats_on {
                        crate::stats::STATS
                            .tris_in
                            .fetch_add(chunk_tri_count as u64, Ordering::Relaxed);
                    }
                    for ti in 0..chunk_tri_count {
                        let (s0_u, s1_u, s2_u) = chunk_tris[ti];
                        let (s0, s1, s2) = (s0_u as usize, s1_u as usize, s2_u as usize);
                        let (oc0, oc1, oc2) = {
                            let vc = &self.state.vs_scratch.vert_cache;
                            (vc.outcode[s0], vc.outcode[s1], vc.outcode[s2])
                        };
                        let cur_prim_id = prim_id;
                        prim_id = prim_id.wrapping_add(1);

                        // 1. 7-bit frustum outcode trivial reject (skips ~64% of Aquarium tris in 2ns!).
                        if (oc0 & oc1 & oc2) != 0 {
                            n_clip_out += 1;
                            continue;
                        }

                        let rast_opts = RasterOptions {
                            depth_clamp: pipe.depth_clamp_enable,
                            depth_bias_enable: eff_depth_bias_enable,
                            depth_bias_constant: eff_bias_const,
                            depth_bias_slope: eff_bias_slope,
                            depth_bias_clamp: eff_bias_clamp,
                            depth_res_r,
                            prim_id: cur_prim_id,
                            layer: 0,
                            viewport_index: 0,
                        };

                        // 2. Unclipped fast path: read AVX2 pre-transformed `(fx, fy, z, q)` from
                        // 16B AoS `vert_cache.screen` — zero scalar `1/w` divisions or viewport math!
                        if (oc0 | oc1 | oc2) == 0 {
                            let Some(pre) = ({
                                let vc = &self.state.vs_scratch.vert_cache;
                                let v0 = vc.screen[s0];
                                let v1 = vc.screen[s1];
                                let v2 = vc.screen[s2];
                                precheck_triangle_pretransformed(
                                    v0.fx,
                                    v0.fy,
                                    v0.z,
                                    v0.q,
                                    v1.fx,
                                    v1.fy,
                                    v1.z,
                                    v1.q,
                                    v2.fx,
                                    v2.fy,
                                    v2.z,
                                    v2.q,
                                    clip_rect,
                                    cull_mode,
                                    front_face,
                                )
                            }) else {
                                n_cull_empty += 1;
                                continue;
                            };
                            let tri_idx = self.alloc_tri_slot();
                            {
                                let vc = &self.state.vs_scratch.vert_cache;
                                unsafe {
                                    self.shared
                                        .graphics_arena
                                        .tri_pool
                                        .get_mut(tri_idx)
                                        .fill_from_prechecked(
                                            &pre,
                                            &vc.varyings[s0][..active_varyings],
                                            &vc.varyings[s1][..active_varyings],
                                            &vc.varyings[s2][..active_varyings],
                                            &viewport,
                                            &rast_opts,
                                        );
                                }
                            }
                            n_surv += 1;
                            self.submit_tri_slot(tri_idx, state_slot);
                            continue;
                        }

                        // 3. Triangle straddles a frustum plane (~1% of tris): reuse thread-local
                        // `ring_verts` scratch (avoids 1.5 KiB `ClipVertex::default()` stack zeroing).
                        let ring_v = unsafe { &mut (*cp_clip_ptr).ring_verts };
                        {
                            let vc = &self.state.vs_scratch.vert_cache;
                            ring_v[0].pos = vc.pos[s0];
                            ring_v[1].pos = vc.pos[s1];
                            ring_v[2].pos = vc.pos[s2];
                            ring_v[0].point_size = 1.0;
                            ring_v[1].point_size = 1.0;
                            ring_v[2].point_size = 1.0;
                            ring_v[0].varyings[..active_varyings]
                                .copy_from_slice(&vc.varyings[s0][..active_varyings]);
                            ring_v[1].varyings[..active_varyings]
                                .copy_from_slice(&vc.varyings[s1][..active_varyings]);
                            ring_v[2].varyings[..active_varyings]
                                .copy_from_slice(&vc.varyings[s2][..active_varyings]);
                        }
                        let poly_n = clip_triangle_vulkan_guard_band(
                            &ring_v[0],
                            &ring_v[1],
                            &ring_v[2],
                            active_varyings,
                            pipe.depth_clamp_enable,
                            neg1_to_1,
                            0,
                            0,
                            flat_mask,
                            nopersp_mask,
                            clip_poly,
                        );
                        if poly_n < 3 {
                            n_clip_out += 1;
                            continue;
                        }
                        for fi in 1..(poly_n - 1) {
                            let Some(pre) = precheck_triangle(
                                clip_poly[0].pos,
                                clip_poly[fi].pos,
                                clip_poly[fi + 1].pos,
                                &viewport,
                                clip_rect,
                                cull_mode,
                                front_face,
                            ) else {
                                n_cull_empty += 1;
                                continue;
                            };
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
                                        &viewport,
                                        &rast_opts,
                                    );
                            }
                            n_surv += 1;
                            self.submit_tri_slot(tri_idx, state_slot);
                        }
                    }
                    if let Some(t0) = t_setup {
                        crate::stats::STATS
                            .tris_clipped_out
                            .fetch_add(n_clip_out, Ordering::Relaxed);
                        crate::stats::STATS
                            .tris_culled_or_empty
                            .fetch_add(n_cull_empty, Ordering::Relaxed);
                        crate::stats::STATS
                            .tris_survived
                            .fetch_add(n_surv, Ordering::Relaxed);
                        let bin_ns_delta = crate::stats::STATS
                            .cp_bin_ns
                            .load(Ordering::Relaxed)
                            .saturating_sub(bin_ns_before);
                        let setup_only_ns =
                            (t0.elapsed().as_nanos() as u64).saturating_sub(bin_ns_delta);
                        crate::stats::STATS
                            .cp_setup_ns
                            .fetch_add(setup_only_ns, Ordering::Relaxed);
                    }
                }
            }
            if let Some(t0) = t_path {
                crate::stats::PROF
                    .draw_idx_fast_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                crate::stats::PROF
                    .draw_idx_fast_cnt
                    .fetch_add(1, Ordering::Relaxed);
                crate::stats::PROF
                    .draw_idx_fast_tris
                    .fetch_add(par_total_tris as u64, Ordering::Relaxed);
            }
            return;
        }

        // Fast serial SOA path for TRIANGLE_STRIP (indexed or non-indexed) and non-indexed
        // TRIANGLE_LIST with large vertex counts (`count > ww_serial` or `instance_count == 1`).
        // Uses 2-vertex wave overlap for strips and reads varyings directly from SOA ONLY after
        // outcode + `precheck_triangle` pass (eliminating `ClipVertex` ring & culled copies!).
        let use_serial_strip_list_fast = (is_tri_strip || (!indexed && is_tri_list))
            && !eff_prim_restart
            && !skip_rast
            && !xfb_or_query_active
            && !pipe.vs.writes_viewport_index
            && clip_dist_count == 0
            && cull_dist_count == 0
            && pipe.polygon_mode == sys::VK_POLYGON_MODE_FILL
            && tris_per_inst > 0;

        if use_serial_strip_list_fast {
            let t_path = if prof_on { Some(Instant::now()) } else { None };
            let strip_step = ww_serial.saturating_sub(2).max(1) as u32;
            let list_step = ((ww_serial / 3).max(1) * 3) as u32;
            for inst_off in 0..instance_count {
                let instance_idx = first_instance.wrapping_add(inst_off);
                let mut local_v = 0u32;
                while local_v + 3 <= count {
                    let lanes = if is_tri_strip {
                        ((count - local_v) as usize).min(ww_serial)
                    } else {
                        ((count - local_v) as usize).min(list_step as usize)
                    };
                    for l in 0..lanes {
                        let e = first_elem.wrapping_add(local_v + l as u32);
                        self.state.vs_scratch.vertex_indices.0[l] = if indexed {
                            let raw = unsafe {
                                read_index_val(ib_ptr, ib_size, e, ib_is_u16, ib_is_u8)
                            };
                            (raw as i32).wrapping_add(vertex_offset)
                        } else {
                            e as i32
                        };
                    }
                    let t_vs = if stats_on { Some(Instant::now()) } else { None };
                    gather_vertex_inputs_soa_descs(
                        unsafe { &*eff_vbindings_ptr },
                        unsafe { &*eff_vattrs_ptr },
                        eff_vattr_count,
                        &vbs,
                        &self.state.vs_scratch.vertex_indices.0,
                        lanes,
                        first_instance,
                        inst_off,
                        pipe.vs.input_loc_mask,
                        pipe.vs.input_int_loc_mask,
                        &mut self.state.vs_scratch.in_attrs.0,
                    );
                    let exec_mask = if lanes == 64 {
                        u64::MAX
                    } else {
                        (1u64 << lanes) - 1
                    };
                    let mut vs_ctx = VertexWaveContext {
                        wave_width,
                        instance_index: instance_idx,
                        exec_mask,
                        vertex_indices: self.state.vs_scratch.vertex_indices.0.as_ptr(),
                        in_attrs: self.state.vs_scratch.in_attrs.0.as_ptr(),
                        out_pos: self.state.vs_scratch.out_pos.0.as_mut_ptr(),
                        out_attrs: self.state.vs_scratch.out_attrs.0.as_mut_ptr(),
                        descriptors: desc_ptr_for_vs,
                        push_constants: self.state.push_constants.as_ptr(),
                        push_constants_size: self.state.push_constants_size,
                        base_vertex,
                        base_instance: first_instance,
                        draw_index,
                        out_point_size: self.state.vs_scratch.out_point_size.0.as_mut_ptr(),
                        out_clip_dist: self.state.vs_scratch.out_clip_dist.0.as_mut_ptr(),
                        out_cull_dist: self.state.vs_scratch.out_cull_dist.0.as_mut_ptr(),
                        out_viewport_index: core::ptr::null_mut(),
                        view_index: pre_rast_view_idx,
                    };
                    unsafe { (pipe.vs.entry_fn)(&mut vs_ctx) };
                    if let Some(t0) = t_vs {
                        crate::stats::STATS.verts.fetch_add(lanes as u64, Ordering::Relaxed);
                        crate::stats::STATS
                            .cp_vs_ns
                            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                    if kill != crate::stats::KillStage::AfterVs {
                        let t_setup = if stats_on { Some(Instant::now()) } else { None };
                        let bin_ns_before = if stats_on {
                            crate::stats::STATS.cp_bin_ns.load(Ordering::Relaxed)
                        } else {
                            0
                        };
                        let batch_tris = if is_tri_strip { lanes - 2 } else { lanes / 3 };
                        let base_t = if is_tri_strip { local_v } else { local_v / 3 };
                        let mut n_clip_out = 0u64;
                        let mut n_cull_empty = 0u64;
                        let mut n_surv = 0u64;
                        pretransform_wave_soa(
                            &self.state.vs_scratch.out_pos.0,
                            lanes,
                            &viewport,
                            pipe.depth_clamp_enable,
                            neg1_to_1,
                            &mut self.state.vs_scratch.pre_wave,
                        );
                        for ti in 0..batch_tris {
                            let t_idx = base_t + ti as u32;
                            let (l0, l1, l2) = if is_tri_strip {
                                let a = ti;
                                let b = ti + 1;
                                let c = ti + 2;
                                if (t_idx & 1) == 0 {
                                    if pipe.provoking_vertex_last { (c, a, b) } else { (a, b, c) }
                                } else if pipe.provoking_vertex_last {
                                    (c, b, a)
                                } else {
                                    (a, c, b)
                                }
                            } else {
                                let b = ti * 3;
                                if pipe.provoking_vertex_last {
                                    (b + 2, b, b + 1)
                                } else {
                                    (b, b + 1, b + 2)
                                }
                            };
                            let oc0 = self.state.vs_scratch.pre_wave.oc[l0];
                            let oc1 = self.state.vs_scratch.pre_wave.oc[l1];
                            let oc2 = self.state.vs_scratch.pre_wave.oc[l2];
                            if (oc0 & oc1 & oc2) != 0 {
                                n_clip_out += 1;
                                continue;
                            }
                            if (oc0 | oc1 | oc2) == 0 {
                                let Some(pre) = precheck_triangle_from_wave(
                                    &self.state.vs_scratch.pre_wave,
                                    l0,
                                    l1,
                                    l2,
                                    clip_rect,
                                    cull_mode,
                                    front_face,
                                ) else {
                                    n_cull_empty += 1;
                                    continue;
                                };
                                let rast_opts = RasterOptions {
                                    depth_clamp: pipe.depth_clamp_enable,
                                    depth_bias_enable: eff_depth_bias_enable,
                                    depth_bias_constant: eff_bias_const,
                                    depth_bias_slope: eff_bias_slope,
                                    depth_bias_clamp: eff_bias_clamp,
                                    depth_res_r,
                                    prim_id: t_idx,
                                    layer: 0,
                                    viewport_index: 0,
                                };
                                let tri_idx = self.alloc_tri_slot();
                                unsafe {
                                    self.shared
                                        .graphics_arena
                                        .tri_pool
                                        .get_mut(tri_idx)
                                        .fill_from_prechecked_soa(
                                            &pre,
                                            &self.state.vs_scratch.out_attrs.0,
                                            l0,
                                            l1,
                                            l2,
                                            active_varyings,
                                            &viewport,
                                            &rast_opts,
                                        );
                                }
                                n_surv += 1;
                                self.submit_tri_slot(tri_idx, state_slot);
                            } else {
                                let p0 = [
                                    self.state.vs_scratch.out_pos.0[l0],
                                    self.state.vs_scratch.out_pos.0[64 + l0],
                                    self.state.vs_scratch.out_pos.0[128 + l0],
                                    self.state.vs_scratch.out_pos.0[192 + l0],
                                ];
                                let p1 = [
                                    self.state.vs_scratch.out_pos.0[l1],
                                    self.state.vs_scratch.out_pos.0[64 + l1],
                                    self.state.vs_scratch.out_pos.0[128 + l1],
                                    self.state.vs_scratch.out_pos.0[192 + l1],
                                ];
                                let p2 = [
                                    self.state.vs_scratch.out_pos.0[l2],
                                    self.state.vs_scratch.out_pos.0[64 + l2],
                                    self.state.vs_scratch.out_pos.0[128 + l2],
                                    self.state.vs_scratch.out_pos.0[192 + l2],
                                ];
                                let rast_opts = RasterOptions {
                                    depth_clamp: pipe.depth_clamp_enable,
                                    depth_bias_enable: eff_depth_bias_enable,
                                    depth_bias_constant: eff_bias_const,
                                    depth_bias_slope: eff_bias_slope,
                                    depth_bias_clamp: eff_bias_clamp,
                                    depth_res_r,
                                    prim_id: t_idx,
                                    layer: 0,
                                    viewport_index: 0,
                                };
                                let mut c0 = ClipVertex { pos: p0, ..ClipVertex::default() };
                                let mut c1 = ClipVertex { pos: p1, ..ClipVertex::default() };
                                let mut c2 = ClipVertex { pos: p2, ..ClipVertex::default() };
                                for c in 0..active_varyings {
                                    c0.varyings[c] = self.state.vs_scratch.out_attrs.0[c * 64 + l0];
                                    c1.varyings[c] = self.state.vs_scratch.out_attrs.0[c * 64 + l1];
                                    c2.varyings[c] = self.state.vs_scratch.out_attrs.0[c * 64 + l2];
                                }
                                let poly_n = clip_triangle_vulkan_guard_band(
                                    &c0,
                                    &c1,
                                    &c2,
                                    active_varyings,
                                    pipe.depth_clamp_enable,
                                    neg1_to_1,
                                    0,
                                    0,
                                    flat_mask,
                                    nopersp_mask,
                                    clip_poly,
                                );
                                if poly_n < 3 {
                                    n_clip_out += 1;
                                } else {
                                    for fi in 1..(poly_n - 1) {
                                        let Some(pre) = precheck_triangle(
                                            clip_poly[0].pos,
                                            clip_poly[fi].pos,
                                            clip_poly[fi + 1].pos,
                                            &viewport,
                                            clip_rect,
                                            cull_mode,
                                            front_face,
                                        ) else {
                                            n_cull_empty += 1;
                                            continue;
                                        };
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
                                                    &viewport,
                                                    &rast_opts,
                                                );
                                        }
                                        n_surv += 1;
                                        self.submit_tri_slot(tri_idx, state_slot);
                                    }
                                }
                            }
                        }
                        if let Some(t0) = t_setup {
                            crate::stats::STATS
                                .tris_in
                                .fetch_add(batch_tris as u64, Ordering::Relaxed);
                            crate::stats::STATS
                                .tris_clipped_out
                                .fetch_add(n_clip_out, Ordering::Relaxed);
                            crate::stats::STATS
                                .tris_culled_or_empty
                                .fetch_add(n_cull_empty, Ordering::Relaxed);
                            crate::stats::STATS
                                .tris_survived
                                .fetch_add(n_surv, Ordering::Relaxed);
                            let bin_ns_delta = crate::stats::STATS
                                .cp_bin_ns
                                .load(Ordering::Relaxed)
                                .saturating_sub(bin_ns_before);
                            let setup_only_ns =
                                (t0.elapsed().as_nanos() as u64).saturating_sub(bin_ns_delta);
                            crate::stats::STATS
                                .cp_setup_ns
                                .fetch_add(setup_only_ns, Ordering::Relaxed);
                        }
                    }
                    if is_tri_strip {
                        if lanes < ww_serial {
                            break;
                        }
                        local_v += strip_step;
                    } else {
                        local_v += lanes as u32;
                    }
                }
            }
            if let Some(t0) = t_path {
                crate::stats::PROF
                    .draw_ser_multi_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                crate::stats::PROF
                    .draw_ser_multi_cnt
                    .fetch_add(1, Ordering::Relaxed);
                crate::stats::PROF
                    .draw_ser_multi_tris
                    .fetch_add(par_total_tris as u64, Ordering::Relaxed);
            }
            return;
        }

        // General path: non-indexed draws, strips, fans, lines, points, prim restart, or clip/cull distances.
        // Uses compact uninitialized ring slots (zero 596B per-vertex memset) + outcode & precheck fast path!
        let t_path_gen = if prof_on { Some(Instant::now()) } else { None };
        let ring_verts: &mut [ClipVertex; 3] = unsafe { &mut (*cp_clip_ptr).ring_verts };
        let fan_first: &mut ClipVertex = unsafe { &mut (*cp_clip_ptr).fan_first };
        let cv_tmp: &mut ClipVertex = unsafe { &mut (*cp_clip_ptr).cv_tmp };

        #[inline(always)]
        fn copy_cv_compact(
            dst: &mut ClipVertex,
            src: &ClipVertex,
            n_var: usize,
            n_clip: usize,
            n_cull: usize,
        ) {
            dst.pos = src.pos;
            dst.point_size = src.point_size;
            dst.viewport_index = src.viewport_index;
            dst.varyings[..n_var].copy_from_slice(&src.varyings[..n_var]);
            if n_clip > 0 {
                dst.clip_dist[..n_clip].copy_from_slice(&src.clip_dist[..n_clip]);
            }
            if n_cull > 0 {
                dst.cull_dist[..n_cull].copy_from_slice(&src.cull_dist[..n_cull]);
            }
        }

        for inst_off in 0..instance_count {
            let instance_idx = first_instance.wrapping_add(inst_off);
            let mut emitted_in_inst = 0u32;
            let mut stipple_counter = 0.0f32;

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
                    let e = first_elem + elem + (lane as u32);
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
                            0
                        } else {
                            (raw_u32 as i32).wrapping_add(vertex_offset)
                        }
                    } else {
                        e as i32
                    };
                    self.state.vs_scratch.vertex_indices.0[lane] = vidx;
                    self.state.vs_scratch.out_point_size.0[lane] = 1.0;
                    self.state.vs_scratch.out_viewport_index.0[lane] = 0;
                }

                let t_vs = if stats_on { Some(Instant::now()) } else { None };
                gather_vertex_inputs_soa_descs(
                    unsafe { &*eff_vbindings_ptr },
                    unsafe { &*eff_vattrs_ptr },
                    eff_vattr_count,
                    &vbs,
                    &self.state.vs_scratch.vertex_indices.0,
                    lanes,
                    first_instance,
                    inst_off,
                    pipe.vs.input_loc_mask,
                    pipe.vs.input_int_loc_mask,
                    &mut self.state.vs_scratch.in_attrs.0,
                );

                if exec_mask != 0 {
                    let mut vs_ctx = VertexWaveContext {
                        wave_width,
                        instance_index: instance_idx,
                        exec_mask,
                        vertex_indices: self.state.vs_scratch.vertex_indices.0.as_ptr(),
                        in_attrs: self.state.vs_scratch.in_attrs.0.as_ptr(),
                        out_pos: self.state.vs_scratch.out_pos.0.as_mut_ptr(),
                        out_attrs: self.state.vs_scratch.out_attrs.0.as_mut_ptr(),
                        descriptors: desc_ptr_for_vs,
                        push_constants: self.state.push_constants.as_ptr(),
                        push_constants_size: self.state.push_constants_size,
                        base_vertex,
                        base_instance: first_instance,
                        draw_index,
                        out_point_size: self.state.vs_scratch.out_point_size.0.as_mut_ptr(),
                        out_clip_dist: self.state.vs_scratch.out_clip_dist.0.as_mut_ptr(),
                        out_cull_dist: self.state.vs_scratch.out_cull_dist.0.as_mut_ptr(),
                        out_viewport_index: self.state.vs_scratch.out_viewport_index.0.as_mut_ptr(),
                        view_index: if pipe.pre_raster_view_index_from_device_index {
                            0
                        } else {
                            self.state.current_view_index
                        },
                    };
                    unsafe {
                        (pipe.vs.entry_fn)(&mut vs_ctx);
                    }
                }
                if let Some(t0) = t_vs {
                    crate::stats::STATS
                        .verts
                        .fetch_add(lanes as u64, Ordering::Relaxed);
                    crate::stats::STATS
                        .cp_vs_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }

                if (skip_rast && !xfb_or_query_active) || kill == crate::stats::KillStage::AfterVs {
                    elem += lanes as u32;
                    continue;
                }

                // Primitive assembly -> Outcode Reject -> Precheck Cull -> Clip -> Setup -> Tile Binning
                let t_asm = if stats_on { Some(Instant::now()) } else { None };
                let bin_ns_before = if stats_on {
                    crate::stats::STATS.cp_bin_ns.load(Ordering::Relaxed)
                } else {
                    0
                };
                for lane in 0..lanes {
                    if (restart_mask & (1u64 << lane)) != 0 {
                        emitted_in_inst = 0;
                        stipple_counter = 0.0;
                        continue;
                    }
                    cv_tmp.pos = [
                        self.state.vs_scratch.out_pos.0[0 * 64 + lane],
                        self.state.vs_scratch.out_pos.0[1 * 64 + lane],
                        self.state.vs_scratch.out_pos.0[2 * 64 + lane],
                        self.state.vs_scratch.out_pos.0[3 * 64 + lane],
                    ];
                    cv_tmp.point_size = self.state.vs_scratch.out_point_size.0[lane];
                    cv_tmp.viewport_index = self.state.vs_scratch.out_viewport_index.0[lane];
                    for c in 0..active_varyings {
                        cv_tmp.varyings[c] = self.state.vs_scratch.out_attrs.0[c * 64 + lane];
                    }
                    for c in 0..clip_dist_count {
                        cv_tmp.clip_dist[c] = self.state.vs_scratch.out_clip_dist.0[c * 64 + lane];
                    }
                    for c in 0..cull_dist_count {
                        cv_tmp.cull_dist[c] = self.state.vs_scratch.out_cull_dist.0[c * 64 + lane];
                    }
                    if active_varyings > CLIP_DIST_VARYING_BASE {
                        for c in 0..clip_dist_count {
                            let s = CLIP_DIST_VARYING_BASE + c;
                            if s < active_varyings {
                                cv_tmp.varyings[s] = cv_tmp.clip_dist[c];
                            }
                        }
                        if active_varyings > CULL_DIST_VARYING_BASE {
                            for c in 0..cull_dist_count {
                                let s = CULL_DIST_VARYING_BASE + c;
                                if s < active_varyings {
                                    cv_tmp.varyings[s] = cv_tmp.cull_dist[c];
                                }
                            }
                        }
                    }

                    match eff_topology {
                        sys::VK_PRIMITIVE_TOPOLOGY_POINT_LIST => {
                            let cur_prim_id = prim_id;
                            prim_id = prim_id.wrapping_add(1);
                            if xfb_or_query_active {
                                let vref: [&ClipVertex; 1] = [cv_tmp];
                                self.record_xfb_clip_verts(&pipe.vs.xfb, 0, &vref, cur_prim_id);
                            }
                            if !skip_rast {
                                let (p_vp, p_cr) = active_vps.get(cv_tmp.viewport_index);
                                if !p_cr.is_empty() {
                                    let rast_opts = RasterOptions {
                                        depth_clamp: pipe.depth_clamp_enable,
                                        depth_bias_enable: false,
                                        depth_bias_constant: 0.0,
                                        depth_bias_slope: 0.0,
                                        depth_bias_clamp: 0.0,
                                        depth_res_r,
                                        prim_id: cur_prim_id,
                                        layer: 0,
                                        viewport_index: cv_tmp.viewport_index,
                                    };
                                    if let Some(q) = expand_point_vulkan(
                                        cv_tmp,
                                        p_vp,
                                        pipe.depth_clamp_enable,
                                        clip_dist_count,
                                        cull_dist_count,
                                    ) {
                                        self.submit_expanded_quad(
                                            &q,
                                            p_vp,
                                            p_cr,
                                            active_varyings,
                                            &rast_opts,
                                            state_slot,
                                        );
                                    }
                                }
                            }
                        }
                        sys::VK_PRIMITIVE_TOPOLOGY_LINE_LIST
                        | sys::VK_PRIMITIVE_TOPOLOGY_LINE_STRIP
                        | sys::VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY
                        | sys::VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY => {
                            let emit_line = match eff_topology {
                                sys::VK_PRIMITIVE_TOPOLOGY_LINE_LIST => {
                                    let slot = (emitted_in_inst & 1) as usize;
                                    emitted_in_inst += 1;
                                    copy_cv_compact(
                                        &mut ring_verts[slot],
                                        cv_tmp,
                                        active_varyings,
                                        clip_dist_count,
                                        cull_dist_count,
                                    );
                                    slot == 1
                                }
                                sys::VK_PRIMITIVE_TOPOLOGY_LINE_STRIP => {
                                    let idx = emitted_in_inst;
                                    emitted_in_inst += 1;
                                    if idx == 0 {
                                        copy_cv_compact(
                                            &mut ring_verts[0],
                                            cv_tmp,
                                            active_varyings,
                                            clip_dist_count,
                                            cull_dist_count,
                                        );
                                        false
                                    } else {
                                        copy_cv_compact(
                                            &mut ring_verts[1],
                                            cv_tmp,
                                            active_varyings,
                                            clip_dist_count,
                                            cull_dist_count,
                                        );
                                        true
                                    }
                                }
                                sys::VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY => {
                                    let m = emitted_in_inst & 3;
                                    emitted_in_inst += 1;
                                    if m == 1 {
                                        copy_cv_compact(
                                            &mut ring_verts[0],
                                            cv_tmp,
                                            active_varyings,
                                            clip_dist_count,
                                            cull_dist_count,
                                        );
                                    } else if m == 2 {
                                        copy_cv_compact(
                                            &mut ring_verts[1],
                                            cv_tmp,
                                            active_varyings,
                                            clip_dist_count,
                                            cull_dist_count,
                                        );
                                    }
                                    m == 3
                                }
                                _ => {
                                    // VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY
                                    let idx = emitted_in_inst;
                                    emitted_in_inst += 1;
                                    if idx == 1 {
                                        copy_cv_compact(
                                            &mut ring_verts[0],
                                            cv_tmp,
                                            active_varyings,
                                            clip_dist_count,
                                            cull_dist_count,
                                        );
                                        false
                                    } else if idx == 2 {
                                        copy_cv_compact(
                                            &mut ring_verts[1],
                                            cv_tmp,
                                            active_varyings,
                                            clip_dist_count,
                                            cull_dist_count,
                                        );
                                        false
                                    } else {
                                        idx >= 3
                                    }
                                }
                            };
                            if emit_line {
                                let cur_prim_id = prim_id;
                                prim_id = prim_id.wrapping_add(1);
                                if xfb_or_query_active {
                                    let vref: [&ClipVertex; 2] = [&ring_verts[0], &ring_verts[1]];
                                    self.record_xfb_clip_verts(&pipe.vs.xfb, 0, &vref, cur_prim_id);
                                }
                                if !skip_rast {
                                    let is_strip_topo = matches!(
                                        eff_topology,
                                        sys::VK_PRIMITIVE_TOPOLOGY_LINE_STRIP
                                            | sys::VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY
                                    );
                                    let cur_stipple =
                                        if is_strip_topo { stipple_counter } else { 0.0 };
                                    let (la, lb) = if pipe.provoking_vertex_last {
                                        (&ring_verts[1], &ring_verts[0])
                                    } else {
                                        (&ring_verts[0], &ring_verts[1])
                                    };
                                    let (l_vp, l_cr) = active_vps.get(la.viewport_index);
                                    if !l_cr.is_empty() {
                                        let rast_opts = RasterOptions {
                                            depth_clamp: pipe.depth_clamp_enable,
                                            depth_bias_enable: false,
                                            depth_bias_constant: 0.0,
                                            depth_bias_slope: 0.0,
                                            depth_bias_clamp: 0.0,
                                            depth_res_r,
                                            prim_id: cur_prim_id,
                                            layer: 0,
                                            viewport_index: la.viewport_index,
                                        };
                                        if let Some((q, next_stipple)) =
                                            clip_and_expand_line_vulkan_mode(
                                                la,
                                                lb,
                                                active_varyings,
                                                l_vp,
                                                eff_line_width,
                                                pipe.depth_clamp_enable,
                                                clip_dist_count,
                                                cull_dist_count,
                                                pipe.line_rasterization_mode,
                                                cur_stipple,
                                            )
                                        {
                                            if is_strip_topo {
                                                stipple_counter = next_stipple;
                                            }
                                            self.submit_expanded_quad(
                                                &q,
                                                l_vp,
                                                l_cr,
                                                active_varyings,
                                                &rast_opts,
                                                state_slot,
                                            );
                                        }
                                    }
                                }
                                if eff_topology == sys::VK_PRIMITIVE_TOPOLOGY_LINE_STRIP {
                                    let (r0, r1) = ring_verts.split_at_mut(1);
                                    copy_cv_compact(
                                        &mut r0[0],
                                        &r1[0],
                                        active_varyings,
                                        clip_dist_count,
                                        cull_dist_count,
                                    );
                                } else if eff_topology
                                    == sys::VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY
                                {
                                    let (r0, r1) = ring_verts.split_at_mut(1);
                                    copy_cv_compact(
                                        &mut r0[0],
                                        &r1[0],
                                        active_varyings,
                                        clip_dist_count,
                                        cull_dist_count,
                                    );
                                    copy_cv_compact(
                                        &mut ring_verts[1],
                                        cv_tmp,
                                        active_varyings,
                                        clip_dist_count,
                                        cull_dist_count,
                                    );
                                }
                            }
                        }
                        _ => {
                            // Zero-shift rotating ring assembly for strips/fans/lists!
                            let tri_ready: Option<(usize, usize, usize)> = match eff_topology {
                                sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP => {
                                    let idx = emitted_in_inst;
                                    emitted_in_inst += 1;
                                    let slot = (idx % 3) as usize;
                                    copy_cv_compact(
                                        &mut ring_verts[slot],
                                        cv_tmp,
                                        active_varyings,
                                        clip_dist_count,
                                        cull_dist_count,
                                    );
                                    if idx < 2 {
                                        None
                                    } else {
                                        let k = idx - 2;
                                        let s0 = (k % 3) as usize;
                                        let s1 = ((k + 1) % 3) as usize;
                                        if (k & 1) == 0 {
                                            if pipe.provoking_vertex_last {
                                                Some((slot, s0, s1))
                                            } else {
                                                Some((s0, s1, slot))
                                            }
                                        } else if pipe.provoking_vertex_last {
                                            Some((slot, s1, s0))
                                        } else {
                                            Some((s0, slot, s1))
                                        }
                                    }
                                }
                                sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN => {
                                    let idx = emitted_in_inst;
                                    emitted_in_inst += 1;
                                    if idx == 0 {
                                        copy_cv_compact(
                                            fan_first,
                                            cv_tmp,
                                            active_varyings,
                                            clip_dist_count,
                                            cull_dist_count,
                                        );
                                        None
                                    } else {
                                        let slot = (idx & 1) as usize;
                                        copy_cv_compact(
                                            &mut ring_verts[slot],
                                            cv_tmp,
                                            active_varyings,
                                            clip_dist_count,
                                            cull_dist_count,
                                        );
                                        if idx == 1 {
                                            None
                                        } else if pipe.provoking_vertex_last {
                                            // Vulkan §23.1.5: triangle k=(v0, v_{k+1}, v_{k+2})
                                            // provoking vertex is v_{k+2} (`slot`); cyclic shift
                                            // preserves winding.
                                            Some((slot, 3, slot ^ 1))
                                        } else {
                                            // Vulkan §23.1.5: first-vertex convention provoking
                                            // vertex for fan triangle k is v_{k+1} (`slot ^ 1`).
                                            Some((slot ^ 1, slot, 3))
                                        }
                                    }
                                }
                                sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY => {
                                    let m = emitted_in_inst % 6;
                                    emitted_in_inst += 1;
                                    if m == 0 || m == 2 || m == 4 {
                                        copy_cv_compact(
                                            &mut ring_verts[(m / 2) as usize],
                                            cv_tmp,
                                            active_varyings,
                                            clip_dist_count,
                                            cull_dist_count,
                                        );
                                        None
                                    } else if m == 5 {
                                        if pipe.provoking_vertex_last {
                                            Some((2, 0, 1))
                                        } else {
                                            Some((0, 1, 2))
                                        }
                                    } else {
                                        None
                                    }
                                }
                                sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY => {
                                    let idx = emitted_in_inst;
                                    emitted_in_inst += 1;
                                    if (idx & 1) == 0 {
                                        let slot = ((idx / 2) % 3) as usize;
                                        copy_cv_compact(
                                            &mut ring_verts[slot],
                                            cv_tmp,
                                            active_varyings,
                                            clip_dist_count,
                                            cull_dist_count,
                                        );
                                        None
                                    } else if idx >= 5 {
                                        let k = (idx - 5) / 2;
                                        let s0 = (k % 3) as usize;
                                        let s1 = ((k + 1) % 3) as usize;
                                        let s2 = ((k + 2) % 3) as usize;
                                        if (k & 1) == 0 {
                                            if pipe.provoking_vertex_last {
                                                Some((s2, s0, s1))
                                            } else {
                                                Some((s0, s1, s2))
                                            }
                                        } else if pipe.provoking_vertex_last {
                                            Some((s2, s1, s0))
                                        } else {
                                            Some((s0, s2, s1))
                                        }
                                    } else {
                                        None
                                    }
                                }
                                _ => {
                                    let slot = (emitted_in_inst % 3) as usize;
                                    emitted_in_inst += 1;
                                    copy_cv_compact(
                                        &mut ring_verts[slot],
                                        cv_tmp,
                                        active_varyings,
                                        clip_dist_count,
                                        cull_dist_count,
                                    );
                                    if slot == 2 {
                                        if pipe.provoking_vertex_last {
                                            Some((2, 0, 1))
                                        } else {
                                            Some((0, 1, 2))
                                        }
                                    } else {
                                        None
                                    }
                                }
                            };

                            if let Some((i0, i1, i2)) = tri_ready {
                                let get_v = |id: usize| -> &ClipVertex {
                                    if id == 3 {
                                        fan_first
                                    } else {
                                        &ring_verts[id]
                                    }
                                };
                                let tv0 = get_v(i0);
                                let tv1 = get_v(i1);
                                let tv2 = get_v(i2);
                                let cur_prim_id = prim_id;
                                prim_id = prim_id.wrapping_add(1);
                                if xfb_or_query_active {
                                    let xfb_verts: [&ClipVertex; 3] = if pipe.provoking_vertex_last {
                                        [tv1, tv2, tv0]
                                    } else {
                                        [tv0, tv1, tv2]
                                    };
                                    self.record_xfb_clip_verts(
                                        &pipe.vs.xfb,
                                        0,
                                        &xfb_verts,
                                        cur_prim_id,
                                    );
                                }
                                if skip_rast {
                                    continue;
                                }
                                let (t_vp, t_cr) = active_vps.get(tv0.viewport_index);
                                if t_cr.is_empty() {
                                    continue;
                                }
                                let rast_opts = RasterOptions {
                                    depth_clamp: pipe.depth_clamp_enable,
                                    depth_bias_enable: eff_depth_bias_enable,
                                    depth_bias_constant: eff_bias_const,
                                    depth_bias_slope: eff_bias_slope,
                                    depth_bias_clamp: eff_bias_clamp,
                                    depth_res_r,
                                    prim_id: cur_prim_id,
                                    layer: 0,
                                    viewport_index: tv0.viewport_index,
                                };
                                if stats_on {
                                    crate::stats::STATS
                                        .tris_in
                                        .fetch_add(1, Ordering::Relaxed);
                                }

                                let oc0 = clip_outcode_opts(tv0.pos, pipe.depth_clamp_enable, neg1_to_1);
                                let oc1 = clip_outcode_opts(tv1.pos, pipe.depth_clamp_enable, neg1_to_1);
                                let oc2 = clip_outcode_opts(tv2.pos, pipe.depth_clamp_enable, neg1_to_1);
                                let trivially_out = (oc0 & oc1 & oc2) != 0
                                    || (0..cull_dist_count).any(|k| {
                                        tv0.cull_dist[k] < 0.0
                                            && tv1.cull_dist[k] < 0.0
                                            && tv2.cull_dist[k] < 0.0
                                    });
                                if trivially_out {
                                    if stats_on {
                                        crate::stats::STATS
                                            .tris_clipped_out
                                            .fetch_add(1, Ordering::Relaxed);
                                    }
                                } else if (oc0 | oc1 | oc2) == 0
                                    && (0..clip_dist_count).all(|k| {
                                        tv0.clip_dist[k] >= 0.0
                                            && tv1.clip_dist[k] >= 0.0
                                            && tv2.clip_dist[k] >= 0.0
                                    })
                                    && pipe.polygon_mode == sys::VK_POLYGON_MODE_FILL
                                {
                                    if let Some(pre) = precheck_triangle(
                                        tv0.pos,
                                        tv1.pos,
                                        tv2.pos,
                                        t_vp,
                                        t_cr,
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
                                                    &tv0.varyings[..active_varyings],
                                                    &tv1.varyings[..active_varyings],
                                                    &tv2.varyings[..active_varyings],
                                                    t_vp,
                                                    &rast_opts,
                                                );
                                        }
                                        if stats_on {
                                            crate::stats::STATS
                                                .tris_survived
                                                .fetch_add(1, Ordering::Relaxed);
                                        }
                                        self.submit_tri_slot(tri_idx, state_slot);
                                    } else if stats_on {
                                        crate::stats::STATS
                                            .tris_culled_or_empty
                                            .fetch_add(1, Ordering::Relaxed);
                                    }
                                } else {
                                    let poly_n = clip_triangle_vulkan_guard_band(
                                        tv0,
                                        tv1,
                                        tv2,
                                        active_varyings,
                                        pipe.depth_clamp_enable,
                                        neg1_to_1,
                                        clip_dist_count,
                                        cull_dist_count,
                                        flat_mask,
                                        nopersp_mask,
                                        clip_poly,
                                    );
                                    if poly_n < 3 {
                                        if stats_on {
                                            crate::stats::STATS
                                                .tris_clipped_out
                                                .fetch_add(1, Ordering::Relaxed);
                                        }
                                    } else if pipe.polygon_mode == sys::VK_POLYGON_MODE_FILL {
                                        for fi in 1..(poly_n - 1) {
                                            if let Some(pre) = precheck_triangle(
                                                clip_poly[0].pos,
                                                clip_poly[fi].pos,
                                                clip_poly[fi + 1].pos,
                                                t_vp,
                                                t_cr,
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
                                                            &clip_poly[0].varyings
                                                                [..active_varyings],
                                                            &clip_poly[fi].varyings
                                                                [..active_varyings],
                                                            &clip_poly[fi + 1].varyings
                                                                [..active_varyings],
                                                            t_vp,
                                                            &rast_opts,
                                                        );
                                                }
                                                if stats_on {
                                                    crate::stats::STATS
                                                        .tris_survived
                                                        .fetch_add(1, Ordering::Relaxed);
                                                }
                                                self.submit_tri_slot(tri_idx, state_slot);
                                            } else if stats_on {
                                                crate::stats::STATS
                                                    .tris_culled_or_empty
                                                    .fetch_add(1, Ordering::Relaxed);
                                            }
                                        }
                                    } else {
                                        // Check triangle face culling before non-fill decomposition.
                                        let p0 = &clip_poly[0];
                                        let p1 = &clip_poly[1];
                                        let p2 = &clip_poly[2];
                                        let sx0 = t_vp.x
                                            + (p0.pos[0] / p0.pos[3] * 0.5 + 0.5) * t_vp.width;
                                        let sy0 = t_vp.y
                                            + (p0.pos[1] / p0.pos[3] * 0.5 + 0.5) * t_vp.height;
                                        let sx1 = t_vp.x
                                            + (p1.pos[0] / p1.pos[3] * 0.5 + 0.5) * t_vp.width;
                                        let sy1 = t_vp.y
                                            + (p1.pos[1] / p1.pos[3] * 0.5 + 0.5) * t_vp.height;
                                        let sx2 = t_vp.x
                                            + (p2.pos[0] / p2.pos[3] * 0.5 + 0.5) * t_vp.width;
                                        let sy2 = t_vp.y
                                            + (p2.pos[1] / p2.pos[3] * 0.5 + 0.5) * t_vp.height;
                                        let det =
                                            (sx1 - sx0) * (sy2 - sy0) - (sy1 - sy0) * (sx2 - sx0);
                                        let is_front = match front_face {
                                            FrontFace::CounterClockwise => det < 0.0,
                                            FrontFace::Clockwise => det > 0.0,
                                        };
                                        let culled = match cull_mode {
                                            CullMode::None => false,
                                            CullMode::Front => is_front,
                                            CullMode::Back => !is_front,
                                            CullMode::FrontAndBack => true,
                                        };
                                        if !culled {
                                            let poly_bias = if rast_opts.depth_bias_enable
                                                && det.abs() > 1e-20
                                            {
                                                let (z_bias, z_scale) = t_vp.ndc_z_bias_scale();
                                                let sz0 = z_bias + (p0.pos[2] / p0.pos[3]) * z_scale;
                                                let sz1 = z_bias + (p1.pos[2] / p1.pos[3]) * z_scale;
                                                let sz2 = z_bias + (p2.pos[2] / p2.pos[3]) * z_scale;
                                                let inv_det = 1.0 / det;
                                                let db1_dx = (sy2 - sy0) * inv_det;
                                                let db1_dy = -(sx2 - sx0) * inv_det;
                                                let db2_dx = -(sy1 - sy0) * inv_det;
                                                let db2_dy = (sx1 - sx0) * inv_det;
                                                let dz_dx = db1_dx * (sz1 - sz0) + db2_dx * (sz2 - sz0);
                                                let dz_dy = db1_dy * (sz1 - sz0) + db2_dy * (sz2 - sz0);
                                                compute_depth_bias_offset(
                                                    &rast_opts, sz0, sz1, sz2, dz_dx, dz_dy,
                                                )
                                            } else {
                                                0.0
                                            };
                                            let quad_opts = RasterOptions {
                                                depth_bias_enable: false,
                                                ..rast_opts
                                            };
                                            if pipe.polygon_mode == sys::VK_POLYGON_MODE_LINE {
                                                let edges =
                                                    [(tv0, tv1), (tv1, tv2), (tv2, tv0)];
                                                for (ea, eb) in edges {
                                                    if let Some((mut q, _)) =
                                                        clip_and_expand_line_vulkan_mode(
                                                            ea,
                                                            eb,
                                                            active_varyings,
                                                            t_vp,
                                                            eff_line_width,
                                                            pipe.depth_clamp_enable,
                                                            clip_dist_count,
                                                            cull_dist_count,
                                                            pipe.line_rasterization_mode,
                                                            0.0,
                                                        )
                                                    {
                                                        if poly_bias != 0.0 {
                                                            for c in &mut q.corners {
                                                                c[2] += poly_bias;
                                                            }
                                                        }
                                                        self.submit_expanded_quad(
                                                            &q,
                                                            t_vp,
                                                            t_cr,
                                                            active_varyings,
                                                            &quad_opts,
                                                            state_slot,
                                                        );
                                                    }
                                                }
                                            } else {
                                                for pv in [tv0, tv1, tv2] {
                                                    if let Some(mut q) = expand_point_vulkan(
                                                        pv,
                                                        t_vp,
                                                        pipe.depth_clamp_enable,
                                                        clip_dist_count,
                                                        cull_dist_count,
                                                    ) {
                                                        if poly_bias != 0.0 {
                                                            for c in &mut q.corners {
                                                                c[2] += poly_bias;
                                                            }
                                                        }
                                                        self.submit_expanded_quad(
                                                            &q,
                                                            t_vp,
                                                            t_cr,
                                                            active_varyings,
                                                            &quad_opts,
                                                            state_slot,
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
                }
                if let Some(t0) = t_asm {
                    let bin_ns_delta = crate::stats::STATS
                        .cp_bin_ns
                        .load(Ordering::Relaxed)
                        .saturating_sub(bin_ns_before);
                    let setup_only_ns =
                        (t0.elapsed().as_nanos() as u64).saturating_sub(bin_ns_delta);
                    crate::stats::STATS
                        .cp_setup_ns
                        .fetch_add(setup_only_ns, Ordering::Relaxed);
                }

                elem += lanes as u32;
            }
        }
        if let Some(t0) = t_path_gen {
            crate::stats::PROF
                .draw_generic_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            crate::stats::PROF
                .draw_generic_cnt
                .fetch_add(1, Ordering::Relaxed);
            crate::stats::PROF
                .draw_generic_tris
                .fetch_add(par_total_tris as u64, Ordering::Relaxed);
        }
    }

}
