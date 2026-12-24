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

//! Command Processor push descriptors, descriptor table population, vertex input resolution,
//! render pass end, and triangle/quad submission helpers.

use super::*;

impl CpTokenSink<'_> {
    /// Execute `vkCmdPushDescriptorSet{,2}` / `vkCmdPushDescriptorSetWithTemplate{,2}` token.
    pub(super) fn execute_push_descriptor_set(&mut self, packet: TokenPacket<'_>) {
        let Some(hdr) = (unsafe { packet.read_pod::<CmdPushDescriptorSetHeader>() }) else {
            return;
        };
        let set_idx = hdr.set as usize;
        if set_idx >= MAX_DESCRIPTOR_SETS {
            return;
        }
        let hdr_sz = core::mem::size_of::<CmdPushDescriptorSetHeader>();
        let entry_sz = core::mem::size_of::<PushDescriptorWriteEntry>();
        let n_entries = hdr.entry_count as usize;
        let entries_end = hdr_sz.saturating_add(n_entries.saturating_mul(entry_sz));
        if packet.payload.len() < entries_end {
            return;
        }
        if hdr.bind_point == sys::VK_PIPELINE_BIND_POINT_GRAPHICS as u32 {
            self.state.gfx_state_dirty = true;
        }

        // Check if any entry writes inline UBO bytes; flush in-flight async draws before mutating slab.
        let mut has_inline = false;
        for i in 0..n_entries {
            let e = unsafe {
                core::ptr::read_unaligned(
                    packet.payload.as_ptr().add(hdr_sz + i * entry_sz)
                        as *const PushDescriptorWriteEntry,
                )
            };
            if e.kind == 3 {
                has_inline = true;
                break;
            }
        }
        if has_inline && self.state.gpu_work_dirty {
            self.flush_and_wait_idle();
        }

        let dsl_opt = if hdr.layout != 0 {
            self.shared
                .pools
                .retained_push_layouts
                .lock()
                .unwrap()
                .get(&hdr.layout)
                .cloned()
        } else {
            None
        };

        let is_gfx = hdr.bind_point == sys::VK_PIPELINE_BIND_POINT_GRAPHICS as u32;
        let layout_changed = {
            let (push_layouts, push_mask) = if is_gfx {
                (&self.state.push_desc_layout_gfx, self.state.push_desc_mask_gfx)
            } else {
                (&self.state.push_desc_layout_comp, self.state.push_desc_mask_comp)
            };
            let set_bit = 1u8 << set_idx;
            (push_mask & set_bit) == 0 || push_layouts[set_idx] != hdr.layout
        };
        if !has_inline
            && layout_changed
            && dsl_opt.as_ref().is_some_and(|d| d.inline_mask != 0)
            && self.state.gpu_work_dirty
        {
            self.flush_and_wait_idle();
        }
        let (push_sets, push_layouts, push_mask, push_inline) = if is_gfx {
            (
                &mut self.state.push_desc_gfx,
                &mut self.state.push_desc_layout_gfx,
                &mut self.state.push_desc_mask_gfx,
                &mut self.state.push_inline_gfx,
            )
        } else {
            (
                &mut self.state.push_desc_comp,
                &mut self.state.push_desc_layout_comp,
                &mut self.state.push_desc_mask_comp,
                &mut self.state.push_inline_comp,
            )
        };

        let set_bit = 1u8 << set_idx;
        let ds = &mut push_sets[set_idx];
        let slab_ptr = push_inline[set_idx].as_mut_ptr();
        if (*push_mask & set_bit) == 0 || push_layouts[set_idx] != hdr.layout {
            *ds = DescriptorSetState::default();
            push_layouts[set_idx] = hdr.layout;
            *push_mask |= set_bit;
            if let Some(ref dsl) = dsl_opt {
                ds.dynamic_bindings = dsl.dynamic_bindings;
                ds.dynamic_count = dsl.dynamic_count as u8;
                ds.sparse_bindings = dsl.sparse_bindings;
                ds.sparse_count = dsl.sparse_count;
                ds.ext_bindings = dsl.ext_bindings.clone();
                ds.total_slots = dsl.total_slots;
                if (dsl.total_slots as usize) > MAX_BINDINGS_PER_SET {
                    ds.ext = Some(Arc::new(DescriptorSetExtStorage::default()));
                }
                ds.inline_offsets = dsl.inline_offsets;
                ds.inline_sizes = dsl.inline_sizes;
                ds.inline_mask = dsl.inline_mask;
                if let Some(ref ext_imm) = dsl.ext_immutable_samplers {
                    for &(slot, imm) in ext_imm.iter() {
                        ds.write_immutable_sampler(slot as usize, imm);
                    }
                } else {
                    for b in 0..MAX_BINDINGS_PER_SET {
                        if let Some(imm) = dsl.immutable_samplers[b] {
                            ds.write_immutable_sampler(b, imm);
                        }
                    }
                }
                for b in 0..MAX_BINDINGS_PER_SET {
                    if (dsl.inline_mask & (1u16 << b)) != 0 {
                        let off = dsl.inline_offsets[b] as usize;
                        let sz = dsl.inline_sizes[b] as usize;
                        if off + sz <= MAX_INLINE_UBO_SLAB_BYTES {
                            let b_bind = unsafe {
                                core::ptr::write_bytes(slab_ptr.add(off), 0, sz);
                                DescriptorBufferBinding {
                                    ptr: slab_ptr.add(off),
                                    size: sz as u64,
                                }
                            };
                            ds.write_buffer(b, b_bind, sz as u64, false);
                        }
                    }
                }
            }
        }

        let pools = &self.shared.pools;
        let mut inline_cursor = entries_end;
        let cap = ds.slot_capacity();

        for i in 0..n_entries {
            let e = unsafe {
                core::ptr::read_unaligned(
                    packet.payload.as_ptr().add(hdr_sz + i * entry_sz)
                        as *const PushDescriptorWriteEntry,
                )
            };
            match e.kind {
                0 => {
                    // Buffer write (lock-free via ConcurrentSlab).
                    let binding_idx = ds.map_binding(e.dst_binding, e.dst_array_elem);
                    if binding_idx >= cap {
                        continue;
                    }
                    let buf_h = GenHandle(e.handle_a);
                    if let Some(buf) = unsafe {
                        pools
                            .buffers
                            .get_ref_lockfree(buf_h.slot(), buf_h.generation())
                    } {
                        if !buf.bound_ptr.is_null() && e.offset <= buf.bound_size {
                            let avail = buf.bound_size - e.offset;
                            let whole = e.range == u64::MAX;
                            let range = if whole { avail } else { e.range.min(avail) };
                            ds.write_buffer(
                                binding_idx,
                                DescriptorBufferBinding {
                                    ptr: unsafe { buf.bound_ptr.add(e.offset as usize) },
                                    size: range,
                                },
                                avail,
                                whole,
                            );
                        }
                    }
                }
                1 => {
                    // Image / sampler write (lock-free via ConcurrentSlab).
                    let binding_idx = ds.map_binding(e.dst_binding, e.dst_array_elem);
                    if binding_idx >= cap {
                        continue;
                    }
                    let dt = e.desc_type as sys::VkDescriptorType;
                    let wants_img = dt != sys::VK_DESCRIPTOR_TYPE_SAMPLER;
                    let wants_samp = dt == sys::VK_DESCRIPTOR_TYPE_SAMPLER
                        || dt == sys::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                    if wants_img && e.handle_a != 0 {
                        let vh = GenHandle(e.handle_a);
                        if let Some(view) = unsafe {
                            pools
                                .image_views
                                .get_ref_lockfree(vh.slot(), vh.generation())
                        } {
                            if let Some(ref binding) = view.cached_desc_binding {
                                ds.write_image_ref(binding_idx, binding);
                            } else {
                                let imgs = pools.images.lock().unwrap();
                                if let Some(img) =
                                    imgs.get(view.image.slot(), view.image.generation())
                                {
                                    let b = img.to_descriptor_binding(view);
                                    ds.write_image_ref(binding_idx, &b);
                                }
                            }
                        }
                    }
                    if wants_samp && e.handle_b != 0 {
                        let sh = GenHandle(e.handle_b);
                        if let Some(samp) = unsafe {
                            pools.samplers.get_ref_lockfree(sh.slot(), sh.generation())
                        } {
                            ds.write_sampler_ref(binding_idx, &samp.0);
                        }
                    }
                }
                2 => {
                    // Texel buffer view write (lock-free via ConcurrentSlab).
                    let binding_idx = ds.map_binding(e.dst_binding, e.dst_array_elem);
                    if binding_idx >= cap {
                        continue;
                    }
                    let bvh = GenHandle(e.handle_a);
                    if let Some(bv) = unsafe {
                        pools
                            .buffer_views
                            .get_ref_lockfree(bvh.slot(), bvh.generation())
                    } {
                        if let Some(ref binding) = bv.cached_desc_binding {
                            ds.write_image_ref(binding_idx, binding);
                        } else if let Some(buf) = unsafe {
                            pools
                                .buffers
                                .get_ref_lockfree(bv.buffer.slot(), bv.buffer.generation())
                        } {
                            let b = bv.to_descriptor_binding(buf);
                            ds.write_image_ref(binding_idx, &b);
                        }
                    }
                }
                3 => {
                    // Inline uniform block write: `dst_array_elem` = byte offset, `range` = byte len.
                    let byte_len = e.range as usize;
                    let src_end = inline_cursor.saturating_add(byte_len);
                    let src_slice = if src_end <= packet.payload.len() {
                        &packet.payload[inline_cursor..src_end]
                    } else {
                        &[]
                    };
                    inline_cursor = src_end;
                    let binding_idx = ds.map_binding(e.dst_binding, 0);
                    if binding_idx < MAX_BINDINGS_PER_SET
                        && (ds.inline_mask & (1u16 << binding_idx)) != 0
                        && !ds.buffers[binding_idx].ptr.is_null()
                    {
                        let byte_off = e.dst_array_elem as usize;
                        let max_sz = ds.inline_sizes[binding_idx] as usize;
                        if byte_off < max_sz {
                            let copy_n = src_slice.len().min(max_sz - byte_off);
                            if copy_n > 0 {
                                unsafe {
                                    core::ptr::copy_nonoverlapping(
                                        src_slice.as_ptr(),
                                        ds.buffers[binding_idx].ptr.add(byte_off),
                                        copy_n,
                                    );
                                }
                            }
                        }
                    }
                }
                4 => {
                    // Acceleration structure write
                    let binding_idx = ds.map_binding(e.dst_binding, e.dst_array_elem);
                    if binding_idx >= cap {
                        continue;
                    }
                    let ash = GenHandle(e.handle_a);
                    let accel_structs = pools.accel_structs.lock().unwrap();
                    if let Some(a) = accel_structs.get(ash.slot(), ash.generation()) {
                        let (a_ptr, a_size) = unsafe { resolve_as_ptr_size_lockfree(pools, a) };
                        ds.write_buffer(
                            binding_idx,
                            DescriptorBufferBinding {
                                ptr: a_ptr,
                                size: a_size,
                            },
                            a_size,
                            false,
                        );
                    } else {
                        ds.write_buffer(binding_idx, DescriptorBufferBinding::default(), 0, false);
                    }
                }
                _ => {}
            }
        }
    }

    /// Populate `out` in-place from bound descriptor sets (and/or pushed descriptor sets) + dynamic
    /// buffer offsets (zero stack copies of the ~41 KiB `DescriptorTable`, and skips zeroing sets
    /// that were already empty via `populated_mask`!).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn populate_descriptor_table(
        &self,
        bound_sets: &[GenHandle; MAX_DESCRIPTOR_SETS],
        dyn_offsets: &[[u32; MAX_BINDINGS_PER_SET]; MAX_DESCRIPTOR_SETS],
        push_mask: u8,
        push_sets: &[DescriptorSetState; MAX_DESCRIPTOR_SETS],
        out: &mut DescriptorTable,
        pop_buf: &mut [u16; MAX_DESCRIPTOR_SETS],
        pop_img: &mut [u16; MAX_DESCRIPTOR_SETS],
        pop_samp: &mut [u16; MAX_DESCRIPTOR_SETS],
        ext_refs: &mut [Option<Arc<DescriptorSetExtStorage>>; MAX_DESCRIPTOR_SETS],
        inline_refs: &mut [Option<Arc<[u8; MAX_INLINE_UBO_SLAB_BYTES]>>; MAX_DESCRIPTOR_SETS],
    ) {
        for set_idx in 0..MAX_DESCRIPTOR_SETS {
            let old_bm = pop_buf[set_idx];
            let old_im = pop_img[set_idx];
            let old_sm = pop_samp[set_idx];
            let is_pushed = (push_mask & (1u8 << set_idx)) != 0;
            let ds_guard = if !is_pushed {
                let h = bound_sets[set_idx];
                if h.matches_kind(HandleKind::DescriptorSet) {
                    unsafe {
                        self.shared
                            .pools
                            .desc_sets
                            .get_ref_lockfree(h.slot(), h.generation())
                    }
                    .map(|slot| slot.inner.read().unwrap())
                } else {
                    None
                }
            } else {
                None
            };
            let ds_opt: Option<&DescriptorSetState> = if is_pushed {
                Some(&push_sets[set_idx])
            } else {
                ds_guard.as_deref()
            };
            if let Some(ds) = ds_opt {
                let bm = ds.buffers_mask;
                let mut m = bm;
                while m != 0 {
                    let b = m.trailing_zeros() as usize;
                    m &= m - 1;
                    out.buffers[set_idx][b] = ds.buffers[b];
                }
                let mut stale_b = old_bm & !bm;
                while stale_b != 0 {
                    let b = stale_b.trailing_zeros() as usize;
                    stale_b &= stale_b - 1;
                    out.buffers[set_idx][b] = DescriptorBufferBinding::default();
                }
                pop_buf[set_idx] = bm;

                let im = ds.images_mask;
                let mut m = im;
                while m != 0 {
                    let b = m.trailing_zeros() as usize;
                    m &= m - 1;
                    out.images[set_idx][b] = ds.images[b];
                }
                let mut stale_i = old_im & !im;
                while stale_i != 0 {
                    let b = stale_i.trailing_zeros() as usize;
                    stale_i &= stale_i - 1;
                    out.images[set_idx][b] = DescriptorImageBinding::default();
                }
                pop_img[set_idx] = im;

                let sm = ds.samplers_mask;
                let mut m = sm;
                while m != 0 {
                    let b = m.trailing_zeros() as usize;
                    m &= m - 1;
                    out.samplers[set_idx][b] = ds.samplers[b];
                }
                let mut stale_s = old_sm & !sm;
                while stale_s != 0 {
                    let b = stale_s.trailing_zeros() as usize;
                    stale_s &= stale_s - 1;
                    out.samplers[set_idx][b] = DescriptorSamplerBinding::default();
                }
                pop_samp[set_idx] = sm;

                let dyn_cnt = if is_pushed {
                    0usize
                } else {
                    (ds.dynamic_count as usize).min(MAX_BINDINGS_PER_SET)
                };
                if let Some(ref ext_arc) = ds.ext {
                    let mut any_nz_dyn = false;
                    for k in 0..dyn_cnt {
                        if dyn_offsets[set_idx][k] != 0 {
                            any_nz_dyn = true;
                            break;
                        }
                    }
                    let snap_arc = if any_nz_dyn && !ext_arc.buffers.is_empty() {
                        let mut cloned = (**ext_arc).clone();
                        for k in 0..dyn_cnt {
                            let dyn_off = dyn_offsets[set_idx][k] as u64;
                            if dyn_off == 0 {
                                continue;
                            }
                            let b = ds.dynamic_bindings[k] as usize;
                            if b < cloned.buffers.len() {
                                let binding = &mut cloned.buffers[b];
                                if !binding.ptr.is_null() {
                                    let avail = cloned.buffer_avail_sizes[b];
                                    if dyn_off < avail {
                                        binding.ptr = unsafe { binding.ptr.add(dyn_off as usize) };
                                        let rem = avail - dyn_off;
                                        binding.size = if cloned.buffer_whole_size[b] {
                                            rem
                                        } else {
                                            binding.size.min(rem)
                                        };
                                    } else {
                                        binding.ptr = core::ptr::null_mut();
                                        binding.size = 0;
                                    }
                                }
                                if b < MAX_BINDINGS_PER_SET {
                                    out.buffers[set_idx][b] = *binding;
                                }
                            }
                        }
                        Arc::new(cloned)
                    } else {
                        Arc::clone(ext_arc)
                    };
                    out.set_ext[set_idx] = DescriptorSetExt {
                        buffers_ptr: if snap_arc.buffers.is_empty() {
                            core::ptr::null()
                        } else {
                            snap_arc.buffers.as_ptr()
                        },
                        images_ptr: if snap_arc.images.is_empty() {
                            core::ptr::null()
                        } else {
                            snap_arc.images.as_ptr()
                        },
                        samplers_ptr: if snap_arc.samplers.is_empty() {
                            core::ptr::null()
                        } else {
                            snap_arc.samplers.as_ptr()
                        },
                        buffers_len: snap_arc.buffers.len() as u32,
                        images_len: snap_arc.images.len() as u32,
                        samplers_len: snap_arc.samplers.len() as u32,
                        _pad: 0,
                    };
                    ext_refs[set_idx] = Some(snap_arc);
                } else {
                    if dyn_cnt > 0 {
                        for k in 0..dyn_cnt {
                            let dyn_off = dyn_offsets[set_idx][k] as u64;
                            if dyn_off == 0 {
                                continue;
                            }
                            let b = ds.dynamic_bindings[k] as usize;
                            if b < MAX_BINDINGS_PER_SET {
                                let binding = &mut out.buffers[set_idx][b];
                                if !binding.ptr.is_null() {
                                    let avail = ds.buffer_avail_sizes[b];
                                    if dyn_off < avail {
                                        binding.ptr = unsafe { binding.ptr.add(dyn_off as usize) };
                                        let rem = avail - dyn_off;
                                        binding.size = if ds.buffer_whole_size[b] {
                                            rem
                                        } else {
                                            binding.size.min(rem)
                                        };
                                    } else {
                                        binding.ptr = core::ptr::null_mut();
                                        binding.size = 0;
                                    }
                                }
                            }
                        }
                    }
                    if ext_refs[set_idx].is_some() {
                        ext_refs[set_idx] = None;
                        out.set_ext[set_idx] = DescriptorSetExt::default();
                    }
                }
                if ds.inline_ubo.is_some() || inline_refs[set_idx].is_some() {
                    inline_refs[set_idx] = ds.inline_ubo.clone();
                }
                continue;
            }
            let mut stale_b = old_bm;
            while stale_b != 0 {
                let b = stale_b.trailing_zeros() as usize;
                stale_b &= stale_b - 1;
                out.buffers[set_idx][b] = DescriptorBufferBinding::default();
            }
            let mut stale_i = old_im;
            while stale_i != 0 {
                let b = stale_i.trailing_zeros() as usize;
                stale_i &= stale_i - 1;
                out.images[set_idx][b] = DescriptorImageBinding::default();
            }
            let mut stale_s = old_sm;
            while stale_s != 0 {
                let b = stale_s.trailing_zeros() as usize;
                stale_s &= stale_s - 1;
                out.samplers[set_idx][b] = DescriptorSamplerBinding::default();
            }
            pop_buf[set_idx] = 0;
            pop_img[set_idx] = 0;
            pop_samp[set_idx] = 0;
            if ext_refs[set_idx].is_some() {
                ext_refs[set_idx] = None;
                out.set_ext[set_idx] = DescriptorSetExt::default();
            }
            if inline_refs[set_idx].is_some() {
                inline_refs[set_idx] = None;
            }
        }
    }

    #[inline(always)]
    pub(super) fn resolve_vertex_input<'a>(
        &'a self,
        pipe: &'a GraphicsPipelineState,
        scratch: &'a mut core::mem::MaybeUninit<[Option<VertexBindingDesc>; 16]>,
    ) -> (
        &'a [Option<VertexBindingDesc>; 16],
        &'a [Option<VertexAttrDesc>; 16],
        usize,
    ) {
        let dm = pipe.dynamic_state_mask;
        if (dm & (DYN_VERTEX_INPUT_EXT | DYN_VERTEX_INPUT_BINDING_STRIDE)) == 0 {
            return (
                &pipe.vertex_bindings,
                &pipe.vertex_attrs,
                pipe.vertex_attr_count,
            );
        }
        let (base_bindings, attrs, attr_count) = if (dm & DYN_VERTEX_INPUT_EXT) != 0 {
            (
                &self.state.dynamic_vertex_bindings,
                &self.state.dynamic_vertex_attrs,
                self.state.dynamic_vertex_attr_count,
            )
        } else {
            (
                &pipe.vertex_bindings,
                &pipe.vertex_attrs,
                pipe.vertex_attr_count,
            )
        };
        if (dm & DYN_VERTEX_INPUT_BINDING_STRIDE) == 0 {
            return (base_bindings, attrs, attr_count);
        }
        let bindings = scratch.write(*base_bindings);
        for slot in 0..16 {
            if let (Some(ref mut b), Some(st)) =
                (&mut bindings[slot], self.state.dynamic_vb_strides[slot])
            {
                b.stride = st;
            }
        }
        (bindings, attrs, attr_count)
    }

    #[inline]
    pub(super) fn flush_and_wait_idle(&mut self) {
        if !self.state.gpu_work_dirty
            && self.state.cp_dirty_count == 0
            && self.state.cp_published_since_wake == 0
            && !self.shared.graphics_arena.screen_cache.has_dirty()
            && !self.shared.graphics_arena.fast_clear.color.is_active()
            && !self.shared.graphics_arena.fast_clear.depth.is_active()
        {
            return;
        }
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
        unsafe {
            self.shared.graphics_arena.fast_clear.resolve_all();
        }
        self.state.gpu_work_dirty = false;
        self.state.async_mem_write_dirty = false;
    }

    pub(super) fn end_render_pass_or_rendering(&mut self) {
        let _trace_erp = crate::perfetto::scope_frame_args(
            crate::perfetto::Category::Cp,
            crate::perfetto::EventName::EndRenderPass,
            self.state.trace_rp_draws,
            0,
        );
        self.invalidate_gfx_state_slot();
        let has_color0_resolve = self.state.active_color_count > 0
            && !self.state.active_color_resolves[0].ptr.is_null();
        let has_resolves = (0..self.state.active_color_count)
            .any(|i| !self.state.active_color_resolves[i].ptr.is_null())
            || !self.state.active_depth_resolve.ptr.is_null()
            || !self.state.active_stencil_resolve.ptr.is_null();
        if self.state.gpu_work_dirty
            || self.state.cp_dirty_count > 0
            || self.state.cp_published_since_wake > 0
            || self.shared.graphics_arena.screen_cache.has_dirty()
            || self.shared.graphics_arena.fast_clear.color.is_active()
            || self.shared.graphics_arena.fast_clear.depth.is_active()
            || has_resolves
        {
            self.flush_pending_rast();
            self.shared.graphics_arena.flush_worker_caches(CP_WORKER_ID);
            let prof_t0 = if crate::stats::profile_enabled() {
                Some(Instant::now())
            } else {
                None
            };
            {
                let _trace_werp = crate::perfetto::scope_frame(
                    crate::perfetto::Category::Cp,
                    crate::perfetto::EventName::WaitEndRp,
                );
                self.shared.wait_all_work_idle();
            }
            if let Some(t0) = prof_t0 {
                crate::stats::PROF
                    .cp_wait_end_rp_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                crate::stats::PROF
                    .cp_wait_end_rp_calls
                    .fetch_add(1, Ordering::Relaxed);
            }
            let prof_post_t0 = if crate::stats::profile_enabled() {
                if self.state.active_color_count > 0 && self.state.active_colors[0].samples > 1 {
                    crate::stats::PROF.rp_msaa4.fetch_add(1, Ordering::Relaxed);
                }
                if has_resolves {
                    crate::stats::PROF.rp_resolve.fetch_add(1, Ordering::Relaxed);
                }
                Some(Instant::now())
            } else {
                None
            };
            let direct_resolve_c0 = self.state.active_color0_direct_resolve_ok
                && self.shared.graphics_arena.screen_cache.is_enabled()
                && !self.shared.graphics_arena.screen_cache.had_overflow()
                && self.shared.graphics_arena.fast_clear.color.is_active();
            if direct_resolve_c0 && prof_post_t0.is_some() {
                crate::stats::PROF.rp_direct_resolve.fetch_add(1, Ordering::Relaxed);
            }
            #[cfg(feature = "workload-hist")]
            if direct_resolve_c0 && self.state.active_color_count > 0 {
                let c0 = &self.state.active_colors[0];
                let bounds = self.state.render_area.intersect(PixelRect {
                    min_x: 0,
                    min_y: 0,
                    max_x: c0.width as i32,
                    max_y: c0.height as i32,
                });
                let px = ((bounds.max_x - bounds.min_x).max(0) as u64)
                    * ((bounds.max_y - bounds.min_y).max(0) as u64);
                vrooom_jit::hist::record_fb_op(
                    vrooom_jit::hist::FbOpKind::ResolveColor,
                    vrooom_jit::hist::FbPath::DirectResolveCache,
                    c0.format,
                    c0.samples.max(1),
                    0,
                    self.state.active_has_uncached_rt,
                    true,
                    1,
                    px,
                );
            }
            let flush_opts = ScreenCacheFlushOpts {
                discard_color0: self.state.active_color0_discard_on_end
                    && !direct_resolve_c0
                    && !has_color0_resolve,
                color0_ptr: if self.state.active_color_count > 0 {
                    self.state.active_colors[0].ptr
                } else {
                    core::ptr::null_mut()
                },
                discard_depth: self.state.active_depth_discard_on_end
                    && self.state.active_depth_resolve.ptr.is_null()
                    && self.state.active_stencil_resolve.ptr.is_null(),
                depth_ptr: self.state.active_depth.ptr,
                direct_resolve_color0: direct_resolve_c0,
                resolve_color0_dst: if direct_resolve_c0 {
                    self.state.active_color_resolves[0]
                } else {
                    ActiveAttachment::default()
                },
                resolve_area: self.state.render_area,
            };
            self.flush_screen_tile_caches(flush_opts);
            let prof_fc_t0 = if prof_post_t0.is_some() { Some(Instant::now()) } else { None };
            if direct_resolve_c0 {
                unsafe {
                    self.shared
                        .graphics_arena
                        .fast_clear
                        .color
                        .resolve_to_attachment(
                            &self.state.active_color_resolves[0],
                            self.state.render_area,
                        );
                }
            }
            let prof_res_t0 = if prof_post_t0.is_some() { Some(Instant::now()) } else { None };
            if has_resolves {
                let res_t0 = if crate::perfetto::gpu_stages_enabled() {
                    crate::perfetto::now_ns()
                } else {
                    0
                };
                let _trace_res = crate::perfetto::scope_frame(
                    crate::perfetto::Category::Cp,
                    crate::perfetto::EventName::ResolveSubpass,
                );
                self.resolve_active_subpass(if direct_resolve_c0 { 1 } else { 0 });
                if res_t0 != 0 {
                    crate::perfetto::record_gpu_stage(
                        crate::perfetto::GpuQueue::Transfer,
                        crate::perfetto::GpuStage::Resolve,
                        res_t0,
                        crate::perfetto::now_ns(),
                        1,
                        self.state.epoch as u32,
                        self.state.trace_rp_handle,
                    );
                }
            }
            if let Some(t0) = prof_res_t0 {
                crate::stats::PROF
                    .cp_resolve_subpass_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            let prof_fc2_t0 = if prof_post_t0.is_some() { Some(Instant::now()) } else { None };
            unsafe {
                if self.state.active_color0_discard_on_end {
                    self.shared.graphics_arena.fast_clear.color.discard();
                }
                if self.state.active_depth_discard_on_end {
                    self.shared.graphics_arena.fast_clear.depth.discard();
                    self.shared.graphics_arena.stencil_dirty.invalidate_all();
                }
                if let Some((area, bytes)) = self.shared.graphics_arena.fast_clear.color.pending_resolve_work() {
                    if bytes >= 256 * 1024 && self.shared.scheduler.config.worker_threads > 1 {
                        self.dispatch_parallel_transfer(
                            TransferTask::ResolveFastClear {
                                is_depth: false,
                                area,
                            },
                            area,
                        );
                        self.shared.graphics_arena.fast_clear.color.discard();
                    } else {
                        self.shared.graphics_arena.fast_clear.color.resolve();
                    }
                }
                if let Some((area, bytes)) = self.shared.graphics_arena.fast_clear.depth.pending_resolve_work() {
                    if bytes >= 256 * 1024 && self.shared.scheduler.config.worker_threads > 1 {
                        self.dispatch_parallel_transfer(
                            TransferTask::ResolveFastClear {
                                is_depth: true,
                                area,
                            },
                            area,
                        );
                        self.shared.graphics_arena.fast_clear.depth.discard();
                    } else {
                        self.shared.graphics_arena.fast_clear.depth.resolve();
                    }
                }
            }
            if let Some(t0) = prof_fc2_t0 {
                let mut ns = t0.elapsed().as_nanos() as u64;
                if let (Some(tfc), Some(tres)) = (prof_fc_t0, prof_res_t0) {
                    ns = ns.saturating_add(tres.saturating_duration_since(tfc).as_nanos() as u64);
                }
                crate::stats::PROF
                    .cp_fast_clear_res_ns
                    .fetch_add(ns, Ordering::Relaxed);
            }
            if let Some(t0) = prof_post_t0 {
                crate::stats::PROF
                    .cp_end_rp_post_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            self.state.gpu_work_dirty = false;
            self.state.async_mem_write_dirty = false;
        }
        self.sync_active_attachment_dmabufs(true);
        if self.state.active_has_uncached_rt {
            vrooom_jit::SharedCachePool::invalidate_textures_if_init();
        }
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
        self.state.active_rp = None;
        self.state.active_fb = None;
        self.state.active_fb_layers = 1;
        self.state.active_view_mask = 0;
        self.state.current_view_index = 0;
        self.state.current_view_ord = 0;
        self.state.active_subpass = 0;
        self.state.subpass_sample_locations = [None; MAX_SUBPASSES];
        self.state.active_color0_discard_on_end = false;
        self.state.active_depth_discard_on_end = false;
        self.state.active_color0_direct_resolve_ok = false;
        self.state.active_subpass_inputs_use_dirty_mask = false;
        if self.state.trace_rp_start_ns != 0 {
            crate::perfetto::record_gpu_stage(
                crate::perfetto::GpuQueue::Graphics,
                crate::perfetto::GpuStage::RenderPass,
                self.state.trace_rp_start_ns,
                crate::perfetto::now_ns(),
                1,
                self.state.epoch as u32,
                self.state.trace_rp_handle,
            );
            crate::perfetto::record_counter(
                crate::perfetto::CounterKind::DrawsInRp,
                self.state.trace_rp_draws as i64,
            );
            self.state.trace_rp_start_ns = 0;
            self.state.trace_rp_draws = 0;
        }
    }

    #[inline]
    pub(super) fn resolve_draw_sample_locations(&self, pipe: &GraphicsPipelineState) -> (SampleLocations, bool) {
        let default_locs = if pipe.rasterization_samples > 1 {
            SampleLocations::STANDARD_4X
        } else {
            SampleLocations::SINGLE_CENTER
        };
        if !pipe.sample_locations_enable {
            return (default_locs, false);
        }
        let chosen = if (pipe.dynamic_state_mask & DYN_SAMPLE_LOCATIONS_EXT) != 0 {
            self.state.dynamic_sample_locations.unwrap_or(default_locs)
        } else if let Some(sl) = pipe.static_sample_locations {
            sl
        } else if let Some(sl) =
            self.state.subpass_sample_locations[self.state.active_subpass.min(MAX_SUBPASSES - 1)]
        {
            sl
        } else {
            default_locs
        };
        (chosen, chosen != default_locs)
    }

    #[inline]
    pub(super) fn alloc_tri_slot(&mut self) -> u32 {
        if let Some(idx) = self
            .shared
            .graphics_arena
            .tri_pool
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
                .tri_pool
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
            } else if stalls < 512 {
                thread::yield_now();
            } else if !self.shared.graphics_arena.run_one_supertile(CP_WORKER_ID) {
                thread::yield_now();
            }
        }
    }

    #[inline]
    pub(super) fn alloc_bin_block(&mut self) -> u32 {
        if let Some(idx) = self
            .shared
            .graphics_arena
            .st_sched
            .blocks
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
                .st_sched
                .blocks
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
            } else if stalls < 512 {
                thread::yield_now();
            } else if !self.shared.graphics_arena.run_one_supertile(CP_WORKER_ID) {
                thread::yield_now();
            }
        }
    }

    #[inline(always)]
    pub(super) fn append_to_supertile(&mut self, st_idx: usize, tri_idx: u32, state_slot: u32) {
        let mut blk_idx = self.state.cp_open_blocks[st_idx];
        if blk_idx == NONE_IDX {
            blk_idx = self.alloc_bin_block();
            self.state.cp_open_blocks[st_idx] = blk_idx;
            let w = st_idx >> 6;
            let bit = 1u64 << (st_idx & 63);
            if (self.state.cp_dirty_bits[w] & bit) == 0 {
                self.state.cp_dirty_bits[w] |= bit;
                self.state.cp_dirty_sts[self.state.cp_dirty_count] = st_idx as u16;
                self.state.cp_dirty_count += 1;
            }
        }
        let full = unsafe {
            let blk = self.shared.graphics_arena.st_sched.blocks.get_mut(blk_idx);
            let pos = blk.len as usize;
            blk.entries[pos] = BinTriRef {
                tri_idx,
                state_slot,
            };
            blk.len = (pos + 1) as u32;
            (pos + 1) == BIN_BLOCK_TRIS
        };
        if full {
            self.state.cp_open_blocks[st_idx] = NONE_IDX;
            self.shared.graphics_arena.add_in_flight_work(1);
            self.shared
                .graphics_arena
                .st_sched
                .enqueue_block(st_idx, blk_idx);
            self.state.cp_published_since_wake += 1;
            if self.state.cp_published_since_wake >= 16
                || self.shared.scheduler.has_sleeping_workers_relaxed()
            {
                self.state.cp_published_since_wake = 0;
                self.shared.scheduler.wake_all();
            }
        }
    }

    /// Bin a surviving `TriangleSetup` into overlapping `32×32` or `64×64` super-tile `BinBlock`s.
    #[inline]
    pub(super) fn submit_tri_slot(&mut self, tri_idx: u32, state_slot: usize) {
        match self.shared.graphics_arena.st_size {
            SuperTileSize::S32 => self.submit_tri_slot_sized::<32>(tri_idx, state_slot),
            SuperTileSize::S64 => self.submit_tri_slot_sized::<64>(tri_idx, state_slot),
        }
    }

    #[inline]
    pub(super) fn submit_tri_slot_sized<const ST_PX: i32>(&mut self, tri_idx: u32, state_slot: usize) {
        if crate::stats::kill_stage() == crate::stats::KillStage::AfterSetup {
            self.shared
                .graphics_arena
                .tri_pool
                .free_local(CP_WORKER_ID, tri_idx);
            return;
        }
        let stats_on = crate::stats::enabled();
        let t_bin = if stats_on { Some(Instant::now()) } else { None };
        let st_shift: u32 = if ST_PX == 32 { 5 } else { 6 };
        let st_grid: i32 = 8192 / ST_PX;

        let bbox = unsafe { self.shared.graphics_arena.tri_pool.get(tri_idx).bbox };
        let stx0 = (bbox.min_x >> st_shift).clamp(0, st_grid);
        let sty0 = (bbox.min_y >> st_shift).clamp(0, st_grid);
        let stx1 = ((bbox.max_x + (ST_PX - 1)) >> st_shift).clamp(0, st_grid);
        let sty1 = ((bbox.max_y + (ST_PX - 1)) >> st_shift).clamp(0, st_grid);
        let nx = (stx1 - stx0).max(0) as u32;
        let ny = (sty1 - sty0).max(0) as u32;
        let max_refs = nx * ny;

        if max_refs == 0 {
            self.shared
                .graphics_arena
                .tri_pool
                .free_local(CP_WORKER_ID, tri_idx);
        } else if max_refs == 1 {
            // Fast path (~99% of microtriangles & majority of scene triangles): single super-tile!
            // Avoids copying tri.edges (96 B) or reading state_ref(state_slot).
            unsafe {
                self.shared
                    .graphics_arena
                    .tri_pool
                    .get(tri_idx)
                    .refcount
                    .store(1, Ordering::Release);
            }
            let st_idx = morton_st_idx(stx0 as u32, sty0 as u32);
            self.append_to_supertile(st_idx, tri_idx, state_slot as u32);
            self.state.cp_staged_tris += 1;
        } else if max_refs <= 64 {
            let (edges, clip_rect) = unsafe {
                let tri = self.shared.graphics_arena.tri_pool.get(tri_idx);
                let st = self.shared.graphics_arena.state_ref(state_slot);
                (tri.edges, st.clip_rect)
            };
            let mut st_list = [0u16; 64];
            let mut st_count = 0usize;
            for sty in sty0..sty1 {
                let st_px_y = sty * ST_PX;
                for stx in stx0..stx1 {
                    let st_px_x = stx * ST_PX;
                    if evaluate_supertile_conservative::<ST_PX>(&edges, clip_rect, st_px_x, st_px_y)
                        != SuperTileCover::Reject
                    {
                        st_list[st_count] = morton_st_idx(stx as u32, sty as u32) as u16;
                        st_count += 1;
                    }
                }
            }
            if st_count == 0 {
                self.shared
                    .graphics_arena
                    .tri_pool
                    .free_local(CP_WORKER_ID, tri_idx);
            } else {
                unsafe {
                    self.shared
                        .graphics_arena
                        .tri_pool
                        .get(tri_idx)
                        .refcount
                        .store(st_count as u32, Ordering::Release);
                }
                for i in 0..st_count {
                    self.append_to_supertile(st_list[i] as usize, tri_idx, state_slot as u32);
                }
                self.state.cp_staged_tris += 1;
            }
        } else {
            let (edges, clip_rect) = unsafe {
                let tri = self.shared.graphics_arena.tri_pool.get(tri_idx);
                let st = self.shared.graphics_arena.state_ref(state_slot);
                tri.refcount.store(max_refs, Ordering::Release);
                (tri.edges, st.clip_rect)
            };
            let mut skipped = 0u32;
            for sty in sty0..sty1 {
                let st_px_y = sty * ST_PX;
                for stx in stx0..stx1 {
                    let st_px_x = stx * ST_PX;
                    if evaluate_supertile_conservative::<ST_PX>(&edges, clip_rect, st_px_x, st_px_y)
                        == SuperTileCover::Reject
                    {
                        skipped += 1;
                        continue;
                    }
                    let st_idx = morton_st_idx(stx as u32, sty as u32);
                    self.append_to_supertile(st_idx, tri_idx, state_slot as u32);
                }
            }
            if skipped > 0 {
                self.shared.graphics_arena.tri_pool.release_refs_local(
                    CP_WORKER_ID,
                    tri_idx,
                    skipped,
                );
            }
            self.state.cp_staged_tris += 1;
        }

        // Keep workers fed with full CP/worker overlap instead of letting open blocks sit
        // unpublished until `end_render_pass` on low/medium-poly frames (e.g. Quake3e, Aquarium):
        // check `cp_staged_tris >= 128` FIRST so we avoid reading the worker-mutated
        // `in_flight_work` cache line on every single triangle.
        if self.state.cp_staged_tris >= 128
            && self.shared.graphics_arena.in_flight_work_relaxed()
                < (self.shared.scheduler.worker_count() as u64)
            && (self.state.cp_staged_tris >= 256
                || self.shared.scheduler.has_sleeping_workers_relaxed())
        {
            if let Some(t0) = t_bin {
                crate::stats::STATS
                    .cp_bin_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            self.flush_pending_rast();
            return;
        }

        if let Some(t0) = t_bin {
            crate::stats::STATS
                .cp_bin_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn submit_expanded_quad(
        &mut self,
        q: &ExpandedQuadVerts,
        viewport: &Viewport,
        clip_rect: PixelRect,
        active_varyings: usize,
        rast_opts: &RasterOptions,
        state_slot: usize,
    ) {
        let tris = [(0usize, 1usize, 2usize), (0usize, 2usize, 3usize)];
        for (i0, i1, i2) in tris {
            let tri_idx = self.alloc_tri_slot();
            let survived = unsafe {
                self.shared
                    .graphics_arena
                    .tri_pool
                    .get_mut(tri_idx)
                    .build_screen_triangle(
                        q.corners[i0],
                        q.corners[i1],
                        q.corners[i2],
                        &q.endpoint_varyings[q.var_idx[i0]],
                        &q.endpoint_varyings[q.var_idx[i1]],
                        &q.endpoint_varyings[q.var_idx[i2]],
                        viewport,
                        clip_rect,
                        active_varyings,
                        rast_opts,
                        q.is_point,
                        q.point_min_x,
                        q.point_min_y,
                        q.point_inv_size,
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
    }

}
