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

/// Clear any populated traditional/push descriptor slots, extended table pointers,
/// and retained `Arc` snapshots in `out` (O(1) with zero table writes when already clean).
#[inline]
pub(crate) fn clear_populated_traditional_descriptors(
    out: &mut DescriptorTable,
    pop_buf: &mut [u16; MAX_DESCRIPTOR_SETS],
    pop_img: &mut [u16; MAX_DESCRIPTOR_SETS],
    pop_samp: &mut [u16; MAX_DESCRIPTOR_SETS],
    ext_refs: &mut [Option<Arc<DescriptorSetExtStorage>>; MAX_DESCRIPTOR_SETS],
    inline_refs: &mut [Option<Arc<[u8; MAX_INLINE_UBO_SLAB_BYTES]>>; MAX_DESCRIPTOR_SETS],
) {
    for s in 0..MAX_DESCRIPTOR_SETS {
        let mut bm = pop_buf[s];
        if bm != 0 {
            while bm != 0 {
                let b = bm.trailing_zeros() as usize;
                bm &= bm - 1;
                out.buffers[s][b] = DescriptorBufferBinding::default();
            }
            pop_buf[s] = 0;
        }
        let mut im = pop_img[s];
        if im != 0 {
            while im != 0 {
                let b = im.trailing_zeros() as usize;
                im &= im - 1;
                out.images[s][b] = DescriptorImageBinding::default();
            }
            pop_img[s] = 0;
        }
        let mut sm = pop_samp[s];
        if sm != 0 {
            while sm != 0 {
                let b = sm.trailing_zeros() as usize;
                sm &= sm - 1;
                out.samplers[s][b] = DescriptorSamplerBinding::default();
            }
            pop_samp[s] = 0;
        }
        if ext_refs[s].is_some()
            || !out.set_ext[s].buffers_dir.is_null()
            || !out.set_ext[s].buffers_page0.is_null()
            || !out.set_ext[s].images_dir.is_null()
            || !out.set_ext[s].samplers_dir.is_null()
            || out.set_ext[s].buffers_len != 0
            || out.set_ext[s].images_len != 0
            || out.set_ext[s].samplers_len != 0
        {
            ext_refs[s] = None;
            out.set_ext[s] = DescriptorSetExt::default();
        }
        if inline_refs[s].is_some() {
            inline_refs[s] = None;
        }
    }
}

/// Clear `VK_EXT_descriptor_buffer` set pointers, driver-owned immutable/embedded sampler
/// pointers, and retained `Arc` references in `out` (O(1) when already clean).
#[inline]
pub(crate) fn clear_db_descriptors(
    out: &mut DescriptorTable,
    db_embedded_refs: &mut [Option<Arc<[DescriptorSamplerBinding]>>; MAX_DESCRIPTOR_SETS],
) {
    for s in 0..MAX_DESCRIPTOR_SETS {
        if !out.db_sets[s].base_ptr.is_null() || out.db_sets[s].range_bytes != 0 {
            out.db_sets[s] = DescriptorBufferSetBinding::default();
        }
        if db_embedded_refs[s].is_some()
            || !out.db_embedded_samplers[s].is_null()
            || out.db_embedded_sampler_lens[s] != 0
        {
            db_embedded_refs[s] = None;
            out.db_embedded_samplers[s] = core::ptr::null();
            out.db_embedded_sampler_lens[s] = 0;
        }
    }
}

impl CpTokenSink<'_> {
    /// Execute `vkCmdPushDescriptorSet{,2}` / `vkCmdPushDescriptorSetWithTemplate{,2}` token
    /// using record-time resolved descriptor snapshots (Vulkan §14.2.7; zero CP slab derefs).
    pub(super) fn execute_push_descriptor_set(&mut self, packet: TokenPacket<'_>) {
        let Some(hdr) = (unsafe { packet.read_pod::<CmdPushDescriptorSetHeader>() }) else {
            return;
        };
        let set_idx = hdr.set as usize;
        if set_idx >= MAX_DESCRIPTOR_SETS {
            return;
        }
        let hdr_sz = core::mem::size_of::<CmdPushDescriptorSetHeader>();
        if packet.payload.len() < hdr_sz {
            return;
        }
        let is_gfx = hdr.bind_point == sys::VK_PIPELINE_BIND_POINT_GRAPHICS as u32;
        if is_gfx {
            self.state.gfx_state_dirty = true;
        } else {
            self.state.comp_state_dirty = true;
        }

        // SAFETY: `layout_ptr` points to a `DescriptorSetLayoutState` pinned by
        // `VrooomCommandBuffer::kept_push_layouts` (or `kept_secondaries`) for the entire submit.
        let dsl_opt: Option<&DescriptorSetLayoutState> = if hdr.layout_ptr != 0 {
            Some(unsafe { &*(hdr.layout_ptr as *const DescriptorSetLayoutState) })
        } else {
            None
        };

        let (push_sets, push_layouts, push_mask) = if is_gfx {
            (
                &mut self.state.push_desc_gfx,
                &mut self.state.push_desc_layout_gfx,
                &mut self.state.push_desc_mask_gfx,
            )
        } else {
            (
                &mut self.state.push_desc_comp,
                &mut self.state.push_desc_layout_comp,
                &mut self.state.push_desc_mask_comp,
            )
        };

        let set_bit = 1u8 << set_idx;
        let ds = &mut push_sets[set_idx];
        if (*push_mask & set_bit) == 0 || push_layouts[set_idx] != hdr.layout_id {
            *ds = DescriptorSetState::default();
            push_layouts[set_idx] = hdr.layout_id;
            *push_mask |= set_bit;
            if let Some(dsl) = dsl_opt {
                ds.dynamic_bindings = dsl.dynamic_bindings;
                ds.dynamic_count = dsl.dynamic_count as u8;
                ds.sparse_bindings = dsl.sparse_bindings;
                ds.sparse_count = dsl.sparse_count;
                ds.ext_bindings = dsl.ext_bindings.clone();
                ds.total_buf_slots = dsl.total_buf_slots;
                ds.total_img_slots = dsl.total_img_slots;
                ds.total_samp_slots = dsl.total_samp_slots;
                if (dsl.total_buf_slots as usize) > MAX_BINDINGS_PER_SET
                    || (dsl.total_img_slots as usize) > MAX_BINDINGS_PER_SET
                    || (dsl.total_samp_slots as usize) > MAX_BINDINGS_PER_SET
                {
                    ds.ext = Some(Arc::new(DescriptorSetExtStorage::default()));
                }
                ds.inline_offsets = dsl.inline_offsets;
                ds.inline_sizes = dsl.inline_sizes;
                ds.inline_mask = dsl.inline_mask;
                ds.inline_declared_mask = dsl.inline_declared_mask;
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
                if ds.inline_mask != 0 {
                    ds.init_inline_ubo();
                }
            }
        }

        #[cfg(feature = "hardened")]
        let needs_mem_reval =
            hdr.record_mem_free_epoch != self.shared.mem_free_epoch.load(Ordering::Acquire);

        let rec_hdr_sz = core::mem::size_of::<PushWriteRecordHeader>();
        let buf_pl_sz = core::mem::size_of::<PushBufferPayload>();
        let acc_pl_sz = core::mem::size_of::<PushAccelPayload>();
        let img_sz = core::mem::size_of::<DescriptorImageBinding>();
        let samp_sz = core::mem::size_of::<DescriptorSamplerBinding>();
        let buf_cap = ds.slot_capacity_for_kind(DESC_KIND_BUF);
        let img_cap = ds.slot_capacity_for_kind(DESC_KIND_IMG);
        let samp_cap = ds.slot_capacity_for_kind(DESC_KIND_SAMP);
        let mut cursor = hdr_sz;

        for _ in 0..hdr.entry_count {
            let Some(rec_end) = cursor.checked_add(rec_hdr_sz) else {
                break;
            };
            if rec_end > packet.payload.len() {
                break;
            }
            let rec = unsafe {
                core::ptr::read_unaligned(
                    packet.payload.as_ptr().add(cursor) as *const PushWriteRecordHeader
                )
            };
            let byte_len = rec.byte_len as usize;
            let padded_len = (byte_len.saturating_add(7)) & !7;
            let Some(data_end) = rec_end.checked_add(byte_len) else {
                break;
            };
            let Some(next_cursor) = rec_end.checked_add(padded_len) else {
                break;
            };
            if next_cursor > packet.payload.len() {
                break;
            }
            let data = &packet.payload[rec_end..data_end];
            cursor = next_cursor;

            match rec.kind {
                PUSH_WRITE_BUFFER => {
                    let binding_idx = ds.map_binding(rec.dst_binding, rec.dst_array_elem);
                    if binding_idx >= buf_cap || data.len() < buf_pl_sz {
                        continue;
                    }
                    let bp = unsafe {
                        core::ptr::read_unaligned(data.as_ptr() as *const PushBufferPayload)
                    };
                    let (ptr, size, avail) = {
                        #[cfg(feature = "hardened")]
                        {
                            let p = bp.ptr as *mut u8;
                            if needs_mem_reval && !p.is_null() {
                                let check_sz = bp.avail.max(bp.size).max(1);
                                if !vrooom_jit::validate_device_addr_range(bp.ptr, check_sz) {
                                    (core::ptr::null_mut(), 0u64, 0u64)
                                } else {
                                    (p, bp.size, bp.avail)
                                }
                            } else {
                                (p, bp.size, bp.avail)
                            }
                        }
                        #[cfg(not(feature = "hardened"))]
                        {
                            (bp.ptr as *mut u8, bp.size, bp.avail)
                        }
                    };
                    ds.write_buffer(
                        binding_idx,
                        DescriptorBufferBinding { ptr, size },
                        avail,
                        bp.whole != 0,
                    );
                }
                PUSH_WRITE_IMAGE => {
                    let binding_idx = ds.map_binding(rec.dst_binding, rec.dst_array_elem);
                    if binding_idx >= img_cap {
                        continue;
                    }
                    if (rec.flags & PUSH_FLAG_HAS_IMAGE) != 0 && data.len() >= img_sz {
                        let raw_img = unsafe {
                            core::ptr::read_unaligned(data.as_ptr() as *const DescriptorImageBinding)
                        };
                        let img = {
                            #[cfg(feature = "hardened")]
                            {
                                if needs_mem_reval {
                                    let bad_primary = !raw_img.ptr.is_null()
                                        && !vrooom_jit::validate_device_addr_range(
                                            raw_img.ptr as u64,
                                            raw_img.size.max(1),
                                        );
                                    let bad_planes = (0..2).any(|p| {
                                        !raw_img.plane_ptr(p).is_null()
                                            && !vrooom_jit::validate_device_addr_range(
                                                raw_img.plane_ptr(p) as u64,
                                                raw_img.plane_size(p).max(1),
                                            )
                                    });
                                    if bad_primary || bad_planes {
                                        DescriptorImageBinding::default()
                                    } else {
                                        raw_img
                                    }
                                } else {
                                    raw_img
                                }
                            }
                            #[cfg(not(feature = "hardened"))]
                            {
                                raw_img
                            }
                        };
                        ds.write_image_ref(binding_idx, &img);
                    } else {
                        ds.write_image(binding_idx, DescriptorImageBinding::default());
                    }
                }
                PUSH_WRITE_SAMPLER => {
                    let binding_idx = ds.map_binding(rec.dst_binding, rec.dst_array_elem);
                    if binding_idx >= samp_cap {
                        continue;
                    }
                    if (rec.flags & PUSH_FLAG_HAS_SAMPLER) != 0 && data.len() >= samp_sz {
                        let samp = unsafe {
                            core::ptr::read_unaligned(
                                data.as_ptr() as *const DescriptorSamplerBinding
                            )
                        };
                        ds.write_sampler_ref(binding_idx, &samp);
                    } else {
                        ds.clear_sampler(binding_idx);
                    }
                }
                PUSH_WRITE_COMBINED_IMAGE_SAMPLER => {
                    let binding_idx = ds.map_binding(rec.dst_binding, rec.dst_array_elem);
                    if binding_idx >= img_cap.min(samp_cap) {
                        continue;
                    }
                    let mut off = 0usize;
                    if (rec.flags & PUSH_FLAG_HAS_IMAGE) != 0 && data.len() >= img_sz {
                        let raw_img = unsafe {
                            core::ptr::read_unaligned(data.as_ptr() as *const DescriptorImageBinding)
                        };
                        off = img_sz;
                        let img = {
                            #[cfg(feature = "hardened")]
                            {
                                if needs_mem_reval {
                                    let bad_primary = !raw_img.ptr.is_null()
                                        && !vrooom_jit::validate_device_addr_range(
                                            raw_img.ptr as u64,
                                            raw_img.size.max(1),
                                        );
                                    let bad_planes = (0..2).any(|p| {
                                        !raw_img.plane_ptr(p).is_null()
                                            && !vrooom_jit::validate_device_addr_range(
                                                raw_img.plane_ptr(p) as u64,
                                                raw_img.plane_size(p).max(1),
                                            )
                                    });
                                    if bad_primary || bad_planes {
                                        DescriptorImageBinding::default()
                                    } else {
                                        raw_img
                                    }
                                } else {
                                    raw_img
                                }
                            }
                            #[cfg(not(feature = "hardened"))]
                            {
                                raw_img
                            }
                        };
                        ds.write_image_ref(binding_idx, &img);
                    } else {
                        ds.write_image(binding_idx, DescriptorImageBinding::default());
                    }
                    if (rec.flags & PUSH_FLAG_HAS_SAMPLER) != 0 && data.len() >= off + samp_sz {
                        let samp = unsafe {
                            core::ptr::read_unaligned(
                                data.as_ptr().add(off) as *const DescriptorSamplerBinding
                            )
                        };
                        ds.write_sampler_ref(binding_idx, &samp);
                    } else {
                        ds.clear_sampler(binding_idx);
                    }
                }
                PUSH_WRITE_INLINE_UBO => {
                    let binding_idx = ds.map_binding(rec.dst_binding, 0);
                    if binding_idx < MAX_BINDINGS_PER_SET
                        && (ds.inline_mask & (1u16 << binding_idx)) != 0
                        && !data.is_empty()
                    {
                        ds.write_inline_ubo(binding_idx, rec.dst_array_elem as usize, data);
                    }
                }
                PUSH_WRITE_ACCEL_STRUCT => {
                    let binding_idx = ds.map_binding(rec.dst_binding, rec.dst_array_elem);
                    if binding_idx >= buf_cap || data.len() < acc_pl_sz {
                        continue;
                    }
                    let ap = unsafe {
                        core::ptr::read_unaligned(data.as_ptr() as *const PushAccelPayload)
                    };
                    let (ptr, size) = {
                        #[cfg(feature = "hardened")]
                        {
                            let p = ap.ptr as *mut u8;
                            if needs_mem_reval
                                && !p.is_null()
                                && vrooom_jit::validate_as_ptr(ap.ptr).is_none()
                            {
                                (core::ptr::null_mut(), 0u64)
                            } else {
                                (p, ap.size)
                            }
                        }
                        #[cfg(not(feature = "hardened"))]
                        {
                            (ap.ptr as *mut u8, ap.size)
                        }
                    };
                    ds.write_buffer(
                        binding_idx,
                        DescriptorBufferBinding { ptr, size },
                        size,
                        false,
                    );
                }
                _ => {}
            }
        }
    }

    /// Populate `DescriptorTable::db_sets` and driver-owned `db_embedded_samplers` for a
    /// `VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT` draw or compute dispatch (O(1), lock-free).
    #[inline]
    pub(super) fn populate_db_descriptor_table(
        &self,
        db_sets: &[DescriptorBufferSetBinding; MAX_DESCRIPTOR_SETS],
        bound_embedded: &[Option<Arc<[DescriptorSamplerBinding]>>; MAX_DESCRIPTOR_SETS],
        pipe_immutable: &[Option<Arc<[DescriptorSamplerBinding]>>; MAX_DESCRIPTOR_SETS],
        out: &mut DescriptorTable,
        out_embedded_refs: &mut [Option<Arc<[DescriptorSamplerBinding]>>; MAX_DESCRIPTOR_SETS],
    ) -> bool {
        out.db_sets = *db_sets;
        let mut any_refs = false;
        for s in 0..MAX_DESCRIPTOR_SETS {
            // Non-embedded DB sets with `pImmutableSamplers` populate `pipe_immutable[s]`
            // (and leave `bound_embedded[s]` irrelevant); embedded sampler sets leave
            // `pipe_immutable[s] = None` and supply `bound_embedded[s]` via
            // `vkCmdBindDescriptorBufferEmbeddedSamplers*EXT`.
            if let Some(arc) = pipe_immutable[s].as_ref().or(bound_embedded[s].as_ref()) {
                out.db_embedded_samplers[s] = arc.as_ptr();
                out.db_embedded_sampler_lens[s] = arc.len().min(u32::MAX as usize) as u32;
                out_embedded_refs[s] = Some(Arc::clone(arc));
                any_refs = true;
            } else {
                out.db_embedded_samplers[s] = core::ptr::null();
                out.db_embedded_sampler_lens[s] = 0;
                out_embedded_refs[s] = None;
            }
        }
        any_refs
    }

    /// Populate `out` in-place from bound descriptor sets (and/or pushed descriptor sets) + dynamic
    /// buffer offsets (zero stack copies of the ~27 KiB `DescriptorTable`, and skips zeroing sets
    /// that were already empty via `populated_mask`!).
    ///
    /// Returns `true` if any set retains an `ext_desc_refs`, `ext_dyn_page0`, or `inline_ubo_refs`
    /// snapshot that must be released on submit quiescence.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn populate_descriptor_table(
        &self,
        bound_sets: &[GenHandle; MAX_DESCRIPTOR_SETS],
        dyn_offsets: &[[u32; MAX_DYNAMIC_BUFFERS_PER_SET]; MAX_DESCRIPTOR_SETS],
        push_mask: u8,
        push_sets: &[DescriptorSetState; MAX_DESCRIPTOR_SETS],
        out: &mut DescriptorTable,
        pop_buf: &mut [u16; MAX_DESCRIPTOR_SETS],
        pop_img: &mut [u16; MAX_DESCRIPTOR_SETS],
        pop_samp: &mut [u16; MAX_DESCRIPTOR_SETS],
        ext_refs: &mut [Option<Arc<DescriptorSetExtStorage>>; MAX_DESCRIPTOR_SETS],
        ext_dyn_page0: &mut [Option<Box<[DescriptorBufferBinding; DESC_PAGE_SIZE]>>;
                 MAX_DESCRIPTOR_SETS],
        inline_refs: &mut [Option<Arc<[u8; MAX_INLINE_UBO_SLAB_BYTES]>>; MAX_DESCRIPTOR_SETS],
    ) -> bool {
        let mut any_retained_refs = false;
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
                    .map(|slot| slot.inner.read().unpoisoned())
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
                    (ds.dynamic_count as usize).min(MAX_DYNAMIC_BUFFERS_PER_SET)
                };
                if let Some(ref ext_arc) = ds.ext {
                    let mut any_ext_dyn = false;
                    if !ext_arc.buffers.is_empty() {
                        for k in 0..dyn_cnt {
                            let b = ds.dynamic_bindings[k] as usize;
                            if dyn_offsets[set_idx][k] != 0
                                && b < (ext_arc.buffers.len as usize).min(DESC_PAGE_SIZE)
                            {
                                any_ext_dyn = true;
                                break;
                            }
                        }
                    }
                    let buffers_page0 = if any_ext_dyn {
                        // O(1) Page-0 overlay (4 KiB): all `*_DYNAMIC` buffers live on Page 0
                        // (`slot < 48 < 256`), so dynamic offsets never clone multi-MB arrays!
                        let page0 = ext_dyn_page0[set_idx].get_or_insert_with(|| {
                            Box::new([DescriptorBufferBinding::default(); DESC_PAGE_SIZE])
                        });
                        page0.copy_from_slice(ext_arc.buffers.page0_slice());
                        for k in 0..dyn_cnt {
                            let dyn_off = dyn_offsets[set_idx][k] as u64;
                            if dyn_off == 0 {
                                continue;
                            }
                            let b = ds.dynamic_bindings[k] as usize;
                            if b < DESC_PAGE_SIZE {
                                let binding = &mut page0[b];
                                if !binding.ptr.is_null() {
                                    let (avail, whole) = ext_arc.page0_dyn_meta(b);
                                    if dyn_off < avail {
                                        binding.ptr = unsafe { binding.ptr.add(dyn_off as usize) };
                                        let rem = avail - dyn_off;
                                        binding.size =
                                            if whole { rem } else { binding.size.min(rem) };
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
                        page0.as_ptr()
                    } else {
                        // Still apply dynamic offsets to inline table slots `0..MAX_BINDINGS_PER_SET`
                        // if `ext_arc.buffers` is empty (e.g. bindless images + inline dynamic UBO).
                        if dyn_cnt > 0 && ext_arc.buffers.is_empty() {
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
                                            binding.ptr =
                                                unsafe { binding.ptr.add(dyn_off as usize) };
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
                        core::ptr::null()
                    };
                    out.set_ext[set_idx] = DescriptorSetExt {
                        buffers_dir: ext_arc.buffers.dir_ptr(),
                        buffers_page0,
                        images_dir: ext_arc.images.dir_ptr(),
                        samplers_dir: ext_arc.samplers.dir_ptr(),
                        buffers_len: ext_arc.buffers.len,
                        images_len: ext_arc.images.len,
                        samplers_len: ext_arc.samplers.len,
                        _pad: 0,
                    };
                    ext_refs[set_idx] = Some(Arc::clone(ext_arc));
                    any_retained_refs = true;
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
                    if inline_refs[set_idx].is_some() {
                        any_retained_refs = true;
                    }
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
        any_retained_refs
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
            if self.state.async_mem_write_dirty || self.state.sync_tex_write_dirty {
                vrooom_jit::SharedCachePool::invalidate_textures_if_init();
                self.state.async_mem_write_dirty = false;
                self.state.sync_tex_write_dirty = false;
            }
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
        if self.state.async_mem_write_dirty || self.state.sync_tex_write_dirty {
            vrooom_jit::SharedCachePool::invalidate_textures_if_init();
            self.state.async_mem_write_dirty = false;
            self.state.sync_tex_write_dirty = false;
        }
        self.state.gpu_work_dirty = false;
    }

    pub(super) fn end_render_pass_or_rendering(&mut self) {
        let _trace_erp = crate::perfetto::scope_frame_args(
            crate::perfetto::Category::Cp,
            crate::perfetto::EventName::EndRenderPass,
            self.state.trace_rp_draws,
            0,
        );
        self.invalidate_gfx_state_slot();
        let has_color0_resolve =
            self.state.active_color_count > 0 && !self.state.active_color_resolves[0].ptr.is_null();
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
                    crate::stats::PROF
                        .rp_resolve
                        .fetch_add(1, Ordering::Relaxed);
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
                crate::stats::PROF
                    .rp_direct_resolve
                    .fetch_add(1, Ordering::Relaxed);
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
            let prof_fc_t0 = if prof_post_t0.is_some() {
                Some(Instant::now())
            } else {
                None
            };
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
            let prof_res_t0 = if prof_post_t0.is_some() {
                Some(Instant::now())
            } else {
                None
            };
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
            let prof_fc2_t0 = if prof_post_t0.is_some() {
                Some(Instant::now())
            } else {
                None
            };
            unsafe {
                if self.state.active_color0_discard_on_end {
                    self.shared.graphics_arena.fast_clear.color.discard();
                }
                if self.state.active_depth_discard_on_end {
                    self.shared.graphics_arena.fast_clear.depth.discard();
                    self.shared.graphics_arena.stencil_dirty.invalidate_all();
                }
                if let Some((area, bytes)) = self
                    .shared
                    .graphics_arena
                    .fast_clear
                    .color
                    .pending_resolve_work()
                {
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
                if let Some((area, bytes)) = self
                    .shared
                    .graphics_arena
                    .fast_clear
                    .depth
                    .pending_resolve_work()
                {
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
        }
        self.sync_active_attachment_dmabufs(true);
        if self.state.active_has_uncached_rt
            || self.state.async_mem_write_dirty
            || self.state.sync_tex_write_dirty
        {
            vrooom_jit::SharedCachePool::invalidate_textures_if_init();
            self.state.sync_tex_write_dirty = false;
        }
        self.state.async_mem_write_dirty = false;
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
        self.state.vs_scratch.clear_desc_refs();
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
    pub(super) fn resolve_draw_sample_locations(
        &self,
        pipe: &GraphicsPipelineState,
    ) -> (SampleLocations, bool) {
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
        // SAFETY: `CP_WORKER_ID` magazine is exclusively owned by the single CP thread.
        if let Some(idx) = unsafe {
            self.shared
                .graphics_arena
                .tri_pool
                .alloc_local(CP_WORKER_ID)
        } {
            return idx;
        }
        if self.state.cp_dirty_count > 0 {
            self.flush_pending_rast();
        }
        self.shared.graphics_arena.flush_worker_caches(CP_WORKER_ID);
        let mut stalls = 0u32;
        loop {
            if let Some(idx) = unsafe {
                self.shared
                    .graphics_arena
                    .tri_pool
                    .alloc_local(CP_WORKER_ID)
            } {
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

    #[inline]
    pub(super) fn alloc_bin_block(&mut self) -> u32 {
        // SAFETY: `CP_WORKER_ID` magazine is exclusively owned by the single CP thread.
        if let Some(idx) = unsafe {
            self.shared
                .graphics_arena
                .st_sched
                .blocks
                .alloc_local(CP_WORKER_ID)
        } {
            return idx;
        }
        if self.state.cp_dirty_count > 0 {
            self.flush_pending_rast();
        }
        self.shared.graphics_arena.flush_worker_caches(CP_WORKER_ID);
        let mut stalls = 0u32;
        loop {
            if let Some(idx) = unsafe {
                self.shared
                    .graphics_arena
                    .st_sched
                    .blocks
                    .alloc_local(CP_WORKER_ID)
            } {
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
    pub(super) fn submit_tri_slot_sized<const ST_PX: i32>(
        &mut self,
        tri_idx: u32,
        state_slot: usize,
    ) {
        if crate::stats::kill_stage() == crate::stats::KillStage::AfterSetup {
            // SAFETY: `CP_WORKER_ID` magazine is exclusive to the single CP thread.
            unsafe {
                self.shared
                    .graphics_arena
                    .tri_pool
                    .free_local(CP_WORKER_ID, tri_idx);
            }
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
            unsafe {
                self.shared
                    .graphics_arena
                    .tri_pool
                    .free_local(CP_WORKER_ID, tri_idx);
            }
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
                unsafe {
                    self.shared
                        .graphics_arena
                        .tri_pool
                        .free_local(CP_WORKER_ID, tri_idx);
                }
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
                unsafe {
                    self.shared.graphics_arena.tri_pool.release_refs_local(
                        CP_WORKER_ID,
                        tri_idx,
                        skipped,
                    );
                }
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
                        q.is_front_facing,
                        q.point_min_x,
                        q.point_min_y,
                        q.point_inv_size,
                    )
            };
            if survived {
                self.submit_tri_slot(tri_idx, state_slot);
            } else {
                // SAFETY: `CP_WORKER_ID` magazine is exclusive to the single CP thread.
                unsafe {
                    self.shared
                        .graphics_arena
                        .tri_pool
                        .free_local(CP_WORKER_ID, tri_idx);
                }
            }
        }
    }
}

#[cfg(test)]
mod dynamic_offsets {
    use super::*;
    use crate::VrooomDriver as Driver;
    use crate::VrooomDriver;
    use core::ptr::{null, null_mut};

    // Empty compute shader, local size 1x1x1. Dispatch to capture the real CP descriptor
    // table without relying on shader reads to diagnose a missing or misordered offset.
    const NOOP: &[u32] = &[
        0x07230203, 0x00010000, 0, 5, 0, 0x20011, 1, 0x3000e, 0, 1, 0x5000f, 5, 1, 0x6e69616d, 0,
        0x60010, 1, 17, 1, 1, 1, 0x20013, 2, 0x30021, 3, 2, 0x50036, 2, 1, 0, 3, 0x200f8, 4,
        0x100fd, 0x10038,
    ];

    unsafe fn make_set(
        device: sys::VkDevice,
        uniform: u32,
        storage: u32,
        buffer: DescriptorBufferBinding,
    ) -> sys::VkDescriptorSet {
        // Sparse, deliberately unsorted arrays. In binding order: storage, uniform, storage.
        let mut bindings = Vec::new();
        for (binding, ty, count) in [
            (
                99,
                sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC,
                storage - storage / 2,
            ),
            (
                3,
                sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC,
                storage / 2,
            ),
            (40, sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, uniform),
        ] {
            if count > 0 {
                bindings.push(sys::VkDescriptorSetLayoutBinding {
                    binding,
                    descriptorType: ty,
                    descriptorCount: count,
                    stageFlags: sys::VK_SHADER_STAGE_COMPUTE_BIT,
                    ..Default::default()
                });
            }
        }
        let info = sys::VkDescriptorSetLayoutCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            bindingCount: bindings.len() as u32,
            pBindings: bindings.as_ptr(),
            ..Default::default()
        };
        let mut layout = null_mut();
        assert_eq!(
            Driver::create_descriptor_set_layout(device, &info, null(), &mut layout),
            sys::VK_SUCCESS
        );
        let alloc = sys::VkDescriptorSetAllocateInfo {
            sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            descriptorSetCount: 1,
            pSetLayouts: &layout,
            ..Default::default()
        };
        let mut set = null_mut();
        assert_eq!(
            Driver::allocate_descriptor_sets(device, &alloc, &mut set),
            sys::VK_SUCCESS
        );
        Driver::destroy_descriptor_set_layout(device, layout, null());
        let h = GenHandle::from_raw_handle(set);
        let dev = &*device.cast::<VrooomDevice>();
        let sets = dev.pools.desc_sets.lock().unpoisoned();
        let mut ds = sets
            .get(h.slot(), h.generation())
            .unwrap()
            .inner
            .write()
            .unpoisoned();
        if uniform + storage > 32 {
            assert_eq!(ds.dynamic_count, 32);
        }
        for b in bindings {
            for i in 0..b.descriptorCount {
                let slot = ds.map_binding(b.binding, i);
                ds.write_buffer(slot, buffer, 257 * 64, false);
            }
        }
        set
    }

    #[derive(Clone, Copy)]
    enum Entry {
        Real(u32, u32),
        Null,
        Unknown,
        WrongKind,
    }

    fn check_bind(counts: &[(u32, u32)], rebind: bool) {
        let entries: Vec<_> = counts.iter().map(|&(u, s)| Entry::Real(u, s)).collect();
        check_entries(&entries, rebind, false);
    }

    struct CapturedDispatch {
        inline_ptrs: [[*mut u8; MAX_BINDINGS_PER_SET]; MAX_DESCRIPTOR_SETS],
        ext_ptrs: [Vec<*mut u8>; MAX_DESCRIPTOR_SETS],
    }

    unsafe impl Send for CapturedDispatch {}

    static DISPATCH_CAPTURE_LOCK: Mutex<()> = Mutex::new(());
    static CAPTURED_DISPATCHES: Mutex<Vec<CapturedDispatch>> = Mutex::new(Vec::new());

    unsafe extern "C" fn capture_dispatch_descriptors(ctx: *mut ComputeWaveContext) -> u32 {
        let dt = &*(*ctx).descriptors;
        let mut inline_ptrs = [[core::ptr::null_mut(); MAX_BINDINGS_PER_SET]; MAX_DESCRIPTOR_SETS];
        let mut ext_ptrs: [Vec<*mut u8>; MAX_DESCRIPTOR_SETS] =
            core::array::from_fn(|_| Vec::new());
        for s in 0..MAX_DESCRIPTOR_SETS {
            for b in 0..MAX_BINDINGS_PER_SET {
                inline_ptrs[s][b] = dt.buffers[s][b].ptr;
            }
            let se = &dt.set_ext[s];
            if !se.buffers_dir.is_null() && se.buffers_len > 0 {
                let mut v = Vec::with_capacity(se.buffers_len as usize);
                for k in 0..se.buffers_len as usize {
                    v.push(
                        dt.lookup_buffer(s, k)
                            .map_or(core::ptr::null_mut(), |b| b.ptr),
                    );
                }
                ext_ptrs[s] = v;
            }
        }
        CAPTURED_DISPATCHES
            .lock()
            .unpoisoned()
            .push(CapturedDispatch {
                inline_ptrs,
                ext_ptrs,
            });
        0
    }

    fn check_entries(entries: &[Entry], rebind: bool, overflow_probe: bool) {
        // Serialize these full-device fixtures to avoid spawning multiple worker pools at once.
        let _guard = DISPATCH_CAPTURE_LOCK.lock().unpoisoned();
        CAPTURED_DISPATCHES.lock().unpoisoned().clear();
        let mut bytes = vec![0u8; 257 * 64];
        let buffer = DescriptorBufferBinding {
            ptr: bytes.as_mut_ptr(),
            size: 64,
        };
        let mut dev = VrooomDevice::create(null());
        let device = core::ptr::from_mut(&mut *dev).cast();
        let queue = core::ptr::from_mut(&mut *dev.queue).cast();
        let mut compiled = vrooom_jit::compile_compute_shader(NOOP, "main").unwrap();
        compiled.entry_fn = capture_dispatch_descriptors;
        let pipeline = PipelineState {
            compute: Some(Arc::new(compiled)),
            compute_is_descriptor_buffer: false,
            compute_db_immutable_samplers: core::array::from_fn(|_| None),
            graphics: None,
            graphics_library: None,
            captured_binary: Mutex::new(None),
        };
        let (slot, generation) = dev
            .pools
            .pipelines
            .lock()
            .unpoisoned()
            .insert(pipeline)
            .unwrap();
        let pipe = GenHandle::pack(HandleKind::Pipeline, slot, generation).into_raw_handle();
        let total: u32 = entries
            .iter()
            .map(|e| match e {
                Entry::Real(u, s) => u + s,
                _ => 0,
            })
            .sum();
        // At least 33 entries so the overflow probe can offer a split-path bind.
        let offsets: Vec<u32> = (1..=total.max(33)).map(|i| i * 64).collect();
        let first = MAX_DESCRIPTOR_SETS - entries.len();
        // SAFETY: private device, live backing bytes and command buffers through queue idle.
        unsafe {
            let mut first_real = GenHandle::NULL;
            let sets: Vec<_> = entries
                .iter()
                .map(|&e| match e {
                    Entry::Real(u, s) => {
                        let set = make_set(device, u, s, buffer);
                        if first_real.is_null() {
                            first_real = GenHandle::from_raw_handle(set);
                        }
                        set
                    }
                    Entry::Null => null_mut(),
                    Entry::Unknown => {
                        GenHandle::pack(HandleKind::DescriptorSet, 100_000, 7).into_raw_handle()
                    }
                    // Same slot/generation as a live set, but tagged as a buffer.
                    Entry::WrongKind => GenHandle::pack(
                        HandleKind::Buffer,
                        first_real.slot(),
                        first_real.generation(),
                    )
                    .into_raw_handle(),
                })
                .collect();
            let allocate = |level| {
                let info = sys::VkCommandBufferAllocateInfo {
                    sType: sys::VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                    level,
                    commandBufferCount: 1,
                    ..Default::default()
                };
                let mut cb = null_mut();
                assert_eq!(
                    Driver::allocate_command_buffers(device, &info, &mut cb),
                    sys::VK_SUCCESS
                );
                Box::from_raw(cb.cast::<VrooomCommandBuffer>())
            };
            let mut secondary = allocate(sys::VK_COMMAND_BUFFER_LEVEL_SECONDARY);
            let sec = core::ptr::from_mut(&mut *secondary).cast();
            assert_eq!(Driver::begin_command_buffer(sec, null()), sys::VK_SUCCESS);
            Driver::cmd_bind_pipeline(sec, sys::VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            let lengths = if rebind {
                &[total, 1, total, 0][..]
            } else {
                &[total][..]
            };
            for &n in lengths {
                let info = sys::VkBindDescriptorSetsInfo {
                    sType: sys::VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO,
                    stageFlags: sys::VK_SHADER_STAGE_COMPUTE_BIT | sys::VK_SHADER_STAGE_VERTEX_BIT,
                    firstSet: first as u32,
                    descriptorSetCount: sets.len() as u32,
                    pDescriptorSets: sets.as_ptr(),
                    dynamicOffsetCount: n,
                    pDynamicOffsets: offsets.as_ptr(),
                    ..Default::default()
                };
                Driver::cmd_bind_descriptor_sets2(sec, &info);
                Driver::cmd_dispatch(sec, 1, 1, 1);
            }
            if overflow_probe {
                // Split-path bind past the last set slot: must be ignored entirely,
                // not wrap onto set 0 (or panic computing firstSet + i).
                let info = sys::VkBindDescriptorSetsInfo {
                    sType: sys::VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO,
                    stageFlags: sys::VK_SHADER_STAGE_COMPUTE_BIT | sys::VK_SHADER_STAGE_VERTEX_BIT,
                    firstSet: u32::MAX,
                    descriptorSetCount: 2,
                    pDescriptorSets: sets.as_ptr(),
                    dynamicOffsetCount: 33,
                    pDynamicOffsets: offsets.as_ptr(),
                    ..Default::default()
                };
                Driver::cmd_bind_descriptor_sets2(sec, &info);
                Driver::cmd_dispatch(sec, 1, 1, 1);
            }
            assert_eq!(Driver::end_command_buffer(sec), sys::VK_SUCCESS);
            let mut primary = allocate(sys::VK_COMMAND_BUFFER_LEVEL_PRIMARY);
            let cb = core::ptr::from_mut(&mut *primary).cast();
            assert_eq!(Driver::begin_command_buffer(cb, null()), sys::VK_SUCCESS);
            Driver::cmd_execute_commands(cb, 1, &sec);
            assert_eq!(Driver::end_command_buffer(cb), sys::VK_SUCCESS);
            drop(secondary);
            let submit = sys::VkSubmitInfo {
                sType: sys::VK_STRUCTURE_TYPE_SUBMIT_INFO,
                commandBufferCount: 1,
                pCommandBuffers: &cb,
                ..Default::default()
            };
            assert_eq!(
                Driver::queue_submit(queue, 1, &submit, null_mut()),
                sys::VK_SUCCESS
            );
            assert_eq!(Driver::queue_wait_idle(queue), sys::VK_SUCCESS);

            // Verify captured descriptor pointers observed during execution AND verify submit
            // quiescence released retained `ext_desc_refs` so idle updates avoid CoW clones.
            let captured = core::mem::take(&mut *CAPTURED_DISPATCHES.lock().unpoisoned());
            let dispatches = lengths.len() + usize::from(overflow_probe);
            assert_eq!(captured.len(), dispatches);
            assert!(dev.cp_shared.arena.state_mut(0).shader.is_some());
            for dispatch in 0..dispatches {
                // The overflow probe dispatch must observe the previous bind unchanged (and may
                // legitimately reuse the previous idle compute state-ring slot).
                let n = lengths.get(dispatch).copied().unwrap_or(total);
                let cap = &captured[dispatch];
                let state = dev.cp_shared.arena.state_mut(dispatch);
                if dispatch < lengths.len() {
                    assert!(state.shader.is_some());
                }
                let mut ordinal = 0;
                for (i, &entry) in entries.iter().enumerate() {
                    let Entry::Real(u, s) = entry else { continue };
                    let set = first + i;
                    assert!(
                        state.ext_desc_refs[set].is_none(),
                        "submit quiescence must release StateRing ext_desc_refs"
                    );
                    for k in 0..u + s {
                        ordinal += 1;
                        let off = if ordinal <= n && k < 32 {
                            ordinal * 64
                        } else {
                            0
                        };
                        let expected = buffer.ptr.add(off as usize);
                        if k < 16 {
                            assert_eq!(
                                cap.inline_ptrs[set][k as usize], expected,
                                "dispatch {dispatch}, set {set}, inline {k}"
                            );
                        }
                        if u + s > 16 {
                            assert!(
                                (k as usize) < cap.ext_ptrs[set].len(),
                                "dispatch {dispatch}, set {set}, extended {k}"
                            );
                            assert_eq!(
                                cap.ext_ptrs[set][k as usize], expected,
                                "dispatch {dispatch}, set {set}, extended {k}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn uniform_16() {
        check_bind(&[(16, 0)], false);
    }
    #[test]
    fn storage_16() {
        check_bind(&[(0, 16)], false);
    }
    #[test]
    fn mixed_17_ext() {
        check_bind(&[(16, 1)], false);
    }
    #[test]
    fn cursor_after_17() {
        check_bind(&[(16, 1), (0, 1)], false);
    }
    #[test]
    fn boundary_32_and_rebind() {
        check_bind(&[(16, 16)], true);
    }

    // Defensive cases beyond the advertised pipeline layout limits.
    #[test]
    fn clamp_33_in_one_set() {
        check_bind(&[(16, 17)], false);
    }
    #[test]
    fn split_33_total() {
        check_bind(&[(16, 16), (0, 1)], false);
    }
    #[test]
    fn split_256_total() {
        check_bind(&[(16, 16); 8], false);
    }
    // VK_NULL_HANDLE entries are valid (graphics pipeline library / maintenance6)
    // and, like unknown or wrong-kind handles, consume no dynamic offsets, so the
    // trailing set must still receive offset 33 on the split path.
    #[test]
    fn split_null_unknown_wrong_kind_consume_zero() {
        check_entries(
            &[
                Entry::Real(16, 16),
                Entry::Null,
                Entry::Unknown,
                Entry::WrongKind,
                Entry::Real(0, 1),
            ],
            false,
            false,
        );
    }
    #[test]
    fn split_first_set_u32_max_is_ignored() {
        check_entries(&[Entry::Real(16, 16), Entry::Real(0, 1)], false, true);
    }

    #[test]
    fn phase0_primary_cb_resets_bound_sets_and_releases_ext_arc_on_quiescence() {
        let _guard = DISPATCH_CAPTURE_LOCK.lock().unpoisoned();
        CAPTURED_DISPATCHES.lock().unpoisoned().clear();
        let mut bytes = vec![0u8; 4096];
        let buffer = DescriptorBufferBinding {
            ptr: bytes.as_mut_ptr(),
            size: 64,
        };
        let mut dev = VrooomDevice::create(null());
        let device = core::ptr::from_mut(&mut *dev).cast();
        let queue = core::ptr::from_mut(&mut *dev.queue).cast();
        let mut compiled = vrooom_jit::compile_compute_shader(NOOP, "main").unwrap();
        compiled.entry_fn = capture_dispatch_descriptors;
        let pipeline = PipelineState {
            compute: Some(Arc::new(compiled)),
            compute_is_descriptor_buffer: false,
            compute_db_immutable_samplers: core::array::from_fn(|_| None),
            graphics: None,
            graphics_library: None,
            captured_binary: Mutex::new(None),
        };
        let (slot, generation) = dev
            .pools
            .pipelines
            .lock()
            .unpoisoned()
            .insert(pipeline)
            .unwrap();
        let pipe = GenHandle::pack(HandleKind::Pipeline, slot, generation).into_raw_handle();
        unsafe {
            // Allocate an extended (>16) set and bind it in submit 1.
            let set = make_set(device, 16, 2, buffer);
            let set_h = GenHandle::from_raw_handle(set);
            let mut cb_pool = null_mut();
            let cp_info = sys::VkCommandPoolCreateInfo {
                sType: sys::VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                ..core::mem::zeroed()
            };
            assert_eq!(
                VrooomDriver::create_command_pool(device, &cp_info, null(), &mut cb_pool),
                sys::VK_SUCCESS
            );
            let alloc_info = sys::VkCommandBufferAllocateInfo {
                sType: sys::VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                commandPool: cb_pool,
                level: sys::VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                commandBufferCount: 2,
                ..core::mem::zeroed()
            };
            let mut cbs = [null_mut(); 2];
            assert_eq!(
                VrooomDriver::allocate_command_buffers(device, &alloc_info, cbs.as_mut_ptr()),
                sys::VK_SUCCESS
            );
            let begin = sys::VkCommandBufferBeginInfo {
                sType: sys::VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                ..core::mem::zeroed()
            };

            // CB 0 binds `set` at set 0 and dispatches.
            assert_eq!(
                VrooomDriver::begin_command_buffer(cbs[0], &begin),
                sys::VK_SUCCESS
            );
            VrooomDriver::cmd_bind_pipeline(cbs[0], sys::VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            let zeros = [0u32; 18];
            VrooomDriver::cmd_bind_descriptor_sets(
                cbs[0],
                sys::VK_PIPELINE_BIND_POINT_COMPUTE,
                null_mut(),
                0,
                1,
                &set,
                zeros.len() as u32,
                zeros.as_ptr(),
            );
            VrooomDriver::cmd_dispatch(cbs[0], 1, 1, 1);
            assert_eq!(VrooomDriver::end_command_buffer(cbs[0]), sys::VK_SUCCESS);

            // CB 1 does NOT bind any descriptor set and dispatches.
            assert_eq!(
                VrooomDriver::begin_command_buffer(cbs[1], &begin),
                sys::VK_SUCCESS
            );
            VrooomDriver::cmd_bind_pipeline(cbs[1], sys::VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            VrooomDriver::cmd_dispatch(cbs[1], 1, 1, 1);
            assert_eq!(VrooomDriver::end_command_buffer(cbs[1]), sys::VK_SUCCESS);

            let submit0 = sys::VkSubmitInfo {
                sType: sys::VK_STRUCTURE_TYPE_SUBMIT_INFO,
                commandBufferCount: 1,
                pCommandBuffers: &cbs[0],
                ..core::mem::zeroed()
            };
            assert_eq!(
                VrooomDriver::queue_submit(queue, 1, &submit0, null_mut()),
                sys::VK_SUCCESS
            );
            assert_eq!(VrooomDriver::queue_wait_idle(queue), sys::VK_SUCCESS);

            // After submit quiescence, `DescriptorSetExtStorage` must have strong_count == 1
            // so the next-frame update mutates in place instead of cloning the full bindless array.
            {
                let ds_slot = dev
                    .pools
                    .desc_sets
                    .get_ref_lockfree(set_h.slot(), set_h.generation())
                    .expect("set still live");
                let guard = ds_slot.inner.read().unpoisoned();
                let ext = guard.ext.as_ref().expect("extended set");
                assert_eq!(
                    Arc::strong_count(ext),
                    1,
                    "submit quiescence must drop StateRing Arc<DescriptorSetExtStorage> refs"
                );
            }

            // Submit CB 1 (which never bound set 0): must NOT inherit CB 0's stale bound set!
            let submit1 = sys::VkSubmitInfo {
                sType: sys::VK_STRUCTURE_TYPE_SUBMIT_INFO,
                commandBufferCount: 1,
                pCommandBuffers: &cbs[1],
                ..core::mem::zeroed()
            };
            assert_eq!(
                VrooomDriver::queue_submit(queue, 1, &submit1, null_mut()),
                sys::VK_SUCCESS
            );
            assert_eq!(VrooomDriver::queue_wait_idle(queue), sys::VK_SUCCESS);

            let captured = core::mem::take(&mut *CAPTURED_DISPATCHES.lock().unpoisoned());
            assert_eq!(captured.len(), 2);
            assert_eq!(captured[0].inline_ptrs[0][0], buffer.ptr);
            assert!(
                captured[1].inline_ptrs[0][0].is_null(),
                "primary CB 1 must not see stale bound_compute_sets from CB 0"
            );
            assert!(captured[1].ext_ptrs[0].is_empty());
        }
    }

    #[test]
    fn phase0_push_descriptor_snapshots_at_record_time_and_pins_layout_past_2048() {
        let _guard = DISPATCH_CAPTURE_LOCK.lock().unpoisoned();
        CAPTURED_DISPATCHES.lock().unpoisoned().clear();
        let mut dev = VrooomDevice::create(null());
        let device = core::ptr::from_mut(&mut *dev).cast();
        let queue = core::ptr::from_mut(&mut *dev.queue).cast();
        let mut compiled = vrooom_jit::compile_compute_shader(NOOP, "main").unwrap();
        compiled.entry_fn = capture_dispatch_descriptors;
        let pipeline = PipelineState {
            compute: Some(Arc::new(compiled)),
            compute_is_descriptor_buffer: false,
            compute_db_immutable_samplers: core::array::from_fn(|_| None),
            graphics: None,
            graphics_library: None,
            captured_binary: Mutex::new(None),
        };
        let (slot, generation) = dev
            .pools
            .pipelines
            .lock()
            .unpoisoned()
            .insert(pipeline)
            .unwrap();
        let pipe = GenHandle::pack(HandleKind::Pipeline, slot, generation).into_raw_handle();
        unsafe {
            // Allocate backing device memory + buffer.
            let mem_info = sys::VkMemoryAllocateInfo {
                sType: sys::VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                allocationSize: 256,
                memoryTypeIndex: 0,
                ..core::mem::zeroed()
            };
            let mut mem = null_mut();
            assert_eq!(
                VrooomDriver::allocate_memory(device, &mem_info, null(), &mut mem),
                sys::VK_SUCCESS
            );
            let buf_info = sys::VkBufferCreateInfo {
                sType: sys::VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                size: 256,
                usage: sys::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                ..core::mem::zeroed()
            };
            let mut buf = null_mut();
            assert_eq!(
                VrooomDriver::create_buffer(device, &buf_info, null(), &mut buf),
                sys::VK_SUCCESS
            );
            assert_eq!(
                VrooomDriver::bind_buffer_memory(device, buf, mem, 0),
                sys::VK_SUCCESS
            );
            let buf_ptr = {
                let bh = GenHandle::from_raw_handle(buf);
                dev.pools
                    .buffers
                    .get_ref_lockfree(bh.slot(), bh.generation())
                    .unwrap()
                    .bound_ptr
            };
            assert!(!buf_ptr.is_null());

            // Create a push descriptor layout with a sparse binding (binding 25 >= 16 -> remapped to dense slot 0).
            let dsl_binding = sys::VkDescriptorSetLayoutBinding {
                binding: 25,
                descriptorType: sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptorCount: 1,
                stageFlags: sys::VK_SHADER_STAGE_COMPUTE_BIT,
                pImmutableSamplers: null(),
            };
            let dsl_info = sys::VkDescriptorSetLayoutCreateInfo {
                sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                flags: sys::VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT,
                bindingCount: 1,
                pBindings: &dsl_binding,
                ..core::mem::zeroed()
            };
            let mut dsl = null_mut();
            assert_eq!(
                VrooomDriver::create_descriptor_set_layout(device, &dsl_info, null(), &mut dsl),
                sys::VK_SUCCESS
            );
            let pl_info = sys::VkPipelineLayoutCreateInfo {
                sType: sys::VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                setLayoutCount: 1,
                pSetLayouts: &dsl,
                ..core::mem::zeroed()
            };
            let mut pl = null_mut();
            assert_eq!(
                VrooomDriver::create_pipeline_layout(device, &pl_info, null(), &mut pl),
                sys::VK_SUCCESS
            );

            let mut cb_pool = null_mut();
            let cp_info = sys::VkCommandPoolCreateInfo {
                sType: sys::VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                ..core::mem::zeroed()
            };
            assert_eq!(
                VrooomDriver::create_command_pool(device, &cp_info, null(), &mut cb_pool),
                sys::VK_SUCCESS
            );
            let alloc_info = sys::VkCommandBufferAllocateInfo {
                sType: sys::VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                commandPool: cb_pool,
                level: sys::VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                commandBufferCount: 1,
                ..core::mem::zeroed()
            };
            let mut cb = null_mut();
            assert_eq!(
                VrooomDriver::allocate_command_buffers(device, &alloc_info, &mut cb),
                sys::VK_SUCCESS
            );
            let begin = sys::VkCommandBufferBeginInfo {
                sType: sys::VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                ..core::mem::zeroed()
            };
            assert_eq!(
                VrooomDriver::begin_command_buffer(cb, &begin),
                sys::VK_SUCCESS
            );
            VrooomDriver::cmd_bind_pipeline(cb, sys::VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            let dbi = sys::VkDescriptorBufferInfo {
                buffer: buf,
                offset: 64,
                range: 128,
            };
            let write = sys::VkWriteDescriptorSet {
                sType: sys::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                dstBinding: 25,
                dstArrayElement: 0,
                descriptorCount: 1,
                descriptorType: sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                pBufferInfo: &dbi,
                ..core::mem::zeroed()
            };
            VrooomDriver::cmd_push_descriptor_set(
                cb,
                sys::VK_PIPELINE_BIND_POINT_COMPUTE,
                pl,
                0,
                1,
                &write,
            );
            VrooomDriver::cmd_dispatch(cb, 1, 1, 1);
            assert_eq!(VrooomDriver::end_command_buffer(cb), sys::VK_SUCCESS);

            // Destroy the VkBuffer, VkPipelineLayout, and VkDescriptorSetLayout AND create/destroy
            // >2,100 unrelated layouts BEFORE submitting — record-time snapshot & CB-pinned layout
            // must survive intact without touching slab handles or evicting the layout!
            VrooomDriver::destroy_buffer(device, buf, null());
            VrooomDriver::destroy_pipeline_layout(device, pl, null());
            VrooomDriver::destroy_descriptor_set_layout(device, dsl, null());
            for _ in 0..2100 {
                let mut tmp = null_mut();
                assert_eq!(
                    VrooomDriver::create_descriptor_set_layout(device, &dsl_info, null(), &mut tmp),
                    sys::VK_SUCCESS
                );
                VrooomDriver::destroy_descriptor_set_layout(device, tmp, null());
            }

            let submit = sys::VkSubmitInfo {
                sType: sys::VK_STRUCTURE_TYPE_SUBMIT_INFO,
                commandBufferCount: 1,
                pCommandBuffers: &cb,
                ..core::mem::zeroed()
            };
            assert_eq!(
                VrooomDriver::queue_submit(queue, 1, &submit, null_mut()),
                sys::VK_SUCCESS
            );
            assert_eq!(VrooomDriver::queue_wait_idle(queue), sys::VK_SUCCESS);

            let captured = core::mem::take(&mut *CAPTURED_DISPATCHES.lock().unpoisoned());
            assert_eq!(captured.len(), 1);
            // Binding 5 remaps to dense slot 0 via the CB-pinned sparse layout; offset 64 survived
            // `vkDestroyBuffer` because the descriptor was resolved at record time.
            assert_eq!(captured[0].inline_ptrs[0][0], buf_ptr.add(64));

            // Under `--features hardened`, freeing backing memory before re-submitting the same CB
            // must trigger `mem_free_epoch` revalidation and zero out the stale device pointer.
            #[cfg(feature = "hardened")]
            {
                VrooomDriver::free_memory(device, mem, null());
                assert_eq!(
                    VrooomDriver::queue_submit(queue, 1, &submit, null_mut()),
                    sys::VK_SUCCESS
                );
                assert_eq!(VrooomDriver::queue_wait_idle(queue), sys::VK_SUCCESS);
                let captured2 = core::mem::take(&mut *CAPTURED_DISPATCHES.lock().unpoisoned());
                assert_eq!(captured2.len(), 1);
                assert!(
                    captured2[0].inline_ptrs[0][0].is_null(),
                    "hardened mem_free_epoch must zero freed push-descriptor buffer pointers"
                );
            }
            #[cfg(not(feature = "hardened"))]
            VrooomDriver::free_memory(device, mem, null());
        }
    }
}
