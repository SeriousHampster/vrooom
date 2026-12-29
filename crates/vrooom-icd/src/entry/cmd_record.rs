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

//! Command pools, command buffers, and primary `vkCmd*` binary token recording.

use crate::device::DevicePools;
use crate::*;
use vrooom_cmd::{
    CmdDrawMultiPayload, CmdMultiDrawEntry, PushAccelPayload, PushBufferPayload,
    PushWriteRecordHeader, MAX_MULTI_DRAW_COUNT, MULTI_DRAW_TOKEN_MAX, PUSH_FLAG_HAS_IMAGE,
    PUSH_FLAG_HAS_SAMPLER, PUSH_WRITE_ACCEL_STRUCT, PUSH_WRITE_BUFFER,
    PUSH_WRITE_COMBINED_IMAGE_SAMPLER, PUSH_WRITE_IMAGE, PUSH_WRITE_INLINE_UBO, PUSH_WRITE_SAMPLER,
};

/// Chunked encoder for record-time resolved `CmdOpcode::PushDescriptorSet` payloads.
/// Uses a 4 KiB stack buffer for typical push-descriptor calls (zero heap allocation)
/// and flushes into separate `PushDescriptorSet` tokens before exceeding 32 KiB so
/// arbitrarily large push-descriptor batches never overflow `TokenChunk::USABLE_SLAB_BYTES`.
struct PushDescRecordBuf<'a> {
    cb: &'a mut VrooomCommandBuffer,
    bind_point: u32,
    set: u32,
    layout_ptr: u64,
    layout_id: u64,
    record_mem_free_epoch: u64,
    stack: core::mem::MaybeUninit<[u8; 4096]>,
    stack_len: usize,
    heap: Vec<u8>,
    entry_count: u32,
    emitted_any: bool,
}

impl<'a> PushDescRecordBuf<'a> {
    const FLUSH_THRESHOLD: usize = 32 * 1024;

    fn new(
        cb: &'a mut VrooomCommandBuffer,
        bind_point: u32,
        set: u32,
        layout_ptr: u64,
        layout_id: u64,
        record_mem_free_epoch: u64,
    ) -> Self {
        Self {
            cb,
            bind_point,
            set,
            layout_ptr,
            layout_id,
            record_mem_free_epoch,
            stack: core::mem::MaybeUninit::uninit(),
            stack_len: 0,
            heap: Vec::new(),
            entry_count: 0,
            emitted_any: false,
        }
    }

    #[inline]
    fn current_len(&self) -> usize {
        if self.heap.is_empty() {
            self.stack_len
        } else {
            self.heap.len()
        }
    }

    fn flush(&mut self) {
        let hdr = CmdPushDescriptorSetHeader {
            bind_point: self.bind_point,
            set: self.set,
            layout_ptr: self.layout_ptr,
            layout_id: self.layout_id,
            record_mem_free_epoch: self.record_mem_free_epoch,
            entry_count: self.entry_count,
            _pad: 0,
        };
        let bytes: &[u8] = if self.heap.is_empty() {
            // SAFETY: `self.stack[..self.stack_len]` was initialized by `append_bytes`.
            unsafe { core::slice::from_raw_parts(self.stack.as_ptr().cast::<u8>(), self.stack_len) }
        } else {
            &self.heap
        };
        let _ = self
            .cb
            .tokens
            .push_pod_with_bytes(CmdOpcode::PushDescriptorSet, 0, &hdr, bytes);
        self.stack_len = 0;
        self.heap.clear();
        self.entry_count = 0;
        self.emitted_any = true;
    }

    fn append_bytes(&mut self, bytes: &[u8]) -> bool {
        if self.heap.is_empty() && self.stack_len + bytes.len() <= 4096 {
            unsafe {
                core::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    self.stack.as_mut_ptr().cast::<u8>().add(self.stack_len),
                    bytes.len(),
                );
            }
            self.stack_len += bytes.len();
            return true;
        }
        if self.heap.is_empty() {
            let cap = (self.stack_len + bytes.len()).max(4096 * 2);
            if self.heap.try_reserve(cap).is_err() {
                self.cb.tokens.oom_or_overflow = true;
                return false;
            }
            // SAFETY: `self.stack[..self.stack_len]` was initialized by prior `append_bytes`.
            let init = unsafe {
                core::slice::from_raw_parts(self.stack.as_ptr().cast::<u8>(), self.stack_len)
            };
            self.heap.extend_from_slice(init);
            self.stack_len = 0;
        } else if self.heap.try_reserve(bytes.len()).is_err() {
            self.cb.tokens.oom_or_overflow = true;
            return false;
        }
        self.heap.extend_from_slice(bytes);
        true
    }

    fn push_record_parts(
        &mut self,
        kind: u8,
        flags: u8,
        dst_binding: u32,
        dst_array_elem: u32,
        part_a: &[u8],
        part_b: &[u8],
    ) -> bool {
        let Some(byte_len) = part_a.len().checked_add(part_b.len()) else {
            self.cb.tokens.oom_or_overflow = true;
            return false;
        };
        let Ok(byte_len_u32) = u32::try_from(byte_len) else {
            self.cb.tokens.oom_or_overflow = true;
            return false;
        };
        let padded_len = (byte_len.saturating_add(7)) & !7;
        let pad_bytes = padded_len - byte_len;
        let rec_total = core::mem::size_of::<PushWriteRecordHeader>() + padded_len;
        if self.entry_count > 0 && self.current_len() + rec_total > Self::FLUSH_THRESHOLD {
            self.flush();
        }
        let rec = PushWriteRecordHeader {
            kind,
            flags,
            _pad: 0,
            dst_binding,
            dst_array_elem,
            byte_len: byte_len_u32,
        };
        let rec_bytes = unsafe {
            core::slice::from_raw_parts(
                &rec as *const PushWriteRecordHeader as *const u8,
                core::mem::size_of::<PushWriteRecordHeader>(),
            )
        };
        if !self.append_bytes(rec_bytes) {
            return false;
        }
        if !part_a.is_empty() && !self.append_bytes(part_a) {
            return false;
        }
        if !part_b.is_empty() && !self.append_bytes(part_b) {
            return false;
        }
        if pad_bytes > 0 {
            static ZEROS: [u8; 8] = [0u8; 8];
            if !self.append_bytes(&ZEROS[..pad_bytes]) {
                return false;
            }
        }
        self.entry_count = self.entry_count.saturating_add(1);
        true
    }

    fn finish(mut self) {
        if self.entry_count > 0 || !self.emitted_any {
            self.flush();
        }
    }
}

#[inline]
unsafe fn pod_as_bytes<T>(val: &T) -> &[u8] {
    core::slice::from_raw_parts(val as *const T as *const u8, core::mem::size_of::<T>())
}

unsafe fn resolve_push_buffer(
    pools: &DevicePools,
    bi: &sys::VkDescriptorBufferInfo,
) -> PushBufferPayload {
    if !bi.buffer.is_null() {
        let buf_h = GenHandle::from_raw_handle(bi.buffer);
        if buf_h.matches_kind(HandleKind::Buffer) {
            if let Some(buf) = pools
                .buffers
                .get_ref_lockfree(buf_h.slot(), buf_h.generation())
            {
                if !buf.bound_ptr.is_null() && bi.offset <= buf.bound_size {
                    let avail = buf.bound_size - bi.offset;
                    let whole = bi.range == u64::MAX;
                    let size = if whole { avail } else { bi.range.min(avail) };
                    return PushBufferPayload {
                        ptr: buf.bound_ptr.add(bi.offset as usize) as u64,
                        size,
                        avail,
                        whole: u8::from(whole),
                        _pad: [0; 7],
                    };
                }
            }
        }
    }
    PushBufferPayload {
        ptr: 0,
        size: 0,
        avail: 0,
        whole: 0,
        _pad: [0; 7],
    }
}

unsafe fn resolve_push_image(
    pools: &DevicePools,
    image_view: sys::VkImageView,
) -> Option<DescriptorImageBinding> {
    if image_view.is_null() {
        return None;
    }
    let vh = GenHandle::from_raw_handle(image_view);
    if !vh.matches_kind(HandleKind::ImageView) {
        return None;
    }
    let view = pools
        .image_views
        .get_ref_lockfree(vh.slot(), vh.generation())?;
    if let Some(ref binding) = view.cached_desc_binding {
        return Some(*binding);
    }
    let imgs = pools.images.lock().unpoisoned();
    let img = imgs.get(view.image.slot(), view.image.generation())?;
    Some(img.to_descriptor_binding(view))
}

unsafe fn resolve_push_sampler(
    pools: &DevicePools,
    sampler: sys::VkSampler,
) -> Option<DescriptorSamplerBinding> {
    if sampler.is_null() {
        return None;
    }
    let sh = GenHandle::from_raw_handle(sampler);
    if !sh.matches_kind(HandleKind::Sampler) {
        return None;
    }
    pools
        .samplers
        .get_ref_lockfree(sh.slot(), sh.generation())
        .map(|s| s.0)
}

unsafe fn resolve_push_buffer_view(
    pools: &DevicePools,
    buffer_view: sys::VkBufferView,
) -> Option<DescriptorImageBinding> {
    if buffer_view.is_null() {
        return None;
    }
    let bvh = GenHandle::from_raw_handle(buffer_view);
    if !bvh.matches_kind(HandleKind::BufferView) {
        return None;
    }
    let bv = pools
        .buffer_views
        .get_ref_lockfree(bvh.slot(), bvh.generation())?;
    if let Some(ref binding) = bv.cached_desc_binding {
        return Some(*binding);
    }
    let buf = pools
        .buffers
        .get_ref_lockfree(bv.buffer.slot(), bv.buffer.generation())?;
    Some(bv.to_descriptor_binding(buf))
}

unsafe fn resolve_push_accel(
    pools: &DevicePools,
    raw_as: sys::VkAccelerationStructureKHR,
) -> PushAccelPayload {
    if !raw_as.is_null() {
        let ash = GenHandle::from_raw_handle(raw_as);
        if ash.matches_kind(HandleKind::AccelerationStructureKHR) {
            let accel_structs = pools.accel_structs.lock().unpoisoned();
            if let Some(a) = accel_structs.get(ash.slot(), ash.generation()) {
                let (ptr, size) = resolve_as_ptr_size_lockfree(pools, a);
                return PushAccelPayload {
                    ptr: ptr as u64,
                    size,
                };
            }
        }
    }
    PushAccelPayload { ptr: 0, size: 0 }
}

// A bind token carries at most one set's dynamic offsets:
// `CmdBindDescriptorSetsPayload::dynamic_offsets` is `[u32; 32]`.
const _: () = assert!(MAX_DYNAMIC_BUFFERS_PER_SET <= 32);

/// Bytes from the first info struct to the end of the last one, or `None` if no allocation can
/// be that large.
fn multi_draw_span(draw_count: u32, stride: u32, info_size: usize) -> Option<usize> {
    (draw_count.saturating_sub(1) as usize)
        .checked_mul(stride as usize)?
        .checked_add(info_size)
        .filter(|&span| span <= isize::MAX as usize)
}

impl VrooomDriver {
    // ------------------------------------------------------------------------
    // Command Pools, Command Buffers & Binary Token Recording
    // ------------------------------------------------------------------------

    pub(crate) unsafe fn create_command_pool(
        device: sys::VkDevice,
        p_create_info: *const sys::VkCommandPoolCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_command_pool: *mut sys::VkCommandPool,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_command_pool.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_create_info;
        let mut pools = dev.pools.command_pools.lock().unpoisoned();
        let Some((slot, gen)) = pools.insert(CommandPoolState {
            queue_family_index: info.queueFamilyIndex,
            flags: info.flags,
            allocated_cbs: Vec::new(),
        }) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_command_pool = GenHandle::pack(HandleKind::CommandPool, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn destroy_command_pool(
        device: sys::VkDevice,
        command_pool: sys::VkCommandPool,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || command_pool.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(command_pool);
        dev.pools
            .remove_object_name(sys::VK_OBJECT_TYPE_COMMAND_POOL, h.0);
        if h.matches_kind(HandleKind::CommandPool) {
            let removed = dev
                .pools
                .command_pools
                .lock()
                .unpoisoned()
                .remove(h.slot(), h.generation());
            if let Some(pool) = removed {
                // Ensure no command buffer from this pool is still executing on CP before drop.
                for &addr in &pool.allocated_cbs {
                    if addr != 0 {
                        let cb = &*(addr as *const VrooomCommandBuffer);
                        if cb.level == sys::VK_COMMAND_BUFFER_LEVEL_SECONDARY {
                            dev.cp_shared.wait_cp_idle();
                            break;
                        }
                        dev.cp_shared
                            .wait_until_seq(cb.last_submit_seq.load(Ordering::Acquire));
                    }
                }
                // Per Vulkan spec, destroying a command pool frees all command buffers
                // allocated from it.
                for addr in pool.allocated_cbs {
                    if addr != 0 {
                        dev.pools
                            .remove_object_name(sys::VK_OBJECT_TYPE_COMMAND_BUFFER, addr as u64);
                        drop(Box::from_raw(addr as *mut VrooomCommandBuffer));
                    }
                }
            }
        }
    }

    pub(crate) unsafe fn reset_command_pool(
        device: sys::VkDevice,
        command_pool: sys::VkCommandPool,
        _flags: sys::VkCommandPoolResetFlags,
    ) -> sys::VkResult {
        if device.is_null() || command_pool.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(command_pool);
        if h.matches_kind(HandleKind::CommandPool) {
            let addrs: Vec<usize> = {
                let pools = dev.pools.command_pools.lock().unpoisoned();
                pools
                    .get(h.slot(), h.generation())
                    .map(|p| p.allocated_cbs.clone())
                    .unwrap_or_default()
            };
            for addr in addrs {
                if addr != 0 {
                    let cb = &mut *(addr as *mut VrooomCommandBuffer);
                    if cb.level == sys::VK_COMMAND_BUFFER_LEVEL_SECONDARY {
                        dev.cp_shared.wait_cp_idle();
                    } else {
                        dev.cp_shared
                            .wait_until_seq(cb.last_submit_seq.load(Ordering::Acquire));
                    }
                    cb.tokens.reset();
                    cb.as_jobs.clear();
                    cb.secondary_snapshot = None;
                    cb.kept_secondaries.clear();
                    cb.kept_push_layouts.clear();
                    cb.recording = false;
                }
            }
        }
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn trim_command_pool(
        _device: sys::VkDevice,
        _command_pool: sys::VkCommandPool,
        _flags: sys::VkCommandPoolTrimFlags,
    ) {
        // Explicit Vulkan 1.1 core no-op: VROOOM recycles command token chunks directly on reset.
    }

    pub(crate) unsafe fn allocate_command_buffers(
        device: sys::VkDevice,
        p_allocate_info: *const sys::VkCommandBufferAllocateInfo,
        p_command_buffers: *mut sys::VkCommandBuffer,
    ) -> sys::VkResult {
        if device.is_null() || p_allocate_info.is_null() || p_command_buffers.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_allocate_info;
        let pool_h = GenHandle::from_raw_handle(info.commandPool);
        let count = info.commandBufferCount as usize;
        let mut newly_alloc: Vec<*mut VrooomCommandBuffer> = Vec::new();
        if newly_alloc.try_reserve(count).is_err() {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        for _ in 0..count {
            let Some(tokens) = TokenChunk::try_new_with_dispatch(
                &crate::device::CP_DISPATCH_TABLE,
                crate::device::CP_END_SLAB_FN,
            ) else {
                for ptr in newly_alloc {
                    drop(Box::from_raw(ptr));
                }
                return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
            };
            let cb = Box::new(VrooomCommandBuffer {
                header: DispatchableHeader::new(),
                device: device as *mut VrooomDevice,
                pool_handle: pool_h,
                level: info.level,
                recording: false,
                last_submit_seq: core::sync::atomic::AtomicU64::new(0),
                tokens,
                as_jobs: Vec::new(),
                secondary_snapshot: None,
                kept_secondaries: Vec::new(),
                kept_push_layouts: Vec::new(),
            });
            newly_alloc.push(Box::into_raw(cb));
        }
        if pool_h.matches_kind(HandleKind::CommandPool) {
            let mut pools = dev.pools.command_pools.lock().unpoisoned();
            if let Some(pool) = pools.get_mut(pool_h.slot(), pool_h.generation()) {
                if pool.allocated_cbs.try_reserve(newly_alloc.len()).is_err() {
                    drop(pools);
                    for ptr in newly_alloc {
                        drop(Box::from_raw(ptr));
                    }
                    return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
                }
                for &ptr in &newly_alloc {
                    pool.allocated_cbs.push(ptr as usize);
                }
            }
        }
        for (i, ptr) in newly_alloc.into_iter().enumerate() {
            *p_command_buffers.add(i) = ptr as sys::VkCommandBuffer;
        }
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn free_command_buffers(
        device: sys::VkDevice,
        command_pool: sys::VkCommandPool,
        command_buffer_count: u32,
        p_command_buffers: *const sys::VkCommandBuffer,
    ) {
        if p_command_buffers.is_null() {
            return;
        }
        if !device.is_null() && !command_pool.is_null() {
            let dev = &*(device as *const VrooomDevice);
            let pool_h = GenHandle::from_raw_handle(command_pool);
            if pool_h.matches_kind(HandleKind::CommandPool) {
                let mut pools = dev.pools.command_pools.lock().unpoisoned();
                if let Some(pool) = pools.get_mut(pool_h.slot(), pool_h.generation()) {
                    for i in 0..command_buffer_count as usize {
                        let ptr = *p_command_buffers.add(i);
                        if !ptr.is_null() {
                            let addr = ptr as usize;
                            if let Some(pos) = pool.allocated_cbs.iter().position(|&x| x == addr) {
                                pool.allocated_cbs.swap_remove(pos);
                            }
                        }
                    }
                }
            }
        }
        for i in 0..command_buffer_count as usize {
            let ptr = *p_command_buffers.add(i);
            if !ptr.is_null() {
                let cb = &*(ptr as *const VrooomCommandBuffer);
                if !cb.device.is_null() {
                    let dev = &*cb.device;
                    dev.pools
                        .remove_object_name(sys::VK_OBJECT_TYPE_COMMAND_BUFFER, ptr as u64);
                    if cb.level == sys::VK_COMMAND_BUFFER_LEVEL_SECONDARY {
                        dev.cp_shared.wait_cp_idle();
                    } else {
                        dev.cp_shared
                            .wait_until_seq(cb.last_submit_seq.load(Ordering::Acquire));
                    }
                }
                drop(Box::from_raw(ptr as *mut VrooomCommandBuffer));
            }
        }
    }

    pub(crate) unsafe fn reset_command_buffer(
        command_buffer: sys::VkCommandBuffer,
        _flags: sys::VkCommandBufferResetFlags,
    ) -> sys::VkResult {
        if command_buffer.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        if !cb.device.is_null() {
            let dev = &*cb.device;
            if cb.level == sys::VK_COMMAND_BUFFER_LEVEL_SECONDARY {
                dev.cp_shared.wait_cp_idle();
            } else {
                dev.cp_shared
                    .wait_until_seq(cb.last_submit_seq.load(Ordering::Acquire));
            }
        }
        cb.tokens.reset();
        cb.as_jobs.clear();
        cb.secondary_snapshot = None;
        cb.kept_secondaries.clear();
        cb.kept_push_layouts.clear();
        cb.recording = false;
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn begin_command_buffer(
        command_buffer: sys::VkCommandBuffer,
        _p_begin_info: *const sys::VkCommandBufferBeginInfo,
    ) -> sys::VkResult {
        if command_buffer.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        if !cb.device.is_null() {
            let dev = &*cb.device;
            if cb.level == sys::VK_COMMAND_BUFFER_LEVEL_SECONDARY {
                dev.cp_shared.wait_cp_idle();
            } else {
                dev.cp_shared
                    .wait_until_seq(cb.last_submit_seq.load(Ordering::Acquire));
            }
        }
        cb.tokens.reset();
        cb.as_jobs.clear();
        cb.secondary_snapshot = None;
        cb.kept_secondaries.clear();
        cb.kept_push_layouts.clear();
        cb.recording = true;
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn end_command_buffer(command_buffer: sys::VkCommandBuffer) -> sys::VkResult {
        if command_buffer.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        cb.recording = false;
        if cb.tokens.oom_or_overflow {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        if cb.level == sys::VK_COMMAND_BUFFER_LEVEL_SECONDARY {
            let Some(snap) = cb.tokens.try_clone_active() else {
                return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
            };
            cb.secondary_snapshot = Some(Arc::new(snap));
        }
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn cmd_bind_pipeline(
        command_buffer: sys::VkCommandBuffer,
        pipeline_bind_point: sys::VkPipelineBindPoint,
        pipeline: sys::VkPipeline,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::BindPipeline,
            0,
            &CmdBindPipelinePayload {
                bind_point: pipeline_bind_point as u32,
                pipeline_handle: GenHandle::from_raw_handle(pipeline).0,
            },
        );
    }

    pub(crate) unsafe fn cmd_bind_descriptor_sets(
        command_buffer: sys::VkCommandBuffer,
        pipeline_bind_point: sys::VkPipelineBindPoint,
        _layout: sys::VkPipelineLayout,
        first_set: u32,
        descriptor_set_count: u32,
        p_descriptor_sets: *const sys::VkDescriptorSet,
        dynamic_offset_count: u32,
        p_dynamic_offsets: *const u32,
    ) {
        if command_buffer.is_null() || p_descriptor_sets.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        // Clamp to the slots remaining after `first_set` (saturating, so a huge
        // `first_set` binds nothing instead of overflowing `first_set + i`).
        let set_count =
            descriptor_set_count.min((MAX_DESCRIPTOR_SETS as u32).saturating_sub(first_set));
        if set_count == 0 {
            return;
        }
        let total_dyn = if p_dynamic_offsets.is_null() {
            0
        } else {
            dynamic_offset_count as usize
        };
        if total_dyn <= MAX_DYNAMIC_BUFFERS_PER_SET {
            // Common path: one token, exactly as before. A token carries at most
            // MAX_DYNAMIC_BUFFERS_PER_SET offsets (one full set's worth).
            let mut payload = CmdBindDescriptorSetsPayload {
                bind_point: pipeline_bind_point as u32,
                first_set,
                set_count,
                dynamic_offset_count: total_dyn as u32,
                sets: [0; 8],
                dynamic_offsets: [0; 32],
            };
            for i in 0..set_count as usize {
                payload.sets[i] = GenHandle::from_raw_handle(*p_descriptor_sets.add(i)).0;
            }
            for i in 0..total_dyn {
                payload.dynamic_offsets[i] = *p_dynamic_offsets.add(i);
            }
            let _ = cb
                .tokens
                .push_pod(CmdOpcode::BindDescriptorSets, 0, &payload);
            return;
        }
        // More offsets than one token holds (valid up to 8 sets x 32 = 256): split
        // into one token per set, slicing pDynamicOffsets by each set's dynamic
        // descriptor count in binding order. VK_NULL_HANDLE entries (valid with
        // VK_EXT_graphics_pipeline_library / VK_KHR_maintenance6), unknown sets,
        // and wrong-kind handles consume no offsets, matching the single-token
        // path in `exec_bind_descriptor_sets`. Pre-read every count under one
        // pool lock instead of locking once per set.
        let mut dyn_counts = [0usize; MAX_DESCRIPTOR_SETS];
        if !cb.device.is_null() {
            let dev = &*cb.device;
            #[cfg(feature = "hardened")]
            let _host_slab_guard = dev.pools.hardened_host_read_lock.read().unpoisoned();
            for (i, dc) in dyn_counts.iter_mut().take(set_count as usize).enumerate() {
                let set_h = GenHandle::from_raw_handle(*p_descriptor_sets.add(i));
                if set_h.matches_kind(HandleKind::DescriptorSet) {
                    if let Some(slot) = dev
                        .pools
                        .desc_sets
                        .get_ref_lockfree(set_h.slot(), set_h.generation())
                    {
                        *dc = (slot.inner.read().unpoisoned().dynamic_count as usize)
                            .min(MAX_DYNAMIC_BUFFERS_PER_SET);
                    }
                }
            }
        }
        let mut cursor = 0usize;
        for i in 0..set_count as usize {
            let set_h = GenHandle::from_raw_handle(*p_descriptor_sets.add(i));
            let dc = dyn_counts[i];
            let take = dc.min(total_dyn.saturating_sub(cursor));
            let mut payload = CmdBindDescriptorSetsPayload {
                bind_point: pipeline_bind_point as u32,
                first_set: first_set + i as u32,
                set_count: 1,
                dynamic_offset_count: take as u32,
                sets: [0; 8],
                dynamic_offsets: [0; 32],
            };
            payload.sets[0] = set_h.0;
            for k in 0..take {
                payload.dynamic_offsets[k] = *p_dynamic_offsets.add(cursor + k);
            }
            let _ = cb
                .tokens
                .push_pod(CmdOpcode::BindDescriptorSets, 0, &payload);
            cursor = cursor.saturating_add(dc);
        }
    }

    pub(crate) unsafe fn cmd_push_constants(
        command_buffer: sys::VkCommandBuffer,
        _layout: sys::VkPipelineLayout,
        stage_flags: sys::VkShaderStageFlags,
        offset: u32,
        size: u32,
        p_values: *const c_void,
    ) {
        if command_buffer.is_null() || p_values.is_null() || size == 0 {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let copy_len = (size as usize).min(MAX_PUSH_CONSTANT_BYTES);
        let mut payload = CmdPushConstantsPayload {
            stage_flags,
            offset,
            size: copy_len as u32,
            data: [0u8; 256],
        };
        core::ptr::copy_nonoverlapping(p_values as *const u8, payload.data.as_mut_ptr(), copy_len);
        let _ = cb.tokens.push_pod(CmdOpcode::PushConstants, 0, &payload);
    }

    pub(crate) unsafe fn cmd_bind_descriptor_sets2(
        command_buffer: sys::VkCommandBuffer,
        p_bind_descriptor_sets_info: *const sys::VkBindDescriptorSetsInfo,
    ) {
        if command_buffer.is_null() || p_bind_descriptor_sets_info.is_null() {
            return;
        }
        let info = &*p_bind_descriptor_sets_info;
        let is_gfx = (info.stageFlags & sys::VK_SHADER_STAGE_ALL_GRAPHICS) != 0
            || info.stageFlags == sys::VK_SHADER_STAGE_ALL;
        let is_comp = (info.stageFlags & sys::VK_SHADER_STAGE_COMPUTE_BIT) != 0
            || info.stageFlags == sys::VK_SHADER_STAGE_ALL;
        if is_gfx {
            Self::cmd_bind_descriptor_sets(
                command_buffer,
                sys::VK_PIPELINE_BIND_POINT_GRAPHICS,
                info.layout,
                info.firstSet,
                info.descriptorSetCount,
                info.pDescriptorSets,
                info.dynamicOffsetCount,
                info.pDynamicOffsets,
            );
        }
        if is_comp {
            Self::cmd_bind_descriptor_sets(
                command_buffer,
                sys::VK_PIPELINE_BIND_POINT_COMPUTE,
                info.layout,
                info.firstSet,
                info.descriptorSetCount,
                info.pDescriptorSets,
                info.dynamicOffsetCount,
                info.pDynamicOffsets,
            );
        }
    }

    pub(crate) unsafe fn cmd_bind_descriptor_buffers_ext(
        command_buffer: sys::VkCommandBuffer,
        buffer_count: u32,
        p_binding_infos: *const sys::VkDescriptorBufferBindingInfoEXT,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let cnt = (buffer_count as usize).min(8);
        let mut payload = vrooom_cmd::CmdBindDescriptorBuffersPayload {
            count: cnt as u32,
            _pad: 0,
            addrs: [0; 8],
        };
        if let Some(infos) = checked_raw_slice(p_binding_infos, cnt) {
            for (i, bi) in infos.iter().enumerate() {
                payload.addrs[i] = bi.address;
            }
        }
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::BindDescriptorBuffersEXT, 0, &payload);
    }

    pub(crate) unsafe fn cmd_set_descriptor_buffer_offsets_ext(
        command_buffer: sys::VkCommandBuffer,
        pipeline_bind_point: sys::VkPipelineBindPoint,
        _layout: sys::VkPipelineLayout,
        first_set: u32,
        set_count: u32,
        p_buffer_indices: *const u32,
        p_offsets: *const sys::VkDeviceSize,
    ) {
        if command_buffer.is_null()
            || set_count == 0
            || p_buffer_indices.is_null()
            || p_offsets.is_null()
            || (first_set as usize) >= MAX_DESCRIPTOR_SETS
        {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let cnt = (set_count as usize).min(MAX_DESCRIPTOR_SETS.saturating_sub(first_set as usize));
        let (Some(indices), Some(offsets)) = (
            checked_raw_slice(p_buffer_indices, cnt),
            checked_raw_slice(p_offsets, cnt),
        ) else {
            return;
        };
        let mut payload = vrooom_cmd::CmdSetDescriptorBufferOffsetsPayload {
            bind_point: pipeline_bind_point as u32,
            first_set,
            set_count: cnt as u32,
            _pad: 0,
            buffer_indices: [0; 8],
            offsets: [0; 8],
        };
        payload.buffer_indices[..cnt].copy_from_slice(indices);
        payload.offsets[..cnt].copy_from_slice(offsets);
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::SetDescriptorBufferOffsetsEXT, 0, &payload);
    }

    pub(crate) unsafe fn cmd_set_descriptor_buffer_offsets2_ext(
        command_buffer: sys::VkCommandBuffer,
        p_set_descriptor_buffer_offsets_info: *const sys::VkSetDescriptorBufferOffsetsInfoEXT,
    ) {
        if command_buffer.is_null() || p_set_descriptor_buffer_offsets_info.is_null() {
            return;
        }
        let info = &*p_set_descriptor_buffer_offsets_info;
        let is_gfx = (info.stageFlags & sys::VK_SHADER_STAGE_ALL_GRAPHICS) != 0
            || info.stageFlags == sys::VK_SHADER_STAGE_ALL;
        let is_comp = (info.stageFlags & sys::VK_SHADER_STAGE_COMPUTE_BIT) != 0
            || info.stageFlags == sys::VK_SHADER_STAGE_ALL;
        if is_gfx {
            Self::cmd_set_descriptor_buffer_offsets_ext(
                command_buffer,
                sys::VK_PIPELINE_BIND_POINT_GRAPHICS,
                info.layout,
                info.firstSet,
                info.setCount,
                info.pBufferIndices,
                info.pOffsets,
            );
        }
        if is_comp {
            Self::cmd_set_descriptor_buffer_offsets_ext(
                command_buffer,
                sys::VK_PIPELINE_BIND_POINT_COMPUTE,
                info.layout,
                info.firstSet,
                info.setCount,
                info.pBufferIndices,
                info.pOffsets,
            );
        }
    }

    pub(crate) unsafe fn cmd_bind_descriptor_buffer_embedded_samplers_ext(
        command_buffer: sys::VkCommandBuffer,
        pipeline_bind_point: sys::VkPipelineBindPoint,
        layout: sys::VkPipelineLayout,
        set: u32,
    ) {
        if command_buffer.is_null() || layout.is_null() || (set as usize) >= MAX_DESCRIPTOR_SETS {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        if cb.device.is_null() {
            return;
        }
        let dev = &*cb.device;
        let lh = GenHandle::from_raw_handle(layout);
        let dsl_opt = if lh.matches_kind(HandleKind::PipelineLayout) {
            let pls = dev.pools.pipeline_layouts.lock().unpoisoned();
            pls.get(lh.slot(), lh.generation())
                .and_then(|pl| pl.set_layouts[set as usize].clone())
        } else {
            None
        };
        let Some(dsl_arc) = dsl_opt else {
            return;
        };
        let Some(layout_ptr) = cb.retain_push_layout(&dsl_arc) else {
            cb.tokens.oom_or_overflow = true;
            return;
        };
        let payload = vrooom_cmd::CmdBindDescriptorBufferEmbeddedSamplersPayload {
            bind_point: pipeline_bind_point as u32,
            set,
            layout_ptr,
        };
        let _ = cb.tokens.push_pod(
            CmdOpcode::BindDescriptorBufferEmbeddedSamplersEXT,
            0,
            &payload,
        );
    }

    pub(crate) unsafe fn cmd_bind_descriptor_buffer_embedded_samplers2_ext(
        command_buffer: sys::VkCommandBuffer,
        p_bind_descriptor_buffer_embedded_samplers_info: *const sys::VkBindDescriptorBufferEmbeddedSamplersInfoEXT,
    ) {
        if command_buffer.is_null() || p_bind_descriptor_buffer_embedded_samplers_info.is_null() {
            return;
        }
        let info = &*p_bind_descriptor_buffer_embedded_samplers_info;
        let is_gfx = (info.stageFlags & sys::VK_SHADER_STAGE_ALL_GRAPHICS) != 0
            || info.stageFlags == sys::VK_SHADER_STAGE_ALL;
        let is_comp = (info.stageFlags & sys::VK_SHADER_STAGE_COMPUTE_BIT) != 0
            || info.stageFlags == sys::VK_SHADER_STAGE_ALL;
        if is_gfx {
            Self::cmd_bind_descriptor_buffer_embedded_samplers_ext(
                command_buffer,
                sys::VK_PIPELINE_BIND_POINT_GRAPHICS,
                info.layout,
                info.set,
            );
        }
        if is_comp {
            Self::cmd_bind_descriptor_buffer_embedded_samplers_ext(
                command_buffer,
                sys::VK_PIPELINE_BIND_POINT_COMPUTE,
                info.layout,
                info.set,
            );
        }
    }

    pub(crate) unsafe fn cmd_push_constants2(
        command_buffer: sys::VkCommandBuffer,
        p_push_constants_info: *const sys::VkPushConstantsInfo,
    ) {
        if command_buffer.is_null() || p_push_constants_info.is_null() {
            return;
        }
        let info = &*p_push_constants_info;
        Self::cmd_push_constants(
            command_buffer,
            info.layout,
            info.stageFlags,
            info.offset,
            info.size,
            info.pValues,
        );
    }

    pub(crate) unsafe fn cmd_push_descriptor_set(
        command_buffer: sys::VkCommandBuffer,
        pipeline_bind_point: sys::VkPipelineBindPoint,
        layout: sys::VkPipelineLayout,
        set: u32,
        descriptor_write_count: u32,
        p_descriptor_writes: *const sys::VkWriteDescriptorSet,
    ) {
        if command_buffer.is_null() || p_descriptor_writes.is_null() || descriptor_write_count == 0
        {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        if cb.device.is_null() {
            return;
        }
        let dev = &*cb.device;
        let (layout_ptr, layout_id) = if !layout.is_null() && (set as usize) < MAX_DESCRIPTOR_SETS {
            let lh = GenHandle::from_raw_handle(layout);
            let dsl_opt = if lh.matches_kind(HandleKind::PipelineLayout) {
                let pls = dev.pools.pipeline_layouts.lock().unpoisoned();
                pls.get(lh.slot(), lh.generation())
                    .and_then(|pl| pl.set_layouts[set as usize].clone())
            } else {
                None
            };
            if let Some(dsl_arc) = dsl_opt {
                let id = dsl_arc.id;
                let Some(ptr) = cb.retain_push_layout(&dsl_arc) else {
                    cb.tokens.oom_or_overflow = true;
                    return;
                };
                (ptr, id)
            } else {
                (0, 0)
            }
        } else {
            (0, 0)
        };

        let record_mem_free_epoch = dev.cp_shared.mem_free_epoch.load(Ordering::Acquire);
        #[cfg(feature = "hardened")]
        let _host_slab_guard = dev.pools.hardened_host_read_lock.read().unpoisoned();
        let pools = &dev.pools;
        let mut enc = PushDescRecordBuf::new(
            cb,
            pipeline_bind_point as u32,
            set,
            layout_ptr,
            layout_id,
            record_mem_free_epoch,
        );
        let Some(writes) = checked_raw_slice(p_descriptor_writes, descriptor_write_count as usize)
        else {
            return;
        };
        for w in writes {
            match w.descriptorType {
                sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                | sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                | sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
                | sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC => {
                    let Some(buf_infos) =
                        checked_raw_slice(w.pBufferInfo, w.descriptorCount as usize)
                    else {
                        continue;
                    };
                    for (d, bi) in buf_infos.iter().enumerate() {
                        let payload = resolve_push_buffer(pools, bi);
                        if !enc.push_record_parts(
                            PUSH_WRITE_BUFFER,
                            0,
                            w.dstBinding,
                            w.dstArrayElement.saturating_add(d as u32),
                            pod_as_bytes(&payload),
                            &[],
                        ) {
                            return;
                        }
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER => {
                    let Some(img_infos) =
                        checked_raw_slice(w.pImageInfo, w.descriptorCount as usize)
                    else {
                        continue;
                    };
                    for (d, ii) in img_infos.iter().enumerate() {
                        let img = resolve_push_image(pools, ii.imageView);
                        let samp = resolve_push_sampler(pools, ii.sampler);
                        let mut flags = 0u8;
                        let part_a = if let Some(ref b) = img {
                            flags |= PUSH_FLAG_HAS_IMAGE;
                            pod_as_bytes(b)
                        } else {
                            &[]
                        };
                        let part_b = if let Some(ref s) = samp {
                            flags |= PUSH_FLAG_HAS_SAMPLER;
                            pod_as_bytes(s)
                        } else {
                            &[]
                        };
                        if !enc.push_record_parts(
                            PUSH_WRITE_COMBINED_IMAGE_SAMPLER,
                            flags,
                            w.dstBinding,
                            w.dstArrayElement.saturating_add(d as u32),
                            part_a,
                            part_b,
                        ) {
                            return;
                        }
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
                | sys::VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                | sys::VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT => {
                    let Some(img_infos) =
                        checked_raw_slice(w.pImageInfo, w.descriptorCount as usize)
                    else {
                        continue;
                    };
                    for (d, ii) in img_infos.iter().enumerate() {
                        let img = resolve_push_image(pools, ii.imageView);
                        let (flags, part_a) = if let Some(ref b) = img {
                            (PUSH_FLAG_HAS_IMAGE, pod_as_bytes(b))
                        } else {
                            (0u8, &[][..])
                        };
                        if !enc.push_record_parts(
                            PUSH_WRITE_IMAGE,
                            flags,
                            w.dstBinding,
                            w.dstArrayElement.saturating_add(d as u32),
                            part_a,
                            &[],
                        ) {
                            return;
                        }
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_SAMPLER => {
                    let Some(img_infos) =
                        checked_raw_slice(w.pImageInfo, w.descriptorCount as usize)
                    else {
                        continue;
                    };
                    for (d, ii) in img_infos.iter().enumerate() {
                        let samp = resolve_push_sampler(pools, ii.sampler);
                        let (flags, part_a) = if let Some(ref s) = samp {
                            (PUSH_FLAG_HAS_SAMPLER, pod_as_bytes(s))
                        } else {
                            (0u8, &[][..])
                        };
                        if !enc.push_record_parts(
                            PUSH_WRITE_SAMPLER,
                            flags,
                            w.dstBinding,
                            w.dstArrayElement.saturating_add(d as u32),
                            part_a,
                            &[],
                        ) {
                            return;
                        }
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
                | sys::VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER => {
                    let Some(bv_slice) =
                        checked_raw_slice(w.pTexelBufferView, w.descriptorCount as usize)
                    else {
                        continue;
                    };
                    for (d, &bv) in bv_slice.iter().enumerate() {
                        let img = resolve_push_buffer_view(pools, bv);
                        let (flags, part_a) = if let Some(ref b) = img {
                            (PUSH_FLAG_HAS_IMAGE, pod_as_bytes(b))
                        } else {
                            (0u8, &[][..])
                        };
                        if !enc.push_record_parts(
                            PUSH_WRITE_IMAGE,
                            flags,
                            w.dstBinding,
                            w.dstArrayElement.saturating_add(d as u32),
                            part_a,
                            &[],
                        ) {
                            return;
                        }
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK => {
                    let mut inline_ptr: *const u8 = core::ptr::null();
                    let mut inline_size: usize = 0;
                    walk_pnext(w.pNext, |node| {
                        if (*node).sType
                            == sys::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK
                        {
                            let ib = &*(node as *const sys::VkWriteDescriptorSetInlineUniformBlock);
                            inline_ptr = ib.pData as *const u8;
                            inline_size = ib.dataSize as usize;
                        }
                    });
                    if !inline_ptr.is_null() && inline_size > 0 {
                        let n = inline_size
                            .min(w.descriptorCount as usize)
                            .min(MAX_INLINE_UBO_SLAB_BYTES);
                        if let Some(blob) = checked_raw_slice(inline_ptr, n) {
                            if !enc.push_record_parts(
                                PUSH_WRITE_INLINE_UBO,
                                0,
                                w.dstBinding,
                                w.dstArrayElement,
                                blob,
                                &[],
                            ) {
                                return;
                            }
                        }
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR => {
                    let mut as_ptr_arr: *const sys::VkAccelerationStructureKHR = core::ptr::null();
                    let mut as_count: usize = 0;
                    walk_pnext(w.pNext, |node| {
                        if (*node).sType
                            == sys::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR
                        {
                            let aw = &*(node
                                as *const sys::VkWriteDescriptorSetAccelerationStructureKHR);
                            as_ptr_arr = aw.pAccelerationStructures;
                            as_count = aw.accelerationStructureCount as usize;
                        }
                    });
                    let n = as_count.min(w.descriptorCount as usize);
                    if let Some(as_slice) = checked_raw_slice(as_ptr_arr, n) {
                        for (d, &raw_as) in as_slice.iter().enumerate() {
                            let payload = resolve_push_accel(pools, raw_as);
                            if !enc.push_record_parts(
                                PUSH_WRITE_ACCEL_STRUCT,
                                0,
                                w.dstBinding,
                                w.dstArrayElement.saturating_add(d as u32),
                                pod_as_bytes(&payload),
                                &[],
                            ) {
                                return;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        enc.finish();
    }

    pub(crate) unsafe fn cmd_push_descriptor_set2(
        command_buffer: sys::VkCommandBuffer,
        p_push_descriptor_set_info: *const sys::VkPushDescriptorSetInfo,
    ) {
        if command_buffer.is_null() || p_push_descriptor_set_info.is_null() {
            return;
        }
        let info = &*p_push_descriptor_set_info;
        let is_gfx = (info.stageFlags & sys::VK_SHADER_STAGE_ALL_GRAPHICS) != 0
            || info.stageFlags == sys::VK_SHADER_STAGE_ALL;
        let is_comp = (info.stageFlags & sys::VK_SHADER_STAGE_COMPUTE_BIT) != 0
            || info.stageFlags == sys::VK_SHADER_STAGE_ALL;
        if is_gfx {
            Self::cmd_push_descriptor_set(
                command_buffer,
                sys::VK_PIPELINE_BIND_POINT_GRAPHICS,
                info.layout,
                info.set,
                info.descriptorWriteCount,
                info.pDescriptorWrites,
            );
        }
        if is_comp {
            Self::cmd_push_descriptor_set(
                command_buffer,
                sys::VK_PIPELINE_BIND_POINT_COMPUTE,
                info.layout,
                info.set,
                info.descriptorWriteCount,
                info.pDescriptorWrites,
            );
        }
    }

    pub(crate) unsafe fn cmd_push_descriptor_set_with_template(
        command_buffer: sys::VkCommandBuffer,
        descriptor_update_template: sys::VkDescriptorUpdateTemplate,
        layout: sys::VkPipelineLayout,
        set: u32,
        p_data: *const c_void,
    ) {
        if command_buffer.is_null() || descriptor_update_template.is_null() || p_data.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        if cb.device.is_null() {
            return;
        }
        let dev = &*cb.device;
        #[cfg(feature = "hardened")]
        let _host_slab_guard = dev.pools.hardened_host_read_lock.read().unpoisoned();
        let tpl_h = GenHandle::from_raw_handle(descriptor_update_template);
        let Some(tpl) = dev
            .pools
            .desc_update_templates
            .get_ref_lockfree(tpl_h.slot(), tpl_h.generation())
        else {
            return;
        };
        let tpl_entries = &*tpl.entries;
        let tpl_bind_point = tpl.pipeline_bind_point;
        let tpl_layout = tpl.pipeline_layout;
        let tpl_set = tpl.set;
        let eff_layout_h = if !layout.is_null() {
            GenHandle::from_raw_handle(layout)
        } else {
            tpl_layout
        };
        let eff_set = set;
        let dsl_arc_opt = if eff_layout_h == tpl_layout && eff_set == tpl_set {
            tpl.push_dsl.clone()
        } else {
            None
        }
        .or_else(|| {
            if eff_layout_h.matches_kind(HandleKind::PipelineLayout)
                && (eff_set as usize) < MAX_DESCRIPTOR_SETS
            {
                let pls = dev.pools.pipeline_layouts.lock().unpoisoned();
                pls.get(eff_layout_h.slot(), eff_layout_h.generation())
                    .and_then(|pl| pl.set_layouts[eff_set as usize].clone())
            } else {
                None
            }
        });
        let (layout_ptr, layout_id) = if let Some(dsl_arc) = dsl_arc_opt {
            let id = dsl_arc.id;
            let Some(ptr) = cb.retain_push_layout(&dsl_arc) else {
                cb.tokens.oom_or_overflow = true;
                return;
            };
            (ptr, id)
        } else {
            (0, 0)
        };

        let record_mem_free_epoch = dev.cp_shared.mem_free_epoch.load(Ordering::Acquire);
        let pools = &dev.pools;
        let data_bytes = p_data as *const u8;
        let mut enc = PushDescRecordBuf::new(
            cb,
            tpl_bind_point as u32,
            eff_set,
            layout_ptr,
            layout_id,
            record_mem_free_epoch,
        );
        for entry in tpl_entries.iter() {
            let base = data_bytes.add(entry.offset);
            match entry.descriptorType {
                sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                | sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                | sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
                | sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC => {
                    for d in 0..entry.descriptorCount as usize {
                        let Some(step) = d.checked_mul(entry.stride) else {
                            break;
                        };
                        let bi = &*(base.add(step) as *const sys::VkDescriptorBufferInfo);
                        let payload = resolve_push_buffer(pools, bi);
                        if !enc.push_record_parts(
                            PUSH_WRITE_BUFFER,
                            0,
                            entry.dstBinding,
                            entry.dstArrayElement.saturating_add(d as u32),
                            pod_as_bytes(&payload),
                            &[],
                        ) {
                            return;
                        }
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER => {
                    for d in 0..entry.descriptorCount as usize {
                        let Some(step) = d.checked_mul(entry.stride) else {
                            break;
                        };
                        let ii = &*(base.add(step) as *const sys::VkDescriptorImageInfo);
                        let img = resolve_push_image(pools, ii.imageView);
                        let samp = resolve_push_sampler(pools, ii.sampler);
                        let mut flags = 0u8;
                        let part_a = if let Some(ref b) = img {
                            flags |= PUSH_FLAG_HAS_IMAGE;
                            pod_as_bytes(b)
                        } else {
                            &[]
                        };
                        let part_b = if let Some(ref s) = samp {
                            flags |= PUSH_FLAG_HAS_SAMPLER;
                            pod_as_bytes(s)
                        } else {
                            &[]
                        };
                        if !enc.push_record_parts(
                            PUSH_WRITE_COMBINED_IMAGE_SAMPLER,
                            flags,
                            entry.dstBinding,
                            entry.dstArrayElement.saturating_add(d as u32),
                            part_a,
                            part_b,
                        ) {
                            return;
                        }
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
                | sys::VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                | sys::VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT => {
                    for d in 0..entry.descriptorCount as usize {
                        let Some(step) = d.checked_mul(entry.stride) else {
                            break;
                        };
                        let ii = &*(base.add(step) as *const sys::VkDescriptorImageInfo);
                        let img = resolve_push_image(pools, ii.imageView);
                        let (flags, part_a) = if let Some(ref b) = img {
                            (PUSH_FLAG_HAS_IMAGE, pod_as_bytes(b))
                        } else {
                            (0u8, &[][..])
                        };
                        if !enc.push_record_parts(
                            PUSH_WRITE_IMAGE,
                            flags,
                            entry.dstBinding,
                            entry.dstArrayElement.saturating_add(d as u32),
                            part_a,
                            &[],
                        ) {
                            return;
                        }
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_SAMPLER => {
                    for d in 0..entry.descriptorCount as usize {
                        let Some(step) = d.checked_mul(entry.stride) else {
                            break;
                        };
                        let ii = &*(base.add(step) as *const sys::VkDescriptorImageInfo);
                        let samp = resolve_push_sampler(pools, ii.sampler);
                        let (flags, part_a) = if let Some(ref s) = samp {
                            (PUSH_FLAG_HAS_SAMPLER, pod_as_bytes(s))
                        } else {
                            (0u8, &[][..])
                        };
                        if !enc.push_record_parts(
                            PUSH_WRITE_SAMPLER,
                            flags,
                            entry.dstBinding,
                            entry.dstArrayElement.saturating_add(d as u32),
                            part_a,
                            &[],
                        ) {
                            return;
                        }
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
                | sys::VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER => {
                    for d in 0..entry.descriptorCount as usize {
                        let Some(step) = d.checked_mul(entry.stride) else {
                            break;
                        };
                        let bv = *(base.add(step) as *const sys::VkBufferView);
                        let img = resolve_push_buffer_view(pools, bv);
                        let (flags, part_a) = if let Some(ref b) = img {
                            (PUSH_FLAG_HAS_IMAGE, pod_as_bytes(b))
                        } else {
                            (0u8, &[][..])
                        };
                        if !enc.push_record_parts(
                            PUSH_WRITE_IMAGE,
                            flags,
                            entry.dstBinding,
                            entry.dstArrayElement.saturating_add(d as u32),
                            part_a,
                            &[],
                        ) {
                            return;
                        }
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK => {
                    let n = (entry.descriptorCount as usize).min(MAX_INLINE_UBO_SLAB_BYTES);
                    if let Some(blob) = checked_raw_slice(base, n) {
                        if !enc.push_record_parts(
                            PUSH_WRITE_INLINE_UBO,
                            0,
                            entry.dstBinding,
                            entry.dstArrayElement,
                            blob,
                            &[],
                        ) {
                            return;
                        }
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR => {
                    for d in 0..entry.descriptorCount as usize {
                        let Some(step) = d.checked_mul(entry.stride) else {
                            break;
                        };
                        let raw_as = *(base.add(step) as *const sys::VkAccelerationStructureKHR);
                        let payload = resolve_push_accel(pools, raw_as);
                        if !enc.push_record_parts(
                            PUSH_WRITE_ACCEL_STRUCT,
                            0,
                            entry.dstBinding,
                            entry.dstArrayElement.saturating_add(d as u32),
                            pod_as_bytes(&payload),
                            &[],
                        ) {
                            return;
                        }
                    }
                }
                _ => {}
            }
        }
        enc.finish();
    }

    pub(crate) unsafe fn cmd_push_descriptor_set_with_template2(
        command_buffer: sys::VkCommandBuffer,
        p_push_descriptor_set_with_template_info: *const sys::VkPushDescriptorSetWithTemplateInfo,
    ) {
        if command_buffer.is_null() || p_push_descriptor_set_with_template_info.is_null() {
            return;
        }
        let info = &*p_push_descriptor_set_with_template_info;
        Self::cmd_push_descriptor_set_with_template(
            command_buffer,
            info.descriptorUpdateTemplate,
            info.layout,
            info.set,
            info.pData,
        );
    }

    pub(crate) unsafe fn cmd_pipeline_barrier(
        command_buffer: sys::VkCommandBuffer,
        src_stage_mask: sys::VkPipelineStageFlags,
        dst_stage_mask: sys::VkPipelineStageFlags,
        _dependency_flags: sys::VkDependencyFlags,
        _memory_barrier_count: u32,
        _p_memory_barriers: *const sys::VkMemoryBarrier,
        _buffer_memory_barrier_count: u32,
        _p_buffer_memory_barriers: *const sys::VkBufferMemoryBarrier,
        image_memory_barrier_count: u32,
        p_image_memory_barriers: *const sys::VkImageMemoryBarrier,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let mut flags = 0u16;
        if (src_stage_mask & sys::VK_PIPELINE_STAGE_HOST_BIT) != 0 {
            flags |= device::BARRIER_FLAG_EXTERNAL_ACQUIRE;
        } else if let Some(barriers) =
            checked_raw_slice(p_image_memory_barriers, image_memory_barrier_count as usize)
        {
            const QF_EXT: u32 = sys::VK_QUEUE_FAMILY_EXTERNAL as u32;
            const QF_FOREIGN: u32 = sys::VK_QUEUE_FAMILY_FOREIGN_EXT as u32;
            if barriers
                .iter()
                .any(|b| b.srcQueueFamilyIndex == QF_EXT || b.srcQueueFamilyIndex == QF_FOREIGN)
            {
                flags |= device::BARRIER_FLAG_EXTERNAL_ACQUIRE;
            }
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::PipelineBarrier,
            flags,
            &CmdPipelineBarrierPayload {
                src_stage_mask: src_stage_mask as u64,
                dst_stage_mask: dst_stage_mask as u64,
            },
        );
    }

    pub(crate) unsafe fn cmd_pipeline_barrier2(
        command_buffer: sys::VkCommandBuffer,
        p_dependency_info: *const sys::VkDependencyInfo,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let mut flags = 0u16;
        let mut src_stage_mask = 0u64;
        let mut dst_stage_mask = 0u64;
        if !p_dependency_info.is_null() {
            let dep = &*p_dependency_info;
            const QF_EXT: u32 = sys::VK_QUEUE_FAMILY_EXTERNAL as u32;
            const QF_FOREIGN: u32 = sys::VK_QUEUE_FAMILY_FOREIGN_EXT as u32;
            const HOST_STAGE: u64 = sys::VK_PIPELINE_STAGE_2_HOST_BIT;
            if let Some(barriers) =
                checked_raw_slice(dep.pMemoryBarriers, dep.memoryBarrierCount as usize)
            {
                for b in barriers {
                    src_stage_mask |= b.srcStageMask;
                    dst_stage_mask |= b.dstStageMask;
                    if (b.srcStageMask & HOST_STAGE) != 0 {
                        flags |= device::BARRIER_FLAG_EXTERNAL_ACQUIRE;
                    }
                }
            }
            if let Some(barriers) = checked_raw_slice(
                dep.pBufferMemoryBarriers,
                dep.bufferMemoryBarrierCount as usize,
            ) {
                for b in barriers {
                    src_stage_mask |= b.srcStageMask;
                    dst_stage_mask |= b.dstStageMask;
                    if b.srcQueueFamilyIndex == QF_EXT
                        || b.srcQueueFamilyIndex == QF_FOREIGN
                        || (b.srcStageMask & HOST_STAGE) != 0
                    {
                        flags |= device::BARRIER_FLAG_EXTERNAL_ACQUIRE;
                    }
                }
            }
            if let Some(barriers) = checked_raw_slice(
                dep.pImageMemoryBarriers,
                dep.imageMemoryBarrierCount as usize,
            ) {
                for b in barriers {
                    src_stage_mask |= b.srcStageMask;
                    dst_stage_mask |= b.dstStageMask;
                    if b.srcQueueFamilyIndex == QF_EXT
                        || b.srcQueueFamilyIndex == QF_FOREIGN
                        || (b.srcStageMask & HOST_STAGE) != 0
                    {
                        flags |= device::BARRIER_FLAG_EXTERNAL_ACQUIRE;
                    }
                }
            }
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::PipelineBarrier2,
            flags,
            &CmdPipelineBarrierPayload {
                src_stage_mask,
                dst_stage_mask,
            },
        );
    }

    pub(crate) unsafe fn cmd_copy_buffer(
        command_buffer: sys::VkCommandBuffer,
        src_buffer: sys::VkBuffer,
        dst_buffer: sys::VkBuffer,
        region_count: u32,
        p_regions: *const sys::VkBufferCopy,
    ) {
        if command_buffer.is_null() || p_regions.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let src_h = GenHandle::from_raw_handle(src_buffer).0;
        let dst_h = GenHandle::from_raw_handle(dst_buffer).0;
        for i in 0..region_count as usize {
            let r = &*p_regions.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::CopyBuffer,
                0,
                &CmdCopyBufferPayload {
                    src_buffer: src_h,
                    dst_buffer: dst_h,
                    src_offset: r.srcOffset,
                    dst_offset: r.dstOffset,
                    size: r.size,
                },
            );
        }
    }

    pub(crate) unsafe fn cmd_copy_buffer2(
        command_buffer: sys::VkCommandBuffer,
        p_copy_buffer_info: *const sys::VkCopyBufferInfo2,
    ) {
        if command_buffer.is_null() || p_copy_buffer_info.is_null() {
            return;
        }
        let info = &*p_copy_buffer_info;
        if info.pRegions.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let src_h = GenHandle::from_raw_handle(info.srcBuffer).0;
        let dst_h = GenHandle::from_raw_handle(info.dstBuffer).0;
        for i in 0..info.regionCount as usize {
            let r = &*info.pRegions.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::CopyBuffer2,
                0,
                &CmdCopyBufferPayload {
                    src_buffer: src_h,
                    dst_buffer: dst_h,
                    src_offset: r.srcOffset,
                    dst_offset: r.dstOffset,
                    size: r.size,
                },
            );
        }
    }

    pub(crate) unsafe fn cmd_fill_buffer(
        command_buffer: sys::VkCommandBuffer,
        dst_buffer: sys::VkBuffer,
        dst_offset: sys::VkDeviceSize,
        size: sys::VkDeviceSize,
        data: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::FillBuffer,
            0,
            &CmdFillBufferPayload {
                dst_buffer: GenHandle::from_raw_handle(dst_buffer).0,
                dst_offset,
                size,
                data,
                _pad: 0,
            },
        );
    }

    pub(crate) unsafe fn cmd_draw(
        command_buffer: sys::VkCommandBuffer,
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::Draw,
            0,
            &CmdDrawPayload {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            },
        );
    }

    pub(crate) unsafe fn cmd_draw_indexed(
        command_buffer: sys::VkCommandBuffer,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::DrawIndexed,
            0,
            &CmdDrawIndexedPayload {
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
                _pad: 0,
            },
        );
    }

    pub(crate) unsafe fn cmd_draw_multi_ext(
        command_buffer: sys::VkCommandBuffer,
        draw_count: u32,
        p_vertex_info: *const sys::VkMultiDrawInfoEXT,
        instance_count: u32,
        first_instance: u32,
        stride: u32,
    ) {
        Self::record_multi_draw(
            command_buffer,
            CmdOpcode::DrawMultiEXT,
            draw_count,
            p_vertex_info.cast(),
            instance_count,
            first_instance,
            stride,
            core::ptr::null(),
        );
    }

    pub(crate) unsafe fn cmd_draw_multi_indexed_ext(
        command_buffer: sys::VkCommandBuffer,
        draw_count: u32,
        p_index_info: *const sys::VkMultiDrawIndexedInfoEXT,
        instance_count: u32,
        first_instance: u32,
        stride: u32,
        p_vertex_offset: *const i32,
    ) {
        Self::record_multi_draw(
            command_buffer,
            CmdOpcode::DrawMultiIndexedEXT,
            draw_count,
            p_index_info.cast(),
            instance_count,
            first_instance,
            stride,
            p_vertex_offset,
        );
    }

    /// Snapshot a `VK_EXT_multi_draw` array into tokens. `stride` is a byte stride over
    /// possibly unaligned host memory that the caller may free once this returns. A
    /// `draw_count` above the advertised limit is invalid usage and is cut to the limit.
    #[allow(clippy::too_many_arguments)]
    unsafe fn record_multi_draw(
        command_buffer: sys::VkCommandBuffer,
        opcode: CmdOpcode,
        draw_count: u32,
        infos: *const u8,
        instance_count: u32,
        first_instance: u32,
        stride: u32,
        p_vertex_offset: *const i32,
    ) {
        if command_buffer.is_null() || infos.is_null() || draw_count == 0 || instance_count == 0 {
            return;
        }
        let draw_count = draw_count.min(MAX_MULTI_DRAW_COUNT);
        // With `pVertexOffset` set the elements' own `vertexOffset` must not be read: the array
        // may be packed without it.
        let own_offsets = opcode == CmdOpcode::DrawMultiIndexedEXT && p_vertex_offset.is_null();
        let info_size = if own_offsets {
            core::mem::size_of::<sys::VkMultiDrawIndexedInfoEXT>()
        } else {
            core::mem::size_of::<sys::VkMultiDrawInfoEXT>()
        };
        if multi_draw_span(draw_count, stride, info_size).is_none() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let shared_offset = if p_vertex_offset.is_null() {
            0
        } else {
            p_vertex_offset.read_unaligned()
        };
        let mut entries = [const { core::mem::MaybeUninit::<CmdMultiDrawEntry>::uninit() };
            MULTI_DRAW_TOKEN_MAX as usize];
        let mut first_draw_index = 0;
        while first_draw_index < draw_count {
            let n = (draw_count - first_draw_index).min(MULTI_DRAW_TOKEN_MAX);
            for (i, entry) in entries[..n as usize].iter_mut().enumerate() {
                // Within `multi_draw_span`, so neither the product nor the pointer overflows.
                let src = infos.add((first_draw_index as usize + i) * stride as usize);
                entry.write(if own_offsets {
                    let info = src
                        .cast::<sys::VkMultiDrawIndexedInfoEXT>()
                        .read_unaligned();
                    CmdMultiDrawEntry {
                        first: info.firstIndex,
                        count: info.indexCount,
                        vertex_offset: info.vertexOffset,
                    }
                } else {
                    // Both info structs begin with the same `first`, `count` pair.
                    let info = src.cast::<sys::VkMultiDrawInfoEXT>().read_unaligned();
                    CmdMultiDrawEntry {
                        first: info.firstVertex,
                        count: info.vertexCount,
                        vertex_offset: shared_offset,
                    }
                });
            }
            let bytes = core::slice::from_raw_parts(
                entries.as_ptr().cast::<u8>(),
                n as usize * core::mem::size_of::<CmdMultiDrawEntry>(),
            );
            let header = CmdDrawMultiPayload {
                instance_count,
                first_instance,
                first_draw_index,
                draw_count: n,
            };
            // On failure `oom_or_overflow` is latched and reported by `vkEndCommandBuffer`.
            if !cb.tokens.push_pod_with_bytes(opcode, 0, &header, bytes) {
                return;
            }
            first_draw_index += n;
        }
    }

    pub(crate) unsafe fn cmd_begin_render_pass(
        command_buffer: sys::VkCommandBuffer,
        p_render_pass_begin: *const sys::VkRenderPassBeginInfo,
        _contents: sys::VkSubpassContents,
    ) {
        if command_buffer.is_null() || p_render_pass_begin.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let bi = &*p_render_pass_begin;
        let mut clear_values = [[0u32; 4]; 16];
        // Cap attachment / clear counts symmetrically with `create_framebuffer` and
        // `cp_renderpass.rs` so payload headers and `extra_bytes` can never desync.
        const MAX_RP_ATTACHMENTS: usize = 1024;
        let mut total_clear_count = if bi.pClearValues.is_null() {
            0
        } else {
            (bi.clearValueCount as usize).min(MAX_RP_ATTACHMENTS)
        };
        let inline_clear_count = total_clear_count.min(16);
        for i in 0..inline_clear_count {
            clear_values[i] = (*bi.pClearValues.add(i)).color.uint32;
        }
        let mut has_subpass_sample_locations = 0u32;
        let mut subpass_sample_loc_mask = 0u32;
        let mut subpass_sample_locs_count = [0u8; 8];
        let mut subpass_sample_locs = [[[0.5f32; 2]; 4]; 8];
        let mut override_attachment_count = 0u32;
        let mut override_attachments = [0u64; 16];
        let mut extra_override_attachments: Vec<u64> = Vec::new();
        walk_pnext(bi.pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_RENDER_PASS_SAMPLE_LOCATIONS_BEGIN_INFO_EXT {
                let slbi = &*(node as *const sys::VkRenderPassSampleLocationsBeginInfoEXT);
                if !slbi.pPostSubpassSampleLocations.is_null() {
                    for k in 0..slbi.postSubpassSampleLocationsCount as usize {
                        let ssl = &*slbi.pPostSubpassSampleLocations.add(k);
                        let sp_i = ssl.subpassIndex as usize;
                        if sp_i >= 8 {
                            continue;
                        }
                        let sli = &ssl.sampleLocationsInfo;
                        if !sli.pSampleLocations.is_null() && sli.sampleLocationsCount > 0 {
                            let n = sli.sampleLocationsPerPixel.clamp(1, 4) as u8;
                            let cnt = (sli.sampleLocationsCount as usize).min(4);
                            for j in 0..cnt {
                                let loc = &*sli.pSampleLocations.add(j);
                                subpass_sample_locs[sp_i][j] = [loc.x, loc.y];
                            }
                            subpass_sample_locs_count[sp_i] = n;
                            subpass_sample_loc_mask |= 1u32 << sp_i;
                            has_subpass_sample_locations = 1;
                        }
                    }
                }
            } else if (*node).sType == sys::VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO {
                let abi = &*(node as *const sys::VkRenderPassAttachmentBeginInfo);
                if !abi.pAttachments.is_null() && abi.attachmentCount > 0 {
                    let cnt = (abi.attachmentCount as usize).min(MAX_RP_ATTACHMENTS);
                    for k in 0..cnt.min(16) {
                        override_attachments[k] =
                            GenHandle::from_raw_handle(*abi.pAttachments.add(k)).0;
                    }
                    if cnt > 16 {
                        extra_override_attachments.clear();
                        let extra = cnt - 16;
                        if extra_override_attachments.try_reserve(extra).is_ok() {
                            for k in 16..cnt {
                                extra_override_attachments
                                    .push(GenHandle::from_raw_handle(*abi.pAttachments.add(k)).0);
                            }
                            override_attachment_count = cnt as u32;
                        } else {
                            cb.tokens.oom_or_overflow = true;
                            override_attachment_count = 16;
                        }
                    } else {
                        override_attachment_count = cnt as u32;
                    }
                }
            }
        });
        let mut extra_bytes = Vec::new();
        if total_clear_count > 16 || !extra_override_attachments.is_empty() {
            let extra_cv = total_clear_count.saturating_sub(16);
            let req_bytes = extra_cv
                .saturating_mul(16)
                .saturating_add(extra_override_attachments.len().saturating_mul(8));
            if extra_bytes.try_reserve(req_bytes).is_ok() {
                for i in 16..(16 + extra_cv) {
                    let u = (*bi.pClearValues.add(i)).color.uint32;
                    for word in u {
                        extra_bytes.extend_from_slice(&word.to_ne_bytes());
                    }
                }
                for h in &extra_override_attachments {
                    extra_bytes.extend_from_slice(&h.to_ne_bytes());
                }
            } else {
                // Keep header counts synchronized with empty extra payload on host OOM and latch
                // command-buffer error so `vkEndCommandBuffer` surfaces `VK_ERROR_OUT_OF_HOST_MEMORY`.
                cb.tokens.oom_or_overflow = true;
                total_clear_count = total_clear_count.min(16);
                override_attachment_count = override_attachment_count.min(16);
                extra_override_attachments.clear();
            }
        }
        let payload = CmdBeginRenderPassPayload {
            render_pass: GenHandle::from_raw_handle(bi.renderPass).0,
            framebuffer: GenHandle::from_raw_handle(bi.framebuffer).0,
            render_area: [
                bi.renderArea.offset.x,
                bi.renderArea.offset.y,
                bi.renderArea.extent.width as i32,
                bi.renderArea.extent.height as i32,
            ],
            clear_value_count: total_clear_count as u32,
            has_subpass_sample_locations,
            clear_values,
            subpass_sample_loc_mask,
            override_attachment_count,
            override_attachments,
            subpass_sample_locs_count,
            subpass_sample_locs,
        };
        if !extra_bytes.is_empty() {
            let _ = cb.tokens.push_pod_with_bytes(
                CmdOpcode::BeginRenderPass,
                1,
                &payload,
                &extra_bytes,
            );
        } else {
            let _ = cb.tokens.push_pod(CmdOpcode::BeginRenderPass, 0, &payload);
        }
    }

    pub(crate) unsafe fn cmd_begin_render_pass2(
        command_buffer: sys::VkCommandBuffer,
        p_render_pass_begin: *const sys::VkRenderPassBeginInfo,
        _p_subpass_begin_info: *const sys::VkSubpassBeginInfo,
    ) {
        Self::cmd_begin_render_pass(
            command_buffer,
            p_render_pass_begin,
            sys::VK_SUBPASS_CONTENTS_INLINE,
        );
    }

    pub(crate) unsafe fn cmd_next_subpass(
        command_buffer: sys::VkCommandBuffer,
        _contents: sys::VkSubpassContents,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(CmdOpcode::NextSubpass, 0, &());
    }

    pub(crate) unsafe fn cmd_next_subpass2(
        command_buffer: sys::VkCommandBuffer,
        _p_subpass_begin_info: *const sys::VkSubpassBeginInfo,
        _p_subpass_end_info: *const sys::VkSubpassEndInfo,
    ) {
        Self::cmd_next_subpass(command_buffer, sys::VK_SUBPASS_CONTENTS_INLINE);
    }

    pub(crate) unsafe fn cmd_end_render_pass(command_buffer: sys::VkCommandBuffer) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(CmdOpcode::EndRenderPass, 0, &());
    }

    pub(crate) unsafe fn cmd_end_render_pass2(
        command_buffer: sys::VkCommandBuffer,
        _p_subpass_end_info: *const sys::VkSubpassEndInfo,
    ) {
        Self::cmd_end_render_pass(command_buffer);
    }

    pub(crate) unsafe fn cmd_begin_rendering(
        command_buffer: sys::VkCommandBuffer,
        p_rendering_info: *const sys::VkRenderingInfo,
    ) {
        if command_buffer.is_null() || p_rendering_info.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let ri = &*p_rendering_info;
        let mut payload = CmdBeginRenderingPayload {
            color_image_views: [0; 8],
            color_resolve_views: [0; 8],
            color_resolve_modes: [sys::VK_RESOLVE_MODE_NONE as u32; 8],
            color_store_ops: [sys::VK_ATTACHMENT_STORE_OP_STORE as u32; 8],
            depth_image_view: 0,
            depth_resolve_view: 0,
            stencil_resolve_view: 0,
            depth_resolve_mode: sys::VK_RESOLVE_MODE_NONE as u32,
            stencil_resolve_mode: sys::VK_RESOLVE_MODE_NONE as u32,
            depth_store_op: sys::VK_ATTACHMENT_STORE_OP_STORE as u32,
            stencil_store_op: sys::VK_ATTACHMENT_STORE_OP_STORE as u32,
            render_area: [
                ri.renderArea.offset.x,
                ri.renderArea.offset.y,
                ri.renderArea.extent.width as i32,
                ri.renderArea.extent.height as i32,
            ],
            color_count: 0,
            color_load_ops: [sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE as u32; 8],
            depth_load_op: sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE as u32,
            stencil_load_op: sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE as u32,
            clear_stencil: 0,
            clear_colors: [[0.0; 4]; 8],
            clear_depth: 1.0,
            has_depth: 0,
            has_stencil: 0,
            layer_count: ri.layerCount.clamp(1, 2048),
            rendering_flags: ri.flags,
            view_mask: ri.viewMask,
        };
        if ri.colorAttachmentCount > 0 && !ri.pColorAttachments.is_null() {
            let n = (ri.colorAttachmentCount as usize).min(MAX_COLOR_ATTACHMENTS);
            payload.color_count = n as u32;
            for i in 0..n {
                let ca = &*ri.pColorAttachments.add(i);
                if !ca.imageView.is_null() {
                    payload.color_image_views[i] = GenHandle::from_raw_handle(ca.imageView).0;
                    payload.color_load_ops[i] = ca.loadOp as u32;
                    payload.color_store_ops[i] = ca.storeOp as u32;
                    payload.clear_colors[i] = ca.clearValue.color.float32;
                    if ca.resolveMode != sys::VK_RESOLVE_MODE_NONE && !ca.resolveImageView.is_null()
                    {
                        payload.color_resolve_views[i] =
                            GenHandle::from_raw_handle(ca.resolveImageView).0;
                        payload.color_resolve_modes[i] = ca.resolveMode as u32;
                    }
                }
            }
        }
        if !ri.pDepthAttachment.is_null() {
            let da = &*ri.pDepthAttachment;
            if !da.imageView.is_null() {
                payload.depth_image_view = GenHandle::from_raw_handle(da.imageView).0;
                payload.depth_load_op = da.loadOp as u32;
                payload.depth_store_op = da.storeOp as u32;
                payload.clear_depth = da.clearValue.depthStencil.depth;
                payload.clear_stencil = da.clearValue.depthStencil.stencil;
                payload.has_depth = 1;
                if da.resolveMode != sys::VK_RESOLVE_MODE_NONE && !da.resolveImageView.is_null() {
                    payload.depth_resolve_view = GenHandle::from_raw_handle(da.resolveImageView).0;
                    payload.depth_resolve_mode = da.resolveMode as u32;
                }
            }
        }
        if !ri.pStencilAttachment.is_null() {
            let sa = &*ri.pStencilAttachment;
            if !sa.imageView.is_null() {
                if payload.has_depth == 0 {
                    payload.depth_image_view = GenHandle::from_raw_handle(sa.imageView).0;
                }
                payload.has_stencil = 1;
                payload.stencil_load_op = sa.loadOp as u32;
                payload.stencil_store_op = sa.storeOp as u32;
                payload.clear_stencil = sa.clearValue.depthStencil.stencil;
                if sa.resolveMode != sys::VK_RESOLVE_MODE_NONE && !sa.resolveImageView.is_null() {
                    payload.stencil_resolve_view =
                        GenHandle::from_raw_handle(sa.resolveImageView).0;
                    payload.stencil_resolve_mode = sa.resolveMode as u32;
                }
            }
        }
        let _ = cb.tokens.push_pod(CmdOpcode::BeginRendering, 0, &payload);
    }

    pub(crate) unsafe fn cmd_end_rendering(command_buffer: sys::VkCommandBuffer) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(CmdOpcode::EndRendering, 0, &());
    }

    pub(crate) unsafe fn cmd_end_rendering2_khr(
        command_buffer: sys::VkCommandBuffer,
        _p_rendering_end_info: *const sys::VkRenderingEndInfoKHR,
    ) {
        Self::cmd_end_rendering(command_buffer);
    }

    pub(crate) unsafe fn cmd_set_viewport(
        command_buffer: sys::VkCommandBuffer,
        first_viewport: u32,
        viewport_count: u32,
        p_viewports: *const sys::VkViewport,
    ) {
        Self::push_viewports(
            command_buffer,
            first_viewport,
            viewport_count,
            p_viewports,
            false,
        );
    }

    unsafe fn push_viewports(
        command_buffer: sys::VkCommandBuffer,
        first_viewport: u32,
        viewport_count: u32,
        p_viewports: *const sys::VkViewport,
        with_count: bool,
    ) {
        if command_buffer.is_null() || p_viewports.is_null() || viewport_count == 0 {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let first = first_viewport as usize;
        let max_n = MAX_VIEWPORTS.saturating_sub(first);
        let n = (viewport_count as usize).min(max_n);
        let wc = if with_count {
            (viewport_count as usize).min(MAX_VIEWPORTS) as u32
        } else {
            0
        };
        for i in 0..n {
            let vp = &*p_viewports.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::SetViewport,
                0,
                &CmdSetViewportPayload {
                    index: (first + i) as u32,
                    with_count: if i == 0 { wc } else { 0 },
                    x: vp.x,
                    y: vp.y,
                    width: vp.width,
                    height: vp.height,
                    min_depth: vp.minDepth,
                    max_depth: vp.maxDepth,
                },
            );
        }
    }

    pub(crate) unsafe fn cmd_set_scissor(
        command_buffer: sys::VkCommandBuffer,
        first_scissor: u32,
        scissor_count: u32,
        p_scissors: *const sys::VkRect2D,
    ) {
        Self::push_scissors(
            command_buffer,
            first_scissor,
            scissor_count,
            p_scissors,
            false,
        );
    }

    unsafe fn push_scissors(
        command_buffer: sys::VkCommandBuffer,
        first_scissor: u32,
        scissor_count: u32,
        p_scissors: *const sys::VkRect2D,
        with_count: bool,
    ) {
        if command_buffer.is_null() || p_scissors.is_null() || scissor_count == 0 {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let first = first_scissor as usize;
        let max_n = MAX_VIEWPORTS.saturating_sub(first);
        let n = (scissor_count as usize).min(max_n);
        let wc = if with_count {
            (scissor_count as usize).min(MAX_VIEWPORTS) as u32
        } else {
            0
        };
        for i in 0..n {
            let sc = &*p_scissors.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::SetScissor,
                0,
                &CmdSetScissorPayload {
                    index: (first + i) as u32,
                    with_count: if i == 0 { wc } else { 0 },
                    x: sc.offset.x,
                    y: sc.offset.y,
                    width: sc.extent.width,
                    height: sc.extent.height,
                },
            );
        }
    }

    pub(crate) unsafe fn cmd_set_cull_mode(
        command_buffer: sys::VkCommandBuffer,
        cull_mode: sys::VkCullModeFlags,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(CmdOpcode::SetCullMode, 0, &cull_mode);
    }

    pub(crate) unsafe fn cmd_set_front_face(
        command_buffer: sys::VkCommandBuffer,
        front_face: sys::VkFrontFace,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let raw = front_face as u32;
        let _ = cb.tokens.push_pod(CmdOpcode::SetFrontFace, 0, &raw);
    }

    pub(crate) unsafe fn cmd_set_blend_constants(
        command_buffer: sys::VkCommandBuffer,
        blend_constants: *const f32,
    ) {
        if command_buffer.is_null() || blend_constants.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let bc = [
            *blend_constants,
            *blend_constants.add(1),
            *blend_constants.add(2),
            *blend_constants.add(3),
        ];
        let _ = cb.tokens.push_pod(CmdOpcode::SetBlendConstants, 0, &bc);
    }

    pub(crate) unsafe fn cmd_set_line_width(command_buffer: sys::VkCommandBuffer, line_width: f32) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(CmdOpcode::SetLineWidth, 0, &line_width);
    }

    pub(crate) unsafe fn cmd_set_line_stipple(
        command_buffer: sys::VkCommandBuffer,
        line_stipple_factor: u32,
        line_stipple_pattern: u16,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::SetLineStipple,
            0,
            &CmdSetLineStipplePayload {
                factor: line_stipple_factor.max(1),
                pattern: line_stipple_pattern,
                _pad: 0,
            },
        );
    }

    pub(crate) unsafe fn cmd_set_line_stipple_enable_ext(
        command_buffer: sys::VkCommandBuffer,
        stippled_line_enable: sys::VkBool32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::SetLineStippleEnableEXT, 0, &stippled_line_enable);
    }

    pub(crate) unsafe fn cmd_set_rendering_attachment_locations(
        command_buffer: sys::VkCommandBuffer,
        p_location_info: *const sys::VkRenderingAttachmentLocationInfo,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let mut payload = CmdSetRenderingAttachmentLocationsPayload {
            has_locations: 0,
            count: 0,
            locations: [0, 1, 2, 3, 4, 5, 6, 7],
        };
        if !p_location_info.is_null() {
            let info = &*p_location_info;
            // Per Vulkan 1.4 / VK_KHR_dynamic_rendering_local_read, passing
            // `pColorAttachmentLocations == NULL` explicitly sets identity mapping `[0, 1, ...]`.
            payload.has_locations = 1;
            let cnt = (info.colorAttachmentCount as usize).min(MAX_COLOR_ATTACHMENTS);
            payload.count = cnt as u32;
            if !info.pColorAttachmentLocations.is_null() {
                for k in 0..cnt {
                    payload.locations[k] = *info.pColorAttachmentLocations.add(k);
                }
            }
        }
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::SetRenderingAttachmentLocations, 0, &payload);
    }

    pub(crate) unsafe fn cmd_set_rendering_input_attachment_indices(
        command_buffer: sys::VkCommandBuffer,
        _p_input_attachment_index_info: *const sys::VkRenderingInputAttachmentIndexInfo,
    ) {
        // VROOOM reads `Dim::SubpassData` directly from each `VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT`
        // descriptor's bound `VkImageView` (guaranteed by Vulkan VUID-vkCmdDraw-None-09549 to match
        // the mapped dynamic rendering attachment), and `vkCmdPipelineBarrier*` flushes cached tiles
        // to DRAM before local reads.
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::SetRenderingInputAttachmentIndices, 0, &0u32);
    }

    pub(crate) unsafe fn cmd_set_depth_bias(
        command_buffer: sys::VkCommandBuffer,
        depth_bias_constant_factor: f32,
        depth_bias_clamp: f32,
        depth_bias_slope_factor: f32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::SetDepthBias,
            0,
            &CmdSetDepthBiasPayload {
                constant_factor: depth_bias_constant_factor,
                clamp: depth_bias_clamp,
                slope_factor: depth_bias_slope_factor,
            },
        );
    }

    pub(crate) unsafe fn cmd_set_stencil_compare_mask(
        command_buffer: sys::VkCommandBuffer,
        face_mask: sys::VkStencilFaceFlags,
        compare_mask: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::SetStencilCompareMask,
            0,
            &CmdSetStencilFaceValPayload {
                face_mask,
                value: compare_mask,
            },
        );
    }

    pub(crate) unsafe fn cmd_set_stencil_write_mask(
        command_buffer: sys::VkCommandBuffer,
        face_mask: sys::VkStencilFaceFlags,
        write_mask: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::SetStencilWriteMask,
            0,
            &CmdSetStencilFaceValPayload {
                face_mask,
                value: write_mask,
            },
        );
    }

    pub(crate) unsafe fn cmd_set_stencil_reference(
        command_buffer: sys::VkCommandBuffer,
        face_mask: sys::VkStencilFaceFlags,
        reference: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::SetStencilReference,
            0,
            &CmdSetStencilFaceValPayload {
                face_mask,
                value: reference,
            },
        );
    }

    pub(crate) unsafe fn cmd_set_primitive_topology(
        command_buffer: sys::VkCommandBuffer,
        primitive_topology: sys::VkPrimitiveTopology,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let raw = primitive_topology as u32;
        let _ = cb.tokens.push_pod(CmdOpcode::SetPrimitiveTopology, 0, &raw);
    }

    pub(crate) unsafe fn cmd_set_viewport_with_count(
        command_buffer: sys::VkCommandBuffer,
        viewport_count: u32,
        p_viewports: *const sys::VkViewport,
    ) {
        Self::push_viewports(command_buffer, 0, viewport_count, p_viewports, true);
    }

    pub(crate) unsafe fn cmd_set_scissor_with_count(
        command_buffer: sys::VkCommandBuffer,
        scissor_count: u32,
        p_scissors: *const sys::VkRect2D,
    ) {
        Self::push_scissors(command_buffer, 0, scissor_count, p_scissors, true);
    }

    pub(crate) unsafe fn cmd_set_depth_test_enable(
        command_buffer: sys::VkCommandBuffer,
        depth_test_enable: sys::VkBool32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::SetDepthTestEnable, 0, &depth_test_enable);
    }

    pub(crate) unsafe fn cmd_set_depth_write_enable(
        command_buffer: sys::VkCommandBuffer,
        depth_write_enable: sys::VkBool32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::SetDepthWriteEnable, 0, &depth_write_enable);
    }

    pub(crate) unsafe fn cmd_set_depth_compare_op(
        command_buffer: sys::VkCommandBuffer,
        depth_compare_op: sys::VkCompareOp,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let raw = depth_compare_op as u32;
        let _ = cb.tokens.push_pod(CmdOpcode::SetDepthCompareOp, 0, &raw);
    }

    pub(crate) unsafe fn cmd_set_stencil_test_enable(
        command_buffer: sys::VkCommandBuffer,
        stencil_test_enable: sys::VkBool32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::SetStencilTestEnable, 0, &stencil_test_enable);
    }

    pub(crate) unsafe fn cmd_set_stencil_op(
        command_buffer: sys::VkCommandBuffer,
        face_mask: sys::VkStencilFaceFlags,
        fail_op: sys::VkStencilOp,
        pass_op: sys::VkStencilOp,
        depth_fail_op: sys::VkStencilOp,
        compare_op: sys::VkCompareOp,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::SetStencilOp,
            0,
            &CmdSetStencilOpPayload {
                face_mask,
                fail_op: fail_op as u32,
                pass_op: pass_op as u32,
                depth_fail_op: depth_fail_op as u32,
                compare_op: compare_op as u32,
            },
        );
    }

    pub(crate) unsafe fn cmd_set_rasterizer_discard_enable(
        command_buffer: sys::VkCommandBuffer,
        rasterizer_discard_enable: sys::VkBool32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::SetRasterizerDiscardEnable,
            0,
            &rasterizer_discard_enable,
        );
    }

    pub(crate) unsafe fn cmd_set_depth_clamp_enable_ext(
        command_buffer: sys::VkCommandBuffer,
        depth_clamp_enable: sys::VkBool32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::SetDepthClampEnableEXT, 0, &depth_clamp_enable);
    }

    pub(crate) unsafe fn cmd_set_polygon_mode_ext(
        command_buffer: sys::VkCommandBuffer,
        polygon_mode: sys::VkPolygonMode,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::SetPolygonModeEXT, 0, &polygon_mode);
    }

    pub(crate) unsafe fn cmd_set_sample_mask_ext(
        command_buffer: sys::VkCommandBuffer,
        samples: sys::VkSampleCountFlagBits,
        p_sample_mask: *const sys::VkSampleMask,
    ) {
        if command_buffer.is_null() {
            return;
        }
        // At most 4 samples, so one word. maintenance10 allows NULL (and samples == 0) for all ones.
        let mask = if samples == 0 || p_sample_mask.is_null() {
            u32::MAX
        } else if let Some(&[word]) = checked_raw_slice(p_sample_mask, 1) {
            word
        } else {
            return;
        };
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(CmdOpcode::SetSampleMaskEXT, 0, &mask);
    }

    pub(crate) unsafe fn cmd_set_alpha_to_coverage_enable_ext(
        command_buffer: sys::VkCommandBuffer,
        alpha_to_coverage_enable: sys::VkBool32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::SetAlphaToCoverageEnableEXT,
            0,
            &alpha_to_coverage_enable,
        );
    }

    pub(crate) unsafe fn cmd_set_alpha_to_one_enable_ext(
        command_buffer: sys::VkCommandBuffer,
        alpha_to_one_enable: sys::VkBool32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::SetAlphaToOneEnableEXT, 0, &alpha_to_one_enable);
    }

    pub(crate) unsafe fn cmd_set_color_write_mask_ext(
        command_buffer: sys::VkCommandBuffer,
        first_attachment: u32,
        attachment_count: u32,
        p_color_write_masks: *const sys::VkColorComponentFlags,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let first = first_attachment as usize;
        if first >= MAX_COLOR_ATTACHMENTS {
            return;
        }
        let count = (attachment_count as usize).min(MAX_COLOR_ATTACHMENTS - first);
        if count == 0 {
            return;
        }
        let Some(masks) = checked_raw_slice(p_color_write_masks, count) else {
            return;
        };
        let mut payload = CmdSetColorWriteMaskPayload {
            first_attachment,
            attachment_count: count as u32,
            masks: [0; MAX_COLOR_ATTACHMENTS],
        };
        // Only the four component bits have a meaning.
        for (dst, &mask) in payload.masks.iter_mut().zip(masks) {
            *dst = (mask & 0xF) as u8;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::SetColorWriteMaskEXT, 0, &payload);
    }

    pub(crate) unsafe fn cmd_set_color_write_enable_ext(
        command_buffer: sys::VkCommandBuffer,
        attachment_count: u32,
        p_color_write_enables: *const sys::VkBool32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let count = (attachment_count as usize).min(MAX_COLOR_ATTACHMENTS);
        if count == 0 {
            return;
        }
        let Some(enables) = checked_raw_slice(p_color_write_enables, count) else {
            return;
        };
        let payload = CmdSetColorWriteEnablePayload {
            attachment_count: count as u32,
            disable_mask: u32::from(color_write_disable_bits(enables)),
        };
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::SetColorWriteEnableEXT, 0, &payload);
    }

    /// Shared recorder of the ranged color blend setters.
    unsafe fn record_color_blend<S, T: Copy + Default>(
        command_buffer: sys::VkCommandBuffer,
        opcode: CmdOpcode,
        first_attachment: u32,
        attachment_count: u32,
        p_values: *const S,
        convert: impl Fn(&S) -> T,
    ) {
        let first = first_attachment as usize;
        if command_buffer.is_null() || first >= MAX_COLOR_ATTACHMENTS {
            return;
        }
        let count = (attachment_count as usize).min(MAX_COLOR_ATTACHMENTS - first);
        if count == 0 {
            return;
        }
        let Some(values) = checked_raw_slice(p_values, count) else {
            return;
        };
        let mut payload = CmdSetColorBlendPayload {
            first_attachment,
            attachment_count: count as u32,
            values: [T::default(); MAX_COLOR_ATTACHMENTS],
        };
        for (dst, value) in payload.values.iter_mut().zip(values) {
            *dst = convert(value);
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(opcode, 0, &payload);
    }

    pub(crate) unsafe fn cmd_set_color_blend_enable_ext(
        command_buffer: sys::VkCommandBuffer,
        first_attachment: u32,
        attachment_count: u32,
        p_color_blend_enables: *const sys::VkBool32,
    ) {
        Self::record_color_blend(
            command_buffer,
            CmdOpcode::SetColorBlendEnableEXT,
            first_attachment,
            attachment_count,
            p_color_blend_enables,
            |&enable| u8::from(enable != 0),
        );
    }

    pub(crate) unsafe fn cmd_set_color_blend_equation_ext(
        command_buffer: sys::VkCommandBuffer,
        first_attachment: u32,
        attachment_count: u32,
        p_color_blend_equations: *const sys::VkColorBlendEquationEXT,
    ) {
        Self::record_color_blend(
            command_buffer,
            CmdOpcode::SetColorBlendEquationEXT,
            first_attachment,
            attachment_count,
            p_color_blend_equations,
            |e| {
                [
                    e.srcColorBlendFactor,
                    e.dstColorBlendFactor,
                    e.colorBlendOp,
                    e.srcAlphaBlendFactor,
                    e.dstAlphaBlendFactor,
                    e.alphaBlendOp,
                ]
            },
        );
    }

    pub(crate) unsafe fn cmd_set_depth_bias_enable(
        command_buffer: sys::VkCommandBuffer,
        depth_bias_enable: sys::VkBool32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::SetDepthBiasEnable, 0, &depth_bias_enable);
    }

    pub(crate) unsafe fn cmd_set_primitive_restart_enable(
        command_buffer: sys::VkCommandBuffer,
        primitive_restart_enable: sys::VkBool32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::SetPrimitiveRestartEnable,
            0,
            &primitive_restart_enable,
        );
    }

    pub(crate) unsafe fn cmd_set_depth_bounds(
        command_buffer: sys::VkCommandBuffer,
        min_depth_bounds: f32,
        max_depth_bounds: f32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::SetDepthBounds,
            0,
            &CmdSetDepthBoundsPayload {
                min_depth_bounds,
                max_depth_bounds,
            },
        );
    }

    pub(crate) unsafe fn cmd_set_depth_bounds_test_enable(
        command_buffer: sys::VkCommandBuffer,
        depth_bounds_test_enable: sys::VkBool32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::SetDepthBoundsTestEnable,
            0,
            &depth_bounds_test_enable,
        );
    }

    pub(crate) unsafe fn cmd_set_logic_op_ext(
        command_buffer: sys::VkCommandBuffer,
        logic_op: sys::VkLogicOp,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let raw = logic_op as u32;
        let _ = cb.tokens.push_pod(CmdOpcode::SetLogicOpEXT, 0, &raw);
    }

    pub(crate) unsafe fn cmd_set_logic_op_enable_ext(
        command_buffer: sys::VkCommandBuffer,
        logic_op_enable: sys::VkBool32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::SetLogicOpEnableEXT, 0, &logic_op_enable);
    }

    pub(crate) unsafe fn cmd_set_patch_control_points_ext(
        command_buffer: sys::VkCommandBuffer,
        patch_control_points: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::SetPatchControlPointsEXT,
            0,
            &patch_control_points,
        );
    }

    pub(crate) unsafe fn cmd_set_vertex_input_ext(
        command_buffer: sys::VkCommandBuffer,
        vertex_binding_description_count: u32,
        p_vertex_binding_descriptions: *const sys::VkVertexInputBindingDescription2EXT,
        vertex_attribute_description_count: u32,
        p_vertex_attribute_descriptions: *const sys::VkVertexInputAttributeDescription2EXT,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let b_cnt = if p_vertex_binding_descriptions.is_null() {
            0
        } else {
            vertex_binding_description_count.min(16)
        };
        let a_cnt = if p_vertex_attribute_descriptions.is_null() {
            0
        } else {
            vertex_attribute_description_count.min(16)
        };
        let mut payload = CmdSetVertexInputPayload {
            binding_count: b_cnt,
            attr_count: a_cnt,
            bindings: [DynVertexBinding::default(); 16],
            attrs: [DynVertexAttr::default(); 16],
        };
        for i in 0..b_cnt as usize {
            let b = &*p_vertex_binding_descriptions.add(i);
            payload.bindings[i] = DynVertexBinding {
                binding: b.binding,
                stride: b.stride,
                input_rate: b.inputRate as u32,
                divisor: b.divisor,
            };
        }
        for i in 0..a_cnt as usize {
            let a = &*p_vertex_attribute_descriptions.add(i);
            payload.attrs[i] = DynVertexAttr {
                location: a.location,
                binding: a.binding,
                format: a.format as u32,
                offset: a.offset,
            };
        }
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::SetVertexInputEXT, 0, &payload);
    }

    pub(crate) unsafe fn cmd_bind_vertex_buffers2(
        command_buffer: sys::VkCommandBuffer,
        first_binding: u32,
        binding_count: u32,
        p_buffers: *const sys::VkBuffer,
        p_offsets: *const sys::VkDeviceSize,
        p_sizes: *const sys::VkDeviceSize,
        p_strides: *const sys::VkDeviceSize,
    ) {
        if command_buffer.is_null() || p_buffers.is_null() || p_offsets.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let count = binding_count.min(16);
        let mut payload = CmdBindVertexBuffers2Payload {
            first_binding,
            binding_count: count,
            has_sizes: u32::from(!p_sizes.is_null()),
            has_strides: u32::from(!p_strides.is_null()),
            buffers: [0; 16],
            offsets: [0; 16],
            sizes: [u64::MAX; 16],
            strides: [0; 16],
        };
        for i in 0..count as usize {
            payload.buffers[i] = GenHandle::from_raw_handle(*p_buffers.add(i)).0;
            payload.offsets[i] = *p_offsets.add(i);
            if !p_sizes.is_null() {
                payload.sizes[i] = *p_sizes.add(i);
            }
            if !p_strides.is_null() {
                payload.strides[i] = *p_strides.add(i);
            }
        }
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::BindVertexBuffers2, 0, &payload);
    }

    pub(crate) unsafe fn cmd_bind_vertex_buffers(
        command_buffer: sys::VkCommandBuffer,
        first_binding: u32,
        binding_count: u32,
        p_buffers: *const sys::VkBuffer,
        p_offsets: *const sys::VkDeviceSize,
    ) {
        if command_buffer.is_null() || p_buffers.is_null() || p_offsets.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let count = binding_count.min(16);
        let mut payload = CmdBindVertexBuffersPayload {
            first_binding,
            binding_count: count,
            buffers: [0; 16],
            offsets: [0; 16],
        };
        for i in 0..count as usize {
            payload.buffers[i] = GenHandle::from_raw_handle(*p_buffers.add(i)).0;
            payload.offsets[i] = *p_offsets.add(i);
        }
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::BindVertexBuffers, 0, &payload);
    }

    pub(crate) unsafe fn cmd_bind_index_buffer(
        command_buffer: sys::VkCommandBuffer,
        buffer: sys::VkBuffer,
        offset: sys::VkDeviceSize,
        index_type: sys::VkIndexType,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::BindIndexBuffer,
            0,
            &CmdBindIndexBufferPayload {
                buffer: GenHandle::from_raw_handle(buffer).0,
                offset,
                size: u64::MAX,
                index_type: index_type as u32,
                _pad: 0,
            },
        );
    }

    pub(crate) unsafe fn cmd_bind_index_buffer2(
        command_buffer: sys::VkCommandBuffer,
        buffer: sys::VkBuffer,
        offset: sys::VkDeviceSize,
        size: sys::VkDeviceSize,
        index_type: sys::VkIndexType,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::BindIndexBuffer2,
            0,
            &CmdBindIndexBufferPayload {
                buffer: GenHandle::from_raw_handle(buffer).0,
                offset,
                size,
                index_type: index_type as u32,
                _pad: 0,
            },
        );
    }

    pub(crate) unsafe fn cmd_copy_image_to_buffer(
        command_buffer: sys::VkCommandBuffer,
        src_image: sys::VkImage,
        _src_image_layout: sys::VkImageLayout,
        dst_buffer: sys::VkBuffer,
        region_count: u32,
        p_regions: *const sys::VkBufferImageCopy,
    ) {
        if command_buffer.is_null() || p_regions.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let img_h = GenHandle::from_raw_handle(src_image).0;
        let buf_h = GenHandle::from_raw_handle(dst_buffer).0;
        for i in 0..region_count as usize {
            let r = &*p_regions.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::CopyImageToBuffer,
                0,
                &CmdCopyImageToBufferPayload {
                    src_image: img_h,
                    dst_buffer: buf_h,
                    buffer_offset: r.bufferOffset,
                    buffer_row_length: r.bufferRowLength,
                    buffer_image_height: r.bufferImageHeight,
                    image_offset: [r.imageOffset.x, r.imageOffset.y, r.imageOffset.z],
                    image_extent: [
                        r.imageExtent.width,
                        r.imageExtent.height,
                        r.imageExtent.depth,
                    ],
                    mip_level: r.imageSubresource.mipLevel,
                    base_array_layer: r.imageSubresource.baseArrayLayer,
                    layer_count: r.imageSubresource.layerCount,
                    aspect_mask: r.imageSubresource.aspectMask,
                },
            );
        }
    }

    pub(crate) unsafe fn cmd_copy_image_to_buffer2(
        command_buffer: sys::VkCommandBuffer,
        p_copy_image_to_buffer_info: *const sys::VkCopyImageToBufferInfo2,
    ) {
        if command_buffer.is_null() || p_copy_image_to_buffer_info.is_null() {
            return;
        }
        let info = &*p_copy_image_to_buffer_info;
        if info.pRegions.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let img_h = GenHandle::from_raw_handle(info.srcImage).0;
        let buf_h = GenHandle::from_raw_handle(info.dstBuffer).0;
        for i in 0..info.regionCount as usize {
            let r = &*info.pRegions.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::CopyImageToBuffer2,
                0,
                &CmdCopyImageToBufferPayload {
                    src_image: img_h,
                    dst_buffer: buf_h,
                    buffer_offset: r.bufferOffset,
                    buffer_row_length: r.bufferRowLength,
                    buffer_image_height: r.bufferImageHeight,
                    image_offset: [r.imageOffset.x, r.imageOffset.y, r.imageOffset.z],
                    image_extent: [
                        r.imageExtent.width,
                        r.imageExtent.height,
                        r.imageExtent.depth,
                    ],
                    mip_level: r.imageSubresource.mipLevel,
                    base_array_layer: r.imageSubresource.baseArrayLayer,
                    layer_count: r.imageSubresource.layerCount,
                    aspect_mask: r.imageSubresource.aspectMask,
                },
            );
        }
    }

    pub(crate) unsafe fn cmd_copy_buffer_to_image(
        command_buffer: sys::VkCommandBuffer,
        src_buffer: sys::VkBuffer,
        dst_image: sys::VkImage,
        _dst_image_layout: sys::VkImageLayout,
        region_count: u32,
        p_regions: *const sys::VkBufferImageCopy,
    ) {
        if command_buffer.is_null() || p_regions.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let buf_h = GenHandle::from_raw_handle(src_buffer).0;
        let img_h = GenHandle::from_raw_handle(dst_image).0;
        for i in 0..region_count as usize {
            let r = &*p_regions.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::CopyBufferToImage,
                0,
                &CmdCopyBufferToImagePayload {
                    src_buffer: buf_h,
                    dst_image: img_h,
                    buffer_offset: r.bufferOffset,
                    buffer_row_length: r.bufferRowLength,
                    buffer_image_height: r.bufferImageHeight,
                    image_offset: [r.imageOffset.x, r.imageOffset.y, r.imageOffset.z],
                    image_extent: [
                        r.imageExtent.width,
                        r.imageExtent.height,
                        r.imageExtent.depth,
                    ],
                    mip_level: r.imageSubresource.mipLevel,
                    base_array_layer: r.imageSubresource.baseArrayLayer,
                    layer_count: r.imageSubresource.layerCount,
                    aspect_mask: r.imageSubresource.aspectMask,
                },
            );
        }
    }

    pub(crate) unsafe fn cmd_copy_buffer_to_image2(
        command_buffer: sys::VkCommandBuffer,
        p_copy_buffer_to_image_info: *const sys::VkCopyBufferToImageInfo2,
    ) {
        if command_buffer.is_null() || p_copy_buffer_to_image_info.is_null() {
            return;
        }
        let info = &*p_copy_buffer_to_image_info;
        if info.pRegions.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let buf_h = GenHandle::from_raw_handle(info.srcBuffer).0;
        let img_h = GenHandle::from_raw_handle(info.dstImage).0;
        for i in 0..info.regionCount as usize {
            let r = &*info.pRegions.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::CopyBufferToImage2,
                0,
                &CmdCopyBufferToImagePayload {
                    src_buffer: buf_h,
                    dst_image: img_h,
                    buffer_offset: r.bufferOffset,
                    buffer_row_length: r.bufferRowLength,
                    buffer_image_height: r.bufferImageHeight,
                    image_offset: [r.imageOffset.x, r.imageOffset.y, r.imageOffset.z],
                    image_extent: [
                        r.imageExtent.width,
                        r.imageExtent.height,
                        r.imageExtent.depth,
                    ],
                    mip_level: r.imageSubresource.mipLevel,
                    base_array_layer: r.imageSubresource.baseArrayLayer,
                    layer_count: r.imageSubresource.layerCount,
                    aspect_mask: r.imageSubresource.aspectMask,
                },
            );
        }
    }

    pub(crate) unsafe fn cmd_copy_image(
        command_buffer: sys::VkCommandBuffer,
        src_image: sys::VkImage,
        _src_image_layout: sys::VkImageLayout,
        dst_image: sys::VkImage,
        _dst_image_layout: sys::VkImageLayout,
        region_count: u32,
        p_regions: *const sys::VkImageCopy,
    ) {
        if command_buffer.is_null() || p_regions.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let src_h = GenHandle::from_raw_handle(src_image).0;
        let dst_h = GenHandle::from_raw_handle(dst_image).0;
        for i in 0..region_count as usize {
            let r = &*p_regions.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::CopyImage,
                0,
                &CmdCopyImagePayload {
                    src_image: src_h,
                    dst_image: dst_h,
                    src_mip_level: r.srcSubresource.mipLevel,
                    src_base_layer: r.srcSubresource.baseArrayLayer,
                    dst_mip_level: r.dstSubresource.mipLevel,
                    dst_base_layer: r.dstSubresource.baseArrayLayer,
                    layer_count: r.srcSubresource.layerCount,
                    dst_layer_count: r.dstSubresource.layerCount,
                    src_offset: [r.srcOffset.x, r.srcOffset.y, r.srcOffset.z],
                    dst_offset: [r.dstOffset.x, r.dstOffset.y, r.dstOffset.z],
                    extent: [r.extent.width, r.extent.height, r.extent.depth],
                    src_aspect_mask: r.srcSubresource.aspectMask as u16,
                    dst_aspect_mask: r.dstSubresource.aspectMask as u16,
                },
            );
        }
    }

    pub(crate) unsafe fn cmd_copy_image2(
        command_buffer: sys::VkCommandBuffer,
        p_copy_image_info: *const sys::VkCopyImageInfo2,
    ) {
        if command_buffer.is_null() || p_copy_image_info.is_null() {
            return;
        }
        let info = &*p_copy_image_info;
        if info.pRegions.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let src_h = GenHandle::from_raw_handle(info.srcImage).0;
        let dst_h = GenHandle::from_raw_handle(info.dstImage).0;
        for i in 0..info.regionCount as usize {
            let r = &*info.pRegions.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::CopyImage2,
                0,
                &CmdCopyImagePayload {
                    src_image: src_h,
                    dst_image: dst_h,
                    src_mip_level: r.srcSubresource.mipLevel,
                    src_base_layer: r.srcSubresource.baseArrayLayer,
                    dst_mip_level: r.dstSubresource.mipLevel,
                    dst_base_layer: r.dstSubresource.baseArrayLayer,
                    layer_count: r.srcSubresource.layerCount,
                    dst_layer_count: r.dstSubresource.layerCount,
                    src_offset: [r.srcOffset.x, r.srcOffset.y, r.srcOffset.z],
                    dst_offset: [r.dstOffset.x, r.dstOffset.y, r.dstOffset.z],
                    extent: [r.extent.width, r.extent.height, r.extent.depth],
                    src_aspect_mask: r.srcSubresource.aspectMask as u16,
                    dst_aspect_mask: r.dstSubresource.aspectMask as u16,
                },
            );
        }
    }

    pub(crate) unsafe fn cmd_blit_image(
        command_buffer: sys::VkCommandBuffer,
        src_image: sys::VkImage,
        _src_image_layout: sys::VkImageLayout,
        dst_image: sys::VkImage,
        _dst_image_layout: sys::VkImageLayout,
        region_count: u32,
        p_regions: *const sys::VkImageBlit,
        filter: sys::VkFilter,
    ) {
        if command_buffer.is_null() || p_regions.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let src_h = GenHandle::from_raw_handle(src_image).0;
        let dst_h = GenHandle::from_raw_handle(dst_image).0;
        for i in 0..region_count as usize {
            let r = &*p_regions.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::BlitImage,
                0,
                &CmdBlitImagePayload {
                    src_image: src_h,
                    dst_image: dst_h,
                    src_mip_level: r.srcSubresource.mipLevel,
                    src_base_layer: r.srcSubresource.baseArrayLayer,
                    dst_mip_level: r.dstSubresource.mipLevel,
                    dst_base_layer: r.dstSubresource.baseArrayLayer,
                    layer_count: r.srcSubresource.layerCount.min(r.dstSubresource.layerCount),
                    filter: filter as u32,
                    aspect_mask: r.srcSubresource.aspectMask,
                    src_offsets: [
                        [r.srcOffsets[0].x, r.srcOffsets[0].y, r.srcOffsets[0].z],
                        [r.srcOffsets[1].x, r.srcOffsets[1].y, r.srcOffsets[1].z],
                    ],
                    dst_offsets: [
                        [r.dstOffsets[0].x, r.dstOffsets[0].y, r.dstOffsets[0].z],
                        [r.dstOffsets[1].x, r.dstOffsets[1].y, r.dstOffsets[1].z],
                    ],
                },
            );
        }
    }

    pub(crate) unsafe fn cmd_blit_image2(
        command_buffer: sys::VkCommandBuffer,
        p_blit_image_info: *const sys::VkBlitImageInfo2,
    ) {
        if command_buffer.is_null() || p_blit_image_info.is_null() {
            return;
        }
        let info = &*p_blit_image_info;
        if info.pRegions.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let src_h = GenHandle::from_raw_handle(info.srcImage).0;
        let dst_h = GenHandle::from_raw_handle(info.dstImage).0;
        for i in 0..info.regionCount as usize {
            let r = &*info.pRegions.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::BlitImage2,
                0,
                &CmdBlitImagePayload {
                    src_image: src_h,
                    dst_image: dst_h,
                    src_mip_level: r.srcSubresource.mipLevel,
                    src_base_layer: r.srcSubresource.baseArrayLayer,
                    dst_mip_level: r.dstSubresource.mipLevel,
                    dst_base_layer: r.dstSubresource.baseArrayLayer,
                    layer_count: r.srcSubresource.layerCount.min(r.dstSubresource.layerCount),
                    filter: info.filter as u32,
                    aspect_mask: r.srcSubresource.aspectMask,
                    src_offsets: [
                        [r.srcOffsets[0].x, r.srcOffsets[0].y, r.srcOffsets[0].z],
                        [r.srcOffsets[1].x, r.srcOffsets[1].y, r.srcOffsets[1].z],
                    ],
                    dst_offsets: [
                        [r.dstOffsets[0].x, r.dstOffsets[0].y, r.dstOffsets[0].z],
                        [r.dstOffsets[1].x, r.dstOffsets[1].y, r.dstOffsets[1].z],
                    ],
                },
            );
        }
    }

    pub(crate) unsafe fn cmd_resolve_image(
        command_buffer: sys::VkCommandBuffer,
        src_image: sys::VkImage,
        _src_image_layout: sys::VkImageLayout,
        dst_image: sys::VkImage,
        _dst_image_layout: sys::VkImageLayout,
        region_count: u32,
        p_regions: *const sys::VkImageResolve,
    ) {
        if command_buffer.is_null() || p_regions.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let src_h = GenHandle::from_raw_handle(src_image).0;
        let dst_h = GenHandle::from_raw_handle(dst_image).0;
        for i in 0..region_count as usize {
            let r = &*p_regions.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::ResolveImage,
                0,
                &CmdResolveImagePayload {
                    src_image: src_h,
                    dst_image: dst_h,
                    src_mip_level: r.srcSubresource.mipLevel,
                    src_base_layer: r.srcSubresource.baseArrayLayer,
                    dst_mip_level: r.dstSubresource.mipLevel,
                    dst_base_layer: r.dstSubresource.baseArrayLayer,
                    layer_count: r.srcSubresource.layerCount,
                    dst_layer_count: r.dstSubresource.layerCount,
                    src_offset: [r.srcOffset.x, r.srcOffset.y, r.srcOffset.z],
                    dst_offset: [r.dstOffset.x, r.dstOffset.y, r.dstOffset.z],
                    extent: [r.extent.width, r.extent.height, r.extent.depth],
                    aspect_mask: r.srcSubresource.aspectMask,
                    resolve_mode: 0,
                    stencil_resolve_mode: 0,
                    resolve_flags: 0,
                    _pad3: 0,
                },
            );
        }
    }

    pub(crate) unsafe fn cmd_resolve_image2(
        command_buffer: sys::VkCommandBuffer,
        p_resolve_image_info: *const sys::VkResolveImageInfo2,
    ) {
        if command_buffer.is_null() || p_resolve_image_info.is_null() {
            return;
        }
        let info = &*p_resolve_image_info;
        if info.pRegions.is_null() {
            return;
        }
        let mut resolve_mode = 0u32;
        let mut stencil_resolve_mode = 0u32;
        let mut resolve_flags = 0u32;
        walk_pnext(info.pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_RESOLVE_IMAGE_MODE_INFO_KHR {
                let mi = &*(node as *const sys::VkResolveImageModeInfoKHR);
                resolve_mode = mi.resolveMode as u32;
                stencil_resolve_mode = mi.stencilResolveMode as u32;
                resolve_flags = mi.flags;
            }
        });
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let src_h = GenHandle::from_raw_handle(info.srcImage).0;
        let dst_h = GenHandle::from_raw_handle(info.dstImage).0;
        for i in 0..info.regionCount as usize {
            let r = &*info.pRegions.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::ResolveImage2,
                0,
                &CmdResolveImagePayload {
                    src_image: src_h,
                    dst_image: dst_h,
                    src_mip_level: r.srcSubresource.mipLevel,
                    src_base_layer: r.srcSubresource.baseArrayLayer,
                    dst_mip_level: r.dstSubresource.mipLevel,
                    dst_base_layer: r.dstSubresource.baseArrayLayer,
                    layer_count: r.srcSubresource.layerCount,
                    dst_layer_count: r.dstSubresource.layerCount,
                    src_offset: [r.srcOffset.x, r.srcOffset.y, r.srcOffset.z],
                    dst_offset: [r.dstOffset.x, r.dstOffset.y, r.dstOffset.z],
                    extent: [r.extent.width, r.extent.height, r.extent.depth],
                    aspect_mask: r.srcSubresource.aspectMask,
                    resolve_mode,
                    stencil_resolve_mode,
                    resolve_flags,
                    _pad3: 0,
                },
            );
        }
    }

    pub(crate) unsafe fn cmd_set_sample_locations_ext(
        command_buffer: sys::VkCommandBuffer,
        p_sample_locations_info: *const sys::VkSampleLocationsInfoEXT,
    ) {
        if command_buffer.is_null() || p_sample_locations_info.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let sli = &*p_sample_locations_info;
        let mut coords = [[0.5f32; 2]; 4];
        if !sli.pSampleLocations.is_null() {
            let cnt = (sli.sampleLocationsCount as usize).min(4);
            for i in 0..cnt {
                let loc = &*sli.pSampleLocations.add(i);
                coords[i] = [loc.x, loc.y];
            }
        }
        let _ = cb.tokens.push_pod(
            CmdOpcode::SetSampleLocationsEXT,
            0,
            &CmdSetSampleLocationsPayload {
                samples_per_pixel: sli.sampleLocationsPerPixel.clamp(1, 4),
                _pad: 0,
                coords,
            },
        );
    }

    pub(crate) unsafe fn cmd_update_buffer(
        command_buffer: sys::VkCommandBuffer,
        dst_buffer: sys::VkBuffer,
        dst_offset: sys::VkDeviceSize,
        data_size: sys::VkDeviceSize,
        p_data: *const c_void,
    ) {
        if command_buffer.is_null() || p_data.is_null() || data_size == 0 || data_size > 65536 {
            return;
        }
        let Some(bytes) = checked_raw_slice(p_data as *const u8, data_size as usize) else {
            return;
        };
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let buf_h = GenHandle::from_raw_handle(dst_buffer).0;
        let mut cursor = 0usize;
        while cursor < bytes.len() {
            let chunk = (bytes.len() - cursor).min(4096);
            let Some(off) = dst_offset.checked_add(cursor as u64) else {
                break;
            };
            let hdr = CmdUpdateBufferHeader {
                dst_buffer: buf_h,
                dst_offset: off,
                data_size: chunk as u32,
                _pad: 0,
            };
            if !cb.tokens.push_pod_with_bytes(
                CmdOpcode::UpdateBuffer,
                0,
                &hdr,
                &bytes[cursor..cursor + chunk],
            ) {
                break;
            }
            cursor += chunk;
        }
    }

    pub(crate) unsafe fn cmd_clear_color_image(
        command_buffer: sys::VkCommandBuffer,
        image: sys::VkImage,
        _image_layout: sys::VkImageLayout,
        p_color: *const sys::VkClearColorValue,
        range_count: u32,
        p_ranges: *const sys::VkImageSubresourceRange,
    ) {
        if command_buffer.is_null() || p_color.is_null() || p_ranges.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let img_h = GenHandle::from_raw_handle(image).0;
        let color = (*p_color).float32;
        for i in 0..range_count as usize {
            let r = &*p_ranges.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::ClearColorImage,
                0,
                &CmdClearColorImagePayload {
                    image: img_h,
                    color,
                    base_mip_level: r.baseMipLevel,
                    level_count: r.levelCount,
                    base_array_layer: r.baseArrayLayer,
                    layer_count: r.layerCount,
                },
            );
        }
    }

    pub(crate) unsafe fn cmd_clear_depth_stencil_image(
        command_buffer: sys::VkCommandBuffer,
        image: sys::VkImage,
        _image_layout: sys::VkImageLayout,
        p_depth_stencil: *const sys::VkClearDepthStencilValue,
        range_count: u32,
        p_ranges: *const sys::VkImageSubresourceRange,
    ) {
        if command_buffer.is_null() || p_depth_stencil.is_null() || p_ranges.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let img_h = GenHandle::from_raw_handle(image).0;
        let ds = &*p_depth_stencil;
        for i in 0..range_count as usize {
            let r = &*p_ranges.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::ClearDepthStencilImage,
                0,
                &CmdClearDepthStencilImagePayload {
                    image: img_h,
                    depth: ds.depth,
                    stencil: ds.stencil,
                    aspect_mask: r.aspectMask,
                    base_mip_level: r.baseMipLevel,
                    level_count: r.levelCount,
                    base_array_layer: r.baseArrayLayer,
                    layer_count: r.layerCount,
                },
            );
        }
    }

    pub(crate) unsafe fn cmd_clear_attachments(
        command_buffer: sys::VkCommandBuffer,
        attachment_count: u32,
        p_attachments: *const sys::VkClearAttachment,
        rect_count: u32,
        p_rects: *const sys::VkClearRect,
    ) {
        if command_buffer.is_null()
            || p_attachments.is_null()
            || p_rects.is_null()
            || attachment_count == 0
            || rect_count == 0
        {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let total_atts = attachment_count as usize;
        let total_rects = rect_count as usize;
        let mut att_base = 0usize;
        while att_base < total_atts {
            let a_chunk = (total_atts - att_base).min(9);
            let mut rect_base = 0usize;
            while rect_base < total_rects {
                let r_chunk = (total_rects - rect_base).min(16);
                let mut payload = CmdClearAttachmentsPayload {
                    attachment_count: a_chunk as u32,
                    rect_count: r_chunk as u32,
                    attachments: [ClearAttachmentEntry::default(); 9],
                    rects: [[0; 4]; 16],
                    rect_layers: [[0, 1]; 16],
                };
                for i in 0..a_chunk {
                    let a = &*p_attachments.add(att_base + i);
                    payload.attachments[i] = ClearAttachmentEntry {
                        aspect_mask: a.aspectMask,
                        color_attachment: a.colorAttachment,
                        clear_color: a.clearValue.color.float32,
                        clear_depth: a.clearValue.depthStencil.depth,
                        clear_stencil: a.clearValue.depthStencil.stencil,
                    };
                }
                for j in 0..r_chunk {
                    let r = &*p_rects.add(rect_base + j);
                    payload.rects[j] = [
                        r.rect.offset.x,
                        r.rect.offset.y,
                        r.rect.extent.width as i32,
                        r.rect.extent.height as i32,
                    ];
                    payload.rect_layers[j] = [r.baseArrayLayer, r.layerCount.max(1)];
                }
                let _ = cb.tokens.push_pod(CmdOpcode::ClearAttachments, 0, &payload);
                rect_base += r_chunk;
            }
            att_base += a_chunk;
        }
    }

    pub(crate) unsafe fn cmd_dispatch(
        command_buffer: sys::VkCommandBuffer,
        group_count_x: u32,
        group_count_y: u32,
        group_count_z: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::Dispatch,
            0,
            &CmdDispatchPayload {
                group_count_x,
                group_count_y,
                group_count_z,
            },
        );
    }

    pub(crate) unsafe fn cmd_dispatch_base(
        command_buffer: sys::VkCommandBuffer,
        base_group_x: u32,
        base_group_y: u32,
        base_group_z: u32,
        group_count_x: u32,
        group_count_y: u32,
        group_count_z: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::DispatchBase,
            0,
            &CmdDispatchBasePayload {
                base_group_x,
                base_group_y,
                base_group_z,
                group_count_x,
                group_count_y,
                group_count_z,
            },
        );
    }

    pub(crate) unsafe fn cmd_dispatch_indirect(
        command_buffer: sys::VkCommandBuffer,
        buffer: sys::VkBuffer,
        offset: sys::VkDeviceSize,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::DispatchIndirect,
            0,
            &CmdDispatchIndirectPayload {
                buffer: GenHandle::from_raw_handle(buffer).0,
                offset,
            },
        );
    }

    pub(crate) unsafe fn cmd_draw_indirect(
        command_buffer: sys::VkCommandBuffer,
        buffer: sys::VkBuffer,
        offset: sys::VkDeviceSize,
        draw_count: u32,
        stride: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::DrawIndirect,
            0,
            &CmdDrawIndirectPayload {
                buffer: GenHandle::from_raw_handle(buffer).0,
                offset,
                draw_count,
                stride,
            },
        );
    }

    pub(crate) unsafe fn cmd_draw_indexed_indirect(
        command_buffer: sys::VkCommandBuffer,
        buffer: sys::VkBuffer,
        offset: sys::VkDeviceSize,
        draw_count: u32,
        stride: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::DrawIndexedIndirect,
            0,
            &CmdDrawIndirectPayload {
                buffer: GenHandle::from_raw_handle(buffer).0,
                offset,
                draw_count,
                stride,
            },
        );
    }

    pub(crate) unsafe fn cmd_draw_indirect_count(
        command_buffer: sys::VkCommandBuffer,
        buffer: sys::VkBuffer,
        offset: sys::VkDeviceSize,
        count_buffer: sys::VkBuffer,
        count_buffer_offset: sys::VkDeviceSize,
        max_draw_count: u32,
        stride: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::DrawIndirectCount,
            0,
            &CmdDrawIndirectCountPayload {
                buffer: GenHandle::from_raw_handle(buffer).0,
                offset,
                count_buffer: GenHandle::from_raw_handle(count_buffer).0,
                count_buffer_offset,
                max_draw_count,
                stride,
            },
        );
    }

    pub(crate) unsafe fn cmd_draw_indexed_indirect_count(
        command_buffer: sys::VkCommandBuffer,
        buffer: sys::VkBuffer,
        offset: sys::VkDeviceSize,
        count_buffer: sys::VkBuffer,
        count_buffer_offset: sys::VkDeviceSize,
        max_draw_count: u32,
        stride: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::DrawIndexedIndirectCount,
            0,
            &CmdDrawIndirectCountPayload {
                buffer: GenHandle::from_raw_handle(buffer).0,
                offset,
                count_buffer: GenHandle::from_raw_handle(count_buffer).0,
                count_buffer_offset,
                max_draw_count,
                stride,
            },
        );
    }
}

#[cfg(test)]
#[path = "multi_draw_tests.rs"]
mod multi_draw_tests;
