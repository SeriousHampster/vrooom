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

//! Fences, semaphores, queue submission, private data, debug utils, and debug report.

use crate::*;

impl VrooomDriver {
    // ------------------------------------------------------------------------
    // Fences, Semaphores & Queue Submission
    // ------------------------------------------------------------------------

    pub(crate) unsafe fn create_semaphore(
        device: sys::VkDevice,
        p_create_info: *const sys::VkSemaphoreCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_semaphore: *mut sys::VkSemaphore,
    ) -> sys::VkResult {
        if device.is_null() || p_semaphore.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let mut exportable = false;
        let mut is_timeline = false;
        let mut initial_value = 0u64;
        if !p_create_info.is_null() {
            walk_pnext((*p_create_info).pNext, |node| {
                if (*node).sType == sys::VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO {
                    let exp = &*(node as *const sys::VkExportSemaphoreCreateInfo);
                    if exp.handleTypes != 0 {
                        exportable = true;
                    }
                } else if (*node).sType == sys::VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO {
                    let st = &*(node as *const sys::VkSemaphoreTypeCreateInfo);
                    if st.semaphoreType == sys::VK_SEMAPHORE_TYPE_TIMELINE {
                        is_timeline = true;
                        initial_value = st.initialValue;
                    }
                }
            });
        }
        let dev = &*(device as *const VrooomDevice);
        let sem_state = if is_timeline {
            SemaphoreState::new_timeline(
                initial_value,
                exportable,
                Arc::clone(&dev.cp_shared.wake_notify),
            )
        } else {
            SemaphoreState::new_with_export_and_wake(
                exportable,
                Some(Arc::clone(&dev.cp_shared.wake_notify)),
            )
        };
        let mut sems = dev.pools.semaphores.lock().unpoisoned();
        let Some((slot, gen)) = sems.insert(Arc::new(sem_state)) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_semaphore = GenHandle::pack(HandleKind::Semaphore, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn get_semaphore_counter_value(
        device: sys::VkDevice,
        semaphore: sys::VkSemaphore,
        p_value: *mut u64,
    ) -> sys::VkResult {
        if device.is_null() || semaphore.is_null() || p_value.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(semaphore);
        let sems = dev.pools.semaphores.lock().unpoisoned();
        let Some(sem) = sems.get(h.slot(), h.generation()) else {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        };
        *p_value = sem.get_counter_value();
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn signal_semaphore(
        device: sys::VkDevice,
        p_signal_info: *const sys::VkSemaphoreSignalInfo,
    ) -> sys::VkResult {
        if device.is_null() || p_signal_info.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_signal_info;
        let h = GenHandle::from_raw_handle(info.semaphore);
        let sem = {
            let sems = dev.pools.semaphores.lock().unpoisoned();
            sems.get(h.slot(), h.generation()).cloned()
        };
        let Some(sem) = sem else {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        };
        sem.signal_timeline(info.value);
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn wait_semaphores(
        device: sys::VkDevice,
        p_wait_info: *const sys::VkSemaphoreWaitInfo,
        timeout: u64,
    ) -> sys::VkResult {
        if device.is_null() || p_wait_info.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_wait_info;
        let count = info.semaphoreCount as usize;
        if count == 0 {
            return sys::VK_SUCCESS;
        }
        if info.pSemaphores.is_null() || info.pValues.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let wait_any = (info.flags & sys::VK_SEMAPHORE_WAIT_ANY_BIT) != 0;
        let mut stack_targets: [Option<(Arc<SemaphoreState>, u64)>; 8] = Default::default();
        let mut stack_len: usize = 0;
        let mut heap_targets: Vec<(Arc<SemaphoreState>, u64)> = if count > 8 {
            let Some(v) = try_vec_with_capacity(count) else {
                return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
            };
            v
        } else {
            Vec::new()
        };
        {
            let sems = dev.pools.semaphores.lock().unpoisoned();
            for i in 0..count {
                let Some(h) = typed_handle(*info.pSemaphores.add(i), HandleKind::Semaphore) else {
                    continue;
                };
                let val = *info.pValues.add(i);
                if let Some(sem) = sems.get(h.slot(), h.generation()) {
                    if count <= 8 {
                        stack_targets[stack_len] = Some((Arc::clone(sem), val));
                        stack_len += 1;
                    } else {
                        heap_targets.push((Arc::clone(sem), val));
                    }
                }
            }
        }
        let check_ready = || -> bool {
            if count <= 8 {
                if wait_any {
                    stack_targets[..stack_len]
                        .iter()
                        .flatten()
                        .any(|(s, v)| s.get_counter_value() >= *v)
                } else {
                    stack_targets[..stack_len]
                        .iter()
                        .flatten()
                        .all(|(s, v)| s.get_counter_value() >= *v)
                }
            } else if wait_any {
                heap_targets.iter().any(|(s, v)| s.get_counter_value() >= *v)
            } else {
                heap_targets.iter().all(|(s, v)| s.get_counter_value() >= *v)
            }
        };
        if check_ready() {
            return sys::VK_SUCCESS;
        }
        if timeout == 0 {
            return sys::VK_TIMEOUT;
        }
        let any_external = if count <= 8 {
            stack_targets[..stack_len]
                .iter()
                .flatten()
                .any(|(s, _)| s.has_external_timeline())
        } else {
            heap_targets.iter().any(|(s, _)| s.has_external_timeline())
        };
        let mut seq = dev.cp_shared.wake_notify.lock.lock().unpoisoned();
        if check_ready() {
            return sys::VK_SUCCESS;
        }
        if timeout == u64::MAX {
            loop {
                if check_ready() {
                    return sys::VK_SUCCESS;
                }
                if any_external {
                    let (next_seq, _) = dev
                        .cp_shared
                        .wake_notify
                        .cv
                        .wait_timeout(seq, Duration::from_millis(1))
                        .unpoisoned();
                    seq = next_seq;
                } else {
                    seq = dev.cp_shared.wake_notify.cv.wait(seq).unpoisoned();
                }
            }
        }
        let deadline = Instant::now().checked_add(Duration::from_nanos(timeout));
        loop {
            if check_ready() {
                return sys::VK_SUCCESS;
            }
            let Some(dl) = deadline else {
                seq = dev.cp_shared.wake_notify.cv.wait(seq).unpoisoned();
                continue;
            };
            let now = Instant::now();
            if now >= dl {
                return sys::VK_TIMEOUT;
            }
            let rem = dl - now;
            let step = if any_external {
                rem.min(Duration::from_millis(1))
            } else {
                rem
            };
            let (next_seq, _) = dev
                .cp_shared
                .wake_notify
                .cv
                .wait_timeout(seq, step)
                .unpoisoned();
            seq = next_seq;
        }
    }

    pub(crate) unsafe fn get_semaphore_fd_khr(
        device: sys::VkDevice,
        p_get_fd_info: *const sys::VkSemaphoreGetFdInfoKHR,
        p_fd: *mut core::ffi::c_int,
    ) -> sys::VkResult {
        if device.is_null() || p_get_fd_info.is_null() || p_fd.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_get_fd_info;
        let h = GenHandle::from_raw_handle(info.semaphore);
        let sem = {
            let sems = dev.pools.semaphores.lock().unpoisoned();
            sems.get(h.slot(), h.generation()).cloned()
        };
        let Some(sem) = sem else {
            return sys::VK_ERROR_INVALID_EXTERNAL_HANDLE;
        };
        #[cfg(target_os = "android")]
        if info.handleType == sys::VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT {
            // Match Lavapipe (`lvp_pipe_export_sync_file`): wait for in-flight CPU work to
            // complete so returning `-1` (already-signaled sync_file) guarantees visibility.
            let _ = Self::device_wait_idle(device);
        }
        match sem.export_fd(info.handleType) {
            Some(fd) => {
                *p_fd = fd;
                sys::VK_SUCCESS
            }
            None => sys::VK_ERROR_TOO_MANY_OBJECTS,
        }
    }

    pub(crate) unsafe fn import_semaphore_fd_khr(
        device: sys::VkDevice,
        p_import_semaphore_fd_info: *const sys::VkImportSemaphoreFdInfoKHR,
    ) -> sys::VkResult {
        if device.is_null() || p_import_semaphore_fd_info.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_import_semaphore_fd_info;
        let h = GenHandle::from_raw_handle(info.semaphore);
        let sem = {
            let sems = dev.pools.semaphores.lock().unpoisoned();
            sems.get(h.slot(), h.generation()).cloned()
        };
        let Some(sem) = sem else {
            return sys::VK_ERROR_INVALID_EXTERNAL_HANDLE;
        };
        let temporary = (info.flags & sys::VK_SEMAPHORE_IMPORT_TEMPORARY_BIT) != 0;
        sem.import_fd(info.fd, info.handleType, temporary);
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn create_sampler_ycbcr_conversion(
        device: sys::VkDevice,
        p_create_info: *const sys::VkSamplerYcbcrConversionCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_ycbcr_conversion: *mut sys::VkSamplerYcbcrConversion,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_ycbcr_conversion.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let ci = &*p_create_info;
        let mut format = ci.format;
        walk_pnext(ci.pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_EXTERNAL_FORMAT_ANDROID {
                let ef = &*(node as *const android::VkExternalFormatANDROID);
                if ef.external_format != 0 && format == sys::VK_FORMAT_UNDEFINED {
                    format = android::external_format_to_internal_vk_format(ef.external_format);
                }
            }
        });
        let state = SamplerYcbcrConversionState {
            format,
            ycbcr_model: ci.ycbcrModel,
            ycbcr_range: ci.ycbcrRange,
            components: ci.components,
            x_chroma_offset: ci.xChromaOffset,
            y_chroma_offset: ci.yChromaOffset,
            chroma_filter: ci.chromaFilter,
            force_explicit_reconstruction: ci.forceExplicitReconstruction != 0,
        };
        let dev = &*(device as *const VrooomDevice);
        let mut guard = dev.pools.ycbcr_conversions.lock().unpoisoned();
        let Some((slot, gen)) = guard.insert(state) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_ycbcr_conversion =
            GenHandle::pack(HandleKind::SamplerYcbcrConversion, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn destroy_sampler_ycbcr_conversion(
        device: sys::VkDevice,
        ycbcr_conversion: sys::VkSamplerYcbcrConversion,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || ycbcr_conversion.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(ycbcr_conversion);
        dev.pools
            .remove_object_name(sys::VK_OBJECT_TYPE_SAMPLER_YCBCR_CONVERSION, h.0);
        if h.matches_kind(HandleKind::SamplerYcbcrConversion) {
            let mut guard = dev.pools.ycbcr_conversions.lock().unpoisoned();
            guard.remove(h.slot(), h.generation());
        }
    }

    pub(crate) unsafe fn destroy_semaphore(
        device: sys::VkDevice,
        semaphore: sys::VkSemaphore,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || semaphore.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(semaphore);
        dev.pools
            .remove_object_name(sys::VK_OBJECT_TYPE_SEMAPHORE, h.0);
        if h.matches_kind(HandleKind::Semaphore) {
            dev.pools
                .semaphores
                .lock()
                .unpoisoned()
                .remove(h.slot(), h.generation());
        }
    }

    pub(crate) unsafe fn create_fence(
        device: sys::VkDevice,
        p_create_info: *const sys::VkFenceCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_fence: *mut sys::VkFence,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_fence.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let ci = &*p_create_info;
        let signaled = (ci.flags & sys::VK_FENCE_CREATE_SIGNALED_BIT) != 0;
        let mut export_handle_types: sys::VkExternalFenceHandleTypeFlags = 0;
        walk_pnext(ci.pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO {
                let exp = &*(node as *const sys::VkExportFenceCreateInfo);
                export_handle_types = exp.handleTypes;
            }
        });
        let mut fences = dev.pools.fences.lock().unpoisoned();
        let Some((slot, gen)) =
            fences.insert(Arc::new(FenceState::new_with_export_and_wake(
                signaled,
                export_handle_types,
                Some(Arc::clone(&dev.cp_shared.wake_notify)),
            )))
        else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_fence = GenHandle::pack(HandleKind::Fence, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn get_fence_fd_khr(
        device: sys::VkDevice,
        p_get_fd_info: *const sys::VkFenceGetFdInfoKHR,
        p_fd: *mut core::ffi::c_int,
    ) -> sys::VkResult {
        if device.is_null() || p_get_fd_info.is_null() || p_fd.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_get_fd_info;
        let h = GenHandle::from_raw_handle(info.fence);
        let f_opt = dev
            .pools
            .fences
            .lock()
            .unpoisoned()
            .get(h.slot(), h.generation())
            .cloned();
        let Some(f) = f_opt else {
            return sys::VK_ERROR_INVALID_EXTERNAL_HANDLE;
        };
        #[cfg(target_os = "android")]
        if info.handleType == sys::VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT {
            // Match Lavapipe (`lvp_pipe_export_sync_file`): wait for in-flight CPU work to
            // complete so returning `-1` (already-signaled sync_file) guarantees visibility.
            let _ = Self::device_wait_idle(device);
        }
        match f.export_fd(info.handleType) {
            Some(fd) => {
                *p_fd = fd;
                sys::VK_SUCCESS
            }
            None => sys::VK_ERROR_TOO_MANY_OBJECTS,
        }
    }

    pub(crate) unsafe fn import_fence_fd_khr(
        device: sys::VkDevice,
        p_import_fence_fd_info: *const sys::VkImportFenceFdInfoKHR,
    ) -> sys::VkResult {
        if device.is_null() || p_import_fence_fd_info.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_import_fence_fd_info;
        let h = GenHandle::from_raw_handle(info.fence);
        let f_opt = dev
            .pools
            .fences
            .lock()
            .unpoisoned()
            .get(h.slot(), h.generation())
            .cloned();
        let Some(f) = f_opt else {
            return sys::VK_ERROR_INVALID_EXTERNAL_HANDLE;
        };
        let temporary = (info.flags & sys::VK_FENCE_IMPORT_TEMPORARY_BIT) != 0;
        if f.import_fd(info.fd, info.handleType, temporary) {
            sys::VK_SUCCESS
        } else {
            sys::VK_ERROR_INVALID_EXTERNAL_HANDLE
        }
    }

    pub(crate) unsafe fn destroy_fence(
        device: sys::VkDevice,
        fence: sys::VkFence,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || fence.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(fence);
        dev.pools
            .remove_object_name(sys::VK_OBJECT_TYPE_FENCE, h.0);
        if h.matches_kind(HandleKind::Fence) {
            dev.pools
                .fences
                .lock()
                .unpoisoned()
                .remove(h.slot(), h.generation());
        }
    }

    pub(crate) unsafe fn get_fence_status(device: sys::VkDevice, fence: sys::VkFence) -> sys::VkResult {
        if device.is_null() || fence.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(fence);
        let fences = dev.pools.fences.lock().unpoisoned();
        match fences.get(h.slot(), h.generation()) {
            Some(f) if f.is_signaled() => sys::VK_SUCCESS,
            Some(_) => sys::VK_NOT_READY,
            None => sys::VK_ERROR_DEVICE_LOST,
        }
    }

    pub(crate) unsafe fn reset_fences(
        device: sys::VkDevice,
        fence_count: u32,
        p_fences: *const sys::VkFence,
    ) -> sys::VkResult {
        if device.is_null() || p_fences.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let dev = &*(device as *const VrooomDevice);
        let fences = dev.pools.fences.lock().unpoisoned();
        for i in 0..fence_count as usize {
            let h = GenHandle::from_raw_handle(*p_fences.add(i));
            if let Some(f) = fences.get(h.slot(), h.generation()) {
                f.reset();
            }
        }
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn wait_for_fences(
        device: sys::VkDevice,
        fence_count: u32,
        p_fences: *const sys::VkFence,
        wait_all: sys::VkBool32,
        timeout: u64,
    ) -> sys::VkResult {
        if device.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        if fence_count == 0 {
            return sys::VK_SUCCESS;
        }
        if p_fences.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let dev = &*(device as *const VrooomDevice);
        let prof_t0 = if stats::profile_enabled() {
            stats::prof_touch_origin(dev.cp_shared.scheduler.config.worker_threads);
            Some(std::time::Instant::now())
        } else {
            None
        };
        let mut stack_list: [Option<Arc<FenceState>>; 8] = Default::default();
        let mut heap_list: Vec<Arc<FenceState>> = Vec::new();
        let mut stack_len = 0usize;
        {
            let fences = dev.pools.fences.lock().unpoisoned();
            let n = fence_count as usize;
            if n > 8 {
                heap_list.reserve(n);
            }
            for i in 0..n {
                let h = GenHandle::from_raw_handle(*p_fences.add(i));
                if let Some(f) = fences.get(h.slot(), h.generation()) {
                    if n <= 8 {
                        stack_list[stack_len] = Some(Arc::clone(f));
                        stack_len += 1;
                    } else {
                        heap_list.push(Arc::clone(f));
                    }
                }
            }
        }
        let ok = if (fence_count as usize) <= 8 {
            if stack_len == 1 {
                stack_list[0].as_ref().unwrap().wait_ns(timeout)
            } else {
                let slice: Vec<Arc<FenceState>> = stack_list[..stack_len]
                    .iter()
                    .filter_map(|o| o.clone())
                    .collect();
                FenceState::wait_many(&slice, wait_all != 0, timeout, &dev.cp_shared.wake_notify)
            }
        } else {
            FenceState::wait_many(&heap_list, wait_all != 0, timeout, &dev.cp_shared.wake_notify)
        };
        let res = if ok { sys::VK_SUCCESS } else { sys::VK_TIMEOUT };
        if let Some(t0) = prof_t0 {
            stats::PROF
                .fence_wait_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            stats::PROF.fence_waits.fetch_add(1, Ordering::Relaxed);
        }
        res
    }

    pub(crate) unsafe fn queue_submit(
        queue: sys::VkQueue,
        submit_count: u32,
        p_submits: *const sys::VkSubmitInfo,
        fence: sys::VkFence,
    ) -> sys::VkResult {
        if queue.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let q = &*(queue as *const VrooomQueue);
        let dev = &*q.device;
        let submit_flow = if perfetto::level_enabled(perfetto::TraceLevel::Frame) {
            perfetto::next_flow_id()
        } else {
            0
        };
        let _trace_sub = perfetto::scope_frame_flow(
            perfetto::Category::Api,
            perfetto::EventName::QueueSubmit,
            submit_flow,
            false,
        );
        stats::STATS.submits.fetch_add(submit_count as u64, Ordering::Relaxed);
        stats::maybe_dump(&dev.pools);

        let fence_arc = if !fence.is_null() {
            let h = GenHandle::from_raw_handle(fence);
            dev.pools
                .fences
                .lock()
                .unpoisoned()
                .get(h.slot(), h.generation())
                .cloned()
        } else {
            None
        };

        if submit_count == 0 {
            if let Some(f) = fence_arc {
                // Vulkan §6.4: a fence passed with submitCount == 0 must signal only after
                // all previously submitted work on this queue completes in FIFO order.
                let submit_seq = dev.cp_shared.submitted_count.fetch_add(1, Ordering::AcqRel) + 1;
                let mut pkt = SubmitPacket {
                    epoch: dev.cp_shared.next_epoch.fetch_add(1, Ordering::AcqRel),
                    submit_seq,
                    queue_index: q.queue_index,
                    cmd_buffers: [core::ptr::null(); SUBMIT_INLINE_CMDS],
                    cmd_count: 0,
                    extra_cmds: Vec::new(),
                    wait_semaphores: Default::default(),
                    wait_values: [0; 8],
                    wait_sem_count: 0,
                    extra_waits: Vec::new(),
                    signal_semaphores: Default::default(),
                    signal_values: [0; 8],
                    signal_sem_count: 0,
                    extra_signals: Vec::new(),
                    fence: Some(f),
                    trace_flow_id: submit_flow,
                };
                loop {
                    match dev.cp_shared.submit_ring.try_push(pkt) {
                        Ok(()) => break,
                        Err(returned) => {
                            pkt = returned;
                            dev.cp_shared.wake_notify.notify_all();
                            thread::yield_now();
                        }
                    }
                }
                dev.cp_shared.wake_notify.notify_all();
            }
            return sys::VK_SUCCESS;
        }
        if p_submits.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }

        let mut pushed_any = false;
        for s in 0..submit_count as usize {
            let sub = &*p_submits.add(s);
            let is_last = s + 1 == submit_count as usize;
            let has_waits = sub.waitSemaphoreCount > 0 && !sub.pWaitSemaphores.is_null();
            let has_signals = sub.signalSemaphoreCount > 0 && !sub.pSignalSemaphores.is_null();
            let has_fence = is_last && fence_arc.is_some();
            let total_cmds = if sub.pCommandBuffers.is_null() {
                0
            } else {
                sub.commandBufferCount as usize
            };
            if !has_waits && !has_signals && !has_fence {
                let mut all_empty = true;
                for i in 0..total_cmds {
                    let cb_ptr = *sub.pCommandBuffers.add(i) as *const VrooomCommandBuffer;
                    if !cb_ptr.is_null() && !(*cb_ptr).tokens.is_empty() {
                        all_empty = false;
                        break;
                    }
                }
                if all_empty {
                    continue;
                }
            }
            let mut tl_wait_vals: *const u64 = core::ptr::null();
            let mut tl_wait_cnt = 0usize;
            let mut tl_sig_vals: *const u64 = core::ptr::null();
            let mut tl_sig_cnt = 0usize;
            if !sub.pNext.is_null() {
                walk_pnext(sub.pNext, |node| {
                    if (*node).sType == sys::VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO {
                        let tsi = &*(node as *const sys::VkTimelineSemaphoreSubmitInfo);
                        tl_wait_vals = tsi.pWaitSemaphoreValues;
                        tl_wait_cnt = tsi.waitSemaphoreValueCount as usize;
                        tl_sig_vals = tsi.pSignalSemaphoreValues;
                        tl_sig_cnt = tsi.signalSemaphoreValueCount as usize;
                    }
                });
            }
            let mut wait_semaphores: [Option<Arc<SemaphoreState>>; 8] = Default::default();
            let mut wait_values = [0u64; 8];
            let mut wait_sem_count = 0usize;
            let mut extra_waits: Vec<(Arc<SemaphoreState>, u64)> = Vec::new();
            let mut signal_semaphores: [Option<Arc<SemaphoreState>>; 8] = Default::default();
            let mut signal_values = [0u64; 8];
            let mut signal_sem_count = 0usize;
            let mut extra_signals: Vec<(Arc<SemaphoreState>, u64)> = Vec::new();
            if has_waits || has_signals {
                let sems = dev.pools.semaphores.lock().unpoisoned();
                if has_waits {
                    let n = sub.waitSemaphoreCount as usize;
                    for i in 0..n {
                        let h = GenHandle::from_raw_handle(*sub.pWaitSemaphores.add(i));
                        let val = if !tl_wait_vals.is_null() && i < tl_wait_cnt {
                            *tl_wait_vals.add(i)
                        } else {
                            0
                        };
                        if let Some(sem) = sems.get(h.slot(), h.generation()) {
                            if wait_sem_count < 8 {
                                wait_semaphores[wait_sem_count] = Some(Arc::clone(sem));
                                wait_values[wait_sem_count] = val;
                                wait_sem_count += 1;
                            } else {
                                extra_waits.push((Arc::clone(sem), val));
                            }
                        }
                    }
                }
                if has_signals {
                    let n = sub.signalSemaphoreCount as usize;
                    for i in 0..n {
                        let h = GenHandle::from_raw_handle(*sub.pSignalSemaphores.add(i));
                        let val = if !tl_sig_vals.is_null() && i < tl_sig_cnt {
                            *tl_sig_vals.add(i)
                        } else {
                            0
                        };
                        if let Some(sem) = sems.get(h.slot(), h.generation()) {
                            if signal_sem_count < 8 {
                                signal_semaphores[signal_sem_count] = Some(Arc::clone(sem));
                                signal_values[signal_sem_count] = val;
                                signal_sem_count += 1;
                            } else {
                                extra_signals.push((Arc::clone(sem), val));
                            }
                        }
                    }
                }
            }
            let inline_cmds = total_cmds.min(SUBMIT_INLINE_CMDS);
            let mut extra_cmds = if total_cmds > SUBMIT_INLINE_CMDS {
                let Some(v) = try_vec_with_capacity(total_cmds - SUBMIT_INLINE_CMDS) else {
                    return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
                };
                v
            } else {
                Vec::new()
            };
            let submit_seq = dev.cp_shared.submitted_count.fetch_add(1, Ordering::AcqRel) + 1;
            let mut pkt = SubmitPacket {
                epoch: dev.cp_shared.next_epoch.fetch_add(1, Ordering::AcqRel),
                submit_seq,
                queue_index: q.queue_index,
                cmd_buffers: [core::ptr::null(); SUBMIT_INLINE_CMDS],
                cmd_count: inline_cmds,
                extra_cmds: Vec::new(),
                wait_semaphores,
                wait_values,
                wait_sem_count,
                extra_waits,
                signal_semaphores,
                signal_values,
                signal_sem_count,
                extra_signals,
                fence: if is_last { fence_arc.clone() } else { None },
                trace_flow_id: if s == 0 { submit_flow } else { 0 },
            };
            if total_cmds > 0 {
                for i in 0..inline_cmds {
                    let cb_ptr = *sub.pCommandBuffers.add(i) as *const VrooomCommandBuffer;
                    if !cb_ptr.is_null() {
                        (*cb_ptr)
                            .last_submit_seq
                            .fetch_max(submit_seq, Ordering::AcqRel);
                    }
                    pkt.cmd_buffers[i] = cb_ptr;
                }
                for i in inline_cmds..total_cmds {
                    let cb_ptr = *sub.pCommandBuffers.add(i) as *const VrooomCommandBuffer;
                    if !cb_ptr.is_null() {
                        (*cb_ptr)
                            .last_submit_seq
                            .fetch_max(submit_seq, Ordering::AcqRel);
                    }
                    extra_cmds.push(cb_ptr);
                }
                pkt.extra_cmds = extra_cmds;
            }
            loop {
                match dev.cp_shared.submit_ring.try_push(pkt) {
                    Ok(()) => break,
                    Err(returned) => {
                        pkt = returned;
                        dev.cp_shared.wake_cp();
                        thread::yield_now();
                    }
                }
            }
            pushed_any = true;
        }
        if pushed_any {
            dev.cp_shared.wake_cp();
        }
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn queue_submit2(
        queue: sys::VkQueue,
        submit_count: u32,
        p_submits: *const sys::VkSubmitInfo2,
        fence: sys::VkFence,
    ) -> sys::VkResult {
        if queue.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let q = &*(queue as *const VrooomQueue);
        let dev = &*q.device;
        let submit_flow = if perfetto::level_enabled(perfetto::TraceLevel::Frame) {
            perfetto::next_flow_id()
        } else {
            0
        };
        let _trace_sub = perfetto::scope_frame_flow(
            perfetto::Category::Api,
            perfetto::EventName::QueueSubmit,
            submit_flow,
            false,
        );
        stats::STATS
            .submits
            .fetch_add(submit_count as u64, Ordering::Relaxed);
        stats::maybe_dump(&dev.pools);

        let fence_arc = if !fence.is_null() {
            let h = GenHandle::from_raw_handle(fence);
            dev.pools
                .fences
                .lock()
                .unpoisoned()
                .get(h.slot(), h.generation())
                .cloned()
        } else {
            None
        };

        if submit_count == 0 {
            if let Some(f) = fence_arc {
                // Vulkan §6.4: a fence passed with submitCount == 0 must signal only after
                // all previously submitted work on this queue completes in FIFO order.
                let submit_seq = dev.cp_shared.submitted_count.fetch_add(1, Ordering::AcqRel) + 1;
                let mut pkt = SubmitPacket {
                    epoch: dev.cp_shared.next_epoch.fetch_add(1, Ordering::AcqRel),
                    submit_seq,
                    queue_index: q.queue_index,
                    cmd_buffers: [core::ptr::null(); SUBMIT_INLINE_CMDS],
                    cmd_count: 0,
                    extra_cmds: Vec::new(),
                    wait_semaphores: Default::default(),
                    wait_values: [0; 8],
                    wait_sem_count: 0,
                    extra_waits: Vec::new(),
                    signal_semaphores: Default::default(),
                    signal_values: [0; 8],
                    signal_sem_count: 0,
                    extra_signals: Vec::new(),
                    fence: Some(f),
                    trace_flow_id: submit_flow,
                };
                loop {
                    match dev.cp_shared.submit_ring.try_push(pkt) {
                        Ok(()) => break,
                        Err(returned) => {
                            pkt = returned;
                            dev.cp_shared.wake_notify.notify_all();
                            thread::yield_now();
                        }
                    }
                }
                dev.cp_shared.wake_notify.notify_all();
            }
            return sys::VK_SUCCESS;
        }
        if p_submits.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }

        let mut pushed_any = false;
        for s in 0..submit_count as usize {
            let sub = &*p_submits.add(s);
            let is_last = s + 1 == submit_count as usize;
            let has_waits = sub.waitSemaphoreInfoCount > 0 && !sub.pWaitSemaphoreInfos.is_null();
            let has_signals =
                sub.signalSemaphoreInfoCount > 0 && !sub.pSignalSemaphoreInfos.is_null();
            let has_fence = is_last && fence_arc.is_some();
            let total_cmds = if sub.pCommandBufferInfos.is_null() {
                0
            } else {
                sub.commandBufferInfoCount as usize
            };
            if !has_waits && !has_signals && !has_fence {
                let mut all_empty = true;
                for i in 0..total_cmds {
                    let cb_info = &*sub.pCommandBufferInfos.add(i);
                    let cb_ptr = cb_info.commandBuffer as *const VrooomCommandBuffer;
                    if !cb_ptr.is_null() && !(*cb_ptr).tokens.is_empty() {
                        all_empty = false;
                        break;
                    }
                }
                if all_empty {
                    continue;
                }
            }
            let mut wait_semaphores: [Option<Arc<SemaphoreState>>; 8] = Default::default();
            let mut wait_values = [0u64; 8];
            let mut wait_sem_count = 0usize;
            let mut extra_waits: Vec<(Arc<SemaphoreState>, u64)> = Vec::new();
            let mut signal_semaphores: [Option<Arc<SemaphoreState>>; 8] = Default::default();
            let mut signal_values = [0u64; 8];
            let mut signal_sem_count = 0usize;
            let mut extra_signals: Vec<(Arc<SemaphoreState>, u64)> = Vec::new();
            if has_waits || has_signals {
                let sems = dev.pools.semaphores.lock().unpoisoned();
                if has_waits {
                    let n = sub.waitSemaphoreInfoCount as usize;
                    for i in 0..n {
                        let info = &*sub.pWaitSemaphoreInfos.add(i);
                        let h = GenHandle::from_raw_handle(info.semaphore);
                        if let Some(sem) = sems.get(h.slot(), h.generation()) {
                            if wait_sem_count < 8 {
                                wait_semaphores[wait_sem_count] = Some(Arc::clone(sem));
                                wait_values[wait_sem_count] = info.value;
                                wait_sem_count += 1;
                            } else {
                                extra_waits.push((Arc::clone(sem), info.value));
                            }
                        }
                    }
                }
                if has_signals {
                    let n = sub.signalSemaphoreInfoCount as usize;
                    for i in 0..n {
                        let info = &*sub.pSignalSemaphoreInfos.add(i);
                        let h = GenHandle::from_raw_handle(info.semaphore);
                        if let Some(sem) = sems.get(h.slot(), h.generation()) {
                            if signal_sem_count < 8 {
                                signal_semaphores[signal_sem_count] = Some(Arc::clone(sem));
                                signal_values[signal_sem_count] = info.value;
                                signal_sem_count += 1;
                            } else {
                                extra_signals.push((Arc::clone(sem), info.value));
                            }
                        }
                    }
                }
            }
            let inline_cmds = total_cmds.min(SUBMIT_INLINE_CMDS);
            let mut extra_cmds = if total_cmds > SUBMIT_INLINE_CMDS {
                let Some(v) = try_vec_with_capacity(total_cmds - SUBMIT_INLINE_CMDS) else {
                    return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
                };
                v
            } else {
                Vec::new()
            };
            let submit_seq = dev.cp_shared.submitted_count.fetch_add(1, Ordering::AcqRel) + 1;
            let mut pkt = SubmitPacket {
                epoch: dev.cp_shared.next_epoch.fetch_add(1, Ordering::AcqRel),
                submit_seq,
                queue_index: q.queue_index,
                cmd_buffers: [core::ptr::null(); SUBMIT_INLINE_CMDS],
                cmd_count: inline_cmds,
                extra_cmds: Vec::new(),
                wait_semaphores,
                wait_values,
                wait_sem_count,
                extra_waits,
                signal_semaphores,
                signal_values,
                signal_sem_count,
                extra_signals,
                fence: if is_last { fence_arc.clone() } else { None },
                trace_flow_id: if s == 0 { submit_flow } else { 0 },
            };
            if total_cmds > 0 {
                for i in 0..inline_cmds {
                    let cb_info = &*sub.pCommandBufferInfos.add(i);
                    let cb_ptr = cb_info.commandBuffer as *const VrooomCommandBuffer;
                    if !cb_ptr.is_null() {
                        (*cb_ptr)
                            .last_submit_seq
                            .fetch_max(submit_seq, Ordering::AcqRel);
                    }
                    pkt.cmd_buffers[i] = cb_ptr;
                }
                for i in inline_cmds..total_cmds {
                    let cb_info = &*sub.pCommandBufferInfos.add(i);
                    let cb_ptr = cb_info.commandBuffer as *const VrooomCommandBuffer;
                    if !cb_ptr.is_null() {
                        (*cb_ptr)
                            .last_submit_seq
                            .fetch_max(submit_seq, Ordering::AcqRel);
                    }
                    extra_cmds.push(cb_ptr);
                }
                pkt.extra_cmds = extra_cmds;
            }
            loop {
                match dev.cp_shared.submit_ring.try_push(pkt) {
                    Ok(()) => break,
                    Err(returned) => {
                        pkt = returned;
                        dev.cp_shared.wake_cp();
                        thread::yield_now();
                    }
                }
            }
            pushed_any = true;
        }
        if pushed_any {
            dev.cp_shared.wake_cp();
        }
        sys::VK_SUCCESS
    }

    // ------------------------------------------------------------------------
    // Private Data (`VK_EXT_private_data` / Vulkan 1.3)
    // ------------------------------------------------------------------------

    pub(crate) unsafe fn create_private_data_slot(
        device: sys::VkDevice,
        _p_create_info: *const sys::VkPrivateDataSlotCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_private_data_slot: *mut sys::VkPrivateDataSlot,
    ) -> sys::VkResult {
        if device.is_null() || p_private_data_slot.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let mut slots = dev.pools.private_data_slots.lock().unpoisoned();
        let Some((slot, gen)) = slots.insert(PrivateDataSlotState::default()) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_private_data_slot =
            GenHandle::pack(HandleKind::PrivateDataSlot, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn destroy_private_data_slot(
        device: sys::VkDevice,
        private_data_slot: sys::VkPrivateDataSlot,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || private_data_slot.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(private_data_slot);
        dev.pools
            .remove_object_name(sys::VK_OBJECT_TYPE_PRIVATE_DATA_SLOT, h.0);
        if h.matches_kind(HandleKind::PrivateDataSlot) {
            dev.pools
                .private_data_slots
                .lock()
                .unpoisoned()
                .remove(h.slot(), h.generation());
        }
    }

    pub(crate) unsafe fn set_private_data(
        device: sys::VkDevice,
        object_type: sys::VkObjectType,
        object_handle: u64,
        private_data_slot: sys::VkPrivateDataSlot,
        data: u64,
    ) -> sys::VkResult {
        if device.is_null() || private_data_slot.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(private_data_slot);
        let slots = dev.pools.private_data_slots.lock().unpoisoned();
        let Some(slot) = slots.get(h.slot(), h.generation()) else {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        };
        slot.entries
            .lock()
            .unpoisoned()
            .insert((object_type as u32, object_handle), data);
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn get_private_data(
        device: sys::VkDevice,
        object_type: sys::VkObjectType,
        object_handle: u64,
        private_data_slot: sys::VkPrivateDataSlot,
        p_data: *mut u64,
    ) {
        if p_data.is_null() {
            return;
        }
        *p_data = 0;
        if device.is_null() || private_data_slot.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(private_data_slot);
        let slots = dev.pools.private_data_slots.lock().unpoisoned();
        if let Some(slot) = slots.get(h.slot(), h.generation()) {
            if let Some(&val) = slot
                .entries
                .lock()
                .unpoisoned()
                .get(&(object_type as u32, object_handle))
            {
                *p_data = val;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Debug Utils (`VK_EXT_debug_utils`) & Debug Report (`VK_EXT_debug_report`)
    // ------------------------------------------------------------------------

    pub(crate) unsafe fn create_debug_utils_messenger_ext(
        instance: sys::VkInstance,
        p_create_info: *const sys::VkDebugUtilsMessengerCreateInfoEXT,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_messenger: *mut sys::VkDebugUtilsMessengerEXT,
    ) -> sys::VkResult {
        if instance.is_null() || p_create_info.is_null() || p_messenger.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let inst = &*(instance as *const VrooomInstance);
        let ci = &*p_create_info;
        let id = inst.next_debug_id.fetch_add(1, Ordering::AcqRel);
        inst.debug_messengers
            .lock()
            .unpoisoned()
            .push(DebugUtilsMessengerEntry {
                id,
                severity: ci.messageSeverity,
                msg_type: ci.messageType,
                callback: ci.pfnUserCallback,
                user_data: ci.pUserData,
            });
        inst.debug_messenger_count.fetch_add(1, Ordering::Release);
        *p_messenger = id as usize as sys::VkDebugUtilsMessengerEXT;
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn destroy_debug_utils_messenger_ext(
        instance: sys::VkInstance,
        messenger: sys::VkDebugUtilsMessengerEXT,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if instance.is_null() || messenger.is_null() {
            return;
        }
        let inst = &*(instance as *const VrooomInstance);
        let id = messenger as usize as u64;
        let mut guard = inst.debug_messengers.lock().unpoisoned();
        guard.retain(|e| e.id != id);
        inst.debug_messenger_count
            .store(guard.len() as u32, Ordering::Release);
    }

    pub(crate) unsafe fn submit_debug_utils_message_ext(
        instance: sys::VkInstance,
        message_severity: sys::VkDebugUtilsMessageSeverityFlagBitsEXT,
        message_types: sys::VkDebugUtilsMessageTypeFlagsEXT,
        p_callback_data: *const sys::VkDebugUtilsMessengerCallbackDataEXT,
    ) {
        if instance.is_null() || p_callback_data.is_null() {
            return;
        }
        let inst = &*(instance as *const VrooomInstance);
        let targets: Vec<(sys::PFN_vkDebugUtilsMessengerCallbackEXT, *mut c_void)> = {
            let guard = inst.debug_messengers.lock().unpoisoned();
            guard
                .iter()
                .filter(|e| (e.severity & message_severity) != 0 && (e.msg_type & message_types) != 0)
                .map(|e| (e.callback, e.user_data))
                .collect()
        };
        for (cb, ud) in targets {
            if let Some(f) = cb {
                let _ = f(message_severity, message_types, p_callback_data, ud);
            }
        }
    }

    pub(crate) unsafe fn set_debug_utils_object_name_ext(
        device: sys::VkDevice,
        p_name_info: *const sys::VkDebugUtilsObjectNameInfoEXT,
    ) -> sys::VkResult {
        if device.is_null() || p_name_info.is_null() {
            return sys::VK_SUCCESS;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_name_info;
        let key = (info.objectType as u32, info.objectHandle);
        const MAX_DEBUG_OBJECT_NAMES: usize = 4096;
        if info.pObjectName.is_null() {
            dev.pools
                .remove_object_name(info.objectType, info.objectHandle);
        } else {
            let name = CStr::from_ptr(info.pObjectName).to_string_lossy();
            if name.is_empty() {
                dev.pools
                    .remove_object_name(info.objectType, info.objectHandle);
            } else {
                crate::perfetto::record_object_name(key.0, key.1, &name);
                dev.pools.has_object_names.store(true, Ordering::Relaxed);
                let mut map = dev.pools.object_names.lock().unpoisoned();
                if map.len() < MAX_DEBUG_OBJECT_NAMES || map.contains_key(&key) {
                    let mut n = name.len().min(128);
                    while n > 0 && !name.is_char_boundary(n) {
                        n -= 1;
                    }
                    map.insert(key, name[..n].to_string());
                }
            }
        }
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn set_debug_utils_object_tag_ext(
        _device: sys::VkDevice,
        _p_tag_info: *const sys::VkDebugUtilsObjectTagInfoEXT,
    ) -> sys::VkResult {
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn queue_begin_debug_utils_label_ext(
        _queue: sys::VkQueue,
        p_label_info: *const sys::VkDebugUtilsLabelEXT,
    ) {
        let name = if !p_label_info.is_null() && !(*p_label_info).pLabelName.is_null() {
            CStr::from_ptr((*p_label_info).pLabelName).to_string_lossy()
        } else {
            std::borrow::Cow::Borrowed("QueueLabel")
        };
        crate::perfetto::begin_debug_label(crate::perfetto::Category::Api, &name);
    }

    pub(crate) unsafe fn queue_end_debug_utils_label_ext(_queue: sys::VkQueue) {
        crate::perfetto::end_debug_label(crate::perfetto::Category::Api);
    }

    pub(crate) unsafe fn queue_insert_debug_utils_label_ext(
        _queue: sys::VkQueue,
        p_label_info: *const sys::VkDebugUtilsLabelEXT,
    ) {
        let name = if !p_label_info.is_null() && !(*p_label_info).pLabelName.is_null() {
            CStr::from_ptr((*p_label_info).pLabelName).to_string_lossy()
        } else {
            std::borrow::Cow::Borrowed("QueueMarker")
        };
        crate::perfetto::insert_debug_label(crate::perfetto::Category::Api, &name);
    }

    pub(crate) unsafe fn cmd_begin_debug_utils_label_ext(
        command_buffer: sys::VkCommandBuffer,
        p_label_info: *const sys::VkDebugUtilsLabelEXT,
    ) {
        if command_buffer.is_null() || p_label_info.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let info = &*p_label_info;
        let name = if !info.pLabelName.is_null() {
            CStr::from_ptr(info.pLabelName).to_string_lossy()
        } else {
            std::borrow::Cow::Borrowed("CmdLabel")
        };
        let payload = CmdDebugUtilsLabelPayload::from_name_and_color(&name, info.color);
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::BeginDebugUtilsLabelEXT, 0, &payload);
    }

    pub(crate) unsafe fn cmd_end_debug_utils_label_ext(command_buffer: sys::VkCommandBuffer) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(CmdOpcode::EndDebugUtilsLabelEXT, 0, &());
    }

    pub(crate) unsafe fn cmd_insert_debug_utils_label_ext(
        command_buffer: sys::VkCommandBuffer,
        p_label_info: *const sys::VkDebugUtilsLabelEXT,
    ) {
        if command_buffer.is_null() || p_label_info.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let info = &*p_label_info;
        let name = if !info.pLabelName.is_null() {
            CStr::from_ptr(info.pLabelName).to_string_lossy()
        } else {
            std::borrow::Cow::Borrowed("CmdMarker")
        };
        let payload = CmdDebugUtilsLabelPayload::from_name_and_color(&name, info.color);
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::InsertDebugUtilsLabelEXT, 0, &payload);
    }

    pub(crate) unsafe fn create_debug_report_callback_ext(
        instance: sys::VkInstance,
        p_create_info: *const sys::VkDebugReportCallbackCreateInfoEXT,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_callback: *mut sys::VkDebugReportCallbackEXT,
    ) -> sys::VkResult {
        if instance.is_null() || p_create_info.is_null() || p_callback.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let inst = &*(instance as *const VrooomInstance);
        let ci = &*p_create_info;
        let id = inst.next_debug_id.fetch_add(1, Ordering::AcqRel);
        inst.debug_reports
            .lock()
            .unpoisoned()
            .push(DebugReportCallbackEntry {
                id,
                flags: ci.flags,
                callback: ci.pfnCallback,
                user_data: ci.pUserData,
            });
        *p_callback = id as usize as sys::VkDebugReportCallbackEXT;
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn destroy_debug_report_callback_ext(
        instance: sys::VkInstance,
        callback: sys::VkDebugReportCallbackEXT,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if instance.is_null() || callback.is_null() {
            return;
        }
        let inst = &*(instance as *const VrooomInstance);
        let id = callback as usize as u64;
        inst.debug_reports.lock().unpoisoned().retain(|e| e.id != id);
    }

    pub(crate) unsafe fn debug_report_message_ext(
        instance: sys::VkInstance,
        flags: sys::VkDebugReportFlagsEXT,
        object_type: sys::VkDebugReportObjectTypeEXT,
        object: u64,
        location: usize,
        message_code: i32,
        p_layer_prefix: *const c_char,
        p_message: *const c_char,
    ) {
        if instance.is_null() {
            return;
        }
        let inst = &*(instance as *const VrooomInstance);
        let targets: Vec<(sys::PFN_vkDebugReportCallbackEXT, *mut c_void)> = {
            let guard = inst.debug_reports.lock().unpoisoned();
            guard
                .iter()
                .filter(|e| (e.flags & flags) != 0)
                .map(|e| (e.callback, e.user_data))
                .collect()
        };
        for (cb, ud) in targets {
            if let Some(f) = cb {
                let _ = f(
                    flags,
                    object_type,
                    object,
                    location,
                    message_code,
                    p_layer_prefix,
                    p_message,
                    ud,
                );
            }
        }
    }

}
