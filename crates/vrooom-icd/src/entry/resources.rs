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

//! Device/queue lifecycle, device memory, buffers, images, views, render passes, and framebuffers.
//!
//! ## Sections
//! - `emit_device_memory_report` / `emit_address_binding_report` / `apply_drm_modifier_explicit_layout`:
//!   memory telemetry, DRM modifier layout validation, and hardened memory scrub
//! - Device & Queue Lifecycle (`create_device`, `destroy_device`, `get_device_queue*`, `*_wait_idle`)
//! - Device Memory (`allocate_memory`, `free_memory`, `map_memory*`, `get_memory_fd*`,
//!   `get_image_drm_format_modifier_properties_ext`)
//! - Buffers, Images & Views (`create_buffer*`, `create_image*`, `bind_*_memory*`, `create_*_view`)
//! - Render Passes & Framebuffers (`create_render_pass*`, `create_framebuffer`)

use crate::*;

#[inline]
pub(crate) unsafe fn emit_device_memory_report(
    dev: &VrooomDevice,
    event_type: sys::VkDeviceMemoryReportEventTypeEXT,
    memory_object_id: u64,
    size: u64,
    object_type: sys::VkObjectType,
    object_handle: u64,
    heap_index: u32,
) {
    if dev.memory_report_callbacks.is_empty() {
        return;
    }
    let data = sys::VkDeviceMemoryReportCallbackDataEXT {
        sType: sys::VK_STRUCTURE_TYPE_DEVICE_MEMORY_REPORT_CALLBACK_DATA_EXT,
        pNext: core::ptr::null_mut(),
        flags: 0,
        type_: event_type,
        memoryObjectId: memory_object_id,
        size,
        objectType: object_type,
        objectHandle: object_handle,
        heapIndex: heap_index,
    };
    for cb in &dev.memory_report_callbacks {
        if let Some(f) = cb.callback {
            f(&data, cb.user_data);
        }
    }
}

#[inline]
pub(crate) unsafe fn emit_address_binding_report(
    dev: &VrooomDevice,
    base_address: u64,
    size: u64,
    binding_type: sys::VkDeviceAddressBindingTypeEXT,
    object_type: sys::VkObjectType,
    object_handle: u64,
) {
    if dev.physical_device.is_null() {
        return;
    }
    let pd = &*dev.physical_device;
    if pd.instance.is_null() {
        return;
    }
    let inst = &*pd.instance;
    if inst.debug_messenger_count.load(Ordering::Relaxed) == 0 {
        return;
    }
    let targets: Vec<(sys::PFN_vkDebugUtilsMessengerCallbackEXT, *mut c_void)> = {
        let guard = inst.debug_messengers.lock().unpoisoned();
        guard
            .iter()
            .filter(|e| {
                (e.msg_type & sys::VK_DEBUG_UTILS_MESSAGE_TYPE_DEVICE_ADDRESS_BINDING_BIT_EXT) != 0
                    && (e.severity & sys::VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT) != 0
            })
            .map(|e| (e.callback, e.user_data))
            .collect()
    };
    if targets.is_empty() {
        return;
    }
    let ab_data = sys::VkDeviceAddressBindingCallbackDataEXT {
        sType: sys::VK_STRUCTURE_TYPE_DEVICE_ADDRESS_BINDING_CALLBACK_DATA_EXT,
        pNext: core::ptr::null_mut(),
        flags: 0,
        baseAddress: base_address,
        size,
        bindingType: binding_type,
    };
    let obj_info = sys::VkDebugUtilsObjectNameInfoEXT {
        sType: sys::VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT,
        pNext: core::ptr::null(),
        objectType: object_type,
        objectHandle: object_handle,
        pObjectName: core::ptr::null(),
    };
    let msg_id = c"VROOOM-ADDRESS-BINDING";
    let msg = c"Device address binding report";
    let cb_data = sys::VkDebugUtilsMessengerCallbackDataEXT {
        sType: sys::VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CALLBACK_DATA_EXT,
        pNext: &ab_data as *const _ as *const c_void,
        flags: 0,
        pMessageIdName: msg_id.as_ptr(),
        messageIdNumber: 0,
        pMessage: msg.as_ptr(),
        queueLabelCount: 0,
        pQueueLabels: core::ptr::null(),
        cmdBufLabelCount: 0,
        pCmdBufLabels: core::ptr::null(),
        objectCount: 1,
        pObjects: &obj_info,
    };
    for (cb, ud) in targets {
        if let Some(f) = cb {
            let _ = f(
                sys::VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT,
                sys::VK_DEBUG_UTILS_MESSAGE_TYPE_DEVICE_ADDRESS_BINDING_BIT_EXT,
                &cb_data,
                ud,
            );
        }
    }
}

fn prune_desc_buffer_ranges(dev: &VrooomDevice, mem_ptr: u64, mem_size: u64) {
    if mem_ptr == 0 || mem_size == 0 {
        return;
    }
    let mem_end = mem_ptr.saturating_add(mem_size);
    let mut dbr = dev.pools.desc_buffer_ranges.lock().unpoisoned();
    if !dbr.is_empty() {
        dbr.retain(|&(_, ptr, sz)| {
            let end = ptr.saturating_add(sz);
            end <= mem_ptr || ptr >= mem_end
        });
    }
}

#[cfg(feature = "hardened")]
pub(crate) fn scrub_freed_memory_range(
    dev: &VrooomDevice,
    mem_ptr: u64,
    mem_size: u64,
    mem_handle: Option<GenHandle>,
) {
    if mem_ptr == 0 || mem_size == 0 {
        return;
    }
    let mem_end = mem_ptr.saturating_add(mem_size);
    let in_mem = |p: *const u8| -> bool {
        let a = p as u64;
        a >= mem_ptr && a < mem_end
    };
    // Hold the exclusive host-reader lock across all slab scrubs so no concurrent
    // `vkUpdateDescriptorSets` / template update holds a lock-free `&T` while we mutate
    // `buffers`/`image_views`/`buffer_views`, and no host thread can copy a stale pointer
    // into `desc_sets` or `desc_buffer_ranges` after scrubbing finishes.
    let _host_w = dev.pools.hardened_host_read_lock.write().unpoisoned();
    vrooom_jit::unregister_as_ranges_in(mem_ptr, mem_size);
    prune_desc_buffer_ranges(dev, mem_ptr, mem_size);
    dev.pools
        .buffers
        .lock()
        .unpoisoned()
        .for_each_live_mut(|b| {
            if in_mem(b.bound_ptr) {
                b.bound_ptr = core::ptr::null_mut();
                b.bound_size = 0;
            }
        });
    dev.pools
        .images
        .lock()
        .unpoisoned()
        .for_each_live_mut(|img| {
            if in_mem(img.bound_ptr) {
                img.bound_ptr = core::ptr::null_mut();
                img.bound_size = 0;
            }
            for p in 0..3 {
                if in_mem(img.plane_ptrs[p]) {
                    img.plane_ptrs[p] = core::ptr::null_mut();
                    img.plane_sizes[p] = 0;
                }
                if mem_handle.is_some() && img.plane_mems[p] == mem_handle {
                    img.plane_mems[p] = None;
                }
            }
            if mem_handle.is_some() && img.bound_mem == mem_handle {
                img.bound_mem = None;
            }
        });
    dev.pools
        .image_views
        .lock()
        .unpoisoned()
        .for_each_live_mut(|iv| {
            if let Some(ref mut c) = iv.cached_desc_binding {
                if in_mem(c.ptr) {
                    c.ptr = core::ptr::null_mut();
                    c.size = 0;
                }
                for p in 0..2 {
                    if in_mem(c.plane_ptr(p)) {
                        c.scrub_ycbcr_plane(p);
                    }
                }
            }
        });
    dev.pools
        .buffer_views
        .lock()
        .unpoisoned()
        .for_each_live_mut(|bv| {
            if let Some(ref mut c) = bv.cached_desc_binding {
                if in_mem(c.ptr) {
                    c.ptr = core::ptr::null_mut();
                    c.size = 0;
                }
            }
        });
    dev.pools
        .accel_structs
        .lock()
        .unpoisoned()
        .for_each_live_mut(|a| {
            if in_mem(a.ptr) {
                vrooom_jit::unregister_as_range(a.ptr as u64);
                a.ptr = core::ptr::null_mut();
                a.size = 0;
            }
        });
    {
        let ds_slab = dev.pools.desc_sets.lock().unpoisoned();
        ds_slab.for_each_live_ref(|slot| {
            let mut ds = slot.inner.write().unpoisoned();
            let mut mutated = false;
            for b in &mut ds.buffers {
                if in_mem(b.ptr) {
                    b.ptr = core::ptr::null_mut();
                    b.size = 0;
                    mutated = true;
                }
            }
            for im in &mut ds.images {
                if in_mem(im.ptr) {
                    im.ptr = core::ptr::null_mut();
                    im.size = 0;
                    mutated = true;
                }
                for p in 0..2 {
                    if in_mem(im.plane_ptr(p)) {
                        im.scrub_ycbcr_plane(p);
                        mutated = true;
                    }
                }
            }
            let ext_hits = ds.ext.as_ref().is_some_and(|e| {
                e.buffers.pages.iter().flatten().any(|page| {
                    page.overlaps_va(mem_ptr, mem_end) && page.slots.iter().any(|b| in_mem(b.ptr))
                }) || e.images.pages.iter().flatten().any(|page| {
                    page.overlaps_va(mem_ptr, mem_end)
                        && page.slots.iter().any(|im| {
                            in_mem(im.ptr) || in_mem(im.plane_ptr(0)) || in_mem(im.plane_ptr(1))
                        })
                })
            });
            if ext_hits {
                if let Some(ref mut ext_arc) = ds.ext {
                    let ext = Arc::make_mut(ext_arc);
                    for p in 0..ext.buffers.pages.len() {
                        let page_hit = ext.buffers.pages[p].as_ref().is_some_and(|page| {
                            page.overlaps_va(mem_ptr, mem_end)
                                && page.slots.iter().any(|b| in_mem(b.ptr))
                        });
                        if page_hit {
                            if let Some(page) = ext.buffers.page_mut_if_allocated(p) {
                                for b in &mut page.slots {
                                    if in_mem(b.ptr) {
                                        b.ptr = core::ptr::null_mut();
                                        b.size = 0;
                                    }
                                }
                            }
                        }
                    }
                    for p in 0..ext.images.pages.len() {
                        let page_hit = ext.images.pages[p].as_ref().is_some_and(|page| {
                            page.overlaps_va(mem_ptr, mem_end)
                                && page.slots.iter().any(|im| {
                                    in_mem(im.ptr)
                                        || in_mem(im.plane_ptr(0))
                                        || in_mem(im.plane_ptr(1))
                                })
                        });
                        if page_hit {
                            if let Some(page) = ext.images.page_mut_if_allocated(p) {
                                for im in &mut page.slots {
                                    if in_mem(im.ptr) {
                                        im.ptr = core::ptr::null_mut();
                                        im.size = 0;
                                    }
                                    for pl in 0..2 {
                                        if in_mem(im.plane_ptr(pl)) {
                                            im.scrub_ycbcr_plane(pl);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    mutated = true;
                }
            }
            if mutated {
                slot.update_version.fetch_add(1, Ordering::Release);
            }
        });
    }
    dev.pools.buffer_epoch.fetch_add(1, Ordering::Release);
    dev.pools.descriptor_epoch.fetch_add(1, Ordering::Release);
    dev.cp_shared.mem_free_epoch.fetch_add(1, Ordering::Release);
}

pub(crate) fn apply_drm_modifier_explicit_layout(
    img: &mut ImageState,
    layouts: &[sys::VkSubresourceLayout],
) -> Result<(), sys::VkResult> {
    let bad = sys::VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT;
    let expected_planes = img.plane_count.max(1) as usize;
    if layouts.len() != expected_planes || img.mip_levels > 1 || img.samples > 1 {
        return Err(bad);
    }
    let layers = img.array_layers.max(1) as u64;
    if img.plane_count <= 1 {
        let l0 = &layouts[0];
        let bx = img.width.div_ceil(img.block_w.max(1) as u32) as u64;
        let min_row_bytes = bx.checked_mul(img.bpp.max(1) as u64).ok_or(bad)?;
        if l0.rowPitch < min_row_bytes || l0.rowPitch > u32::MAX as u64 {
            return Err(bad);
        }
        let row_pitch = l0.rowPitch as u32;
        let by = img.height.div_ceil(img.block_h.max(1) as u32) as u64;
        let min_slice = (row_pitch as u64).checked_mul(by).ok_or(bad)?;
        // ImageState derives 3D slice stride from `by * row_pitch`, so reject non-matching
        // depthPitch when depth > 1 and ignore depthPitch when depth == 1.
        if img.depth > 1 && l0.depthPitch != 0 && l0.depthPitch != min_slice {
            return Err(bad);
        }
        let one_layer = min_slice.checked_mul(img.depth.max(1) as u64).ok_or(bad)?;
        // Ignore arrayPitch when arrayLayers == 1; validate >= one_layer when arrayLayers > 1.
        let layer_stride = if img.array_layers > 1 {
            if l0.arrayPitch == 0 {
                one_layer
            } else if l0.arrayPitch < one_layer {
                return Err(bad);
            } else {
                l0.arrayPitch
            }
        } else {
            one_layer
        };
        let total_layers = layer_stride.checked_mul(layers).ok_or(bad)?;
        let total = l0.offset.checked_add(total_layers).ok_or(bad)?;
        img.mip_offsets[0] = l0.offset;
        img.mip_strides[0] = row_pitch;
        img.layer_stride = layer_stride;
        img.alloc_size = total.max(1);
    } else {
        let mut total_end = 0u64;
        for (pi, lp) in layouts.iter().enumerate() {
            let (pw, ph) = img.plane_dims(pi);
            let min_row_bytes = (pw as u64)
                .checked_mul(img.plane_bpps[pi].max(1) as u64)
                .ok_or(bad)?;
            if lp.rowPitch < min_row_bytes || lp.rowPitch > u32::MAX as u64 {
                return Err(bad);
            }
            let pitch = lp.rowPitch as u32;
            let one_layer = (pitch as u64).checked_mul(ph as u64).ok_or(bad)?;
            let layer_stride = if img.array_layers > 1 {
                if lp.arrayPitch == 0 {
                    one_layer
                } else if lp.arrayPitch < one_layer {
                    return Err(bad);
                } else {
                    lp.arrayPitch
                }
            } else {
                one_layer
            };
            let plane_span = layer_stride.checked_mul(layers).ok_or(bad)?;
            let plane_end = lp.offset.checked_add(plane_span).ok_or(bad)?;
            img.plane_offsets[pi] = lp.offset;
            img.plane_strides[pi] = pitch;
            img.plane_layer_strides[pi] = layer_stride;
            img.plane_alloc_sizes[pi] = if img.is_disjoint {
                plane_end
            } else {
                plane_span
            };
            total_end = total_end.max(plane_end);
        }
        // Plane 0 is sampled with the mip 0 stride; its offset is already part of plane_ptrs[0].
        img.mip_strides[0] = img.plane_strides[0];
        img.layer_stride = img.plane_layer_strides[0];
        img.alloc_size = total_end.max(1);
    }
    Ok(())
}

pub(crate) unsafe fn check_image_compression_control(_p_next: *const c_void) -> sys::VkResult {
    // Software driver creates all images uncompressed (`VK_IMAGE_COMPRESSION_DISABLED_EXT`);
    // per VK_EXT_image_compression_control, explicit/default fixed-rate requests fall back to
    // uncompressed cleanly rather than failing creation.
    sys::VK_SUCCESS
}

pub(crate) const GPL_ALL_SUBSETS: sys::VkGraphicsPipelineLibraryFlagsEXT =
    sys::VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT
        | sys::VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT
        | sys::VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT
        | sys::VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT;

impl VrooomDriver {
    // ------------------------------------------------------------------------
    // Device & Queue Lifecycle
    // ------------------------------------------------------------------------

    pub(crate) unsafe fn get_device_proc_addr(
        device: sys::VkDevice,
        p_name: *const c_char,
    ) -> sys::PFN_vkVoidFunction {
        if device.is_null() || p_name.is_null() {
            return None;
        }
        let Ok(name) = CStr::from_ptr(p_name).to_str() else {
            return None;
        };
        let dev = &*(device as *const VrooomDevice);
        let ext_enabled =
            |ext: &str| is_supported_extension(ext) && dev.enabled_extensions.contains(ext);
        #[cfg(target_os = "android")]
        if let Some(f) = android::lookup_android_device_proc(name, ext_enabled) {
            return Some(f);
        }
        dispatch::lookup_device_proc::<VrooomDriver>(name, VROOOM_API_VERSION, ext_enabled)
    }

    pub(crate) unsafe fn create_device(
        physical_device: sys::VkPhysicalDevice,
        p_create_info: *const sys::VkDeviceCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_device: *mut sys::VkDevice,
    ) -> sys::VkResult {
        if physical_device.is_null() || p_device.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        if !p_create_info.is_null() {
            let ci = &*p_create_info;
            if let Some(names) = checked_raw_slice(
                ci.ppEnabledExtensionNames,
                ci.enabledExtensionCount as usize,
            ) {
                for &p in names {
                    if p.is_null() {
                        return sys::VK_ERROR_EXTENSION_NOT_PRESENT;
                    }
                    let Ok(s) = CStr::from_ptr(p).to_str() else {
                        return sys::VK_ERROR_EXTENSION_NOT_PRESENT;
                    };
                    if !DEVICE_EXTENSIONS.contains(&s) {
                        return sys::VK_ERROR_EXTENSION_NOT_PRESENT;
                    }
                }
            }
        }
        if !p_create_info.is_null() && !validate_device_create_features(&*p_create_info) {
            return sys::VK_ERROR_FEATURE_NOT_PRESENT;
        }
        let mut dev = match VrooomDevice::try_create(physical_device as *const VrooomPhysicalDevice)
        {
            Ok(d) => d,
            Err(res) => return res,
        };
        let pd_ref = &*(physical_device as *const VrooomPhysicalDevice);
        if !pd_ref.instance.is_null() {
            dev.enabled_extensions
                .extend((*pd_ref.instance).enabled_extensions.iter().cloned());
        }
        if !p_create_info.is_null() {
            let ci = &*p_create_info;
            if let Some(names) = checked_raw_slice(
                ci.ppEnabledExtensionNames,
                ci.enabledExtensionCount as usize,
            ) {
                for &p in names {
                    if !p.is_null() {
                        if let Ok(s) = CStr::from_ptr(p).to_str() {
                            dev.enabled_extensions.insert(s.to_owned());
                        }
                    }
                }
            }
            walk_pnext(ci.pNext, |node| match (*node).sType {
                sys::VK_STRUCTURE_TYPE_DEVICE_DEVICE_MEMORY_REPORT_CREATE_INFO_EXT => {
                    let info = &*(node as *const sys::VkDeviceDeviceMemoryReportCreateInfoEXT);
                    if info.pfnUserCallback.is_some() {
                        dev.memory_report_callbacks
                            .push(DeviceMemoryReportCallback {
                                callback: info.pfnUserCallback,
                                user_data: info.pUserData,
                            });
                    }
                }
                sys::VK_STRUCTURE_TYPE_DEVICE_PIPELINE_BINARY_INTERNAL_CACHE_CONTROL_KHR => {
                    let cc = &*(node as *const sys::VkDevicePipelineBinaryInternalCacheControlKHR);
                    dev.disable_pipeline_binary_internal_cache = cc.disableInternalCache != 0;
                }
                _ => {}
            });
        }
        perfetto::init();
        *p_device = Box::into_raw(dev) as sys::VkDevice;
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn destroy_device(
        device: sys::VkDevice,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if !device.is_null() {
            let dev = Box::from_raw(device as *mut VrooomDevice);
            VrooomDevice::destroy_and_quarantine(dev);
        }
    }

    pub(crate) unsafe fn get_device_queue(
        device: sys::VkDevice,
        _queue_family_index: u32,
        queue_index: u32,
        p_queue: *mut sys::VkQueue,
    ) {
        if device.is_null() || p_queue.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        if queue_index == 1 {
            *p_queue =
                (&*dev.protected_queue as *const VrooomQueue as *mut VrooomQueue) as sys::VkQueue;
        } else {
            *p_queue = (&*dev.queue as *const VrooomQueue as *mut VrooomQueue) as sys::VkQueue;
        }
    }

    pub(crate) unsafe fn get_device_queue2(
        device: sys::VkDevice,
        p_queue_info: *const sys::VkDeviceQueueInfo2,
        p_queue: *mut sys::VkQueue,
    ) {
        if device.is_null() || p_queue_info.is_null() || p_queue.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_queue_info;
        if (info.flags & sys::VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT) != 0 || info.queueIndex == 1 {
            *p_queue =
                (&*dev.protected_queue as *const VrooomQueue as *mut VrooomQueue) as sys::VkQueue;
        } else {
            *p_queue = (&*dev.queue as *const VrooomQueue as *mut VrooomQueue) as sys::VkQueue;
        }
    }

    pub(crate) unsafe fn queue_wait_idle(queue: sys::VkQueue) -> sys::VkResult {
        if queue.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let q = &*(queue as *const VrooomQueue);
        Self::device_wait_idle(q.device as sys::VkDevice)
    }

    pub(crate) unsafe fn device_wait_idle(device: sys::VkDevice) -> sys::VkResult {
        if device.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let dev = &*(device as *const VrooomDevice);
        dev.cp_shared.wait_cp_idle();
        sys::VK_SUCCESS
    }

    // ------------------------------------------------------------------------
    // Device Memory ("Virtual VRAM" via page-aligned mmap)
    // ------------------------------------------------------------------------

    pub(crate) unsafe fn allocate_memory(
        device: sys::VkDevice,
        p_allocate_info: *const sys::VkMemoryAllocateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_memory: *mut sys::VkDeviceMemory,
    ) -> sys::VkResult {
        if device.is_null() || p_allocate_info.is_null() || p_memory.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_allocate_info;
        if info.memoryTypeIndex >= 2 {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let mut import_fd: Option<i32> = None;
        let mut import_fd_handle_type: sys::VkExternalMemoryHandleTypeFlagBits = 0;
        #[cfg(target_os = "android")]
        let mut import_ahb: *mut android::AHardwareBuffer = core::ptr::null_mut();
        #[cfg(target_os = "android")]
        let mut dedicated_image: sys::VkImage = core::ptr::null_mut();
        let mut export_handle_types: u32 = 0;
        let mut exportable = false;
        walk_pnext(info.pNext, |node| match (*node).sType {
            sys::VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR => {
                let imp = &*(node as *const sys::VkImportMemoryFdInfoKHR);
                if imp.fd >= 0 {
                    import_fd = Some(imp.fd);
                    import_fd_handle_type = imp.handleType;
                }
            }
            #[cfg(target_os = "android")]
            sys::VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID => {
                let imp = &*(node as *const android::VkImportAndroidHardwareBufferInfoANDROID);
                import_ahb = imp.buffer;
            }
            #[cfg(target_os = "android")]
            sys::VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO => {
                let ded = &*(node as *const sys::VkMemoryDedicatedAllocateInfo);
                dedicated_image = ded.image;
            }
            sys::VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO => {
                let exp = &*(node as *const sys::VkExportMemoryAllocateInfo);
                export_handle_types |= exp.handleTypes;
                if exp.handleTypes != 0 {
                    exportable = true;
                }
            }
            _ => {}
        });
        let _ = export_handle_types;
        #[cfg(target_os = "android")]
        let mem_ahb_opt = if !import_ahb.is_null() {
            match android::import_ahb_memory(import_ahb, info.allocationSize as usize) {
                Some(m) => Some(m),
                None => return sys::VK_ERROR_INVALID_EXTERNAL_HANDLE,
            }
        } else if (export_handle_types
            & sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID)
            != 0
        {
            let (w, h, layers, fmt, usage) = if !dedicated_image.is_null() {
                let ih = GenHandle::from_raw_handle(dedicated_image);
                let imgs = dev.pools.images.lock().unpoisoned();
                imgs.get(ih.slot(), ih.generation())
                    .map(|img| {
                        (
                            img.width,
                            img.height,
                            img.array_layers,
                            img.format,
                            android::ahb_usage_from_vk_image_usage(0, img.usage),
                        )
                    })
                    .unwrap_or((0, 0, 1, sys::VK_FORMAT_UNDEFINED, 0))
            } else {
                (0, 0, 1, sys::VK_FORMAT_UNDEFINED, 0)
            };
            match android::allocate_exportable_ahb_memory(
                w,
                h,
                layers,
                fmt,
                usage,
                info.allocationSize as usize,
            ) {
                Some(m) => Some(m),
                None => return sys::VK_ERROR_OUT_OF_DEVICE_MEMORY,
            }
        } else {
            None
        };
        #[cfg(not(target_os = "android"))]
        let mem_ahb_opt: Option<DeviceMemoryState> = None;

        if mem_ahb_opt.is_none()
            && import_fd.is_none()
            && info.allocationSize > super::phys_dev::host_max_allocation_size()
        {
            emit_device_memory_report(
                dev,
                sys::VK_DEVICE_MEMORY_REPORT_EVENT_TYPE_ALLOCATION_FAILED_EXT,
                0,
                info.allocationSize,
                sys::VK_OBJECT_TYPE_DEVICE_MEMORY,
                0,
                0,
            );
            return sys::VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }

        let mut mem = if let Some(m) = mem_ahb_opt {
            m
        } else if let Some(fd) = import_fd {
            match DeviceMemoryState::import_fd(info.allocationSize as usize, fd) {
                Some(mut m) => {
                    if import_fd_handle_type == sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT
                    {
                        m.is_uncached_external = true;
                    }
                    m
                }
                None => {
                    emit_device_memory_report(
                        dev,
                        sys::VK_DEVICE_MEMORY_REPORT_EVENT_TYPE_ALLOCATION_FAILED_EXT,
                        0,
                        info.allocationSize,
                        sys::VK_OBJECT_TYPE_DEVICE_MEMORY,
                        0,
                        0,
                    );
                    return sys::VK_ERROR_INVALID_EXTERNAL_HANDLE;
                }
            }
        } else if exportable {
            match DeviceMemoryState::allocate_exportable(info.allocationSize as usize) {
                Some(m) => m,
                None => {
                    emit_device_memory_report(
                        dev,
                        sys::VK_DEVICE_MEMORY_REPORT_EVENT_TYPE_ALLOCATION_FAILED_EXT,
                        0,
                        info.allocationSize,
                        sys::VK_OBJECT_TYPE_DEVICE_MEMORY,
                        0,
                        0,
                    );
                    return sys::VK_ERROR_OUT_OF_DEVICE_MEMORY;
                }
            }
        } else {
            match DeviceMemoryState::allocate(info.allocationSize as usize) {
                Some(m) => m,
                None => {
                    emit_device_memory_report(
                        dev,
                        sys::VK_DEVICE_MEMORY_REPORT_EVENT_TYPE_ALLOCATION_FAILED_EXT,
                        0,
                        info.allocationSize,
                        sys::VK_OBJECT_TYPE_DEVICE_MEMORY,
                        0,
                        0,
                    );
                    return sys::VK_ERROR_OUT_OF_DEVICE_MEMORY;
                }
            }
        };
        if mem.memory_object_id == 0 {
            mem.memory_object_id = dev
                .pools
                .next_memory_object_id
                .fetch_add(1, Ordering::Relaxed);
        }
        let mem_id = mem.memory_object_id;
        let mem_ptr = mem.ptr as u64;
        let mem_size = mem.size as u64;
        let was_imported = mem.imported;
        let mut guard = dev.pools.memories.lock().unpoisoned();
        let (slot, gen) = match guard.try_insert(mem) {
            Ok(pair) => pair,
            Err(mut rejected) => {
                // Per Vulkan spec, if vkAllocateMemory fails, ownership of an imported FD
                // remains with the caller — clear `fd` before drop so we do not double-close it.
                if was_imported && import_fd.is_some() {
                    rejected.fd = None;
                }
                drop(rejected);
                stats::STATS.pool_errors.fetch_add(1, Ordering::Relaxed);
                stats::log_anomaly("pool", "memories pool exhausted!");
                return sys::VK_ERROR_TOO_MANY_OBJECTS;
            }
        };
        drop(guard);
        let raw_h = GenHandle::pack(HandleKind::DeviceMemory, slot, gen).0;
        *p_memory = GenHandle(raw_h).into_raw_handle();
        emit_device_memory_report(
            dev,
            if was_imported {
                sys::VK_DEVICE_MEMORY_REPORT_EVENT_TYPE_IMPORT_EXT
            } else {
                sys::VK_DEVICE_MEMORY_REPORT_EVENT_TYPE_ALLOCATE_EXT
            },
            mem_id,
            mem_size,
            sys::VK_OBJECT_TYPE_DEVICE_MEMORY,
            raw_h,
            0,
        );
        emit_address_binding_report(
            dev,
            mem_ptr,
            mem_size,
            sys::VK_DEVICE_ADDRESS_BINDING_TYPE_BIND_EXT,
            sys::VK_OBJECT_TYPE_DEVICE_MEMORY,
            raw_h,
        );
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn get_memory_fd_khr(
        device: sys::VkDevice,
        p_get_fd_info: *const sys::VkMemoryGetFdInfoKHR,
        p_fd: *mut core::ffi::c_int,
    ) -> sys::VkResult {
        if device.is_null() || p_get_fd_info.is_null() || p_fd.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_get_fd_info;
        let h = GenHandle::from_raw_handle(info.memory);
        let guard = dev.pools.memories.lock().unpoisoned();
        let Some(mem) = guard.get(h.slot(), h.generation()) else {
            return sys::VK_ERROR_INVALID_EXTERNAL_HANDLE;
        };
        match mem.export_fd(info.handleType) {
            Some(fd) => {
                *p_fd = fd;
                sys::VK_SUCCESS
            }
            None => sys::VK_ERROR_TOO_MANY_OBJECTS,
        }
    }

    pub(crate) unsafe fn get_memory_fd_properties_khr(
        _device: sys::VkDevice,
        _handle_type: sys::VkExternalMemoryHandleTypeFlagBits,
        fd: core::ffi::c_int,
        p_memory_fd_properties: *mut sys::VkMemoryFdPropertiesKHR,
    ) -> sys::VkResult {
        if fd < 0 || p_memory_fd_properties.is_null() {
            return sys::VK_ERROR_INVALID_EXTERNAL_HANDLE;
        }
        (*p_memory_fd_properties).memoryTypeBits = 1;
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn get_image_drm_format_modifier_properties_ext(
        device: sys::VkDevice,
        image: sys::VkImage,
        p_properties: *mut sys::VkImageDrmFormatModifierPropertiesEXT,
    ) -> sys::VkResult {
        if device.is_null() || image.is_null() || p_properties.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(image);
        if !h.matches_kind(HandleKind::Image) {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let guard = dev.pools.images.lock().unpoisoned();
        if guard.get(h.slot(), h.generation()).is_none() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        (*p_properties).drmFormatModifier = 0; // DRM_FORMAT_MOD_LINEAR
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn free_memory(
        device: sys::VkDevice,
        memory: sys::VkDeviceMemory,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || memory.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(memory);
        dev.pools
            .remove_object_name(sys::VK_OBJECT_TYPE_DEVICE_MEMORY, h.0);
        if h.matches_kind(HandleKind::DeviceMemory) {
            let removed = dev
                .pools
                .memories
                .lock()
                .unpoisoned()
                .remove(h.slot(), h.generation());
            if let Some(mem) = removed {
                let mem_id = mem.memory_object_id;
                let mem_ptr = mem.ptr as u64;
                let mem_size = mem.size as u64;
                let was_imported = mem.imported;
                // Unregister device memory range BEFORE `scrub_freed_memory_range` acquires
                // `hardened_host_read_lock.write()` so concurrent `create_acceleration_structure2_khr`
                // readers either see `validate_device_addr_range == false` or finish inserting before
                // scrubbing drains and clears `accel_structs` + `AS_RANGES`.
                mem.unregister_range_once();
                prune_desc_buffer_ranges(dev, mem_ptr, mem_size);
                #[cfg(feature = "hardened")]
                scrub_freed_memory_range(dev, mem_ptr, mem_size, Some(h));
                #[cfg(not(feature = "hardened"))]
                dev.cp_shared.mem_free_epoch.fetch_add(1, Ordering::Release);
                dev.cp_shared.wait_cp_idle();
                if mem.is_uncached_external {
                    // Invalidate AFTER CP+workers are idle so no in-flight worker can re-populate
                    // stale texture cache lines before the kernel remaps a new dma-buf at this VA.
                    vrooom_jit::SharedCachePool::invalidate_textures_if_init();
                }
                dev.cp_shared.graphics_arena.bump_track_epoch();
                drop(mem);
                emit_address_binding_report(
                    dev,
                    mem_ptr,
                    mem_size,
                    sys::VK_DEVICE_ADDRESS_BINDING_TYPE_UNBIND_EXT,
                    sys::VK_OBJECT_TYPE_DEVICE_MEMORY,
                    h.0,
                );
                emit_device_memory_report(
                    dev,
                    if was_imported {
                        sys::VK_DEVICE_MEMORY_REPORT_EVENT_TYPE_UNIMPORT_EXT
                    } else {
                        sys::VK_DEVICE_MEMORY_REPORT_EVENT_TYPE_FREE_EXT
                    },
                    mem_id,
                    mem_size,
                    sys::VK_OBJECT_TYPE_DEVICE_MEMORY,
                    h.0,
                    0,
                );
            }
        }
    }

    pub(crate) unsafe fn map_memory(
        device: sys::VkDevice,
        memory: sys::VkDeviceMemory,
        offset: sys::VkDeviceSize,
        size: sys::VkDeviceSize,
        _flags: sys::VkMemoryMapFlags,
        pp_data: *mut *mut c_void,
    ) -> sys::VkResult {
        if device.is_null() || memory.is_null() || pp_data.is_null() {
            return sys::VK_ERROR_MEMORY_MAP_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(memory);
        let mut guard = dev.pools.memories.lock().unpoisoned();
        let Some(mem) = guard.get_mut(h.slot(), h.generation()) else {
            return sys::VK_ERROR_MEMORY_MAP_FAILED;
        };
        if (offset as usize) > mem.size || ((offset as usize) == mem.size && mem.size > 0) {
            return sys::VK_ERROR_MEMORY_MAP_FAILED;
        }
        if size != u64::MAX {
            let Some(end) = offset.checked_add(size) else {
                return sys::VK_ERROR_MEMORY_MAP_FAILED;
            };
            if end > mem.size as u64 {
                return sys::VK_ERROR_MEMORY_MAP_FAILED;
            }
        }
        mem.mapped = true;
        *pp_data = mem.ptr.add(offset as usize) as *mut c_void;
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn unmap_memory(device: sys::VkDevice, memory: sys::VkDeviceMemory) {
        if device.is_null() || memory.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(memory);
        let mut guard = dev.pools.memories.lock().unpoisoned();
        if let Some(mem) = guard.get_mut(h.slot(), h.generation()) {
            mem.mapped = false;
            if mem.is_uncached_external {
                vrooom_jit::SharedCachePool::invalidate_textures_if_init();
            }
        }
    }

    pub(crate) unsafe fn map_memory2(
        device: sys::VkDevice,
        p_memory_map_info: *const sys::VkMemoryMapInfo,
        pp_data: *mut *mut c_void,
    ) -> sys::VkResult {
        if p_memory_map_info.is_null() {
            return sys::VK_ERROR_MEMORY_MAP_FAILED;
        }
        let info = &*p_memory_map_info;
        Self::map_memory(
            device,
            info.memory,
            info.offset,
            info.size,
            info.flags,
            pp_data,
        )
    }

    pub(crate) unsafe fn unmap_memory2(
        device: sys::VkDevice,
        p_memory_unmap_info: *const sys::VkMemoryUnmapInfo,
    ) -> sys::VkResult {
        if p_memory_unmap_info.is_null() {
            return sys::VK_SUCCESS;
        }
        let info = &*p_memory_unmap_info;
        Self::unmap_memory(device, info.memory);
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn get_device_group_peer_memory_features(
        _device: sys::VkDevice,
        _heap_index: u32,
        _local_device_index: u32,
        _remote_device_index: u32,
        p_peer_memory_features: *mut sys::VkPeerMemoryFeatureFlags,
    ) {
        if !p_peer_memory_features.is_null() {
            *p_peer_memory_features = sys::VK_PEER_MEMORY_FEATURE_COPY_SRC_BIT
                | sys::VK_PEER_MEMORY_FEATURE_COPY_DST_BIT
                | sys::VK_PEER_MEMORY_FEATURE_GENERIC_SRC_BIT
                | sys::VK_PEER_MEMORY_FEATURE_GENERIC_DST_BIT;
        }
    }

    pub(crate) unsafe fn cmd_set_device_mask(
        _command_buffer: sys::VkCommandBuffer,
        _device_mask: u32,
    ) {
    }

    pub(crate) unsafe fn get_physical_device_calibrateable_time_domains_khr(
        _physical_device: sys::VkPhysicalDevice,
        p_time_domain_count: *mut u32,
        p_time_domains: *mut sys::VkTimeDomainKHR,
    ) -> sys::VkResult {
        const DOMAINS: [sys::VkTimeDomainKHR; 3] = [
            sys::VK_TIME_DOMAIN_DEVICE_KHR,
            sys::VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR,
            sys::VK_TIME_DOMAIN_CLOCK_MONOTONIC_RAW_KHR,
        ];
        if p_time_domain_count.is_null() {
            return sys::VK_SUCCESS;
        }
        if p_time_domains.is_null() {
            *p_time_domain_count = DOMAINS.len() as u32;
            return sys::VK_SUCCESS;
        }
        let cap = *p_time_domain_count as usize;
        let n = cap.min(DOMAINS.len());
        for i in 0..n {
            *p_time_domains.add(i) = DOMAINS[i];
        }
        *p_time_domain_count = n as u32;
        if cap < DOMAINS.len() {
            sys::VK_INCOMPLETE
        } else {
            sys::VK_SUCCESS
        }
    }

    pub(crate) unsafe fn get_calibrated_timestamps_khr(
        device: sys::VkDevice,
        timestamp_count: u32,
        p_timestamp_infos: *const sys::VkCalibratedTimestampInfoKHR,
        p_timestamps: *mut u64,
        p_max_deviation: *mut u64,
    ) -> sys::VkResult {
        if device.is_null() || p_timestamp_infos.is_null() || p_timestamps.is_null() {
            return sys::VK_SUCCESS;
        }
        let dev = &*(device as *const VrooomDevice);
        #[inline]
        unsafe fn clock_ns(clk: libc::clockid_t) -> u64 {
            let mut ts = libc::timespec {
                tv_sec: 0,
                tv_nsec: 0,
            };
            libc::clock_gettime(clk, &mut ts);
            (ts.tv_sec as u64)
                .saturating_mul(1_000_000_000)
                .saturating_add(ts.tv_nsec as u64)
        }
        let t_start = clock_ns(libc::CLOCK_MONOTONIC_RAW);
        for i in 0..timestamp_count as usize {
            let info = &*p_timestamp_infos.add(i);
            let val = match info.timeDomain {
                sys::VK_TIME_DOMAIN_DEVICE_KHR => {
                    dev.cp_shared.clock_origin.elapsed().as_nanos() as u64
                }
                sys::VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR => clock_ns(libc::CLOCK_MONOTONIC),
                sys::VK_TIME_DOMAIN_CLOCK_MONOTONIC_RAW_KHR => clock_ns(libc::CLOCK_MONOTONIC_RAW),
                _ => dev.cp_shared.clock_origin.elapsed().as_nanos() as u64,
            };
            *p_timestamps.add(i) = val;
        }
        let t_end = clock_ns(libc::CLOCK_MONOTONIC_RAW);
        if !p_max_deviation.is_null() {
            *p_max_deviation = t_end.saturating_sub(t_start);
        }
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn flush_mapped_memory_ranges(
        device: sys::VkDevice,
        memory_range_count: u32,
        p_memory_ranges: *const sys::VkMappedMemoryRange,
    ) -> sys::VkResult {
        core::sync::atomic::fence(Ordering::SeqCst);
        if !device.is_null() {
            if let Some(ranges) = checked_raw_slice(p_memory_ranges, memory_range_count as usize) {
                let dev = &*(device as *const VrooomDevice);
                let mems = dev.pools.memories.lock().unpoisoned();
                if ranges.iter().any(|r| {
                    let h = GenHandle::from_raw_handle(r.memory);
                    mems.get(h.slot(), h.generation())
                        .is_some_and(|m| m.is_uncached_external)
                }) {
                    vrooom_jit::SharedCachePool::invalidate_textures_if_init();
                }
            }
        }
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn invalidate_mapped_memory_ranges(
        device: sys::VkDevice,
        memory_range_count: u32,
        p_memory_ranges: *const sys::VkMappedMemoryRange,
    ) -> sys::VkResult {
        core::sync::atomic::fence(Ordering::SeqCst);
        if !device.is_null() {
            if let Some(ranges) = checked_raw_slice(p_memory_ranges, memory_range_count as usize) {
                let dev = &*(device as *const VrooomDevice);
                let mems = dev.pools.memories.lock().unpoisoned();
                if ranges.iter().any(|r| {
                    let h = GenHandle::from_raw_handle(r.memory);
                    mems.get(h.slot(), h.generation())
                        .is_some_and(|m| m.is_uncached_external)
                }) {
                    vrooom_jit::SharedCachePool::invalidate_textures_if_init();
                }
            }
        }
        sys::VK_SUCCESS
    }

    // ------------------------------------------------------------------------
    // Buffers
    // ------------------------------------------------------------------------

    pub(crate) unsafe fn create_buffer(
        device: sys::VkDevice,
        p_create_info: *const sys::VkBufferCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_buffer: *mut sys::VkBuffer,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_buffer.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_create_info;
        let mut usage = info.usage;
        walk_pnext(info.pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO {
                let u2 = &*(node as *const sys::VkBufferUsageFlags2CreateInfo);
                usage = u2.usage as u32;
            }
        });
        let mut guard = dev.pools.buffers.lock().unpoisoned();
        let Some((slot, gen)) = guard.insert(BufferState {
            size: info.size,
            usage,
            bound_ptr: core::ptr::null_mut(),
            bound_size: 0,
            protected: (info.flags & sys::VK_BUFFER_CREATE_PROTECTED_BIT) != 0,
        }) else {
            stats::STATS.pool_errors.fetch_add(1, Ordering::Relaxed);
            stats::log_anomaly("pool", "buffers pool exhausted!");
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_buffer = GenHandle::pack(HandleKind::Buffer, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn destroy_buffer(
        device: sys::VkDevice,
        buffer: sys::VkBuffer,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || buffer.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(buffer);
        dev.pools
            .remove_object_name(sys::VK_OBJECT_TYPE_BUFFER, h.0);
        if h.matches_kind(HandleKind::Buffer) {
            #[cfg(feature = "hardened")]
            let removed = {
                let detached = dev
                    .pools
                    .buffers
                    .lock()
                    .unpoisoned()
                    .detach(h.slot(), h.generation());
                dev.pools.buffer_epoch.fetch_add(1, Ordering::Release);
                dev.pools.descriptor_epoch.fetch_add(1, Ordering::Release);
                if detached {
                    dev.cp_shared.wait_cp_idle();
                    dev.pools.drain_hardened_host_readers();
                    dev.pools
                        .buffers
                        .lock()
                        .unpoisoned()
                        .finish_detached_remove(h.slot())
                } else {
                    None
                }
            };
            #[cfg(not(feature = "hardened"))]
            let removed = {
                let r = dev
                    .pools
                    .buffers
                    .lock()
                    .unpoisoned()
                    .remove(h.slot(), h.generation());
                dev.pools.buffer_epoch.fetch_add(1, Ordering::Release);
                dev.pools.descriptor_epoch.fetch_add(1, Ordering::Release);
                r
            };
            if let Some(b) = removed {
                const DB_USAGE_MASK: u32 = sys::VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT
                    | sys::VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT;
                if (b.usage & DB_USAGE_MASK) != 0 {
                    let mut dbr = dev.pools.desc_buffer_ranges.lock().unpoisoned();
                    dbr.retain(|&(bh, _, _)| bh != h.0);
                }
                if !b.bound_ptr.is_null() && b.bound_size > 0 {
                    emit_address_binding_report(
                        dev,
                        b.bound_ptr as u64,
                        b.bound_size,
                        sys::VK_DEVICE_ADDRESS_BINDING_TYPE_UNBIND_EXT,
                        sys::VK_OBJECT_TYPE_BUFFER,
                        h.0,
                    );
                }
            }
        }
    }

    pub(crate) unsafe fn get_buffer_memory_requirements(
        device: sys::VkDevice,
        buffer: sys::VkBuffer,
        p_memory_requirements: *mut sys::VkMemoryRequirements,
    ) {
        if device.is_null() || buffer.is_null() || p_memory_requirements.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(buffer);
        let guard = dev.pools.buffers.lock().unpoisoned();
        let (size, protected) = guard
            .get(h.slot(), h.generation())
            .map(|b| (b.size, b.protected))
            .unwrap_or((0, false));
        let aligned = size
            .max(64)
            .checked_add(63)
            .map(|v| v & !63)
            .unwrap_or(u64::MAX & !63);
        *p_memory_requirements = sys::VkMemoryRequirements {
            size: aligned,
            alignment: 64,
            memoryTypeBits: if protected { 2 } else { 1 },
        };
    }

    pub(crate) unsafe fn get_buffer_memory_requirements2(
        device: sys::VkDevice,
        p_info: *const sys::VkBufferMemoryRequirementsInfo2,
        p_memory_requirements: *mut sys::VkMemoryRequirements2,
    ) {
        if p_info.is_null() || p_memory_requirements.is_null() {
            return;
        }
        Self::get_buffer_memory_requirements(
            device,
            (*p_info).buffer,
            &mut (*p_memory_requirements).memoryRequirements,
        );
        walk_pnext_mut((*p_memory_requirements).pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS {
                let dr = &mut *(node as *mut sys::VkMemoryDedicatedRequirements);
                dr.prefersDedicatedAllocation = sys::VK_FALSE;
                dr.requiresDedicatedAllocation = sys::VK_FALSE;
            }
        });
    }

    pub(crate) unsafe fn get_device_buffer_memory_requirements(
        _device: sys::VkDevice,
        p_info: *const sys::VkDeviceBufferMemoryRequirements,
        p_memory_requirements: *mut sys::VkMemoryRequirements2,
    ) {
        if p_info.is_null() || p_memory_requirements.is_null() || (*p_info).pCreateInfo.is_null() {
            return;
        }
        let ci = &*(*p_info).pCreateInfo;
        let aligned = ci
            .size
            .max(64)
            .checked_add(63)
            .map(|v| v & !63)
            .unwrap_or(u64::MAX & !63);
        let protected = (ci.flags & sys::VK_BUFFER_CREATE_PROTECTED_BIT) != 0;
        (*p_memory_requirements).memoryRequirements = sys::VkMemoryRequirements {
            size: aligned,
            alignment: 64,
            memoryTypeBits: if protected { 2 } else { 1 },
        };
        walk_pnext_mut((*p_memory_requirements).pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS {
                let dr = &mut *(node as *mut sys::VkMemoryDedicatedRequirements);
                dr.prefersDedicatedAllocation = sys::VK_FALSE;
                dr.requiresDedicatedAllocation = sys::VK_FALSE;
            }
        });
    }

    pub(crate) unsafe fn bind_buffer_memory(
        device: sys::VkDevice,
        buffer: sys::VkBuffer,
        memory: sys::VkDeviceMemory,
        memory_offset: sys::VkDeviceSize,
    ) -> sys::VkResult {
        if device.is_null() || buffer.is_null() || memory.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        #[cfg(feature = "hardened")]
        dev.cp_shared.wait_cp_idle();
        #[cfg(feature = "hardened")]
        let _host_w = dev.pools.hardened_host_read_lock.write().unpoisoned();
        let mem_h = GenHandle::from_raw_handle(memory);
        if !mem_h.matches_kind(HandleKind::DeviceMemory) {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let (mem_ptr, mem_size) = {
            let mems = dev.pools.memories.lock().unpoisoned();
            let Some(m) = mems.get(mem_h.slot(), mem_h.generation()) else {
                return sys::VK_ERROR_INITIALIZATION_FAILED;
            };
            (m.ptr, m.size as u64)
        };
        let buf_h = GenHandle::from_raw_handle(buffer);
        if !buf_h.matches_kind(HandleKind::Buffer) {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let mut bufs = dev.pools.buffers.lock().unpoisoned();
        let Some(buf) = bufs.get_mut(buf_h.slot(), buf_h.generation()) else {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        };
        if memory_offset > mem_size {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        buf.bound_ptr = mem_ptr.add(memory_offset as usize);
        buf.bound_size = buf.size.min(mem_size - memory_offset);
        let b_addr = buf.bound_ptr as u64;
        let b_sz = buf.bound_size;
        let b_usage = buf.usage;
        drop(bufs);
        const DB_USAGE_MASK: u32 = sys::VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT
            | sys::VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT;
        if (b_usage & DB_USAGE_MASK) != 0 {
            let mut dbr = dev.pools.desc_buffer_ranges.lock().unpoisoned();
            if b_addr != 0 && b_sz > 0 {
                if let Some(slot) = dbr.iter_mut().find(|e| e.0 == buf_h.0) {
                    slot.1 = b_addr;
                    slot.2 = b_sz;
                } else {
                    dbr.push((buf_h.0, b_addr, b_sz));
                }
            } else {
                dbr.retain(|&(bh, _, _)| bh != buf_h.0);
            }
        }
        #[cfg(feature = "hardened")]
        drop(_host_w);
        dev.pools.buffer_epoch.fetch_add(1, Ordering::Release);
        if b_sz > 0 {
            emit_address_binding_report(
                dev,
                b_addr,
                b_sz,
                sys::VK_DEVICE_ADDRESS_BINDING_TYPE_BIND_EXT,
                sys::VK_OBJECT_TYPE_BUFFER,
                buf_h.0,
            );
        }
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn bind_buffer_memory2(
        device: sys::VkDevice,
        bind_info_count: u32,
        p_bind_infos: *const sys::VkBindBufferMemoryInfo,
    ) -> sys::VkResult {
        if p_bind_infos.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let mut first_err = sys::VK_SUCCESS;
        for i in 0..bind_info_count as usize {
            let info = &*p_bind_infos.add(i);
            let mut status_ptr: *mut sys::VkResult = core::ptr::null_mut();
            walk_pnext(info.pNext, |node| {
                if (*node).sType == sys::VK_STRUCTURE_TYPE_BIND_MEMORY_STATUS {
                    let st = &*(node as *const sys::VkBindMemoryStatus);
                    status_ptr = st.pResult;
                }
            });
            let res = Self::bind_buffer_memory(device, info.buffer, info.memory, info.memoryOffset);
            if !status_ptr.is_null() {
                *status_ptr = res;
            }
            if res != sys::VK_SUCCESS && first_err == sys::VK_SUCCESS {
                first_err = res;
            }
        }
        first_err
    }

    // ------------------------------------------------------------------------
    // Images, ImageViews, RenderPasses & Framebuffers (Milestone 2)
    // ------------------------------------------------------------------------

    pub(crate) unsafe fn create_image(
        device: sys::VkDevice,
        p_create_info: *const sys::VkImageCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_image: *mut sys::VkImage,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_image.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_create_info;
        let comp_res = check_image_compression_control(info.pNext);
        if comp_res != sys::VK_SUCCESS {
            return comp_res;
        }
        let mut eff_info = *info;
        let mut ext_fmt = 0u64;
        let mut native_buf: Option<android::VkNativeBufferANDROID> = None;
        let mut drm_explicit: Option<(u64, Vec<sys::VkSubresourceLayout>)> = None;
        let mut drm_modifier_unsupported = false;
        walk_pnext(info.pNext, |node| match (*node).sType {
            sys::VK_STRUCTURE_TYPE_EXTERNAL_FORMAT_ANDROID => {
                let ef = &*(node as *const android::VkExternalFormatANDROID);
                if ef.external_format != 0 {
                    ext_fmt = ef.external_format;
                    if eff_info.format == sys::VK_FORMAT_UNDEFINED {
                        eff_info.format =
                            android::external_format_to_internal_vk_format(ef.external_format);
                    }
                }
            }
            android::VK_STRUCTURE_TYPE_NATIVE_BUFFER_ANDROID => {
                native_buf = Some(*(node as *const android::VkNativeBufferANDROID));
            }
            sys::VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT => {
                let ei = &*(node as *const sys::VkImageDrmFormatModifierExplicitCreateInfoEXT);
                if ei.drmFormatModifier != 0
                    || ei.drmFormatModifierPlaneCount == 0
                    || ei.drmFormatModifierPlaneCount > 4
                {
                    drm_modifier_unsupported = true;
                } else if let Some(slice) =
                    checked_raw_slice(ei.pPlaneLayouts, ei.drmFormatModifierPlaneCount as usize)
                {
                    drm_explicit = Some((ei.drmFormatModifier, slice.to_vec()));
                } else {
                    drm_modifier_unsupported = true;
                }
            }
            sys::VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT => {
                let li = &*(node as *const sys::VkImageDrmFormatModifierListCreateInfoEXT);
                if li.drmFormatModifierCount > 0 {
                    if let Some(mods) = checked_raw_slice(
                        li.pDrmFormatModifiers,
                        li.drmFormatModifierCount as usize,
                    ) {
                        if !mods.contains(&0) {
                            drm_modifier_unsupported = true;
                        }
                    } else {
                        drm_modifier_unsupported = true;
                    }
                }
            }
            sys::VK_STRUCTURE_TYPE_IMAGE_USAGE_FLAGS_2_CREATE_INFO_KHR => {
                let u2 = &*(node as *const sys::VkImageUsageFlags2CreateInfoKHR);
                eff_info.usage = u2.usage as sys::VkImageUsageFlags;
            }
            sys::VK_STRUCTURE_TYPE_IMAGE_CREATE_FLAGS_2_CREATE_INFO_KHR => {
                let f2 = &*(node as *const sys::VkImageCreateFlags2CreateInfoKHR);
                eff_info.flags = f2.flags as sys::VkImageCreateFlags;
            }
            _ => {}
        });
        if drm_modifier_unsupported {
            return sys::VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT;
        }
        let mut img = ImageState::new(&eff_info);
        img.external_format = ext_fmt;
        if let Some((_mod0, layouts)) = drm_explicit {
            if let Err(err) = apply_drm_modifier_explicit_layout(&mut img, &layouts) {
                return err;
            }
        }
        if let Some(nb) = native_buf {
            if nb.stride > 0 && img.plane_count <= 1 {
                let stride_bytes = (nb.stride as u32).saturating_mul(img.bpp.max(1));
                img.mip_strides[0] = stride_bytes;
                let sz = (stride_bytes as u64).saturating_mul(img.height as u64);
                img.alloc_size = img.alloc_size.max(sz);
                img.layer_stride = img.alloc_size;
            }
            if !nb.handle.is_null() {
                if let Some(mem) =
                    android::import_native_buffer_handle(nb.handle, img.alloc_size as usize)
                {
                    let ptr = mem.ptr;
                    let sz = mem.size as u64;
                    let uncached_ext = mem.is_uncached_external;
                    let mut mguard = dev.pools.memories.lock().unpoisoned();
                    if let Some((mslot, mgen)) = mguard.insert(mem) {
                        let mh = GenHandle::pack(HandleKind::DeviceMemory, mslot, mgen);
                        img.native_buffer_mem = Some(mh);
                        img.bound_mem = Some(mh);
                        img.bound_ptr = ptr;
                        img.bound_size = sz;
                        img.is_uncached_external = uncached_ext;
                    }
                }
            }
        }
        let native_mem_h = img.native_buffer_mem;
        let mut guard = dev.pools.images.lock().unpoisoned();
        let Some((slot, gen)) = guard.insert(img) else {
            drop(guard);
            if let Some(mh) = native_mem_h {
                let mut mguard = dev.pools.memories.lock().unpoisoned();
                mguard.remove(mh.slot(), mh.generation());
            }
            stats::STATS.pool_errors.fetch_add(1, Ordering::Relaxed);
            stats::log_anomaly("pool", "images pool exhausted!");
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_image = GenHandle::pack(HandleKind::Image, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn destroy_image(
        device: sys::VkDevice,
        image: sys::VkImage,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || image.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(image);
        dev.pools.remove_object_name(sys::VK_OBJECT_TYPE_IMAGE, h.0);
        if h.matches_kind(HandleKind::Image) {
            let removed = dev
                .pools
                .images
                .lock()
                .unpoisoned()
                .remove(h.slot(), h.generation());
            dev.pools.descriptor_epoch.fetch_add(1, Ordering::Release);
            if let Some(img) = removed {
                let removed_m = if let Some(mh) = img.native_buffer_mem {
                    dev.pools
                        .memories
                        .lock()
                        .unpoisoned()
                        .remove(mh.slot(), mh.generation())
                        .map(|m| (mh, m))
                } else {
                    None
                };
                if let Some((mh, ref m)) = removed_m {
                    m.unregister_range_once();
                    #[cfg(feature = "hardened")]
                    scrub_freed_memory_range(dev, m.ptr as u64, m.size as u64, Some(mh));
                    #[cfg(not(feature = "hardened"))]
                    {
                        let _ = mh;
                        dev.cp_shared.mem_free_epoch.fetch_add(1, Ordering::Release);
                    }
                }
                #[cfg(feature = "hardened")]
                dev.cp_shared.wait_cp_idle();
                #[cfg(not(feature = "hardened"))]
                if removed_m.is_some() {
                    dev.cp_shared.wait_cp_idle();
                }
                if img.is_uncached_external {
                    vrooom_jit::SharedCachePool::invalidate_textures_if_init();
                }
                dev.cp_shared.graphics_arena.bump_track_epoch();
                drop(removed_m);
                if !img.bound_ptr.is_null() && img.bound_size > 0 {
                    emit_address_binding_report(
                        dev,
                        img.bound_ptr as u64,
                        img.bound_size,
                        sys::VK_DEVICE_ADDRESS_BINDING_TYPE_UNBIND_EXT,
                        sys::VK_OBJECT_TYPE_IMAGE,
                        h.0,
                    );
                }
            }
        }
    }

    pub(crate) unsafe fn get_image_memory_requirements(
        device: sys::VkDevice,
        image: sys::VkImage,
        p_memory_requirements: *mut sys::VkMemoryRequirements,
    ) {
        if device.is_null() || image.is_null() || p_memory_requirements.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(image);
        let guard = dev.pools.images.lock().unpoisoned();
        let (size, protected) = guard
            .get(h.slot(), h.generation())
            .map(|img| (img.alloc_size, img.protected))
            .unwrap_or((0, false));
        let aligned = size
            .max(64)
            .checked_add(63)
            .map(|v| v & !63)
            .unwrap_or(u64::MAX & !63);
        *p_memory_requirements = sys::VkMemoryRequirements {
            size: aligned,
            alignment: 64,
            memoryTypeBits: if protected { 2 } else { 1 },
        };
    }

    pub(crate) unsafe fn get_image_memory_requirements2(
        device: sys::VkDevice,
        p_info: *const sys::VkImageMemoryRequirementsInfo2,
        p_memory_requirements: *mut sys::VkMemoryRequirements2,
    ) {
        if p_info.is_null() || p_memory_requirements.is_null() {
            return;
        }
        let info = &*p_info;
        let mut plane_aspect = 0u32;
        walk_pnext(info.pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_IMAGE_PLANE_MEMORY_REQUIREMENTS_INFO {
                let pi = &*(node as *const sys::VkImagePlaneMemoryRequirementsInfo);
                plane_aspect = pi.planeAspect;
            }
        });
        walk_pnext_mut((*p_memory_requirements).pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS {
                let dr = &mut *(node as *mut sys::VkMemoryDedicatedRequirements);
                dr.prefersDedicatedAllocation = sys::VK_FALSE;
                dr.requiresDedicatedAllocation = sys::VK_FALSE;
            }
        });
        if plane_aspect != 0 && !device.is_null() && !info.image.is_null() {
            let dev = &*(device as *const VrooomDevice);
            let h = GenHandle::from_raw_handle(info.image);
            let guard = dev.pools.images.lock().unpoisoned();
            if let Some(img) = guard.get(h.slot(), h.generation()) {
                if img.plane_count > 1 {
                    if let Some(pl) = ImageState::memory_plane_index_from_aspect(plane_aspect) {
                        if pl < img.plane_count as usize {
                            let sz = img.plane_alloc_sizes[pl].max(64).saturating_add(63) & !63;
                            (*p_memory_requirements).memoryRequirements =
                                sys::VkMemoryRequirements {
                                    size: sz,
                                    alignment: 64,
                                    memoryTypeBits: if img.protected { 2 } else { 1 },
                                };
                            return;
                        }
                    }
                }
            }
        }
        Self::get_image_memory_requirements(
            device,
            info.image,
            &mut (*p_memory_requirements).memoryRequirements,
        );
    }

    pub(crate) unsafe fn get_device_image_memory_requirements(
        _device: sys::VkDevice,
        p_info: *const sys::VkDeviceImageMemoryRequirements,
        p_memory_requirements: *mut sys::VkMemoryRequirements2,
    ) {
        if p_info.is_null() || p_memory_requirements.is_null() || (*p_info).pCreateInfo.is_null() {
            return;
        }
        let info = &*(*p_info).pCreateInfo;
        let mut eff_info = *info;
        let mut ext_fmt = 0u64;
        let mut native_buf: Option<android::VkNativeBufferANDROID> = None;
        let mut drm_explicit: Option<(u64, Vec<sys::VkSubresourceLayout>)> = None;
        let mut drm_modifier_unsupported = false;
        walk_pnext(info.pNext, |node| match (*node).sType {
            sys::VK_STRUCTURE_TYPE_EXTERNAL_FORMAT_ANDROID => {
                let ef = &*(node as *const android::VkExternalFormatANDROID);
                if ef.external_format != 0 {
                    ext_fmt = ef.external_format;
                    if eff_info.format == sys::VK_FORMAT_UNDEFINED {
                        eff_info.format =
                            android::external_format_to_internal_vk_format(ef.external_format);
                    }
                }
            }
            android::VK_STRUCTURE_TYPE_NATIVE_BUFFER_ANDROID => {
                native_buf = Some(*(node as *const android::VkNativeBufferANDROID));
            }
            sys::VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT => {
                let ei = &*(node as *const sys::VkImageDrmFormatModifierExplicitCreateInfoEXT);
                if ei.drmFormatModifier != 0
                    || ei.drmFormatModifierPlaneCount == 0
                    || ei.drmFormatModifierPlaneCount > 4
                {
                    drm_modifier_unsupported = true;
                } else if let Some(slice) =
                    checked_raw_slice(ei.pPlaneLayouts, ei.drmFormatModifierPlaneCount as usize)
                {
                    drm_explicit = Some((ei.drmFormatModifier, slice.to_vec()));
                } else {
                    drm_modifier_unsupported = true;
                }
            }
            sys::VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT => {
                let li = &*(node as *const sys::VkImageDrmFormatModifierListCreateInfoEXT);
                if li.drmFormatModifierCount > 0 {
                    if let Some(mods) = checked_raw_slice(
                        li.pDrmFormatModifiers,
                        li.drmFormatModifierCount as usize,
                    ) {
                        if !mods.contains(&0) {
                            drm_modifier_unsupported = true;
                        }
                    } else {
                        drm_modifier_unsupported = true;
                    }
                }
            }
            sys::VK_STRUCTURE_TYPE_IMAGE_USAGE_FLAGS_2_CREATE_INFO_KHR => {
                let u2 = &*(node as *const sys::VkImageUsageFlags2CreateInfoKHR);
                eff_info.usage = u2.usage as sys::VkImageUsageFlags;
            }
            sys::VK_STRUCTURE_TYPE_IMAGE_CREATE_FLAGS_2_CREATE_INFO_KHR => {
                let f2 = &*(node as *const sys::VkImageCreateFlags2CreateInfoKHR);
                eff_info.flags = f2.flags as sys::VkImageCreateFlags;
            }
            _ => {}
        });
        if drm_modifier_unsupported {
            (*p_memory_requirements).memoryRequirements = sys::VkMemoryRequirements::default();
            return;
        }
        let mut img = ImageState::new(&eff_info);
        img.external_format = ext_fmt;
        if let Some((_mod0, layouts)) = drm_explicit {
            if apply_drm_modifier_explicit_layout(&mut img, &layouts).is_err() {
                (*p_memory_requirements).memoryRequirements = sys::VkMemoryRequirements::default();
                return;
            }
        }
        if let Some(nb) = native_buf {
            if nb.stride > 0 && img.plane_count <= 1 {
                let stride_bytes = (nb.stride as u32).saturating_mul(img.bpp.max(1));
                img.mip_strides[0] = stride_bytes;
                let sz = (stride_bytes as u64).saturating_mul(img.height as u64);
                img.alloc_size = img.alloc_size.max(sz);
                img.layer_stride = img.alloc_size;
            }
        }
        let raw_size = if img.plane_count > 1 {
            if let Some(pl) = ImageState::memory_plane_index_from_aspect((*p_info).planeAspect) {
                if pl < img.plane_count as usize {
                    img.plane_alloc_sizes[pl]
                } else {
                    img.alloc_size
                }
            } else {
                img.alloc_size
            }
        } else {
            img.alloc_size
        };
        let aligned = raw_size.max(64).saturating_add(63) & !63;
        (*p_memory_requirements).memoryRequirements = sys::VkMemoryRequirements {
            size: aligned,
            alignment: 64,
            memoryTypeBits: if img.protected { 2 } else { 1 },
        };
        walk_pnext_mut((*p_memory_requirements).pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS {
                let dr = &mut *(node as *mut sys::VkMemoryDedicatedRequirements);
                dr.prefersDedicatedAllocation = sys::VK_FALSE;
                dr.requiresDedicatedAllocation = sys::VK_FALSE;
            }
        });
    }

    pub(crate) unsafe fn get_device_image_sparse_memory_requirements(
        _device: sys::VkDevice,
        _p_info: *const sys::VkDeviceImageMemoryRequirements,
        p_sparse_memory_requirement_count: *mut u32,
        _p_sparse_memory_requirements: *mut sys::VkSparseImageMemoryRequirements2,
    ) {
        if !p_sparse_memory_requirement_count.is_null() {
            *p_sparse_memory_requirement_count = 0;
        }
    }

    pub(crate) unsafe fn get_image_subresource_layout(
        device: sys::VkDevice,
        image: sys::VkImage,
        p_subresource: *const sys::VkImageSubresource,
        p_layout: *mut sys::VkSubresourceLayout,
    ) {
        if device.is_null() || image.is_null() || p_layout.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(image);
        let guard = dev.pools.images.lock().unpoisoned();
        if let Some(img) = guard.get(h.slot(), h.generation()) {
            let (mip, layer, aspect) = if !p_subresource.is_null() {
                let sr = &*p_subresource;
                (sr.mipLevel, sr.arrayLayer, sr.aspectMask)
            } else {
                (0, 0, 0)
            };
            *p_layout = img.subresource_layout_for(mip, layer, aspect);
        }
    }

    pub(crate) unsafe fn get_image_subresource_layout2(
        device: sys::VkDevice,
        image: sys::VkImage,
        p_subresource: *const sys::VkImageSubresource2,
        p_layout: *mut sys::VkSubresourceLayout2,
    ) {
        if device.is_null() || image.is_null() || p_layout.is_null() {
            return;
        }
        let sub_ptr = if p_subresource.is_null() {
            core::ptr::null()
        } else {
            &(*p_subresource).imageSubresource as *const sys::VkImageSubresource
        };
        Self::get_image_subresource_layout(
            device,
            image,
            sub_ptr,
            &mut (*p_layout).subresourceLayout,
        );
        let subres_sz = (*p_layout).subresourceLayout.size;
        walk_pnext_mut((*p_layout).pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_SUBRESOURCE_HOST_MEMCPY_SIZE {
                let sz = &mut *(node as *mut sys::VkSubresourceHostMemcpySize);
                sz.size = subres_sz;
            } else if (*node).sType == sys::VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_PROPERTIES_EXT {
                let ic = &mut *(node as *mut sys::VkImageCompressionPropertiesEXT);
                ic.imageCompressionFlags = sys::VK_IMAGE_COMPRESSION_DISABLED_EXT;
                ic.imageCompressionFixedRateFlags = sys::VK_IMAGE_COMPRESSION_FIXED_RATE_NONE_EXT;
            }
        });
    }

    pub(crate) unsafe fn get_device_image_subresource_layout(
        _device: sys::VkDevice,
        p_info: *const sys::VkDeviceImageSubresourceInfo,
        p_layout: *mut sys::VkSubresourceLayout2,
    ) {
        if p_info.is_null() || p_layout.is_null() || (*p_info).pCreateInfo.is_null() {
            return;
        }
        let info = &*(*p_info).pCreateInfo;
        let mut eff_info = *info;
        let mut ext_fmt = 0u64;
        let mut native_buf: Option<android::VkNativeBufferANDROID> = None;
        let mut drm_explicit: Option<(u64, Vec<sys::VkSubresourceLayout>)> = None;
        let mut drm_modifier_unsupported = false;
        walk_pnext(info.pNext, |node| match (*node).sType {
            sys::VK_STRUCTURE_TYPE_EXTERNAL_FORMAT_ANDROID => {
                let ef = &*(node as *const android::VkExternalFormatANDROID);
                if ef.external_format != 0 {
                    ext_fmt = ef.external_format;
                    if eff_info.format == sys::VK_FORMAT_UNDEFINED {
                        eff_info.format =
                            android::external_format_to_internal_vk_format(ef.external_format);
                    }
                }
            }
            android::VK_STRUCTURE_TYPE_NATIVE_BUFFER_ANDROID => {
                native_buf = Some(*(node as *const android::VkNativeBufferANDROID));
            }
            sys::VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT => {
                let ei = &*(node as *const sys::VkImageDrmFormatModifierExplicitCreateInfoEXT);
                if ei.drmFormatModifier != 0
                    || ei.drmFormatModifierPlaneCount == 0
                    || ei.drmFormatModifierPlaneCount > 4
                {
                    drm_modifier_unsupported = true;
                } else if let Some(slice) =
                    checked_raw_slice(ei.pPlaneLayouts, ei.drmFormatModifierPlaneCount as usize)
                {
                    drm_explicit = Some((ei.drmFormatModifier, slice.to_vec()));
                } else {
                    drm_modifier_unsupported = true;
                }
            }
            sys::VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT => {
                let li = &*(node as *const sys::VkImageDrmFormatModifierListCreateInfoEXT);
                if li.drmFormatModifierCount > 0 {
                    if let Some(mods) = checked_raw_slice(
                        li.pDrmFormatModifiers,
                        li.drmFormatModifierCount as usize,
                    ) {
                        if !mods.contains(&0) {
                            drm_modifier_unsupported = true;
                        }
                    } else {
                        drm_modifier_unsupported = true;
                    }
                }
            }
            sys::VK_STRUCTURE_TYPE_IMAGE_USAGE_FLAGS_2_CREATE_INFO_KHR => {
                let u2 = &*(node as *const sys::VkImageUsageFlags2CreateInfoKHR);
                eff_info.usage = u2.usage as sys::VkImageUsageFlags;
            }
            sys::VK_STRUCTURE_TYPE_IMAGE_CREATE_FLAGS_2_CREATE_INFO_KHR => {
                let f2 = &*(node as *const sys::VkImageCreateFlags2CreateInfoKHR);
                eff_info.flags = f2.flags as sys::VkImageCreateFlags;
            }
            _ => {}
        });
        if drm_modifier_unsupported {
            (*p_layout).subresourceLayout = sys::VkSubresourceLayout::default();
            return;
        }
        let mut img = ImageState::new(&eff_info);
        img.external_format = ext_fmt;
        if let Some((_mod0, layouts)) = drm_explicit {
            if apply_drm_modifier_explicit_layout(&mut img, &layouts).is_err() {
                (*p_layout).subresourceLayout = sys::VkSubresourceLayout::default();
                return;
            }
        }
        if let Some(nb) = native_buf {
            if nb.stride > 0 && img.plane_count <= 1 {
                let stride_bytes = (nb.stride as u32).saturating_mul(img.bpp.max(1));
                img.mip_strides[0] = stride_bytes;
                let sz = (stride_bytes as u64).saturating_mul(img.height as u64);
                img.alloc_size = img.alloc_size.max(sz);
                img.layer_stride = img.alloc_size;
            }
        }
        let (mip, layer, aspect) = if !(*p_info).pSubresource.is_null() {
            let sr = &(*(*p_info).pSubresource).imageSubresource;
            (sr.mipLevel, sr.arrayLayer, sr.aspectMask)
        } else {
            (0, 0, 0)
        };
        let layout = img.subresource_layout_for(mip, layer, aspect);
        let subres_sz = layout.size;
        (*p_layout).subresourceLayout = layout;
        walk_pnext_mut((*p_layout).pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_SUBRESOURCE_HOST_MEMCPY_SIZE {
                let sz = &mut *(node as *mut sys::VkSubresourceHostMemcpySize);
                sz.size = subres_sz;
            } else if (*node).sType == sys::VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_PROPERTIES_EXT {
                let ic = &mut *(node as *mut sys::VkImageCompressionPropertiesEXT);
                ic.imageCompressionFlags = sys::VK_IMAGE_COMPRESSION_DISABLED_EXT;
                ic.imageCompressionFixedRateFlags = sys::VK_IMAGE_COMPRESSION_FIXED_RATE_NONE_EXT;
            }
        });
    }

    pub(crate) unsafe fn get_rendering_area_granularity(
        _device: sys::VkDevice,
        _p_rendering_area_info: *const sys::VkRenderingAreaInfo,
        p_granularity: *mut sys::VkExtent2D,
    ) {
        if !p_granularity.is_null() {
            *p_granularity = sys::VkExtent2D {
                width: 1,
                height: 1,
            };
        }
    }

    pub(crate) unsafe fn copy_memory_to_image(
        device: sys::VkDevice,
        p_copy_memory_to_image_info: *const sys::VkCopyMemoryToImageInfo,
    ) -> sys::VkResult {
        if device.is_null() || p_copy_memory_to_image_info.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_copy_memory_to_image_info;
        let dst_h = GenHandle::from_raw_handle(info.dstImage);
        let img_opt = {
            let imgs = dev.pools.images.lock().unpoisoned();
            imgs.get(dst_h.slot(), dst_h.generation()).copied()
        };
        let Some(img) = img_opt else {
            return sys::VK_SUCCESS;
        };
        if info.pRegions.is_null() {
            return sys::VK_SUCCESS;
        }
        let is_memcpy = (info.flags & sys::VK_HOST_IMAGE_COPY_MEMCPY_BIT) != 0;
        for i in 0..info.regionCount as usize {
            let r = &*info.pRegions.add(i);
            if r.pHostPointer.is_null() {
                continue;
            }
            let base_layer = r.imageSubresource.baseArrayLayer;
            let layer_count =
                if r.imageSubresource.layerCount == sys::VK_REMAINING_ARRAY_LAYERS as u32 {
                    img.array_layers.saturating_sub(base_layer)
                } else {
                    r.imageSubresource.layerCount
                };
            if is_memcpy {
                let mip = r
                    .imageSubresource
                    .mipLevel
                    .min(img.mip_levels.saturating_sub(1));
                let subres_bytes = img
                    .subresource_layout_for(mip, base_layer, r.imageSubresource.aspectMask)
                    .size;
                let (base_ptr, base_size, multi_plane_idx) = if img.plane_count > 1 {
                    let p =
                        ImageState::memory_plane_index_from_aspect(r.imageSubresource.aspectMask)
                            .unwrap_or(0)
                            .min((img.plane_count - 1) as usize);
                    (img.plane_ptrs[p], img.plane_sizes[p], Some(p))
                } else {
                    (img.bound_ptr, img.bound_size, None)
                };
                if base_ptr.is_null() {
                    continue;
                }
                for l in 0..layer_count {
                    let layer = base_layer.saturating_add(l);
                    if layer >= img.array_layers {
                        break;
                    }
                    let Some(host_off) = (l as u64).checked_mul(subres_bytes) else {
                        break;
                    };
                    let Some(dst_off) = (match multi_plane_idx {
                        Some(p) => (layer as u64).checked_mul(img.plane_layer_strides[p]),
                        None => Some(img.subresource_offset(mip, layer)),
                    }) else {
                        break;
                    };
                    if dst_off
                        .checked_add(subres_bytes)
                        .is_some_and(|e| e <= base_size)
                    {
                        core::ptr::copy_nonoverlapping(
                            (r.pHostPointer as *const u8).add(host_off as usize),
                            base_ptr.add(dst_off as usize),
                            subres_bytes as usize,
                        );
                    }
                }
            } else {
                let host_buf = BufferState {
                    size: 1u64 << 40,
                    usage: 0,
                    bound_ptr: r.pHostPointer as *mut u8,
                    bound_size: 1u64 << 40,
                    protected: false,
                };
                let p = CmdCopyBufferToImagePayload {
                    src_buffer: 0,
                    dst_image: dst_h.0,
                    buffer_offset: 0,
                    buffer_row_length: r.memoryRowLength,
                    buffer_image_height: r.memoryImageHeight,
                    image_offset: [r.imageOffset.x, r.imageOffset.y, r.imageOffset.z],
                    image_extent: [
                        r.imageExtent.width,
                        r.imageExtent.height,
                        r.imageExtent.depth,
                    ],
                    mip_level: r.imageSubresource.mipLevel,
                    base_array_layer: base_layer,
                    layer_count,
                    aspect_mask: r.imageSubresource.aspectMask,
                };
                graphics::copy_buffer_to_image(&host_buf, &img, &p);
            }
        }
        dev.cp_shared.graphics_arena.bump_track_epoch();
        if img.is_uncached_external {
            vrooom_jit::SharedCachePool::invalidate_textures_if_init();
        }
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn copy_image_to_memory(
        device: sys::VkDevice,
        p_copy_image_to_memory_info: *const sys::VkCopyImageToMemoryInfo,
    ) -> sys::VkResult {
        if device.is_null() || p_copy_image_to_memory_info.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_copy_image_to_memory_info;
        let src_h = GenHandle::from_raw_handle(info.srcImage);
        let img_opt = {
            let imgs = dev.pools.images.lock().unpoisoned();
            imgs.get(src_h.slot(), src_h.generation()).copied()
        };
        let Some(img) = img_opt else {
            return sys::VK_SUCCESS;
        };
        if info.pRegions.is_null() {
            return sys::VK_SUCCESS;
        }
        let is_memcpy = (info.flags & sys::VK_HOST_IMAGE_COPY_MEMCPY_BIT) != 0;
        for i in 0..info.regionCount as usize {
            let r = &*info.pRegions.add(i);
            if r.pHostPointer.is_null() {
                continue;
            }
            let base_layer = r.imageSubresource.baseArrayLayer;
            let layer_count =
                if r.imageSubresource.layerCount == sys::VK_REMAINING_ARRAY_LAYERS as u32 {
                    img.array_layers.saturating_sub(base_layer)
                } else {
                    r.imageSubresource.layerCount
                };
            if is_memcpy {
                let mip = r
                    .imageSubresource
                    .mipLevel
                    .min(img.mip_levels.saturating_sub(1));
                let subres_bytes = img
                    .subresource_layout_for(mip, base_layer, r.imageSubresource.aspectMask)
                    .size;
                let (base_ptr, base_size, multi_plane_idx) = if img.plane_count > 1 {
                    let p =
                        ImageState::memory_plane_index_from_aspect(r.imageSubresource.aspectMask)
                            .unwrap_or(0)
                            .min((img.plane_count - 1) as usize);
                    (img.plane_ptrs[p], img.plane_sizes[p], Some(p))
                } else {
                    (img.bound_ptr, img.bound_size, None)
                };
                if base_ptr.is_null() {
                    continue;
                }
                for l in 0..layer_count {
                    let layer = base_layer.saturating_add(l);
                    if layer >= img.array_layers {
                        break;
                    }
                    let Some(host_off) = (l as u64).checked_mul(subres_bytes) else {
                        break;
                    };
                    let Some(src_off) = (match multi_plane_idx {
                        Some(p) => (layer as u64).checked_mul(img.plane_layer_strides[p]),
                        None => Some(img.subresource_offset(mip, layer)),
                    }) else {
                        break;
                    };
                    if src_off
                        .checked_add(subres_bytes)
                        .is_some_and(|e| e <= base_size)
                    {
                        core::ptr::copy_nonoverlapping(
                            base_ptr.add(src_off as usize),
                            (r.pHostPointer as *mut u8).add(host_off as usize),
                            subres_bytes as usize,
                        );
                    }
                }
            } else {
                let host_buf = BufferState {
                    size: 1u64 << 40,
                    usage: 0,
                    bound_ptr: r.pHostPointer as *mut u8,
                    bound_size: 1u64 << 40,
                    protected: false,
                };
                let p = CmdCopyImageToBufferPayload {
                    src_image: src_h.0,
                    dst_buffer: 0,
                    buffer_offset: 0,
                    buffer_row_length: r.memoryRowLength,
                    buffer_image_height: r.memoryImageHeight,
                    image_offset: [r.imageOffset.x, r.imageOffset.y, r.imageOffset.z],
                    image_extent: [
                        r.imageExtent.width,
                        r.imageExtent.height,
                        r.imageExtent.depth,
                    ],
                    mip_level: r.imageSubresource.mipLevel,
                    base_array_layer: base_layer,
                    layer_count,
                    aspect_mask: r.imageSubresource.aspectMask,
                };
                graphics::copy_image_to_buffer(&img, &host_buf, &p);
            }
        }
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn copy_image_to_image(
        device: sys::VkDevice,
        p_copy_image_to_image_info: *const sys::VkCopyImageToImageInfo,
    ) -> sys::VkResult {
        if device.is_null() || p_copy_image_to_image_info.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_copy_image_to_image_info;
        let src_h = GenHandle::from_raw_handle(info.srcImage);
        let dst_h = GenHandle::from_raw_handle(info.dstImage);
        let (src_opt, dst_opt) = {
            let imgs = dev.pools.images.lock().unpoisoned();
            (
                imgs.get(src_h.slot(), src_h.generation()).copied(),
                imgs.get(dst_h.slot(), dst_h.generation()).copied(),
            )
        };
        let (Some(src_img), Some(dst_img)) = (src_opt, dst_opt) else {
            return sys::VK_SUCCESS;
        };
        if info.pRegions.is_null() {
            return sys::VK_SUCCESS;
        }
        for i in 0..info.regionCount as usize {
            let r = &*info.pRegions.add(i);
            let src_layers = if r.srcSubresource.layerCount == sys::VK_REMAINING_ARRAY_LAYERS as u32
            {
                src_img
                    .array_layers
                    .saturating_sub(r.srcSubresource.baseArrayLayer)
            } else {
                r.srcSubresource.layerCount
            };
            let dst_layers = if r.dstSubresource.layerCount == sys::VK_REMAINING_ARRAY_LAYERS as u32
            {
                dst_img
                    .array_layers
                    .saturating_sub(r.dstSubresource.baseArrayLayer)
            } else {
                r.dstSubresource.layerCount
            };
            let p = CmdCopyImagePayload {
                src_image: src_h.0,
                dst_image: dst_h.0,
                src_mip_level: r.srcSubresource.mipLevel,
                src_base_layer: r.srcSubresource.baseArrayLayer,
                dst_mip_level: r.dstSubresource.mipLevel,
                dst_base_layer: r.dstSubresource.baseArrayLayer,
                layer_count: src_layers,
                dst_layer_count: dst_layers,
                src_offset: [r.srcOffset.x, r.srcOffset.y, r.srcOffset.z],
                dst_offset: [r.dstOffset.x, r.dstOffset.y, r.dstOffset.z],
                extent: [r.extent.width, r.extent.height, r.extent.depth],
                src_aspect_mask: r.srcSubresource.aspectMask as u16,
                dst_aspect_mask: r.dstSubresource.aspectMask as u16,
            };
            graphics::copy_image(&src_img, &dst_img, &p);
        }
        dev.cp_shared.graphics_arena.bump_track_epoch();
        if dst_img.is_uncached_external {
            vrooom_jit::SharedCachePool::invalidate_textures_if_init();
        }
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn transition_image_layout(
        _device: sys::VkDevice,
        _transition_count: u32,
        _p_transitions: *const sys::VkHostImageLayoutTransitionInfo,
    ) -> sys::VkResult {
        // VROOOM images use a single linear host-coherent layout for all Vulkan image layouts.
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn bind_image_memory(
        device: sys::VkDevice,
        image: sys::VkImage,
        memory: sys::VkDeviceMemory,
        memory_offset: sys::VkDeviceSize,
    ) -> sys::VkResult {
        if device.is_null() || image.is_null() || memory.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        #[cfg(feature = "hardened")]
        dev.cp_shared.wait_cp_idle();
        #[cfg(feature = "hardened")]
        let _host_r = dev.pools.hardened_host_read_lock.read().unpoisoned();
        let mem_h = GenHandle::from_raw_handle(memory);
        if !mem_h.matches_kind(HandleKind::DeviceMemory) {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let (mem_ptr, mem_size, ahb_planes, ahb_plane_count, ahb_stride_pixels, mem_uncached_ext) = {
            let mems = dev.pools.memories.lock().unpoisoned();
            let Some(m) = mems.get(mem_h.slot(), mem_h.generation()) else {
                return sys::VK_ERROR_INITIALIZATION_FAILED;
            };
            (
                m.ptr,
                m.size as u64,
                m.ahb_planes,
                m.ahb_plane_count,
                m.ahb_stride_pixels,
                m.is_uncached_external,
            )
        };
        let img_h = GenHandle::from_raw_handle(image);
        if !img_h.matches_kind(HandleKind::Image) {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let mut imgs = dev.pools.images.lock().unpoisoned();
        let Some(img) = imgs.get_mut(img_h.slot(), img_h.generation()) else {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        };
        if memory_offset > mem_size {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let avail = mem_size - memory_offset;
        if ahb_plane_count == 0
            && ahb_stride_pixels == 0
            && (img.plane_count <= 1 || !img.is_disjoint)
            && img.alloc_size > 0
            && avail < img.alloc_size
        {
            return sys::VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
        img.bound_ptr = mem_ptr.add(memory_offset as usize);
        img.bound_size = img.alloc_size.min(avail);
        img.bound_mem = Some(mem_h);
        img.is_uncached_external = mem_uncached_ext;
        if ahb_plane_count > 0 && memory_offset == 0 {
            let raw_cnt = (ahb_plane_count as usize).min(3);
            let comp_bytes: u8 =
                if img.format == sys::VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16 {
                    2
                } else {
                    1
                };
            let is_two_plane_vk_fmt = img.format
                == sys::VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16
                || (ycbcr::is_supported_ycbcr_format(img.format as u32)
                    && ycbcr::ycbcr_plane_count(img.format as u32) == 2);
            // Collapse Android `AHardwareBuffer_lockPlanes`'s 3-plane `[Y, Cb, Cr]` report into
            // 2 interleaved `[Y, CbCr]` planes when binding to a 2-plane Vulkan format (NV12/P010)
            // so `PLANE_1_BIT` views and copies see the spec-compatible 2-channel chroma plane.
            let collapse_semi_planar = is_two_plane_vk_fmt
                && raw_cnt == 3
                && !ahb_planes[1].ptr.is_null()
                && !ahb_planes[2].ptr.is_null()
                && ahb_planes[1].row_stride == ahb_planes[2].row_stride
                && ahb_planes[1].pixel_stride == (comp_bytes as u32) * 2
                && ahb_planes[2].pixel_stride == (comp_bytes as u32) * 2
                && (ahb_planes[2].ptr as usize)
                    == (ahb_planes[1].ptr as usize).wrapping_add(comp_bytes as usize);
            let cnt = if collapse_semi_planar { 2 } else { raw_cnt };
            let base_addr = ahb_planes[0].ptr as usize;
            img.plane_count = cnt as u8;
            img.plane_ptrs = [core::ptr::null_mut(); 3];
            img.plane_sizes = [0; 3];
            img.plane_mems = [None; 3];
            for p in 0..cnt {
                let (_, ph) = img.plane_dims(p);
                let rstride = ahb_planes[p].row_stride;
                let pbpp = if cnt == 2 && p == 1 {
                    comp_bytes * 2
                } else {
                    comp_bytes
                };
                let pstride = if collapse_semi_planar && p == 1 {
                    pbpp as u32
                } else {
                    ahb_planes[p].pixel_stride.max(pbpp as u32)
                };
                let layer_bytes = (rstride as u64).saturating_mul(ph.max(1) as u64);
                let p_ptr = ahb_planes[p].ptr;
                let p_addr = p_ptr as usize;
                let palloc = layer_bytes.saturating_mul(img.array_layers.max(1) as u64);
                img.plane_strides[p] = rstride;
                img.plane_pixel_strides[p] = pstride;
                img.plane_bpps[p] = pbpp;
                img.plane_layer_strides[p] = layer_bytes;
                img.plane_alloc_sizes[p] = palloc;
                if !p_ptr.is_null() && base_addr != 0 && p_addr >= base_addr {
                    let rel_off = (p_addr - base_addr) as u64;
                    let max_avail = mem_size.saturating_sub(rel_off);
                    img.plane_offsets[p] = rel_off;
                    img.plane_ptrs[p] = p_ptr;
                    img.plane_sizes[p] = palloc.max(layer_bytes).min(max_avail);
                    img.plane_mems[p] = Some(mem_h);
                } else {
                    img.plane_offsets[p] = 0;
                    img.plane_ptrs[p] = core::ptr::null_mut();
                    img.plane_sizes[p] = 0;
                }
            }
            if ahb_planes[0].row_stride > 0 {
                img.mip_strides[0] = ahb_planes[0].row_stride;
                img.layer_stride = img.plane_layer_strides[0];
            }
        } else if ahb_stride_pixels > 0 && img.plane_count <= 1 && memory_offset == 0 {
            let stride_bytes = ahb_stride_pixels.saturating_mul(img.bpp.max(1));
            img.mip_strides[0] = stride_bytes;
            let sz = (stride_bytes as u64).saturating_mul(img.height as u64);
            img.alloc_size = img.alloc_size.max(sz);
            img.layer_stride = img.alloc_size;
            img.bound_size = img.alloc_size.min(mem_size);
        } else if img.plane_count > 1 && !img.is_disjoint {
            for p in 0..img.plane_count as usize {
                let off = img.plane_offsets[p];
                if off <= img.bound_size {
                    img.plane_ptrs[p] = img.bound_ptr.add(off as usize);
                    img.plane_sizes[p] = img.plane_alloc_sizes[p].min(img.bound_size - off);
                    img.plane_mems[p] = Some(mem_h);
                }
            }
        }
        let i_addr = img.bound_ptr as u64;
        dev.pools.descriptor_epoch.fetch_add(1, Ordering::Release);
        let i_sz = img.bound_size;
        drop(imgs);
        #[cfg(feature = "hardened")]
        drop(_host_r);
        if i_sz > 0 {
            emit_address_binding_report(
                dev,
                i_addr,
                i_sz,
                sys::VK_DEVICE_ADDRESS_BINDING_TYPE_BIND_EXT,
                sys::VK_OBJECT_TYPE_IMAGE,
                img_h.0,
            );
        }
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn bind_image_memory2(
        device: sys::VkDevice,
        bind_info_count: u32,
        p_bind_infos: *const sys::VkBindImageMemoryInfo,
    ) -> sys::VkResult {
        if device.is_null() || p_bind_infos.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        #[cfg(feature = "hardened")]
        dev.cp_shared.wait_cp_idle();
        let mut first_err = sys::VK_SUCCESS;
        for i in 0..bind_info_count as usize {
            let info = &*p_bind_infos.add(i);
            let mut plane_aspect = 0u32;
            let mut native_buf: Option<android::VkNativeBufferANDROID> = None;
            let mut swapchain_bind: Option<(sys::VkSwapchainKHR, u32)> = None;
            let mut status_ptr: *mut sys::VkResult = core::ptr::null_mut();
            walk_pnext(info.pNext, |node| match (*node).sType {
                sys::VK_STRUCTURE_TYPE_BIND_IMAGE_PLANE_MEMORY_INFO => {
                    let pi = &*(node as *const sys::VkBindImagePlaneMemoryInfo);
                    plane_aspect = pi.planeAspect;
                }
                sys::VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_SWAPCHAIN_INFO_KHR => {
                    let si = &*(node as *const sys::VkBindImageMemorySwapchainInfoKHR);
                    swapchain_bind = Some((si.swapchain, si.imageIndex));
                }
                android::VK_STRUCTURE_TYPE_NATIVE_BUFFER_ANDROID => {
                    native_buf = Some(*(node as *const android::VkNativeBufferANDROID));
                }
                sys::VK_STRUCTURE_TYPE_BIND_MEMORY_STATUS => {
                    let st = &*(node as *const sys::VkBindMemoryStatus);
                    status_ptr = st.pResult;
                }
                _ => {}
            });
            let set_status = |res: sys::VkResult, first_err: &mut sys::VkResult| {
                if !status_ptr.is_null() {
                    *status_ptr = res;
                }
                if res != sys::VK_SUCCESS && *first_err == sys::VK_SUCCESS {
                    *first_err = res;
                }
            };
            if let Some((sc_raw, sc_idx)) = swapchain_bind {
                if info.image.is_null() || sc_raw.is_null() {
                    set_status(sys::VK_ERROR_INITIALIZATION_FAILED, &mut first_err);
                    continue;
                }
                let sc_h = GenHandle::from_raw_handle(sc_raw);
                let sc_img_h = {
                    let scs = dev.pools.swapchains.lock().unpoisoned();
                    scs.get(sc_h.slot(), sc_h.generation()).and_then(|sc| {
                        let idx = sc_idx as usize;
                        (idx < sc.image_count).then_some(sc.image_handles[idx])
                    })
                };
                let Some(src_h) = sc_img_h else {
                    set_status(sys::VK_ERROR_INITIALIZATION_FAILED, &mut first_err);
                    continue;
                };
                let dst_h = GenHandle::from_raw_handle(info.image);
                let mut imgs = dev.pools.images.lock().unpoisoned();
                let src_state = imgs.get(src_h.slot(), src_h.generation()).copied();
                if let (Some(src), Some(dst)) =
                    (src_state, imgs.get_mut(dst_h.slot(), dst_h.generation()))
                {
                    dst.bound_ptr = src.bound_ptr;
                    dst.bound_size = src.bound_size;
                    dst.mip_strides[0] = src.mip_strides[0];
                    dst.layer_stride = src.layer_stride;
                    dst.alloc_size = src.alloc_size;
                    dst.plane_count = src.plane_count;
                    dst.plane_bpps = src.plane_bpps;
                    dst.plane_strides = src.plane_strides;
                    dst.plane_pixel_strides = src.plane_pixel_strides;
                    dst.plane_layer_strides = src.plane_layer_strides;
                    dst.plane_offsets = src.plane_offsets;
                    dst.plane_alloc_sizes = src.plane_alloc_sizes;
                    dst.plane_ptrs = src.plane_ptrs;
                    dst.plane_sizes = src.plane_sizes;
                    dst.plane_mems = src.plane_mems;
                    dst.external_format = src.external_format;
                    dst.bound_mem = src.bound_mem;
                    dst.is_uncached_external = src.is_uncached_external;
                    dev.pools.descriptor_epoch.fetch_add(1, Ordering::Release);
                    set_status(sys::VK_SUCCESS, &mut first_err);
                } else {
                    set_status(sys::VK_ERROR_INITIALIZATION_FAILED, &mut first_err);
                }
                continue;
            }
            if let Some(nb) = native_buf {
                if !info.image.is_null() && !nb.handle.is_null() {
                    let img_h = GenHandle::from_raw_handle(info.image);
                    let alloc_sz = {
                        let mut imgs = dev.pools.images.lock().unpoisoned();
                        if let Some(im) = imgs.get_mut(img_h.slot(), img_h.generation()) {
                            if nb.stride > 0 && im.plane_count <= 1 {
                                let stride_bytes = (nb.stride as u32).saturating_mul(im.bpp.max(1));
                                im.mip_strides[0] = stride_bytes;
                                let sz = (stride_bytes as u64).saturating_mul(im.height as u64);
                                im.alloc_size = im.alloc_size.max(sz);
                                im.layer_stride = im.alloc_size;
                            }
                            im.alloc_size as usize
                        } else {
                            crate::device::os_page_size()
                        }
                    };
                    if let Some(mem) = android::import_native_buffer_handle(nb.handle, alloc_sz) {
                        let ptr = mem.ptr;
                        let sz = mem.size as u64;
                        let uncached_ext = mem.is_uncached_external;
                        // Maintain strict single-pool lock discipline: insert into `memories`,
                        // release `memories`, swap `native_buffer_mem` under `images`, release
                        // `images`, then remove any old memory from `memories`.
                        let new_mh_opt = {
                            let mut mguard = dev.pools.memories.lock().unpoisoned();
                            mguard.insert(mem).map(|(mslot, mgen)| {
                                GenHandle::pack(HandleKind::DeviceMemory, mslot, mgen)
                            })
                        };
                        let mut old_mh_opt: Option<GenHandle> = None;
                        let mut bound_ok = false;
                        if let Some(new_mh) = new_mh_opt {
                            {
                                let mut imgs = dev.pools.images.lock().unpoisoned();
                                if let Some(img) = imgs.get_mut(img_h.slot(), img_h.generation()) {
                                    old_mh_opt = img.native_buffer_mem.replace(new_mh);
                                    img.bound_ptr = ptr;
                                    img.bound_size = sz;
                                    img.bound_mem = Some(new_mh);
                                    img.is_uncached_external = uncached_ext;
                                    dev.pools.descriptor_epoch.fetch_add(1, Ordering::Release);
                                    bound_ok = true;
                                }
                            }
                            if !bound_ok {
                                let _ = dev
                                    .pools
                                    .memories
                                    .lock()
                                    .unpoisoned()
                                    .remove(new_mh.slot(), new_mh.generation());
                            }
                        }
                        if let Some(old_mh) = old_mh_opt {
                            let removed_old = dev
                                .pools
                                .memories
                                .lock()
                                .unpoisoned()
                                .remove(old_mh.slot(), old_mh.generation());
                            if let Some(old_m) = removed_old {
                                // Unregister range BEFORE scrub + waiting for CP idle, then drop (`munmap`).
                                old_m.unregister_range_once();
                                #[cfg(feature = "hardened")]
                                scrub_freed_memory_range(
                                    dev,
                                    old_m.ptr as u64,
                                    old_m.size as u64,
                                    Some(old_mh),
                                );
                                #[cfg(not(feature = "hardened"))]
                                dev.cp_shared.mem_free_epoch.fetch_add(1, Ordering::Release);
                                dev.cp_shared.wait_cp_idle();
                                vrooom_jit::SharedCachePool::invalidate_textures_if_init();
                                drop(old_m);
                            }
                        }
                    }
                    set_status(sys::VK_SUCCESS, &mut first_err);
                    continue;
                }
            }
            if plane_aspect != 0 {
                let Some(pl) = ImageState::memory_plane_index_from_aspect(plane_aspect) else {
                    set_status(sys::VK_ERROR_INITIALIZATION_FAILED, &mut first_err);
                    continue;
                };
                if info.image.is_null() || info.memory.is_null() {
                    set_status(sys::VK_ERROR_INITIALIZATION_FAILED, &mut first_err);
                    continue;
                }
                let mem_h = GenHandle::from_raw_handle(info.memory);
                #[cfg(feature = "hardened")]
                let _host_r = dev.pools.hardened_host_read_lock.read().unpoisoned();
                let (mem_ptr, mem_size, mem_uncached_ext) = {
                    let mems = dev.pools.memories.lock().unpoisoned();
                    let Some(m) = mems.get(mem_h.slot(), mem_h.generation()) else {
                        set_status(sys::VK_ERROR_INITIALIZATION_FAILED, &mut first_err);
                        continue;
                    };
                    (m.ptr, m.size as u64, m.is_uncached_external)
                };
                if info.memoryOffset > mem_size {
                    set_status(sys::VK_ERROR_INITIALIZATION_FAILED, &mut first_err);
                    continue;
                }
                let img_h = GenHandle::from_raw_handle(info.image);
                let mut imgs = dev.pools.images.lock().unpoisoned();
                let Some(img) = imgs.get_mut(img_h.slot(), img_h.generation()) else {
                    set_status(sys::VK_ERROR_INITIALIZATION_FAILED, &mut first_err);
                    continue;
                };
                if !img.is_disjoint || pl >= img.plane_count as usize {
                    set_status(sys::VK_ERROR_INITIALIZATION_FAILED, &mut first_err);
                    continue;
                }
                if img.plane_count <= 1 {
                    drop(imgs);
                    #[cfg(feature = "hardened")]
                    drop(_host_r);
                    let res =
                        Self::bind_image_memory(device, info.image, info.memory, info.memoryOffset);
                    set_status(res, &mut first_err);
                    continue;
                }
                let avail = mem_size - info.memoryOffset;
                let plane_off = img.plane_offsets[pl];
                let req = img.plane_alloc_sizes[pl];
                if plane_off > avail || (req > 0 && avail < req) {
                    set_status(sys::VK_ERROR_OUT_OF_DEVICE_MEMORY, &mut first_err);
                    continue;
                }
                let data_avail = avail - plane_off;
                let expected_span = req.saturating_sub(plane_off);
                let p_ptr = mem_ptr.add((info.memoryOffset + plane_off) as usize);
                let p_sz = if expected_span > 0 {
                    expected_span.min(data_avail)
                } else {
                    data_avail
                };
                img.plane_ptrs[pl] = p_ptr;
                img.plane_sizes[pl] = p_sz;
                img.plane_mems[pl] = Some(mem_h);
                img.is_uncached_external |= mem_uncached_ext;
                if pl == 0 {
                    img.bound_ptr = p_ptr;
                    img.bound_size = p_sz;
                    img.bound_mem = Some(mem_h);
                }
                dev.pools.descriptor_epoch.fetch_add(1, Ordering::Release);
                set_status(sys::VK_SUCCESS, &mut first_err);
                continue;
            }
            let res = Self::bind_image_memory(device, info.image, info.memory, info.memoryOffset);
            set_status(res, &mut first_err);
        }
        first_err
    }

    pub(crate) unsafe fn create_image_view(
        device: sys::VkDevice,
        p_create_info: *const sys::VkImageViewCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_view: *mut sys::VkImageView,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_view.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_create_info;
        let sr = info.subresourceRange;
        let image_h = GenHandle::from_raw_handle(info.image);
        let mut view_state = ImageViewState {
            image: image_h,
            format: info.format,
            view_type: info.viewType,
            base_mip: sr.baseMipLevel,
            mip_count: sr.levelCount,
            base_layer: sr.baseArrayLayer,
            layer_count: sr.layerCount,
            aspect_mask: sr.aspectMask,
            swizzle: [
                if info.components.r == sys::VK_COMPONENT_SWIZZLE_R {
                    0
                } else {
                    info.components.r as u8
                },
                if info.components.g == sys::VK_COMPONENT_SWIZZLE_G {
                    0
                } else {
                    info.components.g as u8
                },
                if info.components.b == sys::VK_COMPONENT_SWIZZLE_B {
                    0
                } else {
                    info.components.b as u8
                },
                if info.components.a == sys::VK_COMPONENT_SWIZZLE_A {
                    0
                } else {
                    info.components.a as u8
                },
            ],
            cached_desc_binding: None,
        };
        #[cfg(feature = "hardened")]
        let _host_r = dev.pools.hardened_host_read_lock.read().unpoisoned();
        {
            let imgs = dev.pools.images.lock().unpoisoned();
            if let Some(img) = imgs.get(image_h.slot(), image_h.generation()) {
                // Vulkan §12.5 format compatibility: validate texel/block byte size, layout kind,
                // and compressed block dimensions so reinterpreted views (e.g. 8B BC1 as 16B BC7,
                // ASTC_12x12 as ASTC_4x4_SRGB, or packed-422 YCbCr as RGBA8) can never trigger
                // out-of-bounds block reads or attachment writes.
                let is_plane_aspect = ImageState::plane_index_from_aspect(sr.aspectMask).is_some();
                if (info.format != sys::VK_FORMAT_UNDEFINED && info.format != img.format)
                    || (img.plane_count > 1 && is_plane_aspect)
                {
                    let eff_view_fmt = if info.format == sys::VK_FORMAT_UNDEFINED {
                        img.format
                    } else {
                        info.format
                    };
                    let (view_bw, view_bh, view_layout, view_bytes) =
                        crate::graphics::vk_format_layout_and_block(eff_view_fmt);
                    if img.plane_count > 1 {
                        let Some(p) = ImageState::plane_index_from_aspect(sr.aspectMask)
                            .filter(|&p| p < img.plane_count as usize)
                        else {
                            return sys::VK_ERROR_INITIALIZATION_FAILED;
                        };
                        let expected_bytes = img.plane_bpps[p].max(1) as u32;
                        if view_layout != vrooom_jit::IMG_LAYOUT_LINEAR
                            || view_bw != 1
                            || view_bh != 1
                            || view_bytes != expected_bytes
                        {
                            return sys::VK_ERROR_INITIALIZATION_FAILED;
                        }
                    } else {
                        let img_is_compressed = matches!(
                            img.layout_kind,
                            vrooom_jit::IMG_LAYOUT_BC
                                | vrooom_jit::IMG_LAYOUT_ETC2_EAC
                                | vrooom_jit::IMG_LAYOUT_ASTC_LDR
                        );
                        let layout_ok = if img.layout_kind == vrooom_jit::IMG_LAYOUT_YCBCR_PACKED422
                            || view_layout == vrooom_jit::IMG_LAYOUT_YCBCR_PACKED422
                        {
                            // Packed 422 stores 4 bytes per 2x1 macropixel; never reinterpret as
                            // 1x1 linear (which would double attachment/texel row width) or vice versa.
                            view_layout == img.layout_kind
                                && view_bw == img.block_w
                                && view_bh == img.block_h
                        } else if view_layout != vrooom_jit::IMG_LAYOUT_LINEAR {
                            // Compressed or multi-plane view must match image codec & block dims.
                            view_layout == img.layout_kind
                                && view_bw == img.block_w
                                && view_bh == img.block_h
                        } else {
                            // Linear view of either a linear image or a block-compressed image
                            // (block-texel view, handled by `ImageState::is_block_texel_view`).
                            img.layout_kind == vrooom_jit::IMG_LAYOUT_LINEAR || img_is_compressed
                        };
                        if view_bytes != img.bpp || !layout_ok {
                            return sys::VK_ERROR_INITIALIZATION_FAILED;
                        }
                    }
                }
                let is_bound = if img.plane_count > 1 {
                    if let Some(p) = ImageState::plane_index_from_aspect(sr.aspectMask) {
                        p < img.plane_count as usize && !img.plane_ptrs[p].is_null()
                    } else {
                        (0..img.plane_count as usize).all(|p| !img.plane_ptrs[p].is_null())
                    }
                } else {
                    !img.bound_ptr.is_null()
                };
                if is_bound {
                    view_state.cached_desc_binding = Some(img.to_descriptor_binding(&view_state));
                }
            }
        }
        let mut guard = dev.pools.image_views.lock().unpoisoned();
        let Some((slot, gen)) = guard.insert(view_state) else {
            stats::STATS.pool_errors.fetch_add(1, Ordering::Relaxed);
            stats::log_anomaly("pool", "image_views pool exhausted!");
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_view = GenHandle::pack(HandleKind::ImageView, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn destroy_image_view(
        device: sys::VkDevice,
        image_view: sys::VkImageView,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || image_view.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(image_view);
        dev.pools
            .remove_object_name(sys::VK_OBJECT_TYPE_IMAGE_VIEW, h.0);
        if h.matches_kind(HandleKind::ImageView) {
            #[cfg(feature = "hardened")]
            {
                let detached = dev
                    .pools
                    .image_views
                    .lock()
                    .unpoisoned()
                    .detach(h.slot(), h.generation());
                dev.pools.descriptor_epoch.fetch_add(1, Ordering::Release);
                if detached {
                    dev.cp_shared.wait_cp_idle();
                    dev.pools.drain_hardened_host_readers();
                    let _removed = dev
                        .pools
                        .image_views
                        .lock()
                        .unpoisoned()
                        .finish_detached_remove(h.slot());
                }
            }
            #[cfg(not(feature = "hardened"))]
            {
                let _removed = dev
                    .pools
                    .image_views
                    .lock()
                    .unpoisoned()
                    .remove(h.slot(), h.generation());
                dev.pools.descriptor_epoch.fetch_add(1, Ordering::Release);
            }
        }
    }

    pub(crate) unsafe fn create_buffer_view(
        device: sys::VkDevice,
        p_create_info: *const sys::VkBufferViewCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_view: *mut sys::VkBufferView,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_view.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_create_info;
        let bpp = format_info(info.format)
            .map(|f| f.block_size.max(1) as u32)
            .unwrap_or(4);
        let buf_h = GenHandle::from_raw_handle(info.buffer);
        let mut bv_state = BufferViewState {
            buffer: buf_h,
            format: info.format,
            offset: info.offset,
            range: info.range,
            bpp,
            cached_desc_binding: None,
        };
        #[cfg(feature = "hardened")]
        let _host_r = dev.pools.hardened_host_read_lock.read().unpoisoned();
        {
            let bufs = dev.pools.buffers.lock().unpoisoned();
            if let Some(buf) = bufs.get(buf_h.slot(), buf_h.generation()) {
                if !buf.bound_ptr.is_null() {
                    bv_state.cached_desc_binding = Some(bv_state.to_descriptor_binding(buf));
                }
            }
        }
        let mut guard = dev.pools.buffer_views.lock().unpoisoned();
        let Some((slot, gen)) = guard.insert(bv_state) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_view = GenHandle::pack(HandleKind::BufferView, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn destroy_buffer_view(
        device: sys::VkDevice,
        buffer_view: sys::VkBufferView,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || buffer_view.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(buffer_view);
        dev.pools
            .remove_object_name(sys::VK_OBJECT_TYPE_BUFFER_VIEW, h.0);
        if h.matches_kind(HandleKind::BufferView) {
            #[cfg(feature = "hardened")]
            {
                let detached = dev
                    .pools
                    .buffer_views
                    .lock()
                    .unpoisoned()
                    .detach(h.slot(), h.generation());
                dev.pools.descriptor_epoch.fetch_add(1, Ordering::Release);
                if detached {
                    dev.cp_shared.wait_cp_idle();
                    dev.pools.drain_hardened_host_readers();
                    let _removed = dev
                        .pools
                        .buffer_views
                        .lock()
                        .unpoisoned()
                        .finish_detached_remove(h.slot());
                }
            }
            #[cfg(not(feature = "hardened"))]
            {
                let _removed = dev
                    .pools
                    .buffer_views
                    .lock()
                    .unpoisoned()
                    .remove(h.slot(), h.generation());
                dev.pools.descriptor_epoch.fetch_add(1, Ordering::Release);
            }
        }
    }

    pub(crate) unsafe fn get_buffer_device_address(
        device: sys::VkDevice,
        p_info: *const sys::VkBufferDeviceAddressInfo,
    ) -> sys::VkDeviceAddress {
        if device.is_null() || p_info.is_null() {
            return 0;
        }
        let dev = &*(device as *const VrooomDevice);
        let buf_h = GenHandle::from_raw_handle((*p_info).buffer);
        let bufs = dev.pools.buffers.lock().unpoisoned();
        bufs.get(buf_h.slot(), buf_h.generation())
            .map(|b| b.bound_ptr as u64)
            .unwrap_or(0)
    }

    pub(crate) unsafe fn create_render_pass(
        device: sys::VkDevice,
        p_create_info: *const sys::VkRenderPassCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_render_pass: *mut sys::VkRenderPass,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_render_pass.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        const MAX_RP_ATTACHMENTS: usize = 1024;
        const MAX_RP_SUBPASSES: usize = 256;
        let info = &*p_create_info;
        let att_count = if info.pAttachments.is_null() {
            0
        } else {
            info.attachmentCount as usize
        };
        let sp_count_req = if info.pSubpasses.is_null() {
            0
        } else {
            info.subpassCount as usize
        };
        if att_count > MAX_RP_ATTACHMENTS || sp_count_req > MAX_RP_SUBPASSES {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        let mut attachment_formats = Vec::new();
        let mut attachment_load_ops = Vec::new();
        let mut attachment_store_ops = Vec::new();
        let mut attachment_stencil_load_ops = Vec::new();
        let mut attachment_stencil_store_ops = Vec::new();
        let mut attachment_is_depth_stencil = Vec::new();
        let mut attachment_used = Vec::new();
        let mut subpasses = Vec::new();
        if attachment_formats.try_reserve_exact(att_count).is_err()
            || attachment_load_ops.try_reserve_exact(att_count).is_err()
            || attachment_store_ops.try_reserve_exact(att_count).is_err()
            || attachment_stencil_load_ops
                .try_reserve_exact(att_count)
                .is_err()
            || attachment_stencil_store_ops
                .try_reserve_exact(att_count)
                .is_err()
            || attachment_is_depth_stencil
                .try_reserve_exact(att_count)
                .is_err()
            || attachment_used.try_reserve_exact(att_count).is_err()
            || subpasses.try_reserve_exact(sp_count_req.max(1)).is_err()
        {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        attachment_load_ops.resize(att_count, sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE);
        attachment_store_ops.resize(att_count, sys::VK_ATTACHMENT_STORE_OP_STORE);
        attachment_stencil_load_ops.resize(att_count, sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE);
        attachment_stencil_store_ops.resize(att_count, sys::VK_ATTACHMENT_STORE_OP_STORE);
        attachment_is_depth_stencil.resize(att_count, false);
        attachment_used.resize(att_count, false);
        let mut rp = RenderPassState {
            attachment_count: att_count,
            attachment_formats,
            attachment_load_ops,
            attachment_store_ops,
            attachment_stencil_load_ops,
            attachment_stencil_store_ops,
            attachment_is_depth_stencil,
            attachment_used,
            subpass_count: 0,
            subpasses,
        };
        for i in 0..att_count {
            let att = &*info.pAttachments.add(i);
            rp.attachment_formats.push((att.format, att.samples));
            rp.attachment_load_ops[i] = att.loadOp;
            rp.attachment_store_ops[i] = att.storeOp;
            rp.attachment_stencil_load_ops[i] = att.stencilLoadOp;
            rp.attachment_stencil_store_ops[i] = att.stencilStoreOp;
            rp.attachment_is_depth_stencil[i] = format_info(att.format)
                .map(|f| f.is_depth || f.is_stencil)
                .unwrap_or(false);
        }
        if info.subpassCount > 0 && !info.pSubpasses.is_null() {
            let sp_n = info.subpassCount as usize;
            rp.subpass_count = sp_n;
            rp.subpasses.resize(sp_n, SubpassState::default());
            for si in 0..sp_n {
                let sp = &*info.pSubpasses.add(si);
                let mut sp_state = SubpassState::default();
                if !sp.pColorAttachments.is_null() {
                    let n = (sp.colorAttachmentCount as usize).min(MAX_COLOR_ATTACHMENTS);
                    sp_state.color_count = n;
                    for loc in 0..n {
                        let cref = &*sp.pColorAttachments.add(loc);
                        if cref.attachment != sys::VK_ATTACHMENT_UNUSED as u32
                            && (cref.attachment as usize) < att_count
                        {
                            sp_state.color_attachment_indices[loc] = cref.attachment;
                        }
                        if !sp.pResolveAttachments.is_null() {
                            let rref = &*sp.pResolveAttachments.add(loc);
                            if rref.attachment != sys::VK_ATTACHMENT_UNUSED as u32
                                && (rref.attachment as usize) < att_count
                            {
                                sp_state.resolve_attachment_indices[loc] = rref.attachment;
                            }
                        }
                    }
                }
                if !sp.pInputAttachments.is_null() {
                    let n = (sp.inputAttachmentCount as usize).min(MAX_COLOR_ATTACHMENTS);
                    sp_state.input_count = n;
                    for loc in 0..n {
                        let iref = &*sp.pInputAttachments.add(loc);
                        if iref.attachment != sys::VK_ATTACHMENT_UNUSED as u32
                            && (iref.attachment as usize) < att_count
                        {
                            sp_state.input_attachment_indices[loc] = iref.attachment;
                        }
                    }
                }
                if !sp.pDepthStencilAttachment.is_null() {
                    let dref = &*sp.pDepthStencilAttachment;
                    if dref.attachment != sys::VK_ATTACHMENT_UNUSED as u32
                        && (dref.attachment as usize) < att_count
                    {
                        sp_state.depth_attachment_index = Some(dref.attachment);
                    }
                }
                rp.subpasses[si] = sp_state;
            }
            walk_pnext(info.pNext, |node| {
                if (*node).sType == sys::VK_STRUCTURE_TYPE_RENDER_PASS_MULTIVIEW_CREATE_INFO {
                    let mv = &*(node as *const sys::VkRenderPassMultiviewCreateInfo);
                    if !mv.pViewMasks.is_null() {
                        let n = (mv.subpassCount as usize).min(rp.subpass_count);
                        for si in 0..n {
                            rp.subpasses[si].view_mask = *mv.pViewMasks.add(si);
                        }
                    }
                }
            });
        } else {
            rp.subpass_count = 1;
            let mut sp0 = SubpassState::default();
            for i in 0..att_count {
                if rp.attachment_is_depth_stencil[i] && sp0.depth_attachment_index.is_none() {
                    sp0.depth_attachment_index = Some(i as u32);
                } else if !rp.attachment_is_depth_stencil[i]
                    && sp0.color_count < MAX_COLOR_ATTACHMENTS
                {
                    sp0.color_attachment_indices[sp0.color_count] = i as u32;
                    sp0.color_count += 1;
                }
            }
            rp.subpasses.push(sp0);
        }
        rp.recompute_used_attachments();
        let dev = &*(device as *const VrooomDevice);
        let mut guard = dev.pools.render_passes.lock().unpoisoned();
        let Some((slot, gen)) = guard.insert(Arc::new(rp)) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_render_pass = GenHandle::pack(HandleKind::RenderPass, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn create_render_pass2(
        device: sys::VkDevice,
        p_create_info: *const sys::VkRenderPassCreateInfo2,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_render_pass: *mut sys::VkRenderPass,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_render_pass.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        const MAX_RP_ATTACHMENTS: usize = 1024;
        const MAX_RP_SUBPASSES: usize = 256;
        let info = &*p_create_info;
        let att_count = if info.pAttachments.is_null() {
            0
        } else {
            info.attachmentCount as usize
        };
        let sp_count_req = if info.pSubpasses.is_null() {
            0
        } else {
            info.subpassCount as usize
        };
        if att_count > MAX_RP_ATTACHMENTS || sp_count_req > MAX_RP_SUBPASSES {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        let mut attachment_formats = Vec::new();
        let mut attachment_load_ops = Vec::new();
        let mut attachment_store_ops = Vec::new();
        let mut attachment_stencil_load_ops = Vec::new();
        let mut attachment_stencil_store_ops = Vec::new();
        let mut attachment_is_depth_stencil = Vec::new();
        let mut attachment_used = Vec::new();
        let mut subpasses = Vec::new();
        if attachment_formats.try_reserve_exact(att_count).is_err()
            || attachment_load_ops.try_reserve_exact(att_count).is_err()
            || attachment_store_ops.try_reserve_exact(att_count).is_err()
            || attachment_stencil_load_ops
                .try_reserve_exact(att_count)
                .is_err()
            || attachment_stencil_store_ops
                .try_reserve_exact(att_count)
                .is_err()
            || attachment_is_depth_stencil
                .try_reserve_exact(att_count)
                .is_err()
            || attachment_used.try_reserve_exact(att_count).is_err()
            || subpasses.try_reserve_exact(sp_count_req.max(1)).is_err()
        {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        attachment_load_ops.resize(att_count, sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE);
        attachment_store_ops.resize(att_count, sys::VK_ATTACHMENT_STORE_OP_STORE);
        attachment_stencil_load_ops.resize(att_count, sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE);
        attachment_stencil_store_ops.resize(att_count, sys::VK_ATTACHMENT_STORE_OP_STORE);
        attachment_is_depth_stencil.resize(att_count, false);
        attachment_used.resize(att_count, false);
        let mut rp = RenderPassState {
            attachment_count: att_count,
            attachment_formats,
            attachment_load_ops,
            attachment_store_ops,
            attachment_stencil_load_ops,
            attachment_stencil_store_ops,
            attachment_is_depth_stencil,
            attachment_used,
            subpass_count: 0,
            subpasses,
        };
        for i in 0..att_count {
            let att = &*info.pAttachments.add(i);
            rp.attachment_formats.push((att.format, att.samples));
            rp.attachment_load_ops[i] = att.loadOp;
            rp.attachment_store_ops[i] = att.storeOp;
            rp.attachment_stencil_load_ops[i] = att.stencilLoadOp;
            rp.attachment_stencil_store_ops[i] = att.stencilStoreOp;
            rp.attachment_is_depth_stencil[i] = format_info(att.format)
                .map(|f| f.is_depth || f.is_stencil)
                .unwrap_or(false);
        }
        if info.subpassCount > 0 && !info.pSubpasses.is_null() {
            let sp_n = info.subpassCount as usize;
            rp.subpass_count = sp_n;
            rp.subpasses.resize(sp_n, SubpassState::default());
            for si in 0..sp_n {
                let sp = &*info.pSubpasses.add(si);
                let mut sp_state = SubpassState::default();
                sp_state.view_mask = sp.viewMask;
                if !sp.pColorAttachments.is_null() {
                    let n = (sp.colorAttachmentCount as usize).min(MAX_COLOR_ATTACHMENTS);
                    sp_state.color_count = n;
                    for loc in 0..n {
                        let cref = &*sp.pColorAttachments.add(loc);
                        if cref.attachment != sys::VK_ATTACHMENT_UNUSED as u32
                            && (cref.attachment as usize) < att_count
                        {
                            sp_state.color_attachment_indices[loc] = cref.attachment;
                        }
                        if !sp.pResolveAttachments.is_null() {
                            let rref = &*sp.pResolveAttachments.add(loc);
                            if rref.attachment != sys::VK_ATTACHMENT_UNUSED as u32
                                && (rref.attachment as usize) < att_count
                            {
                                sp_state.resolve_attachment_indices[loc] = rref.attachment;
                            }
                        }
                    }
                }
                if !sp.pInputAttachments.is_null() {
                    let n = (sp.inputAttachmentCount as usize).min(MAX_COLOR_ATTACHMENTS);
                    sp_state.input_count = n;
                    for loc in 0..n {
                        let iref = &*sp.pInputAttachments.add(loc);
                        if iref.attachment != sys::VK_ATTACHMENT_UNUSED as u32
                            && (iref.attachment as usize) < att_count
                        {
                            sp_state.input_attachment_indices[loc] = iref.attachment;
                        }
                    }
                }
                if !sp.pDepthStencilAttachment.is_null() {
                    let dref = &*sp.pDepthStencilAttachment;
                    if dref.attachment != sys::VK_ATTACHMENT_UNUSED as u32
                        && (dref.attachment as usize) < att_count
                    {
                        sp_state.depth_attachment_index = Some(dref.attachment);
                    }
                }
                walk_pnext(sp.pNext, |node| {
                    if (*node).sType
                        == sys::VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_DEPTH_STENCIL_RESOLVE
                    {
                        let dsr = &*(node as *const sys::VkSubpassDescriptionDepthStencilResolve);
                        if !dsr.pDepthStencilResolveAttachment.is_null() {
                            let rref = &*dsr.pDepthStencilResolveAttachment;
                            if rref.attachment != sys::VK_ATTACHMENT_UNUSED as u32
                                && (rref.attachment as usize) < att_count
                            {
                                sp_state.depth_resolve_attachment_index = Some(rref.attachment);
                                sp_state.depth_resolve_mode = dsr.depthResolveMode;
                                sp_state.stencil_resolve_mode = dsr.stencilResolveMode;
                            }
                        }
                    }
                });
                rp.subpasses[si] = sp_state;
            }
        } else {
            rp.subpass_count = 1;
            let mut sp0 = SubpassState::default();
            for i in 0..att_count {
                if rp.attachment_is_depth_stencil[i] && sp0.depth_attachment_index.is_none() {
                    sp0.depth_attachment_index = Some(i as u32);
                } else if !rp.attachment_is_depth_stencil[i]
                    && sp0.color_count < MAX_COLOR_ATTACHMENTS
                {
                    sp0.color_attachment_indices[sp0.color_count] = i as u32;
                    sp0.color_count += 1;
                }
            }
            rp.subpasses.push(sp0);
        }
        rp.recompute_used_attachments();
        let dev = &*(device as *const VrooomDevice);
        let mut guard = dev.pools.render_passes.lock().unpoisoned();
        let Some((slot, gen)) = guard.insert(Arc::new(rp)) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_render_pass = GenHandle::pack(HandleKind::RenderPass, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn get_render_area_granularity(
        _device: sys::VkDevice,
        _render_pass: sys::VkRenderPass,
        p_granularity: *mut sys::VkExtent2D,
    ) {
        if !p_granularity.is_null() {
            *p_granularity = sys::VkExtent2D {
                width: 1,
                height: 1,
            };
        }
    }

    pub(crate) unsafe fn destroy_render_pass(
        device: sys::VkDevice,
        render_pass: sys::VkRenderPass,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || render_pass.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(render_pass);
        dev.pools
            .remove_object_name(sys::VK_OBJECT_TYPE_RENDER_PASS, h.0);
        if h.matches_kind(HandleKind::RenderPass) {
            dev.pools
                .render_passes
                .lock()
                .unpoisoned()
                .remove(h.slot(), h.generation());
        }
    }

    pub(crate) unsafe fn create_framebuffer(
        device: sys::VkDevice,
        p_create_info: *const sys::VkFramebufferCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_framebuffer: *mut sys::VkFramebuffer,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_framebuffer.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_create_info;
        const MAX_RP_ATTACHMENTS: usize = 1024;
        const MAX_FB_LAYERS: u32 = 2048;
        if info.width > MAX_FB_DIM || info.height > MAX_FB_DIM || info.layers > MAX_FB_LAYERS {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        let mut attachments = Vec::new();
        let mut attachment_count = 0usize;
        let is_imageless = (info.flags & sys::VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT) != 0;
        if is_imageless {
            walk_pnext(info.pNext, |node| {
                if (*node).sType == sys::VK_STRUCTURE_TYPE_FRAMEBUFFER_ATTACHMENTS_CREATE_INFO {
                    let faci = &*(node as *const sys::VkFramebufferAttachmentsCreateInfo);
                    attachment_count = faci.attachmentImageInfoCount as usize;
                }
            });
            if attachment_count > MAX_RP_ATTACHMENTS
                || attachments.try_reserve_exact(attachment_count).is_err()
            {
                return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
            }
            attachments.resize(attachment_count, GenHandle::NULL);
        } else if !info.pAttachments.is_null() {
            attachment_count = info.attachmentCount as usize;
            if attachment_count > MAX_RP_ATTACHMENTS
                || attachments.try_reserve_exact(attachment_count).is_err()
            {
                return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
            }
            for i in 0..attachment_count {
                attachments.push(GenHandle::from_raw_handle(*info.pAttachments.add(i)));
            }
        }
        let mut guard = dev.pools.framebuffers.lock().unpoisoned();
        let Some((slot, gen)) = guard.insert(Arc::new(FramebufferState {
            width: info.width,
            height: info.height,
            layers: info.layers.max(1),
            attachment_count,
            attachments,
        })) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_framebuffer = GenHandle::pack(HandleKind::Framebuffer, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn destroy_framebuffer(
        device: sys::VkDevice,
        framebuffer: sys::VkFramebuffer,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || framebuffer.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(framebuffer);
        dev.pools
            .remove_object_name(sys::VK_OBJECT_TYPE_FRAMEBUFFER, h.0);
        if h.matches_kind(HandleKind::Framebuffer) {
            dev.pools
                .framebuffers
                .lock()
                .unpoisoned()
                .remove(h.slot(), h.generation());
        }
    }
}
