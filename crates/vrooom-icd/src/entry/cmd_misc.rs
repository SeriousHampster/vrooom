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

//! Secondary command buffers, query pools, and event recording/host ops.

use crate::*;

impl VrooomDriver {
    // ------------------------------------------------------------------------
    // Secondary Command Buffers, Query Pools & Events
    // ------------------------------------------------------------------------

    pub(crate) unsafe fn cmd_execute_commands(
        command_buffer: sys::VkCommandBuffer,
        command_buffer_count: u32,
        p_command_buffers: *const sys::VkCommandBuffer,
    ) {
        if command_buffer.is_null() || p_command_buffers.is_null() || command_buffer_count == 0 {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        // Vulkan VUID-vkCmdExecuteCommands-commandBuffer-00093: only primary command buffers may
        // record vkCmdExecuteCommands (prevents nested secondary CB snapshot UAF).
        if cb.level != sys::VK_COMMAND_BUFFER_LEVEL_PRIMARY {
            return;
        }
        let mut idx = 0usize;
        let total = command_buffer_count as usize;
        while idx < total {
            let chunk = (total - idx).min(32);
            let mut payload = CmdExecuteCommandsPayload {
                count: 0,
                _pad: 0,
                cbs: [0u64; 32],
            };
            let mut out_n = 0usize;
            for i in 0..chunk {
                let sec_raw = *p_command_buffers.add(idx + i) as *const VrooomCommandBuffer;
                if sec_raw.is_null() || std::ptr::eq(sec_raw, cb) {
                    continue;
                }
                let sec = &*sec_raw;
                if sec.level != sys::VK_COMMAND_BUFFER_LEVEL_SECONDARY || sec.device != cb.device {
                    continue;
                }
                let snap = if let Some(ref existing) = sec.secondary_snapshot {
                    Arc::clone(existing)
                } else if let Some(cloned) = sec.tokens.try_clone_active() {
                    Arc::new(cloned)
                } else {
                    cb.tokens.oom_or_overflow = true;
                    return;
                };
                let Some(mut as_jobs_copy) = try_vec_with_capacity(sec.as_jobs.len()) else {
                    cb.tokens.oom_or_overflow = true;
                    return;
                };
                as_jobs_copy.extend(sec.as_jobs.iter().cloned());
                let Some(mut push_layouts_copy) =
                    try_vec_with_capacity(sec.kept_push_layouts.len())
                else {
                    cb.tokens.oom_or_overflow = true;
                    return;
                };
                push_layouts_copy.extend(sec.kept_push_layouts.iter().cloned());
                let needed = 1usize.saturating_add(sec.kept_secondaries.len());
                if cb.kept_secondaries.try_reserve(needed).is_err() {
                    cb.tokens.oom_or_overflow = true;
                    return;
                }
                let ptr_u64 = Arc::as_ptr(&snap) as u64;
                cb.kept_secondaries
                    .push((snap, as_jobs_copy, push_layouts_copy));
                if !sec.kept_secondaries.is_empty() {
                    cb.kept_secondaries
                        .extend(sec.kept_secondaries.iter().cloned());
                }
                payload.cbs[out_n] = ptr_u64;
                out_n += 1;
            }
            if out_n > 0 {
                payload.count = out_n as u32;
                let _ = cb.tokens.push_pod(CmdOpcode::ExecuteCommands, 0, &payload);
            }
            idx += chunk;
        }
    }

    pub(crate) unsafe fn create_query_pool(
        device: sys::VkDevice,
        p_create_info: *const sys::VkQueryPoolCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_query_pool: *mut sys::VkQueryPool,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_query_pool.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let ci = &*p_create_info;
        let dev = &*(device as *const VrooomDevice);
        let Some(qp) = QueryPoolState::try_new(ci.queryType, ci.queryCount, ci.pipelineStatistics)
        else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        let mut pools = dev.pools.query_pools.lock().unpoisoned();
        let Some((slot, gen)) = pools.insert(Arc::new(qp)) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_query_pool = GenHandle::pack(HandleKind::QueryPool, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn destroy_query_pool(
        device: sys::VkDevice,
        query_pool: sys::VkQueryPool,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || query_pool.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(query_pool);
        dev.pools
            .remove_object_name(sys::VK_OBJECT_TYPE_QUERY_POOL, h.0);
        if h.matches_kind(HandleKind::QueryPool) {
            let _ = dev
                .pools
                .query_pools
                .lock()
                .unpoisoned()
                .remove(h.slot(), h.generation());
        }
    }

    pub(crate) unsafe fn reset_query_pool(
        device: sys::VkDevice,
        query_pool: sys::VkQueryPool,
        first_query: u32,
        query_count: u32,
    ) {
        if device.is_null() || query_pool.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(query_pool);
        if h.matches_kind(HandleKind::QueryPool) {
            let qp_opt = dev
                .pools
                .query_pools
                .lock()
                .unpoisoned()
                .get(h.slot(), h.generation())
                .cloned();
            if let Some(qp) = qp_opt {
                qp.reset(first_query, query_count);
            }
        }
    }

    pub(crate) unsafe fn get_query_pool_results(
        device: sys::VkDevice,
        query_pool: sys::VkQueryPool,
        first_query: u32,
        query_count: u32,
        data_size: usize,
        p_data: *mut c_void,
        stride: sys::VkDeviceSize,
        flags: sys::VkQueryResultFlags,
    ) -> sys::VkResult {
        if device.is_null() || query_pool.is_null() || p_data.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(query_pool);
        if !h.matches_kind(HandleKind::QueryPool) {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let qp_opt = dev
            .pools
            .query_pools
            .lock()
            .unpoisoned()
            .get(h.slot(), h.generation())
            .cloned();
        let Some(qp) = qp_opt else {
            return sys::VK_ERROR_DEVICE_LOST;
        };
        if (flags & sys::VK_QUERY_RESULT_WAIT_BIT) != 0
            && !qp.all_available(first_query, query_count)
        {
            let _ = Self::device_wait_idle(device);
        }
        qp.write_results(
            first_query,
            query_count,
            p_data as *mut u8,
            data_size,
            stride,
            flags,
        )
    }

    pub(crate) unsafe fn cmd_reset_query_pool(
        command_buffer: sys::VkCommandBuffer,
        query_pool: sys::VkQueryPool,
        first_query: u32,
        query_count: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::ResetQueryPool,
            0,
            &CmdQueryPayload {
                query_pool: GenHandle::from_raw_handle(query_pool).0,
                first_query,
                query_count,
                flags: 0,
                index: 0,
            },
        );
    }

    pub(crate) unsafe fn cmd_begin_query(
        command_buffer: sys::VkCommandBuffer,
        query_pool: sys::VkQueryPool,
        query: u32,
        flags: sys::VkQueryControlFlags,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::BeginQuery,
            0,
            &CmdQueryPayload {
                query_pool: GenHandle::from_raw_handle(query_pool).0,
                first_query: query,
                query_count: 1,
                flags,
                index: 0,
            },
        );
    }

    pub(crate) unsafe fn cmd_end_query(
        command_buffer: sys::VkCommandBuffer,
        query_pool: sys::VkQueryPool,
        query: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::EndQuery,
            0,
            &CmdQueryPayload {
                query_pool: GenHandle::from_raw_handle(query_pool).0,
                first_query: query,
                query_count: 1,
                flags: 0,
                index: 0,
            },
        );
    }

    pub(crate) unsafe fn cmd_begin_query_indexed_ext(
        command_buffer: sys::VkCommandBuffer,
        query_pool: sys::VkQueryPool,
        query: u32,
        flags: sys::VkQueryControlFlags,
        index: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::BeginQueryIndexedEXT,
            0,
            &CmdQueryPayload {
                query_pool: GenHandle::from_raw_handle(query_pool).0,
                first_query: query,
                query_count: 1,
                flags,
                index,
            },
        );
    }

    pub(crate) unsafe fn cmd_end_query_indexed_ext(
        command_buffer: sys::VkCommandBuffer,
        query_pool: sys::VkQueryPool,
        query: u32,
        index: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::EndQueryIndexedEXT,
            0,
            &CmdQueryPayload {
                query_pool: GenHandle::from_raw_handle(query_pool).0,
                first_query: query,
                query_count: 1,
                flags: 0,
                index,
            },
        );
    }

    pub(crate) unsafe fn cmd_write_timestamp(
        command_buffer: sys::VkCommandBuffer,
        _pipeline_stage: sys::VkPipelineStageFlagBits,
        query_pool: sys::VkQueryPool,
        query: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::WriteTimestamp,
            0,
            &CmdQueryPayload {
                query_pool: GenHandle::from_raw_handle(query_pool).0,
                first_query: query,
                query_count: 1,
                flags: 0,
                index: 0,
            },
        );
    }

    pub(crate) unsafe fn cmd_write_timestamp2(
        command_buffer: sys::VkCommandBuffer,
        _stage: sys::VkPipelineStageFlags2,
        query_pool: sys::VkQueryPool,
        query: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::WriteTimestamp2,
            0,
            &CmdQueryPayload {
                query_pool: GenHandle::from_raw_handle(query_pool).0,
                first_query: query,
                query_count: 1,
                flags: 0,
                index: 0,
            },
        );
    }

    pub(crate) unsafe fn cmd_copy_query_pool_results(
        command_buffer: sys::VkCommandBuffer,
        query_pool: sys::VkQueryPool,
        first_query: u32,
        query_count: u32,
        dst_buffer: sys::VkBuffer,
        dst_offset: sys::VkDeviceSize,
        stride: sys::VkDeviceSize,
        flags: sys::VkQueryResultFlags,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::CopyQueryPoolResults,
            0,
            &CmdCopyQueryPoolResultsPayload {
                query_pool: GenHandle::from_raw_handle(query_pool).0,
                dst_buffer: GenHandle::from_raw_handle(dst_buffer).0,
                dst_offset,
                stride,
                first_query,
                query_count,
                flags,
                _pad: 0,
            },
        );
    }

    // ---- VK_KHR_device_address_commands ----

    pub(crate) unsafe fn cmd_bind_index_buffer3_khr(
        command_buffer: sys::VkCommandBuffer,
        p_info: *const sys::VkBindIndexBuffer3InfoKHR,
    ) {
        if command_buffer.is_null() || p_info.is_null() {
            return;
        }
        let info = &*p_info;
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::BindIndexBuffer3KHR,
            0,
            &CmdBindIndexBuffer3Payload {
                address: info.addressRange.address,
                size: info.addressRange.size,
                index_type: info.indexType as u32,
                _pad: 0,
            },
        );
    }

    pub(crate) unsafe fn cmd_bind_vertex_buffers3_khr(
        command_buffer: sys::VkCommandBuffer,
        first_binding: u32,
        binding_count: u32,
        p_binding_infos: *const sys::VkBindVertexBuffer3InfoKHR,
    ) {
        if command_buffer.is_null() || p_binding_infos.is_null() || binding_count == 0 {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let count = binding_count.min(16);
        let mut payload = CmdBindVertexBuffers3Payload {
            first_binding,
            binding_count: count,
            set_stride_mask: 0,
            _pad: 0,
            addresses: [0; 16],
            sizes: [0; 16],
            strides: [0; 16],
        };
        for i in 0..count as usize {
            let bi = &*p_binding_infos.add(i);
            payload.addresses[i] = bi.addressRange.address;
            payload.sizes[i] = bi.addressRange.size;
            payload.strides[i] = bi.addressRange.stride;
            if bi.setStride != 0 {
                payload.set_stride_mask |= 1u32 << i;
            }
        }
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::BindVertexBuffers3KHR, 0, &payload);
    }

    pub(crate) unsafe fn cmd_draw_indirect2_khr(
        command_buffer: sys::VkCommandBuffer,
        p_info: *const sys::VkDrawIndirect2InfoKHR,
    ) {
        if command_buffer.is_null() || p_info.is_null() {
            return;
        }
        let info = &*p_info;
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::DrawIndirect2KHR,
            0,
            &CmdDrawIndirect2Payload {
                address: info.addressRange.address,
                size: info.addressRange.size,
                stride: info.addressRange.stride,
                draw_count: info.drawCount,
                _pad: 0,
            },
        );
    }

    pub(crate) unsafe fn cmd_draw_indexed_indirect2_khr(
        command_buffer: sys::VkCommandBuffer,
        p_info: *const sys::VkDrawIndirect2InfoKHR,
    ) {
        if command_buffer.is_null() || p_info.is_null() {
            return;
        }
        let info = &*p_info;
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::DrawIndexedIndirect2KHR,
            0,
            &CmdDrawIndirect2Payload {
                address: info.addressRange.address,
                size: info.addressRange.size,
                stride: info.addressRange.stride,
                draw_count: info.drawCount,
                _pad: 0,
            },
        );
    }

    pub(crate) unsafe fn cmd_draw_indirect_count2_khr(
        command_buffer: sys::VkCommandBuffer,
        p_info: *const sys::VkDrawIndirectCount2InfoKHR,
    ) {
        if command_buffer.is_null() || p_info.is_null() {
            return;
        }
        let info = &*p_info;
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::DrawIndirectCount2KHR,
            0,
            &CmdDrawIndirectCount2Payload {
                address: info.addressRange.address,
                size: info.addressRange.size,
                stride: info.addressRange.stride,
                count_address: info.countAddressRange.address,
                count_size: info.countAddressRange.size,
                max_draw_count: info.maxDrawCount,
                _pad: 0,
            },
        );
    }

    pub(crate) unsafe fn cmd_draw_indexed_indirect_count2_khr(
        command_buffer: sys::VkCommandBuffer,
        p_info: *const sys::VkDrawIndirectCount2InfoKHR,
    ) {
        if command_buffer.is_null() || p_info.is_null() {
            return;
        }
        let info = &*p_info;
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::DrawIndexedIndirectCount2KHR,
            0,
            &CmdDrawIndirectCount2Payload {
                address: info.addressRange.address,
                size: info.addressRange.size,
                stride: info.addressRange.stride,
                count_address: info.countAddressRange.address,
                count_size: info.countAddressRange.size,
                max_draw_count: info.maxDrawCount,
                _pad: 0,
            },
        );
    }

    pub(crate) unsafe fn cmd_dispatch_indirect2_khr(
        command_buffer: sys::VkCommandBuffer,
        p_info: *const sys::VkDispatchIndirect2InfoKHR,
    ) {
        if command_buffer.is_null() || p_info.is_null() {
            return;
        }
        let info = &*p_info;
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::DispatchIndirect2KHR,
            0,
            &CmdDispatchIndirect2Payload {
                address: info.addressRange.address,
                size: info.addressRange.size,
            },
        );
    }

    pub(crate) unsafe fn cmd_copy_memory_khr(
        command_buffer: sys::VkCommandBuffer,
        p_copy_memory_info: *const sys::VkCopyDeviceMemoryInfoKHR,
    ) {
        if command_buffer.is_null() || p_copy_memory_info.is_null() {
            return;
        }
        let info = &*p_copy_memory_info;
        if info.pRegions.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        for i in 0..info.regionCount as usize {
            let r = &*info.pRegions.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::CopyMemoryKHR,
                0,
                &CmdCopyMemoryPayload {
                    src_address: r.srcRange.address,
                    dst_address: r.dstRange.address,
                    size: r.srcRange.size.min(r.dstRange.size),
                },
            );
        }
    }

    pub(crate) unsafe fn cmd_copy_memory_to_image_khr(
        command_buffer: sys::VkCommandBuffer,
        p_copy_memory_info: *const sys::VkCopyDeviceMemoryImageInfoKHR,
    ) {
        if command_buffer.is_null() || p_copy_memory_info.is_null() {
            return;
        }
        let info = &*p_copy_memory_info;
        if info.pRegions.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let img_h = GenHandle::from_raw_handle(info.image).0;
        for i in 0..info.regionCount as usize {
            let r = &*info.pRegions.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::CopyMemoryToImageKHR,
                0,
                &CmdCopyMemoryImagePayload {
                    image: img_h,
                    address: r.addressRange.address,
                    address_size: r.addressRange.size,
                    row_length: r.addressRowLength,
                    image_height: r.addressImageHeight,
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

    pub(crate) unsafe fn cmd_copy_image_to_memory_khr(
        command_buffer: sys::VkCommandBuffer,
        p_copy_memory_info: *const sys::VkCopyDeviceMemoryImageInfoKHR,
    ) {
        if command_buffer.is_null() || p_copy_memory_info.is_null() {
            return;
        }
        let info = &*p_copy_memory_info;
        if info.pRegions.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let img_h = GenHandle::from_raw_handle(info.image).0;
        for i in 0..info.regionCount as usize {
            let r = &*info.pRegions.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::CopyImageToMemoryKHR,
                0,
                &CmdCopyMemoryImagePayload {
                    image: img_h,
                    address: r.addressRange.address,
                    address_size: r.addressRange.size,
                    row_length: r.addressRowLength,
                    image_height: r.addressImageHeight,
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

    pub(crate) unsafe fn cmd_update_memory_khr(
        command_buffer: sys::VkCommandBuffer,
        p_dst_range: *const sys::VkDeviceAddressRangeKHR,
        _dst_flags: sys::VkAddressCommandFlagsKHR,
        data_size: sys::VkDeviceSize,
        p_data: *const c_void,
    ) {
        if command_buffer.is_null() || p_dst_range.is_null() || p_data.is_null() || data_size == 0 {
            return;
        }
        let range = &*p_dst_range;
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let total = data_size.min(range.size).min(65536) as usize;
        let Some(bytes) = checked_raw_slice(p_data as *const u8, total) else {
            return;
        };
        let mut cursor = 0usize;
        while cursor < bytes.len() {
            let chunk = (bytes.len() - cursor).min(4096);
            let Some(dst_address) = range.address.checked_add(cursor as u64) else {
                break;
            };
            let hdr = CmdUpdateMemoryHeader {
                dst_address,
                dst_size: range.size.saturating_sub(cursor as u64),
                data_size: chunk as u32,
                _pad: 0,
            };
            if !cb.tokens.push_pod_with_bytes(
                CmdOpcode::UpdateMemoryKHR,
                0,
                &hdr,
                &bytes[cursor..cursor + chunk],
            ) {
                break;
            }
            cursor += chunk;
        }
    }

    pub(crate) unsafe fn cmd_fill_memory_khr(
        command_buffer: sys::VkCommandBuffer,
        p_dst_range: *const sys::VkDeviceAddressRangeKHR,
        _dst_flags: sys::VkAddressCommandFlagsKHR,
        data: u32,
    ) {
        if command_buffer.is_null() || p_dst_range.is_null() {
            return;
        }
        let range = &*p_dst_range;
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::FillMemoryKHR,
            0,
            &CmdFillMemoryPayload {
                dst_address: range.address,
                size: range.size,
                data,
                _pad: 0,
            },
        );
    }

    pub(crate) unsafe fn cmd_copy_query_pool_results_to_memory_khr(
        command_buffer: sys::VkCommandBuffer,
        query_pool: sys::VkQueryPool,
        first_query: u32,
        query_count: u32,
        p_dst_range: *const sys::VkStridedDeviceAddressRangeKHR,
        _dst_flags: sys::VkAddressCommandFlagsKHR,
        query_result_flags: sys::VkQueryResultFlags,
    ) {
        if command_buffer.is_null() || p_dst_range.is_null() {
            return;
        }
        let range = &*p_dst_range;
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::CopyQueryPoolResultsToMemoryKHR,
            0,
            &CmdCopyQueryPoolResultsToMemoryPayload {
                query_pool: GenHandle::from_raw_handle(query_pool).0,
                dst_address: range.address,
                dst_size: range.size,
                stride: range.stride,
                first_query,
                query_count,
                flags: query_result_flags,
                _pad: 0,
            },
        );
    }

    // ---- VK_EXT_transform_feedback (and VK_KHR_device_address_commands 2EXT variants) ----

    pub(crate) unsafe fn cmd_bind_transform_feedback_buffers_ext(
        command_buffer: sys::VkCommandBuffer,
        first_binding: u32,
        binding_count: u32,
        p_buffers: *const sys::VkBuffer,
        p_offsets: *const sys::VkDeviceSize,
        p_sizes: *const sys::VkDeviceSize,
    ) {
        if command_buffer.is_null()
            || p_buffers.is_null()
            || p_offsets.is_null()
            || binding_count == 0
        {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let count = binding_count.min(4);
        let mut payload = CmdBindTransformFeedbackBuffersPayload {
            first_binding,
            binding_count: count,
            is_addr: 0,
            _pad: 0,
            buffers_or_addrs: [0; 4],
            offsets: [0; 4],
            sizes: [u64::MAX; 4],
        };
        for i in 0..count as usize {
            payload.buffers_or_addrs[i] = GenHandle::from_raw_handle(*p_buffers.add(i)).0;
            payload.offsets[i] = *p_offsets.add(i);
            if !p_sizes.is_null() {
                payload.sizes[i] = *p_sizes.add(i);
            }
        }
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::BindTransformFeedbackBuffersEXT, 0, &payload);
    }

    pub(crate) unsafe fn cmd_bind_transform_feedback_buffers2_ext(
        command_buffer: sys::VkCommandBuffer,
        first_binding: u32,
        binding_count: u32,
        p_binding_infos: *const sys::VkBindTransformFeedbackBuffer2InfoEXT,
    ) {
        if command_buffer.is_null() || p_binding_infos.is_null() || binding_count == 0 {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let count = binding_count.min(4);
        let mut payload = CmdBindTransformFeedbackBuffersPayload {
            first_binding,
            binding_count: count,
            is_addr: 1,
            _pad: 0,
            buffers_or_addrs: [0; 4],
            offsets: [0; 4],
            sizes: [0; 4],
        };
        for i in 0..count as usize {
            let bi = &*p_binding_infos.add(i);
            payload.buffers_or_addrs[i] = bi.addressRange.address;
            payload.sizes[i] = bi.addressRange.size;
        }
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::BindTransformFeedbackBuffers2EXT, 0, &payload);
    }

    pub(crate) unsafe fn cmd_begin_transform_feedback_ext(
        command_buffer: sys::VkCommandBuffer,
        first_counter_buffer: u32,
        counter_buffer_count: u32,
        p_counter_buffers: *const sys::VkBuffer,
        p_counter_buffer_offsets: *const sys::VkDeviceSize,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let count = if p_counter_buffers.is_null() {
            0
        } else {
            counter_buffer_count.min(4)
        };
        let mut payload = CmdTransformFeedbackCounterPayload {
            first_counter: first_counter_buffer,
            counter_count: count,
            is_addr: 0,
            _pad: 0,
            buffers_or_addrs: [0; 4],
            offsets: [0; 4],
        };
        for i in 0..count as usize {
            payload.buffers_or_addrs[i] = GenHandle::from_raw_handle(*p_counter_buffers.add(i)).0;
            if !p_counter_buffer_offsets.is_null() {
                payload.offsets[i] = *p_counter_buffer_offsets.add(i);
            }
        }
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::BeginTransformFeedbackEXT, 0, &payload);
    }

    pub(crate) unsafe fn cmd_begin_transform_feedback2_ext(
        command_buffer: sys::VkCommandBuffer,
        first_counter_range: u32,
        counter_range_count: u32,
        p_counter_infos: *const sys::VkBindTransformFeedbackBuffer2InfoEXT,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let count = if p_counter_infos.is_null() {
            0
        } else {
            counter_range_count.min(4)
        };
        let mut payload = CmdTransformFeedbackCounterPayload {
            first_counter: first_counter_range,
            counter_count: count,
            is_addr: 1,
            _pad: 0,
            buffers_or_addrs: [0; 4],
            offsets: [0; 4],
        };
        for i in 0..count as usize {
            payload.buffers_or_addrs[i] = (*p_counter_infos.add(i)).addressRange.address;
        }
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::BeginTransformFeedback2EXT, 0, &payload);
    }

    pub(crate) unsafe fn cmd_end_transform_feedback_ext(
        command_buffer: sys::VkCommandBuffer,
        first_counter_buffer: u32,
        counter_buffer_count: u32,
        p_counter_buffers: *const sys::VkBuffer,
        p_counter_buffer_offsets: *const sys::VkDeviceSize,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let count = if p_counter_buffers.is_null() {
            0
        } else {
            counter_buffer_count.min(4)
        };
        let mut payload = CmdTransformFeedbackCounterPayload {
            first_counter: first_counter_buffer,
            counter_count: count,
            is_addr: 0,
            _pad: 0,
            buffers_or_addrs: [0; 4],
            offsets: [0; 4],
        };
        for i in 0..count as usize {
            payload.buffers_or_addrs[i] = GenHandle::from_raw_handle(*p_counter_buffers.add(i)).0;
            if !p_counter_buffer_offsets.is_null() {
                payload.offsets[i] = *p_counter_buffer_offsets.add(i);
            }
        }
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::EndTransformFeedbackEXT, 0, &payload);
    }

    pub(crate) unsafe fn cmd_end_transform_feedback2_ext(
        command_buffer: sys::VkCommandBuffer,
        first_counter_range: u32,
        counter_range_count: u32,
        p_counter_infos: *const sys::VkBindTransformFeedbackBuffer2InfoEXT,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let count = if p_counter_infos.is_null() {
            0
        } else {
            counter_range_count.min(4)
        };
        let mut payload = CmdTransformFeedbackCounterPayload {
            first_counter: first_counter_range,
            counter_count: count,
            is_addr: 1,
            _pad: 0,
            buffers_or_addrs: [0; 4],
            offsets: [0; 4],
        };
        for i in 0..count as usize {
            payload.buffers_or_addrs[i] = (*p_counter_infos.add(i)).addressRange.address;
        }
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::EndTransformFeedback2EXT, 0, &payload);
    }

    pub(crate) unsafe fn cmd_draw_indirect_byte_count_ext(
        command_buffer: sys::VkCommandBuffer,
        instance_count: u32,
        first_instance: u32,
        counter_buffer: sys::VkBuffer,
        counter_buffer_offset: sys::VkDeviceSize,
        counter_offset: u32,
        vertex_stride: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::DrawIndirectByteCountEXT,
            0,
            &CmdDrawIndirectByteCountPayload {
                instance_count,
                first_instance,
                counter_offset,
                vertex_stride,
                buffer_or_addr: GenHandle::from_raw_handle(counter_buffer).0,
                buffer_offset: counter_buffer_offset,
                is_addr: 0,
                _pad: 0,
            },
        );
    }

    pub(crate) unsafe fn cmd_draw_indirect_byte_count2_ext(
        command_buffer: sys::VkCommandBuffer,
        instance_count: u32,
        first_instance: u32,
        p_counter_info: *const sys::VkBindTransformFeedbackBuffer2InfoEXT,
        counter_offset: u32,
        vertex_stride: u32,
    ) {
        if command_buffer.is_null() || p_counter_info.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::DrawIndirectByteCount2EXT,
            0,
            &CmdDrawIndirectByteCountPayload {
                instance_count,
                first_instance,
                counter_offset,
                vertex_stride,
                buffer_or_addr: (*p_counter_info).addressRange.address,
                buffer_offset: 0,
                is_addr: 1,
                _pad: 0,
            },
        );
    }

    pub(crate) unsafe fn create_event(
        device: sys::VkDevice,
        _p_create_info: *const sys::VkEventCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_event: *mut sys::VkEvent,
    ) -> sys::VkResult {
        if device.is_null() || p_event.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let mut events = dev.pools.events.lock().unpoisoned();
        let Some((slot, gen)) = events.insert(Arc::new(EventState::new())) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_event = GenHandle::pack(HandleKind::Event, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn destroy_event(
        device: sys::VkDevice,
        event: sys::VkEvent,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || event.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(event);
        dev.pools.remove_object_name(sys::VK_OBJECT_TYPE_EVENT, h.0);
        if h.matches_kind(HandleKind::Event) {
            let _ = dev
                .pools
                .events
                .lock()
                .unpoisoned()
                .remove(h.slot(), h.generation());
        }
    }

    pub(crate) unsafe fn get_event_status(
        device: sys::VkDevice,
        event: sys::VkEvent,
    ) -> sys::VkResult {
        if device.is_null() || event.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(event);
        if !h.matches_kind(HandleKind::Event) {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let ev_opt = dev
            .pools
            .events
            .lock()
            .unpoisoned()
            .get(h.slot(), h.generation())
            .cloned();
        match ev_opt {
            Some(ev) if ev.is_set() => sys::VK_EVENT_SET,
            Some(_) => sys::VK_EVENT_RESET,
            None => sys::VK_ERROR_DEVICE_LOST,
        }
    }

    pub(crate) unsafe fn set_event(device: sys::VkDevice, event: sys::VkEvent) -> sys::VkResult {
        if device.is_null() || event.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(event);
        if h.matches_kind(HandleKind::Event) {
            let ev_opt = dev
                .pools
                .events
                .lock()
                .unpoisoned()
                .get(h.slot(), h.generation())
                .cloned();
            if let Some(ev) = ev_opt {
                ev.set();
                return sys::VK_SUCCESS;
            }
        }
        sys::VK_ERROR_DEVICE_LOST
    }

    pub(crate) unsafe fn reset_event(device: sys::VkDevice, event: sys::VkEvent) -> sys::VkResult {
        if device.is_null() || event.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(event);
        if h.matches_kind(HandleKind::Event) {
            let ev_opt = dev
                .pools
                .events
                .lock()
                .unpoisoned()
                .get(h.slot(), h.generation())
                .cloned();
            if let Some(ev) = ev_opt {
                ev.reset();
                return sys::VK_SUCCESS;
            }
        }
        sys::VK_ERROR_DEVICE_LOST
    }

    pub(crate) unsafe fn cmd_set_event(
        command_buffer: sys::VkCommandBuffer,
        event: sys::VkEvent,
        stage_mask: sys::VkPipelineStageFlags,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::SetEvent,
            0,
            &CmdEventPayload {
                event: GenHandle::from_raw_handle(event).0,
                stage_mask: stage_mask as u64,
            },
        );
    }

    pub(crate) unsafe fn cmd_set_event2(
        command_buffer: sys::VkCommandBuffer,
        event: sys::VkEvent,
        _p_dependency_info: *const sys::VkDependencyInfo,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::SetEvent2,
            0,
            &CmdEventPayload {
                event: GenHandle::from_raw_handle(event).0,
                stage_mask: 0,
            },
        );
    }

    pub(crate) unsafe fn cmd_reset_event(
        command_buffer: sys::VkCommandBuffer,
        event: sys::VkEvent,
        stage_mask: sys::VkPipelineStageFlags,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::ResetEvent,
            0,
            &CmdEventPayload {
                event: GenHandle::from_raw_handle(event).0,
                stage_mask: stage_mask as u64,
            },
        );
    }

    pub(crate) unsafe fn cmd_reset_event2(
        command_buffer: sys::VkCommandBuffer,
        event: sys::VkEvent,
        stage_mask: sys::VkPipelineStageFlags2,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::ResetEvent2,
            0,
            &CmdEventPayload {
                event: GenHandle::from_raw_handle(event).0,
                stage_mask,
            },
        );
    }

    pub(crate) unsafe fn cmd_wait_events(
        command_buffer: sys::VkCommandBuffer,
        event_count: u32,
        p_events: *const sys::VkEvent,
        _src_stage_mask: sys::VkPipelineStageFlags,
        _dst_stage_mask: sys::VkPipelineStageFlags,
        _memory_barrier_count: u32,
        _p_memory_barriers: *const sys::VkMemoryBarrier,
        _buffer_memory_barrier_count: u32,
        _p_buffer_memory_barriers: *const sys::VkBufferMemoryBarrier,
        _image_memory_barrier_count: u32,
        _p_image_memory_barriers: *const sys::VkImageMemoryBarrier,
    ) {
        if command_buffer.is_null() || p_events.is_null() || event_count == 0 {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let mut idx = 0usize;
        let total = event_count as usize;
        while idx < total {
            let chunk = (total - idx).min(16);
            let mut payload = CmdWaitEventsPayload {
                event_count: chunk as u32,
                _pad: 0,
                events: [0u64; 16],
            };
            for i in 0..chunk {
                payload.events[i] = GenHandle::from_raw_handle(*p_events.add(idx + i)).0;
            }
            let _ = cb.tokens.push_pod(CmdOpcode::WaitEvents, 0, &payload);
            idx += chunk;
        }
    }

    pub(crate) unsafe fn cmd_wait_events2(
        command_buffer: sys::VkCommandBuffer,
        event_count: u32,
        p_events: *const sys::VkEvent,
        _p_dependency_infos: *const sys::VkDependencyInfo,
    ) {
        if command_buffer.is_null() || p_events.is_null() || event_count == 0 {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let mut idx = 0usize;
        let total = event_count as usize;
        while idx < total {
            let chunk = (total - idx).min(16);
            let mut payload = CmdWaitEventsPayload {
                event_count: chunk as u32,
                _pad: 0,
                events: [0u64; 16],
            };
            for i in 0..chunk {
                payload.events[i] = GenHandle::from_raw_handle(*p_events.add(idx + i)).0;
            }
            let _ = cb.tokens.push_pod(CmdOpcode::WaitEvents2, 0, &payload);
            idx += chunk;
        }
    }
}
