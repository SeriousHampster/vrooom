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

//! VROOOM — Vulkan Rust Out-of-Order Machine (`libvulkan_vrooom.so`).
//!
//! Implements the Khronos Vulkan Loader <-> ICD v7 interface (`vk_icd.h`) backed
//! by VROOOM's zero-dynamic-allocation pools, bounded rings, per-device Command
//! Processor thread, Cranelift wide-wave SIMD JIT, and adaptive multicore pool.
//!
//! ## Module Map
//! - [`lib.rs`](self): Loader <-> ICD v7 exports (`vk_icd*`), `VrooomInstance`/`VrooomPhysicalDevice`,
//!   `VrooomDriver` forwarding `impl VulkanDriver`, and unit tests.
//! - [`entry`]: Domain-split Vulkan API entrypoints (`phys_dev`, `resources`, `descriptors`,
//!   `pipelines`, `cmd_record`, `cmd_misc`, `sync_debug`, `wsi_rt`).
//! - [`device`]: Per-device pools, sync, resources, compute/RT arenas, and CP executor.
//! - [`graphics`]: Screen tile caches, graphics states, `GraphicsArena`, geometry shards,
//!   inline 1×/4× MSAA fragment waves, transfers, and vertex gather.
//! - [`wsi`], [`android`], [`sync_file`], [`perfetto`], [`pipeline_bin`], [`state_ring`], [`stats`].

pub mod android;
pub use vrooom_rop::depth_stencil;
mod device;
mod entry;
mod graphics;
mod perfetto;
mod pipeline_bin;
pub use vrooom_rop::rop;
mod state_ring;
mod stats;
pub mod sync_file;
mod wsi;

/// Entrypoints for out-of-workspace fuzzing harnesses (`fuzz/`).
#[doc(hidden)]
pub mod fuzz_probes {
    /// Current `VK_KHR_pipeline_binary` compute & graphics binary header magics (exported so
    /// `fuzz_binary_deserializers` stays locked in sync across format bumps).
    pub const PIPELINE_BINARY_MAGIC_COMPUTE: &[u8; 8] = crate::pipeline_bin::MAGIC_COMPUTE;
    pub const PIPELINE_BINARY_MAGIC_GRAPHICS: &[u8; 8] = crate::pipeline_bin::MAGIC_GRAPHICS;

    /// Exercise `VK_KHR_pipeline_binary` compute and graphics deserializers on arbitrary bytes.
    pub fn probe_pipeline_binary(data: &[u8]) {
        let _ = crate::pipeline_bin::deserialize_compute_binary(data);
        let _ = crate::pipeline_bin::deserialize_graphics_binary(data);
    }

    /// Exercise Perfetto protobuf and IPC config parsers on arbitrary bytes.
    #[cfg(all(feature = "perfetto", unix))]
    pub fn probe_perfetto_ipc(data: &[u8]) {
        crate::perfetto::fuzz_probe_ipc_bytes(data);
    }

    /// Exercise `CmdDrawMultiPayload` entry decoding and `VK_EXT_inline_uniform_block`
    /// descriptor-set layout support queries on arbitrary fuzz bytes.
    pub fn probe_draw_multi_and_inline_ubo(data: &[u8]) {
        use vrooom_cmd::CmdDrawMultiPayload;
        use vrooom_vk::sys;

        let hdr_sz = core::mem::size_of::<CmdDrawMultiPayload>();
        if data.len() >= hdr_sz {
            // SAFETY: `CmdDrawMultiPayload` is a plain-data `#[repr(C)]` struct of `u32` fields
            // and `data.len() >= hdr_sz`, so an unaligned read of `hdr_sz` bytes is valid.
            let hdr =
                unsafe { core::ptr::read_unaligned(data.as_ptr().cast::<CmdDrawMultiPayload>()) };
            let tail = &data[hdr_sz..];
            let mut count = 0usize;
            for (draw_idx, entry) in hdr.entries(tail) {
                core::hint::black_box((draw_idx, entry));
                count += 1;
            }
            debug_assert!(count <= hdr.draw_count as usize);
        }

        // Build up to 8 descriptor-set layout bindings (including INLINE_UNIFORM_BLOCK,
        // MUTABLE_EXT, descriptor-buffer flags, and variable descriptor count flags) and query
        // `get_descriptor_set_layout_support`.
        const DESC_TYPES: [sys::VkDescriptorType; 9] = [
            sys::VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK,
            sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
            sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC,
            sys::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            sys::VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            sys::VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
            sys::VK_DESCRIPTOR_TYPE_MUTABLE_EXT,
        ];
        let n = (data.len() / 6).min(8);
        let mut bindings = [sys::VkDescriptorSetLayoutBinding::default(); 8];
        let mut flags = [0u32; 8];
        let mut mut_type_backing = [[sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; 4]; 8];
        let mut mut_lists = [sys::VkMutableDescriptorTypeListEXT::default(); 8];
        for i in 0..n {
            let b = &data[i * 6..i * 6 + 6];
            let dtype = DESC_TYPES[(b[0] as usize) % DESC_TYPES.len()];
            let dcount = u32::from_le_bytes([b[1], b[2], b[3], b[4]]);
            bindings[i] = sys::VkDescriptorSetLayoutBinding {
                binding: i as u32,
                descriptorType: dtype,
                descriptorCount: dcount,
                stageFlags: sys::VK_SHADER_STAGE_ALL,
                pImmutableSamplers: core::ptr::null(),
            };
            if (b[5] & 1) != 0 {
                flags[i] |= sys::VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT;
            }
            if (b[5] & 2) != 0 {
                flags[i] |= sys::VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
            }
            if dtype == sys::VK_DESCRIPTOR_TYPE_MUTABLE_EXT {
                let mcnt = ((b[5] >> 2) & 3) as usize;
                for k in 0..mcnt {
                    mut_type_backing[i][k] = DESC_TYPES[(b[0] as usize + k + 1) % 8];
                }
                mut_lists[i] = sys::VkMutableDescriptorTypeListEXT {
                    descriptorTypeCount: mcnt as u32,
                    pDescriptorTypes: if mcnt == 0 {
                        core::ptr::null()
                    } else {
                        mut_type_backing[i].as_ptr()
                    },
                };
            }
        }
        let mut_ci = sys::VkMutableDescriptorTypeCreateInfoEXT {
            sType: sys::VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT,
            pNext: core::ptr::null(),
            mutableDescriptorTypeListCount: n as u32,
            pMutableDescriptorTypeLists: mut_lists.as_ptr(),
        };
        let bf_ci = sys::VkDescriptorSetLayoutBindingFlagsCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
            pNext: (&mut_ci as *const sys::VkMutableDescriptorTypeCreateInfoEXT).cast(),
            bindingCount: n as u32,
            pBindingFlags: flags.as_ptr(),
        };
        let mut dsl_flags = 0u32;
        if let Some(&b0) = data.first() {
            if (b0 & 0x20) != 0 {
                dsl_flags |= sys::VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
            }
            if (b0 & 0x40) != 0 {
                dsl_flags |= sys::VK_DESCRIPTOR_SET_LAYOUT_CREATE_HOST_ONLY_POOL_BIT_EXT;
            }
        }
        let dsl_ci = sys::VkDescriptorSetLayoutCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            pNext: (&bf_ci as *const sys::VkDescriptorSetLayoutBindingFlagsCreateInfo).cast(),
            flags: dsl_flags,
            bindingCount: n as u32,
            pBindings: bindings.as_ptr(),
        };
        let mut var_sup = sys::VkDescriptorSetVariableDescriptorCountLayoutSupport {
            sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT,
            pNext: core::ptr::null_mut(),
            maxVariableDescriptorCount: 0,
        };
        let mut sup = sys::VkDescriptorSetLayoutSupport {
            sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT,
            pNext: (&mut var_sup as *mut sys::VkDescriptorSetVariableDescriptorCountLayoutSupport)
                .cast(),
            supported: 0,
        };
        // SAFETY: `get_descriptor_set_layout_support` ignores `_device`, and `&dsl_ci` / `&mut sup`
        // (along with their `pNext` chains and backing arrays) are valid stack references.
        unsafe {
            crate::VrooomDriver::get_descriptor_set_layout_support(
                core::ptr::null_mut(),
                &dsl_ci,
                &mut sup,
            );
        }
        core::hint::black_box((sup.supported, var_sup.maxVariableDescriptorCount));

        // Exercise VK_EXT_extended_dynamic_state3 / VK_EXT_color_write_enable helpers on fuzz bytes.
        let mut enables = [0u32; 12];
        for (i, slot) in enables.iter_mut().enumerate() {
            *slot = data.get(i).map_or(0, |&b| u32::from((b & 1) != 0));
        }
        let cwe_bits = crate::entry::color_write_disable_bits(&enables);
        core::hint::black_box(cwe_bits);
    }
}

use core::ffi::{c_char, c_void, CStr};
use core::sync::atomic::{AtomicU32, Ordering};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use depth_stencil::StencilFaceState;
use device::{
    execute_as_cmd_job, resolve_as_ptr_size, resolve_as_ptr_size_lockfree,
    resolve_as_ptr_size_with_bufs, vk_cull_mode_to_rast, vk_front_face_to_rast,
    AccelerationStructureState, AsBuildEntry, AsCmdJob, BufferState, CommandPoolState,
    DeferredOperationState, DescriptorPoolState, DescriptorSetLayoutState, DescriptorSetSlot,
    DescriptorSetState, DescriptorUpdateTemplateState, DeviceMemoryReportCallback,
    DeviceMemoryState, EventState, FenceState, PipelineBinaryState, PipelineCacheState,
    PipelineLayoutState, PipelineState, PrivateDataSlotState, QueryPoolState, SamplerState,
    SamplerYcbcrConversionState, SemaphoreState, ShaderModuleState, SubmitPacket,
    VrooomCommandBuffer, VrooomDevice, VrooomQueue, MAX_INLINE_UBO_SLAB_BYTES, SUBMIT_INLINE_CMDS,
};
use entry::*;
use graphics::{
    BufferViewState, ColorBlendState, DescriptorSetExtStorage, FramebufferState,
    GraphicsPipelineLibraryPart, GraphicsPipelineState, ImageState, ImageViewState, RawStageDesc,
    RenderPassState, SubpassState, VertexAttrDesc, VertexBindingDesc,
    DYN_ALPHA_TO_COVERAGE_ENABLE_EXT, DYN_ALPHA_TO_ONE_ENABLE_EXT,
    DYN_ATTACHMENT_FEEDBACK_LOOP_ENABLE_EXT, DYN_BLEND_ATTACHMENT_STATE, DYN_BLEND_CONSTANTS,
    DYN_COLOR_BLEND_ENABLE_EXT, DYN_COLOR_BLEND_EQUATION_EXT, DYN_COLOR_WRITE_ENABLE_EXT,
    DYN_COLOR_WRITE_MASK_EXT, DYN_CULL_MODE, DYN_DEPTH_BIAS, DYN_DEPTH_BIAS_ENABLE,
    DYN_DEPTH_BOUNDS, DYN_DEPTH_BOUNDS_TEST_ENABLE, DYN_DEPTH_CLAMP_ENABLE_EXT,
    DYN_DEPTH_CLIP_ENABLE_EXT, DYN_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE_EXT, DYN_DEPTH_COMPARE_OP,
    DYN_DEPTH_TEST_ENABLE, DYN_DEPTH_WRITE_ENABLE, DYN_FRONT_FACE, DYN_LINE_RASTERIZATION_MODE_EXT,
    DYN_LINE_STIPPLE, DYN_LINE_STIPPLE_ENABLE_EXT, DYN_LINE_WIDTH, DYN_LOGIC_OP_ENABLE_EXT,
    DYN_LOGIC_OP_EXT, DYN_PATCH_CONTROL_POINTS_EXT, DYN_POLYGON_MODE_EXT,
    DYN_PRIMITIVE_RESTART_ENABLE, DYN_PRIMITIVE_TOPOLOGY, DYN_PROVOKING_VERTEX_MODE_EXT,
    DYN_RASTERIZATION_SAMPLES_EXT, DYN_RASTERIZATION_STREAM_EXT, DYN_RASTERIZER_DISCARD_ENABLE,
    DYN_SAMPLE_LOCATIONS_ENABLE_EXT, DYN_SAMPLE_LOCATIONS_EXT, DYN_SAMPLE_MASK_EXT, DYN_SCISSOR,
    DYN_SCISSOR_WITH_COUNT, DYN_STENCIL_COMPARE_MASK, DYN_STENCIL_OP, DYN_STENCIL_REFERENCE,
    DYN_STENCIL_TEST_ENABLE, DYN_STENCIL_WRITE_MASK, DYN_VERTEX_INPUT_BINDING_STRIDE,
    DYN_VERTEX_INPUT_EXT, DYN_VIEWPORT, DYN_VIEWPORT_WITH_COUNT, MAX_COLOR_ATTACHMENTS,
    MAX_VIEWPORTS,
};
use vrooom_cmd::{
    ClearAttachmentEntry, CmdAsJobPayload, CmdBeginRenderPassPayload, CmdBeginRenderingPayload,
    CmdBindDescriptorSetsPayload, CmdBindIndexBuffer3Payload, CmdBindIndexBufferPayload,
    CmdBindPipelinePayload, CmdBindTransformFeedbackBuffersPayload, CmdBindVertexBuffers2Payload,
    CmdBindVertexBuffers3Payload, CmdBindVertexBuffersPayload, CmdBlitImagePayload,
    CmdClearAttachmentsPayload, CmdClearColorImagePayload, CmdClearDepthStencilImagePayload,
    CmdCopyBufferPayload, CmdCopyBufferToImagePayload, CmdCopyImagePayload,
    CmdCopyImageToBufferPayload, CmdCopyMemoryImagePayload, CmdCopyMemoryPayload,
    CmdCopyQueryPoolResultsPayload, CmdCopyQueryPoolResultsToMemoryPayload,
    CmdDebugUtilsLabelPayload, CmdDispatchBasePayload, CmdDispatchIndirect2Payload,
    CmdDispatchIndirectPayload, CmdDispatchPayload, CmdDrawIndexedPayload, CmdDrawIndirect2Payload,
    CmdDrawIndirectByteCountPayload, CmdDrawIndirectCount2Payload, CmdDrawIndirectCountPayload,
    CmdDrawIndirectPayload, CmdDrawPayload, CmdEventPayload, CmdExecuteCommandsPayload,
    CmdFillBufferPayload, CmdFillMemoryPayload, CmdPipelineBarrierPayload, CmdPushConstantsPayload,
    CmdPushDescriptorSetHeader, CmdQueryPayload, CmdResolveImagePayload, CmdSetColorBlendPayload,
    CmdSetColorWriteEnablePayload, CmdSetColorWriteMaskPayload, CmdSetDepthBiasPayload,
    CmdSetDepthBoundsPayload, CmdSetLineStipplePayload, CmdSetRenderingAttachmentLocationsPayload,
    CmdSetSampleLocationsPayload, CmdSetScissorPayload, CmdSetStencilFaceValPayload,
    CmdSetStencilOpPayload, CmdSetVertexInputPayload, CmdSetViewportPayload,
    CmdTransformFeedbackCounterPayload, CmdUpdateBufferHeader, CmdUpdateMemoryHeader,
    CmdWaitEventsPayload, DynVertexAttr, DynVertexBinding, TokenChunk,
};
use vrooom_jit::{
    astc, bc, etc2, ycbcr, CompileError, DescriptorBufferBinding, DescriptorImageBinding,
    DescriptorSamplerBinding, MAX_BINDINGS_PER_SET, MAX_DESCRIPTOR_SETS,
    MAX_DYNAMIC_BUFFERS_PER_SET, MAX_PUSH_CONSTANT_BYTES,
};
use vrooom_rast::{PixelRect, SampleLocations, Viewport};
pub(crate) use vrooom_sched::PoisonExt;
use vrooom_sched::{WaveWidth, MAX_FB_DIM};
use vrooom_spirv::SpirvModuleView;
use vrooom_vk::cmd_opcodes::CmdOpcode;
use vrooom_vk::dispatch;
use vrooom_vk::formats::{format_info, NumericFormat};
use vrooom_vk::handles::HandleKind;
use vrooom_vk::{
    checked_raw_slice, checked_raw_slice_mut, sys, vk_make_api_version, walk_pnext, walk_pnext_mut,
    write_vk_string, DispatchableHeader, GenHandle,
};
use wsi::SwapchainState;

/// Highest Vulkan API version advertised by VROOOM.
pub const VROOOM_API_VERSION: u32 = vk_make_api_version(0, 1, 4, dispatch::VK_HEADER_VERSION);
/// Parse a decimal `u32` from an optional compile-time env string (supports Cargo and Soong).
const fn parse_pkg_version_part(opt: Option<&str>, fallback: u32) -> u32 {
    match opt {
        Some(s) => match u32::from_str_radix(s, 10) {
            Ok(v) => v,
            Err(_) => fallback,
        },
        None => fallback,
    }
}

/// Driver version derived directly from `Cargo.toml` (`CARGO_PKG_VERSION_*`), with Soong fallback.
pub const VROOOM_DRIVER_VERSION_MAJOR: u32 =
    parse_pkg_version_part(option_env!("CARGO_PKG_VERSION_MAJOR"), 0);
pub const VROOOM_DRIVER_VERSION_MINOR: u32 =
    parse_pkg_version_part(option_env!("CARGO_PKG_VERSION_MINOR"), 1);
pub const VROOOM_DRIVER_VERSION_PATCH: u32 =
    parse_pkg_version_part(option_env!("CARGO_PKG_VERSION_PATCH"), 2);
pub const VROOOM_DRIVER_VERSION: u32 = vk_make_api_version(
    0,
    VROOOM_DRIVER_VERSION_MAJOR,
    VROOOM_DRIVER_VERSION_MINOR,
    VROOOM_DRIVER_VERSION_PATCH,
);
/// Pipeline cache UUID tied to driver version and pipeline binary format revision.
pub const VROOOM_PIPELINE_CACHE_UUID: [u8; 16] = [
    b'V',
    b'R',
    b'O',
    b'O',
    b'O',
    b'M',
    b'-',
    b'P',
    b'C',
    b'-',
    VROOOM_DRIVER_VERSION_MAJOR as u8,
    VROOOM_DRIVER_VERSION_MINOR as u8,
    VROOOM_DRIVER_VERSION_PATCH as u8,
    b'B',
    b'1',
    b'2',
];
/// Google PCI-SIG vendor ID (distinct from SwiftShader's 0xC0DE deviceID and Mesa's 0x10005,
/// preventing Chromium from matching ancient Mesa `< 19.3.5` GPU driver bug workarounds against
/// VROOOM's 0.1.0 driverVersion).
pub const VROOOM_VENDOR_ID: u32 = 0x1AE0;
pub const VROOOM_DEVICE_ID: u32 = 0x5652_0001; // "VR"01

static NEGOTIATED_ICD_VERSION: AtomicU32 =
    AtomicU32::new(sys::CURRENT_LOADER_ICD_INTERFACE_VERSION);

const INSTANCE_EXTENSIONS: &[&str] = &[
    // On Android, `libvulkan.so` provides WSI surface extensions directly on top of
    // `VK_ANDROID_native_buffer`, so the ICD must not advertise duplicate WSI extensions.
    #[cfg(not(target_os = "android"))]
    "VK_KHR_surface",
    #[cfg(all(not(target_os = "android"), feature = "wsi"))]
    "VK_KHR_wayland_surface",
    #[cfg(all(not(target_os = "android"), feature = "wsi"))]
    "VK_KHR_xcb_surface",
    #[cfg(all(not(target_os = "android"), feature = "wsi"))]
    "VK_KHR_xlib_surface",
    #[cfg(not(target_os = "android"))]
    "VK_EXT_headless_surface",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_get_surface_capabilities2",
    "VK_KHR_get_physical_device_properties2",
    "VK_KHR_external_memory_capabilities",
    "VK_KHR_external_semaphore_capabilities",
    "VK_KHR_external_fence_capabilities",
    "VK_KHR_device_group_creation",
    "VK_EXT_debug_utils",
    "VK_EXT_debug_report",
    #[cfg(not(target_os = "android"))]
    "VK_EXT_surface_maintenance1",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_surface_maintenance1",
    #[cfg(not(target_os = "android"))]
    "VK_EXT_swapchain_colorspace",
    "VK_GOOGLE_surfaceless_query",
];

const DEVICE_EXTENSIONS: &[&str] = &[
    #[cfg(not(target_os = "android"))]
    "VK_KHR_swapchain",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_incremental_present",
    "VK_KHR_external_memory",
    "VK_KHR_external_memory_fd",
    "VK_EXT_external_memory_dma_buf",
    "VK_EXT_image_drm_format_modifier",
    "VK_KHR_external_semaphore",
    "VK_KHR_external_semaphore_fd",
    "VK_EXT_provoking_vertex",
    "VK_EXT_sample_locations",
    "VK_KHR_image_format_list",
    "VK_KHR_create_renderpass2",
    "VK_KHR_depth_stencil_resolve",
    "VK_KHR_dynamic_rendering",
    "VK_KHR_synchronization2",
    "VK_KHR_driver_properties",
    "VK_KHR_maintenance1",
    "VK_KHR_maintenance2",
    "VK_KHR_maintenance3",
    "VK_KHR_maintenance4",
    "VK_KHR_dedicated_allocation",
    "VK_KHR_get_memory_requirements2",
    "VK_KHR_bind_memory2",
    "VK_KHR_storage_buffer_storage_class",
    "VK_KHR_shader_draw_parameters",
    "VK_KHR_shader_float_controls",
    "VK_KHR_spirv_1_4",
    "VK_KHR_buffer_device_address",
    "VK_KHR_8bit_storage",
    "VK_KHR_16bit_storage",
    "VK_KHR_shader_float16_int8",
    "VK_KHR_shader_atomic_int64",
    "VK_EXT_shader_atomic_float",
    "VK_KHR_shader_subgroup_extended_types",
    "VK_KHR_uniform_buffer_standard_layout",
    "VK_EXT_scalar_block_layout",
    "VK_EXT_host_query_reset",
    "VK_EXT_shader_demote_to_helper_invocation",
    "VK_KHR_shader_terminate_invocation",
    "VK_KHR_format_feature_flags2",
    "VK_KHR_copy_commands2",
    "VK_KHR_draw_indirect_count",
    "VK_KHR_sampler_mirror_clamp_to_edge",
    "VK_KHR_sampler_ycbcr_conversion",
    "VK_EXT_shader_stencil_export",
    "VK_EXT_index_type_uint8",
    "VK_KHR_index_type_uint8",
    "VK_EXT_multi_draw",
    "VK_EXT_primitive_topology_list_restart",
    "VK_EXT_4444_formats",
    "VK_EXT_depth_clip_control",
    "VK_EXT_depth_clip_enable",
    "VK_EXT_custom_border_color",
    "VK_EXT_border_color_swizzle",
    "VK_EXT_extended_dynamic_state",
    "VK_EXT_extended_dynamic_state2",
    "VK_EXT_extended_dynamic_state3",
    "VK_EXT_color_write_enable",
    "VK_EXT_vertex_input_dynamic_state",
    "VK_KHR_calibrated_timestamps",
    "VK_EXT_calibrated_timestamps",
    "VK_KHR_map_memory2",
    "VK_KHR_load_store_op_none",
    "VK_EXT_load_store_op_none",
    "VK_KHR_descriptor_update_template",
    "VK_EXT_separate_stencil_usage",
    "VK_KHR_relaxed_block_layout",
    "VK_KHR_pipeline_executable_properties",
    "VK_KHR_device_group",
    "VK_EXT_queue_family_foreign",
    "VK_EXT_external_memory_acquire_unmodified",
    "VK_EXT_image_2d_view_of_3d",
    "VK_KHR_timeline_semaphore",
    "VK_KHR_imageless_framebuffer",
    "VK_KHR_separate_depth_stencil_layouts",
    "VK_KHR_vulkan_memory_model",
    "VK_EXT_private_data",
    "VK_EXT_pipeline_creation_cache_control",
    "VK_EXT_pipeline_creation_feedback",
    "VK_KHR_global_priority",
    "VK_EXT_global_priority",
    "VK_EXT_global_priority_query",
    "VK_KHR_zero_initialize_workgroup_memory",
    "VK_KHR_push_descriptor",
    "VK_EXT_inline_uniform_block",
    "VK_KHR_vertex_attribute_divisor",
    "VK_EXT_vertex_attribute_divisor",
    "VK_KHR_line_rasterization",
    "VK_EXT_line_rasterization",
    "VK_IMG_relaxed_line_rasterization",
    "VK_KHR_dynamic_rendering_local_read",
    "VK_EXT_dynamic_rendering_unused_attachments",
    "VK_EXT_attachment_feedback_loop_layout",
    "VK_EXT_attachment_feedback_loop_dynamic_state",
    "VK_EXT_sampler_filter_minmax",
    "VK_EXT_host_image_copy",
    "VK_EXT_subgroup_size_control",
    "VK_EXT_image_robustness",
    "VK_EXT_robustness2",
    "VK_KHR_robustness2",
    "VK_EXT_pipeline_robustness",
    // Re-enable alongside VK_EXT_transform_feedback in Stage 3 (spec extension dependency):
    "VK_EXT_primitives_generated_query",
    "VK_EXT_pipeline_protected_access",
    "VK_KHR_maintenance5",
    "VK_KHR_maintenance6",
    "VK_KHR_maintenance7",
    "VK_KHR_maintenance8",
    "VK_KHR_maintenance9",
    "VK_KHR_maintenance10",
    "VK_KHR_maintenance11",
    "VK_KHR_extended_flags",
    "VK_KHR_pipeline_library",
    "VK_EXT_graphics_pipeline_library",
    "VK_KHR_pipeline_binary",
    "VK_EXT_device_memory_report",
    "VK_EXT_memory_budget",
    "VK_EXT_device_address_binding_report",
    "VK_EXT_image_compression_control",
    #[cfg(not(target_os = "android"))]
    "VK_EXT_image_compression_control_swapchain",
    "VK_KHR_external_fence",
    "VK_KHR_external_fence_fd",
    #[cfg(not(target_os = "android"))]
    "VK_EXT_swapchain_maintenance1",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_swapchain_maintenance1",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_swapchain_mutable_format",
    #[cfg(not(target_os = "android"))]
    "VK_EXT_present_mode_fifo_latest_ready",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_present_mode_fifo_latest_ready",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_present_id",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_present_id2",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_present_wait",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_present_wait2",
    #[cfg(not(target_os = "android"))]
    "VK_GOOGLE_display_timing",
    "VK_KHR_shader_integer_dot_product",
    "VK_KHR_shader_expect_assume",
    "VK_KHR_shader_clock",
    "VK_KHR_shader_float_controls2",
    "VK_KHR_shader_subgroup_rotate",
    "VK_KHR_shader_maximal_reconvergence",
    "VK_KHR_shader_subgroup_uniform_control_flow",
    "VK_KHR_shader_quad_control",
    "VK_KHR_compute_shader_derivatives",
    "VK_KHR_workgroup_memory_explicit_layout",
    "VK_KHR_shader_untyped_pointers",
    "VK_KHR_variable_pointers",
    "VK_KHR_multiview",
    "VK_KHR_device_address_commands",
    "VK_EXT_transform_feedback",
    "VK_EXT_shader_viewport_index_layer",
    "VK_EXT_descriptor_indexing",
    "VK_EXT_mutable_descriptor_type",
    #[cfg(not(feature = "hardened"))]
    "VK_EXT_descriptor_buffer",
    "VK_KHR_deferred_host_operations",
    "VK_KHR_acceleration_structure",
    "VK_KHR_ray_query",
    "VK_KHR_ray_tracing_position_fetch",
    #[cfg(target_os = "android")]
    "VK_ANDROID_native_buffer",
    #[cfg(target_os = "android")]
    "VK_ANDROID_external_memory_android_hardware_buffer",
    #[cfg(target_os = "android")]
    "VK_ANDROID_external_format_resolve",
];

const HOST_IMAGE_COPY_LAYOUTS: &[sys::VkImageLayout] = &[
    sys::VK_IMAGE_LAYOUT_GENERAL,
    sys::VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ,
    sys::VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT,
    sys::VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
];

fn is_supported_extension(name: &str) -> bool {
    INSTANCE_EXTENSIONS.contains(&name) || DEVICE_EXTENSIONS.contains(&name)
}

/// Extension filter for `vkGetInstanceProcAddr` / `vk_icdGetPhysicalDeviceProcAddr` when given a
/// live `VkInstance` (Vulkan §4.1): instance-level extension commands require that extension to
/// be enabled on `inst`, while device-level extension commands remain queryable whenever supported
/// by the physical device.
fn is_instance_proc_ext_enabled(inst: &VrooomInstance, name: &str) -> bool {
    if INSTANCE_EXTENSIONS.contains(&name) {
        inst.enabled_extensions.contains(name)
    } else {
        DEVICE_EXTENSIONS.contains(&name)
    }
}

// ============================================================================
// Dispatchable Instance / PhysicalDevice & WSI Surface Union
// ============================================================================

#[repr(C)]
pub struct VrooomPhysicalDevice {
    header: DispatchableHeader,
    instance: *mut VrooomInstance,
    wave_width: WaveWidth,
    device_type: sys::VkPhysicalDeviceType,
}

struct DebugUtilsMessengerEntry {
    id: u64,
    severity: sys::VkDebugUtilsMessageSeverityFlagsEXT,
    msg_type: sys::VkDebugUtilsMessageTypeFlagsEXT,
    callback: sys::PFN_vkDebugUtilsMessengerCallbackEXT,
    user_data: *mut c_void,
}
unsafe impl Send for DebugUtilsMessengerEntry {}

struct DebugReportCallbackEntry {
    id: u64,
    flags: sys::VkDebugReportFlagsEXT,
    callback: sys::PFN_vkDebugReportCallbackEXT,
    user_data: *mut c_void,
}
unsafe impl Send for DebugReportCallbackEntry {}

#[repr(C)]
pub struct VrooomInstance {
    header: DispatchableHeader,
    #[allow(dead_code)]
    api_version: u32,
    physical_device: Box<VrooomPhysicalDevice>,
    debug_messengers: Mutex<Vec<DebugUtilsMessengerEntry>>,
    debug_messenger_count: AtomicU32,
    debug_reports: Mutex<Vec<DebugReportCallbackEntry>>,
    next_debug_id: core::sync::atomic::AtomicU64,
    enabled_extensions: std::collections::HashSet<String>,
}

/// ICD-owned surface union whose first field is `VkIcdSurfaceBase` at offset 0 per `vk_icd.h`.
#[repr(C)]
pub(crate) union VrooomSurface {
    pub(crate) base: sys::VkIcdSurfaceBase,
    pub(crate) headless: sys::VkIcdSurfaceHeadless,
    pub(crate) wayland: sys::VkIcdSurfaceWayland,
    pub(crate) xcb: sys::VkIcdSurfaceXcb,
    pub(crate) xlib: wsi::VkIcdSurfaceXlib,
    pub(crate) android: android::VkIcdSurfaceAndroid,
}

#[cfg(all(not(target_os = "android"), feature = "wsi"))]
unsafe extern "system" fn trampoline_vk_create_xlib_surface_khr(
    _instance: sys::VkInstance,
    p_create_info: *const wsi::VkXlibSurfaceCreateInfoKHR,
    _p_allocator: *const sys::VkAllocationCallbacks,
    p_surface: *mut sys::VkSurfaceKHR,
) -> sys::VkResult {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if p_create_info.is_null() || p_surface.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let info = &*p_create_info;
        if info.dpy.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let surf = Box::new(VrooomSurface {
            xlib: wsi::VkIcdSurfaceXlib {
                base: sys::VkIcdSurfaceBase {
                    platform: sys::VK_ICD_WSI_PLATFORM_XLIB,
                },
                dpy: info.dpy,
                window: info.window,
            },
        });
        *p_surface = Box::into_raw(surf) as sys::VkSurfaceKHR;
        sys::VK_SUCCESS
    }))
    .unwrap_or_else(|_| {
        eprintln!("[vrooom] PANIC caught at FFI boundary in vkCreateXlibSurfaceKHR");
        sys::VK_ERROR_UNKNOWN
    })
}

#[cfg(all(not(target_os = "android"), feature = "wsi"))]
unsafe extern "system" fn trampoline_vk_get_physical_device_xlib_presentation_support_khr(
    _physical_device: sys::VkPhysicalDevice,
    queue_family_index: u32,
    dpy: *mut c_void,
    _visual_id: libc::c_ulong,
) -> sys::VkBool32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if queue_family_index == 0 && !wsi::xlib_display_to_xcb(dpy).is_null() {
            sys::VK_TRUE
        } else {
            sys::VK_FALSE
        }
    }))
    .unwrap_or_else(|_| {
        eprintln!(
            "[vrooom] PANIC caught at FFI boundary in vkGetPhysicalDeviceXlibPresentationSupportKHR"
        );
        sys::VK_FALSE
    })
}

// ============================================================================
// Mandatory Vulkan Loader <-> ICD v7 Exports
// ============================================================================

#[no_mangle]
pub unsafe extern "system" fn vk_icdNegotiateLoaderICDInterfaceVersion(
    p_supported_version: *mut u32,
) -> sys::VkResult {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if p_supported_version.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let requested = *p_supported_version;
        if requested == 0 {
            return sys::VK_ERROR_INCOMPATIBLE_DRIVER;
        }
        let negotiated = requested.min(sys::CURRENT_LOADER_ICD_INTERFACE_VERSION);
        *p_supported_version = negotiated;
        NEGOTIATED_ICD_VERSION.store(negotiated, Ordering::Release);
        sys::VK_SUCCESS
    }))
    .unwrap_or(sys::VK_ERROR_INITIALIZATION_FAILED)
}

#[no_mangle]
pub unsafe extern "system" fn vk_icdGetPhysicalDeviceProcAddr(
    instance: sys::VkInstance,
    p_name: *const c_char,
) -> sys::PFN_vkVoidFunction {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if p_name.is_null() {
            return None;
        }
        let Ok(name) = CStr::from_ptr(p_name).to_str() else {
            return None;
        };
        let has_ext = |ext: &str| {
            if instance.is_null() {
                is_supported_extension(ext)
            } else {
                is_instance_proc_ext_enabled(&*(instance as *const VrooomInstance), ext)
            }
        };
        #[cfg(all(not(target_os = "android"), feature = "wsi"))]
        if name == "vkGetPhysicalDeviceXlibPresentationSupportKHR"
            && has_ext(wsi::VK_KHR_XLIB_SURFACE_EXTENSION_NAME)
        {
            return core::mem::transmute::<*const c_void, sys::PFN_vkVoidFunction>(
                trampoline_vk_get_physical_device_xlib_presentation_support_khr as *const c_void,
            );
        }
        dispatch::lookup_physical_device_proc::<VrooomDriver>(name, VROOOM_API_VERSION, has_ext)
    }))
    .unwrap_or(None)
}

#[no_mangle]
pub unsafe extern "system" fn vk_icdGetInstanceProcAddr(
    instance: sys::VkInstance,
    p_name: *const c_char,
) -> sys::PFN_vkVoidFunction {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if p_name.is_null() {
            return None;
        }
        let Ok(name) = CStr::from_ptr(p_name).to_str() else {
            return None;
        };

        match name {
            "vk_icdNegotiateLoaderICDInterfaceVersion" => {
                return core::mem::transmute::<*const c_void, sys::PFN_vkVoidFunction>(
                    vk_icdNegotiateLoaderICDInterfaceVersion as *const c_void,
                );
            }
            "vk_icdGetPhysicalDeviceProcAddr" => {
                return core::mem::transmute::<*const c_void, sys::PFN_vkVoidFunction>(
                    vk_icdGetPhysicalDeviceProcAddr as *const c_void,
                );
            }
            "vkGetInstanceProcAddr" => {
                return core::mem::transmute::<*const c_void, sys::PFN_vkVoidFunction>(
                    vk_icdGetInstanceProcAddr as *const c_void,
                );
            }
            _ => {}
        }

        if instance.is_null() {
            dispatch::lookup_global_proc::<VrooomDriver>(
                name,
                VROOOM_API_VERSION,
                is_supported_extension,
            )
        } else {
            let inst = &*(instance as *const VrooomInstance);
            let has_ext = |ext: &str| is_instance_proc_ext_enabled(inst, ext);
            #[cfg(target_os = "android")]
            if let Some(f) = android::lookup_android_instance_proc(name)
                .or_else(|| android::lookup_android_device_proc(name, has_ext))
            {
                return Some(f);
            }
            #[cfg(all(not(target_os = "android"), feature = "wsi"))]
            if has_ext(wsi::VK_KHR_XLIB_SURFACE_EXTENSION_NAME) {
                match name {
                    "vkCreateXlibSurfaceKHR" => {
                        return core::mem::transmute::<*const c_void, sys::PFN_vkVoidFunction>(
                            trampoline_vk_create_xlib_surface_khr as *const c_void,
                        );
                    }
                    "vkGetPhysicalDeviceXlibPresentationSupportKHR" => {
                        return core::mem::transmute::<*const c_void, sys::PFN_vkVoidFunction>(
                            trampoline_vk_get_physical_device_xlib_presentation_support_khr
                                as *const c_void,
                        );
                    }
                    _ => {}
                }
            }
            dispatch::lookup_instance_proc::<VrooomDriver>(name, VROOOM_API_VERSION, has_ext)
        }
    }))
    .unwrap_or(None)
}

/// Extract `VkSpecializationInfo` map entries into a `SpecId -> raw_u64_bits` map.
unsafe fn extract_spec_overrides(
    p_spec_info: *const sys::VkSpecializationInfo,
) -> HashMap<u32, u64> {
    let mut map = HashMap::new();
    if p_spec_info.is_null() {
        return map;
    }
    let si = &*p_spec_info;
    if si.pMapEntries.is_null()
        || si.pData.is_null()
        || si.mapEntryCount == 0
        || si.dataSize == 0
        || si.dataSize > 64 * 1024 * 1024
        || si.mapEntryCount > 65536
    {
        return map;
    }
    let data = core::slice::from_raw_parts(si.pData as *const u8, si.dataSize);
    for i in 0..si.mapEntryCount as usize {
        let e = &*si.pMapEntries.add(i);
        let off = e.offset as usize;
        let sz = e.size;
        if off.saturating_add(sz) > data.len() || sz == 0 {
            continue;
        }
        let mut buf = [0u8; 8];
        let copy_n = sz.min(8);
        buf[..copy_n].copy_from_slice(&data[off..off + copy_n]);
        map.insert(e.constantID, u64::from_le_bytes(buf));
    }
    map
}

// ============================================================================
// VrooomDriver Trait Forwarding (implementations live in `entry/*.rs`)
// ============================================================================

pub struct VrooomDriver;

vrooom_vk::delegate_vulkan_driver!(VrooomDriver {
    enumerate_instance_version,
    enumerate_instance_extension_properties,
    enumerate_instance_layer_properties,
    create_instance,
    destroy_instance,
    get_instance_proc_addr,
    enumerate_physical_devices,
    enumerate_physical_device_groups,
    enumerate_device_extension_properties,
    enumerate_device_layer_properties,
    get_physical_device_tool_properties,
    get_physical_device_properties,
    get_physical_device_properties2,
    get_physical_device_features,
    get_physical_device_features2,
    get_physical_device_queue_family_properties,
    get_physical_device_queue_family_properties2,
    get_physical_device_memory_properties,
    get_physical_device_memory_properties2,
    get_physical_device_format_properties,
    get_physical_device_format_properties2,
    get_physical_device_image_format_properties,
    get_physical_device_multisample_properties_ext,
    get_physical_device_image_format_properties2,
    get_physical_device_external_buffer_properties,
    get_physical_device_external_semaphore_properties,
    get_physical_device_external_fence_properties,
    get_physical_device_sparse_image_format_properties,
    get_physical_device_sparse_image_format_properties2,
    get_device_proc_addr,
    create_device,
    destroy_device,
    get_device_queue,
    get_device_queue2,
    queue_wait_idle,
    device_wait_idle,
    allocate_memory,
    get_memory_fd_khr,
    get_memory_fd_properties_khr,
    get_image_drm_format_modifier_properties_ext,
    free_memory,
    map_memory,
    unmap_memory,
    map_memory2,
    unmap_memory2,
    get_device_group_peer_memory_features,
    cmd_set_device_mask,
    get_physical_device_calibrateable_time_domains_khr,
    get_calibrated_timestamps_khr,
    flush_mapped_memory_ranges,
    invalidate_mapped_memory_ranges,
    get_device_memory_commitment,
    create_buffer,
    destroy_buffer,
    get_buffer_memory_requirements,
    get_buffer_memory_requirements2,
    get_device_buffer_memory_requirements,
    bind_buffer_memory,
    bind_buffer_memory2,
    create_image,
    destroy_image,
    get_image_memory_requirements,
    get_image_memory_requirements2,
    get_image_sparse_memory_requirements,
    get_image_sparse_memory_requirements2,
    get_device_image_memory_requirements,
    get_device_image_sparse_memory_requirements,
    get_image_subresource_layout,
    get_image_subresource_layout2,
    get_device_image_subresource_layout,
    get_rendering_area_granularity,
    copy_memory_to_image,
    copy_image_to_memory,
    copy_image_to_image,
    transition_image_layout,
    bind_image_memory,
    bind_image_memory2,
    create_image_view,
    destroy_image_view,
    create_buffer_view,
    destroy_buffer_view,
    get_buffer_device_address,
    create_render_pass,
    create_render_pass2,
    get_render_area_granularity,
    destroy_render_pass,
    create_framebuffer,
    destroy_framebuffer,
    create_shader_module,
    destroy_shader_module,
    create_sampler,
    destroy_sampler,
    create_descriptor_set_layout,
    get_descriptor_set_layout_support,
    get_descriptor_set_layout_size_ext,
    get_descriptor_set_layout_binding_offset_ext,
    get_descriptor_ext,
    get_buffer_opaque_capture_descriptor_data_ext,
    get_image_opaque_capture_descriptor_data_ext,
    get_image_view_opaque_capture_descriptor_data_ext,
    get_sampler_opaque_capture_descriptor_data_ext,
    get_acceleration_structure_opaque_capture_descriptor_data_ext,
    destroy_descriptor_set_layout,
    create_pipeline_layout,
    destroy_pipeline_layout,
    create_descriptor_pool,
    destroy_descriptor_pool,
    reset_descriptor_pool,
    allocate_descriptor_sets,
    free_descriptor_sets,
    update_descriptor_sets,
    create_descriptor_update_template,
    destroy_descriptor_update_template,
    update_descriptor_set_with_template,
    create_pipeline_cache,
    destroy_pipeline_cache,
    get_pipeline_cache_data,
    merge_pipeline_caches,
    create_compute_pipelines,
    create_graphics_pipelines,
    get_pipeline_key_khr,
    create_pipeline_binaries_khr,
    destroy_pipeline_binary_khr,
    get_pipeline_binary_data_khr,
    release_captured_pipeline_data_khr,
    destroy_pipeline,
    get_pipeline_executable_properties_khr,
    get_pipeline_executable_statistics_khr,
    get_pipeline_executable_internal_representations_khr,
    create_command_pool,
    destroy_command_pool,
    reset_command_pool,
    trim_command_pool,
    allocate_command_buffers,
    free_command_buffers,
    reset_command_buffer,
    begin_command_buffer,
    end_command_buffer,
    cmd_bind_pipeline,
    cmd_bind_descriptor_sets,
    cmd_push_constants,
    cmd_bind_descriptor_sets2,
    cmd_bind_descriptor_buffers_ext,
    cmd_set_descriptor_buffer_offsets_ext,
    cmd_set_descriptor_buffer_offsets2_ext,
    cmd_bind_descriptor_buffer_embedded_samplers_ext,
    cmd_bind_descriptor_buffer_embedded_samplers2_ext,
    cmd_push_constants2,
    cmd_push_descriptor_set,
    cmd_push_descriptor_set2,
    cmd_push_descriptor_set_with_template,
    cmd_push_descriptor_set_with_template2,
    cmd_pipeline_barrier,
    cmd_pipeline_barrier2,
    cmd_copy_buffer,
    cmd_copy_buffer2,
    cmd_fill_buffer,
    cmd_draw,
    cmd_draw_indexed,
    cmd_draw_multi_ext,
    cmd_draw_multi_indexed_ext,
    cmd_begin_render_pass,
    cmd_begin_render_pass2,
    cmd_next_subpass,
    cmd_next_subpass2,
    cmd_end_render_pass,
    cmd_end_render_pass2,
    cmd_begin_rendering,
    cmd_end_rendering,
    cmd_end_rendering2_khr,
    cmd_set_viewport,
    cmd_set_scissor,
    cmd_set_cull_mode,
    cmd_set_front_face,
    cmd_set_blend_constants,
    cmd_set_line_width,
    cmd_set_line_stipple,
    cmd_set_line_stipple_enable_ext,
    cmd_set_rendering_attachment_locations,
    cmd_set_rendering_input_attachment_indices,
    cmd_set_depth_bias,
    cmd_set_stencil_compare_mask,
    cmd_set_stencil_write_mask,
    cmd_set_stencil_reference,
    cmd_set_primitive_topology,
    cmd_set_viewport_with_count,
    cmd_set_scissor_with_count,
    cmd_set_depth_test_enable,
    cmd_set_depth_write_enable,
    cmd_set_depth_compare_op,
    cmd_set_stencil_test_enable,
    cmd_set_stencil_op,
    cmd_set_rasterizer_discard_enable,
    cmd_set_depth_clamp_enable_ext,
    cmd_set_depth_clip_enable_ext,
    cmd_set_rasterization_samples_ext,
    cmd_set_rasterization_stream_ext,
    cmd_set_sample_locations_enable_ext,
    cmd_set_provoking_vertex_mode_ext,
    cmd_set_line_rasterization_mode_ext,
    cmd_set_depth_clip_negative_one_to_one_ext,
    cmd_set_attachment_feedback_loop_enable_ext,
    cmd_set_polygon_mode_ext,
    cmd_set_color_write_mask_ext,
    cmd_set_sample_mask_ext,
    cmd_set_alpha_to_coverage_enable_ext,
    cmd_set_alpha_to_one_enable_ext,
    cmd_set_color_write_enable_ext,
    cmd_set_color_blend_enable_ext,
    cmd_set_color_blend_equation_ext,
    cmd_set_depth_bias_enable,
    cmd_set_primitive_restart_enable,
    cmd_set_depth_bounds,
    cmd_set_depth_bounds_test_enable,
    cmd_set_logic_op_ext,
    cmd_set_logic_op_enable_ext,
    cmd_set_patch_control_points_ext,
    cmd_set_vertex_input_ext,
    cmd_bind_vertex_buffers2,
    cmd_bind_vertex_buffers,
    cmd_bind_index_buffer,
    cmd_bind_index_buffer2,
    cmd_copy_image_to_buffer,
    cmd_copy_image_to_buffer2,
    cmd_copy_buffer_to_image,
    cmd_copy_buffer_to_image2,
    cmd_copy_image,
    cmd_copy_image2,
    cmd_blit_image,
    cmd_blit_image2,
    cmd_resolve_image,
    cmd_resolve_image2,
    cmd_set_sample_locations_ext,
    cmd_update_buffer,
    cmd_clear_color_image,
    cmd_clear_depth_stencil_image,
    cmd_clear_attachments,
    cmd_dispatch,
    cmd_dispatch_base,
    cmd_dispatch_indirect,
    cmd_draw_indirect,
    cmd_draw_indexed_indirect,
    cmd_draw_indirect_count,
    cmd_draw_indexed_indirect_count,
    cmd_execute_commands,
    create_query_pool,
    destroy_query_pool,
    reset_query_pool,
    get_query_pool_results,
    cmd_reset_query_pool,
    cmd_begin_query,
    cmd_end_query,
    cmd_begin_query_indexed_ext,
    cmd_end_query_indexed_ext,
    cmd_write_timestamp,
    cmd_write_timestamp2,
    cmd_copy_query_pool_results,
    cmd_bind_index_buffer3_khr,
    cmd_bind_vertex_buffers3_khr,
    cmd_draw_indirect2_khr,
    cmd_draw_indexed_indirect2_khr,
    cmd_draw_indirect_count2_khr,
    cmd_draw_indexed_indirect_count2_khr,
    cmd_dispatch_indirect2_khr,
    cmd_copy_memory_khr,
    cmd_copy_memory_to_image_khr,
    cmd_copy_image_to_memory_khr,
    cmd_update_memory_khr,
    cmd_fill_memory_khr,
    cmd_copy_query_pool_results_to_memory_khr,
    cmd_bind_transform_feedback_buffers_ext,
    cmd_bind_transform_feedback_buffers2_ext,
    cmd_begin_transform_feedback_ext,
    cmd_begin_transform_feedback2_ext,
    cmd_end_transform_feedback_ext,
    cmd_end_transform_feedback2_ext,
    cmd_draw_indirect_byte_count_ext,
    cmd_draw_indirect_byte_count2_ext,
    create_event,
    destroy_event,
    get_event_status,
    set_event,
    reset_event,
    cmd_set_event,
    cmd_set_event2,
    cmd_reset_event,
    cmd_reset_event2,
    cmd_wait_events,
    cmd_wait_events2,
    create_semaphore,
    get_semaphore_counter_value,
    signal_semaphore,
    wait_semaphores,
    get_semaphore_fd_khr,
    import_semaphore_fd_khr,
    create_sampler_ycbcr_conversion,
    destroy_sampler_ycbcr_conversion,
    destroy_semaphore,
    create_fence,
    get_fence_fd_khr,
    import_fence_fd_khr,
    destroy_fence,
    get_fence_status,
    reset_fences,
    wait_for_fences,
    queue_submit,
    queue_submit2,
    create_private_data_slot,
    destroy_private_data_slot,
    set_private_data,
    get_private_data,
    create_debug_utils_messenger_ext,
    destroy_debug_utils_messenger_ext,
    submit_debug_utils_message_ext,
    set_debug_utils_object_name_ext,
    set_debug_utils_object_tag_ext,
    queue_begin_debug_utils_label_ext,
    queue_end_debug_utils_label_ext,
    queue_insert_debug_utils_label_ext,
    cmd_begin_debug_utils_label_ext,
    cmd_end_debug_utils_label_ext,
    cmd_insert_debug_utils_label_ext,
    create_debug_report_callback_ext,
    destroy_debug_report_callback_ext,
    debug_report_message_ext,
    create_headless_surface_ext,
    create_wayland_surface_khr,
    create_xcb_surface_khr,
    get_physical_device_xcb_presentation_support_khr,
    destroy_surface_khr,
    get_physical_device_wayland_presentation_support_khr,
    get_physical_device_surface_support_khr,
    get_physical_device_surface_capabilities_khr,
    get_physical_device_surface_capabilities2_khr,
    get_physical_device_surface_formats_khr,
    get_physical_device_surface_formats2_khr,
    get_physical_device_surface_present_modes_khr,
    get_device_group_present_capabilities_khr,
    get_device_group_surface_present_modes_khr,
    get_physical_device_present_rectangles_khr,
    create_swapchain_khr,
    get_swapchain_status_khr,
    destroy_swapchain_khr,
    get_swapchain_images_khr,
    acquire_next_image_khr,
    acquire_next_image2_khr,
    queue_present_khr,
    release_swapchain_images_khr,
    wait_for_present_khr,
    wait_for_present2_khr,
    get_refresh_cycle_duration_google,
    get_past_presentation_timing_google,
    create_deferred_operation_khr,
    destroy_deferred_operation_khr,
    get_deferred_operation_max_concurrency_khr,
    get_deferred_operation_result_khr,
    deferred_operation_join_khr,
    create_acceleration_structure_khr,
    create_acceleration_structure2_khr,
    destroy_acceleration_structure_khr,
    get_acceleration_structure_build_sizes_khr,
    get_acceleration_structure_device_address_khr,
    get_device_acceleration_structure_compatibility_khr,
    cmd_build_acceleration_structures_khr,
    cmd_build_acceleration_structures_indirect_khr,
    cmd_copy_acceleration_structure_khr,
    cmd_copy_acceleration_structure_to_memory_khr,
    cmd_copy_memory_to_acceleration_structure_khr,
    cmd_write_acceleration_structures_properties_khr,
    build_acceleration_structures_khr,
    copy_acceleration_structure_khr,
    copy_acceleration_structure_to_memory_khr,
    copy_memory_to_acceleration_structure_khr,
    write_acceleration_structures_properties_khr,
});

#[cfg(test)]
mod feature_coherence_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn robustness2_pipeline_defaults() {
        let mut pd = VrooomPhysicalDevice {
            header: DispatchableHeader::new(),
            instance: core::ptr::null_mut(),
            wave_width: WaveWidth::from_env(),
            device_type: sys::VK_PHYSICAL_DEVICE_TYPE_CPU,
        };
        let mut props: sys::VkPhysicalDeviceProperties2 = unsafe { core::mem::zeroed() };
        let mut pipeline: sys::VkPhysicalDevicePipelineRobustnessProperties =
            unsafe { core::mem::zeroed() };
        let mut core14: sys::VkPhysicalDeviceVulkan14Properties = unsafe { core::mem::zeroed() };
        props.sType = sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        pipeline.sType = sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_PROPERTIES;
        core14.sType = sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_PROPERTIES;
        props.pNext = core::ptr::from_mut(&mut pipeline).cast();
        pipeline.pNext = core::ptr::from_mut(&mut core14).cast();
        unsafe {
            VrooomDriver::get_physical_device_properties2(
                core::ptr::from_mut(&mut pd).cast(),
                &mut props,
            );
        }
        for value in [
            pipeline.defaultRobustnessStorageBuffers,
            pipeline.defaultRobustnessUniformBuffers,
            pipeline.defaultRobustnessVertexInputs,
            core14.defaultRobustnessStorageBuffers,
            core14.defaultRobustnessUniformBuffers,
            core14.defaultRobustnessVertexInputs,
        ] {
            assert_eq!(
                value,
                sys::VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2
            );
        }
        for value in [
            pipeline.defaultRobustnessImages,
            core14.defaultRobustnessImages,
        ] {
            assert_eq!(
                value,
                sys::VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2
            );
        }
    }

    #[test]
    fn robustness2_extensions_features_and_properties() {
        assert!(DEVICE_EXTENSIONS.contains(&"VK_EXT_robustness2"));
        assert!(DEVICE_EXTENSIONS.contains(&"VK_KHR_robustness2"));
        let mut feat: sys::VkPhysicalDeviceRobustness2FeaturesKHR = unsafe { core::mem::zeroed() };
        feat.sType = sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_KHR;
        let end = unsafe {
            fill_feature_struct_node(&mut feat as *mut _ as *mut sys::VkBaseOutStructure)
        };
        assert!(end.is_some());
        assert_eq!(feat.robustBufferAccess2, sys::VK_TRUE);
        assert_eq!(feat.robustImageAccess2, sys::VK_TRUE);
        assert_eq!(feat.nullDescriptor, sys::VK_TRUE);
    }

    #[test]
    fn atomic_float32_feature_mask_and_device_creation() {
        assert!(DEVICE_EXTENSIONS.contains(&"VK_EXT_shader_atomic_float"));
        assert!(!DEVICE_EXTENSIONS.contains(&"VK_EXT_shader_atomic_float2"));
        let mut f = sys::VkPhysicalDeviceShaderAtomicFloatFeaturesEXT {
            sType: sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT,
            sparseImageFloat32AtomicAdd: sys::VK_TRUE,
            ..Default::default()
        };
        let end = unsafe { fill_feature_struct_node(core::ptr::from_mut(&mut f).cast()) };
        assert_eq!(
            end,
            Some(
                core::mem::offset_of!(
                    sys::VkPhysicalDeviceShaderAtomicFloatFeaturesEXT,
                    sparseImageFloat32AtomicAdd
                ) + 4
            )
        );
        assert_eq!(
            [
                f.shaderBufferFloat32Atomics,
                f.shaderBufferFloat32AtomicAdd,
                f.shaderSharedFloat32Atomics,
                f.shaderSharedFloat32AtomicAdd
            ],
            [sys::VK_TRUE; 4]
        );
        assert_eq!(
            [
                f.shaderBufferFloat64Atomics,
                f.shaderBufferFloat64AtomicAdd,
                f.shaderSharedFloat64Atomics,
                f.shaderSharedFloat64AtomicAdd,
                f.shaderImageFloat32Atomics,
                f.shaderImageFloat32AtomicAdd,
                f.sparseImageFloat32Atomics,
                f.sparseImageFloat32AtomicAdd
            ],
            [sys::VK_FALSE; 8]
        );
        let supported = |features: &sys::VkPhysicalDeviceShaderAtomicFloatFeaturesEXT| unsafe {
            validate_device_create_features(&sys::VkDeviceCreateInfo {
                pNext: core::ptr::from_ref(features).cast(),
                ..Default::default()
            })
        };
        assert!(supported(&f));
        f.sparseImageFloat32AtomicAdd = sys::VK_TRUE;
        assert!(!supported(&f));
    }

    #[test]
    fn untyped_pointers_extension_and_feature() {
        assert!(DEVICE_EXTENSIONS.contains(&"VK_KHR_shader_untyped_pointers"));
        let mut feat = sys::VkPhysicalDeviceShaderUntypedPointersFeaturesKHR {
            sType: sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_UNTYPED_POINTERS_FEATURES_KHR,
            ..Default::default()
        };
        let node = core::ptr::from_mut(&mut feat).cast();
        assert!(unsafe { fill_feature_struct_node(node) }.is_some());
        assert_eq!(feat.shaderUntypedPointers, sys::VK_TRUE);
    }

    #[test]
    fn rgba4_opaque_black_swizzle_advertise_matches_border_wiring() {
        // Cross-struct coherence: the extensions are enumerated, their feature
        // structs report TRUE, and the maintenance10 property must agree with
        // the border replacement wiring (RGBA order, then view swizzle), which
        // never swaps the first channel with alpha for 4444 formats.
        for ext in [
            "VK_EXT_4444_formats",
            "VK_EXT_custom_border_color",
            "VK_EXT_border_color_swizzle",
            "VK_KHR_maintenance10",
        ] {
            assert!(DEVICE_EXTENSIONS.contains(&ext), "{ext} must be enumerated");
        }
        let mut f4444 = sys::VkPhysicalDevice4444FormatsFeaturesEXT {
            sType: sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_4444_FORMATS_FEATURES_EXT,
            ..Default::default()
        };
        assert!(
            unsafe { fill_feature_struct_node(core::ptr::from_mut(&mut f4444).cast()) }.is_some()
        );
        assert_eq!(f4444.formatA4R4G4B4, sys::VK_TRUE);
        assert_eq!(f4444.formatA4B4G4R4, sys::VK_TRUE);

        let mut custom = sys::VkPhysicalDeviceCustomBorderColorFeaturesEXT {
            sType: sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT,
            ..Default::default()
        };
        assert!(
            unsafe { fill_feature_struct_node(core::ptr::from_mut(&mut custom).cast()) }.is_some()
        );
        assert_eq!(custom.customBorderColors, sys::VK_TRUE);
        assert_eq!(custom.customBorderColorWithoutFormat, sys::VK_TRUE);

        let mut swizzle = sys::VkPhysicalDeviceBorderColorSwizzleFeaturesEXT {
            sType: sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BORDER_COLOR_SWIZZLE_FEATURES_EXT,
            ..Default::default()
        };
        assert!(
            unsafe { fill_feature_struct_node(core::ptr::from_mut(&mut swizzle).cast()) }.is_some()
        );
        assert_eq!(swizzle.borderColorSwizzle, sys::VK_TRUE);
        assert_eq!(swizzle.borderColorSwizzleFromImage, sys::VK_TRUE);

        let mut pd = VrooomPhysicalDevice {
            header: DispatchableHeader::new(),
            instance: core::ptr::null_mut(),
            wave_width: WaveWidth::from_env(),
            device_type: sys::VK_PHYSICAL_DEVICE_TYPE_CPU,
        };
        let mut props: sys::VkPhysicalDeviceProperties2 = unsafe { core::mem::zeroed() };
        let mut m10: sys::VkPhysicalDeviceMaintenance10PropertiesKHR =
            unsafe { core::mem::zeroed() };
        props.sType = sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        m10.sType = sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_10_PROPERTIES_KHR;
        props.pNext = core::ptr::from_mut(&mut m10).cast();
        unsafe {
            VrooomDriver::get_physical_device_properties2(
                core::ptr::from_mut(&mut pd).cast(),
                &mut props,
            );
        }
        assert_eq!(m10.rgba4OpaqueBlackSwizzled, sys::VK_TRUE);
    }

    #[test]
    fn shader_output_layer_feature_is_advertised() {
        let mut feat: sys::VkPhysicalDeviceVulkan12Features = unsafe { core::mem::zeroed() };
        feat.sType = sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        let end = unsafe {
            fill_feature_struct_node(&mut feat as *mut _ as *mut sys::VkBaseOutStructure)
        };
        assert!(end.is_some());
        assert_eq!(feat.shaderOutputViewportIndex, sys::VK_TRUE);
        assert_eq!(feat.shaderOutputLayer, sys::VK_TRUE);
    }

    #[test]
    fn dynamic_logic_op_enable_feature_is_advertised() {
        assert!(DEVICE_EXTENSIONS.contains(&"VK_EXT_extended_dynamic_state3"));
        let mut feat = sys::VkPhysicalDeviceExtendedDynamicState3FeaturesEXT {
            sType: sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT,
            ..Default::default()
        };
        let node = core::ptr::from_mut(&mut feat).cast();
        assert!(unsafe { fill_feature_struct_node(node) }.is_some());
        assert_eq!(feat.extendedDynamicState3LogicOpEnable, sys::VK_TRUE);
    }

    #[test]
    fn shader_clock_extension_and_both_features_are_advertised() {
        assert!(DEVICE_EXTENSIONS.contains(&"VK_KHR_shader_clock"));
        let mut feat = sys::VkPhysicalDeviceShaderClockFeaturesKHR {
            sType: sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR,
            ..Default::default()
        };
        let node = core::ptr::from_mut(&mut feat).cast();
        assert!(unsafe { fill_feature_struct_node(node) }.is_some());
        assert_eq!(feat.shaderSubgroupClock, sys::VK_TRUE);
        assert_eq!(feat.shaderDeviceClock, sys::VK_TRUE);

        // Device creation accepts the struct with both bits off or both bits on.
        for enabled in [sys::VK_FALSE, sys::VK_TRUE] {
            feat.shaderSubgroupClock = enabled;
            feat.shaderDeviceClock = enabled;
            let ci = sys::VkDeviceCreateInfo {
                sType: sys::VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                pNext: core::ptr::from_ref(&feat).cast(),
                ..unsafe { core::mem::zeroed() }
            };
            assert!(unsafe { validate_device_create_features(&ci) });
        }
    }

    #[test]
    fn explicit_layout_sets_luma_stride_of_multiplane_image() {
        let mut info: sys::VkImageCreateInfo = unsafe { core::mem::zeroed() };
        info.imageType = sys::VK_IMAGE_TYPE_2D;
        info.format = sys::VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
        info.extent = sys::VkExtent3D {
            width: 64,
            height: 32,
            depth: 1,
        };
        info.mipLevels = 1;
        info.arrayLayers = 1;
        info.samples = sys::VK_SAMPLE_COUNT_1_BIT;
        let mut img = ImageState::new(&info);

        let plane = |offset, row_pitch| sys::VkSubresourceLayout {
            offset,
            size: 0,
            rowPitch: row_pitch,
            arrayPitch: 0,
            depthPitch: 0,
        };
        apply_drm_modifier_explicit_layout(&mut img, &[plane(4096, 256), plane(12288, 256)])
            .expect("valid 2-plane explicit layout");

        assert_eq!(img.plane_offsets[..2], [4096, 12288]);
        assert_eq!(img.plane_strides[..2], [256, 256]);
        assert_eq!(img.mip_strides[0], 256);
        assert_eq!(img.mip_offsets[0], 0);
        assert_eq!(img.layer_stride, 256 * 32);
        assert_eq!(img.alloc_size, 12288 + 256 * 16);
    }

    #[test]
    fn image_view_format_layout_rejects_mismatched_astc_and_packed422_views() {
        let mut dev_inst: sys::VkInstance = core::ptr::null_mut();
        let mut inst_ci: sys::VkInstanceCreateInfo = unsafe { core::mem::zeroed() };
        inst_ci.sType = sys::VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        assert_eq!(
            unsafe { VrooomDriver::create_instance(&inst_ci, core::ptr::null(), &mut dev_inst) },
            sys::VK_SUCCESS
        );
        let mut pdev_cnt = 1u32;
        let mut pdev: sys::VkPhysicalDevice = core::ptr::null_mut();
        assert_eq!(
            unsafe { VrooomDriver::enumerate_physical_devices(dev_inst, &mut pdev_cnt, &mut pdev) },
            sys::VK_SUCCESS
        );
        let q_prio = 1.0f32;
        let mut qci: sys::VkDeviceQueueCreateInfo = unsafe { core::mem::zeroed() };
        qci.sType = sys::VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueCount = 1;
        qci.pQueuePriorities = &q_prio;
        let mut dci: sys::VkDeviceCreateInfo = unsafe { core::mem::zeroed() };
        dci.sType = sys::VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        let mut dev: sys::VkDevice = core::ptr::null_mut();
        assert_eq!(
            unsafe { VrooomDriver::create_device(pdev, &dci, core::ptr::null(), &mut dev) },
            sys::VK_SUCCESS
        );

        let try_view = |img_fmt: sys::VkFormat, view_fmt: sys::VkFormat| -> sys::VkResult {
            let mut ici: sys::VkImageCreateInfo = unsafe { core::mem::zeroed() };
            ici.sType = sys::VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ici.flags = sys::VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT
                | sys::VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT;
            ici.imageType = sys::VK_IMAGE_TYPE_2D;
            ici.format = img_fmt;
            ici.extent = sys::VkExtent3D {
                width: 24,
                height: 24,
                depth: 1,
            };
            ici.mipLevels = 1;
            ici.arrayLayers = 1;
            ici.samples = sys::VK_SAMPLE_COUNT_1_BIT;
            ici.usage = sys::VK_IMAGE_USAGE_SAMPLED_BIT;
            let mut img: sys::VkImage = core::ptr::null_mut();
            assert_eq!(
                unsafe { VrooomDriver::create_image(dev, &ici, core::ptr::null(), &mut img) },
                sys::VK_SUCCESS
            );
            let mut vci: sys::VkImageViewCreateInfo = unsafe { core::mem::zeroed() };
            vci.sType = sys::VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vci.image = img;
            vci.viewType = sys::VK_IMAGE_VIEW_TYPE_2D;
            vci.format = view_fmt;
            vci.subresourceRange = sys::VkImageSubresourceRange {
                aspectMask: sys::VK_IMAGE_ASPECT_COLOR_BIT,
                baseMipLevel: 0,
                levelCount: 1,
                baseArrayLayer: 0,
                layerCount: 1,
            };
            let mut view: sys::VkImageView = core::ptr::null_mut();
            let res =
                unsafe { VrooomDriver::create_image_view(dev, &vci, core::ptr::null(), &mut view) };
            if res == sys::VK_SUCCESS {
                unsafe { VrooomDriver::destroy_image_view(dev, view, core::ptr::null()) };
            }
            unsafe { VrooomDriver::destroy_image(dev, img, core::ptr::null()) };
            res
        };

        // Must reject cross-block-size ASTC, cross-codec compressed, and packed-422 -> linear!
        assert_ne!(
            try_view(
                sys::VK_FORMAT_ASTC_12x12_UNORM_BLOCK,
                sys::VK_FORMAT_ASTC_4x4_SRGB_BLOCK
            ),
            sys::VK_SUCCESS
        );
        assert_ne!(
            try_view(
                sys::VK_FORMAT_BC7_UNORM_BLOCK,
                sys::VK_FORMAT_ASTC_4x4_UNORM_BLOCK
            ),
            sys::VK_SUCCESS
        );
        assert_ne!(
            try_view(
                sys::VK_FORMAT_G8B8G8R8_422_UNORM,
                sys::VK_FORMAT_R8G8B8A8_UNORM
            ),
            sys::VK_SUCCESS
        );
        assert_ne!(
            try_view(
                sys::VK_FORMAT_R8G8B8A8_UNORM,
                sys::VK_FORMAT_G8B8G8R8_422_UNORM
            ),
            sys::VK_SUCCESS
        );

        // Must allow same-block-size ASTC UNORM<->SRGB and block-texel linear view!
        assert_eq!(
            try_view(
                sys::VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
                sys::VK_FORMAT_ASTC_4x4_SRGB_BLOCK
            ),
            sys::VK_SUCCESS
        );
        assert_eq!(
            try_view(
                sys::VK_FORMAT_ASTC_12x12_UNORM_BLOCK,
                sys::VK_FORMAT_R32G32B32A32_UINT
            ),
            sys::VK_SUCCESS
        );

        // Same-format PLANE_0_BIT view on a 2-plane YCbCr image must be rejected
        // (even though view.format == img.format), whereas R8_UNORM on PLANE_0_BIT succeeds.
        {
            let mut ici: sys::VkImageCreateInfo = unsafe { core::mem::zeroed() };
            ici.sType = sys::VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ici.flags = sys::VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
            ici.imageType = sys::VK_IMAGE_TYPE_2D;
            ici.format = sys::VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
            ici.extent = sys::VkExtent3D {
                width: 16,
                height: 16,
                depth: 1,
            };
            ici.mipLevels = 1;
            ici.arrayLayers = 1;
            ici.samples = sys::VK_SAMPLE_COUNT_1_BIT;
            ici.usage = sys::VK_IMAGE_USAGE_SAMPLED_BIT;
            let mut ycbcr_img: sys::VkImage = core::ptr::null_mut();
            assert_eq!(
                unsafe { VrooomDriver::create_image(dev, &ici, core::ptr::null(), &mut ycbcr_img) },
                sys::VK_SUCCESS
            );
            let mut vci: sys::VkImageViewCreateInfo = unsafe { core::mem::zeroed() };
            vci.sType = sys::VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vci.image = ycbcr_img;
            vci.viewType = sys::VK_IMAGE_VIEW_TYPE_2D;
            vci.format = sys::VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
            vci.subresourceRange = sys::VkImageSubresourceRange {
                aspectMask: sys::VK_IMAGE_ASPECT_PLANE_0_BIT,
                baseMipLevel: 0,
                levelCount: 1,
                baseArrayLayer: 0,
                layerCount: 1,
            };
            let mut bad_view: sys::VkImageView = core::ptr::null_mut();
            assert_ne!(
                unsafe {
                    VrooomDriver::create_image_view(dev, &vci, core::ptr::null(), &mut bad_view)
                },
                sys::VK_SUCCESS,
                "same-format PLANE_0_BIT YCbCr view must be rejected"
            );

            vci.format = sys::VK_FORMAT_R8_UNORM;
            let mut ok_view: sys::VkImageView = core::ptr::null_mut();
            assert_eq!(
                unsafe {
                    VrooomDriver::create_image_view(dev, &vci, core::ptr::null(), &mut ok_view)
                },
                sys::VK_SUCCESS
            );
            unsafe {
                VrooomDriver::destroy_image_view(dev, ok_view, core::ptr::null());
                VrooomDriver::destroy_image(dev, ycbcr_img, core::ptr::null());
            }
        }

        // reset_query_pool / set_event / reset_event / reset_command_pool must NOT erase
        // VK_EXT_debug_utils object names on live handles.
        {
            let set_name = |obj_type: sys::VkObjectType, handle: u64, label: &[u8]| {
                let info = sys::VkDebugUtilsObjectNameInfoEXT {
                    sType: sys::VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT,
                    pNext: core::ptr::null(),
                    objectType: obj_type,
                    objectHandle: handle,
                    pObjectName: label.as_ptr() as *const core::ffi::c_char,
                };
                assert_eq!(
                    unsafe { VrooomDriver::set_debug_utils_object_name_ext(dev, &info) },
                    sys::VK_SUCCESS
                );
            };
            let dev_ref = unsafe { &*(dev as *const VrooomDevice) };

            let mut qpci: sys::VkQueryPoolCreateInfo = unsafe { core::mem::zeroed() };
            qpci.sType = sys::VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            qpci.queryType = sys::VK_QUERY_TYPE_OCCLUSION;
            qpci.queryCount = 2;
            let mut qp: sys::VkQueryPool = core::ptr::null_mut();
            assert_eq!(
                unsafe { VrooomDriver::create_query_pool(dev, &qpci, core::ptr::null(), &mut qp) },
                sys::VK_SUCCESS
            );
            set_name(sys::VK_OBJECT_TYPE_QUERY_POOL, qp as u64, b"live_qp\0");
            unsafe { VrooomDriver::reset_query_pool(dev, qp, 0, 2) };
            assert_eq!(
                dev_ref
                    .pools
                    .object_names
                    .lock()
                    .unpoisoned()
                    .get(&(sys::VK_OBJECT_TYPE_QUERY_POOL as u32, qp as u64))
                    .map(String::as_str),
                Some("live_qp")
            );
            unsafe { VrooomDriver::destroy_query_pool(dev, qp, core::ptr::null()) };
            assert!(!dev_ref
                .pools
                .object_names
                .lock()
                .unpoisoned()
                .contains_key(&(sys::VK_OBJECT_TYPE_QUERY_POOL as u32, qp as u64)));

            let eci = sys::VkEventCreateInfo {
                sType: sys::VK_STRUCTURE_TYPE_EVENT_CREATE_INFO,
                pNext: core::ptr::null(),
                flags: 0,
            };
            let mut ev: sys::VkEvent = core::ptr::null_mut();
            assert_eq!(
                unsafe { VrooomDriver::create_event(dev, &eci, core::ptr::null(), &mut ev) },
                sys::VK_SUCCESS
            );
            set_name(sys::VK_OBJECT_TYPE_EVENT, ev as u64, b"live_ev\0");
            assert_eq!(unsafe { VrooomDriver::set_event(dev, ev) }, sys::VK_SUCCESS);
            assert_eq!(
                unsafe { VrooomDriver::reset_event(dev, ev) },
                sys::VK_SUCCESS
            );
            assert_eq!(
                dev_ref
                    .pools
                    .object_names
                    .lock()
                    .unpoisoned()
                    .get(&(sys::VK_OBJECT_TYPE_EVENT as u32, ev as u64))
                    .map(String::as_str),
                Some("live_ev")
            );
            unsafe { VrooomDriver::destroy_event(dev, ev, core::ptr::null()) };

            let cpci = sys::VkCommandPoolCreateInfo {
                sType: sys::VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                pNext: core::ptr::null(),
                flags: 0,
                queueFamilyIndex: 0,
            };
            let mut cp: sys::VkCommandPool = core::ptr::null_mut();
            assert_eq!(
                unsafe {
                    VrooomDriver::create_command_pool(dev, &cpci, core::ptr::null(), &mut cp)
                },
                sys::VK_SUCCESS
            );
            set_name(sys::VK_OBJECT_TYPE_COMMAND_POOL, cp as u64, b"live_cp\0");
            assert_eq!(
                unsafe { VrooomDriver::reset_command_pool(dev, cp, 0) },
                sys::VK_SUCCESS
            );
            assert_eq!(
                dev_ref
                    .pools
                    .object_names
                    .lock()
                    .unpoisoned()
                    .get(&(sys::VK_OBJECT_TYPE_COMMAND_POOL as u32, cp as u64))
                    .map(String::as_str),
                Some("live_cp")
            );
            unsafe { VrooomDriver::destroy_command_pool(dev, cp, core::ptr::null()) };
        }

        // Host TLAS build with null pData.hostAddress and primitiveCount > 0 must not
        // write NonNull::dangling() (0x8) into g.data and SIGSEGV.
        {
            let mut bci: sys::VkBufferCreateInfo = unsafe { core::mem::zeroed() };
            bci.sType = sys::VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bci.size = 65536;
            bci.usage = sys::VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR;
            let mut buf: sys::VkBuffer = core::ptr::null_mut();
            assert_eq!(
                unsafe { VrooomDriver::create_buffer(dev, &bci, core::ptr::null(), &mut buf) },
                sys::VK_SUCCESS
            );
            let mut mai: sys::VkMemoryAllocateInfo = unsafe { core::mem::zeroed() };
            mai.sType = sys::VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.allocationSize = 65536;
            mai.memoryTypeIndex = 0;
            let mut mem: sys::VkDeviceMemory = core::ptr::null_mut();
            assert_eq!(
                unsafe { VrooomDriver::allocate_memory(dev, &mai, core::ptr::null(), &mut mem) },
                sys::VK_SUCCESS
            );
            assert_eq!(
                unsafe { VrooomDriver::bind_buffer_memory(dev, buf, mem, 0) },
                sys::VK_SUCCESS
            );
            let mut asci: sys::VkAccelerationStructureCreateInfoKHR =
                unsafe { core::mem::zeroed() };
            asci.sType = sys::VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
            asci.buffer = buf;
            asci.size = 65536;
            asci.type_ = sys::VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
            let mut tlas: sys::VkAccelerationStructureKHR = core::ptr::null_mut();
            assert_eq!(
                unsafe {
                    VrooomDriver::create_acceleration_structure_khr(
                        dev,
                        &asci,
                        core::ptr::null(),
                        &mut tlas,
                    )
                },
                sys::VK_SUCCESS
            );

            let mut inst_geom: sys::VkAccelerationStructureGeometryKHR =
                unsafe { core::mem::zeroed() };
            inst_geom.sType = sys::VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
            inst_geom.geometryType = sys::VK_GEOMETRY_TYPE_INSTANCES_KHR;
            inst_geom.geometry.instances = sys::VkAccelerationStructureGeometryInstancesDataKHR {
                sType: sys::VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
                pNext: core::ptr::null(),
                arrayOfPointers: sys::VK_FALSE,
                data: sys::VkDeviceOrHostAddressConstKHR {
                    hostAddress: core::ptr::null(),
                },
            };
            let mut bgi: sys::VkAccelerationStructureBuildGeometryInfoKHR =
                unsafe { core::mem::zeroed() };
            bgi.sType = sys::VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
            bgi.type_ = sys::VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
            bgi.mode = sys::VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
            bgi.dstAccelerationStructure = tlas;
            bgi.geometryCount = 1;
            bgi.pGeometries = &inst_geom;
            let range = sys::VkAccelerationStructureBuildRangeInfoKHR {
                primitiveCount: 4,
                primitiveOffset: 0,
                firstVertex: 0,
                transformOffset: 0,
            };
            let ranges_ptr: *const sys::VkAccelerationStructureBuildRangeInfoKHR = &range;
            assert_eq!(
                unsafe {
                    VrooomDriver::build_acceleration_structures_khr(
                        dev,
                        core::ptr::null_mut(),
                        1,
                        &bgi,
                        &ranges_ptr,
                    )
                },
                sys::VK_SUCCESS
            );

            // allocate_memory rejects out-of-range memoryTypeIndex and oversized allocation.
            let mut bad_mai: sys::VkMemoryAllocateInfo = unsafe { core::mem::zeroed() };
            bad_mai.sType = sys::VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            bad_mai.allocationSize = 4096;
            bad_mai.memoryTypeIndex = 2;
            let mut bad_mem: sys::VkDeviceMemory = core::ptr::null_mut();
            assert_ne!(
                unsafe {
                    VrooomDriver::allocate_memory(dev, &bad_mai, core::ptr::null(), &mut bad_mem)
                },
                sys::VK_SUCCESS
            );

            unsafe {
                VrooomDriver::destroy_acceleration_structure_khr(dev, tlas, core::ptr::null());
                VrooomDriver::destroy_buffer(dev, buf, core::ptr::null());
                VrooomDriver::free_memory(dev, mem, core::ptr::null());
            }
        }

        unsafe {
            VrooomDriver::destroy_device(dev, core::ptr::null());
            VrooomDriver::destroy_instance(dev_inst, core::ptr::null());
        }
    }

    #[test]
    fn v5_19_through_v5_23_multiplane_drm_modifier_and_disjoint_lifecycle() {
        let mut dev_inst: sys::VkInstance = core::ptr::null_mut();
        let mut inst_ci: sys::VkInstanceCreateInfo = unsafe { core::mem::zeroed() };
        inst_ci.sType = sys::VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        assert_eq!(
            unsafe { VrooomDriver::create_instance(&inst_ci, core::ptr::null(), &mut dev_inst) },
            sys::VK_SUCCESS
        );
        let mut pdev_cnt = 1u32;
        let mut pdev: sys::VkPhysicalDevice = core::ptr::null_mut();
        assert_eq!(
            unsafe { VrooomDriver::enumerate_physical_devices(dev_inst, &mut pdev_cnt, &mut pdev) },
            sys::VK_SUCCESS
        );
        let q_prio = 1.0f32;
        let mut qci: sys::VkDeviceQueueCreateInfo = unsafe { core::mem::zeroed() };
        qci.sType = sys::VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueCount = 1;
        qci.pQueuePriorities = &q_prio;
        let mut dci: sys::VkDeviceCreateInfo = unsafe { core::mem::zeroed() };
        dci.sType = sys::VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        let mut dev: sys::VkDevice = core::ptr::null_mut();
        assert_eq!(
            unsafe { VrooomDriver::create_device(pdev, &dci, core::ptr::null(), &mut dev) },
            sys::VK_SUCCESS
        );
        let dev_ref = unsafe { &*(dev as *const VrooomDevice) };

        // DRM modifier tiling reports sampleCounts == 1_BIT only (never 4x MSAA).
        let mut ifp: sys::VkImageFormatProperties = unsafe { core::mem::zeroed() };
        assert_eq!(
            unsafe {
                VrooomDriver::get_physical_device_image_format_properties(
                    pdev,
                    sys::VK_FORMAT_R8G8B8A8_UNORM,
                    sys::VK_IMAGE_TYPE_2D,
                    sys::VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
                    sys::VK_IMAGE_USAGE_SAMPLED_BIT | sys::VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                    0,
                    &mut ifp,
                )
            },
            sys::VK_SUCCESS
        );
        assert_eq!(ifp.sampleCounts, sys::VK_SAMPLE_COUNT_1_BIT);

        // Tightly packed non-64B-aligned explicit layout (30x20 NV12 -> rowPitch=30,
        // plane0=0..600, plane1=600..900) must preserve verbatim strides and NOT inflate alloc_size.
        let tight_layouts = [
            sys::VkSubresourceLayout {
                offset: 0,
                size: 0,
                rowPitch: 30,
                arrayPitch: 0,
                depthPitch: 0,
            },
            sys::VkSubresourceLayout {
                offset: 600,
                size: 0,
                rowPitch: 30,
                arrayPitch: 0,
                depthPitch: 0,
            },
        ];
        let mut drm_ci: sys::VkImageDrmFormatModifierExplicitCreateInfoEXT =
            unsafe { core::mem::zeroed() };
        drm_ci.sType = sys::VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT;
        drm_ci.drmFormatModifier = 0;
        drm_ci.drmFormatModifierPlaneCount = 2;
        drm_ci.pPlaneLayouts = tight_layouts.as_ptr();

        let mut ici: sys::VkImageCreateInfo = unsafe { core::mem::zeroed() };
        ici.sType = sys::VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.pNext = &drm_ci as *const _ as *const c_void;
        ici.imageType = sys::VK_IMAGE_TYPE_2D;
        ici.format = sys::VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
        ici.extent = sys::VkExtent3D {
            width: 30,
            height: 20,
            depth: 1,
        };
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = sys::VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = sys::VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
        ici.usage = sys::VK_IMAGE_USAGE_SAMPLED_BIT;
        let mut tight_img: sys::VkImage = core::ptr::null_mut();
        assert_eq!(
            unsafe { VrooomDriver::create_image(dev, &ici, core::ptr::null(), &mut tight_img) },
            sys::VK_SUCCESS
        );

        // Querying MEMORY_PLANE_{0,1}_BIT_EXT returns distinct exact layouts.
        let mut sr0 = sys::VkImageSubresource {
            aspectMask: sys::VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT,
            mipLevel: 0,
            arrayLayer: 0,
        };
        let mut sr1 = sys::VkImageSubresource {
            aspectMask: sys::VK_IMAGE_ASPECT_MEMORY_PLANE_1_BIT_EXT,
            mipLevel: 0,
            arrayLayer: 0,
        };
        let mut out_l0: sys::VkSubresourceLayout = unsafe { core::mem::zeroed() };
        let mut out_l1: sys::VkSubresourceLayout = unsafe { core::mem::zeroed() };
        unsafe {
            VrooomDriver::get_image_subresource_layout(dev, tight_img, &sr0, &mut out_l0);
            VrooomDriver::get_image_subresource_layout(dev, tight_img, &sr1, &mut out_l1);
        }
        assert_eq!((out_l0.offset, out_l0.rowPitch, out_l0.size), (0, 30, 600));
        assert_eq!(
            (out_l1.offset, out_l1.rowPitch, out_l1.size),
            (600, 30, 300)
        );

        // Tightly packed 900-byte layout must keep exact alloc_size=900 (no 64B inflation):
        // binding at mem_size - 899 fails with OOM, while binding at mem_size - 900 succeeds!
        let mut mai: sys::VkMemoryAllocateInfo = unsafe { core::mem::zeroed() };
        mai.sType = sys::VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = 900;
        mai.memoryTypeIndex = 0;
        let mut tight_mem: sys::VkDeviceMemory = core::ptr::null_mut();
        assert_eq!(
            unsafe { VrooomDriver::allocate_memory(dev, &mai, core::ptr::null(), &mut tight_mem) },
            sys::VK_SUCCESS
        );
        let tight_mem_sz = {
            let mh = GenHandle::from_raw_handle(tight_mem);
            dev_ref
                .pools
                .memories
                .lock()
                .unpoisoned()
                .get(mh.slot(), mh.generation())
                .unwrap()
                .size as u64
        };
        assert_eq!(
            unsafe {
                VrooomDriver::bind_image_memory(dev, tight_img, tight_mem, tight_mem_sz - 899)
            },
            sys::VK_ERROR_OUT_OF_DEVICE_MEMORY
        );
        assert_eq!(
            unsafe {
                VrooomDriver::bind_image_memory(dev, tight_img, tight_mem, tight_mem_sz - 900)
            },
            sys::VK_SUCCESS
        );

        // get_image_drm_format_modifier_properties_ext validates handle.
        let mut mod_props: sys::VkImageDrmFormatModifierPropertiesEXT =
            unsafe { core::mem::zeroed() };
        assert_eq!(
            unsafe {
                VrooomDriver::get_image_drm_format_modifier_properties_ext(
                    dev,
                    tight_img,
                    &mut mod_props,
                )
            },
            sys::VK_SUCCESS
        );
        assert_eq!(mod_props.drmFormatModifier, 0);
        assert_ne!(
            unsafe {
                VrooomDriver::get_image_drm_format_modifier_properties_ext(
                    dev,
                    core::ptr::null_mut(),
                    &mut mod_props,
                )
            },
            sys::VK_SUCCESS
        );
        unsafe {
            VrooomDriver::destroy_image(dev, tight_img, core::ptr::null());
            VrooomDriver::free_memory(dev, tight_mem, core::ptr::null());
        }

        // Mismatched plane count or too-small rowPitch must fail with
        // VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT.
        drm_ci.drmFormatModifierPlaneCount = 1;
        ici.pNext = &drm_ci as *const _ as *const c_void;
        let mut bad_img: sys::VkImage = core::ptr::null_mut();
        assert_eq!(
            unsafe { VrooomDriver::create_image(dev, &ici, core::ptr::null(), &mut bad_img) },
            sys::VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT
        );
        let narrow_layouts = [
            sys::VkSubresourceLayout {
                offset: 0,
                size: 0,
                rowPitch: 16,
                arrayPitch: 0,
                depthPitch: 0,
            },
            sys::VkSubresourceLayout {
                offset: 600,
                size: 0,
                rowPitch: 30,
                arrayPitch: 0,
                depthPitch: 0,
            },
        ];
        drm_ci.drmFormatModifierPlaneCount = 2;
        drm_ci.pPlaneLayouts = narrow_layouts.as_ptr();
        ici.pNext = &drm_ci as *const _ as *const c_void;
        assert_eq!(
            unsafe { VrooomDriver::create_image(dev, &ici, core::ptr::null(), &mut bad_img) },
            sys::VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT
        );

        // Multi-layer single-plane explicit layout does not double-count offset on layer 1.
        {
            let mut single_ci: sys::VkImageCreateInfo = unsafe { core::mem::zeroed() };
            single_ci.imageType = sys::VK_IMAGE_TYPE_2D;
            single_ci.format = sys::VK_FORMAT_R8G8B8A8_UNORM;
            single_ci.extent = sys::VkExtent3D {
                width: 4,
                height: 4,
                depth: 1,
            };
            single_ci.mipLevels = 1;
            single_ci.arrayLayers = 2;
            single_ci.samples = sys::VK_SAMPLE_COUNT_1_BIT;
            let mut simg = ImageState::new(&single_ci);
            let sl = sys::VkSubresourceLayout {
                offset: 128,
                size: 0,
                rowPitch: 16,
                arrayPitch: 256,
                depthPitch: 0,
            };
            apply_drm_modifier_explicit_layout(&mut simg, &[sl]).expect("single-plane multi-layer");
            assert_eq!(
                simg.subresource_layout_for(0, 0, sys::VK_IMAGE_ASPECT_COLOR_BIT)
                    .offset,
                128
            );
            assert_eq!(
                simg.subresource_layout_for(0, 1, sys::VK_IMAGE_ASPECT_COLOR_BIT)
                    .offset,
                384
            );
            assert_eq!(simg.alloc_size, 640);
        }

        // Disjoint 2-plane DRM image with explicit non-zero
        // plane 1 offset, MEMORY_PLANE_{0,1}_BIT_EXT memreqs/layout/bind, size validation,
        // plane_mems tracking, and deferred whole-view caching until all planes are bound.
        let disj_layouts = [
            sys::VkSubresourceLayout {
                offset: 0,
                size: 0,
                rowPitch: 32,
                arrayPitch: 0,
                depthPitch: 0,
            },
            sys::VkSubresourceLayout {
                offset: 64,
                size: 0,
                rowPitch: 32,
                arrayPitch: 0,
                depthPitch: 0,
            },
        ];
        drm_ci.drmFormatModifierPlaneCount = 2;
        drm_ci.pPlaneLayouts = disj_layouts.as_ptr();
        ici.pNext = &drm_ci as *const _ as *const c_void;
        ici.flags = sys::VK_IMAGE_CREATE_DISJOINT_BIT;
        ici.extent = sys::VkExtent3D {
            width: 32,
            height: 16,
            depth: 1,
        };
        let mut disj_img: sys::VkImage = core::ptr::null_mut();
        assert_eq!(
            unsafe { VrooomDriver::create_image(dev, &ici, core::ptr::null(), &mut disj_img) },
            sys::VK_SUCCESS
        );
        sr0.aspectMask = sys::VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT;
        sr1.aspectMask = sys::VK_IMAGE_ASPECT_MEMORY_PLANE_1_BIT_EXT;
        unsafe {
            VrooomDriver::get_image_subresource_layout(dev, disj_img, &sr0, &mut out_l0);
            VrooomDriver::get_image_subresource_layout(dev, disj_img, &sr1, &mut out_l1);
        }
        assert_eq!((out_l0.offset, out_l0.rowPitch, out_l0.size), (0, 32, 512));
        assert_eq!((out_l1.offset, out_l1.rowPitch, out_l1.size), (64, 32, 256));

        // Memory requirements via MEMORY_PLANE_1_BIT_EXT must return plane 1 size (64 + 256 = 320).
        let plane1_req_info = sys::VkImagePlaneMemoryRequirementsInfo {
            sType: sys::VK_STRUCTURE_TYPE_IMAGE_PLANE_MEMORY_REQUIREMENTS_INFO,
            pNext: core::ptr::null(),
            planeAspect: sys::VK_IMAGE_ASPECT_MEMORY_PLANE_1_BIT_EXT,
        };
        let mri2 = sys::VkImageMemoryRequirementsInfo2 {
            sType: sys::VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
            pNext: &plane1_req_info as *const _ as *const c_void,
            image: disj_img,
        };
        let mut mr2: sys::VkMemoryRequirements2 = unsafe { core::mem::zeroed() };
        mr2.sType = sys::VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
        unsafe { VrooomDriver::get_image_memory_requirements2(dev, &mri2, &mut mr2) };
        assert_eq!(mr2.memoryRequirements.size, 320);

        // Allocate separate memories for plane 0 (512B) and plane 1 (320B).
        let mut mem0: sys::VkDeviceMemory = core::ptr::null_mut();
        let mut mem1: sys::VkDeviceMemory = core::ptr::null_mut();
        let mut tiny_mem: sys::VkDeviceMemory = core::ptr::null_mut();
        mai.allocationSize = 512;
        assert_eq!(
            unsafe { VrooomDriver::allocate_memory(dev, &mai, core::ptr::null(), &mut mem0) },
            sys::VK_SUCCESS
        );
        mai.allocationSize = 320;
        assert_eq!(
            unsafe { VrooomDriver::allocate_memory(dev, &mai, core::ptr::null(), &mut mem1) },
            sys::VK_SUCCESS
        );
        mai.allocationSize = 64;
        assert_eq!(
            unsafe { VrooomDriver::allocate_memory(dev, &mai, core::ptr::null(), &mut tiny_mem) },
            sys::VK_SUCCESS
        );

        // Binding plane 0 via MEMORY_PLANE_0_BIT_EXT succeeds; binding plane 1 with a tiny
        // memory fails with VK_ERROR_OUT_OF_DEVICE_MEMORY (not silently clamped).
        let bind_p0 = sys::VkBindImagePlaneMemoryInfo {
            sType: sys::VK_STRUCTURE_TYPE_BIND_IMAGE_PLANE_MEMORY_INFO,
            pNext: core::ptr::null(),
            planeAspect: sys::VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT,
        };
        let bi0 = sys::VkBindImageMemoryInfo {
            sType: sys::VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
            pNext: &bind_p0 as *const _ as *const c_void,
            image: disj_img,
            memory: mem0,
            memoryOffset: 0,
        };
        assert_eq!(
            unsafe { VrooomDriver::bind_image_memory2(dev, 1, &bi0) },
            sys::VK_SUCCESS
        );

        // Whole-image view created while plane 1 is still unbound must NOT cache yet.
        let mut vci: sys::VkImageViewCreateInfo = unsafe { core::mem::zeroed() };
        vci.sType = sys::VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vci.image = disj_img;
        vci.viewType = sys::VK_IMAGE_VIEW_TYPE_2D;
        vci.format = sys::VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
        vci.subresourceRange = sys::VkImageSubresourceRange {
            aspectMask: sys::VK_IMAGE_ASPECT_COLOR_BIT,
            baseMipLevel: 0,
            levelCount: 1,
            baseArrayLayer: 0,
            layerCount: 1,
        };
        let mut partial_view: sys::VkImageView = core::ptr::null_mut();
        assert_eq!(
            unsafe {
                VrooomDriver::create_image_view(dev, &vci, core::ptr::null(), &mut partial_view)
            },
            sys::VK_SUCCESS
        );
        {
            let vh = GenHandle::from_raw_handle(partial_view);
            let views = dev_ref.pools.image_views.lock().unpoisoned();
            assert!(
                views
                    .get(vh.slot(), vh.generation())
                    .unwrap()
                    .cached_desc_binding
                    .is_none(),
                "whole multi-plane view must not cache when plane 1 is unbound"
            );
        }
        unsafe { VrooomDriver::destroy_image_view(dev, partial_view, core::ptr::null()) };

        // Binding plane 1 with fewer than 320 remaining bytes must fail with VK_ERROR_OUT_OF_DEVICE_MEMORY.
        let tiny_mem_sz = {
            let mh = GenHandle::from_raw_handle(tiny_mem);
            dev_ref
                .pools
                .memories
                .lock()
                .unpoisoned()
                .get(mh.slot(), mh.generation())
                .unwrap()
                .size as u64
        };
        let bind_p1 = sys::VkBindImagePlaneMemoryInfo {
            sType: sys::VK_STRUCTURE_TYPE_BIND_IMAGE_PLANE_MEMORY_INFO,
            pNext: core::ptr::null(),
            planeAspect: sys::VK_IMAGE_ASPECT_MEMORY_PLANE_1_BIT_EXT,
        };
        let bi1_bad = sys::VkBindImageMemoryInfo {
            sType: sys::VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
            pNext: &bind_p1 as *const _ as *const c_void,
            image: disj_img,
            memory: tiny_mem,
            memoryOffset: tiny_mem_sz - 64,
        };
        assert_eq!(
            unsafe { VrooomDriver::bind_image_memory2(dev, 1, &bi1_bad) },
            sys::VK_ERROR_OUT_OF_DEVICE_MEMORY
        );

        // Out-of-range MEMORY_PLANE_2_BIT_EXT and MEMORY_PLANE_3_BIT_EXT on a 2-plane image must fail.
        for bad_aspect in [
            sys::VK_IMAGE_ASPECT_MEMORY_PLANE_2_BIT_EXT,
            sys::VK_IMAGE_ASPECT_MEMORY_PLANE_3_BIT_EXT,
        ] {
            let bind_bad = sys::VkBindImagePlaneMemoryInfo {
                sType: sys::VK_STRUCTURE_TYPE_BIND_IMAGE_PLANE_MEMORY_INFO,
                pNext: core::ptr::null(),
                planeAspect: bad_aspect,
            };
            let bi_bad = sys::VkBindImageMemoryInfo {
                sType: sys::VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
                pNext: &bind_bad as *const _ as *const c_void,
                image: disj_img,
                memory: mem1,
                memoryOffset: 0,
            };
            assert_ne!(
                unsafe { VrooomDriver::bind_image_memory2(dev, 1, &bi_bad) },
                sys::VK_SUCCESS
            );
        }

        // planeAspect on a non-disjoint image must fail, while PLANE_0 on a 1-plane
        // disjoint alias image succeeds and PLANE_1 fails.
        {
            let mut plain_ci: sys::VkImageCreateInfo = unsafe { core::mem::zeroed() };
            plain_ci.sType = sys::VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            plain_ci.imageType = sys::VK_IMAGE_TYPE_2D;
            plain_ci.format = sys::VK_FORMAT_R16_UNORM;
            plain_ci.extent = sys::VkExtent3D {
                width: 16,
                height: 16,
                depth: 1,
            };
            plain_ci.mipLevels = 1;
            plain_ci.arrayLayers = 1;
            plain_ci.samples = sys::VK_SAMPLE_COUNT_1_BIT;
            plain_ci.tiling = sys::VK_IMAGE_TILING_OPTIMAL;
            plain_ci.usage = sys::VK_IMAGE_USAGE_SAMPLED_BIT;
            let mut non_disj_img: sys::VkImage = core::ptr::null_mut();
            assert_eq!(
                unsafe {
                    VrooomDriver::create_image(dev, &plain_ci, core::ptr::null(), &mut non_disj_img)
                },
                sys::VK_SUCCESS
            );
            let bi_non_disj = sys::VkBindImageMemoryInfo {
                sType: sys::VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
                pNext: &bind_p0 as *const _ as *const c_void,
                image: non_disj_img,
                memory: mem0,
                memoryOffset: 0,
            };
            assert_ne!(
                unsafe { VrooomDriver::bind_image_memory2(dev, 1, &bi_non_disj) },
                sys::VK_SUCCESS,
                "plane_aspect on non-disjoint image must be rejected"
            );
            unsafe { VrooomDriver::destroy_image(dev, non_disj_img, core::ptr::null()) };

            plain_ci.flags = sys::VK_IMAGE_CREATE_DISJOINT_BIT;
            let mut disj_1p_img: sys::VkImage = core::ptr::null_mut();
            assert_eq!(
                unsafe {
                    VrooomDriver::create_image(dev, &plain_ci, core::ptr::null(), &mut disj_1p_img)
                },
                sys::VK_SUCCESS
            );
            let bi_1p_bad = sys::VkBindImageMemoryInfo {
                sType: sys::VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
                pNext: &bind_p1 as *const _ as *const c_void,
                image: disj_1p_img,
                memory: mem0,
                memoryOffset: 0,
            };
            assert_ne!(
                unsafe { VrooomDriver::bind_image_memory2(dev, 1, &bi_1p_bad) },
                sys::VK_SUCCESS,
                "plane 1 on 1-plane disjoint image must be rejected"
            );
            let bi_1p_ok = sys::VkBindImageMemoryInfo {
                sType: sys::VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
                pNext: &bind_p0 as *const _ as *const c_void,
                image: disj_1p_img,
                memory: mem0,
                memoryOffset: 0,
            };
            assert_eq!(
                unsafe { VrooomDriver::bind_image_memory2(dev, 1, &bi_1p_ok) },
                sys::VK_SUCCESS,
                "plane 0 on 1-plane disjoint alias image must succeed"
            );
            unsafe { VrooomDriver::destroy_image(dev, disj_1p_img, core::ptr::null()) };
        }

        // Non-matching depthPitch on 3D image and overflow in explicit layout must fail.
        {
            let mut img3d_ci: sys::VkImageCreateInfo = unsafe { core::mem::zeroed() };
            img3d_ci.imageType = sys::VK_IMAGE_TYPE_3D;
            img3d_ci.format = sys::VK_FORMAT_R8G8B8A8_UNORM;
            img3d_ci.extent = sys::VkExtent3D {
                width: 4,
                height: 4,
                depth: 2,
            };
            img3d_ci.mipLevels = 1;
            img3d_ci.arrayLayers = 1;
            img3d_ci.samples = sys::VK_SAMPLE_COUNT_1_BIT;
            let mut img3d = ImageState::new(&img3d_ci);
            let bad_dp = sys::VkSubresourceLayout {
                offset: 0,
                size: 0,
                rowPitch: 16,
                arrayPitch: 0,
                depthPitch: 128, // != 16 * 4 = 64
            };
            assert_eq!(
                apply_drm_modifier_explicit_layout(&mut img3d, &[bad_dp]),
                Err(sys::VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT)
            );
            let ovf = sys::VkSubresourceLayout {
                offset: u64::MAX - 8,
                size: 0,
                rowPitch: 16,
                arrayPitch: 0,
                depthPitch: 0,
            };
            assert_eq!(
                apply_drm_modifier_explicit_layout(&mut img3d, &[ovf]),
                Err(sys::VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT)
            );
            // Multi-sample and multi-mip images must be rejected by explicit DRM modifier layout.
            let ok_l0 = sys::VkSubresourceLayout {
                offset: 0,
                size: 0,
                rowPitch: 16,
                arrayPitch: 0,
                depthPitch: 0,
            };
            let mut img_msaa_ci = img3d_ci;
            img_msaa_ci.imageType = sys::VK_IMAGE_TYPE_2D;
            img_msaa_ci.extent.depth = 1;
            img_msaa_ci.samples = sys::VK_SAMPLE_COUNT_4_BIT;
            let mut img_msaa = ImageState::new(&img_msaa_ci);
            assert_eq!(
                apply_drm_modifier_explicit_layout(&mut img_msaa, &[ok_l0]),
                Err(sys::VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT)
            );
            let mut img_mip_ci = img_msaa_ci;
            img_mip_ci.samples = sys::VK_SAMPLE_COUNT_1_BIT;
            img_mip_ci.mipLevels = 2;
            let mut img_mip = ImageState::new(&img_mip_ci);
            assert_eq!(
                apply_drm_modifier_explicit_layout(&mut img_mip, &[ok_l0]),
                Err(sys::VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT)
            );
        }

        // External buffer properties: non-power-of-two handleType must report zero, and
        // OPAQUE_FD_BIT must not advertise DMA_BUF_BIT_EXT when /dev/udmabuf is unavailable.
        {
            let mut pds = [core::ptr::null_mut(); 1];
            let mut pd_cnt = 1u32;
            assert_eq!(
                unsafe {
                    VrooomDriver::enumerate_physical_devices(
                        dev_inst,
                        &mut pd_cnt,
                        pds.as_mut_ptr(),
                    )
                },
                sys::VK_SUCCESS
            );
            let pd = pds[0];
            let mut ebi: sys::VkPhysicalDeviceExternalBufferInfo = unsafe { core::mem::zeroed() };
            ebi.sType = sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO;
            ebi.handleType = sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
                | sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
            let mut ebp: sys::VkExternalBufferProperties = unsafe { core::mem::zeroed() };
            ebp.sType = sys::VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES;
            unsafe {
                VrooomDriver::get_physical_device_external_buffer_properties(pd, &ebi, &mut ebp)
            };
            assert_eq!(ebp.externalMemoryProperties.externalMemoryFeatures, 0);

            ebi.handleType = sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
            unsafe {
                VrooomDriver::get_physical_device_external_buffer_properties(pd, &ebi, &mut ebp)
            };
            let udmabuf_ok = crate::device::DeviceMemoryState::udmabuf_available();
            let expected_compat = sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
                | if udmabuf_ok {
                    sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT
                } else {
                    0
                };
            assert_eq!(
                ebp.externalMemoryProperties.compatibleHandleTypes,
                expected_compat
            );
            assert_eq!(
                ebp.externalMemoryProperties.exportFromImportedHandleTypes,
                expected_compat
            );
        }

        // Binding plane 1 with mem1 succeeds, offsets plane_ptrs[1] by +64, tracks plane_mems,
        // and enables whole-image view caching!
        let bi1_ok = sys::VkBindImageMemoryInfo {
            sType: sys::VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
            pNext: &bind_p1 as *const _ as *const c_void,
            image: disj_img,
            memory: mem1,
            memoryOffset: 0,
        };
        assert_eq!(
            unsafe { VrooomDriver::bind_image_memory2(dev, 1, &bi1_ok) },
            sys::VK_SUCCESS
        );
        {
            let ih = GenHandle::from_raw_handle(disj_img);
            let m0h = GenHandle::from_raw_handle(mem0);
            let m1h = GenHandle::from_raw_handle(mem1);
            let imgs = dev_ref.pools.images.lock().unpoisoned();
            let im = imgs.get(ih.slot(), ih.generation()).unwrap();
            let mems = dev_ref.pools.memories.lock().unpoisoned();
            let m1_base = mems.get(m1h.slot(), m1h.generation()).unwrap().ptr;
            assert_eq!(im.plane_ptrs[1], unsafe { m1_base.add(64) });
            assert_eq!(im.plane_sizes[1], 256);
            assert_eq!(im.plane_mems[0], Some(m0h));
            assert_eq!(im.plane_mems[1], Some(m1h));
            let uniq = im.unique_bound_mems();
            assert!(uniq.contains(&Some(m0h)) && uniq.contains(&Some(m1h)));
        }

        let mut full_view: sys::VkImageView = core::ptr::null_mut();
        assert_eq!(
            unsafe {
                VrooomDriver::create_image_view(dev, &vci, core::ptr::null(), &mut full_view)
            },
            sys::VK_SUCCESS
        );
        {
            let vh = GenHandle::from_raw_handle(full_view);
            let views = dev_ref.pools.image_views.lock().unpoisoned();
            assert!(
                views
                    .get(vh.slot(), vh.generation())
                    .unwrap()
                    .cached_desc_binding
                    .is_some(),
                "whole multi-plane view must cache once all planes are bound"
            );
        }

        unsafe {
            VrooomDriver::destroy_image_view(dev, full_view, core::ptr::null());
            VrooomDriver::destroy_image(dev, disj_img, core::ptr::null());
            VrooomDriver::free_memory(dev, mem0, core::ptr::null());
            VrooomDriver::free_memory(dev, mem1, core::ptr::null());
            VrooomDriver::free_memory(dev, tiny_mem, core::ptr::null());
            VrooomDriver::destroy_device(dev, core::ptr::null());
            VrooomDriver::destroy_instance(dev_inst, core::ptr::null());
        }
    }

    #[test]
    fn r10x6_single_sample_and_ahb_buffer_not_dedicated_only() {
        let mut inst: sys::VkInstance = core::ptr::null_mut();
        let ici = sys::VkInstanceCreateInfo::default();
        assert_eq!(
            unsafe { VrooomDriver::create_instance(&ici, core::ptr::null(), &mut inst) },
            sys::VK_SUCCESS
        );
        let mut pd_count = 1u32;
        let mut pd: sys::VkPhysicalDevice = core::ptr::null_mut();
        assert_eq!(
            unsafe { VrooomDriver::enumerate_physical_devices(inst, &mut pd_count, &mut pd) },
            sys::VK_SUCCESS
        );
        for fmt in [
            sys::VK_FORMAT_R10X6_UNORM_PACK16,
            sys::VK_FORMAT_R10X6G10X6_UNORM_2PACK16,
        ] {
            let mut props = sys::VkImageFormatProperties::default();
            assert_eq!(
                unsafe {
                    VrooomDriver::get_physical_device_image_format_properties(
                        pd,
                        fmt,
                        sys::VK_IMAGE_TYPE_2D,
                        sys::VK_IMAGE_TILING_OPTIMAL,
                        sys::VK_IMAGE_USAGE_SAMPLED_BIT,
                        0,
                        &mut props,
                    )
                },
                sys::VK_SUCCESS
            );
            assert_eq!(
                props.sampleCounts,
                sys::VK_SAMPLE_COUNT_1_BIT,
                "R10X6 format {fmt:?} must only report 1x sample count"
            );
        }
        #[cfg(target_os = "android")]
        {
            let ebi = sys::VkPhysicalDeviceExternalBufferInfo {
                sType: sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO,
                pNext: core::ptr::null(),
                flags: 0,
                usage: sys::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                handleType: sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID,
            };
            let mut ebp = sys::VkExternalBufferProperties {
                sType: sys::VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES,
                ..Default::default()
            };
            unsafe {
                VrooomDriver::get_physical_device_external_buffer_properties(pd, &ebi, &mut ebp);
            }
            assert_eq!(
                ebp.externalMemoryProperties.externalMemoryFeatures
                    & sys::VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT,
                0,
                "AHB external buffers must not require dedicated allocation"
            );
        }
        unsafe {
            VrooomDriver::destroy_instance(inst, core::ptr::null());
        }
    }

    #[test]
    fn concurrent_desc_update_and_swapchain_destroy_safe() {
        let mut inst: sys::VkInstance = core::ptr::null_mut();
        let ici = sys::VkInstanceCreateInfo::default();
        assert_eq!(
            unsafe { VrooomDriver::create_instance(&ici, core::ptr::null(), &mut inst) },
            sys::VK_SUCCESS
        );
        let mut pd_count = 1u32;
        let mut pd: sys::VkPhysicalDevice = core::ptr::null_mut();
        assert_eq!(
            unsafe { VrooomDriver::enumerate_physical_devices(inst, &mut pd_count, &mut pd) },
            sys::VK_SUCCESS
        );
        let q_prio = 1.0f32;
        let qci = sys::VkDeviceQueueCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            queueCount: 1,
            pQueuePriorities: &q_prio,
            ..Default::default()
        };
        let dci = sys::VkDeviceCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            queueCreateInfoCount: 1,
            pQueueCreateInfos: &qci,
            ..Default::default()
        };
        let mut dev: sys::VkDevice = core::ptr::null_mut();
        assert_eq!(
            unsafe { VrooomDriver::create_device(pd, &dci, core::ptr::null(), &mut dev) },
            sys::VK_SUCCESS
        );

        // Create a descriptor set layout (binding 0 = UBO, binding 1 = sampled image) and pool.
        let bindings = [
            sys::VkDescriptorSetLayoutBinding {
                binding: 0,
                descriptorType: sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                descriptorCount: 1,
                stageFlags: sys::VK_SHADER_STAGE_ALL,
                pImmutableSamplers: core::ptr::null(),
            },
            sys::VkDescriptorSetLayoutBinding {
                binding: 1,
                descriptorType: sys::VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptorCount: 1,
                stageFlags: sys::VK_SHADER_STAGE_ALL,
                pImmutableSamplers: core::ptr::null(),
            },
        ];
        let dsl_ci = sys::VkDescriptorSetLayoutCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            bindingCount: bindings.len() as u32,
            pBindings: bindings.as_ptr(),
            ..Default::default()
        };
        let mut dsl: sys::VkDescriptorSetLayout = core::ptr::null_mut();
        assert_eq!(
            unsafe {
                VrooomDriver::create_descriptor_set_layout(
                    dev,
                    &dsl_ci,
                    core::ptr::null(),
                    &mut dsl,
                )
            },
            sys::VK_SUCCESS
        );
        let pool_sizes = [
            sys::VkDescriptorPoolSize {
                type_: sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                descriptorCount: 16,
            },
            sys::VkDescriptorPoolSize {
                type_: sys::VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptorCount: 16,
            },
        ];
        let dp_ci = sys::VkDescriptorPoolCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            flags: sys::VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
            maxSets: 16,
            poolSizeCount: pool_sizes.len() as u32,
            pPoolSizes: pool_sizes.as_ptr(),
            ..Default::default()
        };
        let mut dp: sys::VkDescriptorPool = core::ptr::null_mut();
        assert_eq!(
            unsafe {
                VrooomDriver::create_descriptor_pool(dev, &dp_ci, core::ptr::null(), &mut dp)
            },
            sys::VK_SUCCESS
        );
        let ds_ai = sys::VkDescriptorSetAllocateInfo {
            sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            descriptorPool: dp,
            descriptorSetCount: 1,
            pSetLayouts: &dsl,
            ..Default::default()
        };
        let mut ds: sys::VkDescriptorSet = core::ptr::null_mut();
        assert_eq!(
            unsafe { VrooomDriver::allocate_descriptor_sets(dev, &ds_ai, &mut ds) },
            sys::VK_SUCCESS
        );

        // 1. Headless swapchain lifecycle: bind a swapchain image view into `ds`, then destroy
        //    swapchain; under hardened mode `ds` and `iv` cached pointers are scrubbed safely.
        let mut surf: sys::VkSurfaceKHR = core::ptr::null_mut();
        let hci = sys::VkHeadlessSurfaceCreateInfoEXT {
            sType: sys::VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT,
            ..Default::default()
        };
        assert_eq!(
            unsafe {
                VrooomDriver::create_headless_surface_ext(inst, &hci, core::ptr::null(), &mut surf)
            },
            sys::VK_SUCCESS
        );
        let scci = sys::VkSwapchainCreateInfoKHR {
            sType: sys::VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
            surface: surf,
            minImageCount: 2,
            imageFormat: sys::VK_FORMAT_B8G8R8A8_UNORM,
            imageColorSpace: sys::VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
            imageExtent: sys::VkExtent2D {
                width: 32,
                height: 32,
            },
            imageArrayLayers: 1,
            imageUsage: sys::VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | sys::VK_IMAGE_USAGE_SAMPLED_BIT,
            imageSharingMode: sys::VK_SHARING_MODE_EXCLUSIVE,
            preTransform: sys::VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
            compositeAlpha: sys::VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
            presentMode: sys::VK_PRESENT_MODE_FIFO_KHR,
            clipped: sys::VK_TRUE,
            ..Default::default()
        };
        let mut sc: sys::VkSwapchainKHR = core::ptr::null_mut();
        assert_eq!(
            unsafe { VrooomDriver::create_swapchain_khr(dev, &scci, core::ptr::null(), &mut sc) },
            sys::VK_SUCCESS
        );
        let mut sc_cnt = 2u32;
        let mut sc_imgs = [core::ptr::null_mut(); 2];
        assert_eq!(
            unsafe {
                VrooomDriver::get_swapchain_images_khr(dev, sc, &mut sc_cnt, sc_imgs.as_mut_ptr())
            },
            sys::VK_SUCCESS
        );
        let ivci = sys::VkImageViewCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            image: sc_imgs[0],
            viewType: sys::VK_IMAGE_VIEW_TYPE_2D,
            format: sys::VK_FORMAT_B8G8R8A8_UNORM,
            subresourceRange: sys::VkImageSubresourceRange {
                aspectMask: sys::VK_IMAGE_ASPECT_COLOR_BIT,
                baseMipLevel: 0,
                levelCount: 1,
                baseArrayLayer: 0,
                layerCount: 1,
            },
            ..Default::default()
        };
        let mut iv: sys::VkImageView = core::ptr::null_mut();
        assert_eq!(
            unsafe { VrooomDriver::create_image_view(dev, &ivci, core::ptr::null(), &mut iv) },
            sys::VK_SUCCESS
        );
        let dii = sys::VkDescriptorImageInfo {
            sampler: core::ptr::null_mut(),
            imageView: iv,
            imageLayout: sys::VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let w_img = sys::VkWriteDescriptorSet {
            sType: sys::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            dstSet: ds,
            dstBinding: 1,
            descriptorCount: 1,
            descriptorType: sys::VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            pImageInfo: &dii,
            ..Default::default()
        };
        unsafe { VrooomDriver::update_descriptor_sets(dev, 1, &w_img, 0, core::ptr::null()) };
        // Even if a hostile client prematurely calls vkDestroyImage on a swapchain image handle
        // before vkDestroySwapchainKHR, SwapchainState::image_spans must still scrub bound ptrs.
        unsafe { VrooomDriver::destroy_image(dev, sc_imgs[0], core::ptr::null()) };
        unsafe { VrooomDriver::destroy_swapchain_khr(dev, sc, core::ptr::null()) };
        #[cfg(feature = "hardened")]
        {
            let dev_ref = unsafe { &*(dev as *const VrooomDevice) };
            let ds_h = GenHandle::from_raw_handle(ds);
            let slot = dev_ref.pools.desc_sets.lock().unpoisoned();
            let ds_state = slot
                .get(ds_h.slot(), ds_h.generation())
                .unwrap()
                .inner
                .read()
                .unpoisoned();
            assert!(
                ds_state.images[1].ptr.is_null(),
                "destroying swapchain under hardened must scrub bound descriptor image ptrs"
            );
        }

        // 2. Under hardened mode, race host vkUpdateDescriptorSets against concurrent buffer
        //    create/bind/destroy/free_memory (non-hardened relies on Vulkan external sync).
        #[cfg(feature = "hardened")]
        {
            use std::sync::atomic::{AtomicBool, AtomicU64};
            let dev_addr = dev as usize;
            let ds_addr = ds as usize;
            let cur_buf = Arc::new(AtomicU64::new(0));
            let stop = Arc::new(AtomicBool::new(false));
            let cur_buf_r = Arc::clone(&cur_buf);
            let stop_r = Arc::clone(&stop);
            let reader = std::thread::spawn(move || {
                let dev_p = dev_addr as sys::VkDevice;
                let ds_p = ds_addr as sys::VkDescriptorSet;
                while !stop_r.load(Ordering::Relaxed) {
                    let raw_b = cur_buf_r.load(Ordering::Acquire);
                    if raw_b != 0 {
                        let dbi = sys::VkDescriptorBufferInfo {
                            buffer: raw_b as sys::VkBuffer,
                            offset: 0,
                            range: u64::MAX,
                        };
                        let w = sys::VkWriteDescriptorSet {
                            sType: sys::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                            dstSet: ds_p,
                            dstBinding: 0,
                            descriptorCount: 1,
                            descriptorType: sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                            pBufferInfo: &dbi,
                            ..Default::default()
                        };
                        unsafe {
                            VrooomDriver::update_descriptor_sets(
                                dev_p,
                                1,
                                &w,
                                0,
                                core::ptr::null(),
                            );
                        }
                    }
                }
            });
            struct JoinGuard {
                stop: Arc<AtomicBool>,
                handle: Option<std::thread::JoinHandle<()>>,
            }
            impl Drop for JoinGuard {
                fn drop(&mut self) {
                    self.stop.store(true, Ordering::Relaxed);
                    if let Some(h) = self.handle.take() {
                        let _ = h.join();
                    }
                }
            }
            let _reader_guard = JoinGuard {
                stop: Arc::clone(&stop),
                handle: Some(reader),
            };
            for _ in 0..64 {
                let mut mem: sys::VkDeviceMemory = core::ptr::null_mut();
                let mai = sys::VkMemoryAllocateInfo {
                    sType: sys::VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                    allocationSize: 256,
                    memoryTypeIndex: 0,
                    ..Default::default()
                };
                assert_eq!(
                    unsafe {
                        VrooomDriver::allocate_memory(dev, &mai, core::ptr::null(), &mut mem)
                    },
                    sys::VK_SUCCESS
                );
                let mut buf: sys::VkBuffer = core::ptr::null_mut();
                let bci = sys::VkBufferCreateInfo {
                    sType: sys::VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                    size: 256,
                    usage: sys::VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                    ..Default::default()
                };
                assert_eq!(
                    unsafe { VrooomDriver::create_buffer(dev, &bci, core::ptr::null(), &mut buf) },
                    sys::VK_SUCCESS
                );
                // Publish `cur_buf` BEFORE `bind_buffer_memory` so `reader` races bind & free.
                cur_buf.store(buf as u64, Ordering::Release);
                assert_eq!(
                    unsafe { VrooomDriver::bind_buffer_memory(dev, buf, mem, 0) },
                    sys::VK_SUCCESS
                );
                std::thread::yield_now();
                unsafe {
                    VrooomDriver::destroy_buffer(dev, buf, core::ptr::null());
                    VrooomDriver::free_memory(dev, mem, core::ptr::null());
                }
                cur_buf.store(0, Ordering::Release);
            }
        }

        // Race `create_image_view` and `bind_buffer_memory` against `free_memory` and verify
        // no surviving view/buffer retains a non-null pointer to freed memory under `--features hardened`.
        {
            let dev_raw = dev as usize;
            for _ in 0..32 {
                let mut mem: sys::VkDeviceMemory = core::ptr::null_mut();
                let mai = sys::VkMemoryAllocateInfo {
                    sType: sys::VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                    allocationSize: 4096,
                    memoryTypeIndex: 0,
                    ..Default::default()
                };
                assert_eq!(
                    unsafe {
                        VrooomDriver::allocate_memory(dev, &mai, core::ptr::null(), &mut mem)
                    },
                    sys::VK_SUCCESS
                );
                let mut buf: sys::VkBuffer = core::ptr::null_mut();
                let bci = sys::VkBufferCreateInfo {
                    sType: sys::VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                    size: 256,
                    usage: sys::VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                    ..Default::default()
                };
                assert_eq!(
                    unsafe { VrooomDriver::create_buffer(dev, &bci, core::ptr::null(), &mut buf) },
                    sys::VK_SUCCESS
                );
                let mut img: sys::VkImage = core::ptr::null_mut();
                let ici = sys::VkImageCreateInfo {
                    sType: sys::VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                    imageType: sys::VK_IMAGE_TYPE_2D,
                    format: sys::VK_FORMAT_R8G8B8A8_UNORM,
                    extent: sys::VkExtent3D {
                        width: 4,
                        height: 4,
                        depth: 1,
                    },
                    mipLevels: 1,
                    arrayLayers: 1,
                    samples: sys::VK_SAMPLE_COUNT_1_BIT,
                    tiling: sys::VK_IMAGE_TILING_LINEAR,
                    usage: sys::VK_IMAGE_USAGE_SAMPLED_BIT,
                    ..Default::default()
                };
                assert_eq!(
                    unsafe { VrooomDriver::create_image(dev, &ici, core::ptr::null(), &mut img) },
                    sys::VK_SUCCESS
                );
                assert_eq!(
                    unsafe { VrooomDriver::bind_image_memory(dev, img, mem, 0) },
                    sys::VK_SUCCESS
                );

                let mem_raw = mem as usize;
                let buf_raw = buf as usize;
                let img_raw = img as usize;
                let freer = std::thread::spawn(move || unsafe {
                    VrooomDriver::free_memory(
                        dev_raw as sys::VkDevice,
                        mem_raw as sys::VkDeviceMemory,
                        core::ptr::null(),
                    );
                });
                let _ = unsafe {
                    VrooomDriver::bind_buffer_memory(
                        dev,
                        buf_raw as sys::VkBuffer,
                        mem_raw as sys::VkDeviceMemory,
                        0,
                    )
                };
                let mut raced_iv: sys::VkImageView = core::ptr::null_mut();
                let ivci = sys::VkImageViewCreateInfo {
                    sType: sys::VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                    image: img_raw as sys::VkImage,
                    viewType: sys::VK_IMAGE_VIEW_TYPE_2D,
                    format: sys::VK_FORMAT_R8G8B8A8_UNORM,
                    subresourceRange: sys::VkImageSubresourceRange {
                        aspectMask: sys::VK_IMAGE_ASPECT_COLOR_BIT,
                        baseMipLevel: 0,
                        levelCount: 1,
                        baseArrayLayer: 0,
                        layerCount: 1,
                    },
                    ..Default::default()
                };
                let iv_res = unsafe {
                    VrooomDriver::create_image_view(dev, &ivci, core::ptr::null(), &mut raced_iv)
                };
                freer.join().unwrap();

                #[cfg(feature = "hardened")]
                {
                    let dev_ref = unsafe { &*(dev as *const VrooomDevice) };
                    let bh = GenHandle::from_raw_handle(buf);
                    let bufs = dev_ref.pools.buffers.lock().unpoisoned();
                    if let Some(b) = bufs.get(bh.slot(), bh.generation()) {
                        assert!(
                            b.bound_ptr.is_null(),
                            "surviving buffer must not retain dangling pointer to freed memory"
                        );
                    }
                    drop(bufs);
                    if iv_res == sys::VK_SUCCESS && !raced_iv.is_null() {
                        let ivh = GenHandle::from_raw_handle(raced_iv);
                        let ivs = dev_ref.pools.image_views.lock().unpoisoned();
                        if let Some(v) = ivs.get(ivh.slot(), ivh.generation()) {
                            if let Some(ref bnd) = v.cached_desc_binding {
                                assert!(
                                    bnd.ptr.is_null(),
                                    "surviving image view must not retain dangling pointer to freed memory"
                                );
                            }
                        }
                    }
                }
                if iv_res == sys::VK_SUCCESS && !raced_iv.is_null() {
                    unsafe { VrooomDriver::destroy_image_view(dev, raced_iv, core::ptr::null()) };
                }
                unsafe {
                    VrooomDriver::destroy_image(dev, img, core::ptr::null());
                    VrooomDriver::destroy_buffer(dev, buf, core::ptr::null());
                }
            }
        }

        unsafe {
            VrooomDriver::destroy_image_view(dev, iv, core::ptr::null());
            VrooomDriver::destroy_surface_khr(inst, surf, core::ptr::null());
            VrooomDriver::destroy_descriptor_pool(dev, dp, core::ptr::null());
            VrooomDriver::destroy_descriptor_set_layout(dev, dsl, core::ptr::null());
            VrooomDriver::destroy_device(dev, core::ptr::null());
            VrooomDriver::destroy_instance(inst, core::ptr::null());
        }
    }

    #[test]
    fn gpl_merge_preserves_color_attachment_locations_across_fs_and_fo() {
        let mut linked = GraphicsPipelineLibraryPart::default();
        let mut fs_lib = GraphicsPipelineLibraryPart::default();
        fs_lib.flags = sys::VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT;
        fs_lib.color_attachment_locations = Some([2, 1, 0, 3, 4, 5, 6, 7]);

        let mut fo_lib_none = GraphicsPipelineLibraryPart::default();
        fo_lib_none.flags = sys::VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT;
        fo_lib_none.color_attachment_locations = None;

        linked.merge_from(&fs_lib);
        assert_eq!(
            linked.color_attachment_locations,
            Some([2, 1, 0, 3, 4, 5, 6, 7])
        );
        linked.merge_from(&fo_lib_none);
        assert_eq!(
            linked.color_attachment_locations,
            Some([2, 1, 0, 3, 4, 5, 6, 7]),
            "FO library with None must not clobber FS library's color_attachment_locations"
        );

        let mut fo_lib_some = GraphicsPipelineLibraryPart::default();
        fo_lib_some.flags = sys::VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT;
        fo_lib_some.color_attachment_locations = Some([7, 6, 5, 4, 3, 2, 1, 0]);
        linked.merge_from(&fo_lib_some);
        assert_eq!(
            linked.color_attachment_locations,
            Some([7, 6, 5, 4, 3, 2, 1, 0])
        );
    }

    #[cfg(not(target_os = "android"))]
    #[test]
    fn non_android_sync_fd_export_consumes_temp_fd_and_uses_efd_semaphore() {
        // 1. Export SYNC_FD must consume `temp_fd` first AND restore the permanent payload
        //    untouched (Vulkan §7.4.3 / §7.4.5).
        let sem = SemaphoreState::new_with_export(true);
        sem.signal(); // permanent payload is signaled before temp import
        let imported = unsafe {
            libc::eventfd(
                1,
                libc::EFD_CLOEXEC | libc::EFD_NONBLOCK | libc::EFD_SEMAPHORE,
            )
        };
        assert!(imported >= 0);
        assert!(sem.import_fd(
            imported,
            sys::VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
            true,
        ));
        let exported = sem
            .export_fd(sys::VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT)
            .expect("export SYNC_FD should return imported temp_fd");
        assert_eq!(exported, imported);
        let mut val: u64 = 0;
        let n = unsafe { libc::read(exported, (&mut val as *mut u64).cast(), 8) };
        assert_eq!((n, val), (8, 1));
        unsafe { libc::close(exported) };
        // Permanent payload must still be signaled after exporting the temporary SYNC_FD!
        let perm_exported = sem
            .export_fd(sys::VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT)
            .expect("export SYNC_FD of restored permanent payload should succeed");
        let mut pval: u64 = 0;
        let pn = unsafe { libc::read(perm_exported, (&mut pval as *mut u64).cast(), 8) };
        assert_eq!(
            (pn, pval),
            (8, 1),
            "exporting temporary SYNC_FD must not wipe permanent signaled state"
        );
        unsafe { libc::close(perm_exported) };

        // 2. Lazy `perm_fd` created on export must use `EFD_SEMAPHORE` (one signal per read).
        let sem2 = SemaphoreState::new_with_export(false);
        let dup_fd = sem2
            .export_fd(sys::VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT)
            .expect("lazy OPAQUE_FD export should succeed");
        let two: u64 = 2;
        assert_eq!(
            unsafe { libc::write(dup_fd, (&two as *const u64).cast(), 8) },
            8
        );
        let mut v1: u64 = 0;
        let mut v2: u64 = 0;
        assert_eq!(
            unsafe { libc::read(dup_fd, (&mut v1 as *mut u64).cast(), 8) },
            8
        );
        assert_eq!(
            unsafe { libc::read(dup_fd, (&mut v2 as *mut u64).cast(), 8) },
            8
        );
        assert_eq!((v1, v2), (1, 1), "lazy perm_fd must have EFD_SEMAPHORE");
        unsafe { libc::close(dup_fd) };
    }

    #[test]
    fn wait_semaphores_any_with_invalid_handles_and_host_copy_epoch_and_gipa_filter() {
        // Create an instance WITHOUT `VK_EXT_debug_utils` or `VK_KHR_get_physical_device_properties2`.
        let mut inst: sys::VkInstance = core::ptr::null_mut();
        let ici = sys::VkInstanceCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            ..Default::default()
        };
        assert_eq!(
            unsafe { VrooomDriver::create_instance(&ici, core::ptr::null(), &mut inst) },
            sys::VK_SUCCESS
        );

        // P2-10: Disabled instance extensions return None, while core 1.1+ & device extensions return Some.
        assert!(
            unsafe { vk_icdGetInstanceProcAddr(inst, c"vkCreateDebugUtilsMessengerEXT".as_ptr(),) }
                .is_none(),
            "disabled instance extension proc must return None"
        );
        assert!(
            unsafe { vk_icdGetInstanceProcAddr(inst, c"vkGetPhysicalDeviceFeatures2KHR".as_ptr()) }
                .is_none(),
            "disabled KHR instance extension alias must return None"
        );
        assert!(
            unsafe { vk_icdGetInstanceProcAddr(inst, c"vkGetPhysicalDeviceFeatures2".as_ptr()) }
                .is_some(),
            "core 1.1 proc must remain queryable"
        );
        assert!(
            unsafe { vk_icdGetInstanceProcAddr(inst, c"vkCmdSetPolygonModeEXT".as_ptr()) }
                .is_some(),
            "device extension proc must remain queryable via vkGetInstanceProcAddr"
        );

        // Also verify enabling VK_EXT_debug_utils exposes its entrypoint.
        let ext_name = c"VK_EXT_debug_utils".as_ptr();
        let mut inst_dbg: sys::VkInstance = core::ptr::null_mut();
        let ici_dbg = sys::VkInstanceCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            enabledExtensionCount: 1,
            ppEnabledExtensionNames: &ext_name,
            ..Default::default()
        };
        assert_eq!(
            unsafe { VrooomDriver::create_instance(&ici_dbg, core::ptr::null(), &mut inst_dbg) },
            sys::VK_SUCCESS
        );
        assert!(
            unsafe {
                vk_icdGetInstanceProcAddr(inst_dbg, c"vkCreateDebugUtilsMessengerEXT".as_ptr())
            }
            .is_some(),
            "enabled instance extension proc must return Some"
        );
        unsafe { VrooomDriver::destroy_instance(inst_dbg, core::ptr::null()) };

        // Create device for P1-7 and P1-10 tests.
        let mut pd: sys::VkPhysicalDevice = core::ptr::null_mut();
        let mut pd_cnt = 1u32;
        assert_eq!(
            unsafe { VrooomDriver::enumerate_physical_devices(inst, &mut pd_cnt, &mut pd) },
            sys::VK_SUCCESS
        );
        let q_prio = 1.0f32;
        let qci = sys::VkDeviceQueueCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            queueFamilyIndex: 0,
            queueCount: 1,
            pQueuePriorities: &q_prio,
            ..Default::default()
        };
        let dci = sys::VkDeviceCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            queueCreateInfoCount: 1,
            pQueueCreateInfos: &qci,
            ..Default::default()
        };
        let mut dev: sys::VkDevice = core::ptr::null_mut();
        assert_eq!(
            unsafe { VrooomDriver::create_device(pd, &dci, core::ptr::null(), &mut dev) },
            sys::VK_SUCCESS
        );

        // P1-7: WAIT_ANY with timeout = u64::MAX and invalid semaphore handle must NOT hang.
        let bad_sem = 0x1234_5678usize as sys::VkSemaphore;
        let wait_val = 1u64;
        let wi = sys::VkSemaphoreWaitInfo {
            sType: sys::VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            flags: sys::VK_SEMAPHORE_WAIT_ANY_BIT,
            semaphoreCount: 1,
            pSemaphores: &bad_sem,
            pValues: &wait_val,
            ..Default::default()
        };
        assert_eq!(
            unsafe { VrooomDriver::wait_semaphores(dev, &wi, u64::MAX) },
            sys::VK_ERROR_INITIALIZATION_FAILED
        );

        // P1-10: `vkCopyMemoryToImage` and `vkCopyImageToImage` must bump `graphics_arena.track_epoch`.
        let dev_ref = unsafe { &*(dev as *const VrooomDevice) };
        let mut mem: sys::VkDeviceMemory = core::ptr::null_mut();
        let mai = sys::VkMemoryAllocateInfo {
            sType: sys::VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            allocationSize: 4096,
            memoryTypeIndex: 0,
            ..Default::default()
        };
        assert_eq!(
            unsafe { VrooomDriver::allocate_memory(dev, &mai, core::ptr::null(), &mut mem) },
            sys::VK_SUCCESS
        );
        let mut img_a: sys::VkImage = core::ptr::null_mut();
        let mut img_b: sys::VkImage = core::ptr::null_mut();
        let img_ci = sys::VkImageCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            imageType: sys::VK_IMAGE_TYPE_2D,
            format: sys::VK_FORMAT_D32_SFLOAT,
            extent: sys::VkExtent3D {
                width: 8,
                height: 8,
                depth: 1,
            },
            mipLevels: 1,
            arrayLayers: 1,
            samples: sys::VK_SAMPLE_COUNT_1_BIT,
            tiling: sys::VK_IMAGE_TILING_OPTIMAL,
            usage: sys::VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                | sys::VK_IMAGE_USAGE_HOST_TRANSFER_BIT,
            ..Default::default()
        };
        assert_eq!(
            unsafe { VrooomDriver::create_image(dev, &img_ci, core::ptr::null(), &mut img_a) },
            sys::VK_SUCCESS
        );
        assert_eq!(
            unsafe { VrooomDriver::create_image(dev, &img_ci, core::ptr::null(), &mut img_b) },
            sys::VK_SUCCESS
        );
        assert_eq!(
            unsafe { VrooomDriver::bind_image_memory(dev, img_a, mem, 0) },
            sys::VK_SUCCESS
        );
        assert_eq!(
            unsafe { VrooomDriver::bind_image_memory(dev, img_b, mem, 1024) },
            sys::VK_SUCCESS
        );

        let depth_host = [0.25f32; 64];
        let ep0 = dev_ref.cp_shared.graphics_arena.current_track_epoch();
        let r_m2i = sys::VkMemoryToImageCopy {
            sType: sys::VK_STRUCTURE_TYPE_MEMORY_TO_IMAGE_COPY,
            pHostPointer: depth_host.as_ptr().cast(),
            imageSubresource: sys::VkImageSubresourceLayers {
                aspectMask: sys::VK_IMAGE_ASPECT_DEPTH_BIT,
                mipLevel: 0,
                baseArrayLayer: 0,
                layerCount: 1,
            },
            imageExtent: sys::VkExtent3D {
                width: 8,
                height: 8,
                depth: 1,
            },
            ..Default::default()
        };
        let m2i = sys::VkCopyMemoryToImageInfo {
            sType: sys::VK_STRUCTURE_TYPE_COPY_MEMORY_TO_IMAGE_INFO,
            dstImage: img_a,
            dstImageLayout: sys::VK_IMAGE_LAYOUT_GENERAL,
            regionCount: 1,
            pRegions: &r_m2i,
            ..Default::default()
        };
        assert_eq!(
            unsafe { VrooomDriver::copy_memory_to_image(dev, &m2i) },
            sys::VK_SUCCESS
        );
        let ep1 = dev_ref.cp_shared.graphics_arena.current_track_epoch();
        assert!(ep1 > ep0, "copy_memory_to_image must bump track_epoch");

        let r_i2i = sys::VkImageCopy2 {
            sType: sys::VK_STRUCTURE_TYPE_IMAGE_COPY_2,
            srcSubresource: r_m2i.imageSubresource,
            dstSubresource: r_m2i.imageSubresource,
            extent: r_m2i.imageExtent,
            ..Default::default()
        };
        let i2i = sys::VkCopyImageToImageInfo {
            sType: sys::VK_STRUCTURE_TYPE_COPY_IMAGE_TO_IMAGE_INFO,
            srcImage: img_a,
            srcImageLayout: sys::VK_IMAGE_LAYOUT_GENERAL,
            dstImage: img_b,
            dstImageLayout: sys::VK_IMAGE_LAYOUT_GENERAL,
            regionCount: 1,
            pRegions: &r_i2i,
            ..Default::default()
        };
        assert_eq!(
            unsafe { VrooomDriver::copy_image_to_image(dev, &i2i) },
            sys::VK_SUCCESS
        );
        let ep2 = dev_ref.cp_shared.graphics_arena.current_track_epoch();
        assert!(ep2 > ep1, "copy_image_to_image must bump track_epoch");

        unsafe {
            VrooomDriver::destroy_image(dev, img_b, core::ptr::null());
            VrooomDriver::destroy_image(dev, img_a, core::ptr::null());
            VrooomDriver::free_memory(dev, mem, core::ptr::null());
            VrooomDriver::destroy_device(dev, core::ptr::null());
            VrooomDriver::destroy_instance(inst, core::ptr::null());
        }
    }

    #[test]
    fn point_polygon_mode_applies_depth_bias_before_depth_clamp() {
        // Vulkan §26.9.2 / §26.10: z_ndc = 1.05, poly_bias = -0.1, depthClampEnable = true
        // must clamp AFTER adding bias -> 0.95 (not clamp(1.05) + (-0.1) = 0.90).
        let vp = Viewport {
            x: 0.0,
            y: 0.0,
            width: 64.0,
            height: 64.0,
            min_depth: 0.0,
            max_depth: 1.0,
            negative_one_to_one: false,
        };
        let clip_rect = PixelRect {
            min_x: 0,
            min_y: 0,
            max_x: 64,
            max_y: 64,
        };
        let mut pv = vrooom_rast::ClipVertex::default();
        pv.pos = [0.0, 0.0, 1.05, 1.0];
        pv.point_size = 4.0;
        let mut q = vrooom_rast::expand_clipped_point_vulkan(&pv, &vp, false)
            .expect("unclamped point quad");
        for c in &mut q.corners {
            c[2] += -0.1;
        }
        let opts = vrooom_rast::RasterOptions {
            depth_clamp: true,
            ..Default::default()
        };
        let mut tri = vrooom_rast::TriangleSetup::default();
        let v = &q.endpoint_varyings[0];
        assert!(tri.build_screen_triangle(
            q.corners[0],
            q.corners[1],
            q.corners[2],
            v,
            v,
            v,
            &vp,
            clip_rect,
            0,
            &opts,
            q.is_point,
            true,
            q.point_min_x,
            q.point_min_y,
            q.point_inv_size,
        ));
        let z = tri.z0.clamp(tri.z_clamp_min, tri.z_clamp_max);
        assert!(
            (z - 0.95).abs() < 1e-5,
            "POINT polygon mode must add poly_bias before depth clamp: got {z}, want 0.95"
        );
    }

    #[test]
    fn maintenance9_10_extended_flags_stubs_and_global_priority() {
        let mut inst: sys::VkInstance = core::ptr::null_mut();
        let ici = sys::VkInstanceCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            ..Default::default()
        };
        assert_eq!(
            unsafe { VrooomDriver::create_instance(&ici, core::ptr::null(), &mut inst) },
            sys::VK_SUCCESS
        );
        let mut pd: sys::VkPhysicalDevice = core::ptr::null_mut();
        let mut cnt = 1u32;
        assert_eq!(
            unsafe { VrooomDriver::enumerate_physical_devices(inst, &mut cnt, &mut pd) },
            sys::VK_SUCCESS
        );

        // Maintenance 9: QueueFamilyOwnershipTransferPropertiesKHR reports queue family 0 bitmask.
        let mut ot = sys::VkQueueFamilyOwnershipTransferPropertiesKHR {
            sType: sys::VK_STRUCTURE_TYPE_QUEUE_FAMILY_OWNERSHIP_TRANSFER_PROPERTIES_KHR,
            ..Default::default()
        };
        let mut qfp2 = sys::VkQueueFamilyProperties2 {
            sType: sys::VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2,
            pNext: (&mut ot as *mut sys::VkQueueFamilyOwnershipTransferPropertiesKHR).cast(),
            ..Default::default()
        };
        let mut qcnt = 1u32;
        unsafe {
            VrooomDriver::get_physical_device_queue_family_properties2(pd, &mut qcnt, &mut qfp2)
        };
        assert_eq!(qcnt, 1);
        assert_eq!(ot.optimalImageTransferToQueueFamilies, 1);

        // Maintenance 10: Depth/Stencil copy on compute/transfer queue bits populated on D/S formats.
        let query_fp3 = |fmt: sys::VkFormat| -> u64 {
            let mut fp3 = sys::VkFormatProperties3 {
                sType: sys::VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3,
                ..Default::default()
            };
            let mut fp2 = sys::VkFormatProperties2 {
                sType: sys::VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
                pNext: (&mut fp3 as *mut sys::VkFormatProperties3).cast(),
                ..Default::default()
            };
            unsafe { VrooomDriver::get_physical_device_format_properties2(pd, fmt, &mut fp2) };
            fp3.optimalTilingFeatures
        };
        let d32_f = query_fp3(sys::VK_FORMAT_D32_SFLOAT);
        assert_ne!(
            d32_f & sys::VK_FORMAT_FEATURE_2_DEPTH_COPY_ON_COMPUTE_QUEUE_BIT_KHR,
            0
        );
        assert_ne!(
            d32_f & sys::VK_FORMAT_FEATURE_2_DEPTH_COPY_ON_TRANSFER_QUEUE_BIT_KHR,
            0
        );
        assert_eq!(
            d32_f & sys::VK_FORMAT_FEATURE_2_STENCIL_COPY_ON_COMPUTE_QUEUE_BIT_KHR,
            0
        );
        let d24s8_f = query_fp3(sys::VK_FORMAT_D24_UNORM_S8_UINT);
        assert_ne!(
            d24s8_f & sys::VK_FORMAT_FEATURE_2_DEPTH_COPY_ON_COMPUTE_QUEUE_BIT_KHR,
            0
        );
        assert_ne!(
            d24s8_f & sys::VK_FORMAT_FEATURE_2_STENCIL_COPY_ON_TRANSFER_QUEUE_BIT_KHR,
            0
        );
        let rgba_f = query_fp3(sys::VK_FORMAT_R8G8B8A8_UNORM);
        assert_eq!(
            rgba_f & sys::VK_FORMAT_FEATURE_2_DEPTH_COPY_ON_COMPUTE_QUEUE_BIT_KHR,
            0
        );
        assert_eq!(
            rgba_f & sys::VK_FORMAT_FEATURE_2_STENCIL_COPY_ON_COMPUTE_QUEUE_BIT_KHR,
            0
        );

        // Global priority: invalid priority value rejected with VK_ERROR_NOT_PERMITTED.
        let bad_gp = sys::VkDeviceQueueGlobalPriorityCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO,
            pNext: core::ptr::null(),
            globalPriority: 0xDEAD_BEEF as sys::VkQueueGlobalPriority,
        };
        let prio = 1.0f32;
        let bad_qci = sys::VkDeviceQueueCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            pNext: (&bad_gp as *const sys::VkDeviceQueueGlobalPriorityCreateInfo).cast(),
            queueFamilyIndex: 0,
            queueCount: 1,
            pQueuePriorities: &prio,
            ..Default::default()
        };
        let bad_dci = sys::VkDeviceCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            queueCreateInfoCount: 1,
            pQueueCreateInfos: &bad_qci,
            ..Default::default()
        };
        let mut bad_dev: sys::VkDevice = core::ptr::null_mut();
        assert_eq!(
            unsafe { VrooomDriver::create_device(pd, &bad_dci, core::ptr::null(), &mut bad_dev) },
            sys::VK_ERROR_NOT_PERMITTED
        );

        let mut dev: sys::VkDevice = core::ptr::null_mut();
        let dci = sys::VkDeviceCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            ..Default::default()
        };
        assert_eq!(
            unsafe { VrooomDriver::create_device(pd, &dci, core::ptr::null(), &mut dev) },
            sys::VK_SUCCESS
        );
        let dev_ref = unsafe { &*(dev as *const VrooomDevice) };

        // Core 1.0/1.1 stubs implemented cleanly (no trace_unimplemented).
        let mut commit = 0x1234u64;
        unsafe {
            VrooomDriver::get_device_memory_commitment(dev, core::ptr::null_mut(), &mut commit)
        };
        assert_eq!(commit, 0);
        let mut sparse_cnt = 99u32;
        unsafe {
            VrooomDriver::get_image_sparse_memory_requirements(
                dev,
                core::ptr::null_mut(),
                &mut sparse_cnt,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(sparse_cnt, 0);
        sparse_cnt = 77;
        let smri = sys::VkImageSparseMemoryRequirementsInfo2 {
            sType: sys::VK_STRUCTURE_TYPE_IMAGE_SPARSE_MEMORY_REQUIREMENTS_INFO_2,
            ..Default::default()
        };
        unsafe {
            VrooomDriver::get_image_sparse_memory_requirements2(
                dev,
                &smri,
                &mut sparse_cnt,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(sparse_cnt, 0);

        // Maintenance 5 + Extended flags: 64-bit upper bits preserved on Buffer, Image, ImageView.
        let hi_bit = 1u64 << 40;
        let bu2 = sys::VkBufferUsageFlags2CreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO,
            pNext: core::ptr::null(),
            usage: (sys::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT as u64) | hi_bit,
        };
        let bci = sys::VkBufferCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            pNext: (&bu2 as *const sys::VkBufferUsageFlags2CreateInfo).cast(),
            size: 64,
            ..Default::default()
        };
        let mut buf: sys::VkBuffer = core::ptr::null_mut();
        assert_eq!(
            unsafe { VrooomDriver::create_buffer(dev, &bci, core::ptr::null(), &mut buf) },
            sys::VK_SUCCESS
        );
        let bh = GenHandle::from_raw_handle(buf);
        assert_eq!(
            dev_ref
                .pools
                .buffers
                .lock()
                .unpoisoned()
                .get(bh.slot(), bh.generation())
                .unwrap()
                .usage,
            bu2.usage
        );

        let iu2 = sys::VkImageUsageFlags2CreateInfoKHR {
            sType: sys::VK_STRUCTURE_TYPE_IMAGE_USAGE_FLAGS_2_CREATE_INFO_KHR,
            pNext: core::ptr::null_mut(),
            usage: (sys::VK_IMAGE_USAGE_SAMPLED_BIT as u64) | (1u64 << 37),
        };
        let if2 = sys::VkImageCreateFlags2CreateInfoKHR {
            sType: sys::VK_STRUCTURE_TYPE_IMAGE_CREATE_FLAGS_2_CREATE_INFO_KHR,
            pNext: (&iu2 as *const sys::VkImageUsageFlags2CreateInfoKHR) as *mut c_void,
            flags: 1u64 << 38,
        };
        let img_ci = sys::VkImageCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            pNext: (&if2 as *const sys::VkImageCreateFlags2CreateInfoKHR).cast(),
            imageType: sys::VK_IMAGE_TYPE_2D,
            format: sys::VK_FORMAT_R8G8B8A8_UNORM,
            extent: sys::VkExtent3D {
                width: 4,
                height: 4,
                depth: 1,
            },
            mipLevels: 1,
            arrayLayers: 1,
            samples: sys::VK_SAMPLE_COUNT_1_BIT,
            ..Default::default()
        };
        let mut img: sys::VkImage = core::ptr::null_mut();
        assert_eq!(
            unsafe { VrooomDriver::create_image(dev, &img_ci, core::ptr::null(), &mut img) },
            sys::VK_SUCCESS
        );
        let ih = GenHandle::from_raw_handle(img);
        {
            let g = dev_ref.pools.images.lock().unpoisoned();
            let ist = g.get(ih.slot(), ih.generation()).unwrap();
            assert_eq!(ist.usage, iu2.usage);
            assert_eq!(ist.flags, if2.flags);
        }

        let ivu2 = sys::VkImageViewUsage2CreateInfoKHR {
            sType: sys::VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_2_CREATE_INFO_KHR,
            pNext: core::ptr::null_mut(),
            usage: (sys::VK_IMAGE_USAGE_SAMPLED_BIT as u64) | (1u64 << 39),
        };
        let iv_ci = sys::VkImageViewCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            pNext: (&ivu2 as *const sys::VkImageViewUsage2CreateInfoKHR).cast(),
            image: img,
            viewType: sys::VK_IMAGE_VIEW_TYPE_2D,
            format: sys::VK_FORMAT_R8G8B8A8_UNORM,
            subresourceRange: sys::VkImageSubresourceRange {
                aspectMask: sys::VK_IMAGE_ASPECT_COLOR_BIT,
                baseMipLevel: 0,
                levelCount: 1,
                baseArrayLayer: 0,
                layerCount: 1,
            },
            ..Default::default()
        };
        let mut iv: sys::VkImageView = core::ptr::null_mut();
        assert_eq!(
            unsafe { VrooomDriver::create_image_view(dev, &iv_ci, core::ptr::null(), &mut iv) },
            sys::VK_SUCCESS
        );
        let ivh = GenHandle::from_raw_handle(iv);
        assert_eq!(
            dev_ref
                .pools
                .image_views
                .lock()
                .unpoisoned()
                .get(ivh.slot(), ivh.generation())
                .unwrap()
                .usage,
            ivu2.usage
        );

        // Maintenance 9: VK_QUERY_POOL_CREATE_RESET_BIT_KHR starts queries reset (unavailable, 0).
        let qpci = sys::VkQueryPoolCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            flags: sys::VK_QUERY_POOL_CREATE_RESET_BIT_KHR,
            queryType: sys::VK_QUERY_TYPE_OCCLUSION,
            queryCount: 2,
            ..Default::default()
        };
        let mut qp: sys::VkQueryPool = core::ptr::null_mut();
        assert_eq!(
            unsafe { VrooomDriver::create_query_pool(dev, &qpci, core::ptr::null(), &mut qp) },
            sys::VK_SUCCESS
        );
        let mut qres = [999u64; 2];
        assert_eq!(
            unsafe {
                VrooomDriver::get_query_pool_results(
                    dev,
                    qp,
                    0,
                    2,
                    core::mem::size_of_val(&qres),
                    qres.as_mut_ptr().cast(),
                    8,
                    sys::VK_QUERY_RESULT_64_BIT,
                )
            },
            sys::VK_NOT_READY
        );

        unsafe {
            VrooomDriver::destroy_query_pool(dev, qp, core::ptr::null());
            VrooomDriver::destroy_image_view(dev, iv, core::ptr::null());
            VrooomDriver::destroy_image(dev, img, core::ptr::null());
            VrooomDriver::destroy_buffer(dev, buf, core::ptr::null());
            VrooomDriver::destroy_device(dev, core::ptr::null());
            VrooomDriver::destroy_instance(inst, core::ptr::null());
        }
    }

    #[test]
    fn quick_win_extensions_features_properties_formats_and_sampler_reduction() {
        let inst_ci = sys::VkInstanceCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            ..Default::default()
        };
        let mut inst: sys::VkInstance = core::ptr::null_mut();
        assert_eq!(
            unsafe { VrooomDriver::create_instance(&inst_ci, core::ptr::null(), &mut inst) },
            sys::VK_SUCCESS
        );
        let mut pd_count = 1u32;
        let mut pd: sys::VkPhysicalDevice = core::ptr::null_mut();
        assert_eq!(
            unsafe { VrooomDriver::enumerate_physical_devices(inst, &mut pd_count, &mut pd) },
            sys::VK_SUCCESS
        );

        // Query all 4 new feature structs + Vulkan 1.2 samplerFilterMinmax.
        let mut rt_pos = sys::VkPhysicalDeviceRayTracingPositionFetchFeaturesKHR {
            sType: sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_POSITION_FETCH_FEATURES_KHR,
            ..Default::default()
        };
        let mut unused_att = sys::VkPhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT {
            sType: sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_FEATURES_EXT,
            pNext: (&mut rt_pos as *mut sys::VkPhysicalDeviceRayTracingPositionFetchFeaturesKHR).cast(),
            ..Default::default()
        };
        let mut fb_layout = sys::VkPhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT {
            sType:
                sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_FEATURES_EXT,
            pNext: (&mut unused_att
                as *mut sys::VkPhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT)
                .cast(),
            ..Default::default()
        };
        let mut fb_dyn = sys::VkPhysicalDeviceAttachmentFeedbackLoopDynamicStateFeaturesEXT {
            sType: sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ATTACHMENT_FEEDBACK_LOOP_DYNAMIC_STATE_FEATURES_EXT,
            pNext: (&mut fb_layout as *mut sys::VkPhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT).cast(),
            ..Default::default()
        };
        let mut f12 = sys::VkPhysicalDeviceVulkan12Features {
            sType: sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
            pNext: (&mut fb_dyn
                as *mut sys::VkPhysicalDeviceAttachmentFeedbackLoopDynamicStateFeaturesEXT)
                .cast(),
            ..Default::default()
        };
        let mut f2 = sys::VkPhysicalDeviceFeatures2 {
            sType: sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            pNext: (&mut f12 as *mut sys::VkPhysicalDeviceVulkan12Features).cast(),
            ..Default::default()
        };
        unsafe { VrooomDriver::get_physical_device_features2(pd, &mut f2) };
        assert_eq!(rt_pos.rayTracingPositionFetch, sys::VK_TRUE);
        assert_eq!(unused_att.dynamicRenderingUnusedAttachments, sys::VK_TRUE);
        assert_eq!(fb_layout.attachmentFeedbackLoopLayout, sys::VK_TRUE);
        assert_eq!(fb_dyn.attachmentFeedbackLoopDynamicState, sys::VK_TRUE);
        assert_eq!(f12.samplerFilterMinmax, sys::VK_TRUE);

        // Query Vulkan 1.2 + standalone sampler filter minmax properties.
        let mut mm_props = sys::VkPhysicalDeviceSamplerFilterMinmaxProperties {
            sType: sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_FILTER_MINMAX_PROPERTIES,
            ..Default::default()
        };
        let mut p12 = sys::VkPhysicalDeviceVulkan12Properties {
            sType: sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES,
            pNext: (&mut mm_props as *mut sys::VkPhysicalDeviceSamplerFilterMinmaxProperties)
                .cast(),
            ..Default::default()
        };
        let mut p2 = sys::VkPhysicalDeviceProperties2 {
            sType: sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            pNext: (&mut p12 as *mut sys::VkPhysicalDeviceVulkan12Properties).cast(),
            ..Default::default()
        };
        unsafe { VrooomDriver::get_physical_device_properties2(pd, &mut p2) };
        assert_eq!(p12.filterMinmaxSingleComponentFormats, sys::VK_TRUE);
        assert_eq!(p12.filterMinmaxImageComponentMapping, sys::VK_TRUE);
        assert_eq!(mm_props.filterMinmaxSingleComponentFormats, sys::VK_TRUE);
        assert_eq!(mm_props.filterMinmaxImageComponentMapping, sys::VK_TRUE);

        // Verify mandatory CTS formats advertise VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_MINMAX_BIT
        // while integer, stencil-only, and YCbCr formats omit it.
        let mandatory_minmax = [
            sys::VK_FORMAT_R8_UNORM,
            sys::VK_FORMAT_R8_SNORM,
            sys::VK_FORMAT_R16_UNORM,
            sys::VK_FORMAT_R16_SNORM,
            sys::VK_FORMAT_R16_SFLOAT,
            sys::VK_FORMAT_R32_SFLOAT,
            sys::VK_FORMAT_D16_UNORM,
            sys::VK_FORMAT_X8_D24_UNORM_PACK32,
            sys::VK_FORMAT_D32_SFLOAT,
            sys::VK_FORMAT_D16_UNORM_S8_UINT,
            sys::VK_FORMAT_D24_UNORM_S8_UINT,
            sys::VK_FORMAT_D32_SFLOAT_S8_UINT,
            sys::VK_FORMAT_R8G8B8A8_UNORM,
            sys::VK_FORMAT_BC1_RGBA_UNORM_BLOCK,
        ];
        for fmt in mandatory_minmax {
            let mut fp2 = sys::VkFormatProperties2 {
                sType: sys::VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
                ..Default::default()
            };
            unsafe { VrooomDriver::get_physical_device_format_properties2(pd, fmt, &mut fp2) };
            assert_ne!(
                fp2.formatProperties.optimalTilingFeatures
                    & sys::VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_MINMAX_BIT,
                0,
                "format {fmt} missing SAMPLED_IMAGE_FILTER_MINMAX_BIT"
            );
        }
        for fmt in [
            sys::VK_FORMAT_R32_UINT,
            sys::VK_FORMAT_R8G8B8A8_SINT,
            sys::VK_FORMAT_S8_UINT,
            sys::VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
        ] {
            let mut fp2 = sys::VkFormatProperties2 {
                sType: sys::VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
                ..Default::default()
            };
            unsafe { VrooomDriver::get_physical_device_format_properties2(pd, fmt, &mut fp2) };
            assert_eq!(
                fp2.formatProperties.optimalTilingFeatures
                    & sys::VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_MINMAX_BIT,
                0,
                "format {fmt} must not advertise SAMPLED_IMAGE_FILTER_MINMAX_BIT"
            );
        }

        // Create device with all 4 new feature structs enabled and verify VkSampler reductionMode.
        let prio = 1.0f32;
        let qci = sys::VkDeviceQueueCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            queueFamilyIndex: 0,
            queueCount: 1,
            pQueuePriorities: &prio,
            ..Default::default()
        };
        let dci = sys::VkDeviceCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            pNext: (&f12 as *const sys::VkPhysicalDeviceVulkan12Features).cast(),
            queueCreateInfoCount: 1,
            pQueueCreateInfos: &qci,
            ..Default::default()
        };
        let mut dev: sys::VkDevice = core::ptr::null_mut();
        assert_eq!(
            unsafe { VrooomDriver::create_device(pd, &dci, core::ptr::null(), &mut dev) },
            sys::VK_SUCCESS
        );
        let dev_ref = unsafe { &*(dev as *const VrooomDevice) };
        for &(vk_mode, expected_u8) in &[
            (
                sys::VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE,
                vrooom_jit::SAMPLER_REDUCTION_WEIGHTED_AVERAGE,
            ),
            (
                sys::VK_SAMPLER_REDUCTION_MODE_MIN,
                vrooom_jit::SAMPLER_REDUCTION_MIN,
            ),
            (
                sys::VK_SAMPLER_REDUCTION_MODE_MAX,
                vrooom_jit::SAMPLER_REDUCTION_MAX,
            ),
        ] {
            let rm_ci = sys::VkSamplerReductionModeCreateInfo {
                sType: sys::VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO,
                reductionMode: vk_mode,
                ..Default::default()
            };
            let sci = sys::VkSamplerCreateInfo {
                sType: sys::VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
                pNext: (&rm_ci as *const sys::VkSamplerReductionModeCreateInfo).cast(),
                magFilter: sys::VK_FILTER_LINEAR,
                minFilter: sys::VK_FILTER_LINEAR,
                ..Default::default()
            };
            let mut samp: sys::VkSampler = core::ptr::null_mut();
            assert_eq!(
                unsafe { VrooomDriver::create_sampler(dev, &sci, core::ptr::null(), &mut samp) },
                sys::VK_SUCCESS
            );
            let sh = GenHandle::from_raw_handle(samp);
            let got = dev_ref
                .pools
                .samplers
                .lock()
                .unpoisoned()
                .get(sh.slot(), sh.generation())
                .unwrap()
                .0
                .reduction_mode;
            assert_eq!(got, expected_u8);
            unsafe { VrooomDriver::destroy_sampler(dev, samp, core::ptr::null()) };
        }

        assert!(HOST_IMAGE_COPY_LAYOUTS
            .contains(&sys::VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT));

        unsafe {
            VrooomDriver::destroy_device(dev, core::ptr::null());
            VrooomDriver::destroy_instance(inst, core::ptr::null());
        }
    }
}
