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
//! - [`wsi`], [`android`], [`sync_file`], [`perfetto`], [`pipeline_bin`], [`stats`].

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

use core::ffi::{c_char, c_void, CStr};
use core::sync::atomic::{AtomicU32, Ordering};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use depth_stencil::StencilFaceState;
use entry::*;
use device::{
    execute_as_cmd_job, resolve_as_ptr_size, resolve_as_ptr_size_lockfree,
    resolve_as_ptr_size_with_bufs, vk_cull_mode_to_rast, vk_front_face_to_rast,
    AccelerationStructureState, AsBuildEntry, AsCmdJob, BufferState, CommandPoolState,
    DeferredOperationState, DescriptorPoolState, DescriptorSetLayoutState, DescriptorSetSlot,
    DescriptorSetState, DescriptorUpdateTemplateState, DeviceMemoryReportCallback,
    DeviceMemoryState, EventState,
    FenceState, PipelineBinaryState, PipelineCacheState, PipelineLayoutState, PipelineState,
    PrivateDataSlotState, QueryPoolState, SamplerState, SamplerYcbcrConversionState,
    SemaphoreState, ShaderModuleState,
    SubmitPacket, VrooomCommandBuffer, VrooomDevice, VrooomQueue, MAX_INLINE_UBO_SLAB_BYTES,
    SUBMIT_INLINE_CMDS,
};
use graphics::{
    BufferViewState, ColorBlendState, DescriptorSetExtStorage, FramebufferState,
    GraphicsPipelineLibraryPart, GraphicsPipelineState, ImageState, ImageViewState, RawStageDesc,
    RenderPassState, SubpassState,
    VertexAttrDesc, VertexBindingDesc, DYN_BLEND_CONSTANTS, DYN_CULL_MODE, DYN_DEPTH_BIAS, DYN_DEPTH_BIAS_ENABLE,
    DYN_DEPTH_COMPARE_OP, DYN_DEPTH_TEST_ENABLE, DYN_DEPTH_WRITE_ENABLE, DYN_DEPTH_BOUNDS,
    DYN_DEPTH_BOUNDS_TEST_ENABLE, DYN_FRONT_FACE, DYN_LINE_STIPPLE, DYN_LINE_STIPPLE_ENABLE_EXT,
    DYN_LINE_WIDTH, DYN_LOGIC_OP_EXT,
    DYN_PATCH_CONTROL_POINTS_EXT, DYN_PRIMITIVE_RESTART_ENABLE, DYN_PRIMITIVE_TOPOLOGY,
    DYN_RASTERIZER_DISCARD_ENABLE, DYN_SAMPLE_LOCATIONS_EXT, DYN_SCISSOR,
    DYN_SCISSOR_WITH_COUNT, DYN_STENCIL_COMPARE_MASK, DYN_STENCIL_OP, DYN_STENCIL_REFERENCE,
    DYN_STENCIL_TEST_ENABLE, DYN_STENCIL_WRITE_MASK, DYN_VERTEX_INPUT_BINDING_STRIDE,
    DYN_VERTEX_INPUT_EXT, DYN_VIEWPORT, DYN_VIEWPORT_WITH_COUNT, MAX_COLOR_ATTACHMENTS,
    MAX_VIEWPORTS,
};
use wsi::SwapchainState;
use vrooom_cmd::{
    ClearAttachmentEntry, CmdAsJobPayload, CmdBeginRenderPassPayload, CmdBeginRenderingPayload,
    CmdBindDescriptorSetsPayload, CmdBindIndexBuffer3Payload, CmdBindIndexBufferPayload,
    CmdBindPipelinePayload, CmdBindTransformFeedbackBuffersPayload, CmdBindVertexBuffers2Payload,
    CmdBindVertexBuffers3Payload, CmdBindVertexBuffersPayload, CmdBlitImagePayload,
    CmdClearAttachmentsPayload, CmdClearColorImagePayload, CmdClearDepthStencilImagePayload,
    CmdCopyBufferPayload, CmdCopyBufferToImagePayload, CmdCopyImagePayload,
    CmdCopyImageToBufferPayload, CmdCopyMemoryImagePayload, CmdCopyMemoryPayload,
    CmdCopyQueryPoolResultsPayload, CmdCopyQueryPoolResultsToMemoryPayload,
    CmdDebugUtilsLabelPayload, CmdDispatchBasePayload,
    CmdDispatchIndirect2Payload, CmdDispatchIndirectPayload, CmdDispatchPayload,
    CmdDrawIndexedPayload, CmdDrawIndirect2Payload, CmdDrawIndirectByteCountPayload,
    CmdDrawIndirectCount2Payload, CmdDrawIndirectCountPayload, CmdDrawIndirectPayload,
    CmdDrawPayload, CmdEventPayload, CmdExecuteCommandsPayload, CmdFillBufferPayload,
    CmdFillMemoryPayload, CmdPipelineBarrierPayload, CmdPushConstantsPayload,
    CmdPushDescriptorSetHeader, CmdQueryPayload, CmdResolveImagePayload, CmdSetDepthBiasPayload,
    CmdSetDepthBoundsPayload, CmdSetLineStipplePayload, CmdSetRenderingAttachmentLocationsPayload,
    CmdSetSampleLocationsPayload, CmdSetScissorPayload, CmdSetStencilFaceValPayload,
    CmdSetStencilOpPayload, CmdSetVertexInputPayload, CmdSetViewportPayload,
    CmdTransformFeedbackCounterPayload, CmdUpdateBufferHeader, CmdUpdateMemoryHeader,
    CmdWaitEventsPayload, DynVertexAttr, DynVertexBinding, PushDescriptorWriteEntry, TokenChunk,
};
use vrooom_jit::{
    astc, bc, compile_compute_shader_in_arena, compile_fragment_shader_in_arena,
    compile_geometry_shader_in_arena, compile_vertex_shader_in_arena, etc2, ycbcr, CompileError,
    DescriptorBufferBinding, DescriptorImageBinding, DescriptorSamplerBinding,
    MAX_BINDINGS_PER_SET, MAX_DESCRIPTOR_SETS, MAX_PUSH_CONSTANT_BYTES,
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
    write_vk_string, DispatchableHeader,
    GenHandle,
};

/// Highest Vulkan API version advertised by VROOOM.
pub const VROOOM_API_VERSION: u32 = vk_make_api_version(0, 1, 4, dispatch::VK_HEADER_VERSION);
pub const VROOOM_DRIVER_VERSION: u32 = vk_make_api_version(0, 0, 1, 0);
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
    #[cfg(not(target_os = "android"))]
    "VK_KHR_wayland_surface",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_xcb_surface",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_xlib_surface",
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
    "VK_EXT_primitive_topology_list_restart",
    "VK_EXT_4444_formats",
    "VK_EXT_depth_clip_control",
    "VK_EXT_custom_border_color",
    "VK_EXT_border_color_swizzle",
    "VK_EXT_extended_dynamic_state",
    "VK_EXT_extended_dynamic_state2",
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
    "VK_EXT_host_image_copy",
    "VK_EXT_subgroup_size_control",
    "VK_EXT_image_robustness",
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
    "VK_KHR_device_fault",
    "VK_EXT_device_fault",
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
    "VK_EXT_hdr_metadata",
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
    "VK_EXT_present_timing",
    #[cfg(not(target_os = "android"))]
    "VK_GOOGLE_display_timing",
    "VK_KHR_shader_integer_dot_product",
    "VK_KHR_shader_expect_assume",
    "VK_KHR_shader_float_controls2",
    "VK_KHR_shader_subgroup_rotate",
    "VK_KHR_shader_maximal_reconvergence",
    "VK_KHR_shader_subgroup_uniform_control_flow",
    "VK_KHR_shader_quad_control",
    "VK_KHR_compute_shader_derivatives",
    "VK_KHR_workgroup_memory_explicit_layout",
    "VK_KHR_variable_pointers",
    "VK_KHR_multiview",
    "VK_KHR_device_address_commands",
    "VK_EXT_transform_feedback",
    "VK_EXT_descriptor_indexing",
    "VK_KHR_deferred_host_operations",
    "VK_KHR_acceleration_structure",
    "VK_KHR_ray_query",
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
    sys::VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
];

fn is_supported_extension(name: &str) -> bool {
    INSTANCE_EXTENSIONS.contains(&name) || DEVICE_EXTENSIONS.contains(&name)
}

// ============================================================================
// Dispatchable Instance / PhysicalDevice & WSI Surface Union
// ============================================================================

#[repr(C)]
pub struct VrooomPhysicalDevice {
    header: DispatchableHeader,
    instance: *mut VrooomInstance,
    wave_width: WaveWidth,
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

#[cfg(not(target_os = "android"))]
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

#[cfg(not(target_os = "android"))]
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
    _instance: sys::VkInstance,
    p_name: *const c_char,
) -> sys::PFN_vkVoidFunction {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if p_name.is_null() {
            return None;
        }
        let Ok(name) = CStr::from_ptr(p_name).to_str() else {
            return None;
        };
        #[cfg(not(target_os = "android"))]
        if name == "vkGetPhysicalDeviceXlibPresentationSupportKHR"
            && is_supported_extension(wsi::VK_KHR_XLIB_SURFACE_EXTENSION_NAME)
        {
            return core::mem::transmute::<*const c_void, sys::PFN_vkVoidFunction>(
                trampoline_vk_get_physical_device_xlib_presentation_support_khr as *const c_void,
            );
        }
        dispatch::lookup_physical_device_proc::<VrooomDriver>(
            name,
            VROOOM_API_VERSION,
            is_supported_extension,
        )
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
            #[cfg(target_os = "android")]
            if let Some(f) = android::lookup_android_instance_proc(name)
                .or_else(|| android::lookup_android_device_proc(name, is_supported_extension))
            {
                return Some(f);
            }
            #[cfg(not(target_os = "android"))]
            if is_supported_extension(wsi::VK_KHR_XLIB_SURFACE_EXTENSION_NAME) {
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
            dispatch::lookup_instance_proc::<VrooomDriver>(
                name,
                VROOOM_API_VERSION,
                is_supported_extension,
            )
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
    get_device_fault_reports_khr,
    get_device_fault_debug_info_khr,
    get_device_fault_info_ext,
    destroy_pipeline,
    get_pipeline_executable_properties_khr,
    get_pipeline_executable_statistics_khr,
    get_pipeline_executable_internal_representations_khr,
    create_command_pool,
    destroy_command_pool,
    reset_command_pool,
    allocate_command_buffers,
    free_command_buffers,
    reset_command_buffer,
    begin_command_buffer,
    end_command_buffer,
    cmd_bind_pipeline,
    cmd_bind_descriptor_sets,
    cmd_push_constants,
    cmd_bind_descriptor_sets2,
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
    cmd_set_depth_bias_enable,
    cmd_set_primitive_restart_enable,
    cmd_set_depth_bounds,
    cmd_set_depth_bounds_test_enable,
    cmd_set_logic_op_ext,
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
    set_hdr_metadata_ext,
    wait_for_present_khr,
    wait_for_present2_khr,
    get_refresh_cycle_duration_google,
    get_past_presentation_timing_google,
    set_swapchain_present_timing_queue_size_ext,
    get_swapchain_timing_properties_ext,
    get_swapchain_time_domain_properties_ext,
    get_past_presentation_timing_ext,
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
mod tests {
    use super::*;

    #[test]
    fn explicit_layout_sets_luma_stride_of_multiplane_image() {
        let mut info: sys::VkImageCreateInfo = unsafe { core::mem::zeroed() };
        info.imageType = sys::VK_IMAGE_TYPE_2D;
        info.format = sys::VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
        info.extent = sys::VkExtent3D { width: 64, height: 32, depth: 1 };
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
        apply_drm_modifier_explicit_layout(&mut img, &[plane(4096, 256), plane(12288, 256)]);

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
            ici.extent = sys::VkExtent3D { width: 24, height: 24, depth: 1 };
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
            try_view(sys::VK_FORMAT_ASTC_12x12_UNORM_BLOCK, sys::VK_FORMAT_ASTC_4x4_SRGB_BLOCK),
            sys::VK_SUCCESS
        );
        assert_ne!(
            try_view(sys::VK_FORMAT_BC7_UNORM_BLOCK, sys::VK_FORMAT_ASTC_4x4_UNORM_BLOCK),
            sys::VK_SUCCESS
        );
        assert_ne!(
            try_view(sys::VK_FORMAT_G8B8G8R8_422_UNORM, sys::VK_FORMAT_R8G8B8A8_UNORM),
            sys::VK_SUCCESS
        );
        assert_ne!(
            try_view(sys::VK_FORMAT_R8G8B8A8_UNORM, sys::VK_FORMAT_G8B8G8R8_422_UNORM),
            sys::VK_SUCCESS
        );

        // Must allow same-block-size ASTC UNORM<->SRGB and block-texel linear view!
        assert_eq!(
            try_view(sys::VK_FORMAT_ASTC_4x4_UNORM_BLOCK, sys::VK_FORMAT_ASTC_4x4_SRGB_BLOCK),
            sys::VK_SUCCESS
        );
        assert_eq!(
            try_view(sys::VK_FORMAT_ASTC_12x12_UNORM_BLOCK, sys::VK_FORMAT_R32G32B32A32_UINT),
            sys::VK_SUCCESS
        );

        unsafe {
            VrooomDriver::destroy_device(dev, core::ptr::null());
            VrooomDriver::destroy_instance(dev_inst, core::ptr::null());
        }
    }
}
