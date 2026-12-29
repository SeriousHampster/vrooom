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

//! Feature bits VROOOM reports, checked across the per-feature structs, the
//! `VkPhysicalDeviceVulkan1{1,2,3,4}Features` aggregates and the enumerated
//! device extensions. The compat layer is checked against the driver by
//! `tests/feature_coherence_smoke.c`.

use super::*;
use core::mem::{offset_of, size_of};

/// Larger than any feature struct, and aligned for all of them.
type Scratch = [u64; 64];

struct FeatureStruct {
    s_type: sys::VkStructureType,
    /// Part of Vulkan <= 1.4, so it can be reported without its extension.
    in_core: bool,
    /// The ICD lists these extensions only off Android but reports their
    /// feature bits on every target. Whether the Android platform loader
    /// relies on that is not settled here, so Android skips the check.
    android_wsi: bool,
    extensions: &'static [&'static str],
}

const fn core_struct(
    s_type: sys::VkStructureType,
    extensions: &'static [&'static str],
) -> FeatureStruct {
    FeatureStruct {
        s_type,
        in_core: true,
        android_wsi: false,
        extensions,
    }
}

const fn ext_struct(
    s_type: sys::VkStructureType,
    extensions: &'static [&'static str],
) -> FeatureStruct {
    FeatureStruct {
        s_type,
        in_core: false,
        android_wsi: false,
        extensions,
    }
}

const fn wsi_struct(
    s_type: sys::VkStructureType,
    extensions: &'static [&'static str],
) -> FeatureStruct {
    FeatureStruct {
        s_type,
        in_core: false,
        android_wsi: true,
        extensions,
    }
}

/// Every struct `fill_feature_struct_node` answers, with its extension(s).
#[rustfmt::skip]
const FEATURE_STRUCTS: &[FeatureStruct] = &[
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES, &["VK_KHR_synchronization2"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES, &["VK_KHR_dynamic_rendering"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES, &["VK_KHR_buffer_device_address"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES, &["VK_KHR_8bit_storage"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES, &["VK_KHR_16bit_storage"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES, &["VK_KHR_shader_float16_int8"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES, &["VK_KHR_shader_draw_parameters"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES, &["VK_KHR_shader_atomic_int64"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT, &["VK_EXT_shader_atomic_float"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES, &["VK_EXT_scalar_block_layout"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES, &["VK_KHR_uniform_buffer_standard_layout"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES, &["VK_KHR_shader_subgroup_extended_types"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES, &["VK_EXT_host_query_reset"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES, &["VK_EXT_shader_demote_to_helper_invocation"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_TERMINATE_INVOCATION_FEATURES, &["VK_KHR_shader_terminate_invocation"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES, &["VK_KHR_maintenance4"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT, &["VK_EXT_provoking_vertex"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT, &["VK_EXT_transform_feedback"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES, &["VK_KHR_multiview"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_ADDRESS_COMMANDS_FEATURES_KHR, &["VK_KHR_device_address_commands"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_FEATURES, &[]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES, &["VK_KHR_sampler_ycbcr_conversion"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VARIABLE_POINTERS_FEATURES, &["VK_KHR_variable_pointers"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES, &["VK_EXT_descriptor_indexing"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT, &["VK_EXT_mutable_descriptor_type"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT, &["VK_EXT_descriptor_buffer"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES, &["VK_KHR_imageless_framebuffer"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES, &["VK_KHR_separate_depth_stencil_layouts"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES, &["VK_KHR_timeline_semaphore"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES, &["VK_KHR_vulkan_memory_model"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES, &["VK_EXT_image_robustness"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_KHR, &["VK_EXT_robustness2", "VK_KHR_robustness2"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES, &["VK_EXT_inline_uniform_block"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES, &["VK_EXT_pipeline_creation_cache_control"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES, &["VK_EXT_private_data"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES, &["VK_KHR_shader_integer_dot_product"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES, &["VK_EXT_subgroup_size_control"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, &["VK_KHR_acceleration_structure"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR, &["VK_KHR_ray_query"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXTURE_COMPRESSION_ASTC_HDR_FEATURES, &["VK_EXT_texture_compression_astc_hdr"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES, &["VK_KHR_zero_initialize_workgroup_memory"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES, &["VK_KHR_dynamic_rendering_local_read"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GLOBAL_PRIORITY_QUERY_FEATURES, &["VK_KHR_global_priority", "VK_EXT_global_priority_query"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES, &["VK_KHR_index_type_uint8", "VK_EXT_index_type_uint8"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_FEATURES_EXT, &["VK_EXT_multi_draw"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT, &["VK_EXT_primitive_topology_list_restart"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_4444_FORMATS_FEATURES_EXT, &["VK_EXT_4444_formats"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT, &["VK_EXT_depth_clip_control"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT, &["VK_EXT_custom_border_color"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BORDER_COLOR_SWIZZLE_FEATURES_EXT, &["VK_EXT_border_color_swizzle"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT, &["VK_EXT_extended_dynamic_state"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT, &["VK_EXT_extended_dynamic_state2"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT, &["VK_EXT_extended_dynamic_state3"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT, &["VK_EXT_color_write_enable"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT, &["VK_EXT_vertex_input_dynamic_state"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR, &["VK_KHR_pipeline_executable_properties"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT, &["VK_EXT_image_2d_view_of_3d"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES, &["VK_KHR_line_rasterization", "VK_EXT_line_rasterization"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES, &["VK_KHR_maintenance5"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES, &["VK_KHR_maintenance6"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_FEATURES, &["VK_EXT_pipeline_robustness"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_PROTECTED_ACCESS_FEATURES, &["VK_EXT_pipeline_protected_access"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVES_GENERATED_QUERY_FEATURES_EXT, &["VK_EXT_primitives_generated_query"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_FEATURES_KHR, &["VK_KHR_maintenance7"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_8_FEATURES_KHR, &["VK_KHR_maintenance8"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_9_FEATURES_KHR, &["VK_KHR_maintenance9"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_10_FEATURES_KHR, &["VK_KHR_maintenance10"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_11_FEATURES_KHR, &["VK_KHR_maintenance11"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_FLAGS_FEATURES_KHR, &["VK_KHR_extended_flags"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT, &["VK_EXT_graphics_pipeline_library"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR, &["VK_KHR_pipeline_binary"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_KHR, &["VK_KHR_device_fault"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT, &["VK_EXT_device_fault"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_MEMORY_REPORT_FEATURES_EXT, &["VK_EXT_device_memory_report"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ADDRESS_BINDING_REPORT_FEATURES_EXT, &["VK_EXT_device_address_binding_report"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_COMPRESSION_CONTROL_FEATURES_EXT, &["VK_EXT_image_compression_control"]),
    wsi_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_COMPRESSION_CONTROL_SWAPCHAIN_FEATURES_EXT, &["VK_EXT_image_compression_control_swapchain"]),
    wsi_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SWAPCHAIN_MAINTENANCE_1_FEATURES_KHR, &["VK_KHR_swapchain_maintenance1", "VK_EXT_swapchain_maintenance1"]),
    wsi_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_MODE_FIFO_LATEST_READY_FEATURES_KHR, &["VK_KHR_present_mode_fifo_latest_ready", "VK_EXT_present_mode_fifo_latest_ready"]),
    wsi_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR, &["VK_KHR_present_id"]),
    wsi_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_2_FEATURES_KHR, &["VK_KHR_present_id2"]),
    wsi_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR, &["VK_KHR_present_wait"]),
    wsi_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_2_FEATURES_KHR, &["VK_KHR_present_wait2"]),
    #[cfg(not(target_os = "android"))]
    wsi_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_TIMING_FEATURES_EXT, &["VK_EXT_present_timing"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES, &["VK_KHR_shader_expect_assume"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR, &["VK_KHR_shader_clock"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES, &["VK_KHR_shader_float_controls2"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES, &["VK_KHR_shader_subgroup_rotate"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR, &["VK_KHR_shader_maximal_reconvergence"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_FEATURES_KHR, &["VK_KHR_shader_subgroup_uniform_control_flow"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_QUAD_CONTROL_FEATURES_KHR, &["VK_KHR_shader_quad_control"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR, &["VK_KHR_compute_shader_derivatives"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR, &["VK_KHR_workgroup_memory_explicit_layout"]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_UNTYPED_POINTERS_FEATURES_KHR, &["VK_KHR_shader_untyped_pointers"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES, &["VK_KHR_vertex_attribute_divisor", "VK_EXT_vertex_attribute_divisor"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &[]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &[]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RELAXED_LINE_RASTERIZATION_FEATURES_IMG, &["VK_IMG_relaxed_line_rasterization"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_FEATURES, &["VK_EXT_host_image_copy"]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &[]),
    core_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES, &[]),
    ext_struct(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_FORMAT_RESOLVE_FEATURES_ANDROID, &["VK_ANDROID_external_format_resolve"]),
];

/// Listed device extensions that add no feature struct of their own.
#[rustfmt::skip]
const NO_FEATURE_STRUCT: &[&str] = &[
    "VK_KHR_swapchain", "VK_KHR_incremental_present", "VK_KHR_external_memory",
    "VK_KHR_external_memory_fd", "VK_EXT_external_memory_dma_buf",
    "VK_EXT_image_drm_format_modifier", "VK_KHR_external_semaphore", "VK_KHR_external_semaphore_fd",
    "VK_EXT_sample_locations", "VK_KHR_image_format_list", "VK_KHR_create_renderpass2",
    "VK_KHR_depth_stencil_resolve", "VK_KHR_driver_properties", "VK_KHR_maintenance1",
    "VK_KHR_maintenance2", "VK_KHR_maintenance3", "VK_KHR_dedicated_allocation",
    "VK_KHR_get_memory_requirements2", "VK_KHR_bind_memory2", "VK_KHR_storage_buffer_storage_class",
    "VK_KHR_shader_float_controls", "VK_KHR_spirv_1_4", "VK_KHR_format_feature_flags2",
    "VK_KHR_copy_commands2", "VK_KHR_draw_indirect_count", "VK_KHR_sampler_mirror_clamp_to_edge",
    "VK_EXT_shader_stencil_export", "VK_KHR_calibrated_timestamps", "VK_EXT_calibrated_timestamps",
    "VK_KHR_map_memory2", "VK_KHR_load_store_op_none", "VK_EXT_load_store_op_none",
    "VK_KHR_descriptor_update_template", "VK_EXT_separate_stencil_usage",
    "VK_KHR_relaxed_block_layout", "VK_KHR_device_group", "VK_EXT_queue_family_foreign",
    "VK_EXT_external_memory_acquire_unmodified", "VK_EXT_pipeline_creation_feedback",
    "VK_EXT_global_priority", "VK_KHR_push_descriptor", "VK_KHR_pipeline_library",
    "VK_EXT_memory_budget", "VK_KHR_external_fence", "VK_KHR_external_fence_fd",
    "VK_KHR_swapchain_mutable_format", "VK_GOOGLE_display_timing",
    "VK_EXT_shader_viewport_index_layer", "VK_KHR_deferred_host_operations",
    "VK_ANDROID_native_buffer", "VK_ANDROID_external_memory_android_hardware_buffer",
];

/// The `VkBool32` members VROOOM reports for `s_type`, if it answers it.
fn reported_bools(s_type: sys::VkStructureType) -> Option<Vec<sys::VkBool32>> {
    let mut scratch: Scratch = [0; 64];
    let node = scratch.as_mut_ptr().cast::<sys::VkBaseOutStructure>();
    unsafe {
        (*node).sType = s_type;
        let end = fill_feature_struct_node(node)?;
        let start = size_of::<sys::VkBaseOutStructure>();
        let bools = node.cast::<u8>().add(start).cast::<sys::VkBool32>();
        let count = (end - start) / size_of::<sys::VkBool32>();
        Some(core::slice::from_raw_parts(bools, count).to_vec())
    }
}

fn query<T>(s_type: sys::VkStructureType) -> T {
    assert!(size_of::<T>() <= size_of::<Scratch>());
    let mut out: T = unsafe { core::mem::zeroed() };
    let node = core::ptr::from_mut(&mut out).cast::<sys::VkBaseOutStructure>();
    unsafe {
        (*node).sType = s_type;
        assert!(
            fill_feature_struct_node(node).is_some(),
            "sType {s_type} is not answered"
        );
    }
    out
}

/// Asserts that `$core` and the per-feature struct `$ty` agree on each field.
macro_rules! mirrors {
    ($covered:ident, $core:ident, $ty:ident, $s_type:ident, [$($field:ident),+]) => {{
        let single: sys::$ty = query(sys::$s_type);
        $(
            assert_eq!(
                $core.$field,
                single.$field,
                "{} differs between {} and the Vulkan 1.x struct",
                stringify!($field),
                stringify!($ty),
            );
            $covered.push(offset_of_in(&$core, &$core.$field));
        )+
    }};
}

/// A bit with no per-feature struct: listing its extension requires the bit.
macro_rules! core_only {
    ($covered:ident, $core:ident, $ty:ident, $field:ident, $extension:expr) => {{
        let extension: Option<&str> = $extension;
        if let Some(name) = extension.filter(|name| DEVICE_EXTENSIONS.contains(name)) {
            assert_eq!(
                $core.$field,
                sys::VK_TRUE,
                "{name} is listed but {} is FALSE",
                stringify!($field),
            );
        }
        $covered.push(offset_of!(sys::$ty, $field));
    }};
}

fn offset_of_in<T>(base: &T, field: &sys::VkBool32) -> usize {
    core::ptr::from_ref(field) as usize - core::ptr::from_ref(base) as usize
}

/// A member added to a Vulkan 1.x struct must be classified in its test.
fn assert_every_bool_covered(mut covered: Vec<usize>, first: usize, last: usize) {
    covered.sort_unstable();
    let all: Vec<usize> = (first..=last).step_by(size_of::<sys::VkBool32>()).collect();
    assert_eq!(covered, all);
}

#[test]
fn feature_structs_match_enumerated_extensions() {
    for row in FEATURE_STRUCTS {
        let s_type = row.s_type;
        let bools = reported_bools(s_type).unwrap_or_else(|| panic!("sType {s_type} unanswered"));
        let any_true = bools.contains(&sys::VK_TRUE);
        let listed = row.extensions.iter().any(|e| DEVICE_EXTENSIONS.contains(e));
        let loader_owned = cfg!(target_os = "android") && row.android_wsi;
        assert!(
            !any_true || listed || row.in_core || loader_owned,
            "sType {s_type} reports a feature but none of {:?} is listed",
            row.extensions
        );
        assert!(
            !listed || any_true,
            "sType {s_type}: {:?} is listed but no feature is reported",
            row.extensions
        );
    }
}

/// A new arm in `fill_feature_struct_node` needs a row in `FEATURE_STRUCTS`.
#[test]
fn every_answered_feature_struct_is_listed() {
    // Core sType values, then the extension ranges (1e9 + 1000 * (n - 1) + i).
    let extension_values =
        (0..1000).flat_map(|n| (0..100).map(move |i| 1_000_000_000 + n * 1000 + i));
    for s_type in (0..1000).chain(extension_values) {
        if reported_bools(s_type).is_some() {
            assert!(
                FEATURE_STRUCTS.iter().any(|row| row.s_type == s_type),
                "sType {s_type} is answered but not in FEATURE_STRUCTS"
            );
        }
    }
}

/// A newly listed extension is either tied to a feature struct or has none.
#[test]
fn every_listed_extension_is_classified() {
    for name in DEVICE_EXTENSIONS {
        let in_table = FEATURE_STRUCTS
            .iter()
            .any(|row| row.extensions.contains(name));
        assert!(
            in_table != NO_FEATURE_STRUCT.contains(name),
            "{name} needs exactly one of: a FEATURE_STRUCTS row, NO_FEATURE_STRUCT"
        );
    }
}

#[test]
#[rustfmt::skip]
fn vulkan11_features_match_per_feature_structs() {
    let aggregate: sys::VkPhysicalDeviceVulkan11Features = query(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES);
    let mut covered = Vec::new();
    mirrors!(covered, aggregate, VkPhysicalDevice16BitStorageFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES, [
        storageBuffer16BitAccess, uniformAndStorageBuffer16BitAccess, storagePushConstant16,
        storageInputOutput16]);
    mirrors!(covered, aggregate, VkPhysicalDeviceMultiviewFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES, [
        multiview, multiviewGeometryShader, multiviewTessellationShader]);
    mirrors!(covered, aggregate, VkPhysicalDeviceVariablePointersFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VARIABLE_POINTERS_FEATURES, [
        variablePointersStorageBuffer, variablePointers]);
    mirrors!(covered, aggregate, VkPhysicalDeviceProtectedMemoryFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_FEATURES, [
        protectedMemory]);
    mirrors!(covered, aggregate, VkPhysicalDeviceSamplerYcbcrConversionFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES, [
        samplerYcbcrConversion]);
    mirrors!(covered, aggregate, VkPhysicalDeviceShaderDrawParametersFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES, [
        shaderDrawParameters]);
    assert_every_bool_covered(
        covered,
        offset_of!(sys::VkPhysicalDeviceVulkan11Features, storageBuffer16BitAccess),
        offset_of!(sys::VkPhysicalDeviceVulkan11Features, shaderDrawParameters),
    );
}

#[test]
#[rustfmt::skip]
fn vulkan12_features_match_per_feature_structs() {
    let aggregate: sys::VkPhysicalDeviceVulkan12Features = query(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES);
    let mut covered = Vec::new();
    mirrors!(covered, aggregate, VkPhysicalDevice8BitStorageFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES, [
        storageBuffer8BitAccess, uniformAndStorageBuffer8BitAccess, storagePushConstant8]);
    mirrors!(covered, aggregate, VkPhysicalDeviceShaderAtomicInt64Features, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES, [
        shaderBufferInt64Atomics, shaderSharedInt64Atomics]);
    mirrors!(covered, aggregate, VkPhysicalDeviceShaderFloat16Int8Features, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES, [
        shaderFloat16, shaderInt8]);
    mirrors!(covered, aggregate, VkPhysicalDeviceDescriptorIndexingFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES, [
        shaderInputAttachmentArrayDynamicIndexing, shaderUniformTexelBufferArrayDynamicIndexing,
        shaderStorageTexelBufferArrayDynamicIndexing, shaderUniformBufferArrayNonUniformIndexing,
        shaderSampledImageArrayNonUniformIndexing, shaderStorageBufferArrayNonUniformIndexing,
        shaderStorageImageArrayNonUniformIndexing, shaderInputAttachmentArrayNonUniformIndexing,
        shaderUniformTexelBufferArrayNonUniformIndexing,
        shaderStorageTexelBufferArrayNonUniformIndexing,
        descriptorBindingUniformBufferUpdateAfterBind, descriptorBindingSampledImageUpdateAfterBind,
        descriptorBindingStorageImageUpdateAfterBind, descriptorBindingStorageBufferUpdateAfterBind,
        descriptorBindingUniformTexelBufferUpdateAfterBind,
        descriptorBindingStorageTexelBufferUpdateAfterBind,
        descriptorBindingUpdateUnusedWhilePending, descriptorBindingPartiallyBound,
        descriptorBindingVariableDescriptorCount, runtimeDescriptorArray]);
    mirrors!(covered, aggregate, VkPhysicalDeviceScalarBlockLayoutFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES, [
        scalarBlockLayout]);
    mirrors!(covered, aggregate, VkPhysicalDeviceImagelessFramebufferFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES, [
        imagelessFramebuffer]);
    mirrors!(covered, aggregate, VkPhysicalDeviceUniformBufferStandardLayoutFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES, [
        uniformBufferStandardLayout]);
    mirrors!(covered, aggregate, VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES, [
        shaderSubgroupExtendedTypes]);
    mirrors!(covered, aggregate, VkPhysicalDeviceSeparateDepthStencilLayoutsFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES, [
        separateDepthStencilLayouts]);
    mirrors!(covered, aggregate, VkPhysicalDeviceHostQueryResetFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES, [
        hostQueryReset]);
    mirrors!(covered, aggregate, VkPhysicalDeviceTimelineSemaphoreFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES, [
        timelineSemaphore]);
    mirrors!(covered, aggregate, VkPhysicalDeviceBufferDeviceAddressFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES, [
        bufferDeviceAddress, bufferDeviceAddressCaptureReplay, bufferDeviceAddressMultiDevice]);
    mirrors!(covered, aggregate, VkPhysicalDeviceVulkanMemoryModelFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES, [
        vulkanMemoryModel, vulkanMemoryModelDeviceScope,
        vulkanMemoryModelAvailabilityVisibilityChains]);
    core_only!(covered, aggregate, VkPhysicalDeviceVulkan12Features, samplerMirrorClampToEdge, Some("VK_KHR_sampler_mirror_clamp_to_edge"));
    core_only!(covered, aggregate, VkPhysicalDeviceVulkan12Features, drawIndirectCount, Some("VK_KHR_draw_indirect_count"));
    core_only!(covered, aggregate, VkPhysicalDeviceVulkan12Features, descriptorIndexing, Some("VK_EXT_descriptor_indexing"));
    core_only!(covered, aggregate, VkPhysicalDeviceVulkan12Features, samplerFilterMinmax, Some("VK_EXT_sampler_filter_minmax"));
    core_only!(covered, aggregate, VkPhysicalDeviceVulkan12Features, shaderOutputViewportIndex, Some("VK_EXT_shader_viewport_index_layer"));
    core_only!(covered, aggregate, VkPhysicalDeviceVulkan12Features, shaderOutputLayer, Some("VK_EXT_shader_viewport_index_layer"));
    core_only!(covered, aggregate, VkPhysicalDeviceVulkan12Features, subgroupBroadcastDynamicId, None);
    assert_every_bool_covered(
        covered,
        offset_of!(sys::VkPhysicalDeviceVulkan12Features, samplerMirrorClampToEdge),
        offset_of!(sys::VkPhysicalDeviceVulkan12Features, subgroupBroadcastDynamicId),
    );
}

#[test]
#[rustfmt::skip]
fn vulkan13_features_match_per_feature_structs() {
    let aggregate: sys::VkPhysicalDeviceVulkan13Features = query(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES);
    let mut covered = Vec::new();
    mirrors!(covered, aggregate, VkPhysicalDeviceImageRobustnessFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES, [
        robustImageAccess]);
    mirrors!(covered, aggregate, VkPhysicalDeviceInlineUniformBlockFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES, [
        inlineUniformBlock, descriptorBindingInlineUniformBlockUpdateAfterBind]);
    mirrors!(covered, aggregate, VkPhysicalDevicePipelineCreationCacheControlFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES, [
        pipelineCreationCacheControl]);
    mirrors!(covered, aggregate, VkPhysicalDevicePrivateDataFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES, [
        privateData]);
    mirrors!(covered, aggregate, VkPhysicalDeviceShaderDemoteToHelperInvocationFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES, [
        shaderDemoteToHelperInvocation]);
    mirrors!(covered, aggregate, VkPhysicalDeviceShaderTerminateInvocationFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_TERMINATE_INVOCATION_FEATURES, [
        shaderTerminateInvocation]);
    mirrors!(covered, aggregate, VkPhysicalDeviceSubgroupSizeControlFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES, [
        subgroupSizeControl, computeFullSubgroups]);
    mirrors!(covered, aggregate, VkPhysicalDeviceTextureCompressionASTCHDRFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXTURE_COMPRESSION_ASTC_HDR_FEATURES, [
        textureCompressionASTC_HDR]);
    mirrors!(covered, aggregate, VkPhysicalDeviceZeroInitializeWorkgroupMemoryFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES, [
        shaderZeroInitializeWorkgroupMemory]);
    mirrors!(covered, aggregate, VkPhysicalDeviceSynchronization2Features, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES, [
        synchronization2]);
    mirrors!(covered, aggregate, VkPhysicalDeviceDynamicRenderingFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES, [
        dynamicRendering]);
    mirrors!(covered, aggregate, VkPhysicalDeviceShaderIntegerDotProductFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES, [
        shaderIntegerDotProduct]);
    mirrors!(covered, aggregate, VkPhysicalDeviceMaintenance4Features, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES, [
        maintenance4]);
    assert_every_bool_covered(
        covered,
        offset_of!(sys::VkPhysicalDeviceVulkan13Features, robustImageAccess),
        offset_of!(sys::VkPhysicalDeviceVulkan13Features, maintenance4),
    );
}

#[test]
#[rustfmt::skip]
fn vulkan14_features_match_per_feature_structs() {
    let aggregate: sys::VkPhysicalDeviceVulkan14Features = query(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES);
    let mut covered = Vec::new();
    mirrors!(covered, aggregate, VkPhysicalDeviceGlobalPriorityQueryFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GLOBAL_PRIORITY_QUERY_FEATURES, [
        globalPriorityQuery]);
    mirrors!(covered, aggregate, VkPhysicalDeviceShaderSubgroupRotateFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES, [
        shaderSubgroupRotate, shaderSubgroupRotateClustered]);
    mirrors!(covered, aggregate, VkPhysicalDeviceShaderFloatControls2Features, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES, [
        shaderFloatControls2]);
    mirrors!(covered, aggregate, VkPhysicalDeviceShaderExpectAssumeFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES, [
        shaderExpectAssume]);
    mirrors!(covered, aggregate, VkPhysicalDeviceLineRasterizationFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES, [
        rectangularLines, bresenhamLines, smoothLines, stippledRectangularLines,
        stippledBresenhamLines, stippledSmoothLines]);
    mirrors!(covered, aggregate, VkPhysicalDeviceVertexAttributeDivisorFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES, [
        vertexAttributeInstanceRateDivisor, vertexAttributeInstanceRateZeroDivisor]);
    mirrors!(covered, aggregate, VkPhysicalDeviceIndexTypeUint8Features, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES, [
        indexTypeUint8]);
    mirrors!(covered, aggregate, VkPhysicalDeviceDynamicRenderingLocalReadFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES, [
        dynamicRenderingLocalRead]);
    mirrors!(covered, aggregate, VkPhysicalDeviceMaintenance5Features, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES, [
        maintenance5]);
    mirrors!(covered, aggregate, VkPhysicalDeviceMaintenance6Features, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES, [
        maintenance6]);
    mirrors!(covered, aggregate, VkPhysicalDevicePipelineProtectedAccessFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_PROTECTED_ACCESS_FEATURES, [
        pipelineProtectedAccess]);
    mirrors!(covered, aggregate, VkPhysicalDevicePipelineRobustnessFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_FEATURES, [
        pipelineRobustness]);
    mirrors!(covered, aggregate, VkPhysicalDeviceHostImageCopyFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_FEATURES, [
        hostImageCopy]);
    core_only!(covered, aggregate, VkPhysicalDeviceVulkan14Features, pushDescriptor, Some("VK_KHR_push_descriptor"));
    assert_every_bool_covered(
        covered,
        offset_of!(sys::VkPhysicalDeviceVulkan14Features, globalPriorityQuery),
        offset_of!(sys::VkPhysicalDeviceVulkan14Features, pushDescriptor),
    );
}

/// The EXT and KHR device fault structs are distinct but share two features.
#[test]
fn device_fault_ext_and_khr_features_agree() {
    let ext: sys::VkPhysicalDeviceFaultFeaturesEXT =
        query(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT);
    let khr: sys::VkPhysicalDeviceFaultFeaturesKHR =
        query(sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_KHR);
    assert_eq!(ext.deviceFault, khr.deviceFault);
    assert_eq!(ext.deviceFaultVendorBinary, khr.deviceFaultVendorBinary);
}
