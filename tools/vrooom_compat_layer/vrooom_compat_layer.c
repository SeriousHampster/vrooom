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

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>

#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__GNUC__)
#define LAYER_EXPORT __attribute__((visibility("default")))
#else
#define LAYER_EXPORT
#endif

// Instance extensions supported by VROOOM (synced with crates/vrooom-icd/src/lib.rs).
static const char* const kAllowedInstanceExtensions[] = {
    "VK_KHR_surface",
    "VK_KHR_wayland_surface",
    "VK_KHR_xcb_surface",
    "VK_KHR_xlib_surface",
    "VK_EXT_headless_surface",
    "VK_KHR_get_surface_capabilities2",
    "VK_KHR_get_physical_device_properties2",
    "VK_KHR_external_memory_capabilities",
    "VK_KHR_external_semaphore_capabilities",
    "VK_KHR_external_fence_capabilities",
    "VK_KHR_device_group_creation",
    "VK_EXT_debug_utils",
    "VK_EXT_debug_report",
    "VK_EXT_surface_maintenance1",
    "VK_KHR_surface_maintenance1",
    "VK_EXT_swapchain_colorspace",
    "VK_GOOGLE_surfaceless_query",
};
static const size_t kAllowedInstanceExtensionsCount =
    sizeof(kAllowedInstanceExtensions) / sizeof(kAllowedInstanceExtensions[0]);

static int is_allowed_instance_ext(const char* name) {
    for (size_t i = 0; i < kAllowedInstanceExtensionsCount; ++i) {
        if (strcmp(name, kAllowedInstanceExtensions[i]) == 0) {
            return 1;
        }
    }
    return 0;
}

// Device extensions supported by VROOOM (synced with crates/vrooom-icd/src/lib.rs).
static const char* const kAllowedDeviceExtensions[] = {
    "VK_KHR_swapchain",
    "VK_KHR_incremental_present",
    "VK_KHR_external_memory",
    "VK_KHR_external_memory_fd",
    "VK_EXT_external_memory_dma_buf",
    "VK_EXT_image_drm_format_modifier",
    "VK_KHR_external_semaphore",
    "VK_KHR_external_semaphore_fd",
    "VK_EXT_provoking_vertex",
    "VK_EXT_extended_dynamic_state3",
    "VK_EXT_color_write_enable",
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
    "VK_KHR_maintenance5",
    "VK_KHR_maintenance6",
    "VK_KHR_maintenance7",
    "VK_KHR_maintenance8",
    "VK_KHR_maintenance9",
    "VK_KHR_maintenance10",
    "VK_KHR_maintenance11",
    "VK_KHR_dedicated_allocation",
    "VK_KHR_get_memory_requirements2",
    "VK_KHR_bind_memory2",
    "VK_KHR_storage_buffer_storage_class",
    "VK_KHR_shader_draw_parameters",
    "VK_KHR_shader_float_controls",
    "VK_KHR_shader_float_controls2",
    "VK_KHR_spirv_1_4",
    "VK_KHR_buffer_device_address",
    "VK_KHR_8bit_storage",
    "VK_KHR_16bit_storage",
    "VK_KHR_shader_float16_int8",
    "VK_KHR_shader_atomic_int64",
    "VK_EXT_shader_atomic_float",
    "VK_KHR_shader_subgroup_extended_types",
    "VK_KHR_shader_subgroup_rotate",
    "VK_KHR_shader_maximal_reconvergence",
    "VK_KHR_shader_subgroup_uniform_control_flow",
    "VK_KHR_shader_quad_control",
    "VK_KHR_compute_shader_derivatives",
    "VK_KHR_shader_integer_dot_product",
    "VK_KHR_shader_expect_assume",
    "VK_KHR_shader_clock",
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
    "VK_EXT_robustness2",
    "VK_KHR_robustness2",
    "VK_EXT_primitives_generated_query",
    "VK_EXT_pipeline_protected_access",
    "VK_KHR_extended_flags",
    "VK_KHR_pipeline_library",
    "VK_EXT_graphics_pipeline_library",
    "VK_KHR_pipeline_binary",
    "VK_EXT_device_memory_report",
    "VK_EXT_memory_budget",
    "VK_EXT_device_address_binding_report",
    "VK_EXT_image_compression_control",
    "VK_EXT_image_compression_control_swapchain",
    "VK_KHR_external_fence",
    "VK_KHR_external_fence_fd",
    "VK_EXT_swapchain_maintenance1",
    "VK_KHR_swapchain_maintenance1",
    "VK_KHR_swapchain_mutable_format",
    "VK_EXT_present_mode_fifo_latest_ready",
    "VK_KHR_present_mode_fifo_latest_ready",
    "VK_KHR_present_id",
    "VK_KHR_present_id2",
    "VK_KHR_present_wait",
    "VK_KHR_present_wait2",
    "VK_GOOGLE_display_timing",
    "VK_KHR_workgroup_memory_explicit_layout",
    "VK_KHR_shader_untyped_pointers",
    "VK_KHR_variable_pointers",
    "VK_KHR_multiview",
    "VK_KHR_device_address_commands",
    "VK_EXT_transform_feedback",
    "VK_EXT_shader_viewport_index_layer",
    "VK_EXT_descriptor_indexing",
    "VK_EXT_mutable_descriptor_type",
    "VK_EXT_descriptor_buffer",
    "VK_KHR_deferred_host_operations",
    "VK_KHR_acceleration_structure",
    "VK_KHR_ray_query",
};
static const size_t kAllowedDeviceExtensionsCount =
    sizeof(kAllowedDeviceExtensions) / sizeof(kAllowedDeviceExtensions[0]);

static int is_allowed_device_ext(const char* name) {
    for (size_t i = 0; i < kAllowedDeviceExtensionsCount; ++i) {
        if (strcmp(name, kAllowedDeviceExtensions[i]) == 0) {
            return 1;
        }
    }
    return 0;
}

typedef struct InstanceData {
    void* dispatch_key;
    VkInstance instance;
    PFN_vkGetInstanceProcAddr next_gipa;
    PFN_vkDestroyInstance DestroyInstance;
    PFN_vkEnumerateDeviceExtensionProperties EnumerateDeviceExtensionProperties;
    PFN_vkGetPhysicalDeviceFeatures GetPhysicalDeviceFeatures;
    PFN_vkGetPhysicalDeviceFeatures2 GetPhysicalDeviceFeatures2;
    PFN_vkGetPhysicalDeviceFeatures2KHR GetPhysicalDeviceFeatures2KHR;
    PFN_vkGetPhysicalDeviceProperties GetPhysicalDeviceProperties;
    PFN_vkGetPhysicalDeviceProperties2 GetPhysicalDeviceProperties2;
    PFN_vkGetPhysicalDeviceProperties2KHR GetPhysicalDeviceProperties2KHR;
    PFN_vkGetPhysicalDeviceImageFormatProperties GetPhysicalDeviceImageFormatProperties;
    PFN_vkGetPhysicalDeviceImageFormatProperties2 GetPhysicalDeviceImageFormatProperties2;
    PFN_vkGetPhysicalDeviceImageFormatProperties2KHR GetPhysicalDeviceImageFormatProperties2KHR;
    PFN_vkGetPhysicalDeviceMultisamplePropertiesEXT GetPhysicalDeviceMultisamplePropertiesEXT;
    struct InstanceData* next;
} InstanceData;

typedef struct DeviceData {
    void* dispatch_key;
    VkDevice device;
    PFN_vkGetDeviceProcAddr next_gdpa;
    PFN_vkDestroyDevice DestroyDevice;
    struct DeviceData* next;
} DeviceData;

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static InstanceData* g_instances = NULL;
static DeviceData* g_devices = NULL;

static inline void* get_dispatch_key(const void* obj) {
    return *(void* const*)obj;
}

static InstanceData* find_instance(const void* obj) {
    void* key = get_dispatch_key(obj);
    pthread_mutex_lock(&g_lock);
    InstanceData* cur = g_instances;
    while (cur && cur->dispatch_key != key) cur = cur->next;
    pthread_mutex_unlock(&g_lock);
    return cur;
}

static DeviceData* find_device(const void* obj) {
    void* key = get_dispatch_key(obj);
    pthread_mutex_lock(&g_lock);
    DeviceData* cur = g_devices;
    while (cur && cur->dispatch_key != key) cur = cur->next;
    pthread_mutex_unlock(&g_lock);
    return cur;
}

static void clamp_features_10(VkPhysicalDeviceFeatures* f) {
    if (!f) return;
    // Clamp only Vulkan 1.0 features that VROOOM does not currently support:
    f->tessellationShader = VK_FALSE;
    f->shaderFloat64 = VK_FALSE;
    f->shaderResourceResidency = VK_FALSE;
    f->shaderResourceMinLod = VK_FALSE;
    f->sparseBinding = VK_FALSE;
    f->sparseResidencyBuffer = VK_FALSE;
    f->sparseResidencyImage2D = VK_FALSE;
    f->sparseResidencyImage3D = VK_FALSE;
    f->sparseResidency2Samples = VK_FALSE;
    f->sparseResidency4Samples = VK_FALSE;
    f->sparseResidency8Samples = VK_FALSE;
    f->sparseResidency16Samples = VK_FALSE;
    f->sparseResidencyAliased = VK_FALSE;
    f->variableMultisampleRate = VK_FALSE;
}

static void clamp_features_pnext(void* pNext) {
    VkBaseOutStructure* s = (VkBaseOutStructure*)pNext;
    while (s) {
        switch (s->sType) {
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES: {
                VkPhysicalDeviceVulkan11Features* f = (VkPhysicalDeviceVulkan11Features*)s;
                f->multiviewTessellationShader = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES: {
                VkPhysicalDeviceVulkan12Features* f = (VkPhysicalDeviceVulkan12Features*)s;
                f->samplerFilterMinmax = VK_FALSE;
                f->bufferDeviceAddressCaptureReplay = VK_FALSE;
                f->bufferDeviceAddressMultiDevice = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES: {
                VkPhysicalDeviceVulkan13Features* f = (VkPhysicalDeviceVulkan13Features*)s;
                f->textureCompressionASTC_HDR = VK_FALSE;
                break;
            }
#ifdef VK_VERSION_1_4
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES: {
                VkPhysicalDeviceVulkan14Features* f = (VkPhysicalDeviceVulkan14Features*)s;
                f->smoothLines = VK_FALSE;
                f->stippledSmoothLines = VK_FALSE;
                break;
            }
#endif
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT: {
                VkPhysicalDeviceShaderAtomicFloatFeaturesEXT* f =
                    (VkPhysicalDeviceShaderAtomicFloatFeaturesEXT*)s;
                f->shaderBufferFloat64Atomics = VK_FALSE;
                f->shaderBufferFloat64AtomicAdd = VK_FALSE;
                f->shaderSharedFloat64Atomics = VK_FALSE;
                f->shaderSharedFloat64AtomicAdd = VK_FALSE;
                f->shaderImageFloat32Atomics = VK_FALSE;
                f->shaderImageFloat32AtomicAdd = VK_FALSE;
                f->sparseImageFloat32Atomics = VK_FALSE;
                f->sparseImageFloat32AtomicAdd = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_EXT: {
                VkPhysicalDeviceLineRasterizationFeaturesEXT* f =
                    (VkPhysicalDeviceLineRasterizationFeaturesEXT*)s;
                f->smoothLines = VK_FALSE;
                f->stippledSmoothLines = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR: {
                VkPhysicalDeviceAccelerationStructureFeaturesKHR* f =
                    (VkPhysicalDeviceAccelerationStructureFeaturesKHR*)s;
                f->accelerationStructureCaptureReplay = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT: {
                VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT* f =
                    (VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT*)s;
                f->primitiveTopologyPatchListRestart = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT: {
                VkPhysicalDeviceExtendedDynamicState2FeaturesEXT* f =
                    (VkPhysicalDeviceExtendedDynamicState2FeaturesEXT*)s;
                f->extendedDynamicState2PatchControlPoints = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT: {
                VkPhysicalDeviceExtendedDynamicState3FeaturesEXT* f =
                    (VkPhysicalDeviceExtendedDynamicState3FeaturesEXT*)s;
                /* VROOOM wires only depthClampEnable, polygonMode, colorWriteMask,
                 * colorBlendEnable, colorBlendEquation, sampleMask, alphaToCoverageEnable,
                 * alphaToOneEnable and logicOpEnable. */
                VkBool32 keep_clamp = f->extendedDynamicState3DepthClampEnable;
                VkBool32 keep_poly = f->extendedDynamicState3PolygonMode;
                VkBool32 keep_write_mask = f->extendedDynamicState3ColorWriteMask;
                VkBool32 keep_sample_mask = f->extendedDynamicState3SampleMask;
                VkBool32 keep_a2c = f->extendedDynamicState3AlphaToCoverageEnable;
                VkBool32 keep_a2o = f->extendedDynamicState3AlphaToOneEnable;
                VkBool32 keep_logic = f->extendedDynamicState3LogicOpEnable;
                VkBool32 keep_blend = f->extendedDynamicState3ColorBlendEnable;
                VkBool32 keep_equation = f->extendedDynamicState3ColorBlendEquation;
                VkBool32* bits = (VkBool32*)((char*)f + offsetof(
                    VkPhysicalDeviceExtendedDynamicState3FeaturesEXT,
                    extendedDynamicState3TessellationDomainOrigin));
                size_t nbits = (offsetof(VkPhysicalDeviceExtendedDynamicState3FeaturesEXT,
                                         extendedDynamicState3ShadingRateImageEnable) +
                                sizeof(VkBool32) -
                                offsetof(VkPhysicalDeviceExtendedDynamicState3FeaturesEXT,
                                         extendedDynamicState3TessellationDomainOrigin)) /
                               sizeof(VkBool32);
                for (size_t i = 0; i < nbits; i++) bits[i] = VK_FALSE;
                f->extendedDynamicState3DepthClampEnable = keep_clamp;
                f->extendedDynamicState3PolygonMode = keep_poly;
                f->extendedDynamicState3ColorWriteMask = keep_write_mask;
                f->extendedDynamicState3SampleMask = keep_sample_mask;
                f->extendedDynamicState3AlphaToCoverageEnable = keep_a2c;
                f->extendedDynamicState3AlphaToOneEnable = keep_a2o;
                f->extendedDynamicState3LogicOpEnable = keep_logic;
                f->extendedDynamicState3ColorBlendEnable = keep_blend;
                f->extendedDynamicState3ColorBlendEquation = keep_equation;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT: {
                VkPhysicalDeviceFaultFeaturesEXT* f =
                    (VkPhysicalDeviceFaultFeaturesEXT*)s;
                f->deviceFault = VK_FALSE;
                f->deviceFaultVendorBinary = VK_FALSE;
                break;
            }
#ifdef VK_KHR_device_fault
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_KHR: {
                VkPhysicalDeviceFaultFeaturesKHR* f =
                    (VkPhysicalDeviceFaultFeaturesKHR*)s;
                f->deviceFault = VK_FALSE;
                f->deviceFaultVendorBinary = VK_FALSE;
                f->deviceFaultReportMasked = VK_FALSE;
                f->deviceFaultDeviceLostOnMasked = VK_FALSE;
                break;
            }
#endif
#ifdef VK_EXT_present_timing
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_TIMING_FEATURES_EXT: {
                VkPhysicalDevicePresentTimingFeaturesEXT* f =
                    (VkPhysicalDevicePresentTimingFeaturesEXT*)s;
                f->presentTiming = VK_FALSE;
                f->presentAtAbsoluteTime = VK_FALSE;
                f->presentAtRelativeTime = VK_FALSE;
                break;
            }
#endif
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES: {
                VkPhysicalDeviceBufferDeviceAddressFeatures* f =
                    (VkPhysicalDeviceBufferDeviceAddressFeatures*)s;
                f->bufferDeviceAddressCaptureReplay = VK_FALSE;
                f->bufferDeviceAddressMultiDevice = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES_EXT: {
                VkPhysicalDeviceBufferDeviceAddressFeaturesEXT* f =
                    (VkPhysicalDeviceBufferDeviceAddressFeaturesEXT*)s;
                f->bufferDeviceAddressCaptureReplay = VK_FALSE;
                f->bufferDeviceAddressMultiDevice = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXTURE_COMPRESSION_ASTC_HDR_FEATURES: {
                VkPhysicalDeviceTextureCompressionASTCHDRFeatures* f =
                    (VkPhysicalDeviceTextureCompressionASTCHDRFeatures*)s;
                f->textureCompressionASTC_HDR = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES: {
                VkPhysicalDeviceMultiviewFeatures* f = (VkPhysicalDeviceMultiviewFeatures*)s;
                f->multiviewTessellationShader = VK_FALSE;
                break;
            }
#ifdef VK_EXT_descriptor_buffer
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT: {
                VkPhysicalDeviceDescriptorBufferFeaturesEXT* f =
                    (VkPhysicalDeviceDescriptorBufferFeaturesEXT*)s;
                f->descriptorBufferCaptureReplay = VK_FALSE;
                break;
            }
#endif
            default:
                break;
        }
        s = s->pNext;
    }
}

static void clamp_properties_10(VkPhysicalDeviceProperties* p) {
    if (!p) return;
    VkPhysicalDeviceLimits* l = &p->limits;
    // VROOOM supports 1x and 4x MSAA (not 2x/8x/16x/32x/64x).
    const VkSampleCountFlags kSupportedSamples = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT;
    l->framebufferColorSampleCounts &= kSupportedSamples;
    l->framebufferDepthSampleCounts &= kSupportedSamples;
    l->framebufferStencilSampleCounts &= kSupportedSamples;
    l->framebufferNoAttachmentsSampleCounts &= kSupportedSamples;
    l->sampledImageColorSampleCounts &= kSupportedSamples;
    l->sampledImageIntegerSampleCounts &= kSupportedSamples;
    l->sampledImageDepthSampleCounts &= kSupportedSamples;
    l->sampledImageStencilSampleCounts &= kSupportedSamples;
    l->storageImageSampleCounts &= kSupportedSamples;

    if (l->maxImageDimension1D > 16384) l->maxImageDimension1D = 16384;
    if (l->maxImageDimension2D > 16384) l->maxImageDimension2D = 16384;
    if (l->maxImageDimension3D > 2048) l->maxImageDimension3D = 2048;
    if (l->maxImageDimensionCube > 16384) l->maxImageDimensionCube = 16384;
    if (l->maxImageArrayLayers > 2048) l->maxImageArrayLayers = 2048;
    if (l->maxTexelBufferElements > (128u * 1024u * 1024u)) {
        l->maxTexelBufferElements = 128u * 1024u * 1024u;
    }
    if (l->maxUniformBufferRange > 65536) l->maxUniformBufferRange = 65536;
    if (l->maxPushConstantsSize > 256) l->maxPushConstantsSize = 256;
    if (l->maxSamplerAllocationCount > 4096) l->maxSamplerAllocationCount = 4096;
    if (l->maxSamplerLodBias > 16.0f) l->maxSamplerLodBias = 16.0f;
    if (l->maxSamplerAnisotropy > 16.0f) l->maxSamplerAnisotropy = 16.0f;
    if (l->maxViewports > 16) l->maxViewports = 16;
    if (l->maxViewportDimensions[0] > 8192) l->maxViewportDimensions[0] = 8192;
    if (l->maxViewportDimensions[1] > 8192) l->maxViewportDimensions[1] = 8192;
    if (l->maxFramebufferWidth > 8192) l->maxFramebufferWidth = 8192;
    if (l->maxFramebufferHeight > 8192) l->maxFramebufferHeight = 8192;
    if (l->maxFramebufferLayers > 2048) l->maxFramebufferLayers = 2048;
    if (l->maxColorAttachments > 8) l->maxColorAttachments = 8;
    if (l->maxSampleMaskWords > 1) l->maxSampleMaskWords = 1;
    if (l->maxClipDistances > 8) l->maxClipDistances = 8;
    if (l->maxCullDistances > 8) l->maxCullDistances = 8;
    if (l->maxCombinedClipAndCullDistances > 8) l->maxCombinedClipAndCullDistances = 8;
    if (l->maxDrawIndirectCount > (1u << 20)) l->maxDrawIndirectCount = 1u << 20;
    l->maxTessellationGenerationLevel = 0;
    l->maxTessellationPatchSize = 0;
    if (l->maxVertexInputAttributes > 16) l->maxVertexInputAttributes = 16;
    if (l->maxVertexInputBindings > 16) l->maxVertexInputBindings = 16;
    if (l->maxVertexInputAttributeOffset > 2047) l->maxVertexInputAttributeOffset = 2047;
    if (l->maxVertexInputBindingStride > 2048) l->maxVertexInputBindingStride = 2048;
    if (l->maxVertexOutputComponents > 128) l->maxVertexOutputComponents = 128;
    if (l->maxGeometryShaderInvocations > 128) l->maxGeometryShaderInvocations = 128;
    if (l->maxGeometryInputComponents > 128) l->maxGeometryInputComponents = 128;
    if (l->maxGeometryOutputComponents > 128) l->maxGeometryOutputComponents = 128;
    if (l->maxGeometryOutputVertices > 256) l->maxGeometryOutputVertices = 256;
    if (l->maxGeometryTotalOutputComponents > 1024) l->maxGeometryTotalOutputComponents = 1024;
    if (l->maxFragmentInputComponents > 128) l->maxFragmentInputComponents = 128;
    if (l->maxFragmentOutputAttachments > 8) l->maxFragmentOutputAttachments = 8;
    if (l->maxFragmentDualSrcAttachments > 1) l->maxFragmentDualSrcAttachments = 1;
    if (l->maxFragmentCombinedOutputResources > 16) l->maxFragmentCombinedOutputResources = 16;
    if (l->maxBoundDescriptorSets > 8) l->maxBoundDescriptorSets = 8;
    if (l->maxPerStageDescriptorSamplers > 128) l->maxPerStageDescriptorSamplers = 128;
    if (l->maxPerStageDescriptorUniformBuffers > 64) l->maxPerStageDescriptorUniformBuffers = 64;
    if (l->maxPerStageDescriptorStorageBuffers > 64) l->maxPerStageDescriptorStorageBuffers = 64;
    if (l->maxPerStageDescriptorSampledImages > 128) l->maxPerStageDescriptorSampledImages = 128;
    if (l->maxPerStageDescriptorStorageImages > 64) l->maxPerStageDescriptorStorageImages = 64;
    if (l->maxPerStageDescriptorInputAttachments > 8) l->maxPerStageDescriptorInputAttachments = 8;
    if (l->maxPerStageResources > 512) l->maxPerStageResources = 512;
    if (l->maxDescriptorSetSamplers > 512) l->maxDescriptorSetSamplers = 512;
    if (l->maxDescriptorSetUniformBuffers > 256) l->maxDescriptorSetUniformBuffers = 256;
    if (l->maxDescriptorSetUniformBuffersDynamic > 16) {
        l->maxDescriptorSetUniformBuffersDynamic = 16;
    }
    if (l->maxDescriptorSetStorageBuffers > 256) l->maxDescriptorSetStorageBuffers = 256;
    if (l->maxDescriptorSetStorageBuffersDynamic > 16) {
        l->maxDescriptorSetStorageBuffersDynamic = 16;
    }
    if (l->maxDescriptorSetSampledImages > 512) l->maxDescriptorSetSampledImages = 512;
    if (l->maxDescriptorSetStorageImages > 256) l->maxDescriptorSetStorageImages = 256;
    if (l->maxDescriptorSetInputAttachments > 8) l->maxDescriptorSetInputAttachments = 8;
    if (l->maxComputeSharedMemorySize > 65536) l->maxComputeSharedMemorySize = 65536;
    if (l->maxComputeWorkGroupCount[0] > 16777215) l->maxComputeWorkGroupCount[0] = 16777215;
    if (l->maxComputeWorkGroupCount[1] > 65535) l->maxComputeWorkGroupCount[1] = 65535;
    if (l->maxComputeWorkGroupCount[2] > 65535) l->maxComputeWorkGroupCount[2] = 65535;
    if (l->maxComputeWorkGroupSize[0] > 1024) l->maxComputeWorkGroupSize[0] = 1024;
    if (l->maxComputeWorkGroupSize[1] > 1024) l->maxComputeWorkGroupSize[1] = 1024;
    if (l->maxComputeWorkGroupSize[2] > 64) l->maxComputeWorkGroupSize[2] = 64;
    if (l->maxComputeWorkGroupInvocations > 1024) l->maxComputeWorkGroupInvocations = 1024;
    if (l->maxMemoryAllocationCount > 16384) l->maxMemoryAllocationCount = 16384;
    if (l->pointSizeRange[1] > 512.0f) l->pointSizeRange[1] = 512.0f;
    if (l->pointSizeRange[0] > l->pointSizeRange[1]) l->pointSizeRange[0] = l->pointSizeRange[1];
    if (l->lineWidthRange[1] > 64.0f) l->lineWidthRange[1] = 64.0f;
    if (l->lineWidthRange[0] > l->lineWidthRange[1]) l->lineWidthRange[0] = l->lineWidthRange[1];
    if (l->viewportBoundsRange[0] < -32768.0f) l->viewportBoundsRange[0] = -32768.0f;
    if (l->viewportBoundsRange[1] > 32767.0f) l->viewportBoundsRange[1] = 32767.0f;
    if (l->discreteQueuePriorities > 2) l->discreteQueuePriorities = 2;
    l->sparseAddressSpaceSize = 0;
    if (l->minTexelOffset < -8) l->minTexelOffset = -8;
    if (l->maxTexelOffset > 7) l->maxTexelOffset = 7;
    if (l->minTexelGatherOffset < -32) l->minTexelGatherOffset = -32;
    if (l->maxTexelGatherOffset > 31) l->maxTexelGatherOffset = 31;
    l->strictLines = VK_FALSE;
    // Align offsets to VROOOM's 64-byte minimum alignment so UBO/SSBO offsets are valid on both!
    if (l->minMemoryMapAlignment < 64) l->minMemoryMapAlignment = 64;
    if (l->minUniformBufferOffsetAlignment < 64) l->minUniformBufferOffsetAlignment = 64;
    if (l->minStorageBufferOffsetAlignment < 64) l->minStorageBufferOffsetAlignment = 64;
    if (l->minTexelBufferOffsetAlignment < 64) l->minTexelBufferOffsetAlignment = 64;
    if (l->bufferImageGranularity < 64) l->bufferImageGranularity = 64;
    if (l->optimalBufferCopyOffsetAlignment < 64) l->optimalBufferCopyOffsetAlignment = 64;
    if (l->optimalBufferCopyRowPitchAlignment < 64) l->optimalBufferCopyRowPitchAlignment = 64;
    if (l->nonCoherentAtomSize < 64) l->nonCoherentAtomSize = 64;
}

#if defined(VK_VERSION_1_4) || defined(VK_EXT_host_image_copy)
static int is_supported_host_image_copy_layout(VkImageLayout layout) {
    switch (layout) {
        case VK_IMAGE_LAYOUT_GENERAL:
        case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
        case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL:
        case VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL:
#ifdef VK_KHR_dynamic_rendering_local_read
        case VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ_KHR:
#elif defined(VK_VERSION_1_4)
        case VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ:
#endif
        case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR:
            return 1;
        default:
            return 0;
    }
}

static void filter_hic_layout_array(
    const VkImageLayout* raw,
    uint32_t raw_count,
    uint32_t caller_cap,
    uint32_t* pCallerCount,
    VkImageLayout* pCallerLayouts) {
    if (!pCallerCount) return;
    uint32_t filtered = 0;
    for (uint32_t i = 0; i < raw_count; ++i) {
        if (is_supported_host_image_copy_layout(raw[i])) {
            if (pCallerLayouts && filtered < caller_cap) {
                pCallerLayouts[filtered] = raw[i];
            }
            filtered++;
        }
    }
    if (!pCallerLayouts) {
        *pCallerCount = filtered;
    } else {
        *pCallerCount = (filtered < caller_cap) ? filtered : caller_cap;
    }
}

static void filter_hic_layouts_inplace_fallback(uint32_t* pCount, VkImageLayout* pLayouts) {
    if (!pCount || !pLayouts) return;
    uint32_t dst = 0;
    for (uint32_t i = 0; i < *pCount; ++i) {
        if (is_supported_host_image_copy_layout(pLayouts[i])) {
            pLayouts[dst++] = pLayouts[i];
        }
    }
    *pCount = dst;
}

typedef struct {
    VkBaseOutStructure* node;
    uint32_t src_cap;
    uint32_t dst_cap;
} HicSavedCaps;

static void query_and_filter_hic_node(
    PFN_vkGetPhysicalDeviceProperties2 fn,
    VkPhysicalDevice physicalDevice,
    VkBaseOutStructure* node,
    uint32_t caller_src_cap,
    uint32_t caller_dst_cap) {
    uint32_t* pCallerSrcCount = NULL;
    VkImageLayout* pCallerSrcLayouts = NULL;
    uint32_t* pCallerDstCount = NULL;
    VkImageLayout* pCallerDstLayouts = NULL;
#ifdef VK_VERSION_1_4
    if (node->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_PROPERTIES) {
        VkPhysicalDeviceVulkan14Properties* p14 = (VkPhysicalDeviceVulkan14Properties*)node;
        pCallerSrcCount = &p14->copySrcLayoutCount;
        pCallerSrcLayouts = p14->pCopySrcLayouts;
        pCallerDstCount = &p14->copyDstLayoutCount;
        pCallerDstLayouts = p14->pCopyDstLayouts;
    }
#endif
#ifdef VK_EXT_host_image_copy
    if (node->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_PROPERTIES_EXT) {
        VkPhysicalDeviceHostImageCopyPropertiesEXT* hic =
            (VkPhysicalDeviceHostImageCopyPropertiesEXT*)node;
        pCallerSrcCount = &hic->copySrcLayoutCount;
        pCallerSrcLayouts = hic->pCopySrcLayouts;
        pCallerDstCount = &hic->copyDstLayoutCount;
        pCallerDstLayouts = hic->pCopyDstLayouts;
    }
#elif defined(VK_VERSION_1_4)
    if (node->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_PROPERTIES) {
        VkPhysicalDeviceHostImageCopyProperties* hic =
            (VkPhysicalDeviceHostImageCopyProperties*)node;
        pCallerSrcCount = &hic->copySrcLayoutCount;
        pCallerSrcLayouts = hic->pCopySrcLayouts;
        pCallerDstCount = &hic->copyDstLayoutCount;
        pCallerDstLayouts = hic->pCopyDstLayouts;
    }
#endif
    if (!pCallerSrcCount || !pCallerDstCount) return;

    // Query the underlying driver's full raw layout list via a standalone struct so both the
    // NULL-query count and the populated query observe all layouts without truncating valid
    // VROOOM-supported layouts appearing after unsupported host layouts (Vulkan §12.7).
    uint32_t raw_src_cap = 0;
    uint32_t raw_dst_cap = 0;
    VkImageLayout* raw_src = NULL;
    VkImageLayout* raw_dst = NULL;

#ifdef VK_VERSION_1_4
    if (node->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_PROPERTIES) {
        VkPhysicalDeviceVulkan14Properties q14;
        memset(&q14, 0, sizeof(q14));
        q14.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_PROPERTIES;
        VkPhysicalDeviceProperties2 q2;
        memset(&q2, 0, sizeof(q2));
        q2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        q2.pNext = &q14;
        fn(physicalDevice, &q2);
        raw_src_cap = q14.copySrcLayoutCount;
        raw_dst_cap = q14.copyDstLayoutCount;
        if (raw_src_cap > 0) {
            raw_src = (VkImageLayout*)calloc((size_t)raw_src_cap, sizeof(VkImageLayout));
        }
        if (raw_dst_cap > 0) {
            raw_dst = (VkImageLayout*)calloc((size_t)raw_dst_cap, sizeof(VkImageLayout));
        }
        if ((raw_src_cap > 0 && !raw_src) || (raw_dst_cap > 0 && !raw_dst)) {
            free(raw_src);
            free(raw_dst);
            filter_hic_layouts_inplace_fallback(pCallerSrcCount, pCallerSrcLayouts);
            filter_hic_layouts_inplace_fallback(pCallerDstCount, pCallerDstLayouts);
            return;
        }
        q14.copySrcLayoutCount = raw_src_cap;
        q14.pCopySrcLayouts = raw_src;
        q14.copyDstLayoutCount = raw_dst_cap;
        q14.pCopyDstLayouts = raw_dst;
        fn(physicalDevice, &q2);
        uint32_t got_src = (q14.copySrcLayoutCount < raw_src_cap) ? q14.copySrcLayoutCount : raw_src_cap;
        uint32_t got_dst = (q14.copyDstLayoutCount < raw_dst_cap) ? q14.copyDstLayoutCount : raw_dst_cap;
        filter_hic_layout_array(raw_src, got_src, caller_src_cap, pCallerSrcCount, pCallerSrcLayouts);
        filter_hic_layout_array(raw_dst, got_dst, caller_dst_cap, pCallerDstCount, pCallerDstLayouts);
        free(raw_src);
        free(raw_dst);
        return;
    }
#endif
#if defined(VK_EXT_host_image_copy) || defined(VK_VERSION_1_4)
    {
#ifdef VK_EXT_host_image_copy
        VkPhysicalDeviceHostImageCopyPropertiesEXT qhic;
        memset(&qhic, 0, sizeof(qhic));
        qhic.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_PROPERTIES_EXT;
#else
        VkPhysicalDeviceHostImageCopyProperties qhic;
        memset(&qhic, 0, sizeof(qhic));
        qhic.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_PROPERTIES;
#endif
        VkPhysicalDeviceProperties2 q2;
        memset(&q2, 0, sizeof(q2));
        q2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        q2.pNext = &qhic;
        fn(physicalDevice, &q2);
        raw_src_cap = qhic.copySrcLayoutCount;
        raw_dst_cap = qhic.copyDstLayoutCount;
        if (raw_src_cap > 0) {
            raw_src = (VkImageLayout*)calloc((size_t)raw_src_cap, sizeof(VkImageLayout));
        }
        if (raw_dst_cap > 0) {
            raw_dst = (VkImageLayout*)calloc((size_t)raw_dst_cap, sizeof(VkImageLayout));
        }
        if ((raw_src_cap > 0 && !raw_src) || (raw_dst_cap > 0 && !raw_dst)) {
            free(raw_src);
            free(raw_dst);
            filter_hic_layouts_inplace_fallback(pCallerSrcCount, pCallerSrcLayouts);
            filter_hic_layouts_inplace_fallback(pCallerDstCount, pCallerDstLayouts);
            return;
        }
        qhic.copySrcLayoutCount = raw_src_cap;
        qhic.pCopySrcLayouts = raw_src;
        qhic.copyDstLayoutCount = raw_dst_cap;
        qhic.pCopyDstLayouts = raw_dst;
        fn(physicalDevice, &q2);
        uint32_t got_src = (qhic.copySrcLayoutCount < raw_src_cap) ? qhic.copySrcLayoutCount : raw_src_cap;
        uint32_t got_dst = (qhic.copyDstLayoutCount < raw_dst_cap) ? qhic.copyDstLayoutCount : raw_dst_cap;
        filter_hic_layout_array(raw_src, got_src, caller_src_cap, pCallerSrcCount, pCallerSrcLayouts);
        filter_hic_layout_array(raw_dst, got_dst, caller_dst_cap, pCallerDstCount, pCallerDstLayouts);
        free(raw_src);
        free(raw_dst);
    }
#endif
}
#endif

static void clamp_properties_pnext(void* pNext) {
    VkBaseOutStructure* s = (VkBaseOutStructure*)pNext;
    const VkSampleCountFlags kSupportedSamples = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT;
    const VkShaderStageFlags kSupportedSubgroupStages = VK_SHADER_STAGE_VERTEX_BIT |
                                                        VK_SHADER_STAGE_GEOMETRY_BIT |
                                                        VK_SHADER_STAGE_FRAGMENT_BIT |
                                                        VK_SHADER_STAGE_COMPUTE_BIT;
    VkSubgroupFeatureFlags kSupportedSubgroupOps =
        VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT |
        VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT |
        VK_SUBGROUP_FEATURE_SHUFFLE_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT |
        VK_SUBGROUP_FEATURE_CLUSTERED_BIT | VK_SUBGROUP_FEATURE_QUAD_BIT;
#ifdef VK_KHR_shader_subgroup_rotate
    kSupportedSubgroupOps |=
        VK_SUBGROUP_FEATURE_ROTATE_BIT_KHR | VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT_KHR;
#elif defined(VK_VERSION_1_4)
    kSupportedSubgroupOps |=
        VK_SUBGROUP_FEATURE_ROTATE_BIT | VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT;
#endif
    while (s) {
        if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES) {
            VkPhysicalDeviceVulkan11Properties* p11 = (VkPhysicalDeviceVulkan11Properties*)s;
            // Preserve valid host subgroupSize within VROOOM's [4, 64] compute subgroup range
            // so `subgroupSize >= minSubgroupSize` holds on AVX2 Lavapipe (min=8, max=8).
            if (p11->subgroupSize < 4) p11->subgroupSize = 4;
            if (p11->subgroupSize > 64) p11->subgroupSize = 64;
            p11->subgroupSupportedStages &= kSupportedSubgroupStages;
            p11->subgroupSupportedOperations &= kSupportedSubgroupOps;
            if (p11->maxMultiviewViewCount > 6) p11->maxMultiviewViewCount = 6;
            if (p11->maxMultiviewInstanceIndex > ((1u << 27) - 1u)) {
                p11->maxMultiviewInstanceIndex = (1u << 27) - 1u;
            }
            p11->protectedNoFault = VK_FALSE;
            if (p11->maxPerSetDescriptors > 1024) p11->maxPerSetDescriptors = 1024;
        } else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES) {
            VkPhysicalDeviceMaintenance3Properties* m3 =
                (VkPhysicalDeviceMaintenance3Properties*)s;
            if (m3->maxPerSetDescriptors > 1024) m3->maxPerSetDescriptors = 1024;
        } else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_PROPERTIES) {
            VkPhysicalDeviceMultiviewProperties* mv = (VkPhysicalDeviceMultiviewProperties*)s;
            if (mv->maxMultiviewViewCount > 6) mv->maxMultiviewViewCount = 6;
            if (mv->maxMultiviewInstanceIndex > ((1u << 27) - 1u)) {
                mv->maxMultiviewInstanceIndex = (1u << 27) - 1u;
            }
        } else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES) {
            VkPhysicalDeviceSubgroupProperties* sp = (VkPhysicalDeviceSubgroupProperties*)s;
            if (sp->subgroupSize < 4) sp->subgroupSize = 4;
            if (sp->subgroupSize > 64) sp->subgroupSize = 64;
            sp->supportedStages &= kSupportedSubgroupStages;
            sp->supportedOperations &= kSupportedSubgroupOps;
        } else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES) {
            VkPhysicalDeviceVulkan12Properties* p12 = (VkPhysicalDeviceVulkan12Properties*)s;
            p12->framebufferIntegerColorSampleCounts &= kSupportedSamples;
            p12->filterMinmaxSingleComponentFormats = VK_FALSE;
            p12->filterMinmaxImageComponentMapping = VK_FALSE;
            p12->shaderDenormFlushToZeroFloat16 = VK_FALSE;
            p12->shaderDenormFlushToZeroFloat32 = VK_FALSE;
            p12->shaderDenormFlushToZeroFloat64 = VK_FALSE;
            p12->shaderDenormPreserveFloat64 = VK_FALSE;
            p12->shaderRoundingModeRTEFloat64 = VK_FALSE;
            p12->shaderRoundingModeRTZFloat16 = VK_FALSE;
            p12->shaderRoundingModeRTZFloat32 = VK_FALSE;
            p12->shaderRoundingModeRTZFloat64 = VK_FALSE;
            p12->shaderSignedZeroInfNanPreserveFloat64 = VK_FALSE;
            if (p12->maxUpdateAfterBindDescriptorsInAllPools > 500000) {
                p12->maxUpdateAfterBindDescriptorsInAllPools = 500000;
            }
            if (p12->maxPerStageDescriptorUpdateAfterBindSamplers > 500000) {
                p12->maxPerStageDescriptorUpdateAfterBindSamplers = 500000;
            }
            if (p12->maxPerStageDescriptorUpdateAfterBindUniformBuffers > 500000) {
                p12->maxPerStageDescriptorUpdateAfterBindUniformBuffers = 500000;
            }
            if (p12->maxPerStageDescriptorUpdateAfterBindStorageBuffers > 500000) {
                p12->maxPerStageDescriptorUpdateAfterBindStorageBuffers = 500000;
            }
            if (p12->maxPerStageDescriptorUpdateAfterBindSampledImages > 500000) {
                p12->maxPerStageDescriptorUpdateAfterBindSampledImages = 500000;
            }
            if (p12->maxPerStageDescriptorUpdateAfterBindStorageImages > 500000) {
                p12->maxPerStageDescriptorUpdateAfterBindStorageImages = 500000;
            }
            if (p12->maxPerStageDescriptorUpdateAfterBindInputAttachments > 8) {
                p12->maxPerStageDescriptorUpdateAfterBindInputAttachments = 8;
            }
            if (p12->maxPerStageUpdateAfterBindResources > 500000) {
                p12->maxPerStageUpdateAfterBindResources = 500000;
            }
            if (p12->maxDescriptorSetUpdateAfterBindSamplers > 500000) {
                p12->maxDescriptorSetUpdateAfterBindSamplers = 500000;
            }
            if (p12->maxDescriptorSetUpdateAfterBindUniformBuffers > 500000) {
                p12->maxDescriptorSetUpdateAfterBindUniformBuffers = 500000;
            }
            if (p12->maxDescriptorSetUpdateAfterBindUniformBuffersDynamic > 16) {
                p12->maxDescriptorSetUpdateAfterBindUniformBuffersDynamic = 16;
            }
            if (p12->maxDescriptorSetUpdateAfterBindStorageBuffers > 500000) {
                p12->maxDescriptorSetUpdateAfterBindStorageBuffers = 500000;
            }
            if (p12->maxDescriptorSetUpdateAfterBindStorageBuffersDynamic > 16) {
                p12->maxDescriptorSetUpdateAfterBindStorageBuffersDynamic = 16;
            }
            if (p12->maxDescriptorSetUpdateAfterBindSampledImages > 500000) {
                p12->maxDescriptorSetUpdateAfterBindSampledImages = 500000;
            }
            if (p12->maxDescriptorSetUpdateAfterBindStorageImages > 500000) {
                p12->maxDescriptorSetUpdateAfterBindStorageImages = 500000;
            }
            if (p12->maxDescriptorSetUpdateAfterBindInputAttachments > 8) {
                p12->maxDescriptorSetUpdateAfterBindInputAttachments = 8;
            }
        } else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES) {
            VkPhysicalDeviceDescriptorIndexingProperties* di =
                (VkPhysicalDeviceDescriptorIndexingProperties*)s;
            if (di->maxUpdateAfterBindDescriptorsInAllPools > 500000) {
                di->maxUpdateAfterBindDescriptorsInAllPools = 500000;
            }
            if (di->maxPerStageDescriptorUpdateAfterBindSamplers > 500000) {
                di->maxPerStageDescriptorUpdateAfterBindSamplers = 500000;
            }
            if (di->maxPerStageDescriptorUpdateAfterBindUniformBuffers > 500000) {
                di->maxPerStageDescriptorUpdateAfterBindUniformBuffers = 500000;
            }
            if (di->maxPerStageDescriptorUpdateAfterBindStorageBuffers > 500000) {
                di->maxPerStageDescriptorUpdateAfterBindStorageBuffers = 500000;
            }
            if (di->maxPerStageDescriptorUpdateAfterBindSampledImages > 500000) {
                di->maxPerStageDescriptorUpdateAfterBindSampledImages = 500000;
            }
            if (di->maxPerStageDescriptorUpdateAfterBindStorageImages > 500000) {
                di->maxPerStageDescriptorUpdateAfterBindStorageImages = 500000;
            }
            if (di->maxPerStageDescriptorUpdateAfterBindInputAttachments > 8) {
                di->maxPerStageDescriptorUpdateAfterBindInputAttachments = 8;
            }
            if (di->maxPerStageUpdateAfterBindResources > 500000) {
                di->maxPerStageUpdateAfterBindResources = 500000;
            }
            if (di->maxDescriptorSetUpdateAfterBindSamplers > 500000) {
                di->maxDescriptorSetUpdateAfterBindSamplers = 500000;
            }
            if (di->maxDescriptorSetUpdateAfterBindUniformBuffers > 500000) {
                di->maxDescriptorSetUpdateAfterBindUniformBuffers = 500000;
            }
            if (di->maxDescriptorSetUpdateAfterBindUniformBuffersDynamic > 16) {
                di->maxDescriptorSetUpdateAfterBindUniformBuffersDynamic = 16;
            }
            if (di->maxDescriptorSetUpdateAfterBindStorageBuffers > 500000) {
                di->maxDescriptorSetUpdateAfterBindStorageBuffers = 500000;
            }
            if (di->maxDescriptorSetUpdateAfterBindStorageBuffersDynamic > 16) {
                di->maxDescriptorSetUpdateAfterBindStorageBuffersDynamic = 16;
            }
            if (di->maxDescriptorSetUpdateAfterBindSampledImages > 500000) {
                di->maxDescriptorSetUpdateAfterBindSampledImages = 500000;
            }
            if (di->maxDescriptorSetUpdateAfterBindStorageImages > 500000) {
                di->maxDescriptorSetUpdateAfterBindStorageImages = 500000;
            }
            if (di->maxDescriptorSetUpdateAfterBindInputAttachments > 8) {
                di->maxDescriptorSetUpdateAfterBindInputAttachments = 8;
            }
        } else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES) {
            VkPhysicalDeviceFloatControlsProperties* fc =
                (VkPhysicalDeviceFloatControlsProperties*)s;
            fc->shaderDenormFlushToZeroFloat16 = VK_FALSE;
            fc->shaderDenormFlushToZeroFloat32 = VK_FALSE;
            fc->shaderDenormFlushToZeroFloat64 = VK_FALSE;
            fc->shaderDenormPreserveFloat64 = VK_FALSE;
            fc->shaderRoundingModeRTEFloat64 = VK_FALSE;
            fc->shaderRoundingModeRTZFloat16 = VK_FALSE;
            fc->shaderRoundingModeRTZFloat32 = VK_FALSE;
            fc->shaderRoundingModeRTZFloat64 = VK_FALSE;
            fc->shaderSignedZeroInfNanPreserveFloat64 = VK_FALSE;
        } else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES) {
            VkPhysicalDeviceVulkan13Properties* p13 = (VkPhysicalDeviceVulkan13Properties*)s;
            if (p13->minSubgroupSize < 4) p13->minSubgroupSize = 4;
            if (p13->minSubgroupSize > 64) p13->minSubgroupSize = 64;
            if (p13->maxSubgroupSize < 4) p13->maxSubgroupSize = 4;
            if (p13->maxSubgroupSize > 64) p13->maxSubgroupSize = 64;
            if (p13->minSubgroupSize > p13->maxSubgroupSize) {
                p13->minSubgroupSize = p13->maxSubgroupSize;
            }
            if (p13->maxComputeWorkgroupSubgroups > 256) p13->maxComputeWorkgroupSubgroups = 256;
            p13->requiredSubgroupSizeStages &= VK_SHADER_STAGE_COMPUTE_BIT;
            if (p13->storageTexelBufferOffsetAlignmentBytes < 64) {
                p13->storageTexelBufferOffsetAlignmentBytes = 64;
            }
            if (p13->uniformTexelBufferOffsetAlignmentBytes < 64) {
                p13->uniformTexelBufferOffsetAlignmentBytes = 64;
            }
            if (p13->maxInlineUniformBlockSize > 256) p13->maxInlineUniformBlockSize = 256;
            if (p13->maxPerStageDescriptorInlineUniformBlocks > 4) {
                p13->maxPerStageDescriptorInlineUniformBlocks = 4;
            }
            if (p13->maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks > 4) {
                p13->maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks = 4;
            }
            if (p13->maxDescriptorSetInlineUniformBlocks > 4) {
                p13->maxDescriptorSetInlineUniformBlocks = 4;
            }
            if (p13->maxDescriptorSetUpdateAfterBindInlineUniformBlocks > 4) {
                p13->maxDescriptorSetUpdateAfterBindInlineUniformBlocks = 4;
            }
            if (p13->maxInlineUniformTotalSize > 1024) {
                p13->maxInlineUniformTotalSize = 1024;
            }
        } else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_PROPERTIES) {
            VkPhysicalDeviceInlineUniformBlockProperties* iu =
                (VkPhysicalDeviceInlineUniformBlockProperties*)s;
            if (iu->maxInlineUniformBlockSize > 256) iu->maxInlineUniformBlockSize = 256;
            if (iu->maxPerStageDescriptorInlineUniformBlocks > 4) {
                iu->maxPerStageDescriptorInlineUniformBlocks = 4;
            }
            if (iu->maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks > 4) {
                iu->maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks = 4;
            }
            if (iu->maxDescriptorSetInlineUniformBlocks > 4) {
                iu->maxDescriptorSetInlineUniformBlocks = 4;
            }
            if (iu->maxDescriptorSetUpdateAfterBindInlineUniformBlocks > 4) {
                iu->maxDescriptorSetUpdateAfterBindInlineUniformBlocks = 4;
            }
#ifdef VK_VERSION_1_4
        } else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_PROPERTIES) {
            VkPhysicalDeviceVulkan14Properties* p14 = (VkPhysicalDeviceVulkan14Properties*)s;
            if (p14->maxPushDescriptors > 32) p14->maxPushDescriptors = 32;
            p14->earlyFragmentSampleMaskTestBeforeSampleCounting = VK_FALSE;
            p14->fragmentShadingRateClampCombinerInputs = VK_FALSE;
            if (p14->maxCombinedImageSamplerDescriptorCount > 1) {
                p14->maxCombinedImageSamplerDescriptorCount = 1;
            }
#endif
#ifdef VK_KHR_maintenance5
        } else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_PROPERTIES_KHR) {
            VkPhysicalDeviceMaintenance5PropertiesKHR* m5 =
                (VkPhysicalDeviceMaintenance5PropertiesKHR*)s;
            m5->earlyFragmentSampleMaskTestBeforeSampleCounting = VK_FALSE;
#endif
#ifdef VK_KHR_maintenance6
        } else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_PROPERTIES_KHR) {
            VkPhysicalDeviceMaintenance6PropertiesKHR* m6 =
                (VkPhysicalDeviceMaintenance6PropertiesKHR*)s;
            m6->fragmentShadingRateClampCombinerInputs = VK_FALSE;
            if (m6->maxCombinedImageSamplerDescriptorCount > 1) {
                m6->maxCombinedImageSamplerDescriptorCount = 1;
            }
#endif
#ifdef VK_KHR_maintenance7
        } else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_PROPERTIES_KHR) {
            VkPhysicalDeviceMaintenance7PropertiesKHR* m7 =
                (VkPhysicalDeviceMaintenance7PropertiesKHR*)s;
            m7->robustFragmentShadingRateAttachmentAccess = VK_FALSE;
            if (m7->maxDescriptorSetTotalUniformBuffersDynamic > 16) {
                m7->maxDescriptorSetTotalUniformBuffersDynamic = 16;
            }
            if (m7->maxDescriptorSetTotalStorageBuffersDynamic > 16) {
                m7->maxDescriptorSetTotalStorageBuffersDynamic = 16;
            }
            if (m7->maxDescriptorSetTotalBuffersDynamic > 32) {
                m7->maxDescriptorSetTotalBuffersDynamic = 32;
            }
            if (m7->maxDescriptorSetUpdateAfterBindTotalUniformBuffersDynamic > 16) {
                m7->maxDescriptorSetUpdateAfterBindTotalUniformBuffersDynamic = 16;
            }
            if (m7->maxDescriptorSetUpdateAfterBindTotalStorageBuffersDynamic > 16) {
                m7->maxDescriptorSetUpdateAfterBindTotalStorageBuffersDynamic = 16;
            }
            if (m7->maxDescriptorSetUpdateAfterBindTotalBuffersDynamic > 32) {
                m7->maxDescriptorSetUpdateAfterBindTotalBuffersDynamic = 32;
            }
#endif
        } else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLE_LOCATIONS_PROPERTIES_EXT) {
            VkPhysicalDeviceSampleLocationsPropertiesEXT* sl =
                (VkPhysicalDeviceSampleLocationsPropertiesEXT*)s;
            sl->sampleLocationSampleCounts &= kSupportedSamples;
            if (sl->maxSampleLocationGridSize.width > 1) {
                sl->maxSampleLocationGridSize.width = 1;
            }
            if (sl->maxSampleLocationGridSize.height > 1) {
                sl->maxSampleLocationGridSize.height = 1;
            }
        } else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES_KHR) {
            VkPhysicalDevicePushDescriptorPropertiesKHR* pd =
                (VkPhysicalDevicePushDescriptorPropertiesKHR*)s;
            if (pd->maxPushDescriptors > 32) pd->maxPushDescriptors = 32;
        } else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES) {
            VkPhysicalDeviceSubgroupSizeControlProperties* sc =
                (VkPhysicalDeviceSubgroupSizeControlProperties*)s;
            if (sc->minSubgroupSize < 4) sc->minSubgroupSize = 4;
            if (sc->minSubgroupSize > 64) sc->minSubgroupSize = 64;
            if (sc->maxSubgroupSize < 4) sc->maxSubgroupSize = 4;
            if (sc->maxSubgroupSize > 64) sc->maxSubgroupSize = 64;
            if (sc->minSubgroupSize > sc->maxSubgroupSize) {
                sc->minSubgroupSize = sc->maxSubgroupSize;
            }
            if (sc->maxComputeWorkgroupSubgroups > 256) sc->maxComputeWorkgroupSubgroups = 256;
            sc->requiredSubgroupSizeStages &= VK_SHADER_STAGE_COMPUTE_BIT;
        } else if (s->sType ==
                   VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_PROPERTIES_EXT) {
            VkPhysicalDeviceExtendedDynamicState3PropertiesEXT* p =
                (VkPhysicalDeviceExtendedDynamicState3PropertiesEXT*)s;
            p->dynamicPrimitiveTopologyUnrestricted = VK_FALSE;
        } else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_PROPERTIES_EXT) {
            VkPhysicalDeviceMultiDrawPropertiesEXT* md = (VkPhysicalDeviceMultiDrawPropertiesEXT*)s;
            if (md->maxMultiDrawCount > 2048) md->maxMultiDrawCount = 2048;
        } else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_PROPERTIES) {
            VkPhysicalDeviceTexelBufferAlignmentProperties* tb =
                (VkPhysicalDeviceTexelBufferAlignmentProperties*)s;
            if (tb->storageTexelBufferOffsetAlignmentBytes < 64) {
                tb->storageTexelBufferOffsetAlignmentBytes = 64;
            }
            if (tb->uniformTexelBufferOffsetAlignmentBytes < 64) {
                tb->uniformTexelBufferOffsetAlignmentBytes = 64;
            }
        } else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_FILTER_MINMAX_PROPERTIES) {
            VkPhysicalDeviceSamplerFilterMinmaxProperties* mm =
                (VkPhysicalDeviceSamplerFilterMinmaxProperties*)s;
            mm->filterMinmaxSingleComponentFormats = VK_FALSE;
            mm->filterMinmaxImageComponentMapping = VK_FALSE;
        } else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_PROPERTIES) {
            VkPhysicalDeviceProtectedMemoryProperties* pm =
                (VkPhysicalDeviceProtectedMemoryProperties*)s;
            pm->protectedNoFault = VK_FALSE;
#ifdef VK_KHR_acceleration_structure
        } else if (s->sType ==
                   VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR) {
            VkPhysicalDeviceAccelerationStructurePropertiesKHR* as =
                (VkPhysicalDeviceAccelerationStructurePropertiesKHR*)s;
            if (as->maxGeometryCount > (1ULL << 24)) as->maxGeometryCount = 1ULL << 24;
            if (as->maxInstanceCount > (1ULL << 24)) as->maxInstanceCount = 1ULL << 24;
            if (as->maxPrimitiveCount > (1ULL << 29)) as->maxPrimitiveCount = 1ULL << 29;
            if (as->maxPerStageDescriptorAccelerationStructures > 500000) {
                as->maxPerStageDescriptorAccelerationStructures = 500000;
            }
            if (as->maxPerStageDescriptorUpdateAfterBindAccelerationStructures > 500000) {
                as->maxPerStageDescriptorUpdateAfterBindAccelerationStructures = 500000;
            }
            if (as->maxDescriptorSetAccelerationStructures > 500000) {
                as->maxDescriptorSetAccelerationStructures = 500000;
            }
            if (as->maxDescriptorSetUpdateAfterBindAccelerationStructures > 500000) {
                as->maxDescriptorSetUpdateAfterBindAccelerationStructures = 500000;
            }
            if (as->minAccelerationStructureScratchOffsetAlignment < 256) {
                as->minAccelerationStructureScratchOffsetAlignment = 256;
            }
#endif
#ifdef VK_EXT_transform_feedback
        } else if (s->sType ==
                   VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_PROPERTIES_EXT) {
            VkPhysicalDeviceTransformFeedbackPropertiesEXT* tf =
                (VkPhysicalDeviceTransformFeedbackPropertiesEXT*)s;
            if (tf->maxTransformFeedbackStreams > 4) tf->maxTransformFeedbackStreams = 4;
            if (tf->maxTransformFeedbackBuffers > 4) tf->maxTransformFeedbackBuffers = 4;
            if (tf->maxTransformFeedbackBufferSize > (1ULL << 30)) {
                tf->maxTransformFeedbackBufferSize = 1ULL << 30;
            }
            if (tf->maxTransformFeedbackStreamDataSize > 512) {
                tf->maxTransformFeedbackStreamDataSize = 512;
            }
            if (tf->maxTransformFeedbackBufferDataSize > 512) {
                tf->maxTransformFeedbackBufferDataSize = 512;
            }
            if (tf->maxTransformFeedbackBufferDataStride > 2048) {
                tf->maxTransformFeedbackBufferDataStride = 2048;
            }
#endif
#ifdef VK_EXT_custom_border_color
        } else if (s->sType ==
                   VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_PROPERTIES_EXT) {
            VkPhysicalDeviceCustomBorderColorPropertiesEXT* cb =
                (VkPhysicalDeviceCustomBorderColorPropertiesEXT*)s;
            if (cb->maxCustomBorderColorSamplers > 4096) cb->maxCustomBorderColorSamplers = 4096;
#endif
#ifdef VK_KHR_maintenance9
        } else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_9_PROPERTIES_KHR) {
            VkPhysicalDeviceMaintenance9PropertiesKHR* m9 =
                (VkPhysicalDeviceMaintenance9PropertiesKHR*)s;
            m9->image2DViewOf3DSparse = VK_FALSE;
#endif
#ifdef VK_KHR_maintenance10
        } else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_10_PROPERTIES_KHR) {
            VkPhysicalDeviceMaintenance10PropertiesKHR* m10 =
                (VkPhysicalDeviceMaintenance10PropertiesKHR*)s;
            m10->resolveSrgbFormatSupportsTransferFunctionControl = VK_FALSE;
#endif
#ifdef VK_EXT_descriptor_buffer
        } else if (s->sType ==
                   VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT) {
            VkPhysicalDeviceDescriptorBufferPropertiesEXT* db =
                (VkPhysicalDeviceDescriptorBufferPropertiesEXT*)s;
            db->allowSamplerImageViewPostSubmitCreation = VK_FALSE;
            if (db->descriptorBufferOffsetAlignment < 16) {
                db->descriptorBufferOffsetAlignment = 16;
            }
            if (db->maxDescriptorBufferBindings > 8) db->maxDescriptorBufferBindings = 8;
            if (db->maxResourceDescriptorBufferBindings > 8) {
                db->maxResourceDescriptorBufferBindings = 8;
            }
            if (db->maxSamplerDescriptorBufferBindings > 8) {
                db->maxSamplerDescriptorBufferBindings = 8;
            }
            if (db->maxEmbeddedImmutableSamplerBindings > 8) {
                db->maxEmbeddedImmutableSamplerBindings = 8;
            }
            if (db->maxEmbeddedImmutableSamplers > 4096) db->maxEmbeddedImmutableSamplers = 4096;
            if (db->maxSamplerDescriptorBufferRange > 0xFFFFFFFFULL) {
                db->maxSamplerDescriptorBufferRange = 0xFFFFFFFFULL;
            }
            if (db->maxResourceDescriptorBufferRange > 0xFFFFFFFFULL) {
                db->maxResourceDescriptorBufferRange = 0xFFFFFFFFULL;
            }
            if (db->samplerDescriptorBufferAddressSpaceSize > 0xFFFFFFFFULL) {
                db->samplerDescriptorBufferAddressSpaceSize = 0xFFFFFFFFULL;
            }
            if (db->resourceDescriptorBufferAddressSpaceSize > 0xFFFFFFFFULL) {
                db->resourceDescriptorBufferAddressSpaceSize = 0xFFFFFFFFULL;
            }
            if (db->descriptorBufferAddressSpaceSize > 0xFFFFFFFFULL) {
                db->descriptorBufferAddressSpaceSize = 0xFFFFFFFFULL;
            }
#endif
#ifdef VK_KHR_compute_shader_derivatives
        } else if (s->sType ==
                   VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_PROPERTIES_KHR) {
            VkPhysicalDeviceComputeShaderDerivativesPropertiesKHR* csd =
                (VkPhysicalDeviceComputeShaderDerivativesPropertiesKHR*)s;
            csd->meshAndTaskShaderDerivatives = VK_FALSE;
#endif
#ifdef VK_KHR_pipeline_binary
        } else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_PROPERTIES_KHR) {
            VkPhysicalDevicePipelineBinaryPropertiesKHR* pb =
                (VkPhysicalDevicePipelineBinaryPropertiesKHR*)s;
            pb->pipelineBinaryPrefersInternalCache = VK_FALSE;
            pb->pipelineBinaryPrecompiledInternalCache = VK_FALSE;
            pb->pipelineBinaryCompressedData = VK_FALSE;
#endif
        }
        s = s->pNext;
    }
}

static int is_compressed_format(VkFormat f) {
    return (f >= VK_FORMAT_BC1_RGB_UNORM_BLOCK && f <= VK_FORMAT_ASTC_12x12_SRGB_BLOCK);
}

static int is_ycbcr_format(VkFormat f) {
    return (f >= VK_FORMAT_G8B8G8R8_422_UNORM && f <= VK_FORMAT_G16_B16_R16_3PLANE_444_UNORM);
}

static int is_multiplane_ycbcr_format(VkFormat f) {
    switch (f) {
        case VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM:
        case VK_FORMAT_G8_B8R8_2PLANE_420_UNORM:
        case VK_FORMAT_G8_B8_R8_3PLANE_422_UNORM:
        case VK_FORMAT_G8_B8R8_2PLANE_422_UNORM:
        case VK_FORMAT_G8_B8_R8_3PLANE_444_UNORM:
        case VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_420_UNORM_3PACK16:
        case VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16:
        case VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_422_UNORM_3PACK16:
        case VK_FORMAT_G10X6_B10X6R10X6_2PLANE_422_UNORM_3PACK16:
        case VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_444_UNORM_3PACK16:
        case VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_420_UNORM_3PACK16:
        case VK_FORMAT_G12X4_B12X4R12X4_2PLANE_420_UNORM_3PACK16:
        case VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_422_UNORM_3PACK16:
        case VK_FORMAT_G12X4_B12X4R12X4_2PLANE_422_UNORM_3PACK16:
        case VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_444_UNORM_3PACK16:
        case VK_FORMAT_G16_B16_R16_3PLANE_420_UNORM:
        case VK_FORMAT_G16_B16R16_2PLANE_420_UNORM:
        case VK_FORMAT_G16_B16_R16_3PLANE_422_UNORM:
        case VK_FORMAT_G16_B16R16_2PLANE_422_UNORM:
        case VK_FORMAT_G16_B16_R16_3PLANE_444_UNORM:
            return 1;
        default:
            return 0;
    }
}

static void clamp_image_format_properties(
    VkFormat format,
    VkImageType type,
    VkImageTiling tiling,
    VkImageCreateFlags flags,
    VkImageFormatProperties* p) {
    if (!p) return;
    if (type == VK_IMAGE_TYPE_1D) {
        if (p->maxExtent.width > 16384) p->maxExtent.width = 16384;
        if (p->maxExtent.height > 1) p->maxExtent.height = 1;
        if (p->maxExtent.depth > 1) p->maxExtent.depth = 1;
        if (p->maxMipLevels > 15) p->maxMipLevels = 15;
        if (p->maxArrayLayers > 2048) p->maxArrayLayers = 2048;
    } else if (type == VK_IMAGE_TYPE_2D) {
        if (p->maxExtent.width > 16384) p->maxExtent.width = 16384;
        if (p->maxExtent.height > 16384) p->maxExtent.height = 16384;
        if (p->maxExtent.depth > 1) p->maxExtent.depth = 1;
        uint32_t max_mips = is_multiplane_ycbcr_format(format) ? 1u : 15u;
        if (p->maxMipLevels > max_mips) p->maxMipLevels = max_mips;
        if (p->maxArrayLayers > 2048) p->maxArrayLayers = 2048;
    } else if (type == VK_IMAGE_TYPE_3D) {
        if (p->maxExtent.width > 2048) p->maxExtent.width = 2048;
        if (p->maxExtent.height > 2048) p->maxExtent.height = 2048;
        if (p->maxExtent.depth > 2048) p->maxExtent.depth = 2048;
        if (p->maxMipLevels > 12) p->maxMipLevels = 12;
        if (p->maxArrayLayers > 1) p->maxArrayLayers = 1;
    }
    if (tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT && p->maxMipLevels > 1) {
        p->maxMipLevels = 1;
    }
    int supports_4x =
        (type == VK_IMAGE_TYPE_2D) &&
        !is_compressed_format(format) &&
        !is_ycbcr_format(format) &&
        format != VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 &&
        format != VK_FORMAT_R10X6_UNORM_PACK16 &&
        format != VK_FORMAT_R10X6G10X6_UNORM_2PACK16 &&
        tiling != VK_IMAGE_TILING_LINEAR &&
        tiling != VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT &&
        (flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) == 0;
    p->sampleCounts &=
        supports_4x ? (VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT) : VK_SAMPLE_COUNT_1_BIT;
}

LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL compat_PreInstanceEnumerateInstanceExtensionProperties(
    const VkEnumerateInstanceExtensionPropertiesChain* pChain,
    const char* pLayerName,
    uint32_t* pPropertyCount,
    VkExtensionProperties* pProperties) {
    if (!pChain || !pChain->pfnNextLayer || !pPropertyCount) return VK_ERROR_INITIALIZATION_FAILED;
    if (pLayerName != NULL) {
        return pChain->pfnNextLayer(pChain->pNextLink, pLayerName, pPropertyCount, pProperties);
    }

    uint32_t raw_count = 0;
    VkResult res = pChain->pfnNextLayer(pChain->pNextLink, NULL, &raw_count, NULL);
    if (res != VK_SUCCESS) return res;

    uint32_t alloc_count = raw_count ? raw_count : 1u;
    VkExtensionProperties* raw =
        (VkExtensionProperties*)calloc((size_t)alloc_count, sizeof(VkExtensionProperties));
    if (!raw) return VK_ERROR_OUT_OF_HOST_MEMORY;
    res = pChain->pfnNextLayer(pChain->pNextLink, NULL, &raw_count, raw);
    if (res != VK_SUCCESS && res != VK_INCOMPLETE) {
        free(raw);
        return res;
    }
    if (raw_count > alloc_count) raw_count = alloc_count;

    uint32_t filtered_count = 0;
    for (uint32_t i = 0; i < raw_count; ++i) {
        if (is_allowed_instance_ext(raw[i].extensionName)) {
            if (pProperties && filtered_count < *pPropertyCount) {
                pProperties[filtered_count] = raw[i];
            }
            filtered_count++;
        }
    }
    free(raw);

    if (!pProperties) {
        *pPropertyCount = filtered_count;
        return VK_SUCCESS;
    }
    if (*pPropertyCount < filtered_count) {
        return VK_INCOMPLETE;
    }
    *pPropertyCount = filtered_count;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL compat_EnumerateDeviceExtensionProperties(
    VkPhysicalDevice physicalDevice,
    const char* pLayerName,
    uint32_t* pPropertyCount,
    VkExtensionProperties* pProperties) {
    InstanceData* id = find_instance(physicalDevice);
    if (!id || !id->EnumerateDeviceExtensionProperties || !pPropertyCount) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pLayerName != NULL) {
        return id->EnumerateDeviceExtensionProperties(physicalDevice, pLayerName, pPropertyCount, pProperties);
    }

    uint32_t raw_count = 0;
    VkResult res = id->EnumerateDeviceExtensionProperties(physicalDevice, NULL, &raw_count, NULL);
    if (res != VK_SUCCESS) return res;

    uint32_t alloc_count = raw_count ? raw_count : 1u;
    VkExtensionProperties* raw =
        (VkExtensionProperties*)calloc((size_t)alloc_count, sizeof(VkExtensionProperties));
    if (!raw) return VK_ERROR_OUT_OF_HOST_MEMORY;
    res = id->EnumerateDeviceExtensionProperties(physicalDevice, NULL, &raw_count, raw);
    if (res != VK_SUCCESS && res != VK_INCOMPLETE) {
        free(raw);
        return res;
    }
    if (raw_count > alloc_count) raw_count = alloc_count;

    uint32_t filtered_count = 0;
    for (uint32_t i = 0; i < raw_count; ++i) {
        if (is_allowed_device_ext(raw[i].extensionName)) {
            if (pProperties && filtered_count < *pPropertyCount) {
                pProperties[filtered_count] = raw[i];
            }
            filtered_count++;
        }
    }
    free(raw);

    if (!pProperties) {
        *pPropertyCount = filtered_count;
        return VK_SUCCESS;
    }
    if (*pPropertyCount < filtered_count) {
        return VK_INCOMPLETE;
    }
    *pPropertyCount = filtered_count;
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL compat_GetPhysicalDeviceFeatures(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceFeatures* pFeatures) {
    InstanceData* id = find_instance(physicalDevice);
    if (!id || !id->GetPhysicalDeviceFeatures) return;
    id->GetPhysicalDeviceFeatures(physicalDevice, pFeatures);
    clamp_features_10(pFeatures);
}

static VKAPI_ATTR void VKAPI_CALL compat_GetPhysicalDeviceFeatures2(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceFeatures2* pFeatures) {
    InstanceData* id = find_instance(physicalDevice);
    if (!id || !id->GetPhysicalDeviceFeatures2) return;
    id->GetPhysicalDeviceFeatures2(physicalDevice, pFeatures);
    if (pFeatures) {
        clamp_features_10(&pFeatures->features);
        clamp_features_pnext(pFeatures->pNext);
    }
}

static VKAPI_ATTR void VKAPI_CALL compat_GetPhysicalDeviceFeatures2KHR(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceFeatures2* pFeatures) {
    InstanceData* id = find_instance(physicalDevice);
    if (!id) return;
    if (id->GetPhysicalDeviceFeatures2KHR) {
        id->GetPhysicalDeviceFeatures2KHR(physicalDevice, pFeatures);
    } else if (id->GetPhysicalDeviceFeatures2) {
        id->GetPhysicalDeviceFeatures2(physicalDevice, pFeatures);
    } else {
        return;
    }
    if (pFeatures) {
        clamp_features_10(&pFeatures->features);
        clamp_features_pnext(pFeatures->pNext);
    }
}

static VKAPI_ATTR void VKAPI_CALL compat_GetPhysicalDeviceProperties(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceProperties* pProperties) {
    InstanceData* id = find_instance(physicalDevice);
    if (!id || !id->GetPhysicalDeviceProperties) return;
    id->GetPhysicalDeviceProperties(physicalDevice, pProperties);
    clamp_properties_10(pProperties);
}

static void compat_get_physical_device_properties2_impl(
    PFN_vkGetPhysicalDeviceProperties2 fn,
    VkPhysicalDevice physicalDevice,
    VkPhysicalDeviceProperties2* pProperties) {
#if defined(VK_VERSION_1_4) || defined(VK_EXT_host_image_copy)
    HicSavedCaps saved[8];
    uint32_t saved_count = 0;
    if (pProperties) {
        VkBaseOutStructure* s = (VkBaseOutStructure*)pProperties->pNext;
        while (s && saved_count < 8) {
#ifdef VK_VERSION_1_4
            if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_PROPERTIES) {
                VkPhysicalDeviceVulkan14Properties* p14 = (VkPhysicalDeviceVulkan14Properties*)s;
                saved[saved_count].node = s;
                saved[saved_count].src_cap = p14->copySrcLayoutCount;
                saved[saved_count].dst_cap = p14->copyDstLayoutCount;
                saved_count++;
            }
#endif
#ifdef VK_EXT_host_image_copy
            if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_PROPERTIES_EXT) {
                VkPhysicalDeviceHostImageCopyPropertiesEXT* hic =
                    (VkPhysicalDeviceHostImageCopyPropertiesEXT*)s;
                saved[saved_count].node = s;
                saved[saved_count].src_cap = hic->copySrcLayoutCount;
                saved[saved_count].dst_cap = hic->copyDstLayoutCount;
                saved_count++;
            }
#elif defined(VK_VERSION_1_4)
            if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_PROPERTIES) {
                VkPhysicalDeviceHostImageCopyProperties* hic =
                    (VkPhysicalDeviceHostImageCopyProperties*)s;
                saved[saved_count].node = s;
                saved[saved_count].src_cap = hic->copySrcLayoutCount;
                saved[saved_count].dst_cap = hic->copyDstLayoutCount;
                saved_count++;
            }
#endif
            s = s->pNext;
        }
    }
#endif
    fn(physicalDevice, pProperties);
    if (pProperties) {
        clamp_properties_10(&pProperties->properties);
        clamp_properties_pnext(pProperties->pNext);
#if defined(VK_VERSION_1_4) || defined(VK_EXT_host_image_copy)
        for (uint32_t i = 0; i < saved_count; ++i) {
            query_and_filter_hic_node(
                fn, physicalDevice, saved[i].node, saved[i].src_cap, saved[i].dst_cap);
        }
#endif
    }
}

static VKAPI_ATTR void VKAPI_CALL compat_GetPhysicalDeviceProperties2(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceProperties2* pProperties) {
    InstanceData* id = find_instance(physicalDevice);
    if (!id || !id->GetPhysicalDeviceProperties2) return;
    compat_get_physical_device_properties2_impl(
        id->GetPhysicalDeviceProperties2, physicalDevice, pProperties);
}

static VKAPI_ATTR void VKAPI_CALL compat_GetPhysicalDeviceProperties2KHR(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceProperties2* pProperties) {
    InstanceData* id = find_instance(physicalDevice);
    if (!id) return;
    PFN_vkGetPhysicalDeviceProperties2 fn = id->GetPhysicalDeviceProperties2KHR
        ? id->GetPhysicalDeviceProperties2KHR
        : id->GetPhysicalDeviceProperties2;
    if (!fn) return;
    compat_get_physical_device_properties2_impl(fn, physicalDevice, pProperties);
}

static VKAPI_ATTR void VKAPI_CALL compat_GetPhysicalDeviceMultisamplePropertiesEXT(
    VkPhysicalDevice physicalDevice,
    VkSampleCountFlagBits samples,
    VkMultisamplePropertiesEXT* pMultisampleProperties) {
    InstanceData* id = find_instance(physicalDevice);
    if (id && id->GetPhysicalDeviceMultisamplePropertiesEXT) {
        id->GetPhysicalDeviceMultisamplePropertiesEXT(
            physicalDevice, samples, pMultisampleProperties);
    }
    if (pMultisampleProperties) {
        int supported = (samples & (VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT)) != 0;
        if (!supported) {
            pMultisampleProperties->maxSampleLocationGridSize.width = 0;
            pMultisampleProperties->maxSampleLocationGridSize.height = 0;
        } else {
            if (pMultisampleProperties->maxSampleLocationGridSize.width > 1) {
                pMultisampleProperties->maxSampleLocationGridSize.width = 1;
            }
            if (pMultisampleProperties->maxSampleLocationGridSize.height > 1) {
                pMultisampleProperties->maxSampleLocationGridSize.height = 1;
            }
        }
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL compat_GetPhysicalDeviceImageFormatProperties(
    VkPhysicalDevice physicalDevice,
    VkFormat format,
    VkImageType type,
    VkImageTiling tiling,
    VkImageUsageFlags usage,
    VkImageCreateFlags flags,
    VkImageFormatProperties* pImageFormatProperties) {
    InstanceData* id = find_instance(physicalDevice);
    if (!id || !id->GetPhysicalDeviceImageFormatProperties) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkResult res = id->GetPhysicalDeviceImageFormatProperties(
        physicalDevice, format, type, tiling, usage, flags, pImageFormatProperties);
    if (res == VK_SUCCESS && pImageFormatProperties) {
        clamp_image_format_properties(format, type, tiling, flags, pImageFormatProperties);
    }
    return res;
}

static VKAPI_ATTR VkResult VKAPI_CALL compat_GetPhysicalDeviceImageFormatProperties2(
    VkPhysicalDevice physicalDevice,
    const VkPhysicalDeviceImageFormatInfo2* pImageFormatInfo,
    VkImageFormatProperties2* pImageFormatProperties) {
    InstanceData* id = find_instance(physicalDevice);
    if (!id || !id->GetPhysicalDeviceImageFormatProperties2) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkResult res = id->GetPhysicalDeviceImageFormatProperties2(
        physicalDevice, pImageFormatInfo, pImageFormatProperties);
    if (res == VK_SUCCESS && pImageFormatProperties && pImageFormatInfo) {
        clamp_image_format_properties(
            pImageFormatInfo->format,
            pImageFormatInfo->type,
            pImageFormatInfo->tiling,
            pImageFormatInfo->flags,
            &pImageFormatProperties->imageFormatProperties);
    }
    return res;
}

static VKAPI_ATTR VkResult VKAPI_CALL compat_GetPhysicalDeviceImageFormatProperties2KHR(
    VkPhysicalDevice physicalDevice,
    const VkPhysicalDeviceImageFormatInfo2* pImageFormatInfo,
    VkImageFormatProperties2* pImageFormatProperties) {
    InstanceData* id = find_instance(physicalDevice);
    if (!id) return VK_ERROR_INITIALIZATION_FAILED;
    PFN_vkGetPhysicalDeviceImageFormatProperties2 fn = id->GetPhysicalDeviceImageFormatProperties2KHR
        ? id->GetPhysicalDeviceImageFormatProperties2KHR
        : id->GetPhysicalDeviceImageFormatProperties2;
    if (!fn) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = fn(physicalDevice, pImageFormatInfo, pImageFormatProperties);
    if (res == VK_SUCCESS && pImageFormatProperties && pImageFormatInfo) {
        clamp_image_format_properties(
            pImageFormatInfo->format,
            pImageFormatInfo->type,
            pImageFormatInfo->tiling,
            pImageFormatInfo->flags,
            &pImageFormatProperties->imageFormatProperties);
    }
    return res;
}

static VkLayerInstanceCreateInfo* get_chain_info_instance(const VkInstanceCreateInfo* pCreateInfo) {
    VkLayerInstanceCreateInfo* chain = (VkLayerInstanceCreateInfo*)pCreateInfo->pNext;
    while (chain && !(chain->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO &&
                      chain->function == VK_LAYER_LINK_INFO)) {
        chain = (VkLayerInstanceCreateInfo*)chain->pNext;
    }
    return chain;
}

static VkLayerDeviceCreateInfo* get_chain_info_device(const VkDeviceCreateInfo* pCreateInfo) {
    VkLayerDeviceCreateInfo* chain = (VkLayerDeviceCreateInfo*)pCreateInfo->pNext;
    while (chain && !(chain->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO &&
                      chain->function == VK_LAYER_LINK_INFO)) {
        chain = (VkLayerDeviceCreateInfo*)chain->pNext;
    }
    return chain;
}

static VKAPI_ATTR VkResult VKAPI_CALL compat_CreateInstance(
    const VkInstanceCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkInstance* pInstance) {
    VkLayerInstanceCreateInfo* chain = get_chain_info_instance(pCreateInfo);
    if (!chain || !chain->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;

    PFN_vkGetInstanceProcAddr next_gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;

    PFN_vkCreateInstance next_create = (PFN_vkCreateInstance)next_gipa(VK_NULL_HANDLE, "vkCreateInstance");
    if (!next_create) return VK_ERROR_INITIALIZATION_FAILED;

    VkResult res = next_create(pCreateInfo, pAllocator, pInstance);
    if (res != VK_SUCCESS) return res;

    InstanceData* id = (InstanceData*)calloc(1, sizeof(InstanceData));
    if (!id) {
        PFN_vkDestroyInstance next_destroy =
            (PFN_vkDestroyInstance)next_gipa(*pInstance, "vkDestroyInstance");
        if (next_destroy) next_destroy(*pInstance, pAllocator);
        *pInstance = VK_NULL_HANDLE;
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    id->dispatch_key = get_dispatch_key(*pInstance);
    id->instance = *pInstance;
    id->next_gipa = next_gipa;
    id->DestroyInstance = (PFN_vkDestroyInstance)next_gipa(*pInstance, "vkDestroyInstance");
    id->EnumerateDeviceExtensionProperties =
        (PFN_vkEnumerateDeviceExtensionProperties)next_gipa(*pInstance, "vkEnumerateDeviceExtensionProperties");
    id->GetPhysicalDeviceFeatures =
        (PFN_vkGetPhysicalDeviceFeatures)next_gipa(*pInstance, "vkGetPhysicalDeviceFeatures");
    id->GetPhysicalDeviceFeatures2 =
        (PFN_vkGetPhysicalDeviceFeatures2)next_gipa(*pInstance, "vkGetPhysicalDeviceFeatures2");
    id->GetPhysicalDeviceFeatures2KHR =
        (PFN_vkGetPhysicalDeviceFeatures2KHR)next_gipa(*pInstance, "vkGetPhysicalDeviceFeatures2KHR");
    id->GetPhysicalDeviceProperties =
        (PFN_vkGetPhysicalDeviceProperties)next_gipa(*pInstance, "vkGetPhysicalDeviceProperties");
    id->GetPhysicalDeviceProperties2 =
        (PFN_vkGetPhysicalDeviceProperties2)next_gipa(*pInstance, "vkGetPhysicalDeviceProperties2");
    id->GetPhysicalDeviceProperties2KHR =
        (PFN_vkGetPhysicalDeviceProperties2KHR)next_gipa(*pInstance, "vkGetPhysicalDeviceProperties2KHR");
    id->GetPhysicalDeviceImageFormatProperties =
        (PFN_vkGetPhysicalDeviceImageFormatProperties)next_gipa(*pInstance, "vkGetPhysicalDeviceImageFormatProperties");
    id->GetPhysicalDeviceImageFormatProperties2 =
        (PFN_vkGetPhysicalDeviceImageFormatProperties2)next_gipa(*pInstance, "vkGetPhysicalDeviceImageFormatProperties2");
    id->GetPhysicalDeviceImageFormatProperties2KHR =
        (PFN_vkGetPhysicalDeviceImageFormatProperties2KHR)next_gipa(*pInstance, "vkGetPhysicalDeviceImageFormatProperties2KHR");
    id->GetPhysicalDeviceMultisamplePropertiesEXT =
        (PFN_vkGetPhysicalDeviceMultisamplePropertiesEXT)next_gipa(
            *pInstance, "vkGetPhysicalDeviceMultisamplePropertiesEXT");

    pthread_mutex_lock(&g_lock);
    id->next = g_instances;
    g_instances = id;
    pthread_mutex_unlock(&g_lock);

    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL compat_DestroyInstance(
    VkInstance instance, const VkAllocationCallbacks* pAllocator) {
    if (!instance) return;
    void* key = get_dispatch_key(instance);
    InstanceData* found = NULL;
    pthread_mutex_lock(&g_lock);
    InstanceData** pp = &g_instances;
    while (*pp) {
        if ((*pp)->dispatch_key == key) {
            found = *pp;
            *pp = found->next;
            break;
        }
        pp = &(*pp)->next;
    }
    pthread_mutex_unlock(&g_lock);
    if (found) {
        if (found->DestroyInstance) found->DestroyInstance(instance, pAllocator);
        free(found);
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL compat_CreateDevice(
    VkPhysicalDevice physicalDevice,
    const VkDeviceCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkDevice* pDevice) {
    VkLayerDeviceCreateInfo* chain = get_chain_info_device(pCreateInfo);
    if (!chain || !chain->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;

    PFN_vkGetInstanceProcAddr next_gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr next_gdpa = chain->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;

    PFN_vkCreateDevice next_create = (PFN_vkCreateDevice)next_gipa(VK_NULL_HANDLE, "vkCreateDevice");
    if (!next_create) return VK_ERROR_INITIALIZATION_FAILED;

    VkResult res = next_create(physicalDevice, pCreateInfo, pAllocator, pDevice);
    if (res != VK_SUCCESS) return res;

    DeviceData* dd = (DeviceData*)calloc(1, sizeof(DeviceData));
    if (!dd) {
        PFN_vkDestroyDevice next_destroy =
            (PFN_vkDestroyDevice)next_gdpa(*pDevice, "vkDestroyDevice");
        if (next_destroy) next_destroy(*pDevice, pAllocator);
        *pDevice = VK_NULL_HANDLE;
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    dd->dispatch_key = get_dispatch_key(*pDevice);
    dd->device = *pDevice;
    dd->next_gdpa = next_gdpa;
    dd->DestroyDevice = (PFN_vkDestroyDevice)next_gdpa(*pDevice, "vkDestroyDevice");

    pthread_mutex_lock(&g_lock);
    dd->next = g_devices;
    g_devices = dd;
    pthread_mutex_unlock(&g_lock);

    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL compat_DestroyDevice(
    VkDevice device, const VkAllocationCallbacks* pAllocator) {
    if (!device) return;
    void* key = get_dispatch_key(device);
    DeviceData* found = NULL;
    pthread_mutex_lock(&g_lock);
    DeviceData** pp = &g_devices;
    while (*pp) {
        if ((*pp)->dispatch_key == key) {
            found = *pp;
            *pp = found->next;
            break;
        }
        pp = &(*pp)->next;
    }
    pthread_mutex_unlock(&g_lock);
    if (found) {
        if (found->DestroyDevice) found->DestroyDevice(device, pAllocator);
        free(found);
    }
}

LAYER_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL compat_GetDeviceProcAddr(
    VkDevice device, const char* pName) {
    if (strcmp(pName, "vkGetDeviceProcAddr") == 0) return (PFN_vkVoidFunction)compat_GetDeviceProcAddr;
    if (strcmp(pName, "vkDestroyDevice") == 0) return (PFN_vkVoidFunction)compat_DestroyDevice;
    DeviceData* dd = device ? find_device(device) : NULL;
    if (!dd || !dd->next_gdpa) return NULL;
    return dd->next_gdpa(device, pName);
}

LAYER_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL compat_GetInstanceProcAddr(
    VkInstance instance, const char* pName) {
    if (strcmp(pName, "vkGetInstanceProcAddr") == 0) return (PFN_vkVoidFunction)compat_GetInstanceProcAddr;
    if (strcmp(pName, "vkCreateInstance") == 0) return (PFN_vkVoidFunction)compat_CreateInstance;
    if (strcmp(pName, "vkDestroyInstance") == 0) return (PFN_vkVoidFunction)compat_DestroyInstance;
    if (strcmp(pName, "vkCreateDevice") == 0) return (PFN_vkVoidFunction)compat_CreateDevice;
    if (strcmp(pName, "vkGetDeviceProcAddr") == 0) return (PFN_vkVoidFunction)compat_GetDeviceProcAddr;
    if (strcmp(pName, "vkEnumerateDeviceExtensionProperties") == 0) return (PFN_vkVoidFunction)compat_EnumerateDeviceExtensionProperties;
    if (strcmp(pName, "vkGetPhysicalDeviceFeatures") == 0) return (PFN_vkVoidFunction)compat_GetPhysicalDeviceFeatures;
    if (strcmp(pName, "vkGetPhysicalDeviceFeatures2") == 0) return (PFN_vkVoidFunction)compat_GetPhysicalDeviceFeatures2;
    if (strcmp(pName, "vkGetPhysicalDeviceFeatures2KHR") == 0) return (PFN_vkVoidFunction)compat_GetPhysicalDeviceFeatures2KHR;
    if (strcmp(pName, "vkGetPhysicalDeviceProperties") == 0) return (PFN_vkVoidFunction)compat_GetPhysicalDeviceProperties;
    if (strcmp(pName, "vkGetPhysicalDeviceProperties2") == 0) return (PFN_vkVoidFunction)compat_GetPhysicalDeviceProperties2;
    if (strcmp(pName, "vkGetPhysicalDeviceProperties2KHR") == 0) return (PFN_vkVoidFunction)compat_GetPhysicalDeviceProperties2KHR;
    if (strcmp(pName, "vkGetPhysicalDeviceImageFormatProperties") == 0) return (PFN_vkVoidFunction)compat_GetPhysicalDeviceImageFormatProperties;
    if (strcmp(pName, "vkGetPhysicalDeviceImageFormatProperties2") == 0) return (PFN_vkVoidFunction)compat_GetPhysicalDeviceImageFormatProperties2;
    if (strcmp(pName, "vkGetPhysicalDeviceImageFormatProperties2KHR") == 0) return (PFN_vkVoidFunction)compat_GetPhysicalDeviceImageFormatProperties2KHR;
    if (strcmp(pName, "vkGetPhysicalDeviceMultisamplePropertiesEXT") == 0) {
        return (PFN_vkVoidFunction)compat_GetPhysicalDeviceMultisamplePropertiesEXT;
    }

    InstanceData* id = instance ? find_instance(instance) : NULL;
    if (!id || !id->next_gipa) return NULL;
    return id->next_gipa(instance, pName);
}

LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(
    VkNegotiateLayerInterface* pVersionStruct) {
    if (!pVersionStruct || pVersionStruct->sType != LAYER_NEGOTIATE_INTERFACE_STRUCT) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pVersionStruct->loaderLayerInterfaceVersion > 2) {
        pVersionStruct->loaderLayerInterfaceVersion = 2;
    }
    pVersionStruct->pfnGetInstanceProcAddr = compat_GetInstanceProcAddr;
    pVersionStruct->pfnGetDeviceProcAddr = compat_GetDeviceProcAddr;
    pVersionStruct->pfnGetPhysicalDeviceProcAddr = NULL;
    return VK_SUCCESS;
}
