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

// Feature coherence between VROOOM and tools/vrooom_compat_layer.
// The layer masks another driver down to VROOOM, so its clamps applied to a
// driver that claims every feature must give exactly what VROOOM reports, and
// its extension allowlist must equal VROOOM's device extension list.

#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>

#if VK_HEADER_VERSION < 369

#include <stdio.h>

// Older headers lack some of the feature structs checked below.
int main(void) {
    puts("SKIP: needs third_party/Vulkan-Headers (header version 369)");
    return 0;
}

#else

// Included, not linked, to call the static clamp functions and the allowlist.
#include "../tools/vrooom_compat_layer/vrooom_compat_layer.c"

typedef struct {
    const char* name;
    VkStructureType sType;
    size_t size;  // Up to and including the last VkBool32.
} FeatureStruct;

#define ROW(type, stype, last) \
    { #type, stype, offsetof(type, last) + sizeof(VkBool32) }

static const FeatureStruct kFeatureStructs[] = {
    ROW(VkPhysicalDeviceSynchronization2Features, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES, synchronization2),
    ROW(VkPhysicalDeviceDynamicRenderingFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES, dynamicRendering),
    ROW(VkPhysicalDeviceBufferDeviceAddressFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES, bufferDeviceAddressMultiDevice),
    ROW(VkPhysicalDevice8BitStorageFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES, storagePushConstant8),
    ROW(VkPhysicalDevice16BitStorageFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES, storageInputOutput16),
    ROW(VkPhysicalDeviceShaderFloat16Int8Features, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES, shaderInt8),
    ROW(VkPhysicalDeviceShaderDrawParametersFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES, shaderDrawParameters),
    ROW(VkPhysicalDeviceShaderAtomicInt64Features, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES, shaderSharedInt64Atomics),
    ROW(VkPhysicalDeviceShaderAtomicFloatFeaturesEXT, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT, sparseImageFloat32AtomicAdd),
    ROW(VkPhysicalDeviceScalarBlockLayoutFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES, scalarBlockLayout),
    ROW(VkPhysicalDeviceUniformBufferStandardLayoutFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES, uniformBufferStandardLayout),
    ROW(VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES, shaderSubgroupExtendedTypes),
    ROW(VkPhysicalDeviceHostQueryResetFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES, hostQueryReset),
    ROW(VkPhysicalDeviceShaderDemoteToHelperInvocationFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES, shaderDemoteToHelperInvocation),
    ROW(VkPhysicalDeviceShaderTerminateInvocationFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_TERMINATE_INVOCATION_FEATURES, shaderTerminateInvocation),
    ROW(VkPhysicalDeviceMaintenance4Features, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES, maintenance4),
    ROW(VkPhysicalDeviceProvokingVertexFeaturesEXT, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT, transformFeedbackPreservesProvokingVertex),
    ROW(VkPhysicalDeviceTransformFeedbackFeaturesEXT, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT, geometryStreams),
    ROW(VkPhysicalDeviceMultiviewFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES, multiviewTessellationShader),
    ROW(VkPhysicalDeviceDeviceAddressCommandsFeaturesKHR, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_ADDRESS_COMMANDS_FEATURES_KHR, deviceAddressCommands),
    ROW(VkPhysicalDeviceProtectedMemoryFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_FEATURES, protectedMemory),
    ROW(VkPhysicalDeviceSamplerYcbcrConversionFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES, samplerYcbcrConversion),
    ROW(VkPhysicalDeviceVariablePointersFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VARIABLE_POINTERS_FEATURES, variablePointers),
    ROW(VkPhysicalDeviceDescriptorIndexingFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES, runtimeDescriptorArray),
    ROW(VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT, mutableDescriptorType),
    ROW(VkPhysicalDeviceDescriptorBufferFeaturesEXT, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT, descriptorBufferPushDescriptors),
    ROW(VkPhysicalDeviceImagelessFramebufferFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES, imagelessFramebuffer),
    ROW(VkPhysicalDeviceSeparateDepthStencilLayoutsFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES, separateDepthStencilLayouts),
    ROW(VkPhysicalDeviceTimelineSemaphoreFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES, timelineSemaphore),
    ROW(VkPhysicalDeviceVulkanMemoryModelFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES, vulkanMemoryModelAvailabilityVisibilityChains),
    ROW(VkPhysicalDeviceImageRobustnessFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES, robustImageAccess),
    ROW(VkPhysicalDeviceRobustness2FeaturesKHR, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_KHR, nullDescriptor),
    ROW(VkPhysicalDeviceInlineUniformBlockFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES, descriptorBindingInlineUniformBlockUpdateAfterBind),
    ROW(VkPhysicalDevicePipelineCreationCacheControlFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES, pipelineCreationCacheControl),
    ROW(VkPhysicalDevicePrivateDataFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES, privateData),
    ROW(VkPhysicalDeviceShaderIntegerDotProductFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES, shaderIntegerDotProduct),
    ROW(VkPhysicalDeviceSubgroupSizeControlFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES, computeFullSubgroups),
    ROW(VkPhysicalDeviceAccelerationStructureFeaturesKHR, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, descriptorBindingAccelerationStructureUpdateAfterBind),
    ROW(VkPhysicalDeviceRayQueryFeaturesKHR, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR, rayQuery),
    ROW(VkPhysicalDeviceTextureCompressionASTCHDRFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXTURE_COMPRESSION_ASTC_HDR_FEATURES, textureCompressionASTC_HDR),
    ROW(VkPhysicalDeviceZeroInitializeWorkgroupMemoryFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES, shaderZeroInitializeWorkgroupMemory),
    ROW(VkPhysicalDeviceDynamicRenderingLocalReadFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES, dynamicRenderingLocalRead),
    ROW(VkPhysicalDeviceGlobalPriorityQueryFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GLOBAL_PRIORITY_QUERY_FEATURES, globalPriorityQuery),
    ROW(VkPhysicalDeviceIndexTypeUint8Features, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES, indexTypeUint8),
    ROW(VkPhysicalDeviceMultiDrawFeaturesEXT, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_FEATURES_EXT, multiDraw),
    ROW(VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT, primitiveTopologyPatchListRestart),
    ROW(VkPhysicalDevice4444FormatsFeaturesEXT, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_4444_FORMATS_FEATURES_EXT, formatA4B4G4R4),
    ROW(VkPhysicalDeviceDepthClipControlFeaturesEXT, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT, depthClipControl),
    ROW(VkPhysicalDeviceCustomBorderColorFeaturesEXT, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT, customBorderColorWithoutFormat),
    ROW(VkPhysicalDeviceBorderColorSwizzleFeaturesEXT, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BORDER_COLOR_SWIZZLE_FEATURES_EXT, borderColorSwizzleFromImage),
    ROW(VkPhysicalDeviceExtendedDynamicStateFeaturesEXT, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT, extendedDynamicState),
    ROW(VkPhysicalDeviceExtendedDynamicState2FeaturesEXT, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT, extendedDynamicState2PatchControlPoints),
    ROW(VkPhysicalDeviceExtendedDynamicState3FeaturesEXT, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT, extendedDynamicState3ShadingRateImageEnable),
    ROW(VkPhysicalDeviceColorWriteEnableFeaturesEXT, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT, colorWriteEnable),
    ROW(VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT, vertexInputDynamicState),
    ROW(VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR, pipelineExecutableInfo),
    ROW(VkPhysicalDeviceImage2DViewOf3DFeaturesEXT, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT, sampler2DViewOf3D),
    ROW(VkPhysicalDeviceLineRasterizationFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES, stippledSmoothLines),
    ROW(VkPhysicalDeviceMaintenance5Features, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES, maintenance5),
    ROW(VkPhysicalDeviceMaintenance6Features, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES, maintenance6),
    ROW(VkPhysicalDevicePipelineRobustnessFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_FEATURES, pipelineRobustness),
    ROW(VkPhysicalDevicePipelineProtectedAccessFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_PROTECTED_ACCESS_FEATURES, pipelineProtectedAccess),
    ROW(VkPhysicalDevicePrimitivesGeneratedQueryFeaturesEXT, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVES_GENERATED_QUERY_FEATURES_EXT, primitivesGeneratedQueryWithNonZeroStreams),
    ROW(VkPhysicalDeviceMaintenance7FeaturesKHR, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_FEATURES_KHR, maintenance7),
    ROW(VkPhysicalDeviceMaintenance8FeaturesKHR, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_8_FEATURES_KHR, maintenance8),
    ROW(VkPhysicalDeviceMaintenance9FeaturesKHR, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_9_FEATURES_KHR, maintenance9),
    ROW(VkPhysicalDeviceMaintenance10FeaturesKHR, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_10_FEATURES_KHR, maintenance10),
    ROW(VkPhysicalDeviceMaintenance11FeaturesKHR, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_11_FEATURES_KHR, maintenance11),
    ROW(VkPhysicalDeviceExtendedFlagsFeaturesKHR, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_FLAGS_FEATURES_KHR, extendedFlags),
    ROW(VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT, graphicsPipelineLibrary),
    ROW(VkPhysicalDevicePipelineBinaryFeaturesKHR, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR, pipelineBinaries),
    ROW(VkPhysicalDeviceFaultFeaturesKHR, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_KHR, deviceFaultDeviceLostOnMasked),
    ROW(VkPhysicalDeviceFaultFeaturesEXT, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT, deviceFaultVendorBinary),
    ROW(VkPhysicalDeviceDeviceMemoryReportFeaturesEXT, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_MEMORY_REPORT_FEATURES_EXT, deviceMemoryReport),
    ROW(VkPhysicalDeviceAddressBindingReportFeaturesEXT, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ADDRESS_BINDING_REPORT_FEATURES_EXT, reportAddressBinding),
    ROW(VkPhysicalDeviceImageCompressionControlFeaturesEXT, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_COMPRESSION_CONTROL_FEATURES_EXT, imageCompressionControl),
    ROW(VkPhysicalDeviceImageCompressionControlSwapchainFeaturesEXT, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_COMPRESSION_CONTROL_SWAPCHAIN_FEATURES_EXT, imageCompressionControlSwapchain),
    ROW(VkPhysicalDeviceSwapchainMaintenance1FeaturesKHR, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SWAPCHAIN_MAINTENANCE_1_FEATURES_KHR, swapchainMaintenance1),
    ROW(VkPhysicalDevicePresentModeFifoLatestReadyFeaturesKHR, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_MODE_FIFO_LATEST_READY_FEATURES_KHR, presentModeFifoLatestReady),
    ROW(VkPhysicalDevicePresentIdFeaturesKHR, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR, presentId),
    ROW(VkPhysicalDevicePresentId2FeaturesKHR, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_2_FEATURES_KHR, presentId2),
    ROW(VkPhysicalDevicePresentWaitFeaturesKHR, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR, presentWait),
    ROW(VkPhysicalDevicePresentWait2FeaturesKHR, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_2_FEATURES_KHR, presentWait2),
    ROW(VkPhysicalDevicePresentTimingFeaturesEXT, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_TIMING_FEATURES_EXT, presentAtRelativeTime),
    ROW(VkPhysicalDeviceShaderExpectAssumeFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES, shaderExpectAssume),
    ROW(VkPhysicalDeviceShaderClockFeaturesKHR, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR, shaderDeviceClock),
    ROW(VkPhysicalDeviceShaderFloatControls2Features, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES, shaderFloatControls2),
    ROW(VkPhysicalDeviceShaderSubgroupRotateFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES, shaderSubgroupRotateClustered),
    ROW(VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR, shaderMaximalReconvergence),
    ROW(VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_FEATURES_KHR, shaderSubgroupUniformControlFlow),
    ROW(VkPhysicalDeviceShaderQuadControlFeaturesKHR, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_QUAD_CONTROL_FEATURES_KHR, shaderQuadControl),
    ROW(VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR, computeDerivativeGroupLinear),
    ROW(VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR, workgroupMemoryExplicitLayout16BitAccess),
    ROW(VkPhysicalDeviceShaderUntypedPointersFeaturesKHR, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_UNTYPED_POINTERS_FEATURES_KHR, shaderUntypedPointers),
    ROW(VkPhysicalDeviceVertexAttributeDivisorFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES, vertexAttributeInstanceRateZeroDivisor),
    ROW(VkPhysicalDeviceVulkan11Features, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, shaderDrawParameters),
    ROW(VkPhysicalDeviceVulkan12Features, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, subgroupBroadcastDynamicId),
    ROW(VkPhysicalDeviceRelaxedLineRasterizationFeaturesIMG, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RELAXED_LINE_RASTERIZATION_FEATURES_IMG, relaxedLineRasterization),
    ROW(VkPhysicalDeviceHostImageCopyFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_FEATURES, hostImageCopy),
    ROW(VkPhysicalDeviceVulkan13Features, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, maintenance4),
    ROW(VkPhysicalDeviceVulkan14Features, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES, pushDescriptor),
};

typedef union {
    VkBaseOutStructure base;
    VkPhysicalDeviceFeatures core10;
    uint64_t storage[64];
} Scratch;

static void claim_all(VkBool32* bools, size_t count) {
    for (size_t i = 0; i < count; ++i) bools[i] = VK_TRUE;
}

static int compare(const char* name, const VkBool32* driver,
                   const VkBool32* compat, size_t count) {
    int failures = 0;
    for (size_t i = 0; i < count; ++i) {
        if (driver[i] != compat[i]) {
            fprintf(stderr, "FAIL: %s member %zu: driver=%u compat=%u\n", name, i,
                    driver[i], compat[i]);
            ++failures;
        }
    }
    return failures;
}

static int check_features(VkPhysicalDevice gpu) {
    int failures = 0;

    VkPhysicalDeviceFeatures driver10;
    vkGetPhysicalDeviceFeatures(gpu, &driver10);
    Scratch all10;
    const size_t count10 = sizeof(VkPhysicalDeviceFeatures) / sizeof(VkBool32);
    claim_all((VkBool32*)&all10.core10, count10);
    clamp_features_10(&all10.core10);
    failures += compare("VkPhysicalDeviceFeatures", (const VkBool32*)&driver10,
                        (const VkBool32*)&all10.core10, count10);

    for (size_t i = 0; i < sizeof(kFeatureStructs) / sizeof(kFeatureStructs[0]); ++i) {
        const FeatureStruct* row = &kFeatureStructs[i];
        const size_t start = sizeof(VkBaseOutStructure);
        const size_t count = (row->size - start) / sizeof(VkBool32);

        Scratch driver, compat;
        memset(&driver, 0, sizeof(driver));
        memset(&compat, 0, sizeof(compat));
        driver.base.sType = row->sType;
        compat.base.sType = row->sType;

        VkPhysicalDeviceFeatures2 query = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            .pNext = &driver,
        };
        vkGetPhysicalDeviceFeatures2(gpu, &query);
        claim_all((VkBool32*)((char*)&compat + start), count);
        clamp_features_pnext(&compat);

        failures += compare(row->name, (const VkBool32*)((const char*)&driver + start),
                            (const VkBool32*)((const char*)&compat + start), count);
    }
    return failures;
}

// The layer must lower a host's maxMultiDrawCount to VROOOM's and keep a smaller one.
static int check_multi_draw_limit(VkPhysicalDevice gpu) {
    VkPhysicalDeviceMultiDrawPropertiesEXT driver = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_PROPERTIES_EXT,
    };
    VkPhysicalDeviceProperties2 query = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &driver,
    };
    vkGetPhysicalDeviceProperties2(gpu, &query);

    const uint32_t limit = driver.maxMultiDrawCount;
    const uint32_t hosts[] = {UINT32_MAX, limit + 1, limit, limit - 1};
    int failures = 0;
    for (size_t i = 0; i < sizeof(hosts) / sizeof(hosts[0]); ++i) {
        // Untyped storage: the layer walks the chain through VkBaseOutStructure.
        const size_t at = offsetof(VkPhysicalDeviceMultiDrawPropertiesEXT, maxMultiDrawCount);
        Scratch compat;
        memset(&compat, 0, sizeof(compat));
        compat.base.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_PROPERTIES_EXT;
        memcpy((char*)&compat + at, &hosts[i], sizeof(hosts[i]));
        clamp_properties_pnext(&compat);

        uint32_t got;
        memcpy(&got, (const char*)&compat + at, sizeof(got));
        const uint32_t want = hosts[i] < limit ? hosts[i] : limit;
        if (got != want) {
            fprintf(stderr, "FAIL: maxMultiDrawCount: host=%u compat=%u want=%u\n", hosts[i],
                    got, want);
            ++failures;
        }
    }
    return failures;
}

static int check_descriptor_limits(VkPhysicalDevice gpu) {
    int failures = 0;

    // Descriptor indexing: UpdateAfterBind uniform buffer limits must match between driver and layer.
    VkPhysicalDeviceDescriptorIndexingProperties di_drv = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES,
    };
    VkPhysicalDeviceDescriptorBufferPropertiesEXT db_drv = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT,
        .pNext = &di_drv,
    };
    VkPhysicalDeviceProperties2 q = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &db_drv,
    };
    vkGetPhysicalDeviceProperties2(gpu, &q);

    VkPhysicalDeviceDescriptorIndexingProperties di_clamped;
    memset(&di_clamped, 0xFF, sizeof(di_clamped));
    di_clamped.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES;
    di_clamped.pNext = NULL;
    clamp_properties_pnext(&di_clamped);
    if (di_clamped.maxPerStageDescriptorUpdateAfterBindUniformBuffers !=
        di_drv.maxPerStageDescriptorUpdateAfterBindUniformBuffers) {
        fprintf(stderr, "FAIL: maxPerStageDescriptorUpdateAfterBindUniformBuffers: compat=%u driver=%u\n",
                di_clamped.maxPerStageDescriptorUpdateAfterBindUniformBuffers,
                di_drv.maxPerStageDescriptorUpdateAfterBindUniformBuffers);
        ++failures;
    }
    if (di_clamped.maxDescriptorSetUpdateAfterBindUniformBuffers !=
        di_drv.maxDescriptorSetUpdateAfterBindUniformBuffers) {
        fprintf(stderr, "FAIL: maxDescriptorSetUpdateAfterBindUniformBuffers: compat=%u driver=%u\n",
                di_clamped.maxDescriptorSetUpdateAfterBindUniformBuffers,
                di_drv.maxDescriptorSetUpdateAfterBindUniformBuffers);
        ++failures;
    }

    VkPhysicalDeviceDescriptorBufferPropertiesEXT db_clamped;
    memset(&db_clamped, 0, sizeof(db_clamped));
    db_clamped.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT;
    db_clamped.pNext = NULL;
    db_clamped.maxDescriptorBufferBindings = UINT32_MAX;
    db_clamped.maxResourceDescriptorBufferBindings = UINT32_MAX;
    db_clamped.maxSamplerDescriptorBufferBindings = UINT32_MAX;
    db_clamped.maxEmbeddedImmutableSamplerBindings = UINT32_MAX;
    db_clamped.maxEmbeddedImmutableSamplers = UINT32_MAX;
    db_clamped.descriptorBufferAddressSpaceSize = UINT64_MAX;
    db_clamped.combinedImageSamplerDescriptorSingleArray = VK_TRUE;
    db_clamped.bufferlessPushDescriptors = VK_TRUE;
    clamp_properties_pnext(&db_clamped);
    if (db_clamped.maxDescriptorBufferBindings != db_drv.maxDescriptorBufferBindings ||
        db_clamped.maxEmbeddedImmutableSamplers != db_drv.maxEmbeddedImmutableSamplers ||
        db_clamped.descriptorBufferAddressSpaceSize != db_drv.descriptorBufferAddressSpaceSize) {
        fprintf(stderr,
                "FAIL: descriptor_buffer limits mismatch: compat=(%u,%u,%llu) driver=(%u,%u,%llu)\n",
                db_clamped.maxDescriptorBufferBindings, db_clamped.maxEmbeddedImmutableSamplers,
                (unsigned long long)db_clamped.descriptorBufferAddressSpaceSize,
                db_drv.maxDescriptorBufferBindings, db_drv.maxEmbeddedImmutableSamplers,
                (unsigned long long)db_drv.descriptorBufferAddressSpaceSize);
        ++failures;
    }
    return failures;
}

static int check_extensions(VkPhysicalDevice gpu) {
    uint32_t count = 0;
    if (vkEnumerateDeviceExtensionProperties(gpu, NULL, &count, NULL) != VK_SUCCESS) return 1;
    VkExtensionProperties* listed = calloc(count, sizeof(*listed));
    if (!listed) return 1;
    int failures = 0;
    if (vkEnumerateDeviceExtensionProperties(gpu, NULL, &count, listed) != VK_SUCCESS) ++failures;

    for (uint32_t i = 0; i < count; ++i) {
        if (!is_allowed_device_ext(listed[i].extensionName)) {
            fprintf(stderr, "FAIL: compat layer hides %s\n", listed[i].extensionName);
            ++failures;
        }
    }
    for (size_t i = 0; i < kAllowedDeviceExtensionsCount; ++i) {
        uint32_t j = 0;
        while (j < count && strcmp(listed[j].extensionName, kAllowedDeviceExtensions[i]) != 0) ++j;
        if (j == count) {
            fprintf(stderr, "FAIL: compat layer allows %s, not listed by the driver\n",
                    kAllowedDeviceExtensions[i]);
            ++failures;
        }
    }
    free(listed);
    return failures;
}

int main(void) {
    // Implicit layers could add device extensions of their own.
    setenv("VK_LOADER_LAYERS_DISABLE", "~implicit~", 1);

    const VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .apiVersion = VK_API_VERSION_1_4,
    };
    const VkInstanceCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance instance;
    if (vkCreateInstance(&ci, NULL, &instance) != VK_SUCCESS) {
        fprintf(stderr, "FAIL: vkCreateInstance\n");
        return 1;
    }
    uint32_t gpu_count = 1;
    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    vkEnumeratePhysicalDevices(instance, &gpu_count, &gpu);
    if (gpu == VK_NULL_HANDLE) {
        fprintf(stderr, "FAIL: no physical device\n");
        return 1;
    }

    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(gpu, &props);
    if (!strstr(props.deviceName, "VROOOM")) {
        printf("SKIP: the compat layer mirrors VROOOM, not %s\n", props.deviceName);
        vkDestroyInstance(instance, NULL);
        return 0;
    }

    const int failures = check_features(gpu) + check_multi_draw_limit(gpu) +
                         check_descriptor_limits(gpu) + check_extensions(gpu);
    vkDestroyInstance(instance, NULL);
    if (failures) {
        fprintf(stderr, "FAIL: %d feature coherence mismatch(es)\n", failures);
        return 1;
    }
    printf("PASS: compat layer matches driver features, multi-draw limit and extensions\n");
    return 0;
}

#endif  // VK_HEADER_VERSION
