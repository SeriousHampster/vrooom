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

//! Physical device descriptor helpers, global entrypoints, and physical device queries.
//!
//! ## Sections
//! - `zero_out_struct` / `fill_physical_device_properties` / `fill_feature_struct_node`:
//!   Vulkan 1.4 & extension feature/property descriptors
//! - `check_core_features_supported` / `validate_device_create_features`: device create validation
//! - `compute_format_properties` / `is_supported_color_image_format`: format capability matrix
//! - `VrooomDriver` instance & physical device queries (`enumerate_*`, `get_physical_device_*`,
//!   `get_physical_device_external_*_properties`)

use crate::*;

// ============================================================================
// Physical Device Descriptor Helpers
// ============================================================================

/// Zero-initializes a Vulkan `pNext` output struct `T` while preserving its
/// `sType` and `pNext` chain header (`VkBaseOutStructure`).
#[inline]
pub(crate) unsafe fn zero_out_struct<'a, T>(node: *mut sys::VkBaseOutStructure) -> &'a mut T {
    let s_type = (*node).sType;
    let p_next = (*node).pNext;
    core::ptr::write_bytes(node as *mut u8, 0, core::mem::size_of::<T>());
    (*node).sType = s_type;
    (*node).pNext = p_next;
    &mut *(node as *mut T)
}

/// Parse `VROOOM_DEVICE_TYPE` testing override into a `VkPhysicalDeviceType`.
/// Defaults to `VK_PHYSICAL_DEVICE_TYPE_CPU` for unset or unrecognized values.
pub(crate) fn parse_physical_device_type(raw: &str) -> sys::VkPhysicalDeviceType {
    let norm = raw.trim().to_ascii_lowercase();
    match norm.as_str() {
        "" | "cpu" => sys::VK_PHYSICAL_DEVICE_TYPE_CPU,
        "integrated" | "integrated_gpu" | "igpu" | "gpu" => {
            sys::VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
        }
        "discrete" | "discrete_gpu" | "dgpu" => sys::VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
        "virtual" | "virtual_gpu" | "vgpu" => sys::VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU,
        "other" => sys::VK_PHYSICAL_DEVICE_TYPE_OTHER,
        _ => {
            static WARN_ONCE: std::sync::Once = std::sync::Once::new();
            WARN_ONCE.call_once(|| {
                eprintln!(
                    "[vrooom] unrecognized VROOOM_DEVICE_TYPE={raw:?}; defaulting to CPU \
                     (valid: cpu, integrated, discrete, virtual, other)"
                );
            });
            sys::VK_PHYSICAL_DEVICE_TYPE_CPU
        }
    }
}

/// Resolve the reported `VkPhysicalDeviceType`, respecting the optional `VROOOM_DEVICE_TYPE`
/// environment override for testing applications/runtimes that filter out CPU devices.
pub(crate) fn configured_physical_device_type() -> sys::VkPhysicalDeviceType {
    match std::env::var("VROOOM_DEVICE_TYPE") {
        Ok(val) => parse_physical_device_type(&val),
        Err(_) => sys::VK_PHYSICAL_DEVICE_TYPE_CPU,
    }
}

pub(crate) fn fill_physical_device_properties(
    pd: &VrooomPhysicalDevice,
    props: &mut sys::VkPhysicalDeviceProperties,
) {
    *props = sys::VkPhysicalDeviceProperties::default();
    props.apiVersion = VROOOM_API_VERSION;
    props.driverVersion = VROOOM_DRIVER_VERSION;
    props.vendorID = VROOOM_VENDOR_ID;
    props.deviceID = VROOOM_DEVICE_ID;
    props.deviceType = pd.device_type;
    write_vk_string(
        &mut props.deviceName,
        &format!(
            "VROOOM (Vulkan Rust Out-of-Order Machine, W={})",
            pd.wave_width.lanes()
        ),
    );
    props.pipelineCacheUUID = VROOOM_PIPELINE_CACHE_UUID;

    let l = &mut props.limits;
    l.maxImageDimension1D = 16384;
    l.maxImageDimension2D = 16384;
    l.maxImageDimension3D = 2048;
    l.maxImageDimensionCube = 16384;
    l.maxImageArrayLayers = 2048;
    l.maxTexelBufferElements = 128 * 1024 * 1024;
    l.maxUniformBufferRange = 65536;
    l.maxStorageBufferRange = host_max_allocation_size().min(u32::MAX as u64) as u32;
    l.maxPushConstantsSize = MAX_PUSH_CONSTANT_BYTES as u32;
    l.maxMemoryAllocationCount = crate::device::MAX_MEMORIES as u32;
    l.maxSamplerAllocationCount = 4096;
    l.bufferImageGranularity = 64;
    l.maxBoundDescriptorSets = MAX_DESCRIPTOR_SETS as u32;
    l.maxPerStageDescriptorSamplers = 128;
    l.maxPerStageDescriptorUniformBuffers = 64;
    l.maxPerStageDescriptorStorageBuffers = 64;
    l.maxPerStageDescriptorSampledImages = 128;
    l.maxPerStageDescriptorStorageImages = 64;
    l.maxPerStageDescriptorInputAttachments = 8;
    l.maxPerStageResources = 512;
    l.maxDescriptorSetSamplers = 512;
    l.maxDescriptorSetUniformBuffers = 256;
    l.maxDescriptorSetUniformBuffersDynamic = 16;
    l.maxDescriptorSetStorageBuffers = 256;
    l.maxDescriptorSetStorageBuffersDynamic = 16;
    l.maxDescriptorSetSampledImages = 512;
    l.maxDescriptorSetStorageImages = 256;
    l.maxDescriptorSetInputAttachments = 8;
    l.maxVertexInputAttributes = 16;
    l.maxVertexInputBindings = 16;
    l.maxVertexInputAttributeOffset = 2047;
    l.maxVertexInputBindingStride = 2048;
    l.maxVertexOutputComponents = 128;
    l.maxGeometryShaderInvocations = 128;
    l.maxGeometryInputComponents = 128;
    l.maxGeometryOutputComponents = 128;
    l.maxGeometryOutputVertices = 256;
    l.maxGeometryTotalOutputComponents = 1024;
    l.maxFragmentInputComponents = 128;
    l.maxFragmentOutputAttachments = 8;
    l.maxFragmentDualSrcAttachments = 1;
    l.maxFragmentCombinedOutputResources = 16;
    l.maxComputeSharedMemorySize = 65536;
    l.maxComputeWorkGroupCount = [16_777_215, 65535, 65535];
    l.maxComputeWorkGroupInvocations = 1024;
    l.maxComputeWorkGroupSize = [1024, 1024, 64];
    l.subPixelPrecisionBits = 8;
    l.subTexelPrecisionBits = 8;
    l.mipmapPrecisionBits = 8;
    l.maxDrawIndexedIndexValue = u32::MAX;
    l.maxDrawIndirectCount = 1 << 20;
    l.maxSamplerLodBias = 16.0;
    l.maxSamplerAnisotropy = 16.0;
    l.maxViewports = crate::graphics::MAX_VIEWPORTS as u32;
    l.maxViewportDimensions = [MAX_FB_DIM, MAX_FB_DIM];
    l.viewportBoundsRange = [-32768.0, 32767.0];
    l.viewportSubPixelBits = 8;
    l.minMemoryMapAlignment = 64;
    l.minTexelBufferOffsetAlignment = 64;
    l.minUniformBufferOffsetAlignment = 64;
    l.minStorageBufferOffsetAlignment = 64;
    l.minTexelOffset = -8;
    l.maxTexelOffset = 7;
    l.minTexelGatherOffset = -32;
    l.maxTexelGatherOffset = 31;
    l.minInterpolationOffset = -0.5;
    l.maxInterpolationOffset = 0.5;
    l.subPixelInterpolationOffsetBits = 4;
    l.maxFramebufferWidth = MAX_FB_DIM;
    l.maxFramebufferHeight = MAX_FB_DIM;
    l.maxFramebufferLayers = 2048;
    let msaa_counts = sys::VK_SAMPLE_COUNT_1_BIT | sys::VK_SAMPLE_COUNT_4_BIT;
    l.framebufferColorSampleCounts = msaa_counts;
    l.framebufferDepthSampleCounts = msaa_counts;
    l.framebufferStencilSampleCounts = msaa_counts;
    l.framebufferNoAttachmentsSampleCounts = msaa_counts;
    l.maxColorAttachments = 8;
    l.sampledImageColorSampleCounts = msaa_counts;
    l.sampledImageIntegerSampleCounts = msaa_counts;
    l.sampledImageDepthSampleCounts = msaa_counts;
    l.sampledImageStencilSampleCounts = msaa_counts;
    l.storageImageSampleCounts = msaa_counts;
    l.maxSampleMaskWords = 1;
    l.timestampComputeAndGraphics = sys::VK_TRUE;
    l.timestampPeriod = 1.0;
    l.maxClipDistances = 8;
    l.maxCullDistances = 8;
    l.maxCombinedClipAndCullDistances = 8;
    l.discreteQueuePriorities = 2;
    l.pointSizeRange = [1.0, 512.0];
    l.lineWidthRange = [1.0, 64.0];
    l.pointSizeGranularity = 0.125;
    l.lineWidthGranularity = 0.125;
    l.strictLines = sys::VK_FALSE;
    l.standardSampleLocations = sys::VK_TRUE;
    l.optimalBufferCopyOffsetAlignment = 64;
    l.optimalBufferCopyRowPitchAlignment = 64;
    l.nonCoherentAtomSize = 64;
}

pub(crate) fn fill_physical_device_features(features: &mut sys::VkPhysicalDeviceFeatures) {
    *features = sys::VkPhysicalDeviceFeatures::default();
    features.robustBufferAccess = sys::VK_TRUE;
    features.fullDrawIndexUint32 = sys::VK_TRUE;
    features.imageCubeArray = sys::VK_TRUE;
    features.independentBlend = sys::VK_TRUE;
    features.geometryShader = sys::VK_TRUE;
    features.multiViewport = sys::VK_TRUE;
    features.sampleRateShading = sys::VK_TRUE;
    features.dualSrcBlend = sys::VK_TRUE;
    features.logicOp = sys::VK_TRUE;
    features.multiDrawIndirect = sys::VK_TRUE;
    features.drawIndirectFirstInstance = sys::VK_TRUE;
    features.depthClamp = sys::VK_TRUE;
    features.depthBiasClamp = sys::VK_TRUE;
    features.depthBounds = sys::VK_TRUE;
    features.fillModeNonSolid = sys::VK_TRUE;
    features.wideLines = sys::VK_TRUE;
    features.largePoints = sys::VK_TRUE;
    features.alphaToOne = sys::VK_TRUE;
    features.samplerAnisotropy = sys::VK_TRUE;
    features.textureCompressionETC2 = sys::VK_TRUE;
    features.textureCompressionASTC_LDR = sys::VK_TRUE;
    features.textureCompressionBC = sys::VK_TRUE;
    features.occlusionQueryPrecise = sys::VK_TRUE;
    features.pipelineStatisticsQuery = sys::VK_TRUE;
    features.inheritedQueries = sys::VK_TRUE;
    features.fragmentStoresAndAtomics = sys::VK_TRUE;
    features.vertexPipelineStoresAndAtomics = sys::VK_TRUE;
    features.shaderImageGatherExtended = sys::VK_TRUE;
    features.shaderStorageImageExtendedFormats = sys::VK_TRUE;
    features.shaderStorageImageMultisample = sys::VK_TRUE;
    features.shaderStorageImageReadWithoutFormat = sys::VK_TRUE;
    features.shaderStorageImageWriteWithoutFormat = sys::VK_TRUE;
    features.shaderUniformBufferArrayDynamicIndexing = sys::VK_TRUE;
    features.shaderSampledImageArrayDynamicIndexing = sys::VK_TRUE;
    features.shaderStorageBufferArrayDynamicIndexing = sys::VK_TRUE;
    features.shaderStorageImageArrayDynamicIndexing = sys::VK_TRUE;
    features.shaderClipDistance = sys::VK_TRUE;
    features.shaderCullDistance = sys::VK_TRUE;
    features.shaderTessellationAndGeometryPointSize = sys::VK_TRUE;
    features.shaderInt64 = sys::VK_TRUE;
    features.shaderInt16 = sys::VK_TRUE;
}

/// Populate a `VkPhysicalDevice*Features*` `pNext` node with VROOOM's supported feature flags.
/// Returns `Some(end_byte_offset)` (exclusive end of the last `VkBool32` field, excluding trailing
/// struct padding) when `(*node).sType` is a recognized feature struct, or `None` otherwise.
pub(crate) unsafe fn fill_feature_struct_node(node: *mut sys::VkBaseOutStructure) -> Option<usize> {
    macro_rules! feat_end {
        ($ty:ty, $last:ident) => {
            Some(core::mem::offset_of!($ty, $last) + core::mem::size_of::<sys::VkBool32>())
        };
    }
    match (*node).sType {
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceSynchronization2Features>(node);
            f.synchronization2 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceSynchronization2Features, synchronization2)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceDynamicRenderingFeatures>(node);
            f.dynamicRendering = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceDynamicRenderingFeatures, dynamicRendering)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceBufferDeviceAddressFeatures>(node);
            f.bufferDeviceAddress = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceBufferDeviceAddressFeatures,
                bufferDeviceAddressMultiDevice
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDevice8BitStorageFeatures>(node);
            f.storageBuffer8BitAccess = sys::VK_TRUE;
            f.uniformAndStorageBuffer8BitAccess = sys::VK_TRUE;
            f.storagePushConstant8 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDevice8BitStorageFeatures, storagePushConstant8)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDevice16BitStorageFeatures>(node);
            f.storageBuffer16BitAccess = sys::VK_TRUE;
            f.uniformAndStorageBuffer16BitAccess = sys::VK_TRUE;
            f.storagePushConstant16 = sys::VK_TRUE;
            f.storageInputOutput16 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDevice16BitStorageFeatures, storageInputOutput16)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceShaderFloat16Int8Features>(node);
            f.shaderFloat16 = sys::VK_TRUE;
            f.shaderInt8 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceShaderFloat16Int8Features, shaderInt8)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceShaderDrawParametersFeatures>(node);
            f.shaderDrawParameters = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceShaderDrawParametersFeatures, shaderDrawParameters)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceShaderAtomicFloatFeaturesEXT>(node);
            f.shaderBufferFloat32Atomics = sys::VK_TRUE;
            f.shaderBufferFloat32AtomicAdd = sys::VK_TRUE;
            f.shaderSharedFloat32Atomics = sys::VK_TRUE;
            f.shaderSharedFloat32AtomicAdd = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceShaderAtomicFloatFeaturesEXT, sparseImageFloat32AtomicAdd)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceShaderAtomicInt64Features>(node);
            f.shaderBufferInt64Atomics = sys::VK_TRUE;
            f.shaderSharedInt64Atomics = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceShaderAtomicInt64Features, shaderSharedInt64Atomics)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceScalarBlockLayoutFeatures>(node);
            f.scalarBlockLayout = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceScalarBlockLayoutFeatures, scalarBlockLayout)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES => {
            let f =
                zero_out_struct::<sys::VkPhysicalDeviceUniformBufferStandardLayoutFeatures>(node);
            f.uniformBufferStandardLayout = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceUniformBufferStandardLayoutFeatures,
                uniformBufferStandardLayout
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES => {
            let f =
                zero_out_struct::<sys::VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures>(node);
            f.shaderSubgroupExtendedTypes = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures,
                shaderSubgroupExtendedTypes
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceHostQueryResetFeatures>(node);
            f.hostQueryReset = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceHostQueryResetFeatures, hostQueryReset)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES => {
            let f = zero_out_struct::<
                sys::VkPhysicalDeviceShaderDemoteToHelperInvocationFeatures,
            >(node);
            f.shaderDemoteToHelperInvocation = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceShaderDemoteToHelperInvocationFeatures,
                shaderDemoteToHelperInvocation
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_TERMINATE_INVOCATION_FEATURES => {
            let f =
                zero_out_struct::<sys::VkPhysicalDeviceShaderTerminateInvocationFeatures>(node);
            f.shaderTerminateInvocation = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceShaderTerminateInvocationFeatures,
                shaderTerminateInvocation
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceMaintenance4Features>(node);
            f.maintenance4 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceMaintenance4Features, maintenance4)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceProvokingVertexFeaturesEXT>(node);
            f.provokingVertexLast = sys::VK_TRUE;
            f.transformFeedbackPreservesProvokingVertex = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceProvokingVertexFeaturesEXT,
                transformFeedbackPreservesProvokingVertex
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceTransformFeedbackFeaturesEXT>(node);
            f.transformFeedback = sys::VK_TRUE;
            f.geometryStreams = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceTransformFeedbackFeaturesEXT,
                geometryStreams
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceMultiviewFeatures>(node);
            f.multiview = sys::VK_TRUE;
            f.multiviewGeometryShader = sys::VK_TRUE;
            f.multiviewTessellationShader = sys::VK_FALSE;
            feat_end!(sys::VkPhysicalDeviceMultiviewFeatures, multiviewTessellationShader)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_ADDRESS_COMMANDS_FEATURES_KHR => {
            let f =
                zero_out_struct::<sys::VkPhysicalDeviceDeviceAddressCommandsFeaturesKHR>(node);
            f.deviceAddressCommands = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceDeviceAddressCommandsFeaturesKHR,
                deviceAddressCommands
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceProtectedMemoryFeatures>(node);
            f.protectedMemory = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceProtectedMemoryFeatures, protectedMemory)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceSamplerYcbcrConversionFeatures>(node);
            f.samplerYcbcrConversion = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceSamplerYcbcrConversionFeatures, samplerYcbcrConversion)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VARIABLE_POINTERS_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceVariablePointersFeatures>(node);
            f.variablePointersStorageBuffer = sys::VK_TRUE;
            f.variablePointers = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceVariablePointersFeatures, variablePointers)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceDescriptorIndexingFeatures>(node);
            f.shaderInputAttachmentArrayDynamicIndexing = sys::VK_TRUE;
            f.shaderUniformTexelBufferArrayDynamicIndexing = sys::VK_TRUE;
            f.shaderStorageTexelBufferArrayDynamicIndexing = sys::VK_TRUE;
            f.shaderUniformBufferArrayNonUniformIndexing = sys::VK_TRUE;
            f.shaderSampledImageArrayNonUniformIndexing = sys::VK_TRUE;
            f.shaderStorageBufferArrayNonUniformIndexing = sys::VK_TRUE;
            f.shaderStorageImageArrayNonUniformIndexing = sys::VK_TRUE;
            f.shaderInputAttachmentArrayNonUniformIndexing = sys::VK_TRUE;
            f.shaderUniformTexelBufferArrayNonUniformIndexing = sys::VK_TRUE;
            f.shaderStorageTexelBufferArrayNonUniformIndexing = sys::VK_TRUE;
            f.descriptorBindingUniformBufferUpdateAfterBind = sys::VK_TRUE;
            f.descriptorBindingSampledImageUpdateAfterBind = sys::VK_TRUE;
            f.descriptorBindingStorageImageUpdateAfterBind = sys::VK_TRUE;
            f.descriptorBindingStorageBufferUpdateAfterBind = sys::VK_TRUE;
            f.descriptorBindingUniformTexelBufferUpdateAfterBind = sys::VK_TRUE;
            f.descriptorBindingStorageTexelBufferUpdateAfterBind = sys::VK_TRUE;
            f.descriptorBindingUpdateUnusedWhilePending = sys::VK_TRUE;
            f.descriptorBindingPartiallyBound = sys::VK_TRUE;
            f.descriptorBindingVariableDescriptorCount = sys::VK_TRUE;
            f.runtimeDescriptorArray = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceDescriptorIndexingFeatures, runtimeDescriptorArray)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT>(node);
            f.mutableDescriptorType = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT,
                mutableDescriptorType
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceDescriptorBufferFeaturesEXT>(node);
            f.descriptorBuffer = sys::VK_TRUE;
            f.descriptorBufferCaptureReplay = sys::VK_FALSE;
            f.descriptorBufferImageLayoutIgnored = sys::VK_TRUE;
            f.descriptorBufferPushDescriptors = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceDescriptorBufferFeaturesEXT,
                descriptorBufferPushDescriptors
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceImagelessFramebufferFeatures>(node);
            f.imagelessFramebuffer = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceImagelessFramebufferFeatures, imagelessFramebuffer)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES => {
            let f =
                zero_out_struct::<sys::VkPhysicalDeviceSeparateDepthStencilLayoutsFeatures>(node);
            f.separateDepthStencilLayouts = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceSeparateDepthStencilLayoutsFeatures,
                separateDepthStencilLayouts
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceTimelineSemaphoreFeatures>(node);
            f.timelineSemaphore = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceTimelineSemaphoreFeatures, timelineSemaphore)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceVulkanMemoryModelFeatures>(node);
            f.vulkanMemoryModel = sys::VK_TRUE;
            f.vulkanMemoryModelDeviceScope = sys::VK_TRUE;
            f.vulkanMemoryModelAvailabilityVisibilityChains = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceVulkanMemoryModelFeatures,
                vulkanMemoryModelAvailabilityVisibilityChains
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceImageRobustnessFeatures>(node);
            f.robustImageAccess = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceImageRobustnessFeatures, robustImageAccess)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceRobustness2FeaturesKHR>(node);
            f.robustBufferAccess2 = sys::VK_TRUE;
            f.robustImageAccess2 = sys::VK_TRUE;
            f.nullDescriptor = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceRobustness2FeaturesKHR, nullDescriptor)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceInlineUniformBlockFeatures>(node);
            f.inlineUniformBlock = sys::VK_TRUE;
            f.descriptorBindingInlineUniformBlockUpdateAfterBind = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceInlineUniformBlockFeatures,
                descriptorBindingInlineUniformBlockUpdateAfterBind
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES => {
            let f =
                zero_out_struct::<sys::VkPhysicalDevicePipelineCreationCacheControlFeatures>(node);
            f.pipelineCreationCacheControl = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDevicePipelineCreationCacheControlFeatures,
                pipelineCreationCacheControl
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDevicePrivateDataFeatures>(node);
            f.privateData = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDevicePrivateDataFeatures, privateData)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES => {
            let f =
                zero_out_struct::<sys::VkPhysicalDeviceShaderIntegerDotProductFeatures>(node);
            f.shaderIntegerDotProduct = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceShaderIntegerDotProductFeatures,
                shaderIntegerDotProduct
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceSubgroupSizeControlFeatures>(node);
            f.subgroupSizeControl = sys::VK_TRUE;
            f.computeFullSubgroups = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceSubgroupSizeControlFeatures, computeFullSubgroups)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR => {
            let f =
                zero_out_struct::<sys::VkPhysicalDeviceAccelerationStructureFeaturesKHR>(node);
            f.accelerationStructure = sys::VK_TRUE;
            f.accelerationStructureCaptureReplay = sys::VK_FALSE;
            f.accelerationStructureIndirectBuild = sys::VK_TRUE;
            f.accelerationStructureHostCommands = sys::VK_TRUE;
            f.descriptorBindingAccelerationStructureUpdateAfterBind = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceAccelerationStructureFeaturesKHR,
                descriptorBindingAccelerationStructureUpdateAfterBind
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceRayQueryFeaturesKHR>(node);
            f.rayQuery = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceRayQueryFeaturesKHR, rayQuery)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXTURE_COMPRESSION_ASTC_HDR_FEATURES => {
            let _ = zero_out_struct::<sys::VkPhysicalDeviceTextureCompressionASTCHDRFeatures>(node);
            feat_end!(
                sys::VkPhysicalDeviceTextureCompressionASTCHDRFeatures,
                textureCompressionASTC_HDR
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES => {
            let f = zero_out_struct::<
                sys::VkPhysicalDeviceZeroInitializeWorkgroupMemoryFeatures,
            >(node);
            f.shaderZeroInitializeWorkgroupMemory = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceZeroInitializeWorkgroupMemoryFeatures,
                shaderZeroInitializeWorkgroupMemory
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES => {
            let f =
                zero_out_struct::<sys::VkPhysicalDeviceDynamicRenderingLocalReadFeatures>(node);
            f.dynamicRenderingLocalRead = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceDynamicRenderingLocalReadFeatures,
                dynamicRenderingLocalRead
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GLOBAL_PRIORITY_QUERY_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceGlobalPriorityQueryFeatures>(node);
            f.globalPriorityQuery = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceGlobalPriorityQueryFeatures, globalPriorityQuery)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceIndexTypeUint8Features>(node);
            f.indexTypeUint8 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceIndexTypeUint8Features, indexTypeUint8)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT => {
            let f = zero_out_struct::<
                sys::VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT,
            >(node);
            f.primitiveTopologyListRestart = sys::VK_TRUE;
            f.primitiveTopologyPatchListRestart = sys::VK_FALSE;
            feat_end!(
                sys::VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT,
                primitiveTopologyPatchListRestart
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_4444_FORMATS_FEATURES_EXT => {
            let f = zero_out_struct::<sys::VkPhysicalDevice4444FormatsFeaturesEXT>(node);
            f.formatA4R4G4B4 = sys::VK_TRUE;
            f.formatA4B4G4R4 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDevice4444FormatsFeaturesEXT, formatA4B4G4R4)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceDepthClipControlFeaturesEXT>(node);
            f.depthClipControl = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceDepthClipControlFeaturesEXT, depthClipControl)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceCustomBorderColorFeaturesEXT>(node);
            f.customBorderColors = sys::VK_TRUE;
            f.customBorderColorWithoutFormat = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceCustomBorderColorFeaturesEXT,
                customBorderColorWithoutFormat
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BORDER_COLOR_SWIZZLE_FEATURES_EXT => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceBorderColorSwizzleFeaturesEXT>(node);
            f.borderColorSwizzle = sys::VK_TRUE;
            f.borderColorSwizzleFromImage = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceBorderColorSwizzleFeaturesEXT,
                borderColorSwizzleFromImage
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceExtendedDynamicStateFeaturesEXT>(node);
            f.extendedDynamicState = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceExtendedDynamicStateFeaturesEXT,
                extendedDynamicState
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceExtendedDynamicState2FeaturesEXT>(node);
            f.extendedDynamicState2 = sys::VK_TRUE;
            f.extendedDynamicState2LogicOp = sys::VK_TRUE;
            f.extendedDynamicState2PatchControlPoints = sys::VK_FALSE;
            feat_end!(
                sys::VkPhysicalDeviceExtendedDynamicState2FeaturesEXT,
                extendedDynamicState2PatchControlPoints
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_FEATURES_EXT => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceMultiDrawFeaturesEXT>(node);
            f.multiDraw = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceMultiDrawFeaturesEXT, multiDraw)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceExtendedDynamicState3FeaturesEXT>(node);
            // Only the wired subset is advertised; every other EDS3 bit stays FALSE.
            f.extendedDynamicState3DepthClampEnable = sys::VK_TRUE;
            f.extendedDynamicState3PolygonMode = sys::VK_TRUE;
            f.extendedDynamicState3ColorWriteMask = sys::VK_TRUE;
            f.extendedDynamicState3SampleMask = sys::VK_TRUE;
            f.extendedDynamicState3AlphaToCoverageEnable = sys::VK_TRUE;
            f.extendedDynamicState3AlphaToOneEnable = sys::VK_TRUE;
            f.extendedDynamicState3LogicOpEnable = sys::VK_TRUE;
            f.extendedDynamicState3ColorBlendEnable = sys::VK_TRUE;
            f.extendedDynamicState3ColorBlendEquation = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceExtendedDynamicState3FeaturesEXT,
                extendedDynamicState3ShadingRateImageEnable
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceColorWriteEnableFeaturesEXT>(node);
            f.colorWriteEnable = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceColorWriteEnableFeaturesEXT,
                colorWriteEnable
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT>(
                node,
            );
            f.vertexInputDynamicState = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT,
                vertexInputDynamicState
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR>(
                node,
            );
            f.pipelineExecutableInfo = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR,
                pipelineExecutableInfo
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceImage2DViewOf3DFeaturesEXT>(node);
            f.image2DViewOf3D = sys::VK_TRUE;
            f.sampler2DViewOf3D = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceImage2DViewOf3DFeaturesEXT,
                sampler2DViewOf3D
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceLineRasterizationFeatures>(node);
            f.rectangularLines = sys::VK_TRUE;
            f.bresenhamLines = sys::VK_TRUE;
            f.stippledRectangularLines = sys::VK_TRUE;
            f.stippledBresenhamLines = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceLineRasterizationFeatures, stippledSmoothLines)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceMaintenance5Features>(node);
            f.maintenance5 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceMaintenance5Features, maintenance5)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceMaintenance6Features>(node);
            f.maintenance6 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceMaintenance6Features, maintenance6)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDevicePipelineRobustnessFeatures>(node);
            f.pipelineRobustness = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDevicePipelineRobustnessFeatures, pipelineRobustness)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_PROTECTED_ACCESS_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDevicePipelineProtectedAccessFeatures>(node);
            f.pipelineProtectedAccess = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDevicePipelineProtectedAccessFeatures,
                pipelineProtectedAccess
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVES_GENERATED_QUERY_FEATURES_EXT => {
            let f =
                zero_out_struct::<sys::VkPhysicalDevicePrimitivesGeneratedQueryFeaturesEXT>(node);
            f.primitivesGeneratedQuery = sys::VK_TRUE;
            f.primitivesGeneratedQueryWithRasterizerDiscard = sys::VK_TRUE;
            f.primitivesGeneratedQueryWithNonZeroStreams = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDevicePrimitivesGeneratedQueryFeaturesEXT,
                primitivesGeneratedQueryWithNonZeroStreams
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceMaintenance7FeaturesKHR>(node);
            f.maintenance7 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceMaintenance7FeaturesKHR, maintenance7)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_8_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceMaintenance8FeaturesKHR>(node);
            f.maintenance8 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceMaintenance8FeaturesKHR, maintenance8)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_9_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceMaintenance9FeaturesKHR>(node);
            f.maintenance9 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceMaintenance9FeaturesKHR, maintenance9)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_10_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceMaintenance10FeaturesKHR>(node);
            f.maintenance10 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceMaintenance10FeaturesKHR, maintenance10)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_11_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceMaintenance11FeaturesKHR>(node);
            f.maintenance11 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceMaintenance11FeaturesKHR, maintenance11)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_FLAGS_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceExtendedFlagsFeaturesKHR>(node);
            f.extendedFlags = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceExtendedFlagsFeaturesKHR, extendedFlags)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT => {
            let f =
                zero_out_struct::<sys::VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT>(node);
            f.graphicsPipelineLibrary = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT,
                graphicsPipelineLibrary
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDevicePipelineBinaryFeaturesKHR>(node);
            f.pipelineBinaries = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDevicePipelineBinaryFeaturesKHR, pipelineBinaries)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceFaultFeaturesKHR>(node);
            f.deviceFault = sys::VK_FALSE;
            f.deviceFaultVendorBinary = sys::VK_FALSE;
            f.deviceFaultReportMasked = sys::VK_FALSE;
            f.deviceFaultDeviceLostOnMasked = sys::VK_FALSE;
            feat_end!(
                sys::VkPhysicalDeviceFaultFeaturesKHR,
                deviceFaultDeviceLostOnMasked
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceFaultFeaturesEXT>(node);
            f.deviceFault = sys::VK_FALSE;
            f.deviceFaultVendorBinary = sys::VK_FALSE;
            feat_end!(sys::VkPhysicalDeviceFaultFeaturesEXT, deviceFaultVendorBinary)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_MEMORY_REPORT_FEATURES_EXT => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceDeviceMemoryReportFeaturesEXT>(node);
            f.deviceMemoryReport = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceDeviceMemoryReportFeaturesEXT,
                deviceMemoryReport
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ADDRESS_BINDING_REPORT_FEATURES_EXT => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceAddressBindingReportFeaturesEXT>(node);
            f.reportAddressBinding = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceAddressBindingReportFeaturesEXT,
                reportAddressBinding
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_COMPRESSION_CONTROL_FEATURES_EXT => {
            let f =
                zero_out_struct::<sys::VkPhysicalDeviceImageCompressionControlFeaturesEXT>(node);
            f.imageCompressionControl = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceImageCompressionControlFeaturesEXT,
                imageCompressionControl
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_COMPRESSION_CONTROL_SWAPCHAIN_FEATURES_EXT => {
            let f = zero_out_struct::<
                sys::VkPhysicalDeviceImageCompressionControlSwapchainFeaturesEXT,
            >(node);
            f.imageCompressionControlSwapchain = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceImageCompressionControlSwapchainFeaturesEXT,
                imageCompressionControlSwapchain
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SWAPCHAIN_MAINTENANCE_1_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceSwapchainMaintenance1FeaturesKHR>(node);
            f.swapchainMaintenance1 = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceSwapchainMaintenance1FeaturesKHR,
                swapchainMaintenance1
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_MODE_FIFO_LATEST_READY_FEATURES_KHR => {
            let f = zero_out_struct::<
                sys::VkPhysicalDevicePresentModeFifoLatestReadyFeaturesKHR,
            >(node);
            f.presentModeFifoLatestReady = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDevicePresentModeFifoLatestReadyFeaturesKHR,
                presentModeFifoLatestReady
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDevicePresentIdFeaturesKHR>(node);
            f.presentId = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDevicePresentIdFeaturesKHR, presentId)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_2_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDevicePresentId2FeaturesKHR>(node);
            f.presentId2 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDevicePresentId2FeaturesKHR, presentId2)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDevicePresentWaitFeaturesKHR>(node);
            f.presentWait = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDevicePresentWaitFeaturesKHR, presentWait)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_2_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDevicePresentWait2FeaturesKHR>(node);
            f.presentWait2 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDevicePresentWait2FeaturesKHR, presentWait2)
        }
        // On Android, `libvulkan.so` owns and advertises `VK_EXT_present_timing` above the HAL
        // and forwards `presentTiming = VK_TRUE` into `vkCreateDevice`; leave it unanswered on
        // Android so `validate_device_create_features` does not reject loader-owned bits.
        #[cfg(not(target_os = "android"))]
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_TIMING_FEATURES_EXT => {
            let f = zero_out_struct::<sys::VkPhysicalDevicePresentTimingFeaturesEXT>(node);
            f.presentTiming = sys::VK_FALSE;
            f.presentAtAbsoluteTime = sys::VK_FALSE;
            f.presentAtRelativeTime = sys::VK_FALSE;
            feat_end!(
                sys::VkPhysicalDevicePresentTimingFeaturesEXT,
                presentAtRelativeTime
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceShaderExpectAssumeFeatures>(node);
            f.shaderExpectAssume = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceShaderExpectAssumeFeatures, shaderExpectAssume)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceShaderClockFeaturesKHR>(node);
            f.shaderSubgroupClock = sys::VK_TRUE;
            f.shaderDeviceClock = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceShaderClockFeaturesKHR, shaderDeviceClock)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceShaderFloatControls2Features>(node);
            f.shaderFloatControls2 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceShaderFloatControls2Features, shaderFloatControls2)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceShaderSubgroupRotateFeatures>(node);
            f.shaderSubgroupRotate = sys::VK_TRUE;
            f.shaderSubgroupRotateClustered = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceShaderSubgroupRotateFeatures,
                shaderSubgroupRotateClustered
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR => {
            let f =
                zero_out_struct::<sys::VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR>(node);
            f.shaderMaximalReconvergence = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR,
                shaderMaximalReconvergence
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_FEATURES_KHR => {
            let f = zero_out_struct::<
                sys::VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR,
            >(node);
            f.shaderSubgroupUniformControlFlow = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR,
                shaderSubgroupUniformControlFlow
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_QUAD_CONTROL_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceShaderQuadControlFeaturesKHR>(node);
            f.shaderQuadControl = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceShaderQuadControlFeaturesKHR, shaderQuadControl)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR => {
            let f =
                zero_out_struct::<sys::VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR>(node);
            f.computeDerivativeGroupQuads = sys::VK_TRUE;
            f.computeDerivativeGroupLinear = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR,
                computeDerivativeGroupLinear
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR => {
            let f = zero_out_struct::<
                sys::VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR,
            >(node);
            f.workgroupMemoryExplicitLayout = sys::VK_TRUE;
            f.workgroupMemoryExplicitLayoutScalarBlockLayout = sys::VK_TRUE;
            f.workgroupMemoryExplicitLayout8BitAccess = sys::VK_TRUE;
            f.workgroupMemoryExplicitLayout16BitAccess = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR,
                workgroupMemoryExplicitLayout16BitAccess
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_UNTYPED_POINTERS_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceShaderUntypedPointersFeaturesKHR>(node);
            f.shaderUntypedPointers = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceShaderUntypedPointersFeaturesKHR,
                shaderUntypedPointers
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceVertexAttributeDivisorFeatures>(node);
            f.vertexAttributeInstanceRateDivisor = sys::VK_TRUE;
            f.vertexAttributeInstanceRateZeroDivisor = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceVertexAttributeDivisorFeatures,
                vertexAttributeInstanceRateZeroDivisor
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceVulkan11Features>(node);
            f.storageBuffer16BitAccess = sys::VK_TRUE;
            f.uniformAndStorageBuffer16BitAccess = sys::VK_TRUE;
            f.storagePushConstant16 = sys::VK_TRUE;
            f.storageInputOutput16 = sys::VK_TRUE;
            f.multiview = sys::VK_TRUE;
            f.multiviewGeometryShader = sys::VK_TRUE;
            f.variablePointersStorageBuffer = sys::VK_TRUE;
            f.variablePointers = sys::VK_TRUE;
            f.protectedMemory = sys::VK_TRUE;
            f.samplerYcbcrConversion = sys::VK_TRUE;
            f.shaderDrawParameters = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceVulkan11Features, shaderDrawParameters)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceVulkan12Features>(node);
            f.samplerMirrorClampToEdge = sys::VK_TRUE;
            f.drawIndirectCount = sys::VK_TRUE;
            f.storageBuffer8BitAccess = sys::VK_TRUE;
            f.uniformAndStorageBuffer8BitAccess = sys::VK_TRUE;
            f.storagePushConstant8 = sys::VK_TRUE;
            f.shaderBufferInt64Atomics = sys::VK_TRUE;
            f.shaderSharedInt64Atomics = sys::VK_TRUE;
            f.shaderFloat16 = sys::VK_TRUE;
            f.shaderInt8 = sys::VK_TRUE;
            f.descriptorIndexing = sys::VK_TRUE;
            f.shaderInputAttachmentArrayDynamicIndexing = sys::VK_TRUE;
            f.shaderUniformTexelBufferArrayDynamicIndexing = sys::VK_TRUE;
            f.shaderStorageTexelBufferArrayDynamicIndexing = sys::VK_TRUE;
            f.shaderUniformBufferArrayNonUniformIndexing = sys::VK_TRUE;
            f.shaderSampledImageArrayNonUniformIndexing = sys::VK_TRUE;
            f.shaderStorageBufferArrayNonUniformIndexing = sys::VK_TRUE;
            f.shaderStorageImageArrayNonUniformIndexing = sys::VK_TRUE;
            f.shaderInputAttachmentArrayNonUniformIndexing = sys::VK_TRUE;
            f.shaderUniformTexelBufferArrayNonUniformIndexing = sys::VK_TRUE;
            f.shaderStorageTexelBufferArrayNonUniformIndexing = sys::VK_TRUE;
            f.descriptorBindingUniformBufferUpdateAfterBind = sys::VK_TRUE;
            f.descriptorBindingSampledImageUpdateAfterBind = sys::VK_TRUE;
            f.descriptorBindingStorageImageUpdateAfterBind = sys::VK_TRUE;
            f.descriptorBindingStorageBufferUpdateAfterBind = sys::VK_TRUE;
            f.descriptorBindingUniformTexelBufferUpdateAfterBind = sys::VK_TRUE;
            f.descriptorBindingStorageTexelBufferUpdateAfterBind = sys::VK_TRUE;
            f.descriptorBindingUpdateUnusedWhilePending = sys::VK_TRUE;
            f.descriptorBindingPartiallyBound = sys::VK_TRUE;
            f.descriptorBindingVariableDescriptorCount = sys::VK_TRUE;
            f.runtimeDescriptorArray = sys::VK_TRUE;
            f.scalarBlockLayout = sys::VK_TRUE;
            f.imagelessFramebuffer = sys::VK_TRUE;
            f.uniformBufferStandardLayout = sys::VK_TRUE;
            f.shaderSubgroupExtendedTypes = sys::VK_TRUE;
            f.separateDepthStencilLayouts = sys::VK_TRUE;
            f.hostQueryReset = sys::VK_TRUE;
            f.timelineSemaphore = sys::VK_TRUE;
            f.bufferDeviceAddress = sys::VK_TRUE;
            f.shaderOutputViewportIndex = sys::VK_TRUE;
            f.shaderOutputLayer = sys::VK_TRUE;
            f.vulkanMemoryModel = sys::VK_TRUE;
            f.vulkanMemoryModelDeviceScope = sys::VK_TRUE;
            f.vulkanMemoryModelAvailabilityVisibilityChains = sys::VK_TRUE;
            f.subgroupBroadcastDynamicId = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceVulkan12Features, subgroupBroadcastDynamicId)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RELAXED_LINE_RASTERIZATION_FEATURES_IMG => {
            let f =
                zero_out_struct::<sys::VkPhysicalDeviceRelaxedLineRasterizationFeaturesIMG>(node);
            f.relaxedLineRasterization = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceRelaxedLineRasterizationFeaturesIMG,
                relaxedLineRasterization
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceHostImageCopyFeatures>(node);
            f.hostImageCopy = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceHostImageCopyFeatures, hostImageCopy)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceVulkan13Features>(node);
            f.robustImageAccess = sys::VK_TRUE;
            f.inlineUniformBlock = sys::VK_TRUE;
            f.descriptorBindingInlineUniformBlockUpdateAfterBind = sys::VK_TRUE;
            f.pipelineCreationCacheControl = sys::VK_TRUE;
            f.privateData = sys::VK_TRUE;
            f.shaderDemoteToHelperInvocation = sys::VK_TRUE;
            f.shaderTerminateInvocation = sys::VK_TRUE;
            f.subgroupSizeControl = sys::VK_TRUE;
            f.computeFullSubgroups = sys::VK_TRUE;
            f.shaderZeroInitializeWorkgroupMemory = sys::VK_TRUE;
            f.synchronization2 = sys::VK_TRUE;
            f.dynamicRendering = sys::VK_TRUE;
            f.shaderIntegerDotProduct = sys::VK_TRUE;
            f.maintenance4 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceVulkan13Features, maintenance4)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceVulkan14Features>(node);
            f.globalPriorityQuery = sys::VK_TRUE;
            f.shaderSubgroupRotate = sys::VK_TRUE;
            f.shaderSubgroupRotateClustered = sys::VK_TRUE;
            f.shaderFloatControls2 = sys::VK_TRUE;
            f.shaderExpectAssume = sys::VK_TRUE;
            f.rectangularLines = sys::VK_TRUE;
            f.bresenhamLines = sys::VK_TRUE;
            f.stippledRectangularLines = sys::VK_TRUE;
            f.stippledBresenhamLines = sys::VK_TRUE;
            f.vertexAttributeInstanceRateDivisor = sys::VK_TRUE;
            f.vertexAttributeInstanceRateZeroDivisor = sys::VK_TRUE;
            f.indexTypeUint8 = sys::VK_TRUE;
            f.dynamicRenderingLocalRead = sys::VK_TRUE;
            f.maintenance5 = sys::VK_TRUE;
            f.maintenance6 = sys::VK_TRUE;
            f.pipelineProtectedAccess = sys::VK_TRUE;
            f.pipelineRobustness = sys::VK_TRUE;
            f.hostImageCopy = sys::VK_TRUE;
            f.pushDescriptor = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceVulkan14Features, pushDescriptor)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_FORMAT_RESOLVE_FEATURES_ANDROID => {
            let f = zero_out_struct::<android::VkPhysicalDeviceExternalFormatResolveFeaturesANDROID>(
                node,
            );
            f.external_format_resolve = sys::VkBool32::from(cfg!(target_os = "android"));
            feat_end!(
                android::VkPhysicalDeviceExternalFormatResolveFeaturesANDROID,
                external_format_resolve
            )
        }
        _ => None,
    }
}

pub(crate) unsafe fn check_core_features_supported(req: &sys::VkPhysicalDeviceFeatures) -> bool {
    let mut sup = sys::VkPhysicalDeviceFeatures::default();
    fill_physical_device_features(&mut sup);
    let n = core::mem::size_of::<sys::VkPhysicalDeviceFeatures>() / core::mem::size_of::<u32>();
    let rp = req as *const sys::VkPhysicalDeviceFeatures as *const u32;
    let sp = &sup as *const sys::VkPhysicalDeviceFeatures as *const u32;
    for i in 0..n {
        if *rp.add(i) != 0 && *sp.add(i) == 0 {
            return false;
        }
    }
    true
}

pub(crate) unsafe fn validate_device_create_features(ci: &sys::VkDeviceCreateInfo) -> bool {
    if !ci.pEnabledFeatures.is_null() && !check_core_features_supported(&*ci.pEnabledFeatures) {
        return false;
    }
    let mut ok = true;
    walk_pnext(ci.pNext, |node| {
        if !ok {
            return;
        }
        if (*node).sType == sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 {
            let f2 = &*(node as *const sys::VkPhysicalDeviceFeatures2);
            if !check_core_features_supported(&f2.features) {
                ok = false;
            }
            return;
        }
        let mut scratch = [0u64; 64]; // 512 bytes, 8-byte aligned
        let out_node = scratch.as_mut_ptr() as *mut sys::VkBaseOutStructure;
        (*out_node).sType = (*node).sType;
        (*out_node).pNext = core::ptr::null_mut();
        if let Some(end_byte) = fill_feature_struct_node(out_node) {
            let start = core::mem::size_of::<sys::VkBaseOutStructure>();
            debug_assert!(end_byte <= core::mem::size_of_val(&scratch));
            let count = (end_byte - start) / core::mem::size_of::<u32>();
            let req_ptr = (node as *const u8).add(start) as *const u32;
            let sup_ptr = (out_node as *const u8).add(start) as *const u32;
            for i in 0..count {
                if *req_ptr.add(i) != 0 && *sup_ptr.add(i) == 0 {
                    ok = false;
                    break;
                }
            }
        }
    });
    ok
}

pub(crate) struct PipeExecInfo {
    pub(crate) stage: sys::VkShaderStageFlags,
    pub(crate) name: &'static str,
    pub(crate) description: &'static str,
    pub(crate) subgroup_size: u32,
    pub(crate) stats: Vec<(&'static str, &'static str, u64)>,
    pub(crate) summary: String,
}

pub(crate) fn collect_pipeline_executables(
    ps: &PipelineState,
    wave_lanes: u32,
) -> Vec<PipeExecInfo> {
    let mut out = Vec::new();
    if let Some(ref cs) = ps.compute {
        out.push(PipeExecInfo {
            stage: sys::VK_SHADER_STAGE_COMPUTE_BIT,
            name: "Compute Shader",
            description: "VROOOM Cranelift SIMD compute wave kernel",
            subgroup_size: cs.subgroup_size,
            stats: vec![
                ("SIMD Wave Lanes", "Number of lanes executed per SIMD wave", wave_lanes as u64),
                (
                    "Subgroup Size",
                    "Compiled compute subgroup width in invocations",
                    cs.subgroup_size as u64,
                ),
                (
                    "Workgroup Shared Memory Bytes",
                    "LDS bytes allocated per workgroup",
                    cs.workgroup_mem_bytes as u64,
                ),
                (
                    "Coroutine Spill Frame Bytes",
                    "Barrier coroutine spill slab bytes per invocation",
                    cs.spill_frame_bytes as u64,
                ),
                (
                    "Texture Sample Sites",
                    "Number of specialized texture sampling sites",
                    cs.sample_sites.len() as u64,
                ),
            ],
            summary: format!(
                "VROOOM Compute Kernel: local_size={:?}, subgroup_size={}, wave_lanes={}, lds_bytes={}, spill_bytes={}, barrier={}, sample_sites={}\n",
                cs.local_size,
                cs.subgroup_size,
                wave_lanes,
                cs.workgroup_mem_bytes,
                cs.spill_frame_bytes,
                cs.has_control_barrier,
                cs.sample_sites.len(),
            ),
        });
    }
    if let Some(ref gfx) = ps.graphics {
        out.push(PipeExecInfo {
            stage: sys::VK_SHADER_STAGE_VERTEX_BIT,
            name: "Vertex Shader",
            description: "VROOOM Cranelift SIMD vertex wave kernel",
            subgroup_size: 4,
            stats: vec![
                ("SIMD Wave Lanes", "Number of lanes executed per SIMD wave", wave_lanes as u64),
                (
                    "Output Varying Scalars",
                    "Number of scalar varying outputs written by vertex shader",
                    gfx.vs.output_varying_scalars as u64,
                ),
                (
                    "Texture Sample Sites",
                    "Number of specialized texture sampling sites",
                    gfx.vs.sample_sites.len() as u64,
                ),
            ],
            summary: format!(
                "VROOOM Vertex Kernel: wave_lanes={}, output_varyings={}, clip_dists={}, cull_dists={}, sample_sites={}\n",
                wave_lanes,
                gfx.vs.output_varying_scalars,
                gfx.vs.clip_distance_count,
                gfx.vs.cull_distance_count,
                gfx.vs.sample_sites.len(),
            ),
        });
        if let Some(ref gs) = gfx.gs {
            out.push(PipeExecInfo {
                stage: sys::VK_SHADER_STAGE_GEOMETRY_BIT,
                name: "Geometry Shader",
                description: "VROOOM Cranelift geometry shader kernel",
                subgroup_size: 4,
                stats: vec![
                    ("Max Output Vertices", "Maximum vertices emitted per invocation", gs.max_vertices as u64),
                    ("Invocations", "Number of geometry shader invocations per primitive", gs.invocations as u64),
                    (
                        "Output Varying Scalars",
                        "Number of scalar varying outputs written by geometry shader",
                        gs.output_varying_scalars as u64,
                    ),
                ],
                summary: format!(
                    "VROOOM Geometry Kernel: max_vertices={}, invocations={}, output_varyings={}, sample_sites={}\n",
                    gs.max_vertices,
                    gs.invocations,
                    gs.output_varying_scalars,
                    gs.sample_sites.len(),
                ),
            });
        }
        if let Some(ref fs) = gfx.fs {
            out.push(PipeExecInfo {
                stage: sys::VK_SHADER_STAGE_FRAGMENT_BIT,
                name: "Fragment Shader",
                description: "VROOOM Cranelift SIMD fragment wave kernel",
                subgroup_size: 4,
                stats: vec![
                    ("SIMD Wave Lanes", "Number of lanes executed per SIMD wave", wave_lanes as u64),
                    (
                        "Input Varying Scalars",
                        "Number of scalar varying inputs read by fragment shader",
                        fs.input_varying_scalars as u64,
                    ),
                    (
                        "Texture Sample Sites",
                        "Number of specialized texture sampling sites",
                        fs.sample_sites.len() as u64,
                    ),
                ],
                summary: format!(
                    "VROOOM Fragment Kernel: wave_lanes={}, input_varyings={}, fast_affine={}, discard={}, writes_depth={}, writes_sref={}, sample_sites={}\n",
                    wave_lanes,
                    fs.input_varying_scalars,
                    fs.fast_affine_nodepth_fn.is_some(),
                    fs.uses_discard,
                    fs.writes_depth,
                    fs.writes_stencil_ref,
                    fs.sample_sites.len(),
                ),
            });
        }
    }
    out
}

pub(crate) fn is_supported_depth_stencil_format(format: sys::VkFormat) -> bool {
    matches!(
        format,
        sys::VK_FORMAT_D16_UNORM
            | sys::VK_FORMAT_X8_D24_UNORM_PACK32
            | sys::VK_FORMAT_D32_SFLOAT
            | sys::VK_FORMAT_S8_UINT
            | sys::VK_FORMAT_D16_UNORM_S8_UINT
            | sys::VK_FORMAT_D24_UNORM_S8_UINT
            | sys::VK_FORMAT_D32_SFLOAT_S8_UINT
    )
}

pub(crate) fn is_supported_color_image_format(format: sys::VkFormat) -> bool {
    matches!(
        format,
        sys::VK_FORMAT_R8_UNORM
            | sys::VK_FORMAT_R8_SNORM
            | sys::VK_FORMAT_R8_UINT
            | sys::VK_FORMAT_R8_SINT
            | sys::VK_FORMAT_R8_SRGB
            | sys::VK_FORMAT_R8G8_UNORM
            | sys::VK_FORMAT_R8G8_SNORM
            | sys::VK_FORMAT_R8G8_UINT
            | sys::VK_FORMAT_R8G8_SINT
            | sys::VK_FORMAT_R8G8_SRGB
            | sys::VK_FORMAT_R8G8B8A8_UNORM
            | sys::VK_FORMAT_R8G8B8A8_SNORM
            | sys::VK_FORMAT_R8G8B8A8_UINT
            | sys::VK_FORMAT_R8G8B8A8_SINT
            | sys::VK_FORMAT_R8G8B8A8_SRGB
            | sys::VK_FORMAT_B8G8R8A8_UNORM
            | sys::VK_FORMAT_B8G8R8A8_SNORM
            | sys::VK_FORMAT_B8G8R8A8_SRGB
            | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32
            | sys::VK_FORMAT_A8B8G8R8_SNORM_PACK32
            | sys::VK_FORMAT_A8B8G8R8_UINT_PACK32
            | sys::VK_FORMAT_A8B8G8R8_SINT_PACK32
            | sys::VK_FORMAT_A8B8G8R8_SRGB_PACK32
            | sys::VK_FORMAT_R4G4B4A4_UNORM_PACK16
            | sys::VK_FORMAT_B4G4R4A4_UNORM_PACK16
            | sys::VK_FORMAT_A4R4G4B4_UNORM_PACK16
            | sys::VK_FORMAT_A4B4G4R4_UNORM_PACK16
            | sys::VK_FORMAT_R5G6B5_UNORM_PACK16
            | sys::VK_FORMAT_B5G6R5_UNORM_PACK16
            | sys::VK_FORMAT_R5G5B5A1_UNORM_PACK16
            | sys::VK_FORMAT_B5G5R5A1_UNORM_PACK16
            | sys::VK_FORMAT_A1R5G5B5_UNORM_PACK16
            | sys::VK_FORMAT_A1B5G5R5_UNORM_PACK16
            | sys::VK_FORMAT_A8_UNORM
            | sys::VK_FORMAT_A2R10G10B10_UNORM_PACK32
            | sys::VK_FORMAT_A2R10G10B10_UINT_PACK32
            | sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32
            | sys::VK_FORMAT_A2B10G10R10_UINT_PACK32
            | sys::VK_FORMAT_B10G11R11_UFLOAT_PACK32
            | sys::VK_FORMAT_E5B9G9R9_UFLOAT_PACK32
            | sys::VK_FORMAT_R16_UNORM
            | sys::VK_FORMAT_R16_SNORM
            | sys::VK_FORMAT_R16_UINT
            | sys::VK_FORMAT_R16_SINT
            | sys::VK_FORMAT_R16_SFLOAT
            | sys::VK_FORMAT_R16G16_UNORM
            | sys::VK_FORMAT_R16G16_SNORM
            | sys::VK_FORMAT_R16G16_UINT
            | sys::VK_FORMAT_R16G16_SINT
            | sys::VK_FORMAT_R16G16_SFLOAT
            | sys::VK_FORMAT_R16G16B16A16_UNORM
            | sys::VK_FORMAT_R16G16B16A16_SNORM
            | sys::VK_FORMAT_R16G16B16A16_UINT
            | sys::VK_FORMAT_R16G16B16A16_SINT
            | sys::VK_FORMAT_R16G16B16A16_SFLOAT
            | sys::VK_FORMAT_R32_UINT
            | sys::VK_FORMAT_R32_SINT
            | sys::VK_FORMAT_R32_SFLOAT
            | sys::VK_FORMAT_R32G32_UINT
            | sys::VK_FORMAT_R32G32_SINT
            | sys::VK_FORMAT_R32G32_SFLOAT
            | sys::VK_FORMAT_R32G32B32A32_UINT
            | sys::VK_FORMAT_R32G32B32A32_SINT
            | sys::VK_FORMAT_R32G32B32A32_SFLOAT
    )
}

pub(crate) fn is_supported_vertex_format(format: sys::VkFormat) -> bool {
    matches!(
        format,
        sys::VK_FORMAT_R8_UNORM
            | sys::VK_FORMAT_R8_SNORM
            | sys::VK_FORMAT_R8_USCALED
            | sys::VK_FORMAT_R8_SSCALED
            | sys::VK_FORMAT_R8_UINT
            | sys::VK_FORMAT_R8_SINT
            | sys::VK_FORMAT_R8G8_UNORM
            | sys::VK_FORMAT_R8G8_SNORM
            | sys::VK_FORMAT_R8G8_USCALED
            | sys::VK_FORMAT_R8G8_SSCALED
            | sys::VK_FORMAT_R8G8_UINT
            | sys::VK_FORMAT_R8G8_SINT
            | sys::VK_FORMAT_R8G8B8_UNORM
            | sys::VK_FORMAT_R8G8B8_SNORM
            | sys::VK_FORMAT_R8G8B8_USCALED
            | sys::VK_FORMAT_R8G8B8_SSCALED
            | sys::VK_FORMAT_R8G8B8_UINT
            | sys::VK_FORMAT_R8G8B8_SINT
            | sys::VK_FORMAT_R8G8B8A8_UNORM
            | sys::VK_FORMAT_R8G8B8A8_SNORM
            | sys::VK_FORMAT_R8G8B8A8_USCALED
            | sys::VK_FORMAT_R8G8B8A8_SSCALED
            | sys::VK_FORMAT_R8G8B8A8_UINT
            | sys::VK_FORMAT_R8G8B8A8_SINT
            | sys::VK_FORMAT_B8G8R8A8_UNORM
            | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32
            | sys::VK_FORMAT_A8B8G8R8_SNORM_PACK32
            | sys::VK_FORMAT_A8B8G8R8_UINT_PACK32
            | sys::VK_FORMAT_A8B8G8R8_SINT_PACK32
            | sys::VK_FORMAT_A2R10G10B10_UNORM_PACK32
            | sys::VK_FORMAT_A2R10G10B10_SNORM_PACK32
            | sys::VK_FORMAT_A2R10G10B10_UINT_PACK32
            | sys::VK_FORMAT_A2R10G10B10_SINT_PACK32
            | sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32
            | sys::VK_FORMAT_A2B10G10R10_SNORM_PACK32
            | sys::VK_FORMAT_A2B10G10R10_UINT_PACK32
            | sys::VK_FORMAT_A2B10G10R10_SINT_PACK32
            | sys::VK_FORMAT_R16_UNORM
            | sys::VK_FORMAT_R16_SNORM
            | sys::VK_FORMAT_R16_USCALED
            | sys::VK_FORMAT_R16_SSCALED
            | sys::VK_FORMAT_R16_UINT
            | sys::VK_FORMAT_R16_SINT
            | sys::VK_FORMAT_R16_SFLOAT
            | sys::VK_FORMAT_R16G16_UNORM
            | sys::VK_FORMAT_R16G16_SNORM
            | sys::VK_FORMAT_R16G16_USCALED
            | sys::VK_FORMAT_R16G16_SSCALED
            | sys::VK_FORMAT_R16G16_UINT
            | sys::VK_FORMAT_R16G16_SINT
            | sys::VK_FORMAT_R16G16_SFLOAT
            | sys::VK_FORMAT_R16G16B16_UNORM
            | sys::VK_FORMAT_R16G16B16_SNORM
            | sys::VK_FORMAT_R16G16B16_USCALED
            | sys::VK_FORMAT_R16G16B16_SSCALED
            | sys::VK_FORMAT_R16G16B16_UINT
            | sys::VK_FORMAT_R16G16B16_SINT
            | sys::VK_FORMAT_R16G16B16_SFLOAT
            | sys::VK_FORMAT_R16G16B16A16_UNORM
            | sys::VK_FORMAT_R16G16B16A16_SNORM
            | sys::VK_FORMAT_R16G16B16A16_USCALED
            | sys::VK_FORMAT_R16G16B16A16_SSCALED
            | sys::VK_FORMAT_R16G16B16A16_UINT
            | sys::VK_FORMAT_R16G16B16A16_SINT
            | sys::VK_FORMAT_R16G16B16A16_SFLOAT
            | sys::VK_FORMAT_R32_UINT
            | sys::VK_FORMAT_R32_SINT
            | sys::VK_FORMAT_R32_SFLOAT
            | sys::VK_FORMAT_R32G32_UINT
            | sys::VK_FORMAT_R32G32_SINT
            | sys::VK_FORMAT_R32G32_SFLOAT
            | sys::VK_FORMAT_R32G32B32_UINT
            | sys::VK_FORMAT_R32G32B32_SINT
            | sys::VK_FORMAT_R32G32B32_SFLOAT
            | sys::VK_FORMAT_R32G32B32A32_UINT
            | sys::VK_FORMAT_R32G32B32A32_SINT
            | sys::VK_FORMAT_R32G32B32A32_SFLOAT
    )
}

pub(crate) fn compute_format_properties(format: sys::VkFormat) -> sys::VkFormatProperties {
    let mut out = sys::VkFormatProperties::default();
    let fmt_u32 = format as u32;

    if etc2::is_etc2_eac_format(fmt_u32)
        || astc::is_astc_ldr_format(fmt_u32)
        || bc::is_bc_format(fmt_u32)
    {
        let flags = sys::VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT
            | sys::VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT
            | sys::VK_FORMAT_FEATURE_BLIT_SRC_BIT
            | sys::VK_FORMAT_FEATURE_TRANSFER_SRC_BIT
            | sys::VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        out.linearTilingFeatures = flags;
        out.optimalTilingFeatures = flags;
        return out;
    }

    if matches!(
        format,
        sys::VK_FORMAT_R10X6_UNORM_PACK16 | sys::VK_FORMAT_R10X6G10X6_UNORM_2PACK16
    ) {
        // P010 plane-compatible formats (Vulkan §48.1.3): sampled + transfer only.
        let flags = sys::VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT
            | sys::VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT
            | sys::VK_FORMAT_FEATURE_BLIT_SRC_BIT
            | sys::VK_FORMAT_FEATURE_TRANSFER_SRC_BIT
            | sys::VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        out.linearTilingFeatures = flags;
        out.optimalTilingFeatures = flags;
        return out;
    }

    if ycbcr::is_supported_ycbcr_format(fmt_u32) {
        let mut flags = sys::VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT
            | sys::VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT
            | sys::VK_FORMAT_FEATURE_TRANSFER_SRC_BIT
            | sys::VK_FORMAT_FEATURE_TRANSFER_DST_BIT
            | sys::VK_FORMAT_FEATURE_COSITED_CHROMA_SAMPLES_BIT
            | sys::VK_FORMAT_FEATURE_MIDPOINT_CHROMA_SAMPLES_BIT
            | sys::VK_FORMAT_FEATURE_SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER_BIT
            | sys::VK_FORMAT_FEATURE_SAMPLED_IMAGE_YCBCR_CONVERSION_SEPARATE_RECONSTRUCTION_FILTER_BIT;
        if ycbcr::ycbcr_plane_count(fmt_u32) > 1 {
            flags |= sys::VK_FORMAT_FEATURE_DISJOINT_BIT;
        }
        out.linearTilingFeatures = flags;
        out.optimalTilingFeatures = flags;
        return out;
    }

    let Some(info) = format_info(format) else {
        return out;
    };
    if info.is_compressed || info.plane_count != 1 {
        return out;
    }

    if is_supported_depth_stencil_format(format) {
        let mut flags = sys::VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT
            | sys::VK_FORMAT_FEATURE_BLIT_DST_BIT
            | sys::VK_FORMAT_FEATURE_BLIT_SRC_BIT
            | sys::VK_FORMAT_FEATURE_TRANSFER_SRC_BIT
            | sys::VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        if info.is_depth || info.is_stencil {
            flags |= sys::VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
        }
        out.linearTilingFeatures = flags;
        out.optimalTilingFeatures = flags;
        return out;
    }

    if is_supported_color_image_format(format) {
        let is_int = matches!(
            info.components[0].numeric,
            NumericFormat::UInt | NumericFormat::SInt
        );
        let is_srgb = info.is_srgb;
        let is_e5b9 = format == sys::VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
        let is_32bit_atomic = matches!(format, sys::VK_FORMAT_R32_UINT | sys::VK_FORMAT_R32_SINT);

        let mut img_flags = sys::VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT
            | sys::VK_FORMAT_FEATURE_BLIT_SRC_BIT
            | sys::VK_FORMAT_FEATURE_TRANSFER_SRC_BIT
            | sys::VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        if !is_e5b9 {
            img_flags |=
                sys::VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | sys::VK_FORMAT_FEATURE_BLIT_DST_BIT;
        }
        if !is_int {
            img_flags |= sys::VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
            if !is_e5b9 {
                img_flags |= sys::VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT;
            }
        }
        if !is_srgb && !is_e5b9 {
            img_flags |= sys::VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
            if is_32bit_atomic {
                img_flags |= sys::VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT;
            }
        }
        out.linearTilingFeatures = img_flags;
        out.optimalTilingFeatures = img_flags;

        if !is_srgb && !is_e5b9 {
            out.bufferFeatures |= sys::VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT
                | sys::VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT;
            if is_32bit_atomic {
                out.bufferFeatures |= sys::VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_ATOMIC_BIT;
            }
        }
    }

    if is_supported_vertex_format(format) {
        out.bufferFeatures |= sys::VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT;
    }
    if vrooom_jit::rt::is_supported_as_vertex_format(format as u32) {
        out.bufferFeatures |= sys::VK_FORMAT_FEATURE_ACCELERATION_STRUCTURE_VERTEX_BUFFER_BIT_KHR;
    }

    out
}

pub(crate) fn fill_queue_family_properties(props: &mut sys::VkQueueFamilyProperties) {
    *props = sys::VkQueueFamilyProperties {
        queueFlags: sys::VK_QUEUE_GRAPHICS_BIT
            | sys::VK_QUEUE_COMPUTE_BIT
            | sys::VK_QUEUE_TRANSFER_BIT
            | sys::VK_QUEUE_PROTECTED_BIT,
        queueCount: 2,
        timestampValidBits: 64,
        minImageTransferGranularity: sys::VkExtent3D {
            width: 1,
            height: 1,
            depth: 1,
        },
    };
}

pub(crate) fn host_memory_heap_size() -> u64 {
    const DEFAULT_HEAP: u64 = 8 * 1024 * 1024 * 1024;
    const MIN_HEAP: u64 = 1024 * 1024 * 1024;
    const MAX_HEAP: u64 = 64 * 1024 * 1024 * 1024;
    let pages = unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) };
    let page_sz = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if pages > 0 && page_sz > 0 {
        let total = (pages as u64).saturating_mul(page_sz as u64);
        ((total / 4).saturating_mul(3)).clamp(MIN_HEAP, MAX_HEAP)
    } else {
        DEFAULT_HEAP
    }
}

pub(crate) fn host_max_allocation_size() -> u64 {
    let heap = host_memory_heap_size();
    (heap / 2)
        .clamp(2 * 1024 * 1024 * 1024, 16 * 1024 * 1024 * 1024)
        .min(heap)
}

fn parse_proc_meminfo_available_bytes() -> Option<u64> {
    let contents = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in contents.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb.saturating_mul(1024));
        }
    }
    None
}

fn host_available_memory_bytes(heap_size: u64) -> u64 {
    if let Some(avail) = parse_proc_meminfo_available_bytes() {
        return avail.min(heap_size);
    }
    let avail_pages = unsafe { libc::sysconf(libc::_SC_AVPHYS_PAGES) };
    let page_sz = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if avail_pages > 0 && page_sz > 0 {
        (avail_pages as u64)
            .saturating_mul(page_sz as u64)
            .min(heap_size)
    } else {
        heap_size / 2
    }
}

pub(crate) fn fill_memory_properties(props: &mut sys::VkPhysicalDeviceMemoryProperties) {
    *props = sys::VkPhysicalDeviceMemoryProperties::default();
    props.memoryHeapCount = 1;
    props.memoryHeaps[0] = sys::VkMemoryHeap {
        size: host_memory_heap_size(),
        flags: sys::VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
    };
    props.memoryTypeCount = 2;
    props.memoryTypes[0] = sys::VkMemoryType {
        propertyFlags: sys::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
            | sys::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | sys::VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            | sys::VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        heapIndex: 0,
    };
    props.memoryTypes[1] = sys::VkMemoryType {
        propertyFlags: sys::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
            | sys::VK_MEMORY_PROPERTY_PROTECTED_BIT,
        heapIndex: 0,
    };
}

pub(crate) fn enumerate_extensions(
    list: &[&str],
    p_property_count: *mut u32,
    p_properties: *mut sys::VkExtensionProperties,
) -> sys::VkResult {
    if p_property_count.is_null() {
        return sys::VK_ERROR_INITIALIZATION_FAILED;
    }
    let total = list.len() as u32;
    if p_properties.is_null() {
        unsafe { *p_property_count = total };
        return sys::VK_SUCCESS;
    }
    let cap = unsafe { *p_property_count };
    let count = cap.min(total);
    for (i, &ext_name) in list.iter().take(count as usize).enumerate() {
        let spec_version = vrooom_vk::extensions::extension_meta(ext_name)
            .map(|m| m.spec_version)
            .or_else(|| {
                (ext_name == wsi::VK_KHR_XLIB_SURFACE_EXTENSION_NAME)
                    .then_some(wsi::VK_KHR_XLIB_SURFACE_SPEC_VERSION)
            })
            .or_else(|| android::android_extension_spec_version(ext_name))
            .unwrap_or(1);
        let slot = unsafe { &mut *p_properties.add(i) };
        *slot = sys::VkExtensionProperties::default();
        write_vk_string(&mut slot.extensionName, ext_name);
        slot.specVersion = spec_version;
    }
    unsafe { *p_property_count = count };
    if count < total {
        sys::VK_INCOMPLETE
    } else {
        sys::VK_SUCCESS
    }
}

impl VrooomDriver {
    // ------------------------------------------------------------------------
    // Global Entrypoints
    // ------------------------------------------------------------------------

    pub(crate) unsafe fn enumerate_instance_version(p_api_version: *mut u32) -> sys::VkResult {
        if p_api_version.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        *p_api_version = VROOOM_API_VERSION;
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn enumerate_instance_extension_properties(
        _p_layer_name: *const c_char,
        p_property_count: *mut u32,
        p_properties: *mut sys::VkExtensionProperties,
    ) -> sys::VkResult {
        enumerate_extensions(INSTANCE_EXTENSIONS, p_property_count, p_properties)
    }

    pub(crate) unsafe fn enumerate_instance_layer_properties(
        p_property_count: *mut u32,
        _p_properties: *mut sys::VkLayerProperties,
    ) -> sys::VkResult {
        if !p_property_count.is_null() {
            *p_property_count = 0;
        }
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn create_instance(
        p_create_info: *const sys::VkInstanceCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_instance: *mut sys::VkInstance,
    ) -> sys::VkResult {
        if p_instance.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let requested_api =
            if !p_create_info.is_null() && !(*p_create_info).pApplicationInfo.is_null() {
                let v = (*(*p_create_info).pApplicationInfo).apiVersion;
                if v == 0 {
                    vrooom_vk::VK_API_VERSION_1_0
                } else {
                    v
                }
            } else {
                vrooom_vk::VK_API_VERSION_1_0
            };

        let mut enabled_inst_exts = std::collections::HashSet::new();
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
                    if !INSTANCE_EXTENSIONS.contains(&s) {
                        return sys::VK_ERROR_EXTENSION_NOT_PRESENT;
                    }
                    enabled_inst_exts.insert(s.to_owned());
                }
            }
        }
        let pd = Box::new(VrooomPhysicalDevice {
            header: DispatchableHeader::new(),
            instance: core::ptr::null_mut(),
            wave_width: WaveWidth::from_env(),
            device_type: configured_physical_device_type(),
        });
        let mut inst = Box::new(VrooomInstance {
            header: DispatchableHeader::new(),
            api_version: requested_api,
            physical_device: pd,
            debug_messengers: Mutex::new(Vec::new()),
            debug_messenger_count: AtomicU32::new(0),
            debug_reports: Mutex::new(Vec::new()),
            next_debug_id: core::sync::atomic::AtomicU64::new(1),
            enabled_extensions: enabled_inst_exts,
        });
        let inst_ptr: *mut VrooomInstance = &mut *inst;
        inst.physical_device.instance = inst_ptr;

        *p_instance = Box::into_raw(inst) as sys::VkInstance;
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn destroy_instance(
        instance: sys::VkInstance,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if !instance.is_null() {
            drop(Box::from_raw(instance as *mut VrooomInstance));
        }
    }

    pub(crate) unsafe fn get_instance_proc_addr(
        instance: sys::VkInstance,
        p_name: *const c_char,
    ) -> sys::PFN_vkVoidFunction {
        vk_icdGetInstanceProcAddr(instance, p_name)
    }

    // ------------------------------------------------------------------------
    // Physical Device Queries
    // ------------------------------------------------------------------------

    pub(crate) unsafe fn enumerate_physical_devices(
        instance: sys::VkInstance,
        p_physical_device_count: *mut u32,
        p_physical_devices: *mut sys::VkPhysicalDevice,
    ) -> sys::VkResult {
        if instance.is_null() || p_physical_device_count.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let inst = &*(instance as *const VrooomInstance);
        if p_physical_devices.is_null() {
            *p_physical_device_count = 1;
            return sys::VK_SUCCESS;
        }
        if *p_physical_device_count == 0 {
            return sys::VK_INCOMPLETE;
        }
        *p_physical_devices = (&*inst.physical_device as *const VrooomPhysicalDevice
            as *mut VrooomPhysicalDevice) as sys::VkPhysicalDevice;
        *p_physical_device_count = 1;
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn enumerate_physical_device_groups(
        instance: sys::VkInstance,
        p_physical_device_group_count: *mut u32,
        p_physical_device_group_properties: *mut sys::VkPhysicalDeviceGroupProperties,
    ) -> sys::VkResult {
        if instance.is_null() || p_physical_device_group_count.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let inst = &*(instance as *const VrooomInstance);
        if p_physical_device_group_properties.is_null() {
            *p_physical_device_group_count = 1;
            return sys::VK_SUCCESS;
        }
        if *p_physical_device_group_count == 0 {
            return sys::VK_INCOMPLETE;
        }
        let grp = &mut *p_physical_device_group_properties;
        grp.sType = sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GROUP_PROPERTIES;
        grp.physicalDeviceCount = 1;
        grp.physicalDevices[0] = (&*inst.physical_device as *const VrooomPhysicalDevice
            as *mut VrooomPhysicalDevice) as sys::VkPhysicalDevice;
        grp.subsetAllocation = sys::VK_FALSE;
        *p_physical_device_group_count = 1;
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn enumerate_device_extension_properties(
        _physical_device: sys::VkPhysicalDevice,
        _p_layer_name: *const c_char,
        p_property_count: *mut u32,
        p_properties: *mut sys::VkExtensionProperties,
    ) -> sys::VkResult {
        enumerate_extensions(DEVICE_EXTENSIONS, p_property_count, p_properties)
    }

    pub(crate) unsafe fn enumerate_device_layer_properties(
        _physical_device: sys::VkPhysicalDevice,
        p_property_count: *mut u32,
        _p_properties: *mut sys::VkLayerProperties,
    ) -> sys::VkResult {
        if !p_property_count.is_null() {
            *p_property_count = 0;
        }
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn get_physical_device_tool_properties(
        _physical_device: sys::VkPhysicalDevice,
        p_tool_count: *mut u32,
        _p_tool_properties: *mut sys::VkPhysicalDeviceToolProperties,
    ) -> sys::VkResult {
        if !p_tool_count.is_null() {
            *p_tool_count = 0;
        }
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn get_physical_device_properties(
        physical_device: sys::VkPhysicalDevice,
        p_properties: *mut sys::VkPhysicalDeviceProperties,
    ) {
        if physical_device.is_null() || p_properties.is_null() {
            return;
        }
        let pd = &*(physical_device as *const VrooomPhysicalDevice);
        fill_physical_device_properties(pd, &mut *p_properties);
    }

    pub(crate) unsafe fn get_physical_device_properties2(
        physical_device: sys::VkPhysicalDevice,
        p_properties: *mut sys::VkPhysicalDeviceProperties2,
    ) {
        if physical_device.is_null() || p_properties.is_null() {
            return;
        }
        let pd = &*(physical_device as *const VrooomPhysicalDevice);
        let out = &mut *p_properties;
        fill_physical_device_properties(pd, &mut out.properties);

        let subgroup_stages = sys::VK_SHADER_STAGE_VERTEX_BIT
            | sys::VK_SHADER_STAGE_GEOMETRY_BIT
            | sys::VK_SHADER_STAGE_FRAGMENT_BIT
            | sys::VK_SHADER_STAGE_COMPUTE_BIT;
        let subgroup_ops = sys::VK_SUBGROUP_FEATURE_BASIC_BIT
            | sys::VK_SUBGROUP_FEATURE_VOTE_BIT
            | sys::VK_SUBGROUP_FEATURE_ARITHMETIC_BIT
            | sys::VK_SUBGROUP_FEATURE_BALLOT_BIT
            | sys::VK_SUBGROUP_FEATURE_SHUFFLE_BIT
            | sys::VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT
            | sys::VK_SUBGROUP_FEATURE_CLUSTERED_BIT
            | sys::VK_SUBGROUP_FEATURE_QUAD_BIT
            | sys::VK_SUBGROUP_FEATURE_ROTATE_BIT
            | sys::VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT;
        let drv_info = format!(
            "Vulkan Rust Out-of-Order Machine v{}.{}.{} (Cranelift Wave={})",
            VROOOM_DRIVER_VERSION_MAJOR,
            VROOOM_DRIVER_VERSION_MINOR,
            VROOOM_DRIVER_VERSION_PATCH,
            pd.wave_width.lanes()
        );

        walk_pnext_mut(out.pNext, |node| match (*node).sType {
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES => {
                let dp = zero_out_struct::<sys::VkPhysicalDeviceDriverProperties>(node);
                // Unregistered (0) until a dedicated VkDriverId is registered with Khronos.
                dp.driverID = 0;
                write_vk_string(&mut dp.driverName, "VROOOM");
                write_vk_string(&mut dp.driverInfo, &drv_info);
                // Per Vulkan §4.1, must report 0.0.0.0 until a Khronos conformance
                // submission is formally approved.
                dp.conformanceVersion = sys::VkConformanceVersion {
                    major: 0,
                    minor: 0,
                    subminor: 0,
                    patch: 0,
                };
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES => {
                let sp = zero_out_struct::<sys::VkPhysicalDeviceSubgroupProperties>(node);
                sp.subgroupSize = 4;
                sp.supportedStages = subgroup_stages;
                sp.supportedOperations = subgroup_ops;
                sp.quadOperationsInAllStages = sys::VK_TRUE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES => {
                let idp = zero_out_struct::<sys::VkPhysicalDeviceIDProperties>(node);
                idp.deviceUUID = *b"VROOOM-DEV-00001";
                idp.driverUUID = *b"VROOOM-DRV-00001";
                idp.deviceLUIDValid = sys::VK_FALSE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_PROPERTIES => {
                let mp = zero_out_struct::<sys::VkPhysicalDeviceMultiviewProperties>(node);
                mp.maxMultiviewViewCount = 6;
                mp.maxMultiviewInstanceIndex = (1u32 << 27) - 1;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_PROPERTIES_EXT => {
                let p = zero_out_struct::<sys::VkPhysicalDeviceExtendedDynamicState3PropertiesEXT>(
                    node,
                );
                p.dynamicPrimitiveTopologyUnrestricted = sys::VK_FALSE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_PROPERTIES_EXT => {
                let p = zero_out_struct::<sys::VkPhysicalDeviceMultiDrawPropertiesEXT>(node);
                p.maxMultiDrawCount = vrooom_cmd::MAX_MULTI_DRAW_COUNT;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_PROPERTIES => {
                let _ = zero_out_struct::<sys::VkPhysicalDeviceProtectedMemoryProperties>(node);
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES => {
                let mp = zero_out_struct::<sys::VkPhysicalDeviceMaintenance3Properties>(node);
                mp.maxPerSetDescriptors = MAX_PER_SET_DESCRIPTORS;
                mp.maxMemoryAllocationSize = host_max_allocation_size();
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_POINT_CLIPPING_PROPERTIES => {
                let pp = zero_out_struct::<sys::VkPhysicalDevicePointClippingProperties>(node);
                pp.pointClippingBehavior = sys::VK_POINT_CLIPPING_BEHAVIOR_ALL_CLIP_PLANES;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES => {
                let fc = zero_out_struct::<sys::VkPhysicalDeviceFloatControlsProperties>(node);
                fc.denormBehaviorIndependence = sys::VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL;
                fc.roundingModeIndependence = sys::VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL;
                fc.shaderSignedZeroInfNanPreserveFloat16 = sys::VK_TRUE;
                fc.shaderSignedZeroInfNanPreserveFloat32 = sys::VK_TRUE;
                fc.shaderDenormPreserveFloat16 = sys::VK_TRUE;
                fc.shaderDenormPreserveFloat32 = sys::VK_TRUE;
                fc.shaderRoundingModeRTEFloat16 = sys::VK_TRUE;
                fc.shaderRoundingModeRTEFloat32 = sys::VK_TRUE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES => {
                let di = zero_out_struct::<sys::VkPhysicalDeviceDescriptorIndexingProperties>(node);
                di.maxUpdateAfterBindDescriptorsInAllPools = 500_000;
                di.shaderUniformBufferArrayNonUniformIndexingNative = sys::VK_TRUE;
                di.shaderSampledImageArrayNonUniformIndexingNative = sys::VK_TRUE;
                di.shaderStorageBufferArrayNonUniformIndexingNative = sys::VK_TRUE;
                di.shaderStorageImageArrayNonUniformIndexingNative = sys::VK_TRUE;
                di.shaderInputAttachmentArrayNonUniformIndexingNative = sys::VK_TRUE;
                di.robustBufferAccessUpdateAfterBind = sys::VK_TRUE;
                di.quadDivergentImplicitLod = sys::VK_TRUE;
                di.maxPerStageDescriptorUpdateAfterBindSamplers = 500_000;
                di.maxPerStageDescriptorUpdateAfterBindUniformBuffers = 500_000;
                di.maxPerStageDescriptorUpdateAfterBindStorageBuffers = 500_000;
                di.maxPerStageDescriptorUpdateAfterBindSampledImages = 500_000;
                di.maxPerStageDescriptorUpdateAfterBindStorageImages = 500_000;
                di.maxPerStageDescriptorUpdateAfterBindInputAttachments = 8;
                di.maxPerStageUpdateAfterBindResources = 500_000;
                di.maxDescriptorSetUpdateAfterBindSamplers = 500_000;
                di.maxDescriptorSetUpdateAfterBindUniformBuffers = 500_000;
                di.maxDescriptorSetUpdateAfterBindUniformBuffersDynamic = 16;
                di.maxDescriptorSetUpdateAfterBindStorageBuffers = 500_000;
                di.maxDescriptorSetUpdateAfterBindStorageBuffersDynamic = 16;
                di.maxDescriptorSetUpdateAfterBindSampledImages = 500_000;
                di.maxDescriptorSetUpdateAfterBindStorageImages = 500_000;
                di.maxDescriptorSetUpdateAfterBindInputAttachments = 8;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT => {
                let db =
                    zero_out_struct::<sys::VkPhysicalDeviceDescriptorBufferPropertiesEXT>(node);
                db.combinedImageSamplerDescriptorSingleArray = sys::VK_TRUE;
                db.bufferlessPushDescriptors = sys::VK_TRUE;
                db.allowSamplerImageViewPostSubmitCreation = sys::VK_FALSE;
                db.descriptorBufferOffsetAlignment = vrooom_jit::DB_OFFSET_ALIGNMENT;
                db.maxDescriptorBufferBindings = 8;
                db.maxResourceDescriptorBufferBindings = 8;
                db.maxSamplerDescriptorBufferBindings = 8;
                db.maxEmbeddedImmutableSamplerBindings = 8;
                db.maxEmbeddedImmutableSamplers = 4096;
                db.samplerDescriptorSize = vrooom_jit::DB_DESC_SIZE_SAMPLER as usize;
                db.combinedImageSamplerDescriptorSize = vrooom_jit::DB_DESC_SIZE_COMBINED as usize;
                db.sampledImageDescriptorSize = vrooom_jit::DB_DESC_SIZE_IMAGE as usize;
                db.storageImageDescriptorSize = vrooom_jit::DB_DESC_SIZE_IMAGE as usize;
                db.uniformTexelBufferDescriptorSize = vrooom_jit::DB_DESC_SIZE_IMAGE as usize;
                db.robustUniformTexelBufferDescriptorSize = vrooom_jit::DB_DESC_SIZE_IMAGE as usize;
                db.storageTexelBufferDescriptorSize = vrooom_jit::DB_DESC_SIZE_IMAGE as usize;
                db.robustStorageTexelBufferDescriptorSize = vrooom_jit::DB_DESC_SIZE_IMAGE as usize;
                db.uniformBufferDescriptorSize = vrooom_jit::DB_DESC_SIZE_BUFFER as usize;
                db.robustUniformBufferDescriptorSize = vrooom_jit::DB_DESC_SIZE_BUFFER as usize;
                db.storageBufferDescriptorSize = vrooom_jit::DB_DESC_SIZE_BUFFER as usize;
                db.robustStorageBufferDescriptorSize = vrooom_jit::DB_DESC_SIZE_BUFFER as usize;
                db.inputAttachmentDescriptorSize = vrooom_jit::DB_DESC_SIZE_IMAGE as usize;
                db.accelerationStructureDescriptorSize = vrooom_jit::DB_DESC_SIZE_AS as usize;
                db.maxSamplerDescriptorBufferRange = u32::MAX as u64;
                db.maxResourceDescriptorBufferRange = u32::MAX as u64;
                db.samplerDescriptorBufferAddressSpaceSize = u32::MAX as u64;
                db.resourceDescriptorBufferAddressSpaceSize = u32::MAX as u64;
                db.descriptorBufferAddressSpaceSize = u32::MAX as u64;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_FILTER_MINMAX_PROPERTIES => {
                let _ = zero_out_struct::<sys::VkPhysicalDeviceSamplerFilterMinmaxProperties>(node);
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_PROPERTIES => {
                let tp = zero_out_struct::<sys::VkPhysicalDeviceTimelineSemaphoreProperties>(node);
                tp.maxTimelineSemaphoreValueDifference = u64::MAX;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_STENCIL_RESOLVE_PROPERTIES => {
                let dr =
                    zero_out_struct::<sys::VkPhysicalDeviceDepthStencilResolveProperties>(node);
                dr.supportedDepthResolveModes = sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT
                    | sys::VK_RESOLVE_MODE_AVERAGE_BIT
                    | sys::VK_RESOLVE_MODE_MIN_BIT
                    | sys::VK_RESOLVE_MODE_MAX_BIT;
                dr.supportedStencilResolveModes = sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT
                    | sys::VK_RESOLVE_MODE_MIN_BIT
                    | sys::VK_RESOLVE_MODE_MAX_BIT;
                dr.independentResolveNone = sys::VK_TRUE;
                dr.independentResolve = sys::VK_TRUE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLE_LOCATIONS_PROPERTIES_EXT => {
                let sl = zero_out_struct::<sys::VkPhysicalDeviceSampleLocationsPropertiesEXT>(node);
                sl.sampleLocationSampleCounts =
                    sys::VK_SAMPLE_COUNT_1_BIT | sys::VK_SAMPLE_COUNT_4_BIT;
                sl.maxSampleLocationGridSize = sys::VkExtent2D {
                    width: 1,
                    height: 1,
                };
                sl.sampleLocationCoordinateRange = [0.0, 15.0 / 16.0];
                sl.sampleLocationSubPixelBits = 4;
                sl.variableSampleLocations = sys::VK_TRUE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_PROPERTIES_EXT => {
                let p =
                    zero_out_struct::<sys::VkPhysicalDeviceCustomBorderColorPropertiesEXT>(node);
                p.maxCustomBorderColorSamplers = 4096;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES => {
                let sc =
                    zero_out_struct::<sys::VkPhysicalDeviceSubgroupSizeControlProperties>(node);
                sc.minSubgroupSize = 4;
                sc.maxSubgroupSize = 64;
                sc.maxComputeWorkgroupSubgroups = 256;
                sc.requiredSubgroupSizeStages = sys::VK_SHADER_STAGE_COMPUTE_BIT;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR => {
                let p = zero_out_struct::<sys::VkPhysicalDeviceAccelerationStructurePropertiesKHR>(
                    node,
                );
                p.maxGeometryCount = 1u64 << 24;
                p.maxInstanceCount = 1u64 << 24;
                p.maxPrimitiveCount = 1u64 << 29;
                p.maxPerStageDescriptorAccelerationStructures = 500_000;
                p.maxPerStageDescriptorUpdateAfterBindAccelerationStructures = 500_000;
                p.maxDescriptorSetAccelerationStructures = 500_000;
                p.maxDescriptorSetUpdateAfterBindAccelerationStructures = 500_000;
                p.minAccelerationStructureScratchOffsetAlignment = 256;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_PROPERTIES => {
                let iu = zero_out_struct::<sys::VkPhysicalDeviceInlineUniformBlockProperties>(node);
                iu.maxInlineUniformBlockSize = MAX_INLINE_UNIFORM_BLOCK_SIZE;
                iu.maxPerStageDescriptorInlineUniformBlocks = 4;
                iu.maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks = 4;
                iu.maxDescriptorSetInlineUniformBlocks = 4;
                iu.maxDescriptorSetUpdateAfterBindInlineUniformBlocks = 4;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES => {
                let idp =
                    zero_out_struct::<sys::VkPhysicalDeviceShaderIntegerDotProductProperties>(node);
                idp.integerDotProduct8BitUnsignedAccelerated = sys::VK_TRUE;
                idp.integerDotProduct8BitSignedAccelerated = sys::VK_TRUE;
                idp.integerDotProduct8BitMixedSignednessAccelerated = sys::VK_TRUE;
                idp.integerDotProduct4x8BitPackedUnsignedAccelerated = sys::VK_TRUE;
                idp.integerDotProduct4x8BitPackedSignedAccelerated = sys::VK_TRUE;
                idp.integerDotProduct4x8BitPackedMixedSignednessAccelerated = sys::VK_TRUE;
                idp.integerDotProduct16BitUnsignedAccelerated = sys::VK_TRUE;
                idp.integerDotProduct16BitSignedAccelerated = sys::VK_TRUE;
                idp.integerDotProduct16BitMixedSignednessAccelerated = sys::VK_TRUE;
                idp.integerDotProduct32BitUnsignedAccelerated = sys::VK_TRUE;
                idp.integerDotProduct32BitSignedAccelerated = sys::VK_TRUE;
                idp.integerDotProduct32BitMixedSignednessAccelerated = sys::VK_TRUE;
                idp.integerDotProduct64BitUnsignedAccelerated = sys::VK_TRUE;
                idp.integerDotProduct64BitSignedAccelerated = sys::VK_TRUE;
                idp.integerDotProduct64BitMixedSignednessAccelerated = sys::VK_TRUE;
                idp.integerDotProductAccumulatingSaturating8BitUnsignedAccelerated = sys::VK_TRUE;
                idp.integerDotProductAccumulatingSaturating8BitSignedAccelerated = sys::VK_TRUE;
                idp.integerDotProductAccumulatingSaturating8BitMixedSignednessAccelerated =
                    sys::VK_TRUE;
                idp.integerDotProductAccumulatingSaturating4x8BitPackedUnsignedAccelerated =
                    sys::VK_TRUE;
                idp.integerDotProductAccumulatingSaturating4x8BitPackedSignedAccelerated =
                    sys::VK_TRUE;
                idp.integerDotProductAccumulatingSaturating4x8BitPackedMixedSignednessAccelerated =
                    sys::VK_TRUE;
                idp.integerDotProductAccumulatingSaturating16BitUnsignedAccelerated = sys::VK_TRUE;
                idp.integerDotProductAccumulatingSaturating16BitSignedAccelerated = sys::VK_TRUE;
                idp.integerDotProductAccumulatingSaturating16BitMixedSignednessAccelerated =
                    sys::VK_TRUE;
                idp.integerDotProductAccumulatingSaturating32BitUnsignedAccelerated = sys::VK_TRUE;
                idp.integerDotProductAccumulatingSaturating32BitSignedAccelerated = sys::VK_TRUE;
                idp.integerDotProductAccumulatingSaturating32BitMixedSignednessAccelerated =
                    sys::VK_TRUE;
                idp.integerDotProductAccumulatingSaturating64BitUnsignedAccelerated = sys::VK_TRUE;
                idp.integerDotProductAccumulatingSaturating64BitSignedAccelerated = sys::VK_TRUE;
                idp.integerDotProductAccumulatingSaturating64BitMixedSignednessAccelerated =
                    sys::VK_TRUE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_PROPERTIES_KHR => {
                let csd = zero_out_struct::<
                    sys::VkPhysicalDeviceComputeShaderDerivativesPropertiesKHR,
                >(node);
                csd.meshAndTaskShaderDerivatives = sys::VK_FALSE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_PROPERTIES => {
                let tb =
                    zero_out_struct::<sys::VkPhysicalDeviceTexelBufferAlignmentProperties>(node);
                tb.storageTexelBufferOffsetAlignmentBytes = 64;
                tb.storageTexelBufferOffsetSingleTexelAlignment = sys::VK_TRUE;
                tb.uniformTexelBufferOffsetAlignmentBytes = 64;
                tb.uniformTexelBufferOffsetSingleTexelAlignment = sys::VK_TRUE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES => {
                let m4 = zero_out_struct::<sys::VkPhysicalDeviceMaintenance4Properties>(node);
                m4.maxBufferSize = host_max_allocation_size();
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_PROPERTIES => {
                let m5 = zero_out_struct::<sys::VkPhysicalDeviceMaintenance5Properties>(node);
                m5.earlyFragmentMultisampleCoverageAfterSampleCounting = sys::VK_TRUE;
                m5.earlyFragmentSampleMaskTestBeforeSampleCounting = sys::VK_FALSE;
                m5.depthStencilSwizzleOneSupport = sys::VK_TRUE;
                m5.polygonModePointSize = sys::VK_TRUE;
                m5.nonStrictSinglePixelWideLinesUseParallelogram = sys::VK_TRUE;
                m5.nonStrictWideLinesUseParallelogram = sys::VK_TRUE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_PROPERTIES => {
                let m6 = zero_out_struct::<sys::VkPhysicalDeviceMaintenance6Properties>(node);
                m6.blockTexelViewCompatibleMultipleLayers = sys::VK_TRUE;
                m6.maxCombinedImageSamplerDescriptorCount = 1;
                m6.fragmentShadingRateClampCombinerInputs = sys::VK_FALSE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_PROPERTIES_KHR => {
                let m7 = zero_out_struct::<sys::VkPhysicalDeviceMaintenance7PropertiesKHR>(node);
                m7.robustFragmentShadingRateAttachmentAccess = sys::VK_FALSE;
                m7.separateDepthStencilAttachmentAccess = sys::VK_TRUE;
                m7.maxDescriptorSetTotalUniformBuffersDynamic = 16;
                m7.maxDescriptorSetTotalStorageBuffersDynamic = 16;
                m7.maxDescriptorSetTotalBuffersDynamic = 32;
                m7.maxDescriptorSetUpdateAfterBindTotalUniformBuffersDynamic = 16;
                m7.maxDescriptorSetUpdateAfterBindTotalStorageBuffersDynamic = 16;
                m7.maxDescriptorSetUpdateAfterBindTotalBuffersDynamic = 32;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LAYERED_API_PROPERTIES_LIST_KHR => {
                // Native (non-layered) Vulkan driver: preserve caller's `pLayeredApis` pointer
                // and explicitly report `layeredApiCount = 0`.
                let list = &mut *(node as *mut sys::VkPhysicalDeviceLayeredApiPropertiesListKHR);
                list.layeredApiCount = 0;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_9_PROPERTIES_KHR => {
                let m9 = zero_out_struct::<sys::VkPhysicalDeviceMaintenance9PropertiesKHR>(node);
                m9.image2DViewOf3DSparse = sys::VK_FALSE;
                m9.defaultVertexAttributeValue =
                    sys::VK_DEFAULT_VERTEX_ATTRIBUTE_VALUE_ZERO_ZERO_ZERO_ONE_KHR;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_10_PROPERTIES_KHR => {
                let m10 = zero_out_struct::<sys::VkPhysicalDeviceMaintenance10PropertiesKHR>(node);
                // border_color_for_image replaces the border texel in RGBA order and
                // then applies the view swizzle, so opaque black is never channel-swapped
                // for the 4444 formats; report that instead of the conservative FALSE.
                m10.rgba4OpaqueBlackSwizzled = sys::VK_TRUE;
                m10.resolveSrgbFormatAppliesTransferFunction = sys::VK_TRUE;
                m10.resolveSrgbFormatSupportsTransferFunctionControl = sys::VK_FALSE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_PROPERTIES_EXT => {
                let gpl = zero_out_struct::<
                    sys::VkPhysicalDeviceGraphicsPipelineLibraryPropertiesEXT,
                >(node);
                gpl.graphicsPipelineLibraryFastLinking = sys::VK_TRUE;
                gpl.graphicsPipelineLibraryIndependentInterpolationDecoration = sys::VK_TRUE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_PROPERTIES_KHR => {
                let pb = zero_out_struct::<sys::VkPhysicalDevicePipelineBinaryPropertiesKHR>(node);
                pb.pipelineBinaryInternalCache = sys::VK_TRUE;
                pb.pipelineBinaryInternalCacheControl = sys::VK_TRUE;
                pb.pipelineBinaryPrefersInternalCache = sys::VK_FALSE;
                pb.pipelineBinaryPrecompiledInternalCache = sys::VK_FALSE;
                pb.pipelineBinaryCompressedData = sys::VK_FALSE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_PROPERTIES_KHR => {
                let fp = zero_out_struct::<sys::VkPhysicalDeviceFaultPropertiesKHR>(node);
                fp.maxDeviceFaultCount = 0;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES => {
                let p = zero_out_struct::<sys::VkPhysicalDevicePushDescriptorProperties>(node);
                p.maxPushDescriptors = 32;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_PROPERTIES => {
                let raw = &*(node as *const sys::VkPhysicalDeviceHostImageCopyProperties);
                let src_cnt = raw.copySrcLayoutCount;
                let src_ptr = raw.pCopySrcLayouts;
                let dst_cnt = raw.copyDstLayoutCount;
                let dst_ptr = raw.pCopyDstLayouts;
                let hic = zero_out_struct::<sys::VkPhysicalDeviceHostImageCopyProperties>(node);
                hic.optimalTilingLayoutUUID = *b"VROOOM-OPT-00001";
                hic.identicalMemoryTypeRequirements = sys::VK_TRUE;
                hic.pCopySrcLayouts = src_ptr;
                hic.pCopyDstLayouts = dst_ptr;
                if src_ptr.is_null() {
                    hic.copySrcLayoutCount = HOST_IMAGE_COPY_LAYOUTS.len() as u32;
                } else {
                    let n = (src_cnt as usize).min(HOST_IMAGE_COPY_LAYOUTS.len());
                    for k in 0..n {
                        *src_ptr.add(k) = HOST_IMAGE_COPY_LAYOUTS[k];
                    }
                    hic.copySrcLayoutCount = n as u32;
                }
                if dst_ptr.is_null() {
                    hic.copyDstLayoutCount = HOST_IMAGE_COPY_LAYOUTS.len() as u32;
                } else {
                    let n = (dst_cnt as usize).min(HOST_IMAGE_COPY_LAYOUTS.len());
                    for k in 0..n {
                        *dst_ptr.add(k) = HOST_IMAGE_COPY_LAYOUTS[k];
                    }
                    hic.copyDstLayoutCount = n as u32;
                }
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_PROPERTIES_KHR => {
                let r = zero_out_struct::<sys::VkPhysicalDeviceRobustness2PropertiesKHR>(node);
                // Bounds checks are per element against the descriptor range, so no
                // range rounding is needed for either buffer class.
                r.robustStorageBufferAccessSizeAlignment = 1;
                r.robustUniformBufferAccessSizeAlignment = 1;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_PROPERTIES => {
                let pr = zero_out_struct::<sys::VkPhysicalDevicePipelineRobustnessProperties>(node);
                pr.defaultRobustnessStorageBuffers =
                    sys::VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2;
                pr.defaultRobustnessUniformBuffers =
                    sys::VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2;
                pr.defaultRobustnessVertexInputs =
                    sys::VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2;
                pr.defaultRobustnessImages =
                    sys::VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_PROPERTIES => {
                let lr = zero_out_struct::<sys::VkPhysicalDeviceLineRasterizationProperties>(node);
                lr.lineSubPixelPrecisionBits = 8;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES => {
                let vd =
                    zero_out_struct::<sys::VkPhysicalDeviceVertexAttributeDivisorProperties>(node);
                vd.maxVertexAttribDivisor = u32::MAX;
                vd.supportsNonZeroFirstInstance = sys::VK_TRUE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_EXT => {
                let vd = zero_out_struct::<sys::VkPhysicalDeviceVertexAttributeDivisorPropertiesEXT>(
                    node,
                );
                vd.maxVertexAttribDivisor = u32::MAX;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_PROPERTIES_EXT => {
                let pv = zero_out_struct::<sys::VkPhysicalDeviceProvokingVertexPropertiesEXT>(node);
                pv.provokingVertexModePerPipeline = sys::VK_TRUE;
                pv.transformFeedbackPreservesTriangleFanProvokingVertex = sys::VK_TRUE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_PROPERTIES_EXT => {
                let tf =
                    zero_out_struct::<sys::VkPhysicalDeviceTransformFeedbackPropertiesEXT>(node);
                tf.maxTransformFeedbackStreams = 4;
                tf.maxTransformFeedbackBuffers = 4;
                tf.maxTransformFeedbackBufferSize = 1u64 << 30;
                tf.maxTransformFeedbackStreamDataSize = 512;
                tf.maxTransformFeedbackBufferDataSize = 512;
                tf.maxTransformFeedbackBufferDataStride = 2048;
                tf.transformFeedbackQueries = sys::VK_TRUE;
                tf.transformFeedbackStreamsLinesTriangles = sys::VK_TRUE;
                tf.transformFeedbackRasterizationStreamSelect = sys::VK_TRUE;
                tf.transformFeedbackDraw = sys::VK_TRUE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES => {
                let p11 = zero_out_struct::<sys::VkPhysicalDeviceVulkan11Properties>(node);
                p11.deviceUUID = *b"VROOOM-DEV-00001";
                p11.driverUUID = *b"VROOOM-DRV-00001";
                p11.deviceLUIDValid = sys::VK_FALSE;
                p11.subgroupSize = 4;
                p11.subgroupSupportedStages = subgroup_stages;
                p11.subgroupSupportedOperations = subgroup_ops;
                p11.subgroupQuadOperationsInAllStages = sys::VK_TRUE;
                p11.pointClippingBehavior = sys::VK_POINT_CLIPPING_BEHAVIOR_ALL_CLIP_PLANES;
                p11.maxMultiviewViewCount = 6;
                p11.maxMultiviewInstanceIndex = (1u32 << 27) - 1;
                p11.protectedNoFault = sys::VK_FALSE;
                p11.maxPerSetDescriptors = MAX_PER_SET_DESCRIPTORS;
                p11.maxMemoryAllocationSize = host_max_allocation_size();
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES => {
                let p12 = zero_out_struct::<sys::VkPhysicalDeviceVulkan12Properties>(node);
                // Unregistered (0) until a dedicated VkDriverId is registered with Khronos.
                p12.driverID = 0;
                write_vk_string(&mut p12.driverName, "VROOOM");
                write_vk_string(&mut p12.driverInfo, &drv_info);
                // Per Vulkan §4.1, must report 0.0.0.0 until a Khronos conformance
                // submission is formally approved.
                p12.conformanceVersion = sys::VkConformanceVersion {
                    major: 0,
                    minor: 0,
                    subminor: 0,
                    patch: 0,
                };
                p12.denormBehaviorIndependence = sys::VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL;
                p12.roundingModeIndependence = sys::VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL;
                p12.shaderSignedZeroInfNanPreserveFloat16 = sys::VK_TRUE;
                p12.shaderSignedZeroInfNanPreserveFloat32 = sys::VK_TRUE;
                p12.shaderDenormPreserveFloat16 = sys::VK_TRUE;
                p12.shaderDenormPreserveFloat32 = sys::VK_TRUE;
                p12.shaderRoundingModeRTEFloat16 = sys::VK_TRUE;
                p12.shaderRoundingModeRTEFloat32 = sys::VK_TRUE;
                p12.maxUpdateAfterBindDescriptorsInAllPools = 500_000;
                p12.shaderUniformBufferArrayNonUniformIndexingNative = sys::VK_TRUE;
                p12.shaderSampledImageArrayNonUniformIndexingNative = sys::VK_TRUE;
                p12.shaderStorageBufferArrayNonUniformIndexingNative = sys::VK_TRUE;
                p12.shaderStorageImageArrayNonUniformIndexingNative = sys::VK_TRUE;
                p12.shaderInputAttachmentArrayNonUniformIndexingNative = sys::VK_TRUE;
                p12.robustBufferAccessUpdateAfterBind = sys::VK_TRUE;
                p12.quadDivergentImplicitLod = sys::VK_TRUE;
                p12.maxPerStageDescriptorUpdateAfterBindSamplers = 500_000;
                p12.maxPerStageDescriptorUpdateAfterBindUniformBuffers = 500_000;
                p12.maxPerStageDescriptorUpdateAfterBindStorageBuffers = 500_000;
                p12.maxPerStageDescriptorUpdateAfterBindSampledImages = 500_000;
                p12.maxPerStageDescriptorUpdateAfterBindStorageImages = 500_000;
                p12.maxPerStageDescriptorUpdateAfterBindInputAttachments = 8;
                p12.maxPerStageUpdateAfterBindResources = 500_000;
                p12.maxDescriptorSetUpdateAfterBindSamplers = 500_000;
                p12.maxDescriptorSetUpdateAfterBindUniformBuffers = 500_000;
                p12.maxDescriptorSetUpdateAfterBindUniformBuffersDynamic = 16;
                p12.maxDescriptorSetUpdateAfterBindStorageBuffers = 500_000;
                p12.maxDescriptorSetUpdateAfterBindStorageBuffersDynamic = 16;
                p12.maxDescriptorSetUpdateAfterBindSampledImages = 500_000;
                p12.maxDescriptorSetUpdateAfterBindStorageImages = 500_000;
                p12.maxDescriptorSetUpdateAfterBindInputAttachments = 8;
                p12.supportedDepthResolveModes = sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT
                    | sys::VK_RESOLVE_MODE_AVERAGE_BIT
                    | sys::VK_RESOLVE_MODE_MIN_BIT
                    | sys::VK_RESOLVE_MODE_MAX_BIT;
                p12.supportedStencilResolveModes = sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT
                    | sys::VK_RESOLVE_MODE_MIN_BIT
                    | sys::VK_RESOLVE_MODE_MAX_BIT;
                p12.independentResolveNone = sys::VK_TRUE;
                p12.independentResolve = sys::VK_TRUE;
                p12.maxTimelineSemaphoreValueDifference = u64::MAX;
                p12.framebufferIntegerColorSampleCounts =
                    sys::VK_SAMPLE_COUNT_1_BIT | sys::VK_SAMPLE_COUNT_4_BIT;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES => {
                let p13 = zero_out_struct::<sys::VkPhysicalDeviceVulkan13Properties>(node);
                p13.minSubgroupSize = 4;
                p13.maxSubgroupSize = 64;
                p13.maxComputeWorkgroupSubgroups = 256;
                p13.requiredSubgroupSizeStages = sys::VK_SHADER_STAGE_COMPUTE_BIT;
                p13.maxInlineUniformBlockSize = MAX_INLINE_UNIFORM_BLOCK_SIZE;
                p13.maxPerStageDescriptorInlineUniformBlocks = 4;
                p13.maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks = 4;
                p13.maxDescriptorSetInlineUniformBlocks = 4;
                p13.maxDescriptorSetUpdateAfterBindInlineUniformBlocks = 4;
                p13.maxInlineUniformTotalSize = MAX_INLINE_UBO_SLAB_BYTES as u32;
                p13.integerDotProduct8BitUnsignedAccelerated = sys::VK_TRUE;
                p13.integerDotProduct8BitSignedAccelerated = sys::VK_TRUE;
                p13.integerDotProduct8BitMixedSignednessAccelerated = sys::VK_TRUE;
                p13.integerDotProduct4x8BitPackedUnsignedAccelerated = sys::VK_TRUE;
                p13.integerDotProduct4x8BitPackedSignedAccelerated = sys::VK_TRUE;
                p13.integerDotProduct4x8BitPackedMixedSignednessAccelerated = sys::VK_TRUE;
                p13.integerDotProduct16BitUnsignedAccelerated = sys::VK_TRUE;
                p13.integerDotProduct16BitSignedAccelerated = sys::VK_TRUE;
                p13.integerDotProduct16BitMixedSignednessAccelerated = sys::VK_TRUE;
                p13.integerDotProduct32BitUnsignedAccelerated = sys::VK_TRUE;
                p13.integerDotProduct32BitSignedAccelerated = sys::VK_TRUE;
                p13.integerDotProduct32BitMixedSignednessAccelerated = sys::VK_TRUE;
                p13.integerDotProduct64BitUnsignedAccelerated = sys::VK_TRUE;
                p13.integerDotProduct64BitSignedAccelerated = sys::VK_TRUE;
                p13.integerDotProduct64BitMixedSignednessAccelerated = sys::VK_TRUE;
                p13.integerDotProductAccumulatingSaturating8BitUnsignedAccelerated = sys::VK_TRUE;
                p13.integerDotProductAccumulatingSaturating8BitSignedAccelerated = sys::VK_TRUE;
                p13.integerDotProductAccumulatingSaturating8BitMixedSignednessAccelerated =
                    sys::VK_TRUE;
                p13.integerDotProductAccumulatingSaturating4x8BitPackedUnsignedAccelerated =
                    sys::VK_TRUE;
                p13.integerDotProductAccumulatingSaturating4x8BitPackedSignedAccelerated =
                    sys::VK_TRUE;
                p13.integerDotProductAccumulatingSaturating4x8BitPackedMixedSignednessAccelerated =
                    sys::VK_TRUE;
                p13.integerDotProductAccumulatingSaturating16BitUnsignedAccelerated = sys::VK_TRUE;
                p13.integerDotProductAccumulatingSaturating16BitSignedAccelerated = sys::VK_TRUE;
                p13.integerDotProductAccumulatingSaturating16BitMixedSignednessAccelerated =
                    sys::VK_TRUE;
                p13.integerDotProductAccumulatingSaturating32BitUnsignedAccelerated = sys::VK_TRUE;
                p13.integerDotProductAccumulatingSaturating32BitSignedAccelerated = sys::VK_TRUE;
                p13.integerDotProductAccumulatingSaturating32BitMixedSignednessAccelerated =
                    sys::VK_TRUE;
                p13.integerDotProductAccumulatingSaturating64BitUnsignedAccelerated = sys::VK_TRUE;
                p13.integerDotProductAccumulatingSaturating64BitSignedAccelerated = sys::VK_TRUE;
                p13.integerDotProductAccumulatingSaturating64BitMixedSignednessAccelerated =
                    sys::VK_TRUE;
                p13.storageTexelBufferOffsetAlignmentBytes = 64;
                p13.storageTexelBufferOffsetSingleTexelAlignment = sys::VK_TRUE;
                p13.uniformTexelBufferOffsetAlignmentBytes = 64;
                p13.uniformTexelBufferOffsetSingleTexelAlignment = sys::VK_TRUE;
                p13.maxBufferSize = host_max_allocation_size();
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_PROPERTIES => {
                let raw = &*(node as *const sys::VkPhysicalDeviceVulkan14Properties);
                let src_cnt = raw.copySrcLayoutCount;
                let src_ptr = raw.pCopySrcLayouts;
                let dst_cnt = raw.copyDstLayoutCount;
                let dst_ptr = raw.pCopyDstLayouts;
                let p14 = zero_out_struct::<sys::VkPhysicalDeviceVulkan14Properties>(node);
                p14.lineSubPixelPrecisionBits = 8;
                p14.maxVertexAttribDivisor = u32::MAX;
                p14.supportsNonZeroFirstInstance = sys::VK_TRUE;
                p14.maxPushDescriptors = 32;
                p14.dynamicRenderingLocalReadDepthStencilAttachments = sys::VK_TRUE;
                p14.dynamicRenderingLocalReadMultisampledAttachments = sys::VK_TRUE;
                p14.earlyFragmentMultisampleCoverageAfterSampleCounting = sys::VK_TRUE;
                p14.earlyFragmentSampleMaskTestBeforeSampleCounting = sys::VK_FALSE;
                p14.depthStencilSwizzleOneSupport = sys::VK_TRUE;
                p14.polygonModePointSize = sys::VK_TRUE;
                p14.nonStrictSinglePixelWideLinesUseParallelogram = sys::VK_TRUE;
                p14.nonStrictWideLinesUseParallelogram = sys::VK_TRUE;
                p14.blockTexelViewCompatibleMultipleLayers = sys::VK_TRUE;
                p14.maxCombinedImageSamplerDescriptorCount = 1;
                p14.fragmentShadingRateClampCombinerInputs = sys::VK_FALSE;
                p14.defaultRobustnessStorageBuffers =
                    sys::VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2;
                p14.defaultRobustnessUniformBuffers =
                    sys::VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2;
                p14.defaultRobustnessVertexInputs =
                    sys::VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2;
                p14.defaultRobustnessImages =
                    sys::VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2;
                p14.optimalTilingLayoutUUID = *b"VROOOM-OPT-00001";
                p14.identicalMemoryTypeRequirements = sys::VK_TRUE;
                p14.pCopySrcLayouts = src_ptr;
                p14.pCopyDstLayouts = dst_ptr;
                if src_ptr.is_null() {
                    p14.copySrcLayoutCount = HOST_IMAGE_COPY_LAYOUTS.len() as u32;
                } else {
                    let n = (src_cnt as usize).min(HOST_IMAGE_COPY_LAYOUTS.len());
                    for k in 0..n {
                        *src_ptr.add(k) = HOST_IMAGE_COPY_LAYOUTS[k];
                    }
                    p14.copySrcLayoutCount = n as u32;
                }
                if dst_ptr.is_null() {
                    p14.copyDstLayoutCount = HOST_IMAGE_COPY_LAYOUTS.len() as u32;
                } else {
                    let n = (dst_cnt as usize).min(HOST_IMAGE_COPY_LAYOUTS.len());
                    for k in 0..n {
                        *dst_ptr.add(k) = HOST_IMAGE_COPY_LAYOUTS[k];
                    }
                    p14.copyDstLayoutCount = n as u32;
                }
            }
            android::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENTATION_PROPERTIES_ANDROID => {
                let pp =
                    zero_out_struct::<android::VkPhysicalDevicePresentationPropertiesANDROID>(node);
                pp.shared_image = sys::VK_TRUE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_FORMAT_RESOLVE_PROPERTIES_ANDROID => {
                let rp = zero_out_struct::<
                    android::VkPhysicalDeviceExternalFormatResolvePropertiesANDROID,
                >(node);
                rp.null_color_attachment_with_external_format_resolve = sys::VK_FALSE;
                rp.external_format_resolve_chroma_offset_x = sys::VK_CHROMA_LOCATION_MIDPOINT;
                rp.external_format_resolve_chroma_offset_y = sys::VK_CHROMA_LOCATION_MIDPOINT;
            }
            _ => {}
        });
    }

    pub(crate) unsafe fn get_physical_device_features(
        _physical_device: sys::VkPhysicalDevice,
        p_features: *mut sys::VkPhysicalDeviceFeatures,
    ) {
        if !p_features.is_null() {
            fill_physical_device_features(&mut *p_features);
        }
    }

    pub(crate) unsafe fn get_physical_device_features2(
        _physical_device: sys::VkPhysicalDevice,
        p_features: *mut sys::VkPhysicalDeviceFeatures2,
    ) {
        if p_features.is_null() {
            return;
        }
        let out = &mut *p_features;
        fill_physical_device_features(&mut out.features);
        walk_pnext_mut(out.pNext, |node| {
            let _ = fill_feature_struct_node(node);
        });
    }

    pub(crate) unsafe fn get_physical_device_queue_family_properties(
        _physical_device: sys::VkPhysicalDevice,
        p_queue_family_property_count: *mut u32,
        p_queue_family_properties: *mut sys::VkQueueFamilyProperties,
    ) {
        if p_queue_family_property_count.is_null() {
            return;
        }
        if p_queue_family_properties.is_null() {
            *p_queue_family_property_count = 1;
            return;
        }
        if *p_queue_family_property_count >= 1 {
            fill_queue_family_properties(&mut *p_queue_family_properties);
            *p_queue_family_property_count = 1;
        }
    }

    pub(crate) unsafe fn get_physical_device_queue_family_properties2(
        _physical_device: sys::VkPhysicalDevice,
        p_queue_family_property_count: *mut u32,
        p_queue_family_properties: *mut sys::VkQueueFamilyProperties2,
    ) {
        if p_queue_family_property_count.is_null() {
            return;
        }
        if p_queue_family_properties.is_null() {
            *p_queue_family_property_count = 1;
            return;
        }
        if *p_queue_family_property_count >= 1 {
            fill_queue_family_properties(&mut (*p_queue_family_properties).queueFamilyProperties);
            walk_pnext_mut((*p_queue_family_properties).pNext, |node| {
                if (*node).sType == sys::VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES {
                    let gp = zero_out_struct::<sys::VkQueueFamilyGlobalPriorityProperties>(node);
                    gp.priorityCount = 4;
                    gp.priorities[0] = sys::VK_QUEUE_GLOBAL_PRIORITY_LOW;
                    gp.priorities[1] = sys::VK_QUEUE_GLOBAL_PRIORITY_MEDIUM;
                    gp.priorities[2] = sys::VK_QUEUE_GLOBAL_PRIORITY_HIGH;
                    gp.priorities[3] = sys::VK_QUEUE_GLOBAL_PRIORITY_REALTIME;
                } else if (*node).sType
                    == sys::VK_STRUCTURE_TYPE_QUEUE_FAMILY_OPTIMAL_IMAGE_TRANSFER_GRANULARITY_PROPERTIES_KHR
                {
                    let og = zero_out_struct::<
                        sys::VkQueueFamilyOptimalImageTransferGranularityPropertiesKHR,
                    >(node);
                    og.optimalImageTransferGranularity = sys::VkExtent3D {
                        width: 1,
                        height: 1,
                        depth: 1,
                    };
                }
            });
            *p_queue_family_property_count = 1;
        }
    }

    pub(crate) unsafe fn get_physical_device_memory_properties(
        _physical_device: sys::VkPhysicalDevice,
        p_memory_properties: *mut sys::VkPhysicalDeviceMemoryProperties,
    ) {
        if !p_memory_properties.is_null() {
            fill_memory_properties(&mut *p_memory_properties);
        }
    }

    pub(crate) unsafe fn get_physical_device_memory_properties2(
        _physical_device: sys::VkPhysicalDevice,
        p_memory_properties: *mut sys::VkPhysicalDeviceMemoryProperties2,
    ) {
        if p_memory_properties.is_null() {
            return;
        }
        fill_memory_properties(&mut (*p_memory_properties).memoryProperties);
        let heap_size = (*p_memory_properties).memoryProperties.memoryHeaps[0].size;
        walk_pnext_mut((*p_memory_properties).pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT
            {
                let mb = zero_out_struct::<sys::VkPhysicalDeviceMemoryBudgetPropertiesEXT>(node);
                let usage = crate::device::total_allocated_memory_bytes().min(heap_size);
                let avail = host_available_memory_bytes(heap_size);
                let budget = usage.saturating_add(avail).min(heap_size).max(usage);
                mb.heapBudget[0] = budget;
                mb.heapUsage[0] = usage;
            }
        });
    }

    pub(crate) unsafe fn get_physical_device_format_properties(
        _physical_device: sys::VkPhysicalDevice,
        format: sys::VkFormat,
        p_format_properties: *mut sys::VkFormatProperties,
    ) {
        if p_format_properties.is_null() {
            return;
        }
        *p_format_properties = compute_format_properties(format);
    }

    pub(crate) unsafe fn get_physical_device_format_properties2(
        _physical_device: sys::VkPhysicalDevice,
        format: sys::VkFormat,
        p_format_properties: *mut sys::VkFormatProperties2,
    ) {
        if p_format_properties.is_null() {
            return;
        }
        let props = compute_format_properties(format);
        (*p_format_properties).formatProperties = props;
        let is_depth_fmt = format_info(format).map(|fi| fi.is_depth).unwrap_or(false);
        let is_ycbcr_fmt = ycbcr::is_supported_ycbcr_format(format as u32);
        let extra_img_2 = |f: u32| -> u64 {
            let mut bits = if f != 0 && !is_ycbcr_fmt {
                sys::VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT
            } else {
                0
            };
            if (f & sys::VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0 {
                bits |= sys::VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT
                    | sys::VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
            }
            if is_depth_fmt && (f & sys::VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0 {
                bits |= sys::VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT;
            }
            bits
        };
        let extra_buf_2 = |f: u32| -> u64 {
            if (f & sys::VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT) != 0 {
                sys::VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT
                    | sys::VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT
            } else {
                0
            }
        };
        let lin64 = (props.linearTilingFeatures as u64) | extra_img_2(props.linearTilingFeatures);
        let opt64 = (props.optimalTilingFeatures as u64) | extra_img_2(props.optimalTilingFeatures);
        let buf64 = (props.bufferFeatures as u64) | extra_buf_2(props.bufferFeatures);
        walk_pnext_mut((*p_format_properties).pNext, |node| match (*node).sType {
            sys::VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3 => {
                let fp3 = &mut *(node as *mut sys::VkFormatProperties3);
                fp3.linearTilingFeatures = lin64;
                fp3.optimalTilingFeatures = opt64;
                fp3.bufferFeatures = buf64;
            }
            sys::VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_4_KHR => {
                let fp4 = &mut *(node as *mut sys::VkFormatProperties4KHR);
                fp4.linearTilingFeatures = lin64;
                fp4.optimalTilingFeatures = opt64;
                fp4.bufferFeatures = buf64;
            }
            sys::VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT => {
                let list = &mut *(node as *mut sys::VkDrmFormatModifierPropertiesListEXT);
                if props.linearTilingFeatures == 0 {
                    list.drmFormatModifierCount = 0;
                } else if list.pDrmFormatModifierProperties.is_null() {
                    list.drmFormatModifierCount = 1;
                } else if list.drmFormatModifierCount >= 1 {
                    *list.pDrmFormatModifierProperties = sys::VkDrmFormatModifierPropertiesEXT {
                        drmFormatModifier: 0, // DRM_FORMAT_MOD_LINEAR
                        drmFormatModifierPlaneCount: u32::from(ycbcr::ycbcr_plane_count(
                            format as u32,
                        )),
                        drmFormatModifierTilingFeatures: props.linearTilingFeatures,
                    };
                    list.drmFormatModifierCount = 1;
                }
            }
            sys::VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_2_EXT => {
                let list = &mut *(node as *mut sys::VkDrmFormatModifierPropertiesList2EXT);
                if props.linearTilingFeatures == 0 {
                    list.drmFormatModifierCount = 0;
                } else if list.pDrmFormatModifierProperties.is_null() {
                    list.drmFormatModifierCount = 1;
                } else if list.drmFormatModifierCount >= 1 {
                    *list.pDrmFormatModifierProperties = sys::VkDrmFormatModifierProperties2EXT {
                        drmFormatModifier: 0, // DRM_FORMAT_MOD_LINEAR
                        drmFormatModifierPlaneCount: u32::from(ycbcr::ycbcr_plane_count(
                            format as u32,
                        )),
                        drmFormatModifierTilingFeatures: lin64,
                    };
                    list.drmFormatModifierCount = 1;
                }
            }
            _ => {}
        });
    }

    pub(crate) unsafe fn get_physical_device_image_format_properties(
        _physical_device: sys::VkPhysicalDevice,
        format: sys::VkFormat,
        type_: sys::VkImageType,
        tiling: sys::VkImageTiling,
        usage: sys::VkImageUsageFlags,
        flags: sys::VkImageCreateFlags,
        p_image_format_properties: *mut sys::VkImageFormatProperties,
    ) -> sys::VkResult {
        if p_image_format_properties.is_null() {
            return sys::VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        let fp = compute_format_properties(format);
        let feat = match tiling {
            sys::VK_IMAGE_TILING_LINEAR | sys::VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT => {
                fp.linearTilingFeatures
            }
            sys::VK_IMAGE_TILING_OPTIMAL => fp.optimalTilingFeatures,
            _ => 0,
        };
        if feat == 0 {
            *p_image_format_properties = sys::VkImageFormatProperties::default();
            return sys::VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        let fmt_u32 = format as u32;
        let is_compressed = etc2::is_etc2_eac_format(fmt_u32)
            || astc::is_astc_ldr_format(fmt_u32)
            || bc::is_bc_format(fmt_u32);
        let is_ycbcr = ycbcr::is_supported_ycbcr_format(fmt_u32);
        let is_multiplane = is_ycbcr && ycbcr::ycbcr_plane_count(fmt_u32) > 1;
        let extended_usage = (flags & sys::VK_IMAGE_CREATE_EXTENDED_USAGE_BIT) != 0;

        // Disjoint bit is only valid on multi-plane formats.
        if (flags & sys::VK_IMAGE_CREATE_DISJOINT_BIT) != 0 && !is_multiplane {
            *p_image_format_properties = sys::VkImageFormatProperties::default();
            return sys::VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        // YCbCr formats only support 2D non-cube images (and multi-plane is 2D only),
        // and never advertise VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT (applies even
        // when VK_IMAGE_CREATE_EXTENDED_USAGE_BIT is set per VUID 09048).
        if is_ycbcr
            && (type_ != sys::VK_IMAGE_TYPE_2D
                || (flags & sys::VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) != 0
                || (usage & sys::VK_IMAGE_USAGE_HOST_TRANSFER_BIT) != 0)
        {
            *p_image_format_properties = sys::VkImageFormatProperties::default();
            return sys::VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        // Check required usage bits against format feature flags (unless EXTENDED_USAGE is set).
        if !extended_usage {
            let mut req = 0u32;
            if (usage & sys::VK_IMAGE_USAGE_SAMPLED_BIT) != 0 {
                req |= sys::VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
            }
            if (usage & sys::VK_IMAGE_USAGE_STORAGE_BIT) != 0 {
                req |= sys::VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
            }
            if (usage & sys::VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0 {
                req |= sys::VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
            }
            if (usage & sys::VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0 {
                req |= sys::VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT;
            }
            if (usage & sys::VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0 {
                req |= sys::VK_FORMAT_FEATURE_TRANSFER_SRC_BIT;
            }
            if (usage & sys::VK_IMAGE_USAGE_TRANSFER_DST_BIT) != 0 {
                req |= sys::VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
            }
            if (usage & sys::VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT) != 0
                && (feat
                    & (sys::VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT
                        | sys::VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT))
                    == 0
            {
                *p_image_format_properties = sys::VkImageFormatProperties::default();
                return sys::VK_ERROR_FORMAT_NOT_SUPPORTED;
            }
            if (feat & req) != req {
                *p_image_format_properties = sys::VkImageFormatProperties::default();
                return sys::VK_ERROR_FORMAT_NOT_SUPPORTED;
            }
        }
        // Sparse images are not supported
        if (flags
            & (sys::VK_IMAGE_CREATE_SPARSE_BINDING_BIT
                | sys::VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT
                | sys::VK_IMAGE_CREATE_SPARSE_ALIASED_BIT))
            != 0
        {
            *p_image_format_properties = sys::VkImageFormatProperties::default();
            return sys::VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        // Cube compatible requires 2D
        if (flags & sys::VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) != 0 && type_ != sys::VK_IMAGE_TYPE_2D
        {
            *p_image_format_properties = sys::VkImageFormatProperties::default();
            return sys::VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        let (max_extent, max_mips, max_layers) = match type_ {
            sys::VK_IMAGE_TYPE_1D => (
                sys::VkExtent3D {
                    width: 16384,
                    height: 1,
                    depth: 1,
                },
                15,
                2048,
            ),
            sys::VK_IMAGE_TYPE_2D => (
                sys::VkExtent3D {
                    width: 16384,
                    height: 16384,
                    depth: 1,
                },
                if is_multiplane { 1 } else { 15 },
                2048,
            ),
            sys::VK_IMAGE_TYPE_3D => (
                sys::VkExtent3D {
                    width: 2048,
                    height: 2048,
                    depth: 2048,
                },
                12,
                1,
            ),
            _ => {
                *p_image_format_properties = sys::VkImageFormatProperties::default();
                return sys::VK_ERROR_FORMAT_NOT_SUPPORTED;
            }
        };
        let supports_4x = type_ == sys::VK_IMAGE_TYPE_2D
            && !is_compressed
            && !is_ycbcr
            && format != sys::VK_FORMAT_E5B9G9R9_UFLOAT_PACK32
            && format != sys::VK_FORMAT_R10X6_UNORM_PACK16
            && format != sys::VK_FORMAT_R10X6G10X6_UNORM_2PACK16
            && tiling != sys::VK_IMAGE_TILING_LINEAR
            && tiling != sys::VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT
            && (flags & sys::VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) == 0;
        *p_image_format_properties = sys::VkImageFormatProperties {
            maxExtent: max_extent,
            // The only DRM modifier is LINEAR. Its explicit plane layout accepts one mip.
            maxMipLevels: if tiling == sys::VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT {
                1
            } else {
                max_mips
            },
            maxArrayLayers: max_layers,
            sampleCounts: if supports_4x {
                sys::VK_SAMPLE_COUNT_1_BIT | sys::VK_SAMPLE_COUNT_4_BIT
            } else {
                sys::VK_SAMPLE_COUNT_1_BIT
            },
            maxResourceSize: host_max_allocation_size(),
        };
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn get_physical_device_multisample_properties_ext(
        _physical_device: sys::VkPhysicalDevice,
        samples: sys::VkSampleCountFlagBits,
        p_multisample_properties: *mut sys::VkMultisamplePropertiesEXT,
    ) {
        if p_multisample_properties.is_null() {
            return;
        }
        let supported = (samples & (sys::VK_SAMPLE_COUNT_1_BIT | sys::VK_SAMPLE_COUNT_4_BIT)) != 0;
        (*p_multisample_properties).maxSampleLocationGridSize = if supported {
            sys::VkExtent2D {
                width: 1,
                height: 1,
            }
        } else {
            sys::VkExtent2D {
                width: 0,
                height: 0,
            }
        };
    }

    pub(crate) unsafe fn get_physical_device_image_format_properties2(
        physical_device: sys::VkPhysicalDevice,
        p_image_format_info: *const sys::VkPhysicalDeviceImageFormatInfo2,
        p_image_format_properties: *mut sys::VkImageFormatProperties2,
    ) -> sys::VkResult {
        if p_image_format_info.is_null() || p_image_format_properties.is_null() {
            return sys::VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        let info = &*p_image_format_info;
        let mut eff_usage = info.usage as u64;
        let mut eff_flags = info.flags as u64;
        let mut stencil_usage = 0u64;
        let mut has_stencil_usage2 = false;
        let mut bad_drm_modifier = false;
        walk_pnext(info.pNext, |node| match (*node).sType {
            sys::VK_STRUCTURE_TYPE_IMAGE_USAGE_FLAGS_2_CREATE_INFO_KHR => {
                let u2 = &*(node as *const sys::VkImageUsageFlags2CreateInfoKHR);
                eff_usage = u2.usage;
            }
            sys::VK_STRUCTURE_TYPE_IMAGE_CREATE_FLAGS_2_CREATE_INFO_KHR => {
                let f2 = &*(node as *const sys::VkImageCreateFlags2CreateInfoKHR);
                eff_flags = f2.flags;
            }
            sys::VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_2_CREATE_INFO_KHR => {
                let su2 = &*(node as *const sys::VkImageStencilUsage2CreateInfoKHR);
                stencil_usage = su2.stencilUsage;
                has_stencil_usage2 = true;
            }
            sys::VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO => {
                if !has_stencil_usage2 {
                    let su = &*(node as *const sys::VkImageStencilUsageCreateInfo);
                    stencil_usage = su.stencilUsage as u64;
                }
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT => {
                let mi = &*(node as *const sys::VkPhysicalDeviceImageDrmFormatModifierInfoEXT);
                // VROOOM only supports DRM_FORMAT_MOD_LINEAR (0); reject tiled/GPU modifiers.
                if info.tiling == sys::VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT
                    && mi.drmFormatModifier != 0
                {
                    bad_drm_modifier = true;
                }
            }
            _ => {}
        });
        if bad_drm_modifier {
            (*p_image_format_properties).imageFormatProperties =
                sys::VkImageFormatProperties::default();
            return sys::VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        eff_usage |= stencil_usage;
        if (eff_usage >> 32) != 0 || (eff_flags >> 32) != 0 {
            (*p_image_format_properties).imageFormatProperties =
                sys::VkImageFormatProperties::default();
            return sys::VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        let res = Self::get_physical_device_image_format_properties(
            physical_device,
            info.format,
            info.type_,
            info.tiling,
            eff_usage as u32,
            eff_flags as u32,
            &mut (*p_image_format_properties).imageFormatProperties,
        );
        if res != sys::VK_SUCCESS {
            return res;
        }
        let mut req_handle_type: sys::VkExternalMemoryHandleTypeFlagBits = 0;
        walk_pnext(info.pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO {
                let ext = &*(node as *const sys::VkPhysicalDeviceExternalImageFormatInfo);
                req_handle_type = ext.handleType;
            }
        });
        #[cfg(target_os = "android")]
        let supported_types = sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
            | sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT
            | sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;
        #[cfg(not(target_os = "android"))]
        let supported_types = sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
            | sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        if req_handle_type != 0
            && (!req_handle_type.is_power_of_two() || (req_handle_type & supported_types) == 0)
        {
            (*p_image_format_properties).imageFormatProperties =
                sys::VkImageFormatProperties::default();
            return sys::VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        walk_pnext_mut((*p_image_format_properties).pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES {
                let out = &mut *(node as *mut sys::VkExternalImageFormatProperties);
                if req_handle_type != 0 {
                    let is_ahb = req_handle_type
                        == sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;
                    let is_dmabuf =
                        req_handle_type == sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
                    let udmabuf_ok = DeviceMemoryState::udmabuf_available();
                    let can_export = !is_dmabuf || udmabuf_ok;
                    let fd_exportable = sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
                        | if udmabuf_ok {
                            sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT
                        } else {
                            0
                        };
                    let feats = sys::VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT
                        | if can_export {
                            sys::VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT
                        } else {
                            0
                        }
                        | if is_ahb {
                            sys::VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT
                        } else {
                            0
                        };
                    out.externalMemoryProperties = sys::VkExternalMemoryProperties {
                        externalMemoryFeatures: feats,
                        exportFromImportedHandleTypes: if is_ahb {
                            req_handle_type
                        } else if can_export {
                            fd_exportable
                        } else {
                            0
                        },
                        compatibleHandleTypes: if is_ahb {
                            req_handle_type
                        } else if can_export {
                            fd_exportable
                        } else {
                            req_handle_type
                        },
                    };
                }
            } else if (*node).sType == sys::VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_USAGE_ANDROID
            {
                let out = &mut *(node as *mut android::VkAndroidHardwareBufferUsageANDROID);
                out.android_hardware_buffer_usage =
                    android::ahb_usage_from_vk_image_usage(eff_flags as u32, eff_usage as u32);
            } else if (*node).sType
                == sys::VK_STRUCTURE_TYPE_HOST_IMAGE_COPY_DEVICE_PERFORMANCE_QUERY
            {
                let out = &mut *(node as *mut sys::VkHostImageCopyDevicePerformanceQuery);
                out.optimalDeviceAccess = sys::VK_TRUE;
                out.identicalMemoryLayout = sys::VK_TRUE;
            } else if (*node).sType == sys::VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_PROPERTIES_EXT {
                let ic = &mut *(node as *mut sys::VkImageCompressionPropertiesEXT);
                ic.imageCompressionFlags = sys::VK_IMAGE_COMPRESSION_DISABLED_EXT;
                ic.imageCompressionFixedRateFlags = sys::VK_IMAGE_COMPRESSION_FIXED_RATE_NONE_EXT;
            } else if (*node).sType
                == sys::VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_IMAGE_FORMAT_PROPERTIES
            {
                let yp = &mut *(node as *mut sys::VkSamplerYcbcrConversionImageFormatProperties);
                yp.combinedImageSamplerDescriptorCount = 1;
            }
        });
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn get_physical_device_external_buffer_properties(
        _physical_device: sys::VkPhysicalDevice,
        p_external_buffer_info: *const sys::VkPhysicalDeviceExternalBufferInfo,
        p_external_buffer_properties: *mut sys::VkExternalBufferProperties,
    ) {
        if p_external_buffer_info.is_null() || p_external_buffer_properties.is_null() {
            return;
        }
        let ht = (*p_external_buffer_info).handleType;
        #[cfg(target_os = "android")]
        let supported = sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
            | sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT
            | sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;
        #[cfg(not(target_os = "android"))]
        let supported = sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
            | sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        let out = &mut (*p_external_buffer_properties).externalMemoryProperties;
        if ht.is_power_of_two() && (ht & supported) != 0 {
            let is_ahb =
                ht == sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;
            let is_dmabuf = ht == sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
            let udmabuf_ok = DeviceMemoryState::udmabuf_available();
            let can_export = !is_dmabuf || udmabuf_ok;
            let fd_exportable = sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
                | if udmabuf_ok {
                    sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT
                } else {
                    0
                };
            *out = sys::VkExternalMemoryProperties {
                externalMemoryFeatures: sys::VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT
                    | if can_export {
                        sys::VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT
                    } else {
                        0
                    },
                exportFromImportedHandleTypes: if is_ahb {
                    ht
                } else if can_export {
                    fd_exportable
                } else {
                    0
                },
                compatibleHandleTypes: if is_ahb {
                    ht
                } else if can_export {
                    fd_exportable
                } else {
                    ht
                },
            };
        } else {
            *out = sys::VkExternalMemoryProperties::default();
        }
    }

    pub(crate) unsafe fn get_physical_device_external_semaphore_properties(
        _physical_device: sys::VkPhysicalDevice,
        p_external_semaphore_info: *const sys::VkPhysicalDeviceExternalSemaphoreInfo,
        p_external_semaphore_properties: *mut sys::VkExternalSemaphoreProperties,
    ) {
        if p_external_semaphore_info.is_null() || p_external_semaphore_properties.is_null() {
            return;
        }
        let ht = (*p_external_semaphore_info).handleType;
        let mut is_timeline = false;
        walk_pnext((*p_external_semaphore_info).pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO {
                let st = &*(node as *const sys::VkSemaphoreTypeCreateInfo);
                if st.semaphoreType == sys::VK_SEMAPHORE_TYPE_TIMELINE {
                    is_timeline = true;
                }
            }
        });
        let supported = if is_timeline {
            sys::VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT
        } else {
            sys::VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT
                | sys::VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT
        };
        let out = &mut *p_external_semaphore_properties;
        if (ht & supported) != 0 {
            out.exportFromImportedHandleTypes = ht;
            out.compatibleHandleTypes = ht;
            out.externalSemaphoreFeatures = sys::VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT
                | sys::VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT;
        } else {
            out.exportFromImportedHandleTypes = 0;
            out.compatibleHandleTypes = 0;
            out.externalSemaphoreFeatures = 0;
        }
    }

    pub(crate) unsafe fn get_physical_device_external_fence_properties(
        _physical_device: sys::VkPhysicalDevice,
        p_external_fence_info: *const sys::VkPhysicalDeviceExternalFenceInfo,
        p_external_fence_properties: *mut sys::VkExternalFenceProperties,
    ) {
        if p_external_fence_properties.is_null() {
            return;
        }
        let out = &mut *p_external_fence_properties;
        let ht = if p_external_fence_info.is_null() {
            0
        } else {
            (*p_external_fence_info).handleType
        };
        // On desktop Linux, a pure-CPU Vulkan ICD has no kernel DRM/sw_sync producer for real
        // `sync_file` FDs. Advertising SYNC_FD on external fences on desktop Linux causes ANGLE to
        // enable EGL_ANDROID_native_fence_sync (which ANGLE explicitly disables for Lavapipe via
        // `!isLavapipe`), which in turn causes Chrome X11's OzoneImageBackingFactory to allocate
        // non-linear hardware-GPU GBM VRAM buffers via DRI3 and pass unmappable DMA-BUFs to VROOOM.
        // On Android, keep SYNC_FD enabled for VP_ANDROID_baseline_2022 / Android 18 compliance.
        #[cfg(target_os = "android")]
        let supported = ht == sys::VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT
            || ht == sys::VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT;
        #[cfg(not(target_os = "android"))]
        let supported = ht == sys::VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT;
        if supported {
            out.exportFromImportedHandleTypes = ht;
            out.compatibleHandleTypes = ht;
            out.externalFenceFeatures = sys::VK_EXTERNAL_FENCE_FEATURE_EXPORTABLE_BIT
                | sys::VK_EXTERNAL_FENCE_FEATURE_IMPORTABLE_BIT;
        } else {
            out.exportFromImportedHandleTypes = 0;
            out.compatibleHandleTypes = 0;
            out.externalFenceFeatures = 0;
        }
    }

    pub(crate) unsafe fn get_physical_device_sparse_image_format_properties(
        _physical_device: sys::VkPhysicalDevice,
        _format: sys::VkFormat,
        _type: sys::VkImageType,
        _samples: sys::VkSampleCountFlagBits,
        _usage: sys::VkImageUsageFlags,
        _tiling: sys::VkImageTiling,
        p_property_count: *mut u32,
        _p_properties: *mut sys::VkSparseImageFormatProperties,
    ) {
        if !p_property_count.is_null() {
            *p_property_count = 0;
        }
    }

    pub(crate) unsafe fn get_physical_device_sparse_image_format_properties2(
        _physical_device: sys::VkPhysicalDevice,
        _p_format_info: *const sys::VkPhysicalDeviceSparseImageFormatInfo2,
        p_property_count: *mut u32,
        _p_properties: *mut sys::VkSparseImageFormatProperties2,
    ) {
        if !p_property_count.is_null() {
            *p_property_count = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn physical_device_type_override_parsing() {
        assert_eq!(
            parse_physical_device_type("cpu"),
            sys::VK_PHYSICAL_DEVICE_TYPE_CPU
        );
        assert_eq!(
            parse_physical_device_type(""),
            sys::VK_PHYSICAL_DEVICE_TYPE_CPU
        );
        assert_eq!(
            parse_physical_device_type("unknown_value"),
            sys::VK_PHYSICAL_DEVICE_TYPE_CPU
        );
        for s in ["integrated", "INTEGRATED_GPU", " igpu ", "GPU"] {
            assert_eq!(
                parse_physical_device_type(s),
                sys::VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,
                "failed for {s:?}"
            );
        }
        for s in ["discrete", "discrete_gpu", "DGPU"] {
            assert_eq!(
                parse_physical_device_type(s),
                sys::VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
                "failed for {s:?}"
            );
        }
        for s in ["virtual", "virtual_gpu", "vgpu"] {
            assert_eq!(
                parse_physical_device_type(s),
                sys::VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU,
                "failed for {s:?}"
            );
        }
        assert_eq!(
            parse_physical_device_type("other"),
            sys::VK_PHYSICAL_DEVICE_TYPE_OTHER
        );
    }
}
