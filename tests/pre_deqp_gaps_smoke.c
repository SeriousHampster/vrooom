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

// Comprehensive end-to-end Vulkan 1.3 test for ALL pre-dEQP gaps implemented in VROOOM:
//  1. PhysicalDevice queries (ImageFormatProperties[2], FormatProperties2+3,
//     Vulkan11/12/13 Properties & Features, honest limits, unsupported stage rejection)
//  2. Expanded vertex formats (SNORM8, UNORM16, A2B10G10R10, USCALED8, SINT16, UINT32
//     with [0,0,0,1] int defaults) + gl_BaseVertex / gl_BaseInstance / gl_DrawID
//  3. POINT_LIST (gl_PointSize + gl_PointCoord), LINE_LIST / LINE_STRIP + dynamic
//     vkCmdSetLineWidth, VK_POLYGON_MODE_LINE / POINT, primitiveRestartEnable (0xFFFF)
//     + dynamic vkCmdSetPrimitiveTopology / vkCmdSetPrimitiveRestartEnable
//  4. Rasterizer state: depthClampEnable, depthBias + dynamic vkCmdSetDepthBias,
//     dynamic rasterizerDiscardEnable (VS SSBO side effects survive, RT untouched),
//     gl_ClipDistance, gl_CullDistance, gl_FrontFacing, gl_PrimitiveID,
//     gl_HelperInvocation + demote, and dynamic depth/stencil states
//  5. Multi-subpass VkRenderPass & VkRenderPass2 + subpassLoad input attachment
//  6. Storage image atomics (imageAtomicAdd / CompSwap), 64-bit SSBO & LDS atomics,
//     and static + dynamically-uniform descriptor arrays (SSBOs + sampler2D)
//  7. Secondary command buffers (vkCmdExecuteCommands), Query Pools (OCCLUSION exact
//     pixel counts, TIMESTAMP / WriteTimestamp2, vkCmdCopyQueryPoolResults, host
//     vkResetQueryPool), and Events (device Set/Wait/Reset + host SetEvent wake)
//  8. dEQP conformance regressions (D24S8 stencil-aspect copy/increment, divergent VS
//     output masking & UNORM/SNORM16 blend clamp, vkCmdDispatchBase & SPIR-V/subgroup ops)
//  9. Chrome/interop APIs (external memory & semaphore OPAQUE_FD, PipelineCache,
//     RenderAreaGranularity, YcbcrConversion, VK_EXT_provoking_vertex)
// 10. inheritedQueries: occlusion / pipeline statistics across secondary CBs
//
// Linked against the real Khronos Vulkan Loader (libvulkan.so.1).
#define _DEFAULT_SOURCE
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#define VK_CHECK(call)                                                         \
    do {                                                                       \
        VkResult _res = (call);                                                \
        if (_res != VK_SUCCESS) {                                              \
            fprintf(stderr, "FAIL: %s returned %d at line %d\n", #call, _res,  \
                    __LINE__);                                                 \
            return 1;                                                          \
        }                                                                      \
    } while (0)

#define CHECK_EQ(actual, expected, label)                                      \
    do {                                                                       \
        uint64_t _a = (uint64_t)(actual), _e = (uint64_t)(expected);           \
        if (_a != _e) {                                                        \
            fprintf(stderr,                                                    \
                    "FAIL [%s] line %d: got %llu (0x%llX), expected %llu "     \
                    "(0x%llX)\n",                                              \
                    (label), __LINE__, (unsigned long long)_a,                 \
                    (unsigned long long)_a, (unsigned long long)_e,            \
                    (unsigned long long)_e);                                   \
            return 1;                                                          \
        }                                                                      \
    } while (0)

#define CHECK_TRUE(cond, label)                                                \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s] line %d: condition false\n", (label),   \
                    __LINE__);                                                 \
            return 1;                                                          \
        }                                                                      \
    } while (0)

#define CHECK_NEAR_F(actual, expected, eps, label)                             \
    do {                                                                       \
        float _a = (actual), _e = (expected);                                  \
        if (fabsf(_a - _e) > (eps)) {                                          \
            fprintf(stderr,                                                    \
                    "FAIL [%s] line %d: got %f, expected %f (eps %f)\n",       \
                    (label), __LINE__, _a, _e, (eps));                         \
            return 1;                                                          \
        }                                                                      \
    } while (0)

#define CHECK_NEAR_U8(actual, expected, tol, label)                            \
    do {                                                                       \
        int _a = (int)(actual), _e = (int)(expected);                          \
        if (abs(_a - _e) > (int)(tol)) {                                       \
            fprintf(stderr, "FAIL [%s] line %d: got %d, expected %d (tol %d)\n",\
                    (label), __LINE__, _a, _e, (int)(tol));                    \
            return 1;                                                          \
        }                                                                      \
    } while (0)

typedef struct {
    VkDevice dev;
    VkPhysicalDevice phys;
    VkQueue queue;
    VkCommandPool pool;
    const char* spv_dir;
} Ctx;

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    void* mapped;
    VkDeviceSize size;
} HostBuf;

typedef struct {
    VkImage img;
    VkDeviceMemory mem;
    VkImageView view;
    uint32_t w, h;
    VkFormat fmt;
} ImgObj;

static VkShaderModule load_shader(const Ctx* c, const char* name) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s.spv", c->spv_dir, name);
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Failed to open SPIR-V: %s\n", path);
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    assert(sz > 0 && (sz % 4) == 0);
    uint32_t* buf = (uint32_t*)malloc((size_t)sz);
    assert(fread(buf, 1, (size_t)sz, f) == (size_t)sz);
    fclose(f);
    VkShaderModuleCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = (size_t)sz,
        .pCode = buf,
    };
    VkShaderModule sm = VK_NULL_HANDLE;
    assert(vkCreateShaderModule(c->dev, &ci, NULL, &sm) == VK_SUCCESS);
    free(buf);
    return sm;
}

static HostBuf create_buf(const Ctx* c, VkDeviceSize size, VkBufferUsageFlags usage) {
    HostBuf hb = {0};
    hb.size = size;
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    assert(vkCreateBuffer(c->dev, &bci, NULL, &hb.buf) == VK_SUCCESS);
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->dev, hb.buf, &req);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = 0,
    };
    assert(vkAllocateMemory(c->dev, &mai, NULL, &hb.mem) == VK_SUCCESS);
    assert(vkBindBufferMemory(c->dev, hb.buf, hb.mem, 0) == VK_SUCCESS);
    assert(vkMapMemory(c->dev, hb.mem, 0, size, 0, &hb.mapped) == VK_SUCCESS);
    memset(hb.mapped, 0, (size_t)size);
    return hb;
}

static void destroy_buf(const Ctx* c, HostBuf* hb) {
    vkUnmapMemory(c->dev, hb->mem);
    vkDestroyBuffer(c->dev, hb->buf, NULL);
    vkFreeMemory(c->dev, hb->mem, NULL);
}

static ImgObj create_img(const Ctx* c, uint32_t w, uint32_t h, VkFormat fmt,
                         VkImageUsageFlags usage, VkImageAspectFlags aspect) {
    ImgObj o = {.w = w, .h = h, .fmt = fmt};
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = fmt,
        .extent = {w, h, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    assert(vkCreateImage(c->dev, &ici, NULL, &o.img) == VK_SUCCESS);
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(c->dev, o.img, &req);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = 0,
    };
    assert(vkAllocateMemory(c->dev, &mai, NULL, &o.mem) == VK_SUCCESS);
    assert(vkBindImageMemory(c->dev, o.img, o.mem, 0) == VK_SUCCESS);
    VkImageViewCreateInfo vci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = o.img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = fmt,
        .subresourceRange = {aspect, 0, 1, 0, 1},
    };
    assert(vkCreateImageView(c->dev, &vci, NULL, &o.view) == VK_SUCCESS);
    return o;
}

static void destroy_img(const Ctx* c, ImgObj* o) {
    vkDestroyImageView(c->dev, o->view, NULL);
    vkDestroyImage(c->dev, o->img, NULL);
    vkFreeMemory(c->dev, o->mem, NULL);
}

static VkCommandBuffer alloc_cb(const Ctx* c, VkCommandBufferLevel level) {
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->pool,
        .level = level,
        .commandBufferCount = 1,
    };
    assert(vkAllocateCommandBuffers(c->dev, &ai, &cb) == VK_SUCCESS);
    return cb;
}

static void submit_and_wait(const Ctx* c, VkCommandBuffer cb) {
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cb,
    };
    assert(vkQueueSubmit(c->queue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS);
    assert(vkQueueWaitIdle(c->queue) == VK_SUCCESS);
}

static void readback_rgba8(const Ctx* c, const ImgObj* img, uint8_t* dst) {
    HostBuf rb = create_buf(c, (VkDeviceSize)img->w * img->h * 4,
                            VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    VkCommandBuffer cb = alloc_cb(c, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    assert(vkBeginCommandBuffer(cb, &bi) == VK_SUCCESS);
    VkBufferImageCopy reg = {
        .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .imageExtent = {img->w, img->h, 1},
    };
    vkCmdCopyImageToBuffer(cb, img->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.buf, 1, &reg);
    assert(vkEndCommandBuffer(cb) == VK_SUCCESS);
    submit_and_wait(c, cb);
    memcpy(dst, rb.mapped, (size_t)img->w * img->h * 4);
    vkFreeCommandBuffers(c->dev, c->pool, 1, &cb);
    destroy_buf(c, &rb);
}

static void upload_img(const Ctx* c, const ImgObj* img, const void* src, size_t bytes) {
    HostBuf sb = create_buf(c, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    memcpy(sb.mapped, src, bytes);
    VkCommandBuffer cb = alloc_cb(c, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    assert(vkBeginCommandBuffer(cb, &bi) == VK_SUCCESS);
    VkBufferImageCopy reg = {
        .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .imageExtent = {img->w, img->h, 1},
    };
    vkCmdCopyBufferToImage(cb, sb.buf, img->img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);
    assert(vkEndCommandBuffer(cb) == VK_SUCCESS);
    submit_and_wait(c, cb);
    vkFreeCommandBuffers(c->dev, c->pool, 1, &cb);
    destroy_buf(c, &sb);
}

// ============================================================================
// TEST 1: PhysicalDevice Queries, Honest Feature Flags & Unsupported Stages
// ============================================================================
static int test_physical_device_queries(const Ctx* c) {
    VkPhysicalDeviceHostQueryResetFeatures hqr = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES,
    };
    VkPhysicalDeviceVulkan13Features f13 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .pNext = &hqr,
    };
    VkPhysicalDeviceVulkan12Features f12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &f13,
    };
    VkPhysicalDeviceVulkan11Features f11 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext = &f12,
    };
    VkPhysicalDeviceFeatures2 f2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &f11,
    };
    vkGetPhysicalDeviceFeatures2(c->phys, &f2);
    CHECK_EQ(f2.features.multiViewport, VK_TRUE, "multiViewport=TRUE");
    CHECK_EQ(f2.features.samplerAnisotropy, VK_TRUE, "samplerAnisotropy=TRUE");
    CHECK_EQ(f2.features.textureCompressionETC2, VK_TRUE, "textureCompressionETC2=TRUE");
    CHECK_EQ(f2.features.textureCompressionASTC_LDR, VK_TRUE, "textureCompressionASTC_LDR=TRUE");
    CHECK_EQ(f11.multiview, VK_TRUE, "v11 multiview=TRUE");
    CHECK_EQ(f12.descriptorIndexing, VK_TRUE, "v12 descriptorIndexing=TRUE");
    CHECK_EQ(f2.features.geometryShader, VK_TRUE, "geometryShader=TRUE");
    CHECK_EQ(f2.features.tessellationShader, VK_FALSE, "honest tessellationShader=FALSE");
    CHECK_EQ(f2.features.wideLines, VK_TRUE, "wideLines=TRUE");
    CHECK_EQ(f2.features.largePoints, VK_TRUE, "largePoints=TRUE");
    CHECK_EQ(f2.features.occlusionQueryPrecise, VK_TRUE, "occlusionQueryPrecise=TRUE");
    CHECK_EQ(f2.features.shaderClipDistance, VK_TRUE, "shaderClipDistance=TRUE");
    CHECK_EQ(f2.features.shaderCullDistance, VK_TRUE, "shaderCullDistance=TRUE");
    CHECK_EQ(f11.shaderDrawParameters, VK_TRUE, "v11 shaderDrawParameters=TRUE");
    CHECK_EQ(f12.shaderBufferInt64Atomics, VK_TRUE, "v12 shaderBufferInt64Atomics=TRUE");
    CHECK_EQ(f12.shaderSharedInt64Atomics, VK_TRUE, "v12 shaderSharedInt64Atomics=TRUE");
    CHECK_EQ(f12.hostQueryReset, VK_TRUE, "v12 hostQueryReset=TRUE");
    CHECK_EQ(hqr.hostQueryReset, VK_TRUE, "HostQueryResetFeatures=TRUE");
    CHECK_EQ(f13.dynamicRendering, VK_TRUE, "v13 dynamicRendering=TRUE");
    CHECK_EQ(f13.synchronization2, VK_TRUE, "v13 synchronization2=TRUE");

    VkPhysicalDevicePointClippingProperties pcp = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_POINT_CLIPPING_PROPERTIES,
    };
    VkPhysicalDeviceMaintenance3Properties m3p = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES,
        .pNext = &pcp,
    };
#ifdef VK_KHR_maintenance5
    VkPhysicalDeviceMaintenance5PropertiesKHR m5p;
    memset(&m5p, 0xCD, sizeof(m5p));
    m5p.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_PROPERTIES_KHR;
    m5p.pNext = &m3p;
    void* sfmp_next = &m5p;
#else
    void* sfmp_next = &m3p;
#endif
    VkPhysicalDeviceSamplerFilterMinmaxProperties sfmp;
    memset(&sfmp, 0xCD, sizeof(sfmp));
    sfmp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_FILTER_MINMAX_PROPERTIES;
    sfmp.pNext = sfmp_next;
#ifdef VK_VERSION_1_4
    VkPhysicalDeviceVulkan14Properties p14;
    memset(&p14, 0xCD, sizeof(p14));
    p14.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_PROPERTIES;
    p14.pNext = &sfmp;
    p14.copySrcLayoutCount = 0;
    p14.pCopySrcLayouts = NULL;
    p14.copyDstLayoutCount = 0;
    p14.pCopyDstLayouts = NULL;
    void* p12_next = &p14;
#else
    void* p12_next = &sfmp;
#endif
    VkPhysicalDeviceVulkan12Properties p12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES,
        .pNext = p12_next,
    };
    VkPhysicalDeviceProperties2 p2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &p12,
    };
    vkGetPhysicalDeviceProperties2(c->phys, &p2);
    CHECK_EQ(p2.properties.limits.maxVertexInputAttributes, 16, "maxVertexInputAttributes");
    CHECK_EQ(p2.properties.limits.maxVertexInputBindings, 16, "maxVertexInputBindings");
    CHECK_EQ(p2.properties.limits.maxDrawIndexedIndexValue, 0xFFFFFFFFu, "maxDrawIndexedIndexValue");
    CHECK_EQ(p2.properties.limits.strictLines, VK_FALSE, "strictLines=FALSE");
    CHECK_EQ(p2.properties.limits.maxViewports, 16, "maxViewports");
    CHECK_NEAR_F(p2.properties.limits.maxSamplerAnisotropy, 16.0f, 1e-6f, "maxSamplerAnisotropy");
    CHECK_NEAR_F(p2.properties.limits.timestampPeriod, 1.0f, 1e-6f, "timestampPeriod");
    CHECK_TRUE(m3p.maxPerSetDescriptors >= 16, "maintenance3 maxPerSetDescriptors");
    CHECK_TRUE(strcmp(p12.driverName, "VROOOM") == 0 ||
                   p12.driverID == VK_DRIVER_ID_MESA_LLVMPIPE,
               "v12 driver properties populated");
    CHECK_EQ(sfmp.filterMinmaxSingleComponentFormats, VK_FALSE, "sentinel-zeroed SamplerFilterMinmaxProperties");
#if defined(VK_KHR_maintenance5) && defined(VK_VERSION_1_4)
    CHECK_EQ(m5p.nonStrictWideLinesUseParallelogram, p14.nonStrictWideLinesUseParallelogram,
             "Maintenance5 matches Vulkan14Properties");
#endif
#ifdef VK_VERSION_1_4
    CHECK_TRUE(p14.copySrcLayoutCount >= 1u, "Vulkan14 copySrcLayoutCount");
#endif

    // Supported TimelineSemaphoreFeatures + sentinel-filled unsupported feature struct zeroing.
    VkPhysicalDeviceTimelineSemaphoreFeatures tsf;
    memset(&tsf, 0xCD, sizeof(tsf));
    tsf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
    VkPhysicalDeviceTextureCompressionASTCHDRFeatures astc_hdr;
    memset(&astc_hdr, 0xCD, sizeof(astc_hdr));
    astc_hdr.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXTURE_COMPRESSION_ASTC_HDR_FEATURES;
    astc_hdr.pNext = NULL;
    tsf.pNext = &astc_hdr;
    VkPhysicalDeviceFeatures2 f2_sentinel = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &tsf,
    };
    vkGetPhysicalDeviceFeatures2(c->phys, &f2_sentinel);
    CHECK_EQ(tsf.timelineSemaphore, VK_TRUE, "TimelineSemaphoreFeatures enabled");
    CHECK_EQ(astc_hdr.textureCompressionASTC_HDR, VK_FALSE, "sentinel-zeroed ASTC HDR feature");

    // FormatProperties2 + FormatProperties3
    VkFormatProperties3 fp3 = {.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
    VkFormatProperties2 fp2 = {.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, .pNext = &fp3};
    vkGetPhysicalDeviceFormatProperties2(c->phys, VK_FORMAT_R8G8B8A8_UNORM, &fp2);
    CHECK_TRUE((fp2.formatProperties.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT) != 0,
               "RGBA8_UNORM blend");
    CHECK_TRUE((fp3.optimalTilingFeatures & VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT) != 0,
               "RGBA8_UNORM fp3 storage");

    memset(&fp3, 0, sizeof(fp3));
    fp3.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3;
    vkGetPhysicalDeviceFormatProperties2(c->phys, VK_FORMAT_R8G8B8A8_SRGB, &fp2);
    CHECK_EQ((fp2.formatProperties.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT), 0,
             "SRGB must NOT advertise STORAGE_IMAGE");

    memset(&fp3, 0, sizeof(fp3));
    fp3.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3;
    vkGetPhysicalDeviceFormatProperties2(c->phys, VK_FORMAT_R32_UINT, &fp2);
    CHECK_EQ((fp2.formatProperties.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT), 0,
             "R32_UINT must NOT advertise BLEND");
    CHECK_EQ((fp2.formatProperties.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT), 0,
             "R32_UINT must NOT advertise FILTER_LINEAR");
    CHECK_TRUE((fp2.formatProperties.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT) != 0,
               "R32_UINT must advertise STORAGE_IMAGE_ATOMIC");

    // Newly added mandatory Vulkan 1.0 packed & 16-bit SNORM formats
    vkGetPhysicalDeviceFormatProperties2(c->phys, VK_FORMAT_R16G16B16A16_SNORM, &fp2);
    CHECK_TRUE((fp2.formatProperties.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT) != 0,
               "R16G16B16A16_SNORM color blend");
    vkGetPhysicalDeviceFormatProperties2(c->phys, VK_FORMAT_R5G6B5_UNORM_PACK16, &fp2);
    CHECK_TRUE((fp2.formatProperties.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT) != 0,
               "R5G6B5_UNORM_PACK16 color blend");
    vkGetPhysicalDeviceFormatProperties2(c->phys, VK_FORMAT_E5B9G9R9_UFLOAT_PACK32, &fp2);
    CHECK_TRUE((fp2.formatProperties.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0,
               "E5B9G9R9 sampled");
    CHECK_EQ((fp2.formatProperties.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT), 0,
             "E5B9G9R9 must NOT advertise COLOR_ATTACHMENT");

    // ImageFormatProperties[2]
    VkImageFormatProperties ifp = {0};
    VK_CHECK(vkGetPhysicalDeviceImageFormatProperties(
        c->phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0, &ifp));
    CHECK_TRUE(ifp.maxExtent.width >= 4096 && ifp.maxMipLevels >= 12, "ImageFormatProperties RGBA8");

    VkPhysicalDeviceImageFormatInfo2 ifi2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
        .format = VK_FORMAT_BC1_RGB_UNORM_BLOCK,
        .type = VK_IMAGE_TYPE_2D,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
    };
    VkImageFormatProperties2 ifp2 = {.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2};
    VkResult bc1_res = vkGetPhysicalDeviceImageFormatProperties2(c->phys, &ifi2, &ifp2);
    CHECK_EQ(bc1_res, VK_SUCCESS, "BC1 supported returns VK_SUCCESS");

    ifi2.format = VK_FORMAT_PVRTC1_2BPP_UNORM_BLOCK_IMG;
    VkResult unsup = vkGetPhysicalDeviceImageFormatProperties2(c->phys, &ifi2, &ifp2);
    CHECK_EQ(unsup, VK_ERROR_FORMAT_NOT_SUPPORTED, "PVRTC unsupported returns FORMAT_NOT_SUPPORTED");

    // Reject unsupported tessellation shader stage explicitly.
    VkShaderModule dummy = load_shader(c, "pre_deqp_point.vert");
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo plci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    VK_CHECK(vkCreatePipelineLayout(c->dev, &plci, NULL, &pl));
    VkPipelineShaderStageCreateInfo stages[2] = {
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = dummy,
         .pName = "main"},
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
         .module = dummy,
         .pName = "main"},
    };
    VkGraphicsPipelineCreateInfo gpci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2,
        .pStages = stages,
        .layout = pl,
    };
    VkPipeline bad_pipe = VK_NULL_HANDLE;
    VkResult tess_res = vkCreateGraphicsPipelines(c->dev, VK_NULL_HANDLE, 1, &gpci, NULL, &bad_pipe);
    CHECK_EQ(tess_res, VK_ERROR_FEATURE_NOT_PRESENT, "Tessellation stage rejected with FEATURE_NOT_PRESENT");
    vkDestroyPipelineLayout(c->dev, pl, NULL);
    vkDestroyShaderModule(c->dev, dummy, NULL);

    printf("  [PASS] Test 1: PhysicalDevice queries, honest features & unsupported stage rejection\n");
    return 0;
}

// ============================================================================
// TEST 2: Expanded Vertex Formats + BaseVertex / BaseInstance / DrawID +
//         Dynamic RasterizerDiscardEnable (VS SSBO side effects)
// ============================================================================
typedef struct {
    int8_t pos_snorm[4];
    uint16_t rg_unorm16[2];
    uint32_t a2b10g10r10;
    uint8_t uscaled8[4];
    int16_t sint16[2];
    uint32_t uint32_pair[2];
} PackedVertex;

typedef struct {
    float pos_snorm[4];
    float unorm16_and_a2b10[4];
    float uscaled8[4];
    int32_t sint16_and_params[4];
    uint32_t uint32_pad[4];
    uint32_t draw_id;
    uint32_t vert_id;
    uint32_t inst_id;
    uint32_t written_magic;
} VertexRecord;

static uint32_t pack_a2b10g10r10(uint32_t r10, uint32_t g10, uint32_t b10, uint32_t a2) {
    return (r10 & 0x3FFu) | ((g10 & 0x3FFu) << 10) | ((b10 & 0x3FFu) << 20) | ((a2 & 0x3u) << 30);
}

static int test_vertex_formats_draw_params_and_discard(const Ctx* c) {
    const uint32_t W = 64, H = 64;
    ImgObj rt = create_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                           VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                           VK_IMAGE_ASPECT_COLOR_BIT);
    HostBuf ssbo = create_buf(c, sizeof(VertexRecord) * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    // 6 vertices in VBO (draw 0 uses vertexOffset=0 [0..2], draw 1 uses vertexOffset=3 [3..5])
    HostBuf vbo = create_buf(c, sizeof(PackedVertex) * 6, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    PackedVertex* v = (PackedVertex*)vbo.mapped;
    // Draw 0: left triangle (x in [-1, 0])
    v[0] = (PackedVertex){{-127, -127, 0, 127}, {65535, 32768}, pack_a2b10g10r10(1023, 512, 0, 3), {10, 20, 30, 40}, {-1234, 5678}, {0x11111111u, 0x22222222u}};
    v[1] = (PackedVertex){{-127,  127, 0, 127}, {65535, 32768}, pack_a2b10g10r10(1023, 512, 0, 3), {11, 21, 31, 41}, {-1235, 5679}, {0x11111112u, 0x22222223u}};
    v[2] = (PackedVertex){{   0,  127, 0, 127}, {65535, 32768}, pack_a2b10g10r10(1023, 512, 0, 3), {12, 22, 32, 42}, {-1236, 5680}, {0x11111113u, 0x22222224u}};
    // Draw 1: right triangle (x in [0, 1])
    v[3] = (PackedVertex){{   0, -127, 0, 127}, {0, 65535}, pack_a2b10g10r10(0, 1023, 512, 2), {200, 210, 220, 230}, {-32000, 32000}, {0xAAAA0001u, 0xBBBB0002u}};
    v[4] = (PackedVertex){{   0,  127, 0, 127}, {0, 65535}, pack_a2b10g10r10(0, 1023, 512, 2), {201, 211, 221, 231}, {-32001, 32001}, {0xAAAA0003u, 0xBBBB0004u}};
    v[5] = (PackedVertex){{ 127,  127, 0, 127}, {0, 65535}, pack_a2b10g10r10(0, 1023, 512, 2), {202, 212, 222, 232}, {-32002, 32002}, {0xAAAA0005u, 0xBBBB0006u}};

    HostBuf ibo = create_buf(c, sizeof(uint16_t) * 6, VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
    uint16_t* idx = (uint16_t*)ibo.mapped;
    idx[0] = 0; idx[1] = 1; idx[2] = 2;

    HostBuf ind = create_buf(c, sizeof(VkDrawIndexedIndirectCommand) * 2, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    VkDrawIndexedIndirectCommand* cmds = (VkDrawIndexedIndirectCommand*)ind.mapped;
    cmds[0] = (VkDrawIndexedIndirectCommand){.indexCount = 3, .instanceCount = 1, .firstIndex = 0, .vertexOffset = 0, .firstInstance = 7};
    cmds[1] = (VkDrawIndexedIndirectCommand){.indexCount = 3, .instanceCount = 1, .firstIndex = 0, .vertexOffset = 3, .firstInstance = 11};

    // Descriptor set
    VkDescriptorSetLayoutBinding b0 = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, NULL};
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayoutCreateInfo dslci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 1, .pBindings = &b0};
    VK_CHECK(vkCreateDescriptorSetLayout(c->dev, &dslci, NULL, &dsl));
    VkDescriptorPoolSize dps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPool dp = VK_NULL_HANDLE;
    VkDescriptorPoolCreateInfo dpci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &dps};
    VK_CHECK(vkCreateDescriptorPool(c->dev, &dpci, NULL, &dp));
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo dsai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl};
    VK_CHECK(vkAllocateDescriptorSets(c->dev, &dsai, &ds));
    VkDescriptorBufferInfo dbi = {ssbo.buf, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet wds = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbi};
    vkUpdateDescriptorSets(c->dev, 1, &wds, 0, NULL);

    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo plci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dsl};
    VK_CHECK(vkCreatePipelineLayout(c->dev, &plci, NULL, &pl));

    VkShaderModule vs = load_shader(c, "pre_deqp_vtx_draw.vert");
    VkShaderModule fs = load_shader(c, "pre_deqp_color.frag");
    VkPipelineShaderStageCreateInfo stages[2] = {
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main"},
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main"},
    };
    VkVertexInputBindingDescription vbind = {0, sizeof(PackedVertex), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vattrs[6] = {
        {0, 0, VK_FORMAT_R8G8B8A8_SNORM, offsetof(PackedVertex, pos_snorm)},
        {1, 0, VK_FORMAT_R16G16_UNORM, offsetof(PackedVertex, rg_unorm16)},
        {2, 0, VK_FORMAT_A2B10G10R10_UNORM_PACK32, offsetof(PackedVertex, a2b10g10r10)},
        {3, 0, VK_FORMAT_R8G8B8A8_USCALED, offsetof(PackedVertex, uscaled8)},
        {4, 0, VK_FORMAT_R16G16_SINT, offsetof(PackedVertex, sint16)},
        {5, 0, VK_FORMAT_R32G32_UINT, offsetof(PackedVertex, uint32_pair)},
    };
    VkPipelineVertexInputStateCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &vbind,
        .vertexAttributeDescriptionCount = 6, .pVertexAttributeDescriptions = vattrs,
    };
    VkPipelineInputAssemblyStateCreateInfo ia = {.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport vp = {0, 0, (float)W, (float)H, 0.0f, 1.0f};
    VkRect2D sc = {{0, 0}, {W, H}};
    VkPipelineViewportStateCreateInfo vps = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .pViewports = &vp, .scissorCount = 1, .pScissors = &sc};
    VkPipelineRasterizationStateCreateInfo rs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE, .lineWidth = 1.0f};
    VkPipelineColorBlendAttachmentState cba = {.colorWriteMask = 0xF};
    VkPipelineColorBlendStateCreateInfo cb_st = {.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &cba};
    VkDynamicState dyn_states[1] = {VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE};
    VkPipelineDynamicStateCreateInfo dyn = {.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, .dynamicStateCount = 1, .pDynamicStates = dyn_states};
    VkFormat color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
    VkPipelineRenderingCreateInfo rci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, .colorAttachmentCount = 1, .pColorAttachmentFormats = &color_fmt};
    VkGraphicsPipelineCreateInfo gpci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &rci,
        .stageCount = 2, .pStages = stages, .pVertexInputState = &vi,
        .pInputAssemblyState = &ia, .pViewportState = &vps, .pRasterizationState = &rs,
        .pColorBlendState = &cb_st, .pDynamicState = &dyn, .layout = pl,
    };
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateGraphicsPipelines(c->dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipe));

    VkCommandBuffer cb = alloc_cb(c, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VkRenderingAttachmentInfo att = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = rt.view,
        .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
    };
    VkRenderingInfo ri = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = {{0, 0}, {W, H}},
        .layerCount = 1,
        .colorAttachmentCount = 1,
        .pColorAttachments = &att,
    };

    // Part A: rasterizerDiscardEnable = VK_TRUE -> VS runs & writes SSBO, RT stays cleared!
    VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    vkCmdBeginRendering(cb, &ri);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds, 0, NULL);
    VkDeviceSize vb_off = 0;
    vkCmdBindVertexBuffers(cb, 0, 1, &vbo.buf, &vb_off);
    vkCmdBindIndexBuffer(cb, ibo.buf, 0, VK_INDEX_TYPE_UINT16);
    vkCmdSetRasterizerDiscardEnable(cb, VK_TRUE);
    vkCmdDrawIndexedIndirect(cb, ind.buf, 0, 2, sizeof(VkDrawIndexedIndirectCommand));
    vkCmdEndRendering(cb);
    VK_CHECK(vkEndCommandBuffer(cb));
    submit_and_wait(c, cb);

    uint8_t px[64 * 64 * 4];
    readback_rgba8(c, &rt, px);
    for (int i = 0; i < 64 * 64 * 4; ++i) {
        CHECK_EQ(px[i], 0, "rasterizerDiscardEnable leaves RT untouched");
    }
    const VertexRecord* recs = (const VertexRecord*)ssbo.mapped;
    CHECK_EQ(recs[0].written_magic, 0xA5A55A5Au, "discard VS draw0 ran");
    CHECK_EQ(recs[4].written_magic, 0xA5A55A5Au, "discard VS draw1 ran");

    // Verify exact decoded vertex formats & draw parameters!
    CHECK_NEAR_F(recs[0].pos_snorm[0], -1.0f, 1e-4f, "SNORM8 x");
    CHECK_NEAR_F(recs[0].pos_snorm[3],  1.0f, 1e-4f, "SNORM8 w");
    CHECK_NEAR_F(recs[0].unorm16_and_a2b10[0], 1.0f, 1e-4f, "UNORM16 r");
    CHECK_NEAR_F(recs[0].unorm16_and_a2b10[1], 32768.0f / 65535.0f, 1e-4f, "UNORM16 g");
    CHECK_NEAR_F(recs[0].unorm16_and_a2b10[2], 1.0f, 1e-3f, "A2B10G10R10 r");
    CHECK_NEAR_F(recs[0].unorm16_and_a2b10[3], 512.0f / 1023.0f, 1e-3f, "A2B10G10R10 g");
    CHECK_NEAR_F(recs[0].uscaled8[0], 10.0f, 1e-4f, "USCALED8 r");
    CHECK_NEAR_F(recs[0].uscaled8[3], 40.0f, 1e-4f, "USCALED8 a");
    CHECK_EQ((uint32_t)recs[0].sint16_and_params[0], (uint32_t)(int32_t)-1234, "SINT16 x");
    CHECK_EQ((uint32_t)recs[0].sint16_and_params[1], 5678u, "SINT16 y");
    CHECK_EQ((uint32_t)recs[0].sint16_and_params[2], 0u, "Draw0 BaseVertex");
    CHECK_EQ((uint32_t)recs[0].sint16_and_params[3], 7u, "Draw0 BaseInstance");
    CHECK_EQ(recs[0].draw_id, 0u, "Draw0 gl_DrawID");
    CHECK_EQ(recs[0].uint32_pad[0], 0x11111111u, "UINT32 x");
    CHECK_EQ(recs[0].uint32_pad[1], 0x22222222u, "UINT32 y");
    CHECK_EQ(recs[0].uint32_pad[2], 0u, "UINT32 default z=0");
    CHECK_EQ(recs[0].uint32_pad[3], 1u, "UINT32 default w=1");

    // Draw 1: vertexOffset=3, firstInstance=11, gl_DrawID=1!
    CHECK_EQ((uint32_t)recs[4].sint16_and_params[0], (uint32_t)(int32_t)-32000, "Draw1 SINT16 x");
    CHECK_EQ((uint32_t)recs[4].sint16_and_params[2], 3u, "Draw1 BaseVertex=3");
    CHECK_EQ((uint32_t)recs[4].sint16_and_params[3], 11u, "Draw1 BaseInstance=11");
    CHECK_EQ(recs[4].draw_id, 1u, "Draw1 gl_DrawID=1");
    CHECK_EQ(recs[4].vert_id, 3u, "Draw1 gl_VertexIndex=3");
    CHECK_EQ(recs[4].inst_id, 11u, "Draw1 gl_InstanceIndex=11");

    // Part B: rasterizerDiscardEnable = VK_FALSE -> RT receives both triangles!
    VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    vkCmdBeginRendering(cb, &ri);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds, 0, NULL);
    vkCmdBindVertexBuffers(cb, 0, 1, &vbo.buf, &vb_off);
    vkCmdBindIndexBuffer(cb, ibo.buf, 0, VK_INDEX_TYPE_UINT16);
    vkCmdSetRasterizerDiscardEnable(cb, VK_FALSE);
    vkCmdDrawIndexedIndirect(cb, ind.buf, 0, 2, sizeof(VkDrawIndexedIndirectCommand));
    vkCmdEndRendering(cb);
    VK_CHECK(vkEndCommandBuffer(cb));
    submit_and_wait(c, cb);
    readback_rgba8(c, &rt, px);
    // Left tri interior (10, 50): R~255, G~128, B~64
    CHECK_NEAR_U8(px[(50 * W + 10) * 4 + 0], 255, 2, "draw0 px R");
    CHECK_NEAR_U8(px[(50 * W + 10) * 4 + 2], 64, 2, "draw0 px B");
    // Right tri interior (42, 50): R~0, G~255, B~191
    CHECK_NEAR_U8(px[(50 * W + 42) * 4 + 0], 0, 2, "draw1 px R");
    CHECK_NEAR_U8(px[(50 * W + 42) * 4 + 1], 255, 2, "draw1 px G");
    CHECK_NEAR_U8(px[(50 * W + 42) * 4 + 2], 191, 2, "draw1 px B");

    vkFreeCommandBuffers(c->dev, c->pool, 1, &cb);
    vkDestroyPipeline(c->dev, pipe, NULL);
    vkDestroyShaderModule(c->dev, vs, NULL);
    vkDestroyShaderModule(c->dev, fs, NULL);
    vkDestroyPipelineLayout(c->dev, pl, NULL);
    vkDestroyDescriptorPool(c->dev, dp, NULL);
    vkDestroyDescriptorSetLayout(c->dev, dsl, NULL);
    destroy_buf(c, &ind);
    destroy_buf(c, &ibo);
    destroy_buf(c, &vbo);
    destroy_buf(c, &ssbo);
    destroy_img(c, &rt);
    printf("  [PASS] Test 2: Expanded vertex formats, BaseVertex/BaseInstance/DrawID & rasterizerDiscardEnable\n");
    return 0;
}

// ============================================================================
// TEST 3: Points (gl_PointSize + gl_PointCoord), Lines + dynamic LineWidth,
//         PolygonMode (LINE / POINT), and PrimitiveRestart (0xFFFF)
// ============================================================================
typedef struct {
    float pos[4];
    float col[4];
    float clip_cull[2];
} ClipCullVert;

static int test_points_lines_polymode_and_restart(const Ctx* c) {
    const uint32_t W = 64, H = 64;
    ImgObj rt = create_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                           VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                           VK_IMAGE_ASPECT_COLOR_BIT);
    uint8_t px[64 * 64 * 4];

    // --- 3a: POINT_LIST + gl_PointSize = 8.0 + gl_PointCoord ---
    {
        VkPushConstantRange pcr = {VK_SHADER_STAGE_VERTEX_BIT, 0, 16};
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VkPipelineLayoutCreateInfo plci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr};
        VK_CHECK(vkCreatePipelineLayout(c->dev, &plci, NULL, &pl));
        VkShaderModule vs = load_shader(c, "pre_deqp_point.vert");
        VkShaderModule fs = load_shader(c, "pre_deqp_point.frag");
        VkPipelineShaderStageCreateInfo stages[2] = {
            {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main"},
            {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main"},
        };
        VkPipelineVertexInputStateCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia = {.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST};
        VkViewport vp = {0, 0, (float)W, (float)H, 0.0f, 1.0f};
        VkRect2D sc = {{0, 0}, {W, H}};
        VkPipelineViewportStateCreateInfo vps = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .pViewports = &vp, .scissorCount = 1, .pScissors = &sc};
        VkPipelineRasterizationStateCreateInfo rs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .polygonMode = VK_POLYGON_MODE_FILL, .lineWidth = 1.0f};
        VkPipelineColorBlendAttachmentState cba = {.colorWriteMask = 0xF};
        VkPipelineColorBlendStateCreateInfo cb_st = {.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &cba};
        VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
        VkPipelineRenderingCreateInfo rci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, .colorAttachmentCount = 1, .pColorAttachmentFormats = &fmt};
        VkGraphicsPipelineCreateInfo gpci = {
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &rci,
            .stageCount = 2, .pStages = stages, .pVertexInputState = &vi,
            .pInputAssemblyState = &ia, .pViewportState = &vps, .pRasterizationState = &rs,
            .pColorBlendState = &cb_st, .layout = pl,
        };
        VkPipeline pipe = VK_NULL_HANDLE;
        VK_CHECK(vkCreateGraphicsPipelines(c->dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipe));

        VkCommandBuffer cb = alloc_cb(c, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
        VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VkRenderingAttachmentInfo att = {.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = rt.view, .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE};
        VkRenderingInfo ri = {.sType = VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = {{0, 0}, {W, H}}, .layerCount = 1, .colorAttachmentCount = 1, .pColorAttachments = &att};
        float pc[4] = {0.0f, 0.0f, 0.5f, 8.0f}; // center=(32,32), size=8 -> [28..36]
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));
        vkCmdBeginRendering(cb, &ri);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, 16, pc);
        vkCmdDraw(cb, 1, 1, 0, 0);
        vkCmdEndRendering(cb);
        VK_CHECK(vkEndCommandBuffer(cb));
        submit_and_wait(c, cb);
        readback_rgba8(c, &rt, px);

        // Pixel (28,28) -> center (28.5, 28.5) -> PointCoord = (0.5/8, 0.5/8) ~ 16/255
        CHECK_EQ(px[(28 * W + 28) * 4 + 2], 255, "point top-left inside");
        CHECK_NEAR_U8(px[(28 * W + 28) * 4 + 0], 16, 4, "pointCoord TL u");
        CHECK_NEAR_U8(px[(28 * W + 28) * 4 + 1], 16, 4, "pointCoord TL v");
        // Pixel (35,35) -> center (35.5, 35.5) -> PointCoord = (7.5/8, 7.5/8) ~ 239/255
        CHECK_EQ(px[(35 * W + 35) * 4 + 2], 255, "point bottom-right inside");
        CHECK_NEAR_U8(px[(35 * W + 35) * 4 + 0], 239, 4, "pointCoord BR u");
        CHECK_NEAR_U8(px[(35 * W + 35) * 4 + 1], 239, 4, "pointCoord BR v");
        // Outside point sprite
        CHECK_EQ(px[(20 * W + 20) * 4 + 2], 0, "point outside untouched");

        vkFreeCommandBuffers(c->dev, c->pool, 1, &cb);
        vkDestroyPipeline(c->dev, pipe, NULL);
        vkDestroyShaderModule(c->dev, vs, NULL);
        vkDestroyShaderModule(c->dev, fs, NULL);
        vkDestroyPipelineLayout(c->dev, pl, NULL);
    }

    // Shared shaders & layout for 3b, 3c, 3d
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo plci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    VK_CHECK(vkCreatePipelineLayout(c->dev, &plci, NULL, &pl));
    VkShaderModule vs = load_shader(c, "pre_deqp_clip_cull.vert");
    VkShaderModule fs = load_shader(c, "pre_deqp_color.frag");
    VkPipelineShaderStageCreateInfo stages[2] = {
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main"},
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main"},
    };
    VkVertexInputBindingDescription vbind = {0, sizeof(ClipCullVert), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vattrs[3] = {
        {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(ClipCullVert, pos)},
        {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(ClipCullVert, col)},
        {2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(ClipCullVert, clip_cull)},
    };
    VkPipelineVertexInputStateCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &vbind,
        .vertexAttributeDescriptionCount = 3, .pVertexAttributeDescriptions = vattrs,
    };
    VkViewport vp = {0, 0, (float)W, (float)H, 0.0f, 1.0f};
    VkRect2D sc = {{0, 0}, {W, H}};
    VkPipelineViewportStateCreateInfo vps = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .pViewports = &vp, .scissorCount = 1, .pScissors = &sc};
    VkPipelineColorBlendAttachmentState cba = {.colorWriteMask = 0xF};
    VkPipelineColorBlendStateCreateInfo cb_st = {.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &cba};
    VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
    VkPipelineRenderingCreateInfo rci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, .colorAttachmentCount = 1, .pColorAttachmentFormats = &fmt};
    VkDynamicState dyns[3] = {
        VK_DYNAMIC_STATE_LINE_WIDTH,
        VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY,
        VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE,
    };
    VkPipelineDynamicStateCreateInfo dyn = {.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, .dynamicStateCount = 3, .pDynamicStates = dyns};

    VkPipeline pipe_fill = VK_NULL_HANDLE, pipe_poly_line = VK_NULL_HANDLE, pipe_poly_point = VK_NULL_HANDLE;
    VkPipelineInputAssemblyStateCreateInfo ia = {.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkPipelineRasterizationStateCreateInfo rs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE, .lineWidth = 1.0f};
    VkGraphicsPipelineCreateInfo gpci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &rci,
        .stageCount = 2, .pStages = stages, .pVertexInputState = &vi,
        .pInputAssemblyState = &ia, .pViewportState = &vps, .pRasterizationState = &rs,
        .pColorBlendState = &cb_st, .pDynamicState = &dyn, .layout = pl,
    };
    VK_CHECK(vkCreateGraphicsPipelines(c->dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipe_fill));
    rs.polygonMode = VK_POLYGON_MODE_LINE;
    VK_CHECK(vkCreateGraphicsPipelines(c->dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipe_poly_line));
    rs.polygonMode = VK_POLYGON_MODE_POINT;
    VK_CHECK(vkCreateGraphicsPipelines(c->dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipe_poly_point));

    VkCommandBuffer cb = alloc_cb(c, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VkRenderingAttachmentInfo att = {.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = rt.view, .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE};
    VkRenderingInfo ri = {.sType = VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = {{0, 0}, {W, H}}, .layerCount = 1, .colorAttachmentCount = 1, .pColorAttachments = &att};

    // --- 3b: LINE_LIST & LINE_STRIP with dynamic vkCmdSetLineWidth(4.0) ---
    HostBuf vbo = create_buf(c, sizeof(ClipCullVert) * 16, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    ClipCullVert* v = (ClipCullVert*)vbo.mapped;
    // Horizontal red line at y = 16 (ndc y = -0.5) from x = 8..56 (ndc -0.75..0.75)
    v[0] = (ClipCullVert){{-0.75f, -0.5f, 0.5f, 1.0f}, {1, 0, 0, 1}, {1, 1}};
    v[1] = (ClipCullVert){{ 0.75f, -0.5f, 0.5f, 1.0f}, {1, 0, 0, 1}, {1, 1}};
    // Green LINE_STRIP L-shape: (16, 48) -> (48, 48) -> (48, 28)
    v[2] = (ClipCullVert){{-0.5f, 0.5f, 0.5f, 1.0f}, {0, 1, 0, 1}, {1, 1}};
    v[3] = (ClipCullVert){{ 0.5f, 0.5f, 0.5f, 1.0f}, {0, 1, 0, 1}, {1, 1}};
    v[4] = (ClipCullVert){{ 0.5f, -0.125f, 0.5f, 1.0f}, {0, 1, 0, 1}, {1, 1}};

    VkDeviceSize zero = 0;
    VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    vkCmdBeginRendering(cb, &ri);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_fill);
    vkCmdBindVertexBuffers(cb, 0, 1, &vbo.buf, &zero);
    vkCmdSetLineWidth(cb, 4.0f);
    vkCmdSetPrimitiveRestartEnable(cb, VK_FALSE);
    vkCmdSetPrimitiveTopology(cb, VK_PRIMITIVE_TOPOLOGY_LINE_LIST);
    vkCmdDraw(cb, 2, 1, 0, 0);
    vkCmdSetPrimitiveTopology(cb, VK_PRIMITIVE_TOPOLOGY_LINE_STRIP);
    vkCmdDraw(cb, 3, 1, 2, 0);
    vkCmdEndRendering(cb);
    VK_CHECK(vkEndCommandBuffer(cb));
    submit_and_wait(c, cb);
    readback_rgba8(c, &rt, px);
    // Red horizontal line at y=16, width 4 -> y=14..17 covered at x=32; y=8 empty!
    CHECK_EQ(px[(15 * W + 32) * 4 + 0], 255, "LINE_LIST wide red y=15");
    CHECK_EQ(px[(16 * W + 32) * 4 + 0], 255, "LINE_LIST wide red y=16");
    CHECK_EQ(px[(8 * W + 32) * 4 + 0], 0, "LINE_LIST off-line empty");
    // Green LINE_STRIP horizontal leg (32, 48) and vertical leg (48, 38)
    CHECK_EQ(px[(48 * W + 32) * 4 + 1], 255, "LINE_STRIP seg0 green");
    CHECK_EQ(px[(38 * W + 48) * 4 + 1], 255, "LINE_STRIP seg1 green");
    CHECK_EQ(px[(38 * W + 24) * 4 + 1], 0, "LINE_STRIP off-line empty");

    // --- 3c: VK_POLYGON_MODE_LINE & VK_POLYGON_MODE_POINT ---
    // Large triangle: (8,8), (56,8), (32,56) -> ndc (-0.75,-0.75), (0.75,-0.75), (0.0,0.75)
    v[0] = (ClipCullVert){{-0.75f, -0.75f, 0.5f, 1.0f}, {0, 0, 1, 1}, {1, 1}};
    v[1] = (ClipCullVert){{ 0.75f, -0.75f, 0.5f, 1.0f}, {0, 0, 1, 1}, {1, 1}};
    v[2] = (ClipCullVert){{ 0.00f,  0.75f, 0.5f, 1.0f}, {0, 0, 1, 1}, {1, 1}};

    VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    vkCmdBeginRendering(cb, &ri);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_poly_line);
    vkCmdBindVertexBuffers(cb, 0, 1, &vbo.buf, &zero);
    vkCmdSetPrimitiveTopology(cb, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
    vkCmdSetLineWidth(cb, 2.0f);
    vkCmdDraw(cb, 3, 1, 0, 0);
    vkCmdEndRendering(cb);
    VK_CHECK(vkEndCommandBuffer(cb));
    submit_and_wait(c, cb);
    readback_rgba8(c, &rt, px);
    CHECK_EQ(px[(8 * W + 32) * 4 + 2], 255, "POLYGON_MODE_LINE top edge drawn");
    CHECK_EQ(px[(24 * W + 32) * 4 + 2], 0, "POLYGON_MODE_LINE interior empty");

    VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    vkCmdBeginRendering(cb, &ri);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_poly_point);
    vkCmdBindVertexBuffers(cb, 0, 1, &vbo.buf, &zero);
    vkCmdSetPrimitiveTopology(cb, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
    vkCmdDraw(cb, 3, 1, 0, 0);
    vkCmdEndRendering(cb);
    VK_CHECK(vkEndCommandBuffer(cb));
    submit_and_wait(c, cb);
    readback_rgba8(c, &rt, px);
    CHECK_EQ(px[(8 * W + 8) * 4 + 2], 255, "POLYGON_MODE_POINT corner0 drawn");
    CHECK_EQ(px[(8 * W + 56) * 4 + 2], 255, "POLYGON_MODE_POINT corner1 drawn");
    CHECK_EQ(px[(56 * W + 32) * 4 + 2], 255, "POLYGON_MODE_POINT corner2 drawn");
    CHECK_EQ(px[(8 * W + 32) * 4 + 2], 0, "POLYGON_MODE_POINT edge midpoint empty");

    // (-24,32) -> (24,8) -> (24,56) crosses x=0 at y=20 and y=44.
    // Moving the triangle right by 32 and cutting it with ClipDistance
    // produces the same boundary at x=32, now entirely inside the frustum.
    for (int user = 0; user <= 1; ++user) {
        int x = user ? 32 : 0;
        float dx = user ? 1.0f : 0.0f;
        v[0] = (ClipCullVert){{dx - 1.75f, 0, 0.5f, 1}, {0, 0, 1, 1}, {user ? -1 : 1, 1}};
        v[1] = (ClipCullVert){{dx - 0.25f, -0.75f, 0.5f, 1}, {0, 0, 1, 1}, {1, -1}};
        v[2] = (ClipCullVert){{dx - 0.25f,  0.75f, 0.5f, 1}, {0, 0, 1, 1}, {1, -1}};
        // Only the last draw has all three CullDistance values negative.
        for (int pass = 0; pass < 3; ++pass) {
            if (pass == 2) v[0].clip_cull[1] = -1;
            VK_CHECK(vkBeginCommandBuffer(cb, &bi));
            vkCmdBeginRendering(cb, &ri);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pass == 0 ? pipe_poly_line : pipe_poly_point);
            vkCmdBindVertexBuffers(cb, 0, 1, &vbo.buf, &zero);
            vkCmdSetPrimitiveTopology(cb, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
            vkCmdSetPrimitiveRestartEnable(cb, VK_FALSE);
            vkCmdSetLineWidth(cb, 2.0f);
            vkCmdDraw(cb, 3, 1, 0, 0);
            vkCmdEndRendering(cb);
            VK_CHECK(vkEndCommandBuffer(cb));
            submit_and_wait(c, cb);
            readback_rgba8(c, &rt, px);
            if (pass == 0) {
                // User ClipDistance creates a boundary edge at x=32; XY viewport clipping must
                // not fabricate a synthetic vertical border edge along x=0 (Vulkan §26.7 / §27.1).
                CHECK_EQ(px[(32 * W + x) * 4 + 2], user ? 255 : 0,
                         user ? "LINE ClipDistance boundary" : "LINE no synthetic XY border edge");
                CHECK_EQ(px[(32 * W + x + 12) * 4 + 2], 0, "LINE clipped interior empty");
                CHECK_EQ(px[(32 * W + x + 24) * 4 + 2], 255, "LINE mixed CullDistance keeps far edge");
            } else if (pass == 1) {
                // User ClipDistance creates clipped vertices at (32,20)/(32,44); XY viewport
                // clipping must not synthesize border points at (0,20)/(0,44).
                CHECK_EQ(px[(20 * W + x) * 4 + 2], user ? 255 : 0,
                         user ? "POINT ClipDistance top" : "POINT no synthetic XY border top");
                CHECK_EQ(px[(44 * W + x) * 4 + 2], user ? 255 : 0,
                         user ? "POINT ClipDistance bottom" : "POINT no synthetic XY border bottom");
                CHECK_EQ(px[(8 * W + x + 24) * 4 + 2], 255, "POINT inside vertex 1 kept");
                CHECK_EQ(px[(56 * W + x + 24) * 4 + 2], 255, "POINT inside vertex 2 kept");
                CHECK_EQ(px[(32 * W + x) * 4 + 2], 0, "POINT no clamped outside vertex");
                if (user) CHECK_EQ(px[(32 * W + 8) * 4 + 2], 0, "POINT outside ClipDistance absent");
            } else {
                CHECK_EQ(px[(20 * W + x) * 4 + 2], 0, "POINT all-negative CullDistance rejects boundary");
                CHECK_EQ(px[(8 * W + x + 24) * 4 + 2], 0, "POINT all-negative CullDistance rejects original");
            }
        }
    }

    // A NaN ClipDistance puts NaN vertices into the clipped polygon. Edges ending on one are
    // dropped, as for LINE_LIST, so only (48,48) -> (48,16) between the finite vertices remains.
    // The clear is opaque red: anything rasterized from a NaN vertex shades NaN, stored as 0.
    v[0] = (ClipCullVert){{0.5f, 0.5f, 0.5f, 1}, {0, 0, 1, 1}, {1, 1}};
    v[1] = (ClipCullVert){{0.5f, -0.5f, 0.5f, 1}, {0, 0, 1, 1}, {1, 1}};
    v[2] = (ClipCullVert){{-0.5f, 0, 0.5f, 1}, {0, 0, 1, 1}, {NAN, 1}};
    att.clearValue.color = (VkClearColorValue){{1.0f, 0.0f, 0.0f, 1.0f}};
    VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    vkCmdBeginRendering(cb, &ri);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_poly_line);
    vkCmdBindVertexBuffers(cb, 0, 1, &vbo.buf, &zero);
    vkCmdSetPrimitiveTopology(cb, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
    vkCmdSetPrimitiveRestartEnable(cb, VK_FALSE);
    vkCmdSetLineWidth(cb, 2.0f);
    vkCmdDraw(cb, 3, 1, 0, 0);
    vkCmdEndRendering(cb);
    VK_CHECK(vkEndCommandBuffer(cb));
    submit_and_wait(c, cb);
    readback_rgba8(c, &rt, px);
    CHECK_EQ(px[(32 * W + 48) * 4 + 2], 255, "LINE NaN ClipDistance keeps the finite edge");
    int stray = 0;
    for (uint32_t y = 0; y < H; ++y)
        for (uint32_t x = 0; x < 46; ++x) {
            const uint8_t* p = &px[(y * W + x) * 4];
            stray += p[0] != 255 || p[1] != 0 || p[2] != 0 || p[3] != 255;
        }
    CHECK_EQ(stray, 0, "LINE NaN ClipDistance draws nothing else");
    att.clearValue.color = (VkClearColorValue){{0.0f, 0.0f, 0.0f, 0.0f}};

    // A triangle with only an edge or a corner on the ClipDistance plane (x=32) and the rest
    // outside clips to a segment or a point, which has no area. Culling still follows the
    // winding of the unclipped triangle.
    static const VkCullModeFlags culls[3] = {VK_CULL_MODE_NONE, VK_CULL_MODE_BACK_BIT, VK_CULL_MODE_FRONT_BIT};
    static const int probe_y[3] = {8, 32, 56};
    int wrong = 0;
    for (int cull = 0; cull < 3; ++cull) {
        for (int point = 0; point <= 1; ++point) {
            VkPipeline pipe = VK_NULL_HANDLE;
            rs.polygonMode = point ? VK_POLYGON_MODE_POINT : VK_POLYGON_MODE_LINE;
            rs.cullMode = culls[cull];
            VK_CHECK(vkCreateGraphicsPipelines(c->dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipe));
            // `kept` corners lie on the plane: 2 leave a segment, 1 a point, 0 nothing.
            for (int kept = 0; kept <= 2; ++kept) {
                for (int front = 0; front <= 1; ++front) {
                    ClipCullVert a = {{0, -0.75f, 0.5f, 1}, {0, 0, 1, 1}, {kept >= 1 ? 0.0f : -1.0f, 1}};
                    ClipCullVert b = {{0, 0.75f, 0.5f, 1}, {0, 0, 1, 1}, {kept >= 2 ? 0.0f : -1.0f, 1}};
                    // a, b, third is counter-clockwise on screen, which is the front face here.
                    v[0] = front ? a : b;
                    v[1] = front ? b : a;
                    v[2] = (ClipCullVert){{0.75f, 0, 0.5f, 1}, {0, 0, 1, 1}, {-1, 1}};
                    VK_CHECK(vkBeginCommandBuffer(cb, &bi));
                    vkCmdBeginRendering(cb, &ri);
                    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
                    vkCmdBindVertexBuffers(cb, 0, 1, &vbo.buf, &zero);
                    vkCmdSetPrimitiveTopology(cb, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
                    vkCmdSetPrimitiveRestartEnable(cb, VK_FALSE);
                    vkCmdSetLineWidth(cb, 2.0f);
                    vkCmdDraw(cb, 3, 1, 0, 0);
                    vkCmdEndRendering(cb);
                    VK_CHECK(vkEndCommandBuffer(cb));
                    submit_and_wait(c, cb);
                    readback_rgba8(c, &rt, px);
                    int culled = culls[cull] == (front ? VK_CULL_MODE_FRONT_BIT : VK_CULL_MODE_BACK_BIT);
                    for (int k = 0; k < 3; ++k) {
                        // Line endpoints depend on the coverage rules, so only the middle counts.
                        if (!point && kept == 2 && k != 1) continue;
                        int want = !culled && (point ? (k == 0 && kept >= 1) || (k == 2 && kept == 2)
                                                     : k == 1 && kept == 2);
                        int got = px[(probe_y[k] * W + 32) * 4 + 2];
                        if (got != (want ? 255 : 0)) {
                            fprintf(stderr, "  %s cull=%u kept=%d %s y=%d: got %d\n",
                                    point ? "POINT" : "LINE", (unsigned)culls[cull], kept,
                                    front ? "front" : "back", probe_y[k], got);
                            ++wrong;
                        }
                    }
                }
            }
            vkDestroyPipeline(c->dev, pipe, NULL);
        }
    }
    CHECK_EQ(wrong, 0, "facing of polygons clipped to a segment or point");

    // --- 3d: Indexed TRIANGLE_STRIP with primitiveRestartEnable (0xFFFF) ---
    // Left quad [4..20] (ndc x -0.875..-0.375), Right quad [44..60] (ndc x 0.375..0.875), y [-0.5..0.5]
    v[0] = (ClipCullVert){{-0.875f, -0.5f, 0.5f, 1.0f}, {1, 1, 0, 1}, {1, 1}};
    v[1] = (ClipCullVert){{-0.875f,  0.5f, 0.5f, 1.0f}, {1, 1, 0, 1}, {1, 1}};
    v[2] = (ClipCullVert){{-0.375f, -0.5f, 0.5f, 1.0f}, {1, 1, 0, 1}, {1, 1}};
    v[3] = (ClipCullVert){{-0.375f,  0.5f, 0.5f, 1.0f}, {1, 1, 0, 1}, {1, 1}};
    v[4] = (ClipCullVert){{ 0.375f, -0.5f, 0.5f, 1.0f}, {0, 1, 1, 1}, {1, 1}};
    v[5] = (ClipCullVert){{ 0.375f,  0.5f, 0.5f, 1.0f}, {0, 1, 1, 1}, {1, 1}};
    v[6] = (ClipCullVert){{ 0.875f, -0.5f, 0.5f, 1.0f}, {0, 1, 1, 1}, {1, 1}};
    v[7] = (ClipCullVert){{ 0.875f,  0.5f, 0.5f, 1.0f}, {0, 1, 1, 1}, {1, 1}};
    HostBuf ibo = create_buf(c, sizeof(uint16_t) * 9, VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
    uint16_t* idx = (uint16_t*)ibo.mapped;
    uint16_t strip_idx[9] = {0, 1, 2, 3, 0xFFFFu, 4, 5, 6, 7};
    memcpy(idx, strip_idx, sizeof(strip_idx));

    VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    vkCmdBeginRendering(cb, &ri);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_fill);
    vkCmdBindVertexBuffers(cb, 0, 1, &vbo.buf, &zero);
    vkCmdBindIndexBuffer(cb, ibo.buf, 0, VK_INDEX_TYPE_UINT16);
    vkCmdSetPrimitiveTopology(cb, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP);
    vkCmdSetPrimitiveRestartEnable(cb, VK_TRUE);
    vkCmdDrawIndexed(cb, 9, 1, 0, 0, 0);
    vkCmdEndRendering(cb);
    VK_CHECK(vkEndCommandBuffer(cb));
    submit_and_wait(c, cb);
    readback_rgba8(c, &rt, px);
    CHECK_EQ(px[(32 * W + 12) * 4 + 0], 255, "restart left quad drawn");
    CHECK_EQ(px[(32 * W + 52) * 4 + 2], 255, "restart right quad drawn");
    CHECK_EQ(px[(32 * W + 32) * 4 + 1], 0, "restart gap between quads empty (no bridge!)");

    destroy_buf(c, &ibo);
    destroy_buf(c, &vbo);
    vkFreeCommandBuffers(c->dev, c->pool, 1, &cb);
    vkDestroyPipeline(c->dev, pipe_fill, NULL);
    vkDestroyPipeline(c->dev, pipe_poly_line, NULL);
    vkDestroyPipeline(c->dev, pipe_poly_point, NULL);
    vkDestroyShaderModule(c->dev, vs, NULL);
    vkDestroyShaderModule(c->dev, fs, NULL);
    vkDestroyPipelineLayout(c->dev, pl, NULL);
    destroy_img(c, &rt);
    printf("  [PASS] Test 3: Points (PointSize/PointCoord), wide Lines, PolygonMode (LINE/POINT) & PrimitiveRestart\n");
    return 0;
}

// ============================================================================
// TEST 4: depthClampEnable, depthBias + dynamic SetDepthBias, ClipDistance /
//         CullDistance, FrontFacing / PrimitiveID / HelperInvocation+demote,
//         and dynamic Depth / Stencil states
// ============================================================================
static int test_raster_state_fs_builtins_and_dynamic_ds(const Ctx* c) {
    const uint32_t W = 64, H = 64;
    ImgObj rt = create_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                           VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                           VK_IMAGE_ASPECT_COLOR_BIT);
    ImgObj ds_img = create_img(c, W, H, VK_FORMAT_D24_UNORM_S8_UINT,
                               VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                               VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
    uint8_t px[64 * 64 * 4];

    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo plci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    VK_CHECK(vkCreatePipelineLayout(c->dev, &plci, NULL, &pl));
    VkShaderModule vs = load_shader(c, "pre_deqp_clip_cull.vert");
    VkShaderModule fs = load_shader(c, "pre_deqp_color.frag");
    VkPipelineShaderStageCreateInfo stages[2] = {
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main"},
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main"},
    };
    VkVertexInputBindingDescription vbind = {0, sizeof(ClipCullVert), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vattrs[3] = {
        {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(ClipCullVert, pos)},
        {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(ClipCullVert, col)},
        {2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(ClipCullVert, clip_cull)},
    };
    VkPipelineVertexInputStateCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &vbind,
        .vertexAttributeDescriptionCount = 3, .pVertexAttributeDescriptions = vattrs,
    };
    VkPipelineInputAssemblyStateCreateInfo ia = {.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport vp = {0, 0, (float)W, (float)H, 0.0f, 1.0f};
    VkRect2D sc = {{0, 0}, {W, H}};
    VkPipelineViewportStateCreateInfo vps = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .pViewports = &vp, .scissorCount = 1, .pScissors = &sc};
    VkPipelineColorBlendAttachmentState cba = {.colorWriteMask = 0xF};
    VkPipelineColorBlendStateCreateInfo cb_st = {.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &cba};
    VkPipelineDepthStencilStateCreateInfo ds_st = {.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkDynamicState dyns[10] = {
        VK_DYNAMIC_STATE_DEPTH_BIAS,
        VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_COMPARE_OP,
        VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE,
        VK_DYNAMIC_STATE_STENCIL_OP,
        VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
        VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
        VK_DYNAMIC_STATE_STENCIL_REFERENCE,
    };
    VkPipelineDynamicStateCreateInfo dyn = {.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, .dynamicStateCount = 10, .pDynamicStates = dyns};
    VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
    VkPipelineRenderingCreateInfo rci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = 1, .pColorAttachmentFormats = &fmt,
        .depthAttachmentFormat = VK_FORMAT_D24_UNORM_S8_UINT,
        .stencilAttachmentFormat = VK_FORMAT_D24_UNORM_S8_UINT,
    };

    VkPipelineRasterizationStateCreateInfo rs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE, .lineWidth = 1.0f, .depthClampEnable = VK_FALSE};
    VkGraphicsPipelineCreateInfo gpci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &rci,
        .stageCount = 2, .pStages = stages, .pVertexInputState = &vi,
        .pInputAssemblyState = &ia, .pViewportState = &vps, .pRasterizationState = &rs,
        .pDepthStencilState = &ds_st, .pColorBlendState = &cb_st, .pDynamicState = &dyn, .layout = pl,
    };
    VkPipeline pipe_noclamp = VK_NULL_HANDLE, pipe_clamp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateGraphicsPipelines(c->dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipe_noclamp));
    rs.depthClampEnable = VK_TRUE;
    VK_CHECK(vkCreateGraphicsPipelines(c->dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipe_clamp));

    HostBuf vbo = create_buf(c, sizeof(ClipCullVert) * 32, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    ClipCullVert* v = (ClipCullVert*)vbo.mapped;
    VkCommandBuffer cb = alloc_cb(c, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VkRenderingAttachmentInfo catt = {.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = rt.view, .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE};
    VkRenderingAttachmentInfo datt = {.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = ds_img.view, .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE, .clearValue = {.depthStencil = {1.0f, 0}}};
    VkRenderingInfo ri = {.sType = VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = {{0, 0}, {W, H}}, .layerCount = 1, .colorAttachmentCount = 1, .pColorAttachments = &catt, .pDepthAttachment = &datt, .pStencilAttachment = &datt};
    VkDeviceSize zero = 0;

    // --- 4a: depthClampEnable (quad at z=2.0 > w=1.0) ---
    v[0] = (ClipCullVert){{-0.5f, -0.5f, 2.0f, 1.0f}, {1, 0, 0, 1}, {1, 1}};
    v[1] = (ClipCullVert){{-0.5f,  0.5f, 2.0f, 1.0f}, {1, 0, 0, 1}, {1, 1}};
    v[2] = (ClipCullVert){{ 0.5f,  0.5f, 2.0f, 1.0f}, {1, 0, 0, 1}, {1, 1}};
    // With depthClamp=FALSE -> clipped away!
    VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    vkCmdBeginRendering(cb, &ri);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_noclamp);
    vkCmdBindVertexBuffers(cb, 0, 1, &vbo.buf, &zero);
    vkCmdSetDepthTestEnable(cb, VK_FALSE);
    vkCmdSetDepthWriteEnable(cb, VK_FALSE);
    vkCmdSetStencilTestEnable(cb, VK_FALSE);
    vkCmdSetDepthBiasEnable(cb, VK_FALSE);
    vkCmdDraw(cb, 3, 1, 0, 0);
    vkCmdEndRendering(cb);
    VK_CHECK(vkEndCommandBuffer(cb));
    submit_and_wait(c, cb);
    readback_rgba8(c, &rt, px);
    CHECK_EQ(px[(40 * W + 24) * 4 + 0], 0, "z=2.0 clipped when depthClamp=FALSE");

    // With depthClamp=TRUE -> rendered & depth clamped to 1.0 (passes LESS_OR_EQUAL against clear 1.0)!
    VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    vkCmdBeginRendering(cb, &ri);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_clamp);
    vkCmdBindVertexBuffers(cb, 0, 1, &vbo.buf, &zero);
    vkCmdSetDepthTestEnable(cb, VK_TRUE);
    vkCmdSetDepthWriteEnable(cb, VK_TRUE);
    vkCmdSetDepthCompareOp(cb, VK_COMPARE_OP_LESS_OR_EQUAL);
    vkCmdSetStencilTestEnable(cb, VK_FALSE);
    vkCmdSetDepthBiasEnable(cb, VK_FALSE);
    vkCmdDraw(cb, 3, 1, 0, 0);
    vkCmdEndRendering(cb);
    VK_CHECK(vkEndCommandBuffer(cb));
    submit_and_wait(c, cb);
    readback_rgba8(c, &rt, px);
    CHECK_EQ(px[(40 * W + 24) * 4 + 0], 255, "z=2.0 rendered when depthClamp=TRUE");

    // --- 4b: depthBias + dynamic vkCmdSetDepthBias ---
    // 3 coplanar triangles at z=0.5: green (no bias), red (neg bias -> wins LESS!), blue (pos bias -> fails LESS!)
    v[0] = (ClipCullVert){{-0.5f, -0.5f, 0.5f, 1.0f}, {0, 1, 0, 1}, {1, 1}};
    v[1] = (ClipCullVert){{-0.5f,  0.5f, 0.5f, 1.0f}, {0, 1, 0, 1}, {1, 1}};
    v[2] = (ClipCullVert){{ 0.5f,  0.5f, 0.5f, 1.0f}, {0, 1, 0, 1}, {1, 1}};
    v[3] = (ClipCullVert){{-0.5f, -0.5f, 0.5f, 1.0f}, {1, 0, 0, 1}, {1, 1}};
    v[4] = (ClipCullVert){{-0.5f,  0.5f, 0.5f, 1.0f}, {1, 0, 0, 1}, {1, 1}};
    v[5] = (ClipCullVert){{ 0.5f,  0.5f, 0.5f, 1.0f}, {1, 0, 0, 1}, {1, 1}};
    v[6] = (ClipCullVert){{-0.5f, -0.5f, 0.5f, 1.0f}, {0, 0, 1, 1}, {1, 1}};
    v[7] = (ClipCullVert){{-0.5f,  0.5f, 0.5f, 1.0f}, {0, 0, 1, 1}, {1, 1}};
    v[8] = (ClipCullVert){{ 0.5f,  0.5f, 0.5f, 1.0f}, {0, 0, 1, 1}, {1, 1}};

    VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    vkCmdBeginRendering(cb, &ri);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_noclamp);
    vkCmdBindVertexBuffers(cb, 0, 1, &vbo.buf, &zero);
    vkCmdSetDepthTestEnable(cb, VK_TRUE);
    vkCmdSetDepthWriteEnable(cb, VK_TRUE);
    vkCmdSetDepthCompareOp(cb, VK_COMPARE_OP_LESS);
    vkCmdSetStencilTestEnable(cb, VK_FALSE);
    vkCmdSetDepthBiasEnable(cb, VK_FALSE);
    vkCmdDraw(cb, 3, 1, 0, 0); // green writes z=0.5
    vkCmdSetDepthBiasEnable(cb, VK_TRUE);
    vkCmdSetDepthBias(cb, -16.0f, 0.0f, 0.0f);
    vkCmdDraw(cb, 3, 1, 3, 0); // red with negative bias wins LESS!
    vkCmdSetDepthBias(cb, +16.0f, 0.0f, 0.0f);
    vkCmdDraw(cb, 3, 1, 6, 0); // blue with positive bias fails LESS!
    vkCmdEndRendering(cb);
    VK_CHECK(vkEndCommandBuffer(cb));
    submit_and_wait(c, cb);
    readback_rgba8(c, &rt, px);
    CHECK_EQ(px[(40 * W + 24) * 4 + 0], 255, "depthBias negative won (R=255)");
    CHECK_EQ(px[(40 * W + 24) * 4 + 1], 0, "depthBias green overwritten");
    CHECK_EQ(px[(40 * W + 24) * 4 + 2], 0, "depthBias positive rejected");

    // --- 4c: gl_ClipDistance[0] & gl_CullDistance[0] ---
    // Quad spanning x in [-1, 1] with clip_dist = x (so x < 0 clipped, x >= 0 survives!)
    v[0] = (ClipCullVert){{-1, -1, 0.5f, 1}, {1, 0, 1, 1}, {-1.0f, 1.0f}};
    v[1] = (ClipCullVert){{-1,  1, 0.5f, 1}, {1, 0, 1, 1}, {-1.0f, 1.0f}};
    v[2] = (ClipCullVert){{ 1,  1, 0.5f, 1}, {1, 0, 1, 1}, { 1.0f, 1.0f}};
    v[3] = (ClipCullVert){{-1, -1, 0.5f, 1}, {1, 0, 1, 1}, {-1.0f, 1.0f}};
    v[4] = (ClipCullVert){{ 1,  1, 0.5f, 1}, {1, 0, 1, 1}, { 1.0f, 1.0f}};
    v[5] = (ClipCullVert){{ 1, -1, 0.5f, 1}, {1, 0, 1, 1}, { 1.0f, 1.0f}};
    // Left-side triangle with cull_dist = -1.0 on all 3 verts (must be completely culled!)
    v[6] = (ClipCullVert){{-0.9f, -0.9f, 0.5f, 1}, {0, 1, 0, 1}, {1.0f, -1.0f}};
    v[7] = (ClipCullVert){{-0.9f,  0.9f, 0.5f, 1}, {0, 1, 0, 1}, {1.0f, -1.0f}};
    v[8] = (ClipCullVert){{-0.1f,  0.9f, 0.5f, 1}, {0, 1, 0, 1}, {1.0f, -1.0f}};

    VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    vkCmdBeginRendering(cb, &ri);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_noclamp);
    vkCmdBindVertexBuffers(cb, 0, 1, &vbo.buf, &zero);
    vkCmdSetDepthTestEnable(cb, VK_FALSE);
    vkCmdSetDepthWriteEnable(cb, VK_FALSE);
    vkCmdSetStencilTestEnable(cb, VK_FALSE);
    vkCmdSetDepthBiasEnable(cb, VK_FALSE);
    vkCmdDraw(cb, 9, 1, 0, 0);
    vkCmdEndRendering(cb);
    VK_CHECK(vkEndCommandBuffer(cb));
    submit_and_wait(c, cb);
    readback_rgba8(c, &rt, px);
    CHECK_EQ(px[(32 * W + 16) * 4 + 0], 0, "ClipDistance clipped left half + CullDistance culled green tri");
    CHECK_EQ(px[(32 * W + 16) * 4 + 1], 0, "CullDistance green tri absent");
    CHECK_EQ(px[(32 * W + 48) * 4 + 0], 255, "ClipDistance right half survived");

    // --- 4d: Dynamic Stencil Ops / Masks / Reference ---
    // Draw left half writing stencil=7 (ALWAYS/REPLACE), then fullscreen blue with EQUAL ref=7!
    v[0] = (ClipCullVert){{-1, -1, 0.5f, 1}, {1, 0, 0, 1}, {1, 1}};
    v[1] = (ClipCullVert){{-1,  1, 0.5f, 1}, {1, 0, 0, 1}, {1, 1}};
    v[2] = (ClipCullVert){{ 0,  1, 0.5f, 1}, {1, 0, 0, 1}, {1, 1}};
    v[3] = (ClipCullVert){{-1, -1, 0.5f, 1}, {1, 0, 0, 1}, {1, 1}};
    v[4] = (ClipCullVert){{ 0,  1, 0.5f, 1}, {1, 0, 0, 1}, {1, 1}};
    v[5] = (ClipCullVert){{ 0, -1, 0.5f, 1}, {1, 0, 0, 1}, {1, 1}};
    // Fullscreen blue
    v[6] = (ClipCullVert){{-1, -1, 0.5f, 1}, {0, 0, 1, 1}, {1, 1}};
    v[7] = (ClipCullVert){{-1,  1, 0.5f, 1}, {0, 0, 1, 1}, {1, 1}};
    v[8] = (ClipCullVert){{ 1,  1, 0.5f, 1}, {0, 0, 1, 1}, {1, 1}};
    v[9]  = (ClipCullVert){{-1, -1, 0.5f, 1}, {0, 0, 1, 1}, {1, 1}};
    v[10] = (ClipCullVert){{ 1,  1, 0.5f, 1}, {0, 0, 1, 1}, {1, 1}};
    v[11] = (ClipCullVert){{ 1, -1, 0.5f, 1}, {0, 0, 1, 1}, {1, 1}};

    VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    vkCmdBeginRendering(cb, &ri);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_noclamp);
    vkCmdBindVertexBuffers(cb, 0, 1, &vbo.buf, &zero);
    vkCmdSetDepthTestEnable(cb, VK_FALSE);
    vkCmdSetDepthWriteEnable(cb, VK_FALSE);
    vkCmdSetDepthBiasEnable(cb, VK_FALSE);
    vkCmdSetStencilTestEnable(cb, VK_TRUE);
    vkCmdSetStencilCompareMask(cb, VK_STENCIL_FACE_FRONT_AND_BACK, 0xFF);
    vkCmdSetStencilWriteMask(cb, VK_STENCIL_FACE_FRONT_AND_BACK, 0xFF);
    vkCmdSetStencilReference(cb, VK_STENCIL_FACE_FRONT_AND_BACK, 7);
    vkCmdSetStencilOp(cb, VK_STENCIL_FACE_FRONT_AND_BACK,
                      VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_KEEP,
                      VK_COMPARE_OP_ALWAYS);
    vkCmdDraw(cb, 6, 1, 0, 0); // stamps stencil=7 on left half
    vkCmdSetStencilWriteMask(cb, VK_STENCIL_FACE_FRONT_AND_BACK, 0x00);
    vkCmdSetStencilOp(cb, VK_STENCIL_FACE_FRONT_AND_BACK,
                      VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP,
                      VK_COMPARE_OP_EQUAL);
    vkCmdDraw(cb, 6, 1, 6, 0); // fullscreen blue only passes where stencil==7 (left half!)
    vkCmdEndRendering(cb);
    VK_CHECK(vkEndCommandBuffer(cb));
    submit_and_wait(c, cb);
    readback_rgba8(c, &rt, px);
    CHECK_EQ(px[(32 * W + 16) * 4 + 2], 255, "dynamic stencil left half passed (blue)");
    CHECK_EQ(px[(32 * W + 48) * 4 + 2], 0, "dynamic stencil right half failed (black)");

    // --- 4e: gl_FrontFacing, gl_PrimitiveID, gl_HelperInvocation + demote ---
    {
        HostBuf cnt_buf = create_buf(c, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        VkDescriptorSetLayoutBinding b0 = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL};
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        VkDescriptorSetLayoutCreateInfo dslci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 1, .pBindings = &b0};
        VK_CHECK(vkCreateDescriptorSetLayout(c->dev, &dslci, NULL, &dsl));
        VkDescriptorPoolSize dps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
        VkDescriptorPool dp = VK_NULL_HANDLE;
        VkDescriptorPoolCreateInfo dpci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &dps};
        VK_CHECK(vkCreateDescriptorPool(c->dev, &dpci, NULL, &dp));
        VkDescriptorSet ds = VK_NULL_HANDLE;
        VkDescriptorSetAllocateInfo dsai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl};
        VK_CHECK(vkAllocateDescriptorSets(c->dev, &dsai, &ds));
        VkDescriptorBufferInfo dbi = {cnt_buf.buf, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet wds = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbi};
        vkUpdateDescriptorSets(c->dev, 1, &wds, 0, NULL);

        VkPipelineLayout pl_fs = VK_NULL_HANDLE;
        VkPipelineLayoutCreateInfo plci2 = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dsl};
        VK_CHECK(vkCreatePipelineLayout(c->dev, &plci2, NULL, &pl_fs));
        VkShaderModule fs_b = load_shader(c, "pre_deqp_fs_builtins.frag");
        stages[1].module = fs_b;
        rs.depthClampEnable = VK_FALSE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        gpci.layout = pl_fs;
        gpci.pDynamicState = NULL;
        gpci.pDepthStencilState = NULL;
        VkPipelineRenderingCreateInfo rci2 = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, .colorAttachmentCount = 1, .pColorAttachmentFormats = &fmt};
        gpci.pNext = &rci2;
        VkPipeline pipe_fs = VK_NULL_HANDLE;
        VK_CHECK(vkCreateGraphicsPipelines(c->dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipe_fs));

        // Prim 0: CCW (front-facing) in x=[0..32], y=[0..32] -> left half x<16 gets demoted!
        // Note: in Vulkan screen space (y-down), CCW in screen coords has negative signed area -> front-facing!
        // Let's use explicit exact screen coords:
        //  (0,0)->(-1,-1), (32,0)->(0,-1), (0,32)->(-1,0):
        //  In screen space: v0=(0,0), v1=(0,32), v2=(32,0) -> (v1-v0)x(v2-v0) = (0,32)x(32,0) = -1024 < 0 (CCW = FrontFacing!)
        // Prim 1: CW (back-facing) in x=[32..64], y=[0..32]:
        //  v3=(32,0)->(0,-1), v4=(64,0)->(1,-1), v5=(32,32)->(0,0) -> (32,0)x(0,32) = +1024 > 0 (CW = BackFacing!)
        v[0] = (ClipCullVert){{-1, -1, 0.5f, 1}, {0, 0, 1, 1}, {1, 1}};
        v[1] = (ClipCullVert){{-1,  0, 0.5f, 1}, {0, 0, 1, 1}, {1, 1}};
        v[2] = (ClipCullVert){{ 0, -1, 0.5f, 1}, {0, 0, 1, 1}, {1, 1}};
        v[3] = (ClipCullVert){{ 0, -1, 0.5f, 1}, {0, 0, 1, 1}, {1, 1}};
        v[4] = (ClipCullVert){{ 1, -1, 0.5f, 1}, {0, 0, 1, 1}, {1, 1}};
        v[5] = (ClipCullVert){{ 0,  0, 0.5f, 1}, {0, 0, 1, 1}, {1, 1}};

        VkRenderingInfo ri2 = {.sType = VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = {{0, 0}, {W, H}}, .layerCount = 1, .colorAttachmentCount = 1, .pColorAttachments = &catt};
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));
        vkCmdBeginRendering(cb, &ri2);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_fs);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl_fs, 0, 1, &ds, 0, NULL);
        vkCmdBindVertexBuffers(cb, 0, 1, &vbo.buf, &zero);
        vkCmdDraw(cb, 6, 1, 0, 0);
        vkCmdEndRendering(cb);
        VK_CHECK(vkEndCommandBuffer(cb));
        submit_and_wait(c, cb);
        readback_rgba8(c, &rt, px);

        // Prim 0 pixel (4, 4) had x < 16 -> demoted (must remain cleared 0!)
        CHECK_EQ(px[(4 * W + 4) * 4 + 3], 0, "demote x<16 cleared");
        // Prim 0 pixel (20, 4) has x >= 16 -> FrontFacing=1 (R=255), PrimID=0 -> G=0.25*255~64
        CHECK_EQ(px[(4 * W + 20) * 4 + 0], 255, "Prim0 FrontFacing=TRUE");
        CHECK_NEAR_U8(px[(4 * W + 20) * 4 + 1], 64, 2, "Prim0 PrimitiveID=0");
        // Prim 1 pixel (36, 4) -> FrontFacing=0 (R=0), PrimID=1 -> G=0.5*255~128
        CHECK_EQ(px[(4 * W + 36) * 4 + 0], 0, "Prim1 FrontFacing=FALSE");
        CHECK_NEAR_U8(px[(4 * W + 36) * 4 + 1], 128, 2, "Prim1 PrimitiveID=1");

        // Count how many pixels actually rendered non-zero alpha -> must EXACTLY match BOTH SSBO counters!
        uint32_t rendered_px = 0;
        for (uint32_t i = 0; i < W * H; ++i) {
            if (px[i * 4 + 3] != 0) rendered_px++;
        }
        const uint32_t* cnts = (const uint32_t*)cnt_buf.mapped;
        CHECK_TRUE(rendered_px > 400, "FS builtins rendered pixels > 400");
        CHECK_EQ(cnts[0], rendered_px, "non_helper_cnt == exact rendered pixels");
        CHECK_EQ(cnts[1], rendered_px, "post_demote_uncond_cnt == exact rendered pixels (zero helper/demote leak!)");

        vkDestroyPipeline(c->dev, pipe_fs, NULL);
        vkDestroyShaderModule(c->dev, fs_b, NULL);
        vkDestroyPipelineLayout(c->dev, pl_fs, NULL);
        vkDestroyDescriptorPool(c->dev, dp, NULL);
        vkDestroyDescriptorSetLayout(c->dev, dsl, NULL);
        destroy_buf(c, &cnt_buf);
    }

    destroy_buf(c, &vbo);
    vkFreeCommandBuffers(c->dev, c->pool, 1, &cb);
    vkDestroyPipeline(c->dev, pipe_noclamp, NULL);
    vkDestroyPipeline(c->dev, pipe_clamp, NULL);
    vkDestroyShaderModule(c->dev, vs, NULL);
    vkDestroyShaderModule(c->dev, fs, NULL);
    vkDestroyPipelineLayout(c->dev, pl, NULL);
    destroy_img(c, &ds_img);
    destroy_img(c, &rt);
    printf("  [PASS] Test 4: depthClamp, depthBias, Clip/CullDistance, FrontFacing/PrimID/HelperInvocation+demote & dynamic D/S\n");
    return 0;
}

// ============================================================================
// TEST 5: Multi-Subpass RenderPass & RenderPass2 + subpassLoad Input Attachment
// ============================================================================
static int test_multi_subpass_and_input_attachment(const Ctx* c) {
    const uint32_t W = 64, H = 64;
    ImgObj att0 = create_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                             VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT,
                             VK_IMAGE_ASPECT_COLOR_BIT);
    ImgObj att1 = create_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                             VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                             VK_IMAGE_ASPECT_COLOR_BIT);

    // Build BOTH a RenderPass (v1) and RenderPass2 (v2) with 2 subpasses!
    VkAttachmentDescription atts[2] = {
        {.format = VK_FORMAT_R8G8B8A8_UNORM, .samples = VK_SAMPLE_COUNT_1_BIT, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED, .finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {.format = VK_FORMAT_R8G8B8A8_UNORM, .samples = VK_SAMPLE_COUNT_1_BIT, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED, .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
    };
    VkAttachmentReference sp0_col = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference sp1_in  = {0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkAttachmentReference sp1_col = {1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sps[2] = {
        {.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS, .colorAttachmentCount = 1, .pColorAttachments = &sp0_col},
        {.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS, .inputAttachmentCount = 1, .pInputAttachments = &sp1_in, .colorAttachmentCount = 1, .pColorAttachments = &sp1_col},
    };
    VkSubpassDependency dep = {
        .srcSubpass = 0, .dstSubpass = 1,
        .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT,
    };
    VkRenderPass rp1 = VK_NULL_HANDLE;
    VkRenderPassCreateInfo rpci = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .attachmentCount = 2, .pAttachments = atts,
        .subpassCount = 2, .pSubpasses = sps,
        .dependencyCount = 1, .pDependencies = &dep,
    };
    VK_CHECK(vkCreateRenderPass(c->dev, &rpci, NULL, &rp1));

    VkAttachmentDescription2 atts2[2] = {
        {.sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2, .format = VK_FORMAT_R8G8B8A8_UNORM, .samples = VK_SAMPLE_COUNT_1_BIT, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE},
        {.sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2, .format = VK_FORMAT_R8G8B8A8_UNORM, .samples = VK_SAMPLE_COUNT_1_BIT, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE},
    };
    VkAttachmentReference2 sp0_col2 = {.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, .attachment = 0, .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference2 sp1_in2  = {.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, .attachment = 0, .layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT};
    VkAttachmentReference2 sp1_col2 = {.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, .attachment = 1, .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription2 sps2[2] = {
        {.sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2, .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS, .colorAttachmentCount = 1, .pColorAttachments = &sp0_col2},
        {.sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2, .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS, .inputAttachmentCount = 1, .pInputAttachments = &sp1_in2, .colorAttachmentCount = 1, .pColorAttachments = &sp1_col2},
    };
    VkRenderPass rp2 = VK_NULL_HANDLE;
    VkRenderPassCreateInfo2 rpci2 = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2,
        .attachmentCount = 2, .pAttachments = atts2,
        .subpassCount = 2, .pSubpasses = sps2,
    };
    VK_CHECK(vkCreateRenderPass2(c->dev, &rpci2, NULL, &rp2));

    VkImageView fb_views[2] = {att0.view, att1.view};
    VkFramebuffer fb = VK_NULL_HANDLE;
    VkFramebufferCreateInfo fbci = {
        .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        .renderPass = rp1, .attachmentCount = 2, .pAttachments = fb_views,
        .width = W, .height = H, .layers = 1,
    };
    VK_CHECK(vkCreateFramebuffer(c->dev, &fbci, NULL, &fb));

    // Descriptor set binding att0 as INPUT_ATTACHMENT
    VkDescriptorSetLayoutBinding b0 = {0, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL};
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayoutCreateInfo dslci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 1, .pBindings = &b0};
    VK_CHECK(vkCreateDescriptorSetLayout(c->dev, &dslci, NULL, &dsl));
    VkDescriptorPoolSize dps = {VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1};
    VkDescriptorPool dp = VK_NULL_HANDLE;
    VkDescriptorPoolCreateInfo dpci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &dps};
    VK_CHECK(vkCreateDescriptorPool(c->dev, &dpci, NULL, &dp));
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo dsai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl};
    VK_CHECK(vkAllocateDescriptorSets(c->dev, &dsai, &ds));
    VkDescriptorImageInfo dii = {.imageView = att0.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet wds = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, .pImageInfo = &dii};
    vkUpdateDescriptorSets(c->dev, 1, &wds, 0, NULL);

    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo plci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dsl};
    VK_CHECK(vkCreatePipelineLayout(c->dev, &plci, NULL, &pl));

    VkShaderModule vs = load_shader(c, "pre_deqp_clip_cull.vert");
    VkShaderModule fs0 = load_shader(c, "pre_deqp_color.frag");
    VkShaderModule fs1 = load_shader(c, "pre_deqp_subpass1.frag");
    VkPipelineShaderStageCreateInfo stages[2] = {
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main"},
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs0, .pName = "main"},
    };
    VkVertexInputBindingDescription vbind = {0, sizeof(ClipCullVert), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vattrs[3] = {
        {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(ClipCullVert, pos)},
        {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(ClipCullVert, col)},
        {2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(ClipCullVert, clip_cull)},
    };
    VkPipelineVertexInputStateCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &vbind,
        .vertexAttributeDescriptionCount = 3, .pVertexAttributeDescriptions = vattrs,
    };
    VkPipelineInputAssemblyStateCreateInfo ia = {.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport vp = {0, 0, (float)W, (float)H, 0.0f, 1.0f};
    VkRect2D sc = {{0, 0}, {W, H}};
    VkPipelineViewportStateCreateInfo vps = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .pViewports = &vp, .scissorCount = 1, .pScissors = &sc};
    VkPipelineRasterizationStateCreateInfo rs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE, .lineWidth = 1.0f};
    VkPipelineColorBlendAttachmentState cba = {.colorWriteMask = 0xF};
    VkPipelineColorBlendStateCreateInfo cb_st = {.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &cba};
    VkGraphicsPipelineCreateInfo gpci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2, .pStages = stages, .pVertexInputState = &vi,
        .pInputAssemblyState = &ia, .pViewportState = &vps, .pRasterizationState = &rs,
        .pColorBlendState = &cb_st, .layout = pl, .renderPass = rp1, .subpass = 0,
    };
    VkPipeline pipe0 = VK_NULL_HANDLE, pipe1 = VK_NULL_HANDLE;
    VK_CHECK(vkCreateGraphicsPipelines(c->dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipe0));
    stages[1].module = fs1;
    gpci.subpass = 1;
    VK_CHECK(vkCreateGraphicsPipelines(c->dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipe1));

    HostBuf vbo = create_buf(c, sizeof(ClipCullVert) * 6, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    ClipCullVert* v = (ClipCullVert*)vbo.mapped;
    // Fullscreen quad: left=(R=0.8, G=0.2), right=(R=0.2, G=0.8)
    v[0] = (ClipCullVert){{-1, -1, 0.5f, 1}, {0.8f, 0.2f, 0, 1}, {1, 1}};
    v[1] = (ClipCullVert){{-1,  1, 0.5f, 1}, {0.8f, 0.2f, 0, 1}, {1, 1}};
    v[2] = (ClipCullVert){{ 1,  1, 0.5f, 1}, {0.2f, 0.8f, 0, 1}, {1, 1}};
    v[3] = (ClipCullVert){{-1, -1, 0.5f, 1}, {0.8f, 0.2f, 0, 1}, {1, 1}};
    v[4] = (ClipCullVert){{ 1,  1, 0.5f, 1}, {0.2f, 0.8f, 0, 1}, {1, 1}};
    v[5] = (ClipCullVert){{ 1, -1, 0.5f, 1}, {0.2f, 0.8f, 0, 1}, {1, 1}};

    VkCommandBuffer cb = alloc_cb(c, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VkClearValue clears[2] = {{{.float32 = {0, 0, 0, 1}}}, {{.float32 = {0, 0, 0, 1}}}};
    VkDeviceSize zero = 0;
    uint8_t px[64 * 64 * 4];

    // Run twice: pass 0 uses v1 CmdBeginRenderPass/CmdNextSubpass, pass 1 uses v2 CmdBeginRenderPass2/CmdNextSubpass2!
    for (int ver = 0; ver < 2; ++ver) {
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));
        VkRenderPassBeginInfo rpbi = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = (ver == 0) ? rp1 : rp2,
            .framebuffer = fb,
            .renderArea = {{0, 0}, {W, H}},
            .clearValueCount = 2, .pClearValues = clears,
        };
        if (ver == 0) {
            vkCmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        } else {
            VkSubpassBeginInfo sbi = {.sType = VK_STRUCTURE_TYPE_SUBPASS_BEGIN_INFO, .contents = VK_SUBPASS_CONTENTS_INLINE};
            vkCmdBeginRenderPass2(cb, &rpbi, &sbi);
        }
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe0);
        vkCmdBindVertexBuffers(cb, 0, 1, &vbo.buf, &zero);
        vkCmdDraw(cb, 6, 1, 0, 0);

        if (ver == 0) {
            vkCmdNextSubpass(cb, VK_SUBPASS_CONTENTS_INLINE);
        } else {
            VkSubpassBeginInfo sbi = {.sType = VK_STRUCTURE_TYPE_SUBPASS_BEGIN_INFO, .contents = VK_SUBPASS_CONTENTS_INLINE};
            VkSubpassEndInfo sei = {.sType = VK_STRUCTURE_TYPE_SUBPASS_END_INFO};
            vkCmdNextSubpass2(cb, &sbi, &sei);
        }
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe1);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds, 0, NULL);
        vkCmdBindVertexBuffers(cb, 0, 1, &vbo.buf, &zero);
        vkCmdDraw(cb, 6, 1, 0, 0);

        if (ver == 0) {
            vkCmdEndRenderPass(cb);
        } else {
            VkSubpassEndInfo sei = {.sType = VK_STRUCTURE_TYPE_SUBPASS_END_INFO};
            vkCmdEndRenderPass2(cb, &sei);
        }
        VK_CHECK(vkEndCommandBuffer(cb));
        submit_and_wait(c, cb);

        readback_rgba8(c, &att1, px);
        // At x=0 (left edge): att0 had R~0.8, G~0.2 -> subpassLoad outputs (1-R, 1-G, 0.25) ~ (51, 204, 64)
        CHECK_NEAR_U8(px[(32 * W + 1) * 4 + 0], 54, 6, "subpassLoad left R");
        CHECK_NEAR_U8(px[(32 * W + 1) * 4 + 1], 201, 6, "subpassLoad left G");
        CHECK_NEAR_U8(px[(32 * W + 1) * 4 + 2], 64, 2, "subpassLoad left B");
        // At x=62 (right edge): att0 had R~0.2, G~0.8 -> subpassLoad outputs ~ (201, 54, 64)
        CHECK_NEAR_U8(px[(32 * W + 62) * 4 + 0], 201, 6, "subpassLoad right R");
        CHECK_NEAR_U8(px[(32 * W + 62) * 4 + 1], 54, 6, "subpassLoad right G");
    }

    vkFreeCommandBuffers(c->dev, c->pool, 1, &cb);
    destroy_buf(c, &vbo);
    vkDestroyPipeline(c->dev, pipe0, NULL);
    vkDestroyPipeline(c->dev, pipe1, NULL);
    vkDestroyShaderModule(c->dev, vs, NULL);
    vkDestroyShaderModule(c->dev, fs0, NULL);
    vkDestroyShaderModule(c->dev, fs1, NULL);
    vkDestroyPipelineLayout(c->dev, pl, NULL);
    vkDestroyDescriptorPool(c->dev, dp, NULL);
    vkDestroyDescriptorSetLayout(c->dev, dsl, NULL);
    vkDestroyFramebuffer(c->dev, fb, NULL);
    vkDestroyRenderPass(c->dev, rp1, NULL);
    vkDestroyRenderPass(c->dev, rp2, NULL);
    destroy_img(c, &att0);
    destroy_img(c, &att1);
    printf("  [PASS] Test 5: Multi-subpass RenderPass/RenderPass2 & subpassLoad input attachment\n");
    return 0;
}

// ============================================================================
// TEST 6: Storage Image Atomics, 64-Bit SSBO/LDS Atomics & Descriptor Arrays
// ============================================================================
typedef struct {
    uint64_t ssbo_sum64;
    uint64_t lds_sum64[4];
    uint32_t arr_static_buf;
    uint32_t arr_dyn_buf[4];
    uint32_t _pad0;
    float arr_static_tex[4];
    float arr_dyn_tex[4][4];
} AtomicsArraysOut;

static int test_atomics_64bit_and_descriptor_arrays(const Ctx* c) {
    ImgObj atomic_img = create_img(c, 4, 4, VK_FORMAT_R32_UINT,
                                   VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                   VK_IMAGE_ASPECT_COLOR_BIT);
    uint32_t init_img[16] = {0};
    init_img[0] = 10u;       // (0,0) starts at 10 -> + 64*3 = 202
    init_img[1] = 0x1234u;   // (1,0) CompSwap(0x1234, 0xCAFE) -> 0xCAFE
    upload_img(c, &atomic_img, init_img, sizeof(init_img));

    HostBuf out_buf = create_buf(c, sizeof(AtomicsArraysOut), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    HostBuf arr_bufs[4];
    for (uint32_t i = 0; i < 4; ++i) {
        arr_bufs[i] = create_buf(c, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        *(uint32_t*)arr_bufs[i].mapped = 0x1000u + i * 0x111u;
    }

    ImgObj arr_tex[4];
    const uint8_t tex_colors[4][4] = {
        {255, 0, 0, 255},
        {0, 255, 0, 255},
        {0, 0, 255, 255},
        {255, 255, 0, 255},
    };
    for (uint32_t i = 0; i < 4; ++i) {
        arr_tex[i] = create_img(c, 2, 2, VK_FORMAT_R8G8B8A8_UNORM,
                                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                VK_IMAGE_ASPECT_COLOR_BIT);
        uint8_t data[16];
        for (int p = 0; p < 4; ++p) memcpy(data + p * 4, tex_colors[i], 4);
        upload_img(c, &arr_tex[i], data, sizeof(data));
    }

    VkSampler samp = VK_NULL_HANDLE;
    VkSamplerCreateInfo sci = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_NEAREST, .minFilter = VK_FILTER_NEAREST};
    VK_CHECK(vkCreateSampler(c->dev, &sci, NULL, &samp));

    VkDescriptorSetLayoutBinding bindings[4] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
    };
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayoutCreateInfo dslci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 4, .pBindings = bindings};
    VK_CHECK(vkCreateDescriptorSetLayout(c->dev, &dslci, NULL, &dsl));

    VkDescriptorPoolSize sizes[3] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4},
    };
    VkDescriptorPool dp = VK_NULL_HANDLE;
    VkDescriptorPoolCreateInfo dpci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 3, .pPoolSizes = sizes};
    VK_CHECK(vkCreateDescriptorPool(c->dev, &dpci, NULL, &dp));
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo dsai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl};
    VK_CHECK(vkAllocateDescriptorSets(c->dev, &dsai, &ds));

    VkDescriptorImageInfo atomic_ii = {.imageView = atomic_img.view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorBufferInfo out_bi = {out_buf.buf, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo arr_bi[4];
    VkDescriptorImageInfo arr_ii[4];
    for (int i = 0; i < 4; ++i) {
        arr_bi[i] = (VkDescriptorBufferInfo){arr_bufs[i].buf, 0, VK_WHOLE_SIZE};
        arr_ii[i] = (VkDescriptorImageInfo){samp, arr_tex[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    }
    VkWriteDescriptorSet writes[4] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &atomic_ii},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &out_bi},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = 4, .descriptorCount = 4, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = arr_bi},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = 8, .descriptorCount = 4, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = arr_ii},
    };
    vkUpdateDescriptorSets(c->dev, 4, writes, 0, NULL);

    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo plci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dsl};
    VK_CHECK(vkCreatePipelineLayout(c->dev, &plci, NULL, &pl));
    VkShaderModule cs = load_shader(c, "pre_deqp_atomics_arrays.comp");
    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = cs, .pName = "main"},
        .layout = pl,
    };
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(c->dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe));

    VkCommandBuffer cb = alloc_cb(c, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
    vkCmdDispatch(cb, 4, 1, 1); // 4 workgroups × 16 lanes = 64 invocations
    VK_CHECK(vkEndCommandBuffer(cb));
    submit_and_wait(c, cb);

    // Verify storage image atomics
    uint32_t rb_img[16] = {0};
    readback_rgba8(c, &atomic_img, (uint8_t*)rb_img);
    CHECK_EQ(rb_img[0], 10u + 64u * 3u, "imageAtomicAdd (0,0) == 202");
    CHECK_EQ(rb_img[1], 0xCAFEu, "imageAtomicCompSwap (1,0) == 0xCAFE");

    // Verify 64-bit SSBO & LDS atomics + descriptor arrays!
    const AtomicsArraysOut* out = (const AtomicsArraysOut*)out_buf.mapped;
    CHECK_EQ(out->ssbo_sum64, 64ULL * 0x0000000100000001ULL, "64-bit SSBO atomicAdd");
    for (uint64_t wg = 0; wg < 4; ++wg) {
        CHECK_EQ(out->lds_sum64[wg], 16ULL * (wg + 1ULL) * 0x0000000100000002ULL, "64-bit LDS atomicAdd");
        CHECK_EQ(out->arr_dyn_buf[wg], 0x1000u + (uint32_t)wg * 0x111u, "dynamic SSBO descriptor array");
        CHECK_NEAR_F(out->arr_dyn_tex[wg][0], tex_colors[wg][0] / 255.0f, 1e-2f, "dynamic sampler2D array R");
        CHECK_NEAR_F(out->arr_dyn_tex[wg][1], tex_colors[wg][1] / 255.0f, 1e-2f, "dynamic sampler2D array G");
        CHECK_NEAR_F(out->arr_dyn_tex[wg][2], tex_colors[wg][2] / 255.0f, 1e-2f, "dynamic sampler2D array B");
    }
    CHECK_EQ(out->arr_static_buf, 0x1222u, "static SSBO descriptor array [2]");
    CHECK_NEAR_F(out->arr_static_tex[0], 1.0f, 1e-2f, "static sampler2D array [3] R");
    CHECK_NEAR_F(out->arr_static_tex[1], 1.0f, 1e-2f, "static sampler2D array [3] G");
    CHECK_NEAR_F(out->arr_static_tex[2], 0.0f, 1e-2f, "static sampler2D array [3] B");

    vkFreeCommandBuffers(c->dev, c->pool, 1, &cb);
    vkDestroyPipeline(c->dev, pipe, NULL);
    vkDestroyShaderModule(c->dev, cs, NULL);
    vkDestroyPipelineLayout(c->dev, pl, NULL);
    vkDestroyDescriptorPool(c->dev, dp, NULL);
    vkDestroyDescriptorSetLayout(c->dev, dsl, NULL);
    vkDestroySampler(c->dev, samp, NULL);
    for (int i = 0; i < 4; ++i) {
        destroy_img(c, &arr_tex[i]);
        destroy_buf(c, &arr_bufs[i]);
    }
    destroy_buf(c, &out_buf);
    destroy_img(c, &atomic_img);
    printf("  [PASS] Test 6: Storage image atomics, 64-bit SSBO/LDS atomics & static/dynamic descriptor arrays\n");
    return 0;
}

// ============================================================================
// TEST 7: Secondary CBs (vkCmdExecuteCommands), Query Pools (OCCLUSION &
//         TIMESTAMP + CopyQueryPoolResults + host ResetQueryPool) & Events
// ============================================================================
static int test_secondary_cbs_queries_and_events(const Ctx* c) {
    const uint32_t W = 64, H = 64;
    ImgObj rt = create_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                           VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                           VK_IMAGE_ASPECT_COLOR_BIT);
    ImgObj ds_img = create_img(c, W, H, VK_FORMAT_D32_SFLOAT,
                               VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                               VK_IMAGE_ASPECT_DEPTH_BIT);

    VkAttachmentDescription atts[2] = {
        {.format = VK_FORMAT_R8G8B8A8_UNORM, .samples = VK_SAMPLE_COUNT_1_BIT, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE},
        {.format = VK_FORMAT_D32_SFLOAT, .samples = VK_SAMPLE_COUNT_1_BIT, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE},
    };
    VkAttachmentReference col_ref = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference dep_ref = {1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sp = {.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS, .colorAttachmentCount = 1, .pColorAttachments = &col_ref, .pDepthStencilAttachment = &dep_ref};
    VkRenderPass rp = VK_NULL_HANDLE;
    VkRenderPassCreateInfo rpci = {.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, .attachmentCount = 2, .pAttachments = atts, .subpassCount = 1, .pSubpasses = &sp};
    VK_CHECK(vkCreateRenderPass(c->dev, &rpci, NULL, &rp));

    VkImageView fb_views[2] = {rt.view, ds_img.view};
    VkFramebuffer fb = VK_NULL_HANDLE;
    VkFramebufferCreateInfo fbci = {.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, .renderPass = rp, .attachmentCount = 2, .pAttachments = fb_views, .width = W, .height = H, .layers = 1};
    VK_CHECK(vkCreateFramebuffer(c->dev, &fbci, NULL, &fb));

    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo plci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    VK_CHECK(vkCreatePipelineLayout(c->dev, &plci, NULL, &pl));
    VkShaderModule vs = load_shader(c, "pre_deqp_clip_cull.vert");
    VkShaderModule fs = load_shader(c, "pre_deqp_color.frag");
    VkPipelineShaderStageCreateInfo stages[2] = {
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main"},
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main"},
    };
    VkVertexInputBindingDescription vbind = {0, sizeof(ClipCullVert), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vattrs[3] = {
        {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(ClipCullVert, pos)},
        {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(ClipCullVert, col)},
        {2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(ClipCullVert, clip_cull)},
    };
    VkPipelineVertexInputStateCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &vbind,
        .vertexAttributeDescriptionCount = 3, .pVertexAttributeDescriptions = vattrs,
    };
    VkPipelineInputAssemblyStateCreateInfo ia = {.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport vp = {0, 0, (float)W, (float)H, 0.0f, 1.0f};
    VkRect2D sc = {{0, 0}, {W, H}};
    VkPipelineViewportStateCreateInfo vps = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .pViewports = &vp, .scissorCount = 1, .pScissors = &sc};
    VkPipelineRasterizationStateCreateInfo rs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE, .lineWidth = 1.0f};
    VkPipelineDepthStencilStateCreateInfo ds_st = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_TRUE, .depthWriteEnable = VK_TRUE, .depthCompareOp = VK_COMPARE_OP_LESS,
    };
    VkPipelineColorBlendAttachmentState cba = {.colorWriteMask = 0xF};
    VkPipelineColorBlendStateCreateInfo cb_st = {.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &cba};
    VkGraphicsPipelineCreateInfo gpci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2, .pStages = stages, .pVertexInputState = &vi,
        .pInputAssemblyState = &ia, .pViewportState = &vps, .pRasterizationState = &rs,
        .pDepthStencilState = &ds_st, .pColorBlendState = &cb_st, .layout = pl, .renderPass = rp, .subpass = 0,
    };
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateGraphicsPipelines(c->dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipe));

    // Exact 16×16 red quad at x=[16..32), y=[16..32), z=0.25 -> exact 256 passing pixels!
    // Exact 16×16 blue quad at same region, z=0.75 -> occluded behind red -> exact 0 passing pixels!
    // Exact 16×16 green quad at x=[32..48), y=[16..32), z=0.5 -> drawn by secondary CB #2!
    HostBuf vbo = create_buf(c, sizeof(ClipCullVert) * 18, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    ClipCullVert* v = (ClipCullVert*)vbo.mapped;
    // Quad 0: x=[-0.5..0.0], y=[-0.5..0.0] -> 16×16 px, z=0.25, RED
    v[0] = (ClipCullVert){{-0.5f, -0.5f, 0.25f, 1}, {1, 0, 0, 1}, {1, 1}};
    v[1] = (ClipCullVert){{-0.5f,  0.0f, 0.25f, 1}, {1, 0, 0, 1}, {1, 1}};
    v[2] = (ClipCullVert){{ 0.0f,  0.0f, 0.25f, 1}, {1, 0, 0, 1}, {1, 1}};
    v[3] = (ClipCullVert){{-0.5f, -0.5f, 0.25f, 1}, {1, 0, 0, 1}, {1, 1}};
    v[4] = (ClipCullVert){{ 0.0f,  0.0f, 0.25f, 1}, {1, 0, 0, 1}, {1, 1}};
    v[5] = (ClipCullVert){{ 0.0f, -0.5f, 0.25f, 1}, {1, 0, 0, 1}, {1, 1}};
    // Quad 1: same rect, z=0.75 (occluded!), BLUE
    for (int i = 0; i < 6; ++i) {
        v[6 + i] = v[i];
        v[6 + i].pos[2] = 0.75f;
        v[6 + i].col[0] = 0; v[6 + i].col[2] = 1;
    }
    // Quad 2: x=[0.0..0.5], y=[-0.5..0.0] -> 16×16 px, z=0.5, GREEN
    v[12] = (ClipCullVert){{0.0f, -0.5f, 0.5f, 1}, {0, 1, 0, 1}, {1, 1}};
    v[13] = (ClipCullVert){{0.0f,  0.0f, 0.5f, 1}, {0, 1, 0, 1}, {1, 1}};
    v[14] = (ClipCullVert){{0.5f,  0.0f, 0.5f, 1}, {0, 1, 0, 1}, {1, 1}};
    v[15] = (ClipCullVert){{0.0f, -0.5f, 0.5f, 1}, {0, 1, 0, 1}, {1, 1}};
    v[16] = (ClipCullVert){{0.5f,  0.0f, 0.5f, 1}, {0, 1, 0, 1}, {1, 1}};
    v[17] = (ClipCullVert){{0.5f, -0.5f, 0.5f, 1}, {0, 1, 0, 1}, {1, 1}};

    // Query pools: Occlusion (2) + Timestamp (2)
    VkQueryPool occ_qp = VK_NULL_HANDLE, ts_qp = VK_NULL_HANDLE;
    VkQueryPoolCreateInfo qpci = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_OCCLUSION, .queryCount = 2};
    VK_CHECK(vkCreateQueryPool(c->dev, &qpci, NULL, &occ_qp));
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    VK_CHECK(vkCreateQueryPool(c->dev, &qpci, NULL, &ts_qp));
    HostBuf qcopy_buf = create_buf(c, 64, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

    // Record 2 secondary command buffers!
    VkCommandBuffer sec0 = alloc_cb(c, VK_COMMAND_BUFFER_LEVEL_SECONDARY);
    VkCommandBuffer sec1 = alloc_cb(c, VK_COMMAND_BUFFER_LEVEL_SECONDARY);
    VkCommandBufferInheritanceInfo inh = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
        .renderPass = rp, .subpass = 0, .framebuffer = fb,
    };
    VkCommandBufferBeginInfo sbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT,
        .pInheritanceInfo = &inh,
    };
    VkDeviceSize zero = 0;

    // sec0 draws Quad 0 (visible 256px) wrapped in occlusion query 0, then Quad 1 (occluded 0px) in query 1!
    VK_CHECK(vkBeginCommandBuffer(sec0, &sbi));
    vkCmdBindPipeline(sec0, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindVertexBuffers(sec0, 0, 1, &vbo.buf, &zero);
    vkCmdBeginQuery(sec0, occ_qp, 0, VK_QUERY_CONTROL_PRECISE_BIT);
    vkCmdDraw(sec0, 6, 1, 0, 0);
    vkCmdEndQuery(sec0, occ_qp, 0);
    vkCmdBeginQuery(sec0, occ_qp, 1, VK_QUERY_CONTROL_PRECISE_BIT);
    vkCmdDraw(sec0, 6, 1, 6, 0);
    vkCmdEndQuery(sec0, occ_qp, 1);
    VK_CHECK(vkEndCommandBuffer(sec0));

    // sec1 draws Quad 2 (green) to right quadrant!
    VK_CHECK(vkBeginCommandBuffer(sec1, &sbi));
    vkCmdBindPipeline(sec1, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindVertexBuffers(sec1, 0, 1, &vbo.buf, &zero);
    vkCmdDraw(sec1, 6, 1, 12, 0);
    VK_CHECK(vkEndCommandBuffer(sec1));

    // Primary CB executes timestamps + RenderPass(SECONDARY) + vkCmdExecuteCommands + CopyQueryPoolResults!
    VkCommandBuffer pri = alloc_cb(c, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
    VkCommandBufferBeginInfo pbi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VkClearValue clears[2] = {{{.float32 = {0, 0, 0, 1}}}, {.depthStencil = {1.0f, 0}}};
    VkRenderPassBeginInfo rpbi = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = rp, .framebuffer = fb, .renderArea = {{0, 0}, {W, H}},
        .clearValueCount = 2, .pClearValues = clears,
    };
    VK_CHECK(vkBeginCommandBuffer(pri, &pbi));
    vkCmdResetQueryPool(pri, occ_qp, 0, 2);
    vkCmdResetQueryPool(pri, ts_qp, 0, 2);
    vkCmdWriteTimestamp(pri, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ts_qp, 0);
    vkCmdBeginRenderPass(pri, &rpbi, VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
    VkCommandBuffer secs[2] = {sec0, sec1};
    vkCmdExecuteCommands(pri, 2, secs);
    vkCmdEndRenderPass(pri);
    vkCmdWriteTimestamp2(pri, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, ts_qp, 1);
    vkCmdCopyQueryPoolResults(pri, occ_qp, 0, 2, qcopy_buf.buf, 0, 16,
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    vkCmdCopyQueryPoolResults(pri, ts_qp, 0, 2, qcopy_buf.buf, 32, 8,
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    VK_CHECK(vkEndCommandBuffer(pri));
    submit_and_wait(c, pri);

    // Verify secondary CB pixels!
    uint8_t px[64 * 64 * 4];
    readback_rgba8(c, &rt, px);
    CHECK_EQ(px[(24 * W + 24) * 4 + 0], 255, "sec0 red quad rendered");
    CHECK_EQ(px[(24 * W + 24) * 4 + 2], 0, "sec0 occluded blue did not overwrite red");
    CHECK_EQ(px[(24 * W + 40) * 4 + 1], 255, "sec1 green quad rendered");

    // Verify exact occlusion query results via BOTH host GetQueryPoolResults & CopyQueryPoolResults!
    uint64_t occ_host[4] = {0};
    VK_CHECK(vkGetQueryPoolResults(c->dev, occ_qp, 0, 2, sizeof(occ_host), occ_host, 16,
                                   VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT));
    CHECK_EQ(occ_host[0], 256u, "occlusion q0 exact 256 samples");
    CHECK_EQ(occ_host[1], 1u, "occlusion q0 available");
    CHECK_EQ(occ_host[2], 0u, "occlusion q1 exact 0 samples (depth-occluded)");
    CHECK_EQ(occ_host[3], 1u, "occlusion q1 available");

    const uint64_t* qcopied = (const uint64_t*)qcopy_buf.mapped;
    CHECK_EQ(qcopied[0], 256u, "copied occlusion q0 == 256");
    CHECK_EQ(qcopied[1], 1u, "copied occlusion q0 avail == 1");
    CHECK_EQ(qcopied[2], 0u, "copied occlusion q1 == 0");
    CHECK_EQ(qcopied[3], 1u, "copied occlusion q1 avail == 1");

    // Verify timestamps monotonic & > 0
    uint64_t ts_host[2] = {0};
    VK_CHECK(vkGetQueryPoolResults(c->dev, ts_qp, 0, 2, sizeof(ts_host), ts_host, 8,
                                   VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    CHECK_TRUE(ts_host[0] > 0 && ts_host[1] >= ts_host[0], "timestamps monotonic > 0");
    CHECK_EQ(qcopied[4], ts_host[0], "copied timestamp0 matches host");
    CHECK_EQ(qcopied[5], ts_host[1], "copied timestamp1 matches host");

    // Verify host vkResetQueryPool clears availability -> non-WAIT returns VK_NOT_READY
    vkResetQueryPool(c->dev, occ_qp, 0, 2);
    uint64_t not_ready_out[2] = {0xDEAD, 0xDEAD};
    VkResult nr = vkGetQueryPoolResults(c->dev, occ_qp, 0, 1, sizeof(not_ready_out), not_ready_out, 16,
                                        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    CHECK_EQ(nr, VK_NOT_READY, "reset query returns VK_NOT_READY");
    CHECK_EQ(not_ready_out[1], 0u, "reset query availability == 0");

    // --- Events: Device-signaled & Host-signaled ---
    VkEvent ev1 = VK_NULL_HANDLE, ev2 = VK_NULL_HANDLE;
    VkEventCreateInfo eci = {.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
    VK_CHECK(vkCreateEvent(c->dev, &eci, NULL, &ev1));
    VK_CHECK(vkCreateEvent(c->dev, &eci, NULL, &ev2));
    CHECK_EQ(vkGetEventStatus(c->dev, ev1), VK_EVENT_RESET, "new event starts RESET");

    HostBuf ev_buf = create_buf(c, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    VkDescriptorSetLayoutBinding eb0 = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
    VkDescriptorSetLayout edsl = VK_NULL_HANDLE;
    VkDescriptorSetLayoutCreateInfo edslci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 1, .pBindings = &eb0};
    VK_CHECK(vkCreateDescriptorSetLayout(c->dev, &edslci, NULL, &edsl));
    VkDescriptorPoolSize edps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPool edp = VK_NULL_HANDLE;
    VkDescriptorPoolCreateInfo edpci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &edps};
    VK_CHECK(vkCreateDescriptorPool(c->dev, &edpci, NULL, &edp));
    VkDescriptorSet eds = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo edsai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = edp, .descriptorSetCount = 1, .pSetLayouts = &edsl};
    VK_CHECK(vkAllocateDescriptorSets(c->dev, &edsai, &eds));
    VkDescriptorBufferInfo edbi = {ev_buf.buf, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet ewds = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = eds, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &edbi};
    vkUpdateDescriptorSets(c->dev, 1, &ewds, 0, NULL);

    VkPushConstantRange epcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 4};
    VkPipelineLayout epl = VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo eplci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &edsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &epcr};
    VK_CHECK(vkCreatePipelineLayout(c->dev, &eplci, NULL, &epl));
    VkShaderModule ecs = load_shader(c, "pre_deqp_event.comp");
    VkComputePipelineCreateInfo ecpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = ecs, .pName = "main"},
        .layout = epl,
    };
    VkPipeline epipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(c->dev, VK_NULL_HANDLE, 1, &ecpci, NULL, &epipe));

    // Device SetEvent -> WaitEvents -> compute chain
    uint32_t m0 = 0, m1 = 1, m2 = 2;
    VK_CHECK(vkBeginCommandBuffer(pri, &pbi));
    vkCmdBindPipeline(pri, VK_PIPELINE_BIND_POINT_COMPUTE, epipe);
    vkCmdBindDescriptorSets(pri, VK_PIPELINE_BIND_POINT_COMPUTE, epl, 0, 1, &eds, 0, NULL);
    vkCmdPushConstants(pri, epl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &m0);
    vkCmdDispatch(pri, 1, 1, 1);
    vkCmdSetEvent(pri, ev1, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    vkCmdWaitEvents(pri, 1, &ev1, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, NULL, 0, NULL, 0, NULL);
    vkCmdPushConstants(pri, epl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &m1);
    vkCmdDispatch(pri, 1, 1, 1);
    VK_CHECK(vkEndCommandBuffer(pri));
    submit_and_wait(c, pri);

    const volatile uint32_t* evals = (const volatile uint32_t*)ev_buf.mapped;
    CHECK_EQ(evals[0], 0x11223344u, "device event step0");
    CHECK_EQ(evals[1], 0x12233445u, "device event step1 after WaitEvents");
    CHECK_EQ(vkGetEventStatus(c->dev, ev1), VK_EVENT_SET, "ev1 SET after CmdSetEvent");

    // CmdResetEvent2 resets ev1!
    VK_CHECK(vkBeginCommandBuffer(pri, &pbi));
    vkCmdResetEvent2(pri, ev1, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
    VK_CHECK(vkEndCommandBuffer(pri));
    submit_and_wait(c, pri);
    CHECK_EQ(vkGetEventStatus(c->dev, ev1), VK_EVENT_RESET, "ev1 RESET after CmdResetEvent2");

    // Host-signaled event (ev2): submit async CB waiting on ev2, verify blocked, then host vkSetEvent wakes CP!
    VkDependencyInfo dep_info = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    VK_CHECK(vkBeginCommandBuffer(pri, &pbi));
    vkCmdWaitEvents2(pri, 1, &ev2, &dep_info);
    vkCmdBindPipeline(pri, VK_PIPELINE_BIND_POINT_COMPUTE, epipe);
    vkCmdBindDescriptorSets(pri, VK_PIPELINE_BIND_POINT_COMPUTE, epl, 0, 1, &eds, 0, NULL);
    vkCmdPushConstants(pri, epl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &m2);
    vkCmdDispatch(pri, 1, 1, 1);
    VK_CHECK(vkEndCommandBuffer(pri));
    VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &pri};
    VK_CHECK(vkQueueSubmit(c->queue, 1, &si, VK_NULL_HANDLE));
    usleep(10000); // 10ms: CP must still be waiting on ev2!
    CHECK_EQ(evals[2], 0u, "CB blocked on unsignaled host event ev2");
    VK_CHECK(vkSetEvent(c->dev, ev2));
    VK_CHECK(vkQueueWaitIdle(c->queue));
    CHECK_EQ(evals[2], 0x12345678u, "CB resumed after host vkSetEvent(ev2)");
    VK_CHECK(vkResetEvent(c->dev, ev2));
    CHECK_EQ(vkGetEventStatus(c->dev, ev2), VK_EVENT_RESET, "host vkResetEvent");

    vkDestroyPipeline(c->dev, epipe, NULL);
    vkDestroyShaderModule(c->dev, ecs, NULL);
    vkDestroyPipelineLayout(c->dev, epl, NULL);
    vkDestroyDescriptorPool(c->dev, edp, NULL);
    vkDestroyDescriptorSetLayout(c->dev, edsl, NULL);
    destroy_buf(c, &ev_buf);
    vkDestroyEvent(c->dev, ev1, NULL);
    vkDestroyEvent(c->dev, ev2, NULL);

    vkFreeCommandBuffers(c->dev, c->pool, 1, &pri);
    vkFreeCommandBuffers(c->dev, c->pool, 1, &sec0);
    vkFreeCommandBuffers(c->dev, c->pool, 1, &sec1);
    destroy_buf(c, &qcopy_buf);
    vkDestroyQueryPool(c->dev, occ_qp, NULL);
    vkDestroyQueryPool(c->dev, ts_qp, NULL);
    destroy_buf(c, &vbo);
    vkDestroyPipeline(c->dev, pipe, NULL);
    vkDestroyShaderModule(c->dev, vs, NULL);
    vkDestroyShaderModule(c->dev, fs, NULL);
    vkDestroyPipelineLayout(c->dev, pl, NULL);
    vkDestroyFramebuffer(c->dev, fb, NULL);
    vkDestroyRenderPass(c->dev, rp, NULL);
    destroy_img(c, &ds_img);
    destroy_img(c, &rt);
    printf("  [PASS] Test 7: Secondary CBs, Occlusion/Timestamp QueryPools & Device/Host Events\n");
    return 0;
}

// ============================================================================
// TEST 8: dEQP Conformance Regressions
//  8A: Stencil-aspect Buffer <-> D24_UNORM_S8_UINT Image copies + stencil increment
//  8B: Divergent VS output masking + gl_Position readback + UNORM/SNORM16 blend clamp
//  8C: vkCmdDispatchBase + All/Any/IsNan/IsInf/NMin/NMax + self-loop + i8/i16 subgroupAdd
//      + QuadBroadcast with inactive lane 0
// ============================================================================
typedef struct {
    uint32_t wg_x[2];
    uint32_t wg_y[2];
    uint32_t wg_z[2];
    uint32_t op_bits;
    int32_t  loop_sum;
    int32_t  i8_add;
    int32_t  i16_add;
    uint32_t quad_bcast[4];
} DeqpOpsOut;

typedef struct {
    float   nan_val;
    float   inf_val;
    int32_t loop_n;
} DeqpOpsPC;

static int run_blend_clamp_subtest(const Ctx* c, VkFormat fmt, uint32_t bpp,
                                   VkClearColorValue clear_col, void* out_center_pixel) {
    const uint32_t W = 16, H = 16;
    ImgObj rt = create_img(c, W, H, fmt,
                           VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                           VK_IMAGE_ASPECT_COLOR_BIT);

    VkShaderModule vs = load_shader(c, "pre_deqp_div_vs.vert");
    VkShaderModule fs = load_shader(c, "pre_deqp_color.frag");
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo plci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    VK_CHECK(vkCreatePipelineLayout(c->dev, &plci, NULL, &pl));

    VkPipelineShaderStageCreateInfo stages[2] = {
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main"},
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main"},
    };
    VkPipelineVertexInputStateCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };
    VkViewport vp = {0, 0, (float)W, (float)H, 0.0f, 1.0f};
    VkRect2D sc = {{0, 0}, {W, H}};
    VkPipelineViewportStateCreateInfo vps = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1, .pViewports = &vp, .scissorCount = 1, .pScissors = &sc,
    };
    VkPipelineRasterizationStateCreateInfo rs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f,
    };
    VkPipelineMultisampleStateCreateInfo ms = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    VkPipelineColorBlendAttachmentState ba = {
        .blendEnable = VK_TRUE,
        .srcColorBlendFactor = VK_BLEND_FACTOR_CONSTANT_COLOR,
        .dstColorBlendFactor = VK_BLEND_FACTOR_ONE,
        .colorBlendOp = VK_BLEND_OP_ADD,
        .srcAlphaBlendFactor = VK_BLEND_FACTOR_CONSTANT_ALPHA,
        .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
        .alphaBlendOp = VK_BLEND_OP_ADD,
        .colorWriteMask = 0xF,
    };
    VkPipelineColorBlendStateCreateInfo cb_st = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1, .pAttachments = &ba,
        .blendConstants = {2.0f, -2.0f, 0.5f, 1.0f},
    };
    VkPipelineRenderingCreateInfo rend_ci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = 1,
        .pColorAttachmentFormats = &fmt,
    };
    VkGraphicsPipelineCreateInfo gpci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &rend_ci,
        .stageCount = 2, .pStages = stages,
        .pVertexInputState = &vi, .pInputAssemblyState = &ia,
        .pViewportState = &vps, .pRasterizationState = &rs,
        .pMultisampleState = &ms, .pColorBlendState = &cb_st,
        .layout = pl,
    };
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateGraphicsPipelines(c->dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipe));

    HostBuf rb = create_buf(c, (VkDeviceSize)W * H * bpp, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    VkCommandBuffer cmd = alloc_cb(c, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));

    VkRenderingAttachmentInfo ca = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = rt.view,
        .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue = {.color = clear_col},
    };
    VkRenderingInfo ri = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = {{0, 0}, {W, H}},
        .layerCount = 1,
        .colorAttachmentCount = 1,
        .pColorAttachments = &ca,
    };
    vkCmdBeginRendering(cmd, &ri);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRendering(cmd);

    VkBufferImageCopy reg = {
        .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .imageExtent = {W, H, 1},
    };
    vkCmdCopyImageToBuffer(cmd, rt.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.buf, 1, &reg);
    VK_CHECK(vkEndCommandBuffer(cmd));
    submit_and_wait(c, cmd);

    size_t center_off = ((size_t)(H / 2) * W + (W / 2)) * bpp;
    memcpy(out_center_pixel, (const uint8_t*)rb.mapped + center_off, bpp);

    vkFreeCommandBuffers(c->dev, c->pool, 1, &cmd);
    destroy_buf(c, &rb);
    vkDestroyPipeline(c->dev, pipe, NULL);
    vkDestroyPipelineLayout(c->dev, pl, NULL);
    vkDestroyShaderModule(c->dev, vs, NULL);
    vkDestroyShaderModule(c->dev, fs, NULL);
    destroy_img(c, &rt);
    return 0;
}

static int test_deqp_conformance_regressions(const Ctx* c) {
    // 8A: Stencil-aspect copyBufferToImage + stencil increment + copyImageToBuffer on D24_UNORM_S8_UINT
    {
        const uint32_t W = 16, H = 16;
        ImgObj ds = create_img(c, W, H, VK_FORMAT_D24_UNORM_S8_UINT,
                               VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                               VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                               VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
        HostBuf sb = create_buf(c, W * H, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        HostBuf rb = create_buf(c, W * H, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        memset(sb.mapped, 0x2A, W * H);

        VkShaderModule vs = load_shader(c, "pre_deqp_div_vs.vert");
        VkShaderModule fs = load_shader(c, "pre_deqp_color.frag");
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VkPipelineLayoutCreateInfo plci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        VK_CHECK(vkCreatePipelineLayout(c->dev, &plci, NULL, &pl));

        VkPipelineShaderStageCreateInfo stages[2] = {
            {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main"},
            {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main"},
        };
        VkPipelineVertexInputStateCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
            .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
        };
        VkViewport vp = {0, 0, (float)W, (float)H, 0.0f, 1.0f};
        VkRect2D sc = {{0, 0}, {W, H}};
        VkPipelineViewportStateCreateInfo vps = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
            .viewportCount = 1, .pViewports = &vp, .scissorCount = 1, .pScissors = &sc,
        };
        VkPipelineRasterizationStateCreateInfo rs = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE,
            .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f,
        };
        VkPipelineMultisampleStateCreateInfo ms = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
            .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
        };
        VkStencilOpState sop = {
            .failOp = VK_STENCIL_OP_KEEP,
            .passOp = VK_STENCIL_OP_INCREMENT_AND_CLAMP,
            .depthFailOp = VK_STENCIL_OP_KEEP,
            .compareOp = VK_COMPARE_OP_ALWAYS,
            .compareMask = 0xFF,
            .writeMask = 0xFF,
            .reference = 0,
        };
        VkPipelineDepthStencilStateCreateInfo dss = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
            .depthTestEnable = VK_FALSE,
            .depthWriteEnable = VK_FALSE,
            .stencilTestEnable = VK_TRUE,
            .front = sop,
            .back = sop,
        };
        VkPipelineColorBlendStateCreateInfo cb_st = {.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        VkPipelineRenderingCreateInfo rend_ci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
            .depthAttachmentFormat = VK_FORMAT_D24_UNORM_S8_UINT,
            .stencilAttachmentFormat = VK_FORMAT_D24_UNORM_S8_UINT,
        };
        VkGraphicsPipelineCreateInfo gpci = {
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            .pNext = &rend_ci,
            .stageCount = 2, .pStages = stages,
            .pVertexInputState = &vi, .pInputAssemblyState = &ia,
            .pViewportState = &vps, .pRasterizationState = &rs,
            .pMultisampleState = &ms, .pDepthStencilState = &dss, .pColorBlendState = &cb_st,
            .layout = pl,
        };
        VkPipeline pipe = VK_NULL_HANDLE;
        VK_CHECK(vkCreateGraphicsPipelines(c->dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipe));

        VkCommandBuffer cmd = alloc_cb(c, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
        VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        VkBufferImageCopy sreg = {
            .imageSubresource = {VK_IMAGE_ASPECT_STENCIL_BIT, 0, 0, 1},
            .imageExtent = {W, H, 1},
        };
        vkCmdCopyBufferToImage(cmd, sb.buf, ds.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &sreg);

        VkRenderingAttachmentInfo sa = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = ds.view,
            .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        };
        VkRenderingInfo ri = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = {{0, 0}, {W, H}},
            .layerCount = 1,
            .pDepthAttachment = &sa,
            .pStencilAttachment = &sa,
        };
        vkCmdBeginRendering(cmd, &ri);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);

        vkCmdCopyImageToBuffer(cmd, ds.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.buf, 1, &sreg);
        VK_CHECK(vkEndCommandBuffer(cmd));
        submit_and_wait(c, cmd);

        const uint8_t* sout = (const uint8_t*)rb.mapped;
        CHECK_EQ(sout[0], 0x2Bu, "stencil aspect copy + increment pixel(0,0)");
        CHECK_EQ(sout[(H / 2) * W + (W / 2)], 0x2Bu, "stencil aspect copy + increment center");
        CHECK_EQ(sout[W * H - 1], 0x2Bu, "stencil aspect copy + increment last");

        vkFreeCommandBuffers(c->dev, c->pool, 1, &cmd);
        vkDestroyPipeline(c->dev, pipe, NULL);
        vkDestroyPipelineLayout(c->dev, pl, NULL);
        vkDestroyShaderModule(c->dev, vs, NULL);
        vkDestroyShaderModule(c->dev, fs, NULL);
        destroy_buf(c, &sb);
        destroy_buf(c, &rb);
        destroy_img(c, &ds);
    }

    // 8B: Divergent VS + Position readback + fixed-point blend clamping (UNORM8 & SNORM16)
    {
        uint8_t px_u8[4] = {0};
        VkClearColorValue clear_u8 = {.float32 = {0.25f, 0.25f, 0.25f, 1.0f}};
        if (run_blend_clamp_subtest(c, VK_FORMAT_R8G8B8A8_UNORM, 4, clear_u8, px_u8)) return 1;
        // src=(2,-1.5,0.5,1.5) -> UNORM clamp (1,0,0.5,1); const=(2,-2,0.5,1) -> (1,0,0.5,1)
        // result = src*const + dst = (1.25->1.0, 0.25, 0.50, 2.0->1.0)
        CHECK_NEAR_U8(px_u8[0], 255, 2, "UNORM8 blend clamp R");
        CHECK_NEAR_U8(px_u8[1], 64, 2, "UNORM8 blend clamp G (clamps negative src*const)");
        CHECK_NEAR_U8(px_u8[2], 128, 2, "UNORM8 blend clamp B");
        CHECK_NEAR_U8(px_u8[3], 255, 2, "UNORM8 blend clamp A");

        int16_t px_s16[4] = {0};
        VkClearColorValue clear_s16 = {.float32 = {0.25f, -0.25f, 0.25f, 0.5f}};
        if (run_blend_clamp_subtest(c, VK_FORMAT_R16G16B16A16_SNORM, 8, clear_s16, px_s16)) return 1;
        // src=(2,-1.5,0.5,1.5) -> SNORM clamp (1,-1,0.5,1); const=(2,-2,0.5,1) -> (1,-1,0.5,1)
        // result = src*const + dst = (1.25->1.0, (-1)*(-1)+(-0.25)=0.75, 0.50, 1.5->1.0)
        CHECK_NEAR_F((float)px_s16[0] / 32767.0f, 1.0f, 0.01f, "SNORM16 blend clamp R");
        CHECK_NEAR_F((float)px_s16[1] / 32767.0f, 0.75f, 0.01f, "SNORM16 blend clamp G");
        CHECK_NEAR_F((float)px_s16[2] / 32767.0f, 0.50f, 0.01f, "SNORM16 blend clamp B");
        CHECK_NEAR_F((float)px_s16[3] / 32767.0f, 1.0f, 0.01f, "SNORM16 blend clamp A");
    }

    // 8C: vkCmdDispatchBase + All/Any/IsNan/IsInf/NMin/NMax + self-loop + i8/i16 subgroupAdd + QuadBroadcast
    {
        HostBuf ob = create_buf(c, sizeof(DeqpOpsOut), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        VkDescriptorSetLayoutBinding b = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        VkDescriptorSetLayoutCreateInfo dslci = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = 1, .pBindings = &b,
        };
        VK_CHECK(vkCreateDescriptorSetLayout(c->dev, &dslci, NULL, &dsl));
        VkDescriptorPoolSize dps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
        VkDescriptorPool dp = VK_NULL_HANDLE;
        VkDescriptorPoolCreateInfo dpci = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &dps,
        };
        VK_CHECK(vkCreateDescriptorPool(c->dev, &dpci, NULL, &dp));
        VkDescriptorSet ds = VK_NULL_HANDLE;
        VkDescriptorSetAllocateInfo dsai = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl,
        };
        VK_CHECK(vkAllocateDescriptorSets(c->dev, &dsai, &ds));
        VkDescriptorBufferInfo dbi = {ob.buf, 0, sizeof(DeqpOpsOut)};
        VkWriteDescriptorSet wds = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = ds, .dstBinding = 0, .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbi,
        };
        vkUpdateDescriptorSets(c->dev, 1, &wds, 0, NULL);

        VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(DeqpOpsPC)};
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VkPipelineLayoutCreateInfo plci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1, .pSetLayouts = &dsl,
            .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr,
        };
        VK_CHECK(vkCreatePipelineLayout(c->dev, &plci, NULL, &pl));
        VkShaderModule cs = load_shader(c, "pre_deqp_deqp_ops.comp");
        VkComputePipelineCreateInfo cpci = {
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                      .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = cs, .pName = "main"},
            .layout = pl,
        };
        VkPipeline pipe = VK_NULL_HANDLE;
        VK_CHECK(vkCreateComputePipelines(c->dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe));

        DeqpOpsPC pc = {.nan_val = NAN, .inf_val = INFINITY, .loop_n = 10};
        VkCommandBuffer cmd = alloc_cb(c, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
        VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
        vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatchBase(cmd, 3, 2, 1, 2, 1, 1);
        VK_CHECK(vkEndCommandBuffer(cmd));
        submit_and_wait(c, cmd);

        const DeqpOpsOut* res = (const DeqpOpsOut*)ob.mapped;
        CHECK_EQ(res->wg_x[0], 3u, "DispatchBase wg0.x");
        CHECK_EQ(res->wg_y[0], 2u, "DispatchBase wg0.y");
        CHECK_EQ(res->wg_z[0], 1u, "DispatchBase wg0.z");
        CHECK_EQ(res->wg_x[1], 4u, "DispatchBase wg1.x");
        CHECK_EQ(res->wg_y[1], 2u, "DispatchBase wg1.y");
        CHECK_EQ(res->wg_z[1], 1u, "DispatchBase wg1.z");
        CHECK_EQ(res->op_bits, 0xFFu, "All/Any/IsNan/IsInf/NMin/NMax op_bits");
        CHECK_EQ(res->loop_sum, 55, "single-block self-loop sum 1..10");
        CHECK_EQ(res->i8_add, -56, "i8 subgroupAdd 4*50 -> -56");
        CHECK_EQ(res->i16_add, -25536, "i16 subgroupAdd 4*10000 -> -25536");
        CHECK_EQ(res->quad_bcast[0], 0u, "QuadBroadcast inactive lane 0");
        CHECK_EQ(res->quad_bcast[1], 120u, "QuadBroadcast lane 1 reads lane 2");
        CHECK_EQ(res->quad_bcast[2], 120u, "QuadBroadcast lane 2 reads lane 2");
        CHECK_EQ(res->quad_bcast[3], 120u, "QuadBroadcast lane 3 reads lane 2");

        vkFreeCommandBuffers(c->dev, c->pool, 1, &cmd);
        vkDestroyPipeline(c->dev, pipe, NULL);
        vkDestroyShaderModule(c->dev, cs, NULL);
        vkDestroyPipelineLayout(c->dev, pl, NULL);
        vkDestroyDescriptorPool(c->dev, dp, NULL);
        vkDestroyDescriptorSetLayout(c->dev, dsl, NULL);
        destroy_buf(c, &ob);
    }

    printf("  [PASS] Test 8: dEQP Conformance Regressions (stencil copy, blend clamp, div VS, DispatchBase, SPIR-V ops)\n");
    return 0;
}

// ============================================================================
// TEST 9: Chrome / Skia / ANGLE Interop APIs
//  - External Memory OPAQUE_FD zero-copy export & import
//  - External Semaphore OPAQUE_FD export, import & cross-semaphore wait/signal
//  - PipelineCache create/getData/merge, RenderAreaGranularity, YcbcrConversion,
//    and VK_EXT_provoking_vertex feature/property queries
// ============================================================================
static int test_chrome_interop_apis(const Ctx* c) {
    // Query VK_EXT_provoking_vertex + maxVertexOutputComponents == 128
    VkPhysicalDeviceProvokingVertexFeaturesEXT pv_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT,
    };
    VkPhysicalDeviceFeatures2 f2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &pv_feat,
    };
    vkGetPhysicalDeviceFeatures2(c->phys, &f2);
    CHECK_EQ(pv_feat.provokingVertexLast, VK_TRUE, "provokingVertexLast=TRUE");

    VkPhysicalDeviceProvokingVertexPropertiesEXT pv_prop = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_PROPERTIES_EXT,
    };
    VkPhysicalDeviceProperties2 p2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &pv_prop,
    };
    vkGetPhysicalDeviceProperties2(c->phys, &p2);
    CHECK_EQ(pv_prop.provokingVertexModePerPipeline, VK_TRUE, "provokingVertexModePerPipeline=TRUE");
    CHECK_TRUE(p2.properties.limits.maxVertexOutputComponents >= 128, "maxVertexOutputComponents >= 128");

    // External Memory OPAQUE_FD zero-copy sharing
    PFN_vkGetMemoryFdKHR pfn_get_mem_fd =
        (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(c->dev, "vkGetMemoryFdKHR");
    CHECK_TRUE(pfn_get_mem_fd != NULL, "vkGetMemoryFdKHR resolved");

    VkExportMemoryAllocateInfo exp_mem = {
        .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    VkMemoryAllocateInfo mai_exp = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &exp_mem,
        .allocationSize = 4096,
        .memoryTypeIndex = 0,
    };
    VkDeviceMemory mem_exp = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateMemory(c->dev, &mai_exp, NULL, &mem_exp));
    void* ptr_exp = NULL;
    VK_CHECK(vkMapMemory(c->dev, mem_exp, 0, 4096, 0, &ptr_exp));

    int mem_fd = -1;
    VkMemoryGetFdInfoKHR gfi = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
        .memory = mem_exp,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    VK_CHECK(pfn_get_mem_fd(c->dev, &gfi, &mem_fd));
    CHECK_TRUE(mem_fd >= 0, "exported memory fd >= 0");

    VkImportMemoryFdInfoKHR imp_mem = {
        .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
        .fd = mem_fd,
    };
    VkMemoryAllocateInfo mai_imp = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &imp_mem,
        .allocationSize = 4096,
        .memoryTypeIndex = 0,
    };
    VkDeviceMemory mem_imp = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateMemory(c->dev, &mai_imp, NULL, &mem_imp));
    void* ptr_imp = NULL;
    VK_CHECK(vkMapMemory(c->dev, mem_imp, 0, 4096, 0, &ptr_imp));

    ((volatile uint32_t*)ptr_exp)[0] = 0xCAFEBABEu;
    ((volatile uint32_t*)ptr_exp)[17] = 0x13572468u;
    CHECK_EQ(((const volatile uint32_t*)ptr_imp)[0], 0xCAFEBABEu, "OPAQUE_FD zero-copy word 0");
    CHECK_EQ(((const volatile uint32_t*)ptr_imp)[17], 0x13572468u, "OPAQUE_FD zero-copy word 17");
    vkUnmapMemory(c->dev, mem_imp);
    vkFreeMemory(c->dev, mem_imp, NULL);
    vkUnmapMemory(c->dev, mem_exp);
    vkFreeMemory(c->dev, mem_exp, NULL);

    // External Semaphore OPAQUE_FD export + import + submit signal/wait
    PFN_vkGetSemaphoreFdKHR pfn_get_sem_fd =
        (PFN_vkGetSemaphoreFdKHR)vkGetDeviceProcAddr(c->dev, "vkGetSemaphoreFdKHR");
    PFN_vkImportSemaphoreFdKHR pfn_imp_sem_fd =
        (PFN_vkImportSemaphoreFdKHR)vkGetDeviceProcAddr(c->dev, "vkImportSemaphoreFdKHR");
    CHECK_TRUE(pfn_get_sem_fd != NULL && pfn_imp_sem_fd != NULL, "external semaphore FD procs resolved");

    VkExportSemaphoreCreateInfo exp_sem = {
        .sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    VkSemaphoreCreateInfo sci_exp = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        .pNext = &exp_sem,
    };
    VkSemaphore sem_a = VK_NULL_HANDLE, sem_b = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSemaphore(c->dev, &sci_exp, NULL, &sem_a));
    VkSemaphoreCreateInfo sci_plain = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VK_CHECK(vkCreateSemaphore(c->dev, &sci_plain, NULL, &sem_b));

    int sem_fd = -1;
    VkSemaphoreGetFdInfoKHR sgfi = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR,
        .semaphore = sem_a,
        .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    VK_CHECK(pfn_get_sem_fd(c->dev, &sgfi, &sem_fd));
    CHECK_TRUE(sem_fd >= 0, "exported semaphore fd >= 0");

    VkImportSemaphoreFdInfoKHR sifi = {
        .sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR,
        .semaphore = sem_b,
        .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT,
        .fd = sem_fd,
    };
    VK_CHECK(pfn_imp_sem_fd(c->dev, &sifi));

    VkSubmitInfo sig_si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .signalSemaphoreCount = 1,
        .pSignalSemaphores = &sem_a,
    };
    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSubmitInfo wait_si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = &sem_b,
        .pWaitDstStageMask = &wait_stage,
    };
    VK_CHECK(vkQueueSubmit(c->queue, 1, &sig_si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueSubmit(c->queue, 1, &wait_si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(c->queue));
    vkDestroySemaphore(c->dev, sem_b, NULL);
    vkDestroySemaphore(c->dev, sem_a, NULL);

    // PipelineCache + RenderAreaGranularity + SamplerYcbcrConversion
    VkPipelineCacheCreateInfo pcci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    VkPipelineCache pc0 = VK_NULL_HANDLE, pc1 = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineCache(c->dev, &pcci, NULL, &pc0));
    VK_CHECK(vkCreatePipelineCache(c->dev, &pcci, NULL, &pc1));
    size_t csz = 0;
    VK_CHECK(vkGetPipelineCacheData(c->dev, pc0, &csz, NULL));
    CHECK_TRUE(csz >= sizeof(VkPipelineCacheHeaderVersionOne), "pipeline cache header size");
    uint8_t cache_buf[256];
    size_t read_sz = csz < sizeof(cache_buf) ? csz : sizeof(cache_buf);
    VK_CHECK(vkGetPipelineCacheData(c->dev, pc0, &read_sz, cache_buf));
    VkPipelineCacheHeaderVersionOne hdr;
    memcpy(&hdr, cache_buf, sizeof(hdr));
    CHECK_EQ(hdr.headerVersion, VK_PIPELINE_CACHE_HEADER_VERSION_ONE, "pipeline cache header version");
    VK_CHECK(vkMergePipelineCaches(c->dev, pc0, 1, &pc1));
    vkDestroyPipelineCache(c->dev, pc1, NULL);
    vkDestroyPipelineCache(c->dev, pc0, NULL);

    VkExtent2D gran = {0, 0};
    vkGetRenderAreaGranularity(c->dev, VK_NULL_HANDLE, &gran);
    CHECK_EQ(gran.width, 1u, "renderAreaGranularity.width == 1");
    CHECK_EQ(gran.height, 1u, "renderAreaGranularity.height == 1");

    VkSamplerYcbcrConversionCreateInfo yci = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_CREATE_INFO,
        .format = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
        .ycbcrModel = VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
        .ycbcrRange = VK_SAMPLER_YCBCR_RANGE_ITU_NARROW,
    };
    VkSamplerYcbcrConversion yconv = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSamplerYcbcrConversion(c->dev, &yci, NULL, &yconv));
    CHECK_TRUE(yconv != VK_NULL_HANDLE, "SamplerYcbcrConversion created");
    vkDestroySamplerYcbcrConversion(c->dev, yconv, NULL);

    printf("  [PASS] Test 9: Chrome/Skia/ANGLE Interop APIs (External Mem/Sem FD, PipelineCache, Granularity, YCbCr, ProvokingVertex)\n");
    return 0;
}

// ============================================================================
// TEST 10: inheritedQueries - secondaries executed while the primary has an
//          occlusion / pipeline-statistics query active are counted by it
// ============================================================================
#define IQ_SIZE 80
#define IQ_NSTATS 9
static const VkQueryPipelineStatisticFlags kIqStats =
    VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT |
    VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT |
    VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT |
    VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_INVOCATIONS_BIT |
    VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_PRIMITIVES_BIT |
    VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT |
    VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT |
    VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT |
    VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT;

// gs == NULL: ClipCullVert triangle list. Otherwise one vertex-less point for the GS.
static VkPipeline iq_pipeline(const Ctx* c, VkPipelineLayout pl, VkRenderPass rp,
                              VkSampleCountFlagBits samples, VkShaderModule vs,
                              VkShaderModule gs, VkShaderModule fs) {
    VkPipelineShaderStageCreateInfo stages[3] = {
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main"},
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main"},
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_GEOMETRY_BIT, .module = gs, .pName = "main"},
    };
    VkVertexInputBindingDescription vbind = {0, sizeof(ClipCullVert), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vattrs[3] = {
        {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(ClipCullVert, pos)},
        {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(ClipCullVert, col)},
        {2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(ClipCullVert, clip_cull)},
    };
    VkPipelineVertexInputStateCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = gs ? 0 : 1, .pVertexBindingDescriptions = &vbind,
        .vertexAttributeDescriptionCount = gs ? 0 : 3, .pVertexAttributeDescriptions = vattrs,
    };
    VkPipelineInputAssemblyStateCreateInfo ia = {.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = gs ? VK_PRIMITIVE_TOPOLOGY_POINT_LIST : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport vp = {0, 0, IQ_SIZE, IQ_SIZE, 0.0f, 1.0f};
    VkRect2D sc = {{0, 0}, {IQ_SIZE, IQ_SIZE}};
    VkPipelineViewportStateCreateInfo vps = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .pViewports = &vp, .scissorCount = 1, .pScissors = &sc};
    VkPipelineRasterizationStateCreateInfo rs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .polygonMode = VK_POLYGON_MODE_FILL, .lineWidth = 1.0f};
    VkPipelineMultisampleStateCreateInfo ms = {.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = samples};
    VkPipelineColorBlendAttachmentState cba = {.colorWriteMask = 0xF};
    VkPipelineColorBlendStateCreateInfo cbs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = samples == VK_SAMPLE_COUNT_1_BIT ? 0 : 1, .pAttachments = &cba};
    VkGraphicsPipelineCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = gs ? 3 : 2, .pStages = stages, .pVertexInputState = &vi,
        .pInputAssemblyState = &ia, .pViewportState = &vps, .pRasterizationState = &rs,
        .pMultisampleState = &ms, .pColorBlendState = &cbs, .layout = pl, .renderPass = rp,
    };
    VkPipeline pipe = VK_NULL_HANDLE;
    assert(vkCreateGraphicsPipelines(c->dev, VK_NULL_HANDLE, 1, &ci, NULL, &pipe) == VK_SUCCESS);
    return pipe;
}

static VkCommandBuffer iq_secondary(const Ctx* c, VkRenderPass rp, VkQueryPipelineStatisticFlags stats) {
    VkCommandBuffer cb = alloc_cb(c, VK_COMMAND_BUFFER_LEVEL_SECONDARY);
    VkCommandBufferInheritanceInfo inh = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO, .renderPass = rp,
        .occlusionQueryEnable = VK_TRUE, .queryFlags = VK_QUERY_CONTROL_PRECISE_BIT,
        .pipelineStatistics = stats,
    };
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT |
                 (rp ? VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT : 0),
        .pInheritanceInfo = &inh,
    };
    assert(vkBeginCommandBuffer(cb, &bi) == VK_SUCCESS);
    return cb;
}

static void iq_draw(VkCommandBuffer cb, VkPipeline pipe, const HostBuf* vbo) {
    VkDeviceSize zero = 0;
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindVertexBuffers(cb, 0, 1, &vbo->buf, &zero);
    vkCmdDraw(cb, 6, 1, 0, 0);
}

static void iq_pass(VkCommandBuffer cb, VkRenderPass rp, VkFramebuffer fb, VkPipeline pipe,
                    const HostBuf* vbo, uint32_t n, const VkCommandBuffer* secs) {
    VkRenderPassBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = rp, .framebuffer = fb, .renderArea = {{0, 0}, {IQ_SIZE, IQ_SIZE}},
    };
    vkCmdBeginRenderPass(cb, &bi, n ? VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS : VK_SUBPASS_CONTENTS_INLINE);
    if (n) vkCmdExecuteCommands(cb, n, secs);
    else iq_draw(cb, pipe, vbo);
    vkCmdEndRenderPass(cb);
}

static int test_inherited_queries(const Ctx* c) {
    VkPhysicalDeviceFeatures feats;
    vkGetPhysicalDeviceFeatures(c->phys, &feats);
    CHECK_EQ(feats.inheritedQueries, VK_TRUE, "inheritedQueries=TRUE");

    // [0]: 1x, attachment-less, 2 layers (the GS writes gl_Layer 0 and 1). [1]: 4x MSAA.
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_UNORM, .extent = {IQ_SIZE, IQ_SIZE, 1}, .mipLevels = 1,
        .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_4_BIT, .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
    };
    ImgObj msaa = {0};
    VK_CHECK(vkCreateImage(c->dev, &ici, NULL, &msaa.img));
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(c->dev, msaa.img, &req);
    VkMemoryAllocateInfo mai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size};
    VK_CHECK(vkAllocateMemory(c->dev, &mai, NULL, &msaa.mem));
    VK_CHECK(vkBindImageMemory(c->dev, msaa.img, msaa.mem, 0));
    VkImageViewCreateInfo vci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = msaa.img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = ici.format,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    VK_CHECK(vkCreateImageView(c->dev, &vci, NULL, &msaa.view));

    VkAttachmentDescription att = {
        .format = ici.format, .samples = VK_SAMPLE_COUNT_4_BIT,
        .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    };
    VkAttachmentReference ref = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkRenderPass rp[2];
    VkFramebuffer fb[2];
    for (int i = 0; i < 2; ++i) {
        VkSubpassDescription sp = {.colorAttachmentCount = i, .pColorAttachments = &ref};
        VkRenderPassCreateInfo rpci = {.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, .attachmentCount = i, .pAttachments = &att, .subpassCount = 1, .pSubpasses = &sp};
        VK_CHECK(vkCreateRenderPass(c->dev, &rpci, NULL, &rp[i]));
        VkFramebufferCreateInfo fbci = {.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, .renderPass = rp[i], .attachmentCount = i, .pAttachments = &msaa.view, .width = IQ_SIZE, .height = IQ_SIZE, .layers = i ? 1 : 2};
        VK_CHECK(vkCreateFramebuffer(c->dev, &fbci, NULL, &fb[i]));
    }

    // The GS shaders are not prefixed pre_deqp_: take them from the full SPIR-V directory.
    Ctx all = *c;
    if (getenv("VROOOM_SPV_DIR")) all.spv_dir = getenv("VROOOM_SPV_DIR");
    VkShaderModule sm[5] = {
        load_shader(c, "pre_deqp_clip_cull.vert"), load_shader(c, "pre_deqp_color.frag"),
        load_shader(&all, "geom_layered.vert"), load_shader(&all, "geom_layered.geom"),
        load_shader(c, "pre_deqp_event.comp"),
    };

    // Compute pipeline: every dispatched group is one invocation storing a constant.
    HostBuf ssbo = create_buf(c, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    VkDescriptorSetLayoutBinding b0 = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
    VkDescriptorSetLayoutCreateInfo dslci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 1, .pBindings = &b0};
    VkDescriptorSetLayout dsl;
    VK_CHECK(vkCreateDescriptorSetLayout(c->dev, &dslci, NULL, &dsl));
    VkDescriptorPoolSize dps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo dpci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &dps};
    VkDescriptorPool dp;
    VK_CHECK(vkCreateDescriptorPool(c->dev, &dpci, NULL, &dp));
    VkDescriptorSetAllocateInfo dsai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl};
    VkDescriptorSet ds;
    VK_CHECK(vkAllocateDescriptorSets(c->dev, &dsai, &ds));
    VkDescriptorBufferInfo dbi = {ssbo.buf, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet wds = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbi};
    vkUpdateDescriptorSets(c->dev, 1, &wds, 0, NULL);
    VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 4};
    VkPipelineLayoutCreateInfo plci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr};
    VkPipelineLayout pl;
    VK_CHECK(vkCreatePipelineLayout(c->dev, &plci, NULL, &pl));
    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm[4], .pName = "main"},
        .layout = pl,
    };
    VkPipeline comp, quad, layered, quad4x;
    VK_CHECK(vkCreateComputePipelines(c->dev, VK_NULL_HANDLE, 1, &cpci, NULL, &comp));
    quad = iq_pipeline(c, pl, rp[0], VK_SAMPLE_COUNT_1_BIT, sm[0], VK_NULL_HANDLE, sm[1]);
    layered = iq_pipeline(c, pl, rp[0], VK_SAMPLE_COUNT_1_BIT, sm[2], sm[3], sm[1]);
    quad4x = iq_pipeline(c, pl, rp[1], VK_SAMPLE_COUNT_4_BIT, sm[0], VK_NULL_HANDLE, sm[1]);

    // 20x20 pixel quad at [20..40) = 400 pixels.
    HostBuf vbo = create_buf(c, 6 * sizeof(ClipCullVert), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    const float xy[6][2] = {{-0.5f, -0.5f}, {-0.5f, 0}, {0, 0}, {-0.5f, -0.5f}, {0, 0}, {0, -0.5f}};
    for (int i = 0; i < 6; ++i)
        ((ClipCullVert*)vbo.mapped)[i] = (ClipCullVert){{xy[i][0], xy[i][1], 0.5f, 1}, {1, 0, 0, 1}, {1, 1}};

    VkQueryPool occ, stats, pgq;
    VkQueryPoolCreateInfo qpci = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_OCCLUSION, .queryCount = 2};
    VK_CHECK(vkCreateQueryPool(c->dev, &qpci, NULL, &occ));
    qpci.queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS;
    qpci.pipelineStatistics = kIqStats;
    VK_CHECK(vkCreateQueryPool(c->dev, &qpci, NULL, &stats));
    qpci.queryType = VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT;
    qpci.pipelineStatistics = 0;
    VK_CHECK(vkCreateQueryPool(c->dev, &qpci, NULL, &pgq));

    VkCommandBuffer cs[2];
    for (int i = 0; i < 2; ++i) {
        uint32_t mode = 2;
        cs[i] = iq_secondary(c, VK_NULL_HANDLE, kIqStats);
        vkCmdBindPipeline(cs[i], VK_PIPELINE_BIND_POINT_COMPUTE, comp);
        vkCmdBindDescriptorSets(cs[i], VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
        vkCmdPushConstants(cs[i], pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &mode);
        vkCmdDispatch(cs[i], i ? 5 : 3, 1, 1);
        VK_CHECK(vkEndCommandBuffer(cs[i]));
    }
    // Same pipeline and state as the inline draw.
    VkCommandBuffer draw = iq_secondary(c, rp[0], kIqStats);
    iq_draw(draw, quad, &vbo);
    VK_CHECK(vkEndCommandBuffer(draw));
    VkCommandBuffer geom = iq_secondary(c, rp[0], kIqStats);
    vkCmdBindPipeline(geom, VK_PIPELINE_BIND_POINT_GRAPHICS, layered);
    vkCmdDraw(geom, 1, 1, 0, 0);
    VK_CHECK(vkEndCommandBuffer(geom));
    VkCommandBuffer own_pgq = iq_secondary(c, rp[0], kIqStats);
    vkCmdBeginQuery(own_pgq, pgq, 0, 0);
    iq_draw(own_pgq, quad, &vbo);
    vkCmdEndQuery(own_pgq, pgq, 0);
    VK_CHECK(vkEndCommandBuffer(own_pgq));
    VkCommandBuffer draw4x = iq_secondary(c, rp[1], 0);
    iq_draw(draw4x, quad4x, &vbo);
    VK_CHECK(vkEndCommandBuffer(draw4x));
    VkCommandBuffer own_stats = iq_secondary(c, rp[1], 0);
    vkCmdBeginQuery(own_stats, stats, 1, 0);
    iq_draw(own_stats, quad4x, &vbo);
    vkCmdEndQuery(own_stats, stats, 1);
    VK_CHECK(vkEndCommandBuffer(own_stats));

    VkCommandBuffer pri = alloc_cb(c, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
    VkCommandBufferBeginInfo pbi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK_CHECK(vkBeginCommandBuffer(pri, &pbi));
    vkCmdResetQueryPool(pri, occ, 0, 2);
    vkCmdResetQueryPool(pri, stats, 0, 2);
    vkCmdResetQueryPool(pri, pgq, 0, 1);
    iq_pass(pri, rp[0], fb[0], quad, &vbo, 0, NULL); // before the query: not counted

    // Query 0: inline dispatch + 2 compute secondaries, inline draw + 4 graphics secondaries.
    uint32_t mode = 2;
    vkCmdBeginQuery(pri, occ, 0, VK_QUERY_CONTROL_PRECISE_BIT);
    vkCmdBeginQuery(pri, stats, 0, 0);
    vkCmdBindPipeline(pri, VK_PIPELINE_BIND_POINT_COMPUTE, comp);
    vkCmdBindDescriptorSets(pri, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
    vkCmdPushConstants(pri, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &mode);
    vkCmdDispatch(pri, 2, 1, 1);
    vkCmdExecuteCommands(pri, 2, cs);
    iq_pass(pri, rp[0], fb[0], quad, &vbo, 0, NULL);
    const VkCommandBuffer gfx[4] = {draw, draw, geom, own_pgq}; // `draw` runs twice
    iq_pass(pri, rp[0], fb[0], quad, &vbo, 4, gfx);
    vkCmdEndQuery(pri, stats, 0);
    vkCmdEndQuery(pri, occ, 0);
    iq_pass(pri, rp[0], fb[0], quad, &vbo, 0, NULL); // after the query: not counted
    vkCmdBindPipeline(pri, VK_PIPELINE_BIND_POINT_COMPUTE, comp);
    vkCmdBindDescriptorSets(pri, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
    vkCmdPushConstants(pri, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &mode);
    vkCmdDispatch(pri, 7, 1, 1); // not counted

    // Query 1: 4x MSAA occlusion; one secondary also runs its own statistics query.
    const VkCommandBuffer gfx4x[2] = {draw4x, own_stats};
    vkCmdBeginQuery(pri, occ, 1, VK_QUERY_CONTROL_PRECISE_BIT);
    iq_pass(pri, rp[1], fb[1], quad4x, &vbo, 0, NULL);
    iq_pass(pri, rp[1], fb[1], quad4x, &vbo, 2, gfx4x);
    vkCmdEndQuery(pri, occ, 1);
    iq_pass(pri, rp[1], fb[1], quad4x, &vbo, 0, NULL); // not counted
    VK_CHECK(vkEndCommandBuffer(pri));
    submit_and_wait(c, pri);

    const VkQueryResultFlags wait64 = VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT;
    uint64_t occ_res[2], st[2][IQ_NSTATS], pgq_res;
    VK_CHECK(vkGetQueryPoolResults(c->dev, occ, 0, 2, sizeof(occ_res), occ_res, 8, wait64));
    VK_CHECK(vkGetQueryPoolResults(c->dev, stats, 0, 2, sizeof(st), st, sizeof(st[0]), wait64));
    VK_CHECK(vkGetQueryPoolResults(c->dev, pgq, 0, 1, sizeof(pgq_res), &pgq_res, 8, wait64));
    static const char* const names[IQ_NSTATS] = {"IA vertices", "IA primitives", "VS", "GS", "GS primitives",
                                                 "clipping invocations", "clipping primitives", "FS", "CS"};
    // Query 0: 4 quads (400 px) + 1 GS point (2 layers x 1024 px); dispatches 2+3+5.
    // Query 1's statistics: the single 4x MSAA quad in `own_stats`. Its FS count is 420:
    // both triangles partially cover each of the 20 pixels on the shared diagonal.
    const uint64_t want[2][IQ_NSTATS] = {{25, 9, 25, 2, 4, 12, 12, 3648, 10}, {6, 2, 6, 0, 0, 2, 2, 420, 0}};
    for (int q = 0; q < 2; ++q)
        for (int i = 0; i < IQ_NSTATS; ++i) CHECK_EQ(st[q][i], want[q][i], names[i]);
    CHECK_EQ(occ_res[0], 3648u, "inherited occlusion, exact samples");
    CHECK_EQ(occ_res[1], 3u * 400u * 4u, "inherited 4x MSAA occlusion, exact samples");
    CHECK_EQ(pgq_res, 2u, "secondary-local primitives-generated query");

    VkCommandBuffer cbs[8] = {pri, cs[0], cs[1], draw, geom, own_pgq, draw4x, own_stats};
    vkFreeCommandBuffers(c->dev, c->pool, 8, cbs);
    vkDestroyQueryPool(c->dev, occ, NULL);
    vkDestroyQueryPool(c->dev, stats, NULL);
    vkDestroyQueryPool(c->dev, pgq, NULL);
    destroy_buf(c, &vbo);
    destroy_buf(c, &ssbo);
    VkPipeline pipes[4] = {comp, quad, layered, quad4x};
    for (int i = 0; i < 4; ++i) vkDestroyPipeline(c->dev, pipes[i], NULL);
    for (int i = 0; i < 5; ++i) vkDestroyShaderModule(c->dev, sm[i], NULL);
    vkDestroyPipelineLayout(c->dev, pl, NULL);
    vkDestroyDescriptorPool(c->dev, dp, NULL);
    vkDestroyDescriptorSetLayout(c->dev, dsl, NULL);
    for (int i = 0; i < 2; ++i) {
        vkDestroyFramebuffer(c->dev, fb[i], NULL);
        vkDestroyRenderPass(c->dev, rp[i], NULL);
    }
    destroy_img(c, &msaa);
    printf("  [PASS] Test 10: inheritedQueries (occlusion & pipeline statistics across secondary CBs)\n");
    return 0;
}

int main(int argc, char** argv) {
    const char* spv_dir = (argc > 1) ? argv[1] : "/tmp/pre_deqp_spv";
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "vrooom_pre_deqp_gaps_smoke",
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, NULL, &inst));

    uint32_t phys_count = 1;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &phys_count, &phys));
    assert(phys_count >= 1);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = 0, .queueCount = 1, .pQueuePriorities = &prio,
    };
    VkPhysicalDevicePrimitivesGeneratedQueryFeaturesEXT enable_pgq = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVES_GENERATED_QUERY_FEATURES_EXT,
        .primitivesGeneratedQuery = VK_TRUE,
    };
    VkPhysicalDeviceVulkan13Features enable13 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .pNext = &enable_pgq,
        .synchronization2 = VK_TRUE,
        .dynamicRendering = VK_TRUE,
    };
    VkPhysicalDeviceVulkan12Features enable12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &enable13,
        .shaderBufferInt64Atomics = VK_TRUE,
        .shaderSharedInt64Atomics = VK_TRUE,
        .shaderInt8 = VK_TRUE,
        .shaderSubgroupExtendedTypes = VK_TRUE,
        .hostQueryReset = VK_TRUE,
    };
    VkPhysicalDeviceVulkan11Features enable11 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext = &enable12,
        .samplerYcbcrConversion = VK_TRUE,
        .shaderDrawParameters = VK_TRUE,
    };
    const char* dev_exts[] = {
        "VK_KHR_external_memory_fd",
        "VK_KHR_external_semaphore_fd",
        "VK_EXT_provoking_vertex",
        "VK_EXT_transform_feedback",
        "VK_EXT_primitives_generated_query",
    };
    VkPhysicalDeviceFeatures supported;
    vkGetPhysicalDeviceFeatures(phys, &supported);
    VkPhysicalDeviceFeatures enable10 = {
        .depthClamp = VK_TRUE,
        .depthBiasClamp = VK_TRUE,
        .fillModeNonSolid = VK_TRUE,
        .wideLines = VK_TRUE,
        .largePoints = VK_TRUE,
        .logicOp = VK_TRUE,
        .occlusionQueryPrecise = VK_TRUE,
        .shaderClipDistance = VK_TRUE,
        .shaderCullDistance = VK_TRUE,
        .shaderInt64 = VK_TRUE,
        .shaderInt16 = VK_TRUE,
        .geometryShader = VK_TRUE,
        .pipelineStatisticsQuery = VK_TRUE,
        .inheritedQueries = supported.inheritedQueries,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &enable11,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = (uint32_t)(sizeof(dev_exts) / sizeof(dev_exts[0])),
        .ppEnabledExtensionNames = dev_exts,
        .pEnabledFeatures = &enable10,
    };
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(phys, &dci, NULL, &dev));
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, 0, 0, &queue);

    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = 0,
    };
    VK_CHECK(vkCreateCommandPool(dev, &cpci, NULL, &pool));

    Ctx ctx = {.dev = dev, .phys = phys, .queue = queue, .pool = pool, .spv_dir = spv_dir};

    printf("Running VROOOM pre-dEQP gaps E2E suite (VROOOM_WAVE_WIDTH=%s)...\n",
           getenv("VROOOM_WAVE_WIDTH") ? getenv("VROOOM_WAVE_WIDTH") : "default");

    if (test_physical_device_queries(&ctx)) return 1;
    if (test_vertex_formats_draw_params_and_discard(&ctx)) return 1;
    if (test_points_lines_polymode_and_restart(&ctx)) return 1;
    if (test_raster_state_fs_builtins_and_dynamic_ds(&ctx)) return 1;
    if (test_multi_subpass_and_input_attachment(&ctx)) return 1;
    if (test_atomics_64bit_and_descriptor_arrays(&ctx)) return 1;
    if (test_secondary_cbs_queries_and_events(&ctx)) return 1;
    if (test_deqp_conformance_regressions(&ctx)) return 1;
    if (test_chrome_interop_apis(&ctx)) return 1;
    if (test_inherited_queries(&ctx)) return 1;

    vkDestroyCommandPool(dev, pool, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    printf("ALL 10 PRE-DEQP GAP, DEQP REGRESSION & CHROME INTEROP TESTS PASSED!\n");
    return 0;
}
