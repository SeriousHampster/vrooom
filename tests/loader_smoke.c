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

// End-to-end Milestone 0 smoke test linked against the REAL system Khronos
// Vulkan Loader (libvulkan.so.1) with VK_DRIVER_FILES=./vrooom_icd.json.
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define VK_CHECK(call)                                                         \
    do {                                                                       \
        VkResult _res = (call);                                                \
        if (_res != VK_SUCCESS) {                                              \
            fprintf(stderr, "FAIL: %s returned %d\n", #call, _res);            \
            return 1;                                                          \
        }                                                                      \
    } while (0)

int main(void) {
    uint32_t api_ver = 0;
    VK_CHECK(vkEnumerateInstanceVersion(&api_ver));
    printf("[smoke] Loader instance version: %u.%u.%u\n",
           VK_API_VERSION_MAJOR(api_ver),
           VK_API_VERSION_MINOR(api_ver),
           VK_API_VERSION_PATCH(api_ver));

    uint32_t inst_ext_count = 0;
    VK_CHECK(vkEnumerateInstanceExtensionProperties(NULL, &inst_ext_count, NULL));
    VkExtensionProperties* inst_exts = calloc(inst_ext_count, sizeof(VkExtensionProperties));
    VK_CHECK(vkEnumerateInstanceExtensionProperties(NULL, &inst_ext_count, inst_exts));
    printf("[smoke] Instance extensions (%u):", inst_ext_count);
    for (uint32_t i = 0; i < inst_ext_count; ++i) {
        printf(" %s", inst_exts[i].extensionName);
    }
    printf("\n");
    free(inst_exts);

    const char* enabled_inst_exts[] = {
        VK_KHR_SURFACE_EXTENSION_NAME,
        VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME,
    };
    VkApplicationInfo app_info = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "vrooom_loader_smoke",
        .applicationVersion = 1,
        .pEngineName = "vrooom",
        .engineVersion = 1,
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo inst_ci = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app_info,
        .enabledExtensionCount = 2,
        .ppEnabledExtensionNames = enabled_inst_exts,
    };
    VkInstance instance = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&inst_ci, NULL, &instance));

    uint32_t pd_count = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(instance, &pd_count, NULL));
    assert(pd_count == 1);
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VK_CHECK(vkEnumeratePhysicalDevices(instance, &pd_count, &pd));

    VkPhysicalDeviceSubgroupProperties subgroup_props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
    };
    VkPhysicalDeviceDriverProperties driver_props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
        .pNext = &subgroup_props,
    };
    VkPhysicalDeviceProperties2 props2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &driver_props,
    };
    vkGetPhysicalDeviceProperties2(pd, &props2);
    printf("[smoke] PhysicalDevice: %s (type=%d, api=%u.%u.%u)\n",
           props2.properties.deviceName,
           props2.properties.deviceType,
           VK_API_VERSION_MAJOR(props2.properties.apiVersion),
           VK_API_VERSION_MINOR(props2.properties.apiVersion),
           VK_API_VERSION_PATCH(props2.properties.apiVersion));
    printf("[smoke] Driver: %s | %s | subgroupSize=%u\n",
           driver_props.driverName,
           driver_props.driverInfo,
           subgroup_props.subgroupSize);
    assert(strstr(props2.properties.deviceName, "VROOOM") != NULL);

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, NULL);
    assert(qf_count == 1);
    VkQueueFamilyProperties qf_props = {0};
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, &qf_props);
    printf("[smoke] Queue family 0: flags=0x%x count=%u\n", qf_props.queueFlags, qf_props.queueCount);

    VkFormatProperties fmt_props = {0};
    vkGetPhysicalDeviceFormatProperties(pd, VK_FORMAT_R8G8B8A8_UNORM, &fmt_props);
    assert(fmt_props.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT);
    const VkFormat formats[] = {
        VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_D32_SFLOAT,
        VK_FORMAT_G8_B8R8_2PLANE_420_UNORM, VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM,
    };
    const uint32_t planes[] = {1, 1, 2, 3};
    for (size_t i = 0; i < sizeof(formats) / sizeof(formats[0]); ++i) {
        VkDrmFormatModifierPropertiesEXT modifier = {0};
        VkDrmFormatModifierPropertiesListEXT list = {
            .sType = VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT,
            .drmFormatModifierCount = 1,
            .pDrmFormatModifierProperties = &modifier,
        };
        VkFormatProperties2 props = {
            .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, .pNext = &list,
        };
        vkGetPhysicalDeviceFormatProperties2(pd, formats[i], &props);
        assert(list.drmFormatModifierCount == 1 && modifier.drmFormatModifier == 0);
        assert(modifier.drmFormatModifierPlaneCount == planes[i]);
        assert(modifier.drmFormatModifierTilingFeatures == props.formatProperties.linearTilingFeatures);

        VkDrmFormatModifierProperties2EXT modifier2 = {0};
        VkDrmFormatModifierPropertiesList2EXT list2 = {
            .sType = VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_2_EXT,
            .drmFormatModifierCount = 1,
            .pDrmFormatModifierProperties = &modifier2,
        };
        VkFormatProperties3 features = {
            .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3, .pNext = &list2,
        };
        props.pNext = &features;
        vkGetPhysicalDeviceFormatProperties2(pd, formats[i], &props);
        assert(list2.drmFormatModifierCount == 1 && modifier2.drmFormatModifier == 0);
        assert(modifier2.drmFormatModifierPlaneCount == planes[i]);
        assert(modifier2.drmFormatModifierTilingFeatures == features.linearTilingFeatures);
    }

    // The linear DRM modifier accepts explicit plane layouts with a single mip.
    VkPhysicalDeviceImageDrmFormatModifierInfoEXT linear = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
        .drmFormatModifier = 0,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkPhysicalDeviceImageFormatInfo2 drm_info = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
        .pNext = &linear,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .type = VK_IMAGE_TYPE_2D,
        .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
        .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
    };
    VkImageFormatProperties2 limits = {.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2};
    VK_CHECK(vkGetPhysicalDeviceImageFormatProperties2(pd, &drm_info, &limits));
    assert(limits.imageFormatProperties.maxMipLevels == 1);
    drm_info.pNext = NULL;
    drm_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    VK_CHECK(vkGetPhysicalDeviceImageFormatProperties2(pd, &drm_info, &limits));
    assert(limits.imageFormatProperties.maxMipLevels > 1);

    // A zero handle type must leave the external output alone. Unsupported
    // handle types must fail even when no external output was requested.
    VkPhysicalDeviceExternalImageFormatInfo external = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
    };
    VkPhysicalDeviceImageFormatInfo2 image_info = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
        .pNext = &external,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .type = VK_IMAGE_TYPE_2D,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
    };
    VkExternalImageFormatProperties external_props = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES,
    };
    VkImageFormatProperties2 image_props = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
        .pNext = &external_props,
    };
    VK_CHECK(vkGetPhysicalDeviceImageFormatProperties2(pd, &image_info, &image_props));
    assert(image_props.imageFormatProperties.maxExtent.width > 0);
    assert(external_props.externalMemoryProperties.externalMemoryFeatures == 0);

    external.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    VK_CHECK(vkGetPhysicalDeviceImageFormatProperties2(pd, &image_info, &image_props));
    assert(external_props.externalMemoryProperties.compatibleHandleTypes & external.handleType);

    image_props.pNext = NULL;
    external.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    VkResult unsupported = vkGetPhysicalDeviceImageFormatProperties2(pd, &image_info, &image_props);
    assert(unsupported == VK_ERROR_FORMAT_NOT_SUPPORTED);

    // Test Headless surface creation via loader extension dispatch
    PFN_vkCreateHeadlessSurfaceEXT pfn_create_headless =
        (PFN_vkCreateHeadlessSurfaceEXT)vkGetInstanceProcAddr(instance, "vkCreateHeadlessSurfaceEXT");
    assert(pfn_create_headless != NULL);
    VkHeadlessSurfaceCreateInfoEXT surf_ci = {
        .sType = VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT,
    };
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VK_CHECK(pfn_create_headless(instance, &surf_ci, NULL, &surface));
    VkBool32 surf_supported = VK_FALSE;
    VK_CHECK(vkGetPhysicalDeviceSurfaceSupportKHR(pd, 0, surface, &surf_supported));
    assert(surf_supported == VK_TRUE);

    // Create Device (spawns CP thread + worker pool), record tokens, submit, wait fence!
    float prio = 1.0f;
    VkDeviceQueueCreateInfo q_ci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = 0,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkDeviceCreateInfo dev_ci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &q_ci,
    };
    VkDevice device = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(pd, &dev_ci, NULL, &device));

    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, 0, 0, &queue);

    VkCommandPoolCreateInfo pool_ci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = 0,
    };
    VkCommandPool pool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(device, &pool_ci, NULL, &pool));

    VkCommandBufferAllocateInfo cb_ai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(device, &cb_ai, &cb));

    VkCommandBufferBeginInfo begin_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
    };
    VK_CHECK(vkBeginCommandBuffer(cb, &begin_info));
    vkCmdDraw(cb, 3, 1, 0, 0);
    vkCmdDispatch(cb, 4, 4, 1);
    VK_CHECK(vkEndCommandBuffer(cb));

    VkFenceCreateInfo fence_ci = {
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
    };
    VkFence fence = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFence(device, &fence_ci, NULL, &fence));

    VkSubmitInfo submit = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cb,
    };
    VK_CHECK(vkQueueSubmit(queue, 1, &submit, fence));
    VK_CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, 5000000000ULL));
    VK_CHECK(vkDeviceWaitIdle(device));
    printf("[smoke] Command buffer tokens recorded -> CP thread -> worker pool -> Fence signaled!\n");

    vkDestroyFence(device, fence, NULL);
    vkFreeCommandBuffers(device, pool, 1, &cb);
    vkDestroyCommandPool(device, pool, NULL);
    vkDestroyDevice(device, NULL);
    vkDestroySurfaceKHR(instance, surface, NULL);
    vkDestroyInstance(instance, NULL);
    printf("[smoke] ALL VULKAN LOADER HANDSHAKE CHECKS PASSED!\n");
    return 0;
}
