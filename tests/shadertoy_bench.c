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
//
// Single-pass offscreen Vulkan 1.3 dynamic-rendering Shadertoy benchmark.
// Measures isolated cold vkCreateGraphicsPipelines compile time (wall clock +
// VK_EXT_pipeline_creation_feedback when supported), Peak RSS, steady-state
// FPS, RGB FNV-1a checksum, and optional binary P6 PPM screenshot output.

#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <vulkan/vulkan.h>

#define VK_CHECK(call)                                                            \
    do {                                                                          \
        VkResult _res = (call);                                                   \
        if (_res != VK_SUCCESS) {                                                 \
            fprintf(stderr, "FAIL: %s returned %d\n", #call, (int)_res);          \
            exit(1);                                                              \
        }                                                                         \
    } while (0)

typedef struct {
    float iResolution[3];
    float iTime;
    float iTimeDelta;
    int32_t iFrame;
    float _pad0;
    float _pad1;
    float iMouse[4];
} ShadertoyPushConstants;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static uint64_t read_ru_maxrss_kib(void) {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) {
        return 0;
    }
    return (uint64_t)ru.ru_maxrss;
}

static void read_proc_rss_kib(uint64_t* out_rss, uint64_t* out_hwm) {
    *out_rss = 0;
    *out_hwm = read_ru_maxrss_kib();
    FILE* f = fopen("/proc/self/status", "r");
    if (!f) {
        return;
    }
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        unsigned long long val = 0;
        if (sscanf(line, "VmRSS: %llu kB", &val) == 1) {
            *out_rss = (uint64_t)val;
        } else if (sscanf(line, "VmHWM: %llu kB", &val) == 1) {
            if ((uint64_t)val > *out_hwm) {
                *out_hwm = (uint64_t)val;
            }
        }
    }
    fclose(f);
}

static uint32_t* read_spv_file(const char* path, size_t* out_bytes) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "FAIL: cannot open SPIR-V file '%s'\n", path);
        exit(1);
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fprintf(stderr, "FAIL: fseek failed on '%s'\n", path);
        fclose(f);
        exit(1);
    }
    long sz = ftell(f);
    if (sz < 20 || (sz % 4) != 0) {
        fprintf(stderr, "FAIL: invalid SPIR-V size %ld in '%s'\n", sz, path);
        fclose(f);
        exit(1);
    }
    rewind(f);
    uint32_t* buf = (uint32_t*)malloc((size_t)sz);
    if (!buf) {
        fprintf(stderr, "FAIL: OOM reading '%s'\n", path);
        fclose(f);
        exit(1);
    }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        fprintf(stderr, "FAIL: short read on '%s'\n", path);
        free(buf);
        fclose(f);
        exit(1);
    }
    fclose(f);
    *out_bytes = (size_t)sz;
    return buf;
}

static uint32_t find_memory_type(const VkPhysicalDeviceMemoryProperties* props,
                                 uint32_t type_bits,
                                 VkMemoryPropertyFlags required) {
    for (uint32_t i = 0; i < props->memoryTypeCount; i++) {
        if ((type_bits & (1u << i)) &&
            (props->memoryTypes[i].propertyFlags & required) == required) {
            return i;
        }
    }
    fprintf(stderr, "FAIL: no matching memory type for bits=0x%x flags=0x%x\n",
            type_bits, required);
    exit(1);
}

static uint64_t fnv1a_rgb(const uint8_t* rgba, uint32_t width, uint32_t height) {
    uint64_t h = 0xcbf29ce484222325ULL;
    size_t n = (size_t)width * (size_t)height;
    for (size_t i = 0; i < n; i++) {
        const uint8_t* p = rgba + i * 4;
        h ^= p[0];
        h *= 0x00000100000001B3ULL;
        h ^= p[1];
        h *= 0x00000100000001B3ULL;
        h ^= p[2];
        h *= 0x00000100000001B3ULL;
    }
    return h;
}

static void write_ppm(const char* path, const uint8_t* rgba, uint32_t w, uint32_t h) {
    FILE* f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "FAIL: cannot open PPM output '%s'\n", path);
        exit(1);
    }
    fprintf(f, "P6\n%u %u\n255\n", w, h);
    size_t row_rgb = (size_t)w * 3;
    uint8_t* row = (uint8_t*)malloc(row_rgb);
    if (!row) {
        fprintf(stderr, "FAIL: OOM writing PPM\n");
        fclose(f);
        exit(1);
    }
    for (uint32_t y = 0; y < h; y++) {
        const uint8_t* src = rgba + (size_t)y * (size_t)w * 4;
        for (uint32_t x = 0; x < w; x++) {
            row[x * 3 + 0] = src[x * 4 + 0];
            row[x * 3 + 1] = src[x * 4 + 1];
            row[x * 3 + 2] = src[x * 4 + 2];
        }
        if (fwrite(row, 1, row_rgb, f) != row_rgb) {
            fprintf(stderr, "FAIL: fwrite PPM '%s'\n", path);
            free(row);
            fclose(f);
            exit(1);
        }
    }
    free(row);
    fclose(f);
}

static void usage(void) {
    fprintf(stderr,
            "Usage: shadertoy_bench --vert <v.spv> --frag <f.spv> "
            "[--width W] [--height H] [--frames N] [--time T] [--dt DT] "
            "[--ppm out.ppm] [--label name]\n");
}

int main(int argc, char** argv) {
    const char* vert_path = NULL;
    const char* frag_path = NULL;
    const char* ppm_path = NULL;
    const char* label = "shader";
    uint32_t width = 640;
    uint32_t height = 360;
    uint32_t frames = 10;
    float time_start = 1.5f;
    float dt = 1.0f / 60.0f;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--vert") == 0 && i + 1 < argc) {
            vert_path = argv[++i];
        } else if (strcmp(argv[i], "--frag") == 0 && i + 1 < argc) {
            frag_path = argv[++i];
        } else if (strcmp(argv[i], "--width") == 0 && i + 1 < argc) {
            width = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--height") == 0 && i + 1 < argc) {
            height = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--frames") == 0 && i + 1 < argc) {
            frames = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--time") == 0 && i + 1 < argc) {
            time_start = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--dt") == 0 && i + 1 < argc) {
            dt = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--ppm") == 0 && i + 1 < argc) {
            ppm_path = argv[++i];
        } else if (strcmp(argv[i], "--label") == 0 && i + 1 < argc) {
            label = argv[++i];
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage();
            return 0;
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            usage();
            return 2;
        }
    }

    if (!vert_path || !frag_path || width == 0 || height == 0 || frames == 0) {
        usage();
        return 2;
    }

    size_t vert_bytes = 0;
    size_t frag_bytes = 0;
    uint32_t* vert_code = read_spv_file(vert_path, &vert_bytes);
    uint32_t* frag_code = read_spv_file(frag_path, &frag_bytes);

    VkApplicationInfo app_info = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "vrooom_shadertoy_bench",
        .applicationVersion = VK_MAKE_VERSION(1, 0, 0),
        .pEngineName = "vrooom_bench",
        .engineVersion = VK_MAKE_VERSION(1, 0, 0),
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app_info,
    };
    VkInstance instance = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, NULL, &instance));

    uint32_t pd_count = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(instance, &pd_count, NULL));
    if (pd_count == 0) {
        fprintf(stderr, "FAIL: no Vulkan physical devices found\n");
        return 1;
    }
    VkPhysicalDevice* pds = (VkPhysicalDevice*)malloc(sizeof(VkPhysicalDevice) * pd_count);
    if (!pds) {
        fprintf(stderr, "FAIL: out of memory allocating physical device list\n");
        return 1;
    }
    VK_CHECK(vkEnumeratePhysicalDevices(instance, &pd_count, pds));
    VkPhysicalDevice phys = pds[0];
    free(pds);

    VkPhysicalDeviceProperties pd_props;
    vkGetPhysicalDeviceProperties(phys, &pd_props);

    VkPhysicalDeviceMemoryProperties mem_props;
    vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, NULL);
    VkQueueFamilyProperties* qfs =
        (VkQueueFamilyProperties*)malloc(sizeof(VkQueueFamilyProperties) * qf_count);
    if (!qfs) {
        fprintf(stderr, "FAIL: out of memory allocating queue family list\n");
        return 1;
    }
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, qfs);
    uint32_t gfx_qf = UINT32_MAX;
    for (uint32_t i = 0; i < qf_count; i++) {
        if (qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
            gfx_qf = i;
            break;
        }
    }
    free(qfs);
    if (gfx_qf == UINT32_MAX) {
        fprintf(stderr, "FAIL: no graphics queue family\n");
        return 1;
    }

    // Check optional VK_EXT_pipeline_creation_feedback support.
    uint32_t ext_count = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(phys, NULL, &ext_count, NULL));
    VkExtensionProperties* exts =
        (VkExtensionProperties*)malloc(sizeof(VkExtensionProperties) * (ext_count ? ext_count : 1));
    if (!exts) {
        fprintf(stderr, "FAIL: out of memory allocating extension list\n");
        return 1;
    }
    if (ext_count > 0) {
        VK_CHECK(vkEnumerateDeviceExtensionProperties(phys, NULL, &ext_count, exts));
    }
    int has_pcf = 0;
    for (uint32_t i = 0; i < ext_count; i++) {
        if (strcmp(exts[i].extensionName, VK_EXT_PIPELINE_CREATION_FEEDBACK_EXTENSION_NAME) == 0) {
            has_pcf = 1;
            break;
        }
    }
    free(exts);

    float q_prio = 1.0f;
    VkDeviceQueueCreateInfo dqci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = gfx_qf,
        .queueCount = 1,
        .pQueuePriorities = &q_prio,
    };
    VkPhysicalDeviceVulkan13Features feat13 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .dynamicRendering = VK_TRUE,
    };
    const char* dev_exts[1] = {VK_EXT_PIPELINE_CREATION_FEEDBACK_EXTENSION_NAME};
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &feat13,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &dqci,
        .enabledExtensionCount = has_pcf ? 1u : 0u,
        .ppEnabledExtensionNames = has_pcf ? dev_exts : NULL,
    };
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(phys, &dci, NULL, &dev));

    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, gfx_qf, 0, &queue);

    // Create offscreen RGBA8_UNORM color attachment image.
    const VkFormat color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
    VkImageCreateInfo img_ci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = color_fmt,
        .extent = {width, height, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VkImage color_img = VK_NULL_HANDLE;
    VK_CHECK(vkCreateImage(dev, &img_ci, NULL, &color_img));
    VkMemoryRequirements img_req;
    vkGetImageMemoryRequirements(dev, color_img, &img_req);
    VkMemoryAllocateInfo img_mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = img_req.size,
        .memoryTypeIndex = find_memory_type(&mem_props, img_req.memoryTypeBits,
                                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
    };
    VkDeviceMemory color_mem = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateMemory(dev, &img_mai, NULL, &color_mem));
    VK_CHECK(vkBindImageMemory(dev, color_img, color_mem, 0));

    VkImageViewCreateInfo iv_ci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = color_img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = color_fmt,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    VkImageView color_view = VK_NULL_HANDLE;
    VK_CHECK(vkCreateImageView(dev, &iv_ci, NULL, &color_view));

    // Create host-visible readback staging buffer.
    VkDeviceSize fb_bytes = (VkDeviceSize)width * (VkDeviceSize)height * 4;
    VkBufferCreateInfo buf_ci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = fb_bytes,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer readback_buf = VK_NULL_HANDLE;
    VK_CHECK(vkCreateBuffer(dev, &buf_ci, NULL, &readback_buf));
    VkMemoryRequirements buf_req;
    vkGetBufferMemoryRequirements(dev, readback_buf, &buf_req);
    VkMemoryAllocateInfo buf_mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = buf_req.size,
        .memoryTypeIndex = find_memory_type(
            &mem_props, buf_req.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
    };
    VkDeviceMemory readback_mem = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateMemory(dev, &buf_mai, NULL, &readback_mem));
    VK_CHECK(vkBindBufferMemory(dev, readback_buf, readback_mem, 0));
    void* readback_ptr = NULL;
    VK_CHECK(vkMapMemory(dev, readback_mem, 0, fb_bytes, 0, &readback_ptr));

    // Create shader modules + pipeline layout.
    VkShaderModuleCreateInfo vs_ci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = vert_bytes,
        .pCode = vert_code,
    };
    VkShaderModule vs_mod = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(dev, &vs_ci, NULL, &vs_mod));

    VkShaderModuleCreateInfo fs_ci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = frag_bytes,
        .pCode = frag_code,
    };
    VkShaderModule fs_mod = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(dev, &fs_ci, NULL, &fs_mod));

    VkPushConstantRange pc_range = {
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset = 0,
        .size = sizeof(ShadertoyPushConstants),
    };
    VkPipelineLayoutCreateInfo pl_ci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pc_range,
    };
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(dev, &pl_ci, NULL, &pipe_layout));

    VkPipelineShaderStageCreateInfo stages[2] = {
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = vs_mod,
            .pName = "main",
        },
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
            .module = fs_mod,
            .pName = "main",
        },
    };
    VkPipelineVertexInputStateCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
    };
    VkPipelineInputAssemblyStateCreateInfo ia = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };
    VkViewport vp = {
        .x = 0.0f,
        .y = 0.0f,
        .width = (float)width,
        .height = (float)height,
        .minDepth = 0.0f,
        .maxDepth = 1.0f,
    };
    VkRect2D sc = {.offset = {0, 0}, .extent = {width, height}};
    VkPipelineViewportStateCreateInfo vps = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .pViewports = &vp,
        .scissorCount = 1,
        .pScissors = &sc,
    };
    VkPipelineRasterizationStateCreateInfo rs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .lineWidth = 1.0f,
    };
    VkPipelineMultisampleStateCreateInfo ms = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    VkPipelineColorBlendAttachmentState cb_att = {
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
    };
    VkPipelineColorBlendStateCreateInfo cbs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &cb_att,
    };
    VkPipelineRenderingCreateInfo rend_ci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = 1,
        .pColorAttachmentFormats = &color_fmt,
    };
    VkPipelineCreationFeedback pipe_fb = {0};
    VkPipelineCreationFeedback stage_fbs[2] = {{0}, {0}};
    VkPipelineCreationFeedbackCreateInfo pcf_ci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO,
        .pNext = &rend_ci,
        .pPipelineCreationFeedback = &pipe_fb,
        .pipelineStageCreationFeedbackCount = 2,
        .pPipelineStageCreationFeedbacks = stage_fbs,
    };
    VkGraphicsPipelineCreateInfo gp_ci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = has_pcf ? (const void*)&pcf_ci : (const void*)&rend_ci,
        .stageCount = 2,
        .pStages = stages,
        .pVertexInputState = &vi,
        .pInputAssemblyState = &ia,
        .pViewportState = &vps,
        .pRasterizationState = &rs,
        .pMultisampleState = &ms,
        .pColorBlendState = &cbs,
        .layout = pipe_layout,
        .renderPass = VK_NULL_HANDLE,
    };

    uint64_t rss_before_kib = 0;
    uint64_t hwm_before_kib = 0;
    read_proc_rss_kib(&rss_before_kib, &hwm_before_kib);

    VkPipeline pipeline = VK_NULL_HANDLE;
    double compile_t0 = now_ms();
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gp_ci, NULL, &pipeline));
    double compile_wall_ms = now_ms() - compile_t0;

    uint64_t rss_after_compile_kib = 0;
    uint64_t hwm_after_compile_kib = 0;
    read_proc_rss_kib(&rss_after_compile_kib, &hwm_after_compile_kib);

    double compile_fb_ms = -1.0;
    if (has_pcf && (pipe_fb.flags & VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT)) {
        compile_fb_ms = (double)pipe_fb.duration * 1e-6;
    }

    // Command pool + command buffer.
    VkCommandPoolCreateInfo cp_ci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = gfx_qf,
    };
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(dev, &cp_ci, NULL, &cmd_pool));

    VkCommandBufferAllocateInfo cb_ai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cb_ai, &cb));

    // Render helper: 1 warmup frame + N timed steady-state frames.
    // Note: Lavapipe compiles shaders lazily on first draw rather than in
    // vkCreateGraphicsPipelines, so measuring warmup frame 0 separately lets
    // us report both pipeline-creation time AND first-draw JIT compilation time!
    double first_frame_ms = 0.0;
    double steady_total_ms = 0.0;
    uint32_t total_runs = frames + 1; // index 0 = warmup, 1..=frames = timed

    for (uint32_t f_idx = 0; f_idx < total_runs; f_idx++) {
        uint32_t sim_frame = (f_idx == 0) ? 0 : (f_idx - 1);
        ShadertoyPushConstants pc = {
            .iResolution = {(float)width, (float)height, 1.0f},
            .iTime = time_start + (float)sim_frame * dt,
            .iTimeDelta = dt,
            .iFrame = (int32_t)sim_frame,
            ._pad0 = 0.0f,
            ._pad1 = 0.0f,
            .iMouse = {0.0f, 0.0f, 0.0f, 0.0f},
        };
        int do_readback = (f_idx + 1 == total_runs);

        VK_CHECK(vkResetCommandBuffer(cb, 0));
        VkCommandBufferBeginInfo bi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));

        VkImageMemoryBarrier to_att = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = 0,
            .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = color_img,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        };
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0, NULL, 0, NULL, 1,
                             &to_att);

        VkRenderingAttachmentInfo color_att = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = color_view,
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        };
        VkRenderingInfo rend_info = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = {{0, 0}, {width, height}},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &color_att,
        };
        vkCmdBeginRendering(cb, &rend_info);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        vkCmdPushConstants(cb, pipe_layout,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                           sizeof(pc), &pc);
        vkCmdDraw(cb, 3, 1, 0, 0);
        vkCmdEndRendering(cb);

        if (do_readback) {
            VkImageMemoryBarrier to_src = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = color_img,
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
            };
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &to_src);

            VkBufferImageCopy bic = {
                .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                .imageExtent = {width, height, 1},
            };
            vkCmdCopyImageToBuffer(cb, color_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback_buf,
                                   1, &bic);

            VkMemoryBarrier to_host = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
            };
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                                 1, &to_host, 0, NULL, 0, NULL);
        }

        VK_CHECK(vkEndCommandBuffer(cb));

        VkSubmitInfo si = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cb,
        };
        double ft0 = now_ms();
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));
        double f_ms = now_ms() - ft0;

        if (f_idx == 0) {
            first_frame_ms = f_ms;
        } else {
            steady_total_ms += f_ms;
        }
    }

    uint64_t rss_end_kib = 0;
    uint64_t peak_rss_kib = 0;
    read_proc_rss_kib(&rss_end_kib, &peak_rss_kib);

    const uint8_t* rgba = (const uint8_t*)readback_ptr;
    uint64_t hash = fnv1a_rgb(rgba, width, height);
    if (ppm_path) {
        write_ppm(ppm_path, rgba, width, height);
    }

    double ms_per_frame = steady_total_ms / (double)frames;
    double steady_fps = (ms_per_frame > 0.0) ? (1000.0 / ms_per_frame) : 0.0;

    printf("BENCH_RESULT label=%s device=\"%s\" res=%ux%u frames=%u "
           "compile_ms=%.3f compile_fb_ms=%.3f first_frame_ms=%.3f "
           "steady_fps=%.3f ms_per_frame=%.3f "
           "rss_before_kib=%llu rss_compile_kib=%llu peak_rss_kib=%llu "
           "fnv1a=0x%016llx\n",
           label, pd_props.deviceName, width, height, frames, compile_wall_ms, compile_fb_ms,
           first_frame_ms, steady_fps, ms_per_frame, (unsigned long long)rss_before_kib,
           (unsigned long long)hwm_after_compile_kib, (unsigned long long)peak_rss_kib,
           (unsigned long long)hash);

    vkUnmapMemory(dev, readback_mem);
    vkDestroyCommandPool(dev, cmd_pool, NULL);
    vkDestroyPipeline(dev, pipeline, NULL);
    vkDestroyPipelineLayout(dev, pipe_layout, NULL);
    vkDestroyShaderModule(dev, fs_mod, NULL);
    vkDestroyShaderModule(dev, vs_mod, NULL);
    vkDestroyBuffer(dev, readback_buf, NULL);
    vkFreeMemory(dev, readback_mem, NULL);
    vkDestroyImageView(dev, color_view, NULL);
    vkDestroyImage(dev, color_img, NULL);
    vkFreeMemory(dev, color_mem, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(instance, NULL);
    free(vert_code);
    free(frag_code);
    return 0;
}
