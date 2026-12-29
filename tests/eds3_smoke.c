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

// VK_EXT_extended_dynamic_state3 subset: depthClampEnable, polygonMode,
// colorWriteMask, colorBlendEnable, colorBlendEquation, sampleMask,
// alphaToCoverageEnable, alphaToOneEnable and logicOpEnable are advertised and
// wired. Dynamic values must override the static pipeline state on the next
// draw, and a fresh command buffer that never sets them must fall back to the
// static state (no stale leak).
#include <stddef.h>
#include <stdint.h>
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

#define W 64
#define H 64

typedef struct {
    float x, y;
    float r, g, b;
} Vertex;

static uint32_t* read_spv(const char* path, size_t* out_bytes) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Failed to open SPIR-V file: %s\n", path);
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint32_t* buf = (uint32_t*)malloc((size_t)sz);
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        fprintf(stderr, "Failed to read SPIR-V file: %s\n", path);
        exit(1);
    }
    fclose(f);
    *out_bytes = (size_t)sz;
    return buf;
}

typedef struct {
    VkImage image;
    VkDeviceMemory mem;
    VkImageView view;
} ImageAlloc;

static VkSampleCountFlagBits img_samples = VK_SAMPLE_COUNT_1_BIT;

static ImageAlloc create_image_2d(VkDevice dev, VkFormat fmt, VkImageUsageFlags usage,
                                  VkImageAspectFlags aspect) {
    ImageAlloc out = {0};
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = fmt,
        .extent = {W, H, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = img_samples,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VkMemoryRequirements req = {0};
    if (vkCreateImage(dev, &ici, NULL, &out.image) != VK_SUCCESS) {
        fprintf(stderr, "FAIL: vkCreateImage\n");
        exit(1);
    }
    vkGetImageMemoryRequirements(dev, out.image, &req);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = 0,
    };
    if (vkAllocateMemory(dev, &mai, NULL, &out.mem) != VK_SUCCESS ||
        vkBindImageMemory(dev, out.image, out.mem, 0) != VK_SUCCESS) {
        fprintf(stderr, "FAIL: image memory\n");
        exit(1);
    }
    VkImageViewCreateInfo ivci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = out.image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = fmt,
        .subresourceRange = {aspect, 0, 1, 0, 1},
    };
    if (vkCreateImageView(dev, &ivci, NULL, &out.view) != VK_SUCCESS) {
        fprintf(stderr, "FAIL: vkCreateImageView\n");
        exit(1);
    }
    return out;
}

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    void* mapped;
} BufAlloc;

static BufAlloc create_buf(VkDevice dev, VkDeviceSize size, VkBufferUsageFlags usage) {
    BufAlloc b = {0};
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkMemoryRequirements req = {0};
    if (vkCreateBuffer(dev, &bci, NULL, &b.buf) != VK_SUCCESS) {
        fprintf(stderr, "FAIL: vkCreateBuffer\n");
        exit(1);
    }
    vkGetBufferMemoryRequirements(dev, b.buf, &req);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = 0,
    };
    if (vkAllocateMemory(dev, &mai, NULL, &b.mem) != VK_SUCCESS ||
        vkBindBufferMemory(dev, b.buf, b.mem, 0) != VK_SUCCESS ||
        vkMapMemory(dev, b.mem, 0, size, 0, &b.mapped) != VK_SUCCESS) {
        fprintf(stderr, "FAIL: buffer memory\n");
        exit(1);
    }
    return b;
}

static VkDevice dev;
static VkQueue queue;
static VkCommandBuffer cb;
static VkPipeline pipeline;
static VkPipeline pipeline_static;
static VkPipeline pipeline_clip;
static BufAlloc vb_clip;
static VkPipelineLayout pipe_layout;
static BufAlloc vb;
static BufAlloc readback;
static ImageAlloc color_img;
static ImageAlloc depth_img;
static PFN_vkCmdSetPolygonModeEXT pfn_set_polygon_mode;
static PFN_vkCmdSetDepthClampEnableEXT pfn_set_depth_clamp;

// One cleared draw. set_polygon/set_clamp < 0 means: do not set the dynamic
// state in this command buffer at all.
static int draw_case(int set_polygon, int set_clamp, float z, const char* name,
                     int expect_center_lit, int expect_any_lit) {
    VkRenderingAttachmentInfo color_att = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = color_img.view,
        .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue = {.color = {.float32 = {0.0f, 0.0f, 0.0f, 1.0f}}},
    };
    VkRenderingAttachmentInfo depth_att = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = depth_img.view,
        .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue = {.depthStencil = {.depth = 1.0f, .stencil = 0}},
    };
    VkRenderingInfo ri = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = {{0, 0}, {W, H}},
        .layerCount = 1,
        .colorAttachmentCount = 1,
        .pColorAttachments = &color_att,
        .pDepthAttachment = &depth_att,
    };
    VkBufferImageCopy region = {
        .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .imageExtent = {W, H, 1},
    };
    VkViewport vp = {0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f};
    VkRect2D sc = {{0, 0}, {W, H}};
    VkDeviceSize vb_off = 0;

    VK_CHECK(vkResetCommandBuffer(cb, 0));
    VK_CHECK(vkBeginCommandBuffer(
        cb, &(VkCommandBufferBeginInfo){.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
    vkCmdBeginRendering(cb, &ri);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                      set_polygon == -2 ? pipeline_static : pipeline);
    vkCmdSetViewport(cb, 0, 1, &vp);
    vkCmdSetScissor(cb, 0, 1, &sc);
    vkCmdBindVertexBuffers(cb, 0, 1, &vb.buf, &vb_off);
    vkCmdPushConstants(cb, pipe_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(float), &z);
    if (set_polygon >= 0) {
        pfn_set_polygon_mode(cb, (VkPolygonMode)set_polygon);
    }
    if (set_clamp >= 0) {
        pfn_set_depth_clamp(cb, set_clamp ? VK_TRUE : VK_FALSE);
    }
    vkCmdDraw(cb, 3, 1, 0, 0);
    vkCmdEndRendering(cb);
    vkCmdCopyImageToBuffer(cb, color_img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           readback.buf, 1, &region);
    VK_CHECK(vkEndCommandBuffer(cb));

    VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFence(dev, &fci, NULL, &fence));
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cb,
    };
    VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
    VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
    vkDestroyFence(dev, fence, NULL);

    const uint8_t* rgba = (const uint8_t*)readback.mapped;
    const uint8_t* center = rgba + ((size_t)(H / 2) * W + W / 2) * 4;
    int center_lit = (center[0] + center[1] + center[2]) > 0;
    long lit = 0;
    for (int i = 0; i < W * H; i++) {
        if (rgba[i * 4] + rgba[i * 4 + 1] + rgba[i * 4 + 2] > 0) {
            lit++;
        }
    }
    printf("case %-28s center_lit=%d lit_pixels=%ld\n", name, center_lit, lit);
    if (center_lit != expect_center_lit || (lit > 0) != expect_any_lit) {
        fprintf(stderr, "FAIL: %s center_lit=%d (want %d) lit=%ld (want any=%d)\n", name,
                center_lit, expect_center_lit, lit, expect_any_lit);
        return 1;
    }
    return 0;
}

// Same render pass, same pipeline: LINE then FILL. A stale GraphicsDrawState
// slot (missing gfx_state_dirty on SetPolygonModeEXT) leaves center empty.
static int draw_toggle_case(void) {
    VkRenderingAttachmentInfo color_att = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = color_img.view,
        .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue = {.color = {.float32 = {0.0f, 0.0f, 0.0f, 1.0f}}},
    };
    VkRenderingAttachmentInfo depth_att = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = depth_img.view,
        .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue = {.depthStencil = {.depth = 1.0f, .stencil = 0}},
    };
    VkRenderingInfo ri = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = {{0, 0}, {W, H}},
        .layerCount = 1,
        .colorAttachmentCount = 1,
        .pColorAttachments = &color_att,
        .pDepthAttachment = &depth_att,
    };
    VkBufferImageCopy region = {
        .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .imageExtent = {W, H, 1},
    };
    VkViewport vp = {0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f};
    VkRect2D sc = {{0, 0}, {W, H}};
    VkDeviceSize vb_off = 0;
    float z = 0.5f;
    VK_CHECK(vkResetCommandBuffer(cb, 0));
    VK_CHECK(vkBeginCommandBuffer(
        cb, &(VkCommandBufferBeginInfo){.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
    vkCmdBeginRendering(cb, &ri);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    vkCmdSetViewport(cb, 0, 1, &vp);
    vkCmdSetScissor(cb, 0, 1, &sc);
    vkCmdBindVertexBuffers(cb, 0, 1, &vb.buf, &vb_off);
    vkCmdPushConstants(cb, pipe_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(float), &z);
    pfn_set_depth_clamp(cb, VK_FALSE);
    pfn_set_polygon_mode(cb, VK_POLYGON_MODE_LINE);
    vkCmdDraw(cb, 3, 1, 0, 0);
    pfn_set_polygon_mode(cb, VK_POLYGON_MODE_FILL);
    vkCmdDraw(cb, 3, 1, 0, 0);
    vkCmdEndRendering(cb);
    vkCmdCopyImageToBuffer(cb, color_img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           readback.buf, 1, &region);
    VK_CHECK(vkEndCommandBuffer(cb));
    VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFence(dev, &fci, NULL, &fence));
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cb,
    };
    VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
    VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
    vkDestroyFence(dev, fence, NULL);
    const uint8_t* rgba = (const uint8_t*)readback.mapped;
    const uint8_t* center = rgba + ((size_t)(H / 2) * W + W / 2) * 4;
    int center_lit = (center[0] + center[1] + center[2]) > 0;
    printf("case %-28s center_lit=%d\n", "toggle_line_to_fill_same_rp", center_lit);
    if (!center_lit) {
        fprintf(stderr, "FAIL: toggle_line_to_fill_same_rp center empty (stale slot)\n");
        return 1;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// vkCmdSetColorWriteMaskEXT cases. Both attachments are cleared to
// (51, 102, 153, 204) and the triangle is opaque white, so every channel shows
// whether it was written.
// ---------------------------------------------------------------------------
#define WM_R VK_COLOR_COMPONENT_R_BIT
#define WM_G VK_COLOR_COMPONENT_G_BIT
#define WM_B VK_COLOR_COMPONENT_B_BIT
#define WM_A VK_COLOR_COMPONENT_A_BIT
#define WM_ALL (WM_R | WM_G | WM_B | WM_A)

static const uint8_t WM_CLEAR[4] = {51, 102, 153, 204};
static const uint8_t WM_WHITE[4] = {255, 255, 255, 255};
static const uint8_t WM_ONLY_R[4] = {255, 102, 153, 204};
static const uint8_t WM_ONLY_G[4] = {51, 255, 153, 204};

static PFN_vkCmdSetColorWriteMaskEXT pfn_set_write_mask;
static VkPipeline wm_one;             // 1 attachment, dynamic write mask (static 0xF)
static VkPipeline wm_one_static_zero; // 1 attachment, dynamic write mask (static 0)
static VkPipeline wm_one_fixed;       // 1 attachment, static 0xF
static VkPipeline wm_two;       // 2 attachments, dynamic write mask
static VkPipeline wm_logic;     // logicOp COPY_INVERTED, dynamic write mask
static VkPipeline wm_gs;        // geometry shader to layer 1, dynamic write mask
static ImageAlloc wm_img[2];
static ImageAlloc wm_layered;
static VkImageView wm_layered_view;
static BufAlloc wm_vb;
static BufAlloc wm_readback;
static BufAlloc wm_indirect;
static VkCommandBuffer wm_secondary;

static VkImageView wm_array_view(VkImage image) {
    VkImageViewCreateInfo ivci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 2},
    };
    VkImageView view = VK_NULL_HANDLE;
    if (vkCreateImageView(dev, &ivci, NULL, &view) != VK_SUCCESS) {
        fprintf(stderr, "FAIL: vkCreateImageView (layered)\n");
        exit(1);
    }
    return view;
}

static void wm_create_layered(void) {
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .extent = {W, H, 1},
        .mipLevels = 1,
        .arrayLayers = 2,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VkMemoryRequirements req = {0};
    if (vkCreateImage(dev, &ici, NULL, &wm_layered.image) != VK_SUCCESS) {
        fprintf(stderr, "FAIL: vkCreateImage (layered)\n");
        exit(1);
    }
    vkGetImageMemoryRequirements(dev, wm_layered.image, &req);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = 0,
    };
    if (vkAllocateMemory(dev, &mai, NULL, &wm_layered.mem) != VK_SUCCESS ||
        vkBindImageMemory(dev, wm_layered.image, wm_layered.mem, 0) != VK_SUCCESS) {
        fprintf(stderr, "FAIL: layered image memory\n");
        exit(1);
    }
    wm_layered_view = wm_array_view(wm_layered.image);
}

static VkRenderingAttachmentInfo wm_attachment(VkImageView view) {
    VkRenderingAttachmentInfo att = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = view,
        .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue = {.color = {.float32 = {0.2f, 0.4f, 0.6f, 0.8f}}},
    };
    return att;
}

// colors == 0 selects the 2-layer attachment.
static void wm_begin_rendering(uint32_t colors, VkRenderingFlags flags) {
    VkRenderingAttachmentInfo atts[2] = {
        wm_attachment(colors ? wm_img[0].view : wm_layered_view),
        wm_attachment(wm_img[1].view),
    };
    VkRenderingInfo ri = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .flags = flags,
        .renderArea = {{0, 0}, {W, H}},
        .layerCount = colors ? 1 : 2,
        .colorAttachmentCount = colors ? colors : 1,
        .pColorAttachments = atts,
    };
    vkCmdBeginRendering(cb, &ri);
}

static int wm_begin_cb(void) {
    VK_CHECK(vkResetCommandBuffer(cb, 0));
    VK_CHECK(vkBeginCommandBuffer(
        cb, &(VkCommandBufferBeginInfo){.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
    return 0;
}

static void wm_bind(VkCommandBuffer target, VkPipeline pipe) {
    VkViewport vp = {0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f};
    VkRect2D sc = {{0, 0}, {W, H}};
    VkDeviceSize off = 0;
    float z = 0.5f;
    vkCmdBindPipeline(target, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdSetViewport(target, 0, 1, &vp);
    vkCmdSetScissor(target, 0, 1, &sc);
    vkCmdBindVertexBuffers(target, 0, 1, &wm_vb.buf, &off);
    vkCmdPushConstants(target, pipe_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(float), &z);
}

static void wm_set_one(uint32_t first, VkColorComponentFlags mask) {
    pfn_set_write_mask(cb, first, 1, &mask);
}

// Ends rendering, copies `colors` attachments (0: both layers) and submits.
static int wm_submit(uint32_t colors) {
    vkCmdEndRendering(cb);
    for (uint32_t i = 0; i < (colors ? colors : 2); i++) {
        VkBufferImageCopy region = {
            .bufferOffset = (VkDeviceSize)i * W * H * 4,
            .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, colors ? 0 : i, 1},
            .imageExtent = {W, H, 1},
        };
        vkCmdCopyImageToBuffer(cb, colors ? wm_img[i].image : wm_layered.image,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, wm_readback.buf, 1, &region);
    }
    VK_CHECK(vkEndCommandBuffer(cb));
    VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFence(dev, &fci, NULL, &fence));
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cb,
    };
    VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
    VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
    vkDestroyFence(dev, fence, NULL);
    return 0;
}

// Checks the center pixel of attachment (or layer) `index`.
static int wm_expect(const char* name, uint32_t index, const uint8_t want[4]) {
    const uint8_t* got = (const uint8_t*)wm_readback.mapped + (size_t)index * W * H * 4 +
                         ((size_t)(H / 2) * W + W / 2) * 4;
    int ok = memcmp(got, want, 4) == 0;
    printf("case %-34s target%u=(%u,%u,%u,%u)\n", name, index, got[0], got[1], got[2], got[3]);
    if (!ok) {
        fprintf(stderr, "FAIL: %s target%u got (%u,%u,%u,%u) want (%u,%u,%u,%u)\n", name, index,
                got[0], got[1], got[2], got[3], want[0], want[1], want[2], want[3]);
        return 1;
    }
    return 0;
}

static int wm_single(const char* name, VkColorComponentFlags mask, const uint8_t want[4]) {
    if (wm_begin_cb()) return 1;
    wm_begin_rendering(1, 0);
    wm_bind(cb, wm_one);
    wm_set_one(0, mask);
    vkCmdDraw(cb, 3, 1, 0, 0);
    if (wm_submit(1)) return 1;
    return wm_expect(name, 0, want);
}

// Dynamic WM_ALL must override static colorWriteMask = 0 (replacement `=`, not `&=` masking).
static int wm_override_static_zero(void) {
    if (wm_begin_cb()) return 1;
    wm_begin_rendering(1, 0);
    wm_bind(cb, wm_one_static_zero);
    wm_set_one(0, WM_ALL);
    vkCmdDraw(cb, 3, 1, 0, 0);
    if (wm_submit(1)) return 1;
    return wm_expect("writemask_override_static_zero", 0, WM_WHITE);
}

// Two draws in one render pass: a missing dirty flag would reuse the first
// draw's state slot.
static int wm_toggle(void) {
    if (wm_begin_cb()) return 1;
    wm_begin_rendering(1, 0);
    wm_bind(cb, wm_one);
    wm_set_one(0, 0);
    vkCmdDraw(cb, 3, 1, 0, 0);
    wm_set_one(0, WM_R);
    vkCmdDraw(cb, 3, 1, 0, 0);
    if (wm_submit(1)) return 1;
    return wm_expect("writemask_toggle_same_rp", 0, WM_ONLY_R);
}

// A pipeline with static state must not pick up an earlier dynamic value.
static int wm_static_after_dynamic(void) {
    if (wm_begin_cb()) return 1;
    wm_begin_rendering(1, 0);
    wm_bind(cb, wm_one);
    wm_set_one(0, 0);
    vkCmdDraw(cb, 3, 1, 0, 0);
    wm_bind(cb, wm_one_fixed);
    vkCmdDraw(cb, 3, 1, 0, 0);
    if (wm_submit(1)) return 1;
    return wm_expect("writemask_static_pipe_after_dynamic", 0, WM_WHITE);
}

static int wm_two_case(const char* name, const VkColorComponentFlags* masks,
                       const uint8_t want0[4], const uint8_t want1[4]) {
    if (wm_begin_cb()) return 1;
    wm_begin_rendering(2, 0);
    wm_bind(cb, wm_two);
    pfn_set_write_mask(cb, 0, 2, masks);
    vkCmdDraw(cb, 3, 1, 0, 0);
    if (wm_submit(2)) return 1;
    return wm_expect(name, 0, want0) | wm_expect(name, 1, want1);
}

static int wm_partial_range(void) {
    const VkColorComponentFlags all[2] = {WM_ALL, WM_ALL};
    if (wm_begin_cb()) return 1;
    wm_begin_rendering(2, 0);
    wm_bind(cb, wm_two);
    pfn_set_write_mask(cb, 0, 2, all);
    wm_set_one(1, 0);
    vkCmdDraw(cb, 3, 1, 0, 0);
    if (wm_submit(2)) return 1;
    return wm_expect("writemask_partial_range", 0, WM_WHITE) |
           wm_expect("writemask_partial_range", 1, WM_CLEAR);
}

// Out-of-range ranges are invalid usage; the driver must clamp or ignore them.
static int wm_clamp(void) {
    VkColorComponentFlags masks[12] = {WM_R, WM_G};
    const VkColorComponentFlags zero[4] = {0};
    if (wm_begin_cb()) return 1;
    wm_begin_rendering(2, 0);
    wm_bind(cb, wm_two);
    pfn_set_write_mask(cb, 0, 12, masks);
    pfn_set_write_mask(cb, 8, 4, zero);
    pfn_set_write_mask(cb, UINT32_MAX, 2, zero);
    pfn_set_write_mask(cb, 1, 0, zero);
    vkCmdDraw(cb, 3, 1, 0, 0);
    if (wm_submit(2)) return 1;
    return wm_expect("writemask_clamp", 0, WM_ONLY_R) | wm_expect("writemask_clamp", 1, WM_ONLY_G);
}

// Driver fallback only: drawing without setting the dynamic state is invalid
// usage, so this runs on VROOOM alone. A mask set by the previous command
// buffer must not survive into the next one.
static int wm_unset_uses_static(void) {
    if (wm_single("writemask_unset_prior", 0, WM_CLEAR)) return 1;
    if (wm_begin_cb()) return 1;
    wm_begin_rendering(1, 0);
    wm_bind(cb, wm_one);
    vkCmdDraw(cb, 3, 1, 0, 0);
    if (wm_submit(1)) return 1;
    return wm_expect("writemask_unset_uses_static", 0, WM_WHITE);
}

static int wm_secondary_case(void) {
    VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
    VkCommandBufferInheritanceRenderingInfo inherit_rendering = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO,
        .colorAttachmentCount = 1,
        .pColorAttachmentFormats = &fmt,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    VkCommandBufferInheritanceInfo inherit = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
        .pNext = &inherit_rendering,
    };
    VkCommandBufferBeginInfo begin = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT,
        .pInheritanceInfo = &inherit,
    };
    const VkColorComponentFlags mask = WM_R;
    VK_CHECK(vkBeginCommandBuffer(wm_secondary, &begin));
    wm_bind(wm_secondary, wm_one);
    pfn_set_write_mask(wm_secondary, 0, 1, &mask);
    vkCmdDraw(wm_secondary, 3, 1, 0, 0);
    VK_CHECK(vkEndCommandBuffer(wm_secondary));
    if (wm_begin_cb()) return 1;
    wm_begin_rendering(1, VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT);
    vkCmdExecuteCommands(cb, 1, &wm_secondary);
    if (wm_submit(1)) return 1;
    return wm_expect("writemask_paths_secondary", 0, WM_ONLY_R);
}

static int wm_indirect_case(void) {
    if (wm_begin_cb()) return 1;
    wm_begin_rendering(1, 0);
    wm_bind(cb, wm_one);
    wm_set_one(0, WM_R);
    vkCmdDrawIndirect(cb, wm_indirect.buf, 0, 1, sizeof(VkDrawIndirectCommand));
    if (wm_submit(1)) return 1;
    return wm_expect("writemask_paths_indirect", 0, WM_ONLY_R);
}

static int wm_gs_case(void) {
    if (wm_begin_cb()) return 1;
    wm_begin_rendering(0, 0);
    wm_bind(cb, wm_gs);
    wm_set_one(0, WM_R);
    vkCmdDraw(cb, 3, 1, 0, 0);
    if (wm_submit(0)) return 1;
    return wm_expect("writemask_paths_gs_layer", 0, WM_CLEAR) |
           wm_expect("writemask_paths_gs_layer", 1, WM_ONLY_R);
}

static int wm_logic_case(void) {
    // COPY_INVERTED of white is 0 in every channel the mask allows.
    const uint8_t want[4] = {0, 102, 153, 204};
    if (wm_begin_cb()) return 1;
    wm_begin_rendering(1, 0);
    wm_bind(cb, wm_logic);
    wm_set_one(0, WM_R);
    vkCmdDraw(cb, 3, 1, 0, 0);
    if (wm_submit(1)) return 1;
    return wm_expect("writemask_logic_op", 0, want);
}

static VkShaderModule wm_module(const char* path) {
    size_t sz = 0;
    uint32_t* code = read_spv(path, &sz);
    VkShaderModuleCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sz,
        .pCode = code,
    };
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(dev, &ci, NULL, &mod) != VK_SUCCESS) {
        fprintf(stderr, "FAIL: vkCreateShaderModule %s\n", path);
        exit(1);
    }
    free(code);
    return mod;
}

// ---------------------------------------------------------------------------
// vkCmdSetSampleMaskEXT, AlphaToCoverageEnableEXT and AlphaToOneEnableEXT.
// Red triangle with alpha 0.5 (or 0.0 / 0.75) over a transparent black clear,
// so the resolved center pixel shows both the covered samples and the alpha.
// ---------------------------------------------------------------------------
static PFN_vkCmdSetSampleMaskEXT pfn_set_sample_mask;
static PFN_vkCmdSetAlphaToCoverageEnableEXT pfn_set_a2c;
static PFN_vkCmdSetAlphaToOneEnableEXT pfn_set_a2o;
static ImageAlloc ms_color, ms_resolve;
static BufAlloc ms_vb;
static uint32_t ms_layer; // 1: draw to and read back layer 1 of wm_layered

// On VROOOM, dynamic pipelines pass a dangling pSampleMask, which must be ignored.
static int ms_dangling_mask;

static VkPipeline ms_pipeline_ex(const VkGraphicsPipelineCreateInfo* base,
                                 VkSampleCountFlagBits samples, int dynamic, VkBool32 a2c,
                                 VkBool32 a2o, VkSampleMask mask, int with_depth,
                                 const VkPipelineShaderStageCreateInfo* stages,
                                 uint32_t stage_count) {
    VkPipelineMultisampleStateCreateInfo ms = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = samples,
        .pSampleMask = dynamic && ms_dangling_mask ? (const VkSampleMask*)(uintptr_t)4 : &mask,
        .alphaToCoverageEnable = a2c,
        .alphaToOneEnable = a2o,
    };
    VkDynamicState states[5] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                                VK_DYNAMIC_STATE_SAMPLE_MASK_EXT,
                                VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_EXT,
                                VK_DYNAMIC_STATE_ALPHA_TO_ONE_ENABLE_EXT};
    VkPipelineDynamicStateCreateInfo dyn = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = dynamic ? 5 : 2,
        .pDynamicStates = states,
    };
    VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
    VkPipelineRenderingCreateInfo prci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = 1,
        .pColorAttachmentFormats = &fmt,
        .depthAttachmentFormat = with_depth ? VK_FORMAT_D32_SFLOAT : VK_FORMAT_UNDEFINED,
    };
    VkPipelineDepthStencilStateCreateInfo dss = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_TRUE,
        .depthWriteEnable = VK_TRUE,
        .depthCompareOp = VK_COMPARE_OP_LESS,
    };
    VkGraphicsPipelineCreateInfo ci = *base;
    ci.pNext = &prci;
    ci.stageCount = stage_count;
    ci.pStages = stages;
    ci.pMultisampleState = &ms;
    ci.pDepthStencilState = with_depth ? &dss : NULL;
    ci.pDynamicState = &dyn;
    VkPipeline out = VK_NULL_HANDLE;
    if (vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &out) != VK_SUCCESS) {
        fprintf(stderr, "FAIL: multisample pipeline\n");
        exit(1);
    }
    return out;
}

static VkPipeline ms_pipeline(const VkGraphicsPipelineCreateInfo* base, VkSampleCountFlagBits samples,
                              int dynamic, VkBool32 a2c, VkBool32 a2o, VkSampleMask mask,
                              const VkPipelineShaderStageCreateInfo* stages, uint32_t stage_count) {
    return ms_pipeline_ex(base, samples, dynamic, a2c, a2o, mask, 0, stages, stage_count);
}

static void ms_bind(VkPipeline pipe) {
    VkDeviceSize off = 0;
    wm_bind(cb, pipe);
    vkCmdBindVertexBuffers(cb, 0, 1, &ms_vb.buf, &off);
}

static void ms_begin(VkSampleCountFlagBits samples, VkPipeline pipe) {
    VkRenderingAttachmentInfo att = wm_attachment(ms_resolve.view);
    memset(&att.clearValue, 0, sizeof(att.clearValue));
    if (samples != VK_SAMPLE_COUNT_1_BIT) {
        att.imageView = ms_color.view;
        att.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
        att.resolveImageView = ms_resolve.view;
        att.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    }
    if (ms_layer) {
        att.imageView = wm_layered_view;
    }
    VkRenderingInfo ri = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = {{0, 0}, {W, H}},
        .layerCount = ms_layer + 1,
        .colorAttachmentCount = 1,
        .pColorAttachments = &att,
    };
    if (wm_begin_cb()) exit(1);
    vkCmdBeginRendering(cb, &ri);
    ms_bind(pipe);
}

static void ms_set(VkSampleMask mask, VkBool32 a2c, VkBool32 a2o) {
    pfn_set_sample_mask(cb, VK_SAMPLE_COUNT_4_BIT, &mask);
    pfn_set_a2c(cb, a2c);
    pfn_set_a2o(cb, a2o);
}

// first_vertex selects the alpha: 0 = 0.5, 3 = 0.0, 6 = 0.75, 9 = 1.0.
static void ms_draw(uint32_t first_vertex) { vkCmdDraw(cb, 3, 1, first_vertex, 0); }

static void ms_begin_depth(VkPipeline pipe) {
    VkRenderingAttachmentInfo att = wm_attachment(ms_resolve.view);
    memset(&att.clearValue, 0, sizeof(att.clearValue));
    VkRenderingAttachmentInfo depth_att = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = depth_img.view,
        .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue = {.depthStencil = {.depth = 1.0f, .stencil = 0}},
    };
    VkRenderingInfo ri = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = {{0, 0}, {W, H}},
        .layerCount = 1,
        .colorAttachmentCount = 1,
        .pColorAttachments = &att,
        .pDepthAttachment = &depth_att,
    };
    if (wm_begin_cb()) exit(1);
    vkCmdBeginRendering(cb, &ri);
    ms_bind(pipe);
}

static int ms_end(const char* name, int red, int alpha) {
    vkCmdEndRendering(cb);
    VkBufferImageCopy region = {
        .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, ms_layer, 1},
        .imageExtent = {W, H, 1},
    };
    vkCmdCopyImageToBuffer(cb, ms_layer ? wm_layered.image : ms_resolve.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           wm_readback.buf, 1, &region);
    VK_CHECK(vkEndCommandBuffer(cb));
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cb,
    };
    VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(queue));
    const uint8_t* p = (const uint8_t*)wm_readback.mapped + ((size_t)(H / 2) * W + W / 2) * 4;
    printf("case %-34s center=(%u,%u,%u,%u)\n", name, p[0], p[1], p[2], p[3]);
    if (abs(p[0] - red) > 1 || p[1] != 0 || p[2] != 0 || abs(p[3] - alpha) > 1) {
        fprintf(stderr, "FAIL: %s want (%d,0,0,%d)\n", name, red, alpha);
        return 1;
    }
    return 0;
}

static int ms_run(const VkGraphicsPipelineCreateInfo* base, const char* frag_path,
                  const char* geom_path, int is_vrooom, int run_neg) {
    VkShaderModule frag = wm_module(frag_path);
    VkShaderModule geom = wm_module(geom_path);
    VkPipelineShaderStageCreateInfo stages[3] = {base->pStages[0], base->pStages[1],
                                                 base->pStages[1]};
    stages[1].module = frag;
    stages[2].stage = VK_SHADER_STAGE_GEOMETRY_BIT;
    stages[2].module = geom;
    ms_dangling_mask = is_vrooom && run_neg;

    const VkSampleCountFlagBits x1 = VK_SAMPLE_COUNT_1_BIT, x4 = VK_SAMPLE_COUNT_4_BIT;
    VkPipeline dyn = ms_pipeline(base, x4, 1, 0, 0, 0, stages, 2);
    VkPipeline dyn_on = ms_pipeline(base, x4, 1, 1, 1, 0, stages, 2);
    VkPipeline dyn_1x = ms_pipeline(base, x1, 1, 0, 0, 0, stages, 2);
    VkPipeline dyn_1x_depth = ms_pipeline_ex(base, x1, 1, 0, 0, 0, 1, stages, 2);
    VkPipeline dyn_gs = ms_pipeline(base, x1, 1, 0, 0, 0, stages, 3);
    VkPipeline fixed = ms_pipeline(base, x4, 0, 1, 0, 0xF, stages, 2);

    ms_resolve = create_image_2d(dev, VK_FORMAT_R8G8B8A8_UNORM,
                                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                 VK_IMAGE_ASPECT_COLOR_BIT);
    img_samples = x4;
    ms_color = create_image_2d(dev, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                               VK_IMAGE_ASPECT_COLOR_BIT);
    img_samples = x1;
    Vertex verts[12];
    const float alphas[4] = {0.5f, 0.0f, 0.75f, 1.0f};
    for (int i = 0; i < 12; i++) {
        const float a = alphas[i / 3];
        verts[i] = (Vertex){i % 3 == 0 ? 0.0f : (i % 3 == 1 ? -0.8f : 0.8f),
                            i % 3 == 0 ? -0.8f : 0.8f, 0.0f, 0.0f, a};
    }
    ms_vb = create_buf(dev, sizeof(verts), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    memcpy(ms_vb.mapped, verts, sizeof(verts));

    int rc = 0;
#define MS_CASE(name, samples, pipe, mask, a2c, a2o, vertex, red, alpha) \
    ms_begin(samples, pipe);                                             \
    ms_set(mask, a2c, a2o);                                              \
    ms_draw(vertex);                                                     \
    rc |= ms_end(name, red, alpha)
    MS_CASE("a2c_dynamic_on", x4, dyn, 0xF, 1, 0, 0, 128, 64);
    MS_CASE("a2c_dynamic_off_over_static_on", x4, dyn_on, 0xF, 0, 0, 0, 255, 128);
    MS_CASE("a2o_dynamic_on", x4, dyn, 0xF, 0, 1, 0, 255, 255);
    MS_CASE("a2o_dynamic_off_over_static_on", x4, dyn_on, 0xF, 0, 0, 0, 255, 128);
    MS_CASE("a2c_then_a2o", x4, dyn, 0xF, 1, 1, 0, 128, 128);
    MS_CASE("sample_mask_zero", x4, dyn, 0, 0, 0, 0, 0, 0);
    MS_CASE("sample_mask_two_bits", x4, dyn, 0x5, 0, 0, 0, 128, 64);
    MS_CASE("sample_mask_high_bits_only", x4, dyn, 0xFFFFFFF0u, 0, 0, 0, 0, 0);
    MS_CASE("a2c_1x_alpha_zero", x1, dyn_1x, 0xF, 1, 0, 3, 0, 0);
    MS_CASE("a2c_1x_alpha_one", x1, dyn_1x, 0xF, 1, 0, 9, 255, 255);
    if (is_vrooom) {
        // Non-0/1 alpha under 1x MSAA alphaToCoverage is implementation-defined; pin VROOOM's threshold.
        MS_CASE("a2c_1x_alpha_three_quarters", x1, dyn_1x, 0xF, 1, 0, 6, 255, 191);
    }
    MS_CASE("a2o_1x", x1, dyn_1x, 0xF, 0, 1, 0, 255, 255);
    MS_CASE("sample_mask_1x_zero", x1, dyn_1x, 0, 0, 0, 0, 0, 0);
    // Layer 1 gets its own draw state.
    ms_layer = 1;
    MS_CASE("layer1_a2o", x1, dyn_gs, 0xF, 0, 1, 0, 255, 255);
    MS_CASE("layer1_a2c_alpha_zero", x1, dyn_gs, 0xF, 1, 0, 3, 0, 0);
    MS_CASE("layer1_sample_mask_zero", x1, dyn_gs, 0, 0, 0, 0, 0, 0);
    ms_layer = 0;
#undef MS_CASE

    // Active depth attachment + dynamic alphaToCoverageEnable (false -> true):
    // toggling a2c on must disable early-Z so an alpha=0 draw at z=0.25 does not
    // write depth and occlude a subsequent alpha=1 draw at z=0.5.
    {
        const VkSampleMask m1 = 1;
        float z_near = 0.25f, z_mid = 0.5f, z_far = 0.75f;
        ms_begin_depth(dyn_1x_depth);
        pfn_set_sample_mask(cb, x1, &m1);
        pfn_set_a2c(cb, VK_FALSE);
        pfn_set_a2o(cb, VK_FALSE);
        vkCmdPushConstants(cb, pipe_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(float), &z_near);
        ms_draw(3);
        vkCmdPushConstants(cb, pipe_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(float), &z_mid);
        ms_draw(9);
        rc |= ms_end("a2c_depth_off_writes_depth", 255, 0);

        ms_begin_depth(dyn_1x_depth);
        pfn_set_sample_mask(cb, x1, &m1);
        pfn_set_a2c(cb, VK_FALSE);
        pfn_set_a2o(cb, VK_FALSE);
        vkCmdPushConstants(cb, pipe_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(float), &z_far);
        ms_draw(3);
        pfn_set_a2c(cb, VK_TRUE);
        vkCmdPushConstants(cb, pipe_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(float), &z_near);
        ms_draw(3);
        pfn_set_a2c(cb, VK_FALSE);
        vkCmdPushConstants(cb, pipe_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(float), &z_mid);
        ms_draw(9);
        rc |= ms_end("a2c_depth_toggle_false_to_true", 255, 255);
    }

    // Only the named state changes between the two draws.
    ms_begin(x4, dyn);
    ms_set(0xF, 1, 0);
    ms_draw(0);
    pfn_set_a2c(cb, VK_FALSE);
    ms_draw(0);
    rc |= ms_end("toggle_a2c_between_draws", 255, 128);
    ms_begin(x4, dyn);
    ms_set(0xF, 0, 1);
    ms_draw(0);
    pfn_set_a2o(cb, VK_FALSE);
    ms_draw(0);
    rc |= ms_end("toggle_a2o_between_draws", 255, 128);
    ms_begin(x4, dyn);
    ms_set(0, 0, 0);
    ms_draw(0);
    const VkSampleMask all = 0xF;
    pfn_set_sample_mask(cb, x4, &all);
    ms_draw(0);
    rc |= ms_end("toggle_mask_between_draws", 255, 128);

    // A static pipeline keeps its own values after dynamic ones were set.
    ms_begin(x4, dyn);
    ms_set(0, 0, 1);
    ms_bind(fixed);
    ms_draw(0);
    rc |= ms_end("static_pipe_after_dynamic", 128, 64);
    if (is_vrooom && run_neg) {
        // Invalid usage, kept as a robustness check: nothing set in this command
        // buffer falls back to the pipeline values.
        ms_begin(x4, dyn_on);
        ms_draw(0);
        rc |= ms_end("unset_uses_pipeline_values", 128, 128);
    }

    VkPipeline pipes[6] = {dyn, dyn_on, dyn_1x, dyn_1x_depth, dyn_gs, fixed};
    for (int i = 0; i < 6; i++) {
        vkDestroyPipeline(dev, pipes[i], NULL);
    }
    vkDestroyShaderModule(dev, frag, NULL);
    vkDestroyShaderModule(dev, geom, NULL);
    ImageAlloc* imgs[2] = {&ms_color, &ms_resolve};
    for (int i = 0; i < 2; i++) {
        vkDestroyImageView(dev, imgs[i]->view, NULL);
        vkDestroyImage(dev, imgs[i]->image, NULL);
        vkFreeMemory(dev, imgs[i]->mem, NULL);
    }
    vkUnmapMemory(dev, ms_vb.mem);
    vkDestroyBuffer(dev, ms_vb.buf, NULL);
    vkFreeMemory(dev, ms_vb.mem, NULL);
    return rc;
}

static PFN_vkCmdSetColorWriteEnableEXT pfn_set_write_enable;

static int cwe_make(VkGraphicsPipelineCreateInfo ci, uint32_t colors, const VkBool32* enables,
                    int dynamic, int blend, int logic, VkPipeline* out) {
    VkPipelineColorWriteCreateInfoEXT cwci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_WRITE_CREATE_INFO_EXT,
        .attachmentCount = colors,
        .pColorWriteEnables = enables,
    };
    VkPipelineColorBlendAttachmentState att = {
        .blendEnable = blend ? VK_TRUE : VK_FALSE,
        .srcColorBlendFactor = VK_BLEND_FACTOR_ONE,
        .dstColorBlendFactor = VK_BLEND_FACTOR_ONE,
        .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
        .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
        .colorWriteMask = WM_ALL,
    };
    VkPipelineColorBlendAttachmentState atts[2] = {att, att};
    VkPipelineColorBlendStateCreateInfo cbs = *ci.pColorBlendState;
    cbs.pNext = &cwci;
    cbs.attachmentCount = colors;
    cbs.pAttachments = atts;
    cbs.logicOpEnable = logic ? VK_TRUE : VK_FALSE;
    cbs.logicOp = VK_LOGIC_OP_INVERT;
    VkPipelineRenderingCreateInfo prci = *(const VkPipelineRenderingCreateInfo*)ci.pNext;
    prci.colorAttachmentCount = colors;
    VkDynamicState states[4] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                                VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT,
                                VK_DYNAMIC_STATE_COLOR_WRITE_ENABLE_EXT};
    VkPipelineDynamicStateCreateInfo dyn = *ci.pDynamicState;
    dyn.dynamicStateCount = dynamic ? 4 : 2;
    dyn.pDynamicStates = states;
    ci.pNext = &prci;
    ci.pColorBlendState = &cbs;
    ci.pDynamicState = &dyn;
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, out));
    return 0;
}

// Dynamic pipelines need both states set; the write mask stays fully open.
static void cwe_bind(VkCommandBuffer target, VkPipeline pipe) {
    const VkColorComponentFlags masks[2] = {WM_ALL, WM_ALL};
    wm_bind(target, pipe);
    pfn_set_write_mask(target, 0, 2, masks);
}

// One draw per entry of `seq`; -1 leaves the dynamic state unset.
static int cwe_case(const char* name, VkPipeline pipe, uint32_t colors, int draws,
                    const int (*seq)[2], const uint8_t want0[4], const uint8_t want1[4]) {
    if (wm_begin_cb()) return 1;
    wm_begin_rendering(colors, 0);
    cwe_bind(cb, pipe);
    for (int d = 0; d < draws; d++) {
        if (seq[d][0] >= 0) {
            const VkBool32 en[2] = {(VkBool32)seq[d][0], (VkBool32)seq[d][1]};
            pfn_set_write_enable(cb, colors ? colors : 1, en);
        }
        vkCmdDraw(cb, 3, 1, 0, 0);
    }
    if (wm_submit(colors)) return 1;
    int rc = wm_expect(name, 0, want0);
    if (colors != 1) rc |= wm_expect(name, 1, want1);
    return rc;
}

static int cwe_run(const VkGraphicsPipelineCreateInfo* base, VkShaderModule geom, int is_vrooom,
                   int run_neg) {
    static const VkBool32 off[2] = {VK_FALSE, VK_FALSE}, second[2] = {VK_FALSE, VK_TRUE};
    static const uint8_t inverted[4] = {204, 153, 102, 51};
    static const int unset[][2] = {{-1, -1}}, dis[][2] = {{0, 0}}, en[][2] = {{1, 1}};
    static const int first_on[][2] = {{1, 0}}, second_on[][2] = {{0, 1}};
    static const int off_on[][2] = {{0, 0}, {1, 1}}, on_off[][2] = {{1, 1}, {0, 0}};
    static const int off_on_off[][2] = {{0, 0}, {1, 1}, {0, 0}};
    VkPipeline dyn1, dyn2, dyn_logic, dyn_gs, fixed, mrt, blend, logic;
    // `off` is chained into the dynamic pipelines too: dynamic state must ignore it.
    if (cwe_make(*base, 1, off, 1, 0, 0, &dyn1) || cwe_make(*base, 2, off, 1, 0, 0, &dyn2) ||
        cwe_make(*base, 1, off, 1, 0, 1, &dyn_logic) || cwe_make(*base, 1, off, 0, 0, 0, &fixed) ||
        cwe_make(*base, 2, second, 0, 0, 0, &mrt) || cwe_make(*base, 1, off, 0, 1, 0, &blend) ||
        cwe_make(*base, 1, off, 0, 0, 1, &logic)) {
        return 1;
    }
    VkPipelineShaderStageCreateInfo stages[3] = {base->pStages[0], base->pStages[1],
                                                 base->pStages[1]};
    stages[2].stage = VK_SHADER_STAGE_GEOMETRY_BIT;
    stages[2].module = geom;
    VkGraphicsPipelineCreateInfo gs = *base;
    gs.stageCount = 3;
    gs.pStages = stages;
    if (cwe_make(gs, 1, off, 1, 0, 0, &dyn_gs)) return 1;

    int rc = 0;
    rc |= cwe_case("cwe_static_off", fixed, 1, 1, unset, WM_CLEAR, NULL);
    rc |= cwe_case("cwe_static_off_blend", blend, 1, 1, unset, WM_CLEAR, NULL);
    rc |= cwe_case("cwe_static_off_logic_op", logic, 1, 1, unset, WM_CLEAR, NULL);
    rc |= cwe_case("cwe_static_per_attachment", mrt, 2, 1, unset, WM_CLEAR, WM_WHITE);
    rc |= cwe_case("cwe_dynamic_overrides_static", dyn1, 1, 1, en, WM_WHITE, NULL);
    rc |= cwe_case("cwe_dynamic_off", dyn1, 1, 1, dis, WM_CLEAR, NULL);
    rc |= cwe_case("cwe_dynamic_att0_only", dyn2, 2, 1, first_on, WM_WHITE, WM_CLEAR);
    rc |= cwe_case("cwe_dynamic_att1_only", dyn2, 2, 1, second_on, WM_CLEAR, WM_WHITE);
    rc |= cwe_case("cwe_toggle_off_on", dyn1, 1, 2, off_on, WM_WHITE, NULL);
    // INVERT makes every extra or missing draw visible.
    rc |= cwe_case("cwe_toggle_on_off", dyn_logic, 1, 2, on_off, inverted, NULL);
    rc |= cwe_case("cwe_toggle_off_on_off", dyn_logic, 1, 3, off_on_off, inverted, NULL);
    rc |= cwe_case("cwe_paths_gs_layer", dyn_gs, 0, 1, dis, WM_CLEAR, WM_CLEAR);

    // A static pipeline ignores an earlier dynamic value.
    if (wm_begin_cb()) return 1;
    wm_begin_rendering(1, 0);
    cwe_bind(cb, dyn1);
    pfn_set_write_enable(cb, 1, (const VkBool32[]){VK_TRUE});
    cwe_bind(cb, fixed);
    vkCmdDraw(cb, 3, 1, 0, 0);
    if (wm_submit(1)) return 1;
    rc |= wm_expect("cwe_static_pipe_after_dynamic", 0, WM_CLEAR);

    if (wm_begin_cb()) return 1;
    wm_begin_rendering(1, 0);
    cwe_bind(cb, dyn1);
    pfn_set_write_enable(cb, 1, off);
    vkCmdDrawIndirect(cb, wm_indirect.buf, 0, 1, sizeof(VkDrawIndirectCommand));
    if (wm_submit(1)) return 1;
    rc |= wm_expect("cwe_paths_indirect", 0, WM_CLEAR);

    VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
    VkCommandBufferInheritanceRenderingInfo inherit_rendering = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO,
        .colorAttachmentCount = 1,
        .pColorAttachmentFormats = &fmt,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    VkCommandBufferInheritanceInfo inherit = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
        .pNext = &inherit_rendering,
    };
    VkCommandBufferBeginInfo begin = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT,
        .pInheritanceInfo = &inherit,
    };
    VK_CHECK(vkResetCommandBuffer(wm_secondary, 0));
    VK_CHECK(vkBeginCommandBuffer(wm_secondary, &begin));
    cwe_bind(wm_secondary, dyn1);
    pfn_set_write_enable(wm_secondary, 1, off);
    vkCmdDraw(wm_secondary, 3, 1, 0, 0);
    VK_CHECK(vkEndCommandBuffer(wm_secondary));
    if (wm_begin_cb()) return 1;
    wm_begin_rendering(1, VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT);
    vkCmdExecuteCommands(cb, 1, &wm_secondary);
    if (wm_submit(1)) return 1;
    rc |= wm_expect("cwe_paths_secondary", 0, WM_CLEAR);

    // Driver-specific handling of invalid usage, so VROOOM only (skipped under VROOOM_SKIP_NEGATIVE_VVL=1).
    if (is_vrooom && run_neg) {
        // Oversized counts are clamped and any non-zero VkBool32 is true.
        const VkBool32 many[12] = {2, VK_FALSE};
        if (wm_begin_cb()) return 1;
        wm_begin_rendering(2, 0);
        cwe_bind(cb, dyn2);
        pfn_set_write_enable(cb, 12, many);
        pfn_set_write_enable(cb, 0, off);
        pfn_set_write_enable(cb, 2, NULL);
        vkCmdDraw(cb, 3, 1, 0, 0);
        if (wm_submit(2)) return 1;
        rc |= wm_expect("cwe_clamp", 0, WM_WHITE) | wm_expect("cwe_clamp", 1, WM_CLEAR);
        // The previous command buffer's disable must not survive into this one.
        rc |= cwe_case("cwe_unset_prior", dyn1, 1, 1, dis, WM_CLEAR, NULL);
        rc |= cwe_case("cwe_unset_enables", dyn1, 1, 1, unset, WM_WHITE, NULL);
    }

    VkPipeline pipes[8] = {dyn1, dyn2, dyn_logic, dyn_gs, fixed, mrt, blend, logic};
    for (int i = 0; i < 8; i++) {
        vkDestroyPipeline(dev, pipes[i], NULL);
    }
    return rc;
}

// vkCmdSetLogicOpEnableEXT cases, with the same clear color and white geometry:
// XOR gives LO_XOR, a plain copy gives white.
// ---------------------------------------------------------------------------
static const uint8_t LO_XOR[4] = {204, 153, 102, 51};
static const uint8_t LO_ZERO[4] = {0, 0, 0, 0};
static const uint8_t LO_INVERTED[4] = {204, 153, 102, 204};
// Fragment shader writing two sources; with its 1.0 constant zeroed it writes transparent black.
static const uint32_t LO_DUAL_SPV[] = {
    0x07230203, 0x00010000, 0x000d000b, 0x0000000f, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x0000000c, 0x00030010,
    0x00000004, 0x00000007, 0x00040047, 0x00000009, 0x00000020, 0x00000000, 0x00040047, 0x00000009,
    0x0000001e, 0x00000000, 0x00040047, 0x0000000c, 0x00000020, 0x00000001, 0x00040047, 0x0000000c,
    0x0000001e, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016,
    0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040020, 0x00000008,
    0x00000003, 0x00000007, 0x0004003b, 0x00000008, 0x00000009, 0x00000003, 0x0004002b, 0x00000006,
    0x0000000a, 0x3f800000, 0x0007002c, 0x00000007, 0x0000000b, 0x0000000a, 0x0000000a, 0x0000000a,
    0x0000000a, 0x0004003b, 0x00000008, 0x0000000c, 0x00000003, 0x0004002b, 0x00000006, 0x0000000d,
    0x00000000, 0x0007002c, 0x00000007, 0x0000000e, 0x0000000d, 0x0000000a, 0x0000000d, 0x0000000a,
    0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0003003e,
    0x00000009, 0x0000000b, 0x0003003e, 0x0000000c, 0x0000000e, 0x000100fd, 0x00010038,
};
static PFN_vkCmdSetLogicOpEnableEXT pfn_set_logic_enable;
// lo_off/lo_on differ in the static enable; lo_blend adds static blending;
// lo_noop blends a transparent source that the logic op must not skip.
static VkPipeline lo_off, lo_on, lo_blend, lo_gs, lo_two, lo_noop, lo_msaa;
static ImageAlloc lo_ms;
static BufAlloc lo_full; // covers the whole tile

static void lo_start(VkPipeline pipe, uint32_t colors, int full) {
    VkDeviceSize off = 0;
    wm_begin_rendering(colors, 0);
    wm_bind(cb, pipe);
    if (full) vkCmdBindVertexBuffers(cb, 0, 1, &lo_full.buf, &off);
}

// One draw per enable; -1 leaves the state unset, -2 skips the second draw.
static int lo_case(const char* name, VkPipeline pipe, uint32_t colors, int full, int first,
                   int second, const uint8_t* want0, const uint8_t* want1) {
    const int enables[2] = {first, second};
    if (wm_begin_cb()) return 1;
    lo_start(pipe, colors, full);
    for (int i = 0; i < 2; i++) {
        if (enables[i] == -2) break;
        if (enables[i] >= 0) pfn_set_logic_enable(cb, (VkBool32)enables[i]);
        vkCmdDraw(cb, 3, 1, 0, 0);
    }
    if (wm_submit(colors)) return 1;
    return wm_expect(name, 0, want0) | (want1 ? wm_expect(name, 1, want1) : 0);
}

static int lo_blend_case(const char* name, VkBool32 logic, const uint8_t* want) {
    if (wm_begin_cb()) return 1;
    lo_start(lo_blend, 1, 0);
    pfn_set_logic_enable(cb, logic);
    vkCmdDraw(cb, 3, 1, 0, 0);
    if (wm_submit(1)) return 1;
    return wm_expect(name, 0, want);
}

static int lo_msaa_case(void) {
    VkRenderingAttachmentInfo att = wm_attachment(lo_ms.view);
    att.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
    att.resolveImageView = wm_img[0].view;
    att.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    VkRenderingInfo ri = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = {{0, 0}, {W, H}},
        .layerCount = 1,
        .colorAttachmentCount = 1,
        .pColorAttachments = &att,
    };
    VkDeviceSize off = 0;
    if (wm_begin_cb()) return 1;
    vkCmdBeginRendering(cb, &ri);
    wm_bind(cb, lo_msaa);
    vkCmdBindVertexBuffers(cb, 0, 1, &lo_full.buf, &off);
    pfn_set_logic_enable(cb, VK_TRUE);
    vkCmdDraw(cb, 3, 1, 0, 0);
    if (wm_submit(1)) return 1;
    return wm_expect("logicop_msaa4_full_tile", 0, LO_XOR);
}

static int lo_secondary_case(void) {
    VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
    VkCommandBufferInheritanceRenderingInfo inherit_rendering = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO,
        .colorAttachmentCount = 1,
        .pColorAttachmentFormats = &fmt,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    VkCommandBufferInheritanceInfo inherit = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
        .pNext = &inherit_rendering,
    };
    VkCommandBufferBeginInfo begin = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT,
        .pInheritanceInfo = &inherit,
    };
    VK_CHECK(vkBeginCommandBuffer(wm_secondary, &begin));
    wm_bind(wm_secondary, lo_off);
    pfn_set_logic_enable(wm_secondary, VK_TRUE);
    vkCmdDraw(wm_secondary, 3, 1, 0, 0);
    VK_CHECK(vkEndCommandBuffer(wm_secondary));
    if (wm_begin_cb()) return 1;
    wm_begin_rendering(1, VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT);
    vkCmdExecuteCommands(cb, 1, &wm_secondary);
    if (wm_submit(1)) return 1;
    return wm_expect("logicop_secondary", 0, LO_XOR);
}

static VkPipeline lo_pipe(const VkGraphicsPipelineCreateInfo* ci);

// Full-screen XOR for the other MSAA4 ROP paths (direct framebuffer and R8
// tile cache). The image is uniform: check its start.
static int lo_format_case(const char* name, const VkGraphicsPipelineCreateInfo* base, VkFormat fmt,
                          VkSampleCountFlagBits samples, const uint8_t want[4]) {
    VkPipelineRenderingCreateInfo prci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = 1,
        .pColorAttachmentFormats = &fmt,
    };
    VkPipelineMultisampleStateCreateInfo ms = *base->pMultisampleState;
    ms.rasterizationSamples = samples;
    VkGraphicsPipelineCreateInfo ci = *base;
    ci.pNext = &prci;
    ci.pMultisampleState = &ms;
    VkPipeline pipe = lo_pipe(&ci);
    const VkImageUsageFlags usage =
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ImageAlloc dst = create_image_2d(dev, fmt, usage, VK_IMAGE_ASPECT_COLOR_BIT);
    img_samples = samples;
    ImageAlloc src = create_image_2d(dev, fmt, usage, VK_IMAGE_ASPECT_COLOR_BIT);
    img_samples = VK_SAMPLE_COUNT_1_BIT;
    VkRenderingAttachmentInfo att = wm_attachment(dst.view);
    if (samples != VK_SAMPLE_COUNT_1_BIT) {
        att.imageView = src.view;
        att.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
        att.resolveImageView = dst.view;
        att.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    }
    VkRenderingInfo ri = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = {{0, 0}, {W, H}},
        .layerCount = 1,
        .colorAttachmentCount = 1,
        .pColorAttachments = &att,
    };
    VkDeviceSize off = 0;
    if (wm_begin_cb()) return 1;
    vkCmdBeginRendering(cb, &ri);
    wm_bind(cb, pipe);
    vkCmdBindVertexBuffers(cb, 0, 1, &lo_full.buf, &off);
    pfn_set_logic_enable(cb, VK_TRUE);
    vkCmdDraw(cb, 3, 1, 0, 0);
    const ImageAlloc saved = wm_img[0];
    wm_img[0] = dst; // wm_submit copies wm_img[0]
    const int submitted = wm_submit(1);
    wm_img[0] = saved;
    if (submitted) return 1;
    const uint8_t* got = (const uint8_t*)wm_readback.mapped;
    printf("case %-34s bytes=(%u,%u,%u,%u)\n", name, got[0], got[1], got[2], got[3]);
    const int rc = memcmp(got, want, 4) != 0;
    if (rc) fprintf(stderr, "FAIL: %s got (%u,%u,%u,%u)\n", name, got[0], got[1], got[2], got[3]);
    vkDestroyPipeline(dev, pipe, NULL);
    const ImageAlloc images[2] = {dst, src};
    for (int i = 0; i < 2; i++) {
        vkDestroyImageView(dev, images[i].view, NULL);
        vkDestroyImage(dev, images[i].image, NULL);
        vkFreeMemory(dev, images[i].mem, NULL);
    }
    return rc;
}

static VkPipeline lo_pipe(const VkGraphicsPipelineCreateInfo* ci) {
    VkPipeline pipe = VK_NULL_HANDLE;
    if (vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, ci, NULL, &pipe) != VK_SUCCESS) {
        fprintf(stderr, "FAIL: logic op pipeline creation\n");
        exit(1);
    }
    return pipe;
}

// `base` is the two-stage create info of the write mask cases.
static int lo_cases(const VkGraphicsPipelineCreateInfo* base, VkShaderModule mrt,
                    VkShaderModule geom, int is_vrooom, int run_neg) {
    VkPipelineColorBlendAttachmentState cba[2] = {{.colorWriteMask = WM_ALL},
                                                  {.colorWriteMask = WM_ALL}};
    VkPipelineColorBlendStateCreateInfo cbs = *base->pColorBlendState;
    cbs.pAttachments = cba;
    cbs.logicOp = VK_LOGIC_OP_XOR;
    const VkDynamicState states[3] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                                      VK_DYNAMIC_STATE_LOGIC_OP_ENABLE_EXT};
    VkPipelineDynamicStateCreateInfo dyn = *base->pDynamicState;
    dyn.dynamicStateCount = 3;
    dyn.pDynamicStates = states;
    VkPipelineShaderStageCreateInfo stages[3] = {base->pStages[0], base->pStages[1],
                                                 base->pStages[1]};
    stages[2].stage = VK_SHADER_STAGE_GEOMETRY_BIT;
    stages[2].module = geom;
    VkGraphicsPipelineCreateInfo ci = *base;
    ci.pStages = stages;
    ci.pColorBlendState = &cbs;
    ci.pDynamicState = &dyn;
    lo_off = lo_pipe(&ci);
    cbs.logicOpEnable = VK_TRUE;
    lo_on = lo_pipe(&ci);
    cbs.logicOpEnable = VK_FALSE;
    const VkPipelineColorBlendAttachmentState invert = {
        VK_TRUE, VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD,
        VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ONE, VK_BLEND_OP_ADD, WM_ALL};
    cba[0] = invert;
    lo_blend = lo_pipe(&ci);
    cba[0] = cba[1];
    ci.stageCount = 3;
    lo_gs = lo_pipe(&ci);
    ci.stageCount = 2;

    VkPipelineMultisampleStateCreateInfo ms = *base->pMultisampleState;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_4_BIT;
    ci.pMultisampleState = &ms;
    lo_msaa = lo_pipe(&ci);
    ci.pMultisampleState = base->pMultisampleState;

    const VkGraphicsPipelineCreateInfo one = ci; // one target, static off, XOR
    const VkPipelineShaderStageCreateInfo one_fs = stages[1];

    // The dual source shader with its 1.0 constant zeroed writes transparent black.
    uint32_t zero_spv[sizeof(LO_DUAL_SPV) / 4];
    memcpy(zero_spv, LO_DUAL_SPV, sizeof(zero_spv));
    for (size_t i = 0; i < sizeof(zero_spv) / 4; i++)
        if (zero_spv[i] == 0x3f800000) zero_spv[i] = 0;
    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof(zero_spv),
        .pCode = zero_spv,
    };
    VkShaderModule zero = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(dev, &smci, NULL, &zero));
    const VkPipelineColorBlendAttachmentState over = {
        VK_TRUE, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD,
        VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD, WM_ALL};
    cba[0] = over;
    cbs.logicOp = VK_LOGIC_OP_INVERT;
    stages[1].module = zero;
    lo_noop = lo_pipe(&ci);
    vkDestroyShaderModule(dev, zero, NULL);
    cba[0] = cba[1];
    cbs.logicOp = VK_LOGIC_OP_XOR;

    stages[1].module = mrt;
    cbs.attachmentCount = 2;
    const VkFormat fmts[2] = {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM};
    VkPipelineRenderingCreateInfo prci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = 2,
        .pColorAttachmentFormats = fmts,
    };
    ci.pNext = &prci;
    lo_two = lo_pipe(&ci);

    img_samples = VK_SAMPLE_COUNT_4_BIT;
    lo_ms = create_image_2d(dev, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                            VK_IMAGE_ASPECT_COLOR_BIT);
    img_samples = VK_SAMPLE_COUNT_1_BIT;
    const Vertex full[3] = {
        {-1.0f, -1.0f, 1.0f, 1.0f, 1.0f},
        {-1.0f, 3.0f, 1.0f, 1.0f, 1.0f},
        {3.0f, -1.0f, 1.0f, 1.0f, 1.0f},
    };
    lo_full = create_buf(dev, sizeof(full), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    memcpy(lo_full.mapped, full, sizeof(full));

    // The pipelines above changed the shared state `one` points to; restore it.
    stages[1] = one_fs;
    cbs.attachmentCount = 1;
    const uint8_t wide_xor[4] = {204, 204, 153, 153};
    const uint8_t r8_xor[4] = {204, 204, 204, 204};

    int rc = 0;
    rc |= lo_format_case("logicop_msaa4_direct_rgba16", &one, VK_FORMAT_R16G16B16A16_UNORM,
                         VK_SAMPLE_COUNT_4_BIT, wide_xor);
    rc |= lo_format_case("logicop_msaa4_r8", &one, VK_FORMAT_R8_UNORM, VK_SAMPLE_COUNT_4_BIT,
                         r8_xor);
    rc |= lo_case("logicop_dynamic_on_xor", lo_off, 1, 0, 1, -2, LO_XOR, NULL);
    rc |= lo_case("logicop_dynamic_off_copy", lo_on, 1, 0, 0, -2, WM_WHITE, NULL);
    rc |= lo_case("logicop_toggle_on_off", lo_off, 1, 0, 1, 0, WM_WHITE, NULL);
    rc |= lo_case("logicop_toggle_off_on", lo_off, 1, 0, 0, 1, LO_ZERO, NULL);
    rc |= lo_blend_case("logicop_wins_over_blend", VK_TRUE, LO_XOR);
    rc |= lo_blend_case("logicop_off_blend_applies", VK_FALSE, LO_INVERTED);
    rc |= lo_case("logicop_full_tile", lo_off, 1, 1, 1, -2, LO_XOR, NULL);
    rc |= lo_case("logicop_transparent_source", lo_noop, 1, 0, 1, -2, LO_XOR, NULL);
    rc |= lo_msaa_case();
    rc |= lo_case("logicop_gs_layer", lo_gs, 0, 0, 1, -2, WM_CLEAR, LO_XOR);
    rc |= lo_case("logicop_two_targets", lo_two, 2, 0, 1, -2, LO_XOR, LO_XOR);
    rc |= lo_secondary_case();
    if (is_vrooom && run_neg) {
        // Driver fallback only (drawing without setting the state is invalid usage):
        // nothing set by the previous command buffer may survive.
        rc |= lo_case("logicop_unset_prior", lo_off, 1, 0, 1, -2, LO_XOR, NULL);
        rc |= lo_case("logicop_unset_static_off", lo_off, 1, 0, -1, -2, WM_WHITE, NULL);
        rc |= lo_case("logicop_unset_prior", lo_on, 1, 0, 0, -2, WM_WHITE, NULL);
        rc |= lo_case("logicop_unset_static_on", lo_on, 1, 0, -1, -2, LO_XOR, NULL);
    }

    VkPipeline all[7] = {lo_off, lo_on, lo_blend, lo_gs, lo_two, lo_noop, lo_msaa};
    for (int i = 0; i < 7; i++) vkDestroyPipeline(dev, all[i], NULL);
    vkDestroyImageView(dev, lo_ms.view, NULL);
    vkDestroyImage(dev, lo_ms.image, NULL);
    vkFreeMemory(dev, lo_ms.mem, NULL);
    vkUnmapMemory(dev, lo_full.mem);
    vkDestroyBuffer(dev, lo_full.buf, NULL);
    vkFreeMemory(dev, lo_full.mem, NULL);
    return rc;
}

// ---------------------------------------------------------------------------
// vkCmdSetColorBlendEnableEXT / vkCmdSetColorBlendEquationEXT cases, with the
// same clear color and white triangle. KEEP leaves the destination RGB and takes
// source alpha; INVERT writes 1 - destination RGB and keeps destination alpha.
// ---------------------------------------------------------------------------
#define BL_EQ(sc, dc, sa, da)                                                  \
    {VK_BLEND_FACTOR_##sc, VK_BLEND_FACTOR_##dc, VK_BLEND_OP_ADD,              \
     VK_BLEND_FACTOR_##sa, VK_BLEND_FACTOR_##da, VK_BLEND_OP_ADD}

static const VkColorBlendEquationEXT BL_KEEP = BL_EQ(ZERO, ONE, ONE, ZERO);
static const VkColorBlendEquationEXT BL_INVERT = BL_EQ(ONE_MINUS_DST_COLOR, ZERO, ZERO, ONE);
static const VkColorBlendEquationEXT BL_SRC = BL_EQ(ONE, ZERO, ONE, ZERO);
static const VkColorBlendEquationEXT BL_DUAL = BL_EQ(ONE_MINUS_SRC1_COLOR, SRC1_COLOR, ONE, ZERO);
static const uint8_t BL_KEPT[4] = {51, 102, 153, 255};
static const uint8_t BL_INVERTED[4] = {204, 153, 102, 204};
static const uint8_t BL_DUAL_OUT[4] = {255, 102, 255, 255};

// Fragment shader writing white to index 0 and (0,1,0,1) to index 1.
static const uint32_t BL_DUAL_SPV[] = {
    0x07230203, 0x00010000, 0x000d000b, 0x0000000f, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x0000000c, 0x00030010,
    0x00000004, 0x00000007, 0x00040047, 0x00000009, 0x00000020, 0x00000000, 0x00040047, 0x00000009,
    0x0000001e, 0x00000000, 0x00040047, 0x0000000c, 0x00000020, 0x00000001, 0x00040047, 0x0000000c,
    0x0000001e, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016,
    0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040020, 0x00000008,
    0x00000003, 0x00000007, 0x0004003b, 0x00000008, 0x00000009, 0x00000003, 0x0004002b, 0x00000006,
    0x0000000a, 0x3f800000, 0x0007002c, 0x00000007, 0x0000000b, 0x0000000a, 0x0000000a, 0x0000000a,
    0x0000000a, 0x0004003b, 0x00000008, 0x0000000c, 0x00000003, 0x0004002b, 0x00000006, 0x0000000d,
    0x00000000, 0x0007002c, 0x00000007, 0x0000000e, 0x0000000d, 0x0000000a, 0x0000000d, 0x0000000a,
    0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0003003e,
    0x00000009, 0x0000000b, 0x0003003e, 0x0000000c, 0x0000000e, 0x000100fd, 0x00010038,
};

static PFN_vkCmdSetColorBlendEnableEXT pfn_set_blend_enable;
static PFN_vkCmdSetColorBlendEquationEXT pfn_set_blend_equation;
static PFN_vkCmdSetRenderingAttachmentLocationsKHR pfn_set_locations;
static VkPipeline bl_one, bl_off, bl_two, bl_gs, bl_dual, bl_remap; // bl_off: static enable off
static const uint32_t BL_SWAPPED[2] = {1, 0};
static const VkRenderingAttachmentLocationInfoKHR BL_LOCATIONS = {
    .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO_KHR,
    .colorAttachmentCount = 2,
    .pColorAttachmentLocations = BL_SWAPPED,
};

static void bl_set(uint32_t first, VkBool32 on, const VkColorBlendEquationEXT* eq) {
    pfn_set_blend_enable(cb, first, 1, &on);
    pfn_set_blend_equation(cb, first, 1, eq);
}

// bl_two and bl_remap also take the write mask dynamically.
static int bl_begin(uint32_t colors, VkPipeline pipe) {
    const VkColorComponentFlags all[2] = {WM_ALL, WM_ALL};
    if (wm_begin_cb()) return 1;
    wm_begin_rendering(colors, 0);
    wm_bind(cb, pipe);
    if (colors == 2) pfn_set_write_mask(cb, 0, 2, all);
    return 0;
}

// Draws, submits and checks target (or layer) 0 and, if given, 1.
static int bl_end(uint32_t colors, const char* name, const uint8_t* want0, const uint8_t* want1) {
    vkCmdDraw(cb, 3, 1, 0, 0);
    if (wm_submit(colors)) return 1;
    return wm_expect(name, 0, want0) | (want1 ? wm_expect(name, 1, want1) : 0);
}

static int bl_cases(int negative) {
    const VkBool32 on[12] = {VK_TRUE, VK_TRUE}, off = VK_FALSE;
    const VkColorBlendEquationEXT keep[2] = {BL_KEEP, BL_KEEP};
    const VkColorBlendEquationEXT mixed[12] = {BL_KEEP, BL_INVERT};
    int rc = 0;

    if (bl_begin(1, bl_one)) return 1;
    bl_set(0, VK_TRUE, &BL_INVERT);
    rc |= bl_end(1, "blend_equation_applies", BL_INVERTED, NULL);
    // The dynamic enable replaces a static VK_FALSE.
    if (bl_begin(1, bl_off)) return 1;
    bl_set(0, VK_TRUE, &BL_INVERT);
    rc |= bl_end(1, "blend_enable_over_static_off", BL_INVERTED, NULL);
    // Two draws in one render pass: each setter must invalidate the state slot.
    if (bl_begin(1, bl_one)) return 1;
    bl_set(0, VK_TRUE, &BL_KEEP);
    vkCmdDraw(cb, 3, 1, 0, 0);
    pfn_set_blend_equation(cb, 0, 1, &BL_SRC);
    rc |= bl_end(1, "blend_equation_toggle_same_rp", WM_WHITE, NULL);
    if (bl_begin(1, bl_one)) return 1;
    bl_set(0, VK_TRUE, &BL_KEEP);
    vkCmdDraw(cb, 3, 1, 0, 0);
    pfn_set_blend_enable(cb, 0, 1, &off);
    rc |= bl_end(1, "blend_enable_toggle_same_rp", WM_WHITE, NULL);

    if (bl_begin(2, bl_two)) return 1;
    pfn_set_blend_enable(cb, 0, 2, on);
    pfn_set_blend_equation(cb, 0, 2, keep);
    pfn_set_blend_equation(cb, 1, 1, &BL_INVERT);
    rc |= bl_end(2, "blend_equation_first_attachment", BL_KEPT, BL_INVERTED);
    if (bl_begin(2, bl_two)) return 1;
    pfn_set_blend_enable(cb, 0, 2, on);
    pfn_set_blend_equation(cb, 0, 2, keep);
    pfn_set_blend_enable(cb, 1, 1, &off);
    rc |= bl_end(2, "blend_enable_first_attachment", BL_KEPT, WM_WHITE);
    // State follows the attachment index, not the shader output location.
    if (bl_begin(2, bl_remap)) return 1;
    pfn_set_locations(cb, &BL_LOCATIONS);
    pfn_set_blend_enable(cb, 0, 2, on);
    pfn_set_blend_equation(cb, 0, 2, mixed);
    rc |= bl_end(2, "blend_remapped_locations", BL_KEPT, BL_INVERTED);

    if (bl_begin(1, bl_one)) return 1;
    bl_set(0, VK_TRUE, &BL_KEEP);
    vkCmdDraw(cb, 3, 1, 0, 0);
    wm_bind(cb, wm_one_fixed);
    rc |= bl_end(1, "blend_static_pipe_after_dynamic", WM_WHITE, NULL);
    if (bl_begin(0, bl_gs)) return 1;
    bl_set(0, VK_TRUE, &BL_INVERT);
    rc |= bl_end(0, "blend_gs_layer", WM_CLEAR, BL_INVERTED);
    if (bl_begin(1, bl_dual)) return 1;
    bl_set(0, VK_TRUE, &BL_DUAL);
    rc |= bl_end(1, "blend_dual_source", BL_DUAL_OUT, NULL);
    if (!negative) return rc;

    // Out-of-range ranges are invalid usage; the driver must clamp or ignore them.
    if (bl_begin(2, bl_two)) return 1;
    pfn_set_blend_enable(cb, 0, 12, on);
    pfn_set_blend_equation(cb, 0, 12, mixed);
    pfn_set_blend_enable(cb, 8, 4, &on[2]);
    pfn_set_blend_equation(cb, UINT32_MAX, 2, keep);
    pfn_set_blend_enable(cb, 1, 0, &off);
    rc |= bl_end(2, "blend_clamp", BL_KEPT, BL_INVERTED);
    // Driver fallback only (drawing without setting the state is invalid usage):
    // nothing set by the previous command buffer may survive.
    if (bl_begin(1, bl_one)) return 1;
    bl_set(0, VK_FALSE, &BL_INVERT);
    rc |= bl_end(1, "blend_unset_prior", WM_WHITE, NULL);
    if (bl_begin(1, bl_one)) return 1;
    rc |= bl_end(1, "blend_unset_uses_static", BL_KEPT, NULL);
    return rc;
}

// `base` is the two-stage create info of the write mask cases.
static void bl_create(const VkGraphicsPipelineCreateInfo* base, VkShaderModule mrt,
                      VkShaderModule geom) {
    VkPipelineColorBlendAttachmentState cba = {
        VK_TRUE,  VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ONE, VK_BLEND_OP_ADD,
        VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, WM_ALL};
    VkPipelineColorBlendStateCreateInfo cbs = *base->pColorBlendState;
    cbs.pAttachments = &cba;
    const VkDynamicState states[5] = {
        VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
        VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT, VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT,
        VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT};
    VkPipelineDynamicStateCreateInfo dyn = *base->pDynamicState;
    dyn.dynamicStateCount = 4;
    dyn.pDynamicStates = states;
    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof(BL_DUAL_SPV),
        .pCode = BL_DUAL_SPV,
    };
    VkShaderModule dual = VK_NULL_HANDLE;
    VkPipelineShaderStageCreateInfo stages[3] = {base->pStages[0], base->pStages[1],
                                                 base->pStages[1]};
    stages[2].stage = VK_SHADER_STAGE_GEOMETRY_BIT;
    stages[2].module = geom;
    VkGraphicsPipelineCreateInfo ci = *base;
    ci.pStages = stages;
    ci.pColorBlendState = &cbs;
    ci.pDynamicState = &dyn;
    VkResult res = vkCreateShaderModule(dev, &smci, NULL, &dual);
    res |= vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &bl_one);
    cba.blendEnable = VK_FALSE;
    res |= vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &bl_off);
    cba.blendEnable = VK_TRUE;
    ci.stageCount = 3;
    res |= vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &bl_gs);
    ci.stageCount = 2;
    stages[1].module = dual;
    res |= vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &bl_dual);

    // All three states dynamic: pAttachments is ignored and may be NULL.
    stages[1].module = mrt;
    cbs.attachmentCount = 2;
    cbs.pAttachments = NULL;
    dyn.dynamicStateCount = 5;
    const VkFormat fmts[2] = {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM};
    VkPipelineRenderingCreateInfo prci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = 2,
        .pColorAttachmentFormats = fmts,
    };
    ci.pNext = &prci;
    res |= vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &bl_two);
    VkRenderingAttachmentLocationInfoKHR locations = BL_LOCATIONS;
    prci.pNext = &locations;
    res |= vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &bl_remap);
    vkDestroyShaderModule(dev, dual, NULL);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "FAIL: blend pipeline creation\n");
        exit(1);
    }
}

// `base` is the pipeline create info of the depth/polygon cases.
static int wm_run(const VkGraphicsPipelineCreateInfo* base, VkCommandPool pool,
                  const char* mrt_path, const char* geom_path, const char* alpha_path,
                  int is_vrooom) {
    VkShaderModule mrt = wm_module(mrt_path);
    VkShaderModule geom = wm_module(geom_path);

    VkPipelineColorBlendAttachmentState cba[2] = {{.colorWriteMask = WM_ALL},
                                                  {.colorWriteMask = WM_ALL}};
    VkPipelineColorBlendStateCreateInfo cbs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = cba,
    };
    VkDynamicState states[3] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                                VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT};
    VkPipelineDynamicStateCreateInfo dyn = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 3,
        .pDynamicStates = states,
    };
    VkFormat fmts[2] = {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM};
    VkPipelineRenderingCreateInfo prci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = 1,
        .pColorAttachmentFormats = fmts,
    };
    VkPipelineShaderStageCreateInfo stages[3] = {base->pStages[0], base->pStages[1]};
    VkGraphicsPipelineCreateInfo ci = *base;
    ci.pNext = &prci;
    ci.pStages = stages;
    ci.pDepthStencilState = NULL;
    ci.pColorBlendState = &cbs;
    ci.pDynamicState = &dyn;

    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &wm_one));
    cba[0].colorWriteMask = 0;
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &wm_one_static_zero));
    cba[0].colorWriteMask = WM_ALL;
    dyn.dynamicStateCount = 2;
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &wm_one_fixed));
    dyn.dynamicStateCount = 3;

    cbs.logicOpEnable = VK_TRUE;
    cbs.logicOp = VK_LOGIC_OP_COPY_INVERTED;
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &wm_logic));
    cbs.logicOpEnable = VK_FALSE;

    stages[2] = stages[1];
    stages[2].stage = VK_SHADER_STAGE_GEOMETRY_BIT;
    stages[2].module = geom;
    ci.stageCount = 3;
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &wm_gs));
    ci.stageCount = 2;
    bl_create(&ci, mrt, geom);

    stages[1].module = mrt;
    cbs.attachmentCount = 2;
    prci.colorAttachmentCount = 2;
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &wm_two));

    for (int i = 0; i < 2; i++) {
        wm_img[i] = create_image_2d(dev, VK_FORMAT_R8G8B8A8_UNORM,
                                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                        VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                    VK_IMAGE_ASPECT_COLOR_BIT);
    }
    wm_create_layered();
    wm_readback =
        create_buf(dev, (VkDeviceSize)W * H * 4 * 2, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    const Vertex white[3] = {
        {0.0f, -0.8f, 1.0f, 1.0f, 1.0f},
        {-0.8f, 0.8f, 1.0f, 1.0f, 1.0f},
        {0.8f, 0.8f, 1.0f, 1.0f, 1.0f},
    };
    wm_vb = create_buf(dev, sizeof(white), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    memcpy(wm_vb.mapped, white, sizeof(white));
    const VkDrawIndirectCommand draw = {3, 1, 0, 0};
    wm_indirect = create_buf(dev, sizeof(draw), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    memcpy(wm_indirect.mapped, &draw, sizeof(draw));
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_SECONDARY,
        .commandBufferCount = 1,
    };
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &wm_secondary));

    const VkColorComponentFlags first_off[2] = {0, WM_ALL};
    int rc = 0;
    rc |= wm_single("writemask_zero", 0, WM_CLEAR);
    rc |= wm_single("writemask_r_only", WM_R, WM_ONLY_R);
    rc |= wm_single("writemask_full", WM_ALL, WM_WHITE);
    rc |= wm_override_static_zero();
    rc |= wm_toggle();
    rc |= wm_static_after_dynamic();
    rc |= wm_two_case("writemask_per_attachment", first_off, WM_CLEAR, WM_WHITE);
    rc |= wm_partial_range();
    rc |= wm_secondary_case();
    rc |= wm_indirect_case();
    rc |= wm_gs_case();
    rc |= wm_logic_case();
    const char* skip_neg = getenv("VROOOM_SKIP_NEGATIVE_VVL");
    int run_neg = (!skip_neg || !skip_neg[0] || strcmp(skip_neg, "0") == 0);
    if (is_vrooom && run_neg) {
        // Reserved high bits above 0xF violate VUID-vkCmdSetColorWriteMaskEXT-pColorWriteMasks-parameter;
        // verify VROOOM masks them defensively without affecting VVL-clean portable runs.
        rc |= wm_single("writemask_high_bits_r", 0xFFFFFFF0u | WM_R, WM_ONLY_R);
        rc |= wm_single("writemask_high_bits_none", 0xFFFFFFF0u, WM_CLEAR);
        rc |= wm_clamp();
        rc |= wm_unset_uses_static();
    }
    rc |= bl_cases(is_vrooom && run_neg);
    VkPipeline bl_all[6] = {bl_one, bl_off, bl_two, bl_gs, bl_dual, bl_remap};
    for (int i = 0; i < 6; i++) vkDestroyPipeline(dev, bl_all[i], NULL);
    rc |= ms_run(base, alpha_path, geom_path, is_vrooom, run_neg);
    rc |= cwe_run(&ci, geom, is_vrooom, run_neg);
    rc |= lo_cases(&ci, mrt, geom, is_vrooom, run_neg);

    vkDestroyPipeline(dev, wm_one, NULL);
    vkDestroyPipeline(dev, wm_one_static_zero, NULL);
    vkDestroyPipeline(dev, wm_one_fixed, NULL);
    vkDestroyPipeline(dev, wm_two, NULL);
    vkDestroyPipeline(dev, wm_logic, NULL);
    vkDestroyPipeline(dev, wm_gs, NULL);
    vkDestroyShaderModule(dev, mrt, NULL);
    vkDestroyShaderModule(dev, geom, NULL);
    for (int i = 0; i < 2; i++) {
        vkDestroyImageView(dev, wm_img[i].view, NULL);
        vkDestroyImage(dev, wm_img[i].image, NULL);
        vkFreeMemory(dev, wm_img[i].mem, NULL);
    }
    vkDestroyImageView(dev, wm_layered_view, NULL);
    vkDestroyImage(dev, wm_layered.image, NULL);
    vkFreeMemory(dev, wm_layered.mem, NULL);
    BufAlloc* bufs[3] = {&wm_vb, &wm_readback, &wm_indirect};
    for (int i = 0; i < 3; i++) {
        vkUnmapMemory(dev, bufs[i]->mem);
        vkDestroyBuffer(dev, bufs[i]->buf, NULL);
        vkFreeMemory(dev, bufs[i]->mem, NULL);
    }
    return rc;
}

typedef struct {
    float pos[4], color[4], clip_cull[2];
} ClipVertex;

typedef struct {
    int x, y;
    uint8_t r, g, b;
} Texel;

// One render pass: FILL in red, LINE in green, POINT in blue over the same
// clipped triangle, switching only the dynamic polygonMode between draws.
static int draw_clipped_modes(int clamp, uint32_t first, const char* name,
                              const Texel* want, int count) {
    VkRenderingAttachmentInfo color_att = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = color_img.view,
        .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
    };
    VkRenderingAttachmentInfo depth_att = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = depth_img.view,
        .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue = {.depthStencil = {.depth = 1.0f, .stencil = 0}},
    };
    VkRenderingInfo ri = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = {{0, 0}, {W, H}},
        .layerCount = 1,
        .colorAttachmentCount = 1,
        .pColorAttachments = &color_att,
        .pDepthAttachment = &depth_att,
    };
    VkBufferImageCopy region = {
        .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .imageExtent = {W, H, 1},
    };
    VkViewport vp = {0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f};
    VkRect2D sc = {{0, 0}, {W, H}};
    VkDeviceSize vb_off = 0;
    const VkPolygonMode modes[3] = {VK_POLYGON_MODE_FILL, VK_POLYGON_MODE_LINE,
                                    VK_POLYGON_MODE_POINT};
    VK_CHECK(vkResetCommandBuffer(cb, 0));
    VK_CHECK(vkBeginCommandBuffer(
        cb, &(VkCommandBufferBeginInfo){.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
    vkCmdBeginRendering(cb, &ri);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_clip);
    vkCmdSetViewport(cb, 0, 1, &vp);
    vkCmdSetScissor(cb, 0, 1, &sc);
    vkCmdBindVertexBuffers(cb, 0, 1, &vb_clip.buf, &vb_off);
    pfn_set_depth_clamp(cb, clamp ? VK_TRUE : VK_FALSE);
    for (uint32_t i = 0; i < 3; i++) {
        pfn_set_polygon_mode(cb, modes[i]);
        vkCmdDraw(cb, 3, 1, first + 3 * i, 0);
    }
    vkCmdEndRendering(cb);
    vkCmdCopyImageToBuffer(cb, color_img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           readback.buf, 1, &region);
    VK_CHECK(vkEndCommandBuffer(cb));
    VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFence(dev, &fci, NULL, &fence));
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cb,
    };
    VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
    VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
    vkDestroyFence(dev, fence, NULL);
    int rc = 0;
    for (int i = 0; i < count; i++) {
        const uint8_t* px =
            (const uint8_t*)readback.mapped + ((size_t)want[i].y * W + want[i].x) * 4;
        if (px[0] != want[i].r || px[1] != want[i].g || px[2] != want[i].b) {
            fprintf(stderr, "FAIL: %s (%d,%d) got %u,%u,%u want %u,%u,%u\n", name, want[i].x,
                    want[i].y, px[0], px[1], px[2], want[i].r, want[i].g, want[i].b);
            rc = 1;
        }
    }
    printf("case %-28s %s\n", name, rc ? "FAIL" : "ok");
    return rc;
}

static int draw_clipped_cases(void) {
    // Vertices 0..8 cross the left plane at (0,20) and (0,44). Vertices 9..17
    // cross the near plane at (32,20) and (32,44) unless depth is clamped.
    ClipVertex* v = (ClipVertex*)vb_clip.mapped;
    for (int geom = 0; geom < 2; geom++) {
        float dx = (float)geom;
        float z0 = geom ? -0.5f : 0.5f;
        const float pos[3][4] = {{dx - 1.75f, 0.0f, z0, 1.0f},
                                 {dx - 0.25f, -0.75f, 0.5f, 1.0f},
                                 {dx - 0.25f, 0.75f, 0.5f, 1.0f}};
        for (int i = 0; i < 9; i++, v++) {
            memcpy(v->pos, pos[i % 3], sizeof(v->pos));
            for (int c = 0; c < 3; c++) {
                v->color[c] = c == i / 3 ? 1.0f : 0.0f;
            }
            v->color[3] = 1.0f;
            v->clip_cull[0] = v->clip_cull[1] = 1.0f;
        }
    }
    // XY viewport clipping must not synthesize border lines at (0,32) or border points at
    // (0,20)/(0,44) (Vulkan §26.7 / §27.1); diagonal LINE edges reach (0,20) and (0,44), while
    // near-plane Z clipping DOES create the boundary edge and points at x=32 unless clamped.
    const Texel xy[] = {{12, 32, 255, 0, 0}, {0, 32, 255, 0, 0}, {0, 20, 0, 255, 0},
                        {0, 44, 0, 255, 0},  {24, 8, 0, 0, 255}};
    const Texel near_clip[] = {{44, 32, 255, 0, 0}, {32, 32, 0, 255, 0}, {32, 20, 0, 0, 255},
                               {32, 44, 0, 0, 255}, {8, 32, 0, 0, 0}};
    const Texel near_clamp[] = {{32, 32, 255, 0, 0}, {32, 20, 0, 255, 0}, {8, 32, 0, 0, 255}};
    int rc = draw_clipped_modes(0, 0, "toggle_clipped_xy", xy, 5);
    rc |= draw_clipped_modes(0, 9, "toggle_clipped_near", near_clip, 5);
    rc |= draw_clipped_modes(1, 9, "toggle_clamped_near", near_clamp, 3);
    return rc;
}

int main(int argc, char** argv) {
    if (argc < 8) {
        fprintf(stderr,
                "Usage: %s <tri.vert.spv> <tri.frag.spv> <eds3_mrt.frag.spv> "
                "<eds3_layer.geom.spv> <clip_cull.vert.spv> <color.frag.spv> "
                "<eds3_alpha.frag.spv>\n",
                argv[0]);
        return 1;
    }
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "vrooom_eds3_smoke",
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, NULL, &inst));
    uint32_t pd_count = 1;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &pd_count, &pd));

    // Extension must be enumerated and exactly the nine wired feature bits set.
    uint32_t ext_count = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(pd, NULL, &ext_count, NULL));
    VkExtensionProperties* exts = calloc(ext_count, sizeof(*exts));
    VK_CHECK(vkEnumerateDeviceExtensionProperties(pd, NULL, &ext_count, exts));
    int found_ext = 0, found_cwe = 0;
    for (uint32_t i = 0; i < ext_count; i++) {
        if (strcmp(exts[i].extensionName, VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME) == 0) {
            found_ext = 1;
        }
        found_cwe |= !strcmp(exts[i].extensionName, VK_EXT_COLOR_WRITE_ENABLE_EXTENSION_NAME);
    }
    free(exts);
    if (!found_ext) {
        fprintf(stderr, "FAIL: VK_EXT_extended_dynamic_state3 not enumerated\n");
        return 1;
    }
    VkPhysicalDeviceExtendedDynamicState3FeaturesEXT eds3 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT,
    };
    VkPhysicalDeviceFeatures2 feats2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &eds3,
    };
    vkGetPhysicalDeviceFeatures2(pd, &feats2);
    // Every field after sType/pNext is a VkBool32; count the TRUE ones.
    const VkBool32* bits = (const VkBool32*)((const char*)&eds3 + offsetof(
        VkPhysicalDeviceExtendedDynamicState3FeaturesEXT,
        extendedDynamicState3TessellationDomainOrigin));
    size_t nbits =
        (offsetof(VkPhysicalDeviceExtendedDynamicState3FeaturesEXT,
                  extendedDynamicState3ShadingRateImageEnable) +
         sizeof(VkBool32) -
         offsetof(VkPhysicalDeviceExtendedDynamicState3FeaturesEXT,
                  extendedDynamicState3TessellationDomainOrigin)) /
        sizeof(VkBool32);
    size_t ntrue = 0;
    for (size_t i = 0; i < nbits; i++) {
        ntrue += bits[i] == VK_TRUE;
    }
    VkPhysicalDeviceProperties pd_props;
    vkGetPhysicalDeviceProperties(pd, &pd_props);
    int is_vrooom = strstr(pd_props.deviceName, "VROOOM") != NULL;
    if (eds3.extendedDynamicState3DepthClampEnable != VK_TRUE ||
        eds3.extendedDynamicState3PolygonMode != VK_TRUE ||
        eds3.extendedDynamicState3ColorWriteMask != VK_TRUE ||
        eds3.extendedDynamicState3ColorBlendEnable != VK_TRUE ||
        eds3.extendedDynamicState3ColorBlendEquation != VK_TRUE ||
        eds3.extendedDynamicState3SampleMask != VK_TRUE ||
        eds3.extendedDynamicState3AlphaToCoverageEnable != VK_TRUE ||
        eds3.extendedDynamicState3AlphaToOneEnable != VK_TRUE ||
        eds3.extendedDynamicState3LogicOpEnable != VK_TRUE || (is_vrooom && ntrue != 9)) {
        fprintf(stderr,
                "FAIL: feature EDS3 depthClamp=%u polygonMode=%u colorWriteMask=%u "
                "colorBlendEnable=%u colorBlendEquation=%u sampleMask=%u alphaToCoverage=%u "
                "alphaToOne=%u logicOpEnable=%u true_bits=%zu (want 9 bits)\n",
                eds3.extendedDynamicState3DepthClampEnable,
                eds3.extendedDynamicState3PolygonMode,
                eds3.extendedDynamicState3ColorWriteMask,
                eds3.extendedDynamicState3ColorBlendEnable,
                eds3.extendedDynamicState3ColorBlendEquation,
                eds3.extendedDynamicState3SampleMask,
                eds3.extendedDynamicState3AlphaToCoverageEnable,
                eds3.extendedDynamicState3AlphaToOneEnable,
                eds3.extendedDynamicState3LogicOpEnable, ntrue);
        return 1;
    }

    VkPhysicalDeviceExtendedDynamicState3PropertiesEXT eds3_props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_PROPERTIES_EXT,
        .dynamicPrimitiveTopologyUnrestricted = (VkBool32)0x5a5a5a5a,
    };
    VkPhysicalDeviceProperties2 props2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &eds3_props,
    };
    vkGetPhysicalDeviceProperties2(pd, &props2);
    if (eds3_props.dynamicPrimitiveTopologyUnrestricted != VK_TRUE &&
        eds3_props.dynamicPrimitiveTopologyUnrestricted != VK_FALSE) {
        fprintf(stderr, "FAIL: EDS3 properties sentinel retained %u\n",
                eds3_props.dynamicPrimitiveTopologyUnrestricted);
        return 1;
    }
    if (is_vrooom && eds3_props.dynamicPrimitiveTopologyUnrestricted != VK_FALSE) {
        fprintf(stderr, "FAIL: VROOOM EDS3 dynamicPrimitiveTopologyUnrestricted want FALSE\n");
        return 1;
    }

    VkPhysicalDeviceColorWriteEnableFeaturesEXT cwe = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT,
    };
    feats2.pNext = &cwe;
    vkGetPhysicalDeviceFeatures2(pd, &feats2);
    if (!found_cwe || cwe.colorWriteEnable != VK_TRUE) {
        fprintf(stderr, "FAIL: VK_EXT_color_write_enable enumerated=%d colorWriteEnable=%u\n",
                found_cwe, cwe.colorWriteEnable);
        return 1;
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = 0,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkPhysicalDeviceDynamicRenderingFeatures drf = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES,
        .dynamicRendering = VK_TRUE,
    };
    VkPhysicalDeviceExtendedDynamicState3FeaturesEXT eds3_on = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT,
        .pNext = &drf,
        .extendedDynamicState3DepthClampEnable = VK_TRUE,
        .extendedDynamicState3PolygonMode = VK_TRUE,
        .extendedDynamicState3ColorWriteMask = VK_TRUE,
        .extendedDynamicState3ColorBlendEnable = VK_TRUE,
        .extendedDynamicState3ColorBlendEquation = VK_TRUE,
        .extendedDynamicState3SampleMask = VK_TRUE,
        .extendedDynamicState3AlphaToCoverageEnable = VK_TRUE,
        .extendedDynamicState3AlphaToOneEnable = VK_TRUE,
        .extendedDynamicState3LogicOpEnable = VK_TRUE,
    };
    cwe.pNext = &eds3_on;
    VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR local_read = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR,
        .pNext = &cwe,
        .dynamicRenderingLocalRead = VK_TRUE,
    };
    VkPhysicalDeviceFeatures enabled = {0};
    enabled.depthClamp = VK_TRUE;
    enabled.fillModeNonSolid = VK_TRUE;
    enabled.geometryShader = VK_TRUE;
    enabled.independentBlend = VK_TRUE;
    enabled.logicOp = VK_TRUE;
    enabled.wideLines = VK_TRUE;
    enabled.shaderClipDistance = VK_TRUE;
    enabled.shaderCullDistance = VK_TRUE;
    enabled.alphaToOne = VK_TRUE;
    enabled.dualSrcBlend = VK_TRUE;
    const char* dev_exts[] = {VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME,
                              VK_EXT_COLOR_WRITE_ENABLE_EXTENSION_NAME,
                              VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME};
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &local_read,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = 3,
        .ppEnabledExtensionNames = dev_exts,
        .pEnabledFeatures = &enabled,
    };
    VK_CHECK(vkCreateDevice(pd, &dci, NULL, &dev));
    vkGetDeviceQueue(dev, 0, 0, &queue);
    pfn_set_polygon_mode =
        (PFN_vkCmdSetPolygonModeEXT)vkGetDeviceProcAddr(dev, "vkCmdSetPolygonModeEXT");
    pfn_set_depth_clamp =
        (PFN_vkCmdSetDepthClampEnableEXT)vkGetDeviceProcAddr(dev, "vkCmdSetDepthClampEnableEXT");
    pfn_set_write_mask =
        (PFN_vkCmdSetColorWriteMaskEXT)vkGetDeviceProcAddr(dev, "vkCmdSetColorWriteMaskEXT");
    pfn_set_write_enable =
        (PFN_vkCmdSetColorWriteEnableEXT)vkGetDeviceProcAddr(dev, "vkCmdSetColorWriteEnableEXT");
    pfn_set_sample_mask =
        (PFN_vkCmdSetSampleMaskEXT)vkGetDeviceProcAddr(dev, "vkCmdSetSampleMaskEXT");
    pfn_set_a2c = (PFN_vkCmdSetAlphaToCoverageEnableEXT)vkGetDeviceProcAddr(
        dev, "vkCmdSetAlphaToCoverageEnableEXT");
    pfn_set_a2o = (PFN_vkCmdSetAlphaToOneEnableEXT)vkGetDeviceProcAddr(
        dev, "vkCmdSetAlphaToOneEnableEXT");
    pfn_set_logic_enable = (PFN_vkCmdSetLogicOpEnableEXT)vkGetDeviceProcAddr(
        dev, "vkCmdSetLogicOpEnableEXT");
    pfn_set_blend_enable = (PFN_vkCmdSetColorBlendEnableEXT)vkGetDeviceProcAddr(
        dev, "vkCmdSetColorBlendEnableEXT");
    pfn_set_blend_equation = (PFN_vkCmdSetColorBlendEquationEXT)vkGetDeviceProcAddr(
        dev, "vkCmdSetColorBlendEquationEXT");
    pfn_set_locations = (PFN_vkCmdSetRenderingAttachmentLocationsKHR)vkGetDeviceProcAddr(
        dev, "vkCmdSetRenderingAttachmentLocationsKHR");
    if (!pfn_set_polygon_mode || !pfn_set_depth_clamp || !pfn_set_write_mask ||
        !pfn_set_write_enable ||
        !pfn_set_sample_mask || !pfn_set_a2c || !pfn_set_a2o || !pfn_set_logic_enable ||
        !pfn_set_blend_enable || !pfn_set_blend_equation || !pfn_set_locations) {
        fprintf(stderr, "FAIL: EDS3 entry points not resolved\n");
        return 1;
    }

    color_img = create_image_2d(dev, VK_FORMAT_R8G8B8A8_UNORM,
                                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                VK_IMAGE_ASPECT_COLOR_BIT);
    depth_img = create_image_2d(dev, VK_FORMAT_D32_SFLOAT,
                                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                                VK_IMAGE_ASPECT_DEPTH_BIT);
    readback = create_buf(dev, (VkDeviceSize)W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    const Vertex verts[3] = {
        {0.0f, -0.8f, 1.0f, 0.0f, 0.0f},
        {-0.8f, 0.8f, 0.0f, 1.0f, 0.0f},
        {0.8f, 0.8f, 0.0f, 0.0f, 1.0f},
    };
    vb = create_buf(dev, sizeof(verts), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    memcpy(vb.mapped, verts, sizeof(verts));

    size_t vs_sz = 0, fs_sz = 0;
    uint32_t* vs_code = read_spv(argv[1], &vs_sz);
    uint32_t* fs_code = read_spv(argv[2], &fs_sz);
    VkShaderModuleCreateInfo vs_ci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = vs_sz,
        .pCode = vs_code,
    };
    VkShaderModuleCreateInfo fs_ci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = fs_sz,
        .pCode = fs_code,
    };
    VkShaderModule vs_mod = VK_NULL_HANDLE, fs_mod = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(dev, &vs_ci, NULL, &vs_mod));
    VK_CHECK(vkCreateShaderModule(dev, &fs_ci, NULL, &fs_mod));
    free(vs_code);
    free(fs_code);

    VkPushConstantRange pcr = {VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(float)};
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr,
    };
    VK_CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &pipe_layout));

    VkPipelineShaderStageCreateInfo stages[2] = {
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = vs_mod,
         .pName = "main"},
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = fs_mod,
         .pName = "main"},
    };
    VkVertexInputBindingDescription vbind = {0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vattrs[2] = {
        {0, 0, VK_FORMAT_R32G32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 8},
    };
    VkPipelineVertexInputStateCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1,
        .pVertexBindingDescriptions = &vbind,
        .vertexAttributeDescriptionCount = 2,
        .pVertexAttributeDescriptions = vattrs,
    };
    VkPipelineInputAssemblyStateCreateInfo ia = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };
    VkPipelineViewportStateCreateInfo vps = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .scissorCount = 1,
    };
    // Static state is FILL + depthClamp off; dynamic state must override both.
    VkPipelineRasterizationStateCreateInfo rs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .depthClampEnable = VK_FALSE,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .lineWidth = 1.0f,
    };
    VkPipelineMultisampleStateCreateInfo ms = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    VkPipelineDepthStencilStateCreateInfo dss = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_FALSE,
        .depthWriteEnable = VK_FALSE,
        .depthCompareOp = VK_COMPARE_OP_ALWAYS,
    };
    VkPipelineColorBlendAttachmentState cba = {
        .blendEnable = VK_FALSE,
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
    };
    VkPipelineColorBlendStateCreateInfo cbs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &cba,
    };
    VkDynamicState dyn_states[4] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
        VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT,
        VK_DYNAMIC_STATE_POLYGON_MODE_EXT,
    };
    VkPipelineDynamicStateCreateInfo dyn = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 4,
        .pDynamicStates = dyn_states,
    };
    VkFormat color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
    VkPipelineRenderingCreateInfo prci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = 1,
        .pColorAttachmentFormats = &color_fmt,
        .depthAttachmentFormat = VK_FORMAT_D32_SFLOAT,
    };
    VkGraphicsPipelineCreateInfo gpci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &prci,
        .stageCount = 2,
        .pStages = stages,
        .pVertexInputState = &vi,
        .pInputAssemblyState = &ia,
        .pViewportState = &vps,
        .pRasterizationState = &rs,
        .pMultisampleState = &ms,
        .pDepthStencilState = &dss,
        .pColorBlendState = &cbs,
        .pDynamicState = &dyn,
        .layout = pipe_layout,
    };
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipeline));

    // Static FILL again, with a clip/cull distance shader and a wide line.
    VkShaderModule clip_mods[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkPipelineShaderStageCreateInfo clip_stages[2] = {stages[0], stages[1]};
    for (int i = 0; i < 2; i++) {
        size_t sz = 0;
        uint32_t* code = read_spv(argv[5 + i], &sz);
        VkShaderModuleCreateInfo ci = {
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = sz,
            .pCode = code,
        };
        VK_CHECK(vkCreateShaderModule(dev, &ci, NULL, &clip_mods[i]));
        free(code);
        clip_stages[i].module = clip_mods[i];
    }
    VkVertexInputBindingDescription cbind = {0, sizeof(ClipVertex), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription cattrs[3] = {
        {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(ClipVertex, pos)},
        {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(ClipVertex, color)},
        {2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(ClipVertex, clip_cull)},
    };
    VkPipelineVertexInputStateCreateInfo cvi = vi;
    cvi.pVertexBindingDescriptions = &cbind;
    cvi.vertexAttributeDescriptionCount = 3;
    cvi.pVertexAttributeDescriptions = cattrs;
    VkPipelineRasterizationStateCreateInfo wide = rs;
    wide.lineWidth = 2.0f;
    VkGraphicsPipelineCreateInfo cgpci = gpci;
    cgpci.pStages = clip_stages;
    cgpci.pVertexInputState = &cvi;
    cgpci.pRasterizationState = &wide;
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &cgpci, NULL, &pipeline_clip));
    vb_clip = create_buf(dev, 18 * sizeof(ClipVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    // Second pipeline with only viewport/scissor dynamic: CB isolation is
    // tested spec-validly (no unset EDS3 dynamic draw, VUID 07620/07621).
    VkDynamicState dyn_static[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn2 = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 2,
        .pDynamicStates = dyn_static,
    };
    gpci.pDynamicState = &dyn2;
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipeline_static));

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = 0,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
    };
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(dev, &cpci, NULL, &cmd_pool));
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));

    int rc = 0;
    // polygonMode: LINE and POINT leave the center empty, FILL covers it.
    rc |= draw_case(VK_POLYGON_MODE_LINE, 0, 0.5f, "polygon_line", 0, 1);
    rc |= draw_case(VK_POLYGON_MODE_POINT, 0, 0.5f, "polygon_point", 0, 1);
    rc |= draw_case(VK_POLYGON_MODE_FILL, 0, 0.5f, "polygon_fill", 1, 1);
    // depthClampEnable: z=1.5 is beyond the far plane; clamped draws, unclamped clips.
    rc |= draw_case(VK_POLYGON_MODE_FILL, 1, 1.5f, "depth_clamp_on_z1.5", 1, 1);
    rc |= draw_case(VK_POLYGON_MODE_FILL, 0, 1.5f, "depth_clamp_off_z1.5", 0, 0);
    // Stale/unset: previous command buffer set LINE + clamp on; a fresh one
    // that sets neither must use the static FILL + clamp off.
    rc |= draw_case(VK_POLYGON_MODE_LINE, 1, 0.5f, "set_line_clamp_on", 0, 1);
    rc |= draw_toggle_case();
    rc |= draw_clipped_cases();
    rc |= draw_case(-2, -1, 0.5f, "static_pipe_after_dynamic", 1, 1);
    rc |= draw_case(-2, -1, 1.5f, "static_pipe_noclamp", 0, 0);
    gpci.pDynamicState = &dyn;
    rc |= wm_run(&gpci, cmd_pool, argv[3], argv[4], argv[7], is_vrooom);
    if (rc != 0) {
        return 1;
    }
    vkDestroyPipeline(dev, pipeline, NULL);
    vkDestroyPipeline(dev, pipeline_clip, NULL);
    vkDestroyShaderModule(dev, clip_mods[0], NULL);
    vkDestroyShaderModule(dev, clip_mods[1], NULL);
    vkUnmapMemory(dev, vb_clip.mem);
    vkDestroyBuffer(dev, vb_clip.buf, NULL);
    vkFreeMemory(dev, vb_clip.mem, NULL);
    vkDestroyPipeline(dev, pipeline_static, NULL);
    vkDestroyPipelineLayout(dev, pipe_layout, NULL);
    vkDestroyShaderModule(dev, vs_mod, NULL);
    vkDestroyShaderModule(dev, fs_mod, NULL);
    vkDestroyCommandPool(dev, cmd_pool, NULL);
    vkDestroyImageView(dev, color_img.view, NULL);
    vkDestroyImage(dev, color_img.image, NULL);
    vkFreeMemory(dev, color_img.mem, NULL);
    vkDestroyImageView(dev, depth_img.view, NULL);
    vkDestroyImage(dev, depth_img.image, NULL);
    vkFreeMemory(dev, depth_img.mem, NULL);
    vkUnmapMemory(dev, vb.mem);
    vkDestroyBuffer(dev, vb.buf, NULL);
    vkFreeMemory(dev, vb.mem, NULL);
    vkUnmapMemory(dev, readback.mem);
    vkDestroyBuffer(dev, readback.buf, NULL);
    vkFreeMemory(dev, readback.mem, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    printf("PASS: EDS3 depthClamp, polygonMode, colorWriteMask, colorBlendEnable, "
           "colorBlendEquation, sampleMask, alphaToCoverage, alphaToOne, logicOpEnable, "
           "colorWriteEnable\n");
    return 0;
}
