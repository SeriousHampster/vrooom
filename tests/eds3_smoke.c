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
// colorWriteMask, sampleMask, alphaToCoverageEnable and alphaToOneEnable are
// advertised and wired. Dynamic values must override the
// static pipeline state on the next draw, and a fresh command buffer that
// never sets them must fall back to the static state (no stale leak).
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
                  const char* geom_path, int is_vrooom) {
    VkShaderModule frag = wm_module(frag_path);
    VkShaderModule geom = wm_module(geom_path);
    VkPipelineShaderStageCreateInfo stages[3] = {base->pStages[0], base->pStages[1],
                                                 base->pStages[1]};
    stages[1].module = frag;
    stages[2].stage = VK_SHADER_STAGE_GEOMETRY_BIT;
    stages[2].module = geom;
    ms_dangling_mask = is_vrooom;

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
    if (is_vrooom) {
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
    rc |= ms_run(base, alpha_path, geom_path, is_vrooom);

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
    const Texel xy[] = {{12, 32, 255, 0, 0}, {0, 32, 0, 255, 0}, {0, 20, 0, 0, 255},
                        {0, 44, 0, 0, 255},  {24, 8, 0, 0, 255}};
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

    // Extension must be enumerated and exactly the six wired feature bits set.
    uint32_t ext_count = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(pd, NULL, &ext_count, NULL));
    VkExtensionProperties* exts = calloc(ext_count, sizeof(*exts));
    VK_CHECK(vkEnumerateDeviceExtensionProperties(pd, NULL, &ext_count, exts));
    int found_ext = 0;
    for (uint32_t i = 0; i < ext_count; i++) {
        if (strcmp(exts[i].extensionName, VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME) == 0) {
            found_ext = 1;
        }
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
        eds3.extendedDynamicState3SampleMask != VK_TRUE ||
        eds3.extendedDynamicState3AlphaToCoverageEnable != VK_TRUE ||
        eds3.extendedDynamicState3AlphaToOneEnable != VK_TRUE || (is_vrooom && ntrue != 6)) {
        fprintf(stderr,
                "FAIL: feature EDS3 depthClamp=%u polygonMode=%u colorWriteMask=%u "
                "sampleMask=%u alphaToCoverage=%u alphaToOne=%u true_bits=%zu (want 6 bits)\n",
                eds3.extendedDynamicState3DepthClampEnable,
                eds3.extendedDynamicState3PolygonMode,
                eds3.extendedDynamicState3ColorWriteMask,
                eds3.extendedDynamicState3SampleMask,
                eds3.extendedDynamicState3AlphaToCoverageEnable,
                eds3.extendedDynamicState3AlphaToOneEnable, ntrue);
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
        .extendedDynamicState3SampleMask = VK_TRUE,
        .extendedDynamicState3AlphaToCoverageEnable = VK_TRUE,
        .extendedDynamicState3AlphaToOneEnable = VK_TRUE,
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
    const char* dev_exts[] = {VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME};
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &eds3_on,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = 1,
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
    pfn_set_sample_mask =
        (PFN_vkCmdSetSampleMaskEXT)vkGetDeviceProcAddr(dev, "vkCmdSetSampleMaskEXT");
    pfn_set_a2c = (PFN_vkCmdSetAlphaToCoverageEnableEXT)vkGetDeviceProcAddr(
        dev, "vkCmdSetAlphaToCoverageEnableEXT");
    pfn_set_a2o = (PFN_vkCmdSetAlphaToOneEnableEXT)vkGetDeviceProcAddr(
        dev, "vkCmdSetAlphaToOneEnableEXT");
    if (!pfn_set_polygon_mode || !pfn_set_depth_clamp || !pfn_set_write_mask ||
        !pfn_set_sample_mask || !pfn_set_a2c || !pfn_set_a2o) {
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
    printf("PASS: EDS3 depthClamp, polygonMode, colorWriteMask, sampleMask, alphaToCoverage, alphaToOne\n");
    return 0;
}
