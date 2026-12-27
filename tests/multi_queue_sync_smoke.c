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

// End-to-end 2-queue synchronization test:
//   1. Timeline semaphore cross-queue ping-pong (Q0 -> Q1 -> host vkWaitSemaphores).
//   2. VROOOM-specific cooperative CP-pump regression test: reverse-order cross-queue
//      VkEvent wait/signal (Q0 vkCmdWaitEvents submitted before Q1 vkCmdSetEvent).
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

static uint32_t find_host_mem_type(VkPhysicalDevice pd, uint32_t type_bits) {
    VkPhysicalDeviceMemoryProperties mp = {0};
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    const VkMemoryPropertyFlags want =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) &&
            (mp.memoryTypes[i].propertyFlags & want) == want) {
            return i;
        }
    }
    return 0;
}

int main(void) {
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "multi_queue_sync_smoke",
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, NULL, &inst));

    uint32_t pd_count = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &pd_count, NULL));
    if (pd_count == 0) {
        fprintf(stderr, "FAIL: no physical devices\n");
        return 1;
    }
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    pd_count = 1;
    VkResult pd_res = vkEnumeratePhysicalDevices(inst, &pd_count, &pd);
    if (pd_res != VK_SUCCESS && pd_res != VK_INCOMPLETE) {
        fprintf(stderr, "FAIL: vkEnumeratePhysicalDevices returned %d\n", pd_res);
        return 1;
    }

    VkPhysicalDeviceProperties props = {0};
    vkGetPhysicalDeviceProperties(pd, &props);
    int is_vrooom = strstr(props.deviceName, "VROOOM") != NULL;

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, NULL);
    VkQueueFamilyProperties* qfs =
        (VkQueueFamilyProperties*)calloc(qf_count ? qf_count : 1, sizeof(VkQueueFamilyProperties));
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, qfs);
    uint32_t avail_queues = qf_count > 0 ? qfs[0].queueCount : 0;
    free(qfs);

    if (avail_queues < 2) {
        if (is_vrooom) {
            fprintf(stderr, "FAIL: VROOOM expected queueCount >= 2, got %u\n", avail_queues);
            return 1;
        }
        printf("[multi_queue_sync_smoke] SKIP: driver exposes only %u queue(s)\n", avail_queues);
        vkDestroyInstance(inst, NULL);
        return 0;
    }

    VkPhysicalDeviceVulkan12Features feat12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .timelineSemaphore = VK_TRUE,
    };
    float prios[2] = {1.0f, 1.0f};
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = 0,
        .queueCount = 2,
        .pQueuePriorities = prios,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &feat12,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
    };
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(pd, &dci, NULL, &dev));

    VkQueue q0 = VK_NULL_HANDLE;
    VkQueue q1 = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, 0, 0, &q0);
    vkGetDeviceQueue(dev, 0, 1, &q1);

    // Create 3 buffers (src -> mid -> dst) for cross-queue transfers.
    const VkDeviceSize buf_size = 256;
    VkBuffer bufs[3] = {0};
    VkDeviceMemory mems[3] = {0};
    void* mapped[3] = {0};
    for (int i = 0; i < 3; ++i) {
        VkBufferCreateInfo bci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = buf_size,
            .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };
        VK_CHECK(vkCreateBuffer(dev, &bci, NULL, &bufs[i]));
        VkMemoryRequirements req = {0};
        vkGetBufferMemoryRequirements(dev, bufs[i], &req);
        VkMemoryAllocateInfo mai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = req.size,
            .memoryTypeIndex = find_host_mem_type(pd, req.memoryTypeBits),
        };
        VK_CHECK(vkAllocateMemory(dev, &mai, NULL, &mems[i]));
        VK_CHECK(vkBindBufferMemory(dev, bufs[i], mems[i], 0));
        VK_CHECK(vkMapMemory(dev, mems[i], 0, buf_size, 0, &mapped[i]));
        memset(mapped[i], 0, buf_size);
    }

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = 0,
    };
    VkCommandPool pool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(dev, &cpci, NULL, &pool));

    VkCommandBuffer cmds[4] = {0};
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 4,
    };
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, cmds));

    // ---- Test 1: 2-queue timeline semaphore ping-pong (Q0 -> Q1 -> host) ----
    VkSemaphoreTypeCreateInfo tl_type = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
        .initialValue = 0,
    };
    VkSemaphoreCreateInfo sci = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        .pNext = &tl_type,
    };
    VkSemaphore tl_sem = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSemaphore(dev, &sci, NULL, &tl_sem));

    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    // Q0: fill bufs[0] with 0xCAFEBABE, copy -> bufs[1]
    VK_CHECK(vkBeginCommandBuffer(cmds[0], &bi));
    vkCmdFillBuffer(cmds[0], bufs[0], 0, buf_size, 0xCAFEBABEu);
    VkBufferMemoryBarrier b0 = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = bufs[0],
        .offset = 0,
        .size = buf_size,
    };
    vkCmdPipelineBarrier(
        cmds[0], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 0, NULL, 1, &b0, 0, NULL);
    VkBufferCopy copy = {.srcOffset = 0, .dstOffset = 0, .size = buf_size};
    vkCmdCopyBuffer(cmds[0], bufs[0], bufs[1], 1, &copy);
    VK_CHECK(vkEndCommandBuffer(cmds[0]));

    // Q1: wait timeline=1, copy bufs[1] -> bufs[2], signal timeline=2
    VK_CHECK(vkBeginCommandBuffer(cmds[1], &bi));
    vkCmdCopyBuffer(cmds[1], bufs[1], bufs[2], 1, &copy);
    VK_CHECK(vkEndCommandBuffer(cmds[1]));

    // Submit Q1 waiter FIRST, then Q0 signaler SECOND to test out-of-order queue unblock.
    uint64_t wait_val1 = 1;
    uint64_t sig_val2 = 2;
    VkTimelineSemaphoreSubmitInfo tsi1 = {
        .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
        .waitSemaphoreValueCount = 1,
        .pWaitSemaphoreValues = &wait_val1,
        .signalSemaphoreValueCount = 1,
        .pSignalSemaphoreValues = &sig_val2,
    };
    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo si1 = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .pNext = &tsi1,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = &tl_sem,
        .pWaitDstStageMask = &wait_stage,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmds[1],
        .signalSemaphoreCount = 1,
        .pSignalSemaphores = &tl_sem,
    };
    VK_CHECK(vkQueueSubmit(q1, 1, &si1, VK_NULL_HANDLE));

    uint64_t sig_val1 = 1;
    VkTimelineSemaphoreSubmitInfo tsi0 = {
        .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
        .signalSemaphoreValueCount = 1,
        .pSignalSemaphoreValues = &sig_val1,
    };
    VkSubmitInfo si0 = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .pNext = &tsi0,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmds[0],
        .signalSemaphoreCount = 1,
        .pSignalSemaphores = &tl_sem,
    };
    VK_CHECK(vkQueueSubmit(q0, 1, &si0, VK_NULL_HANDLE));

    VkSemaphoreWaitInfo swi = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
        .semaphoreCount = 1,
        .pSemaphores = &tl_sem,
        .pValues = &sig_val2,
    };
    VK_CHECK(vkWaitSemaphores(dev, &swi, UINT64_MAX));

    const uint32_t* dst_words = (const uint32_t*)mapped[2];
    for (uint32_t i = 0; i < buf_size / 4; ++i) {
        if (dst_words[i] != 0xCAFEBABEu) {
            fprintf(stderr, "FAIL: timeline test word[%u]=0x%x expected 0xCAFEBABE\n",
                    i, dst_words[i]);
            return 1;
        }
    }

    // ---- Test 2: VROOOM cooperative CP-pump regression test ----
    // Vulkan §7.5 restricts device-side vkCmdSetEvent -> vkCmdWaitEvents to a single queue, so
    // gate this cross-queue reverse-order handoff on VROOOM (and skip under strict VVL sync
    // validation when VROOOM_SKIP_NEGATIVE_VVL is set) to verify the CP thread cooperatively
    // pumps Q1 without deadlocking even when a misbehaving caller submits WaitEvents on Q0 first.
    const char* skip_neg = getenv("VROOOM_SKIP_NEGATIVE_VVL");
    int run_neg = (!skip_neg || !skip_neg[0] || strcmp(skip_neg, "0") == 0);
    if (is_vrooom && run_neg) {
        VkEventCreateInfo eci = {.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
        VkEvent ev = VK_NULL_HANDLE;
        VK_CHECK(vkCreateEvent(dev, &eci, NULL, &ev));

        // Q0: wait for ev, then copy bufs[0] -> bufs[2]
        VK_CHECK(vkBeginCommandBuffer(cmds[2], &bi));
        VkBufferMemoryBarrier ev_bar = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = bufs[0],
            .offset = 0,
            .size = buf_size,
        };
        vkCmdWaitEvents(
            cmds[2], 1, &ev,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, NULL, 1, &ev_bar, 0, NULL);
        vkCmdCopyBuffer(cmds[2], bufs[0], bufs[2], 1, &copy);
        VK_CHECK(vkEndCommandBuffer(cmds[2]));

        // Q1: fill bufs[0] with 0x13572468, then SetEvent(ev)
        VK_CHECK(vkBeginCommandBuffer(cmds[3], &bi));
        vkCmdFillBuffer(cmds[3], bufs[0], 0, buf_size, 0x13572468u);
        vkCmdSetEvent(cmds[3], ev, VK_PIPELINE_STAGE_TRANSFER_BIT);
        VK_CHECK(vkEndCommandBuffer(cmds[3]));

        VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VkFence f_q0 = VK_NULL_HANDLE;
        VkFence f_q1 = VK_NULL_HANDLE;
        VK_CHECK(vkCreateFence(dev, &fci, NULL, &f_q0));
        VK_CHECK(vkCreateFence(dev, &fci, NULL, &f_q1));

        VkSubmitInfo ev_wait_si = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cmds[2],
        };
        VkSubmitInfo ev_set_si = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cmds[3],
        };
        VK_CHECK(vkQueueSubmit(q0, 1, &ev_wait_si, f_q0));
        VK_CHECK(vkQueueSubmit(q1, 1, &ev_set_si, f_q1));

        VkFence fences[2] = {f_q0, f_q1};
        VK_CHECK(vkWaitForFences(dev, 2, fences, VK_TRUE, 10000000000ULL));

        for (uint32_t i = 0; i < buf_size / 4; ++i) {
            if (dst_words[i] != 0x13572468u) {
                fprintf(stderr, "FAIL: event test word[%u]=0x%x expected 0x13572468\n",
                        i, dst_words[i]);
                return 1;
            }
        }

        vkDestroyFence(dev, f_q1, NULL);
        vkDestroyFence(dev, f_q0, NULL);
        vkDestroyEvent(dev, ev, NULL);
    }

    vkDestroySemaphore(dev, tl_sem, NULL);
    vkFreeCommandBuffers(dev, pool, 4, cmds);
    vkDestroyCommandPool(dev, pool, NULL);
    for (int i = 0; i < 3; ++i) {
        vkUnmapMemory(dev, mems[i]);
        vkDestroyBuffer(dev, bufs[i], NULL);
        vkFreeMemory(dev, mems[i], NULL);
    }
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    printf("[multi_queue_sync_smoke] PASS (timeline ping-pong%s)\n",
           is_vrooom ? " + VROOOM cooperative reverse-order VkEvent" : "");
    return 0;
}
