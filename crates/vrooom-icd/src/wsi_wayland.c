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

// Wayland WSI backend for VROOOM:
// - Uses an ICD-private wl_event_queue + wl_proxy_wrapper so we NEVER steal events
//   from the application's default Wayland event queue.
// - Priority 1: zero-copy /dev/udmabuf + zwp_linux_dmabuf_v1 (with DMA_BUF_IOCTL_SYNC).
// - Priority 2: automatic fallback to wl_shm (memfd_create + wl_shm_pool).
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <linux/udmabuf.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <drm/drm_fourcc.h>
#include <wayland-client.h>

#include "linux-dmabuf-client-protocol.h"

#define VROOOM_MAX_WSI_IMAGES 8

typedef struct {
    void *mapped_ptr;
    size_t mapped_size;
    uint32_t stride;
    int memfd;
    int dmabuf_fd;
    struct wl_buffer *buffer;
    int busy;
    int is_dmabuf;
} VrooomWlImage;

typedef struct {
    struct wl_display *dpy;
    struct wl_surface *surface;
    struct wl_event_queue *queue;
    struct wl_display *dpy_wrapper;
    struct wl_surface *surface_wrapper;
    struct wl_registry *registry;
    struct wl_shm *shm;
    struct zwp_linux_dmabuf_v1 *dmabuf;
    struct wl_callback *frame_cb;
    int frame_pending;
    int frame_timed_out;

    uint32_t width;
    uint32_t height;
    uint32_t bpp;
    uint32_t stride;
    uint32_t image_count;
    uint32_t next_idx;
    int use_vsync;
    int using_dmabuf;
    VrooomWlImage images[VROOOM_MAX_WSI_IMAGES];
} VrooomWlSwapchain;

static void reg_global(
    void *data,
    struct wl_registry *reg,
    uint32_t id,
    const char *iface,
    uint32_t version) {
    VrooomWlSwapchain *sc = (VrooomWlSwapchain *)data;
    if (strcmp(iface, wl_shm_interface.name) == 0 && !sc->shm) {
        sc->shm = (struct wl_shm *)wl_registry_bind(reg, id, &wl_shm_interface, 1);
    } else if (strcmp(iface, zwp_linux_dmabuf_v1_interface.name) == 0 && !sc->dmabuf) {
        uint32_t bind_ver = version < 3 ? version : 3;
        sc->dmabuf = (struct zwp_linux_dmabuf_v1 *)wl_registry_bind(
            reg, id, &zwp_linux_dmabuf_v1_interface, bind_ver);
    }
}

static void reg_global_remove(void *data, struct wl_registry *reg, uint32_t id) {
    (void)data;
    (void)reg;
    (void)id;
}

static const struct wl_registry_listener kRegListener = {
    .global = reg_global,
    .global_remove = reg_global_remove,
};

static void buffer_release(void *data, struct wl_buffer *buf) {
    (void)buf;
    VrooomWlImage *img = (VrooomWlImage *)data;
    img->busy = 0;
}

static const struct wl_buffer_listener kBufListener = {
    .release = buffer_release,
};

static void frame_done(void *data, struct wl_callback *cb, uint32_t time_ms) {
    (void)time_ms;
    VrooomWlSwapchain *sc = (VrooomWlSwapchain *)data;
    if (sc->frame_cb == cb) {
        wl_callback_destroy(cb);
        sc->frame_cb = NULL;
    }
    sc->frame_pending = 0;
    sc->frame_timed_out = 0;
}

static const struct wl_callback_listener kFrameListener = {
    .done = frame_done,
};

typedef struct {
    struct wl_buffer *buffer;
    int done;
    int failed;
} DmabufCreateCtx;

static void dmabuf_created(
    void *data, struct zwp_linux_buffer_params_v1 *params, struct wl_buffer *buf) {
    (void)params;
    DmabufCreateCtx *ctx = (DmabufCreateCtx *)data;
    ctx->buffer = buf;
    ctx->done = 1;
}

static void dmabuf_failed(void *data, struct zwp_linux_buffer_params_v1 *params) {
    (void)params;
    DmabufCreateCtx *ctx = (DmabufCreateCtx *)data;
    ctx->failed = 1;
    ctx->done = 1;
}

static const struct zwp_linux_buffer_params_v1_listener kDmabufParamsListener = {
    .created = dmabuf_created,
    .failed = dmabuf_failed,
};

static void dmabuf_sync(int dmabuf_fd, uint64_t flags) {
    if (dmabuf_fd < 0) {
        return;
    }
    struct dma_buf_sync sync;
    sync.flags = flags;
    while (ioctl(dmabuf_fd, DMA_BUF_IOCTL_SYNC, &sync) == -1 &&
           (errno == EINTR || errno == EAGAIN)) {
    }
}

static uint64_t mono_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

// Wait for an event on our private queue until `deadline_ns` (UINT64_MAX = infinite, 0 = non-blocking).
// Returns 1 if events were dispatched, 0 on timeout, -1 on display error.
static int wait_queue_event_until(VrooomWlSwapchain *sc, uint64_t deadline_ns) {
    if (wl_display_get_error(sc->dpy) != 0) {
        return -1;
    }
    int init_disp = wl_display_dispatch_queue_pending(sc->dpy, sc->queue);
    if (init_disp < 0) {
        return -1;
    }
    if (init_disp > 0) {
        return 1;
    }
    for (;;) {
        while (wl_display_prepare_read_queue(sc->dpy, sc->queue) != 0) {
            int disp = wl_display_dispatch_queue_pending(sc->dpy, sc->queue);
            if (disp < 0 || wl_display_get_error(sc->dpy) != 0) {
                return -1;
            }
            if (disp > 0) {
                return 1;
            }
        }
        if (wl_display_flush(sc->dpy) < 0 && errno != EAGAIN) {
            wl_display_cancel_read(sc->dpy);
            return -1;
        }

        int timeout_ms = -1;
        if (deadline_ns == 0) {
            timeout_ms = 0;
        } else if (deadline_ns != UINT64_MAX) {
            uint64_t now = mono_now_ns();
            if (now >= deadline_ns) {
                wl_display_cancel_read(sc->dpy);
                return 0;
            }
            uint64_t rem_ns = deadline_ns - now;
            uint64_t ceil_ms = (rem_ns + 999999ULL) / 1000000ULL;
            if (ceil_ms < 1ULL) ceil_ms = 1ULL;
            if (ceil_ms > (uint64_t)INT32_MAX) ceil_ms = (uint64_t)INT32_MAX;
            timeout_ms = (int)ceil_ms;
        }

        struct pollfd pfd;
        pfd.fd = wl_display_get_fd(sc->dpy);
        pfd.events = POLLIN;
        pfd.revents = 0;
        int pr = poll(&pfd, 1, timeout_ms);
        if (pr > 0) {
            if ((pfd.revents & (POLLERR | POLLNVAL)) ||
                ((pfd.revents & POLLHUP) && !(pfd.revents & POLLIN))) {
                wl_display_cancel_read(sc->dpy);
                return -1;
            }
            if (wl_display_read_events(sc->dpy) < 0) {
                return -1;
            }
            int disp = wl_display_dispatch_queue_pending(sc->dpy, sc->queue);
            if (disp < 0 || wl_display_get_error(sc->dpy) != 0) {
                return -1;
            }
            if ((pfd.revents & POLLHUP) && disp == 0) {
                return -1;
            }
            return 1;
        }
        wl_display_cancel_read(sc->dpy);
        if (pr < 0 && errno == EINTR) {
            continue;
        }
        if (pr < 0) {
            return -1;
        }
        return 0;
    }
}

static uint32_t vk_format_bpp(uint32_t vk_format) {
    // VK_FORMAT_R16G16B16A16_SFLOAT = 97 (8 bpp); all other advertised WSI formats are 4 bpp.
    return (vk_format == 97u) ? 8u : 4u;
}

static void map_vk_format(
    uint32_t vk_format, int opaque, uint32_t *out_drm_fourcc, uint32_t *out_shm_fmt) {
    // VK_FORMAT_R16G16B16A16_SFLOAT = 97
    // VK_FORMAT_R8G8B8A8_UNORM = 37, VK_FORMAT_R8G8B8A8_SRGB = 43
    // VK_FORMAT_B8G8R8A8_UNORM = 44, VK_FORMAT_B8G8R8A8_SRGB = 50
    // VK_FORMAT_A2B10G10R10_UNORM_PACK32 = 64
    if (vk_format == 97u) {
#ifdef DRM_FORMAT_ABGR16161616F
        *out_drm_fourcc = opaque ? DRM_FORMAT_XBGR16161616F : DRM_FORMAT_ABGR16161616F;
#else
        *out_drm_fourcc = opaque ? 0x48344258u : 0x48344241u; // 'XB4H' : 'AB4H'
#endif
#ifdef WL_SHM_FORMAT_ABGR16161616F
        *out_shm_fmt = opaque ? WL_SHM_FORMAT_XBGR16161616F : WL_SHM_FORMAT_ABGR16161616F;
#else
        *out_shm_fmt = *out_drm_fourcc;
#endif
    } else if (vk_format == 64u) {
        *out_drm_fourcc = opaque ? DRM_FORMAT_XBGR2101010 : DRM_FORMAT_ABGR2101010;
        *out_shm_fmt = opaque ? WL_SHM_FORMAT_XBGR2101010 : WL_SHM_FORMAT_ABGR2101010;
    } else if (vk_format == 37u || vk_format == 43u) {
        *out_drm_fourcc = opaque ? DRM_FORMAT_XBGR8888 : DRM_FORMAT_ABGR8888;
        *out_shm_fmt = opaque ? WL_SHM_FORMAT_XBGR8888 : WL_SHM_FORMAT_ABGR8888;
    } else {
        *out_drm_fourcc = opaque ? DRM_FORMAT_XRGB8888 : DRM_FORMAT_ARGB8888;
        *out_shm_fmt = opaque ? WL_SHM_FORMAT_XRGB8888 : WL_SHM_FORMAT_ARGB8888;
    }
}

void vrooom_wl_swapchain_destroy(VrooomWlSwapchain *sc) {
    if (!sc) {
        return;
    }
    if (sc->frame_cb) {
        wl_callback_destroy(sc->frame_cb);
        sc->frame_cb = NULL;
    }
    for (uint32_t i = 0; i < sc->image_count; i++) {
        VrooomWlImage *img = &sc->images[i];
        if (img->buffer) {
            wl_buffer_destroy(img->buffer);
        }
        if (img->mapped_ptr && img->mapped_ptr != MAP_FAILED) {
            munmap(img->mapped_ptr, img->mapped_size);
        }
        if (img->dmabuf_fd >= 0) {
            close(img->dmabuf_fd);
        }
        if (img->memfd >= 0) {
            close(img->memfd);
        }
    }
    if (sc->dmabuf) {
        zwp_linux_dmabuf_v1_destroy(sc->dmabuf);
    }
    if (sc->shm) {
        wl_shm_destroy(sc->shm);
    }
    if (sc->registry) {
        wl_registry_destroy(sc->registry);
    }
    if (sc->surface_wrapper) {
        wl_proxy_wrapper_destroy(sc->surface_wrapper);
    }
    if (sc->dpy_wrapper) {
        wl_proxy_wrapper_destroy(sc->dpy_wrapper);
    }
    if (sc->queue) {
        wl_event_queue_destroy(sc->queue);
    }
    free(sc);
}

VrooomWlSwapchain *vrooom_wl_swapchain_create(
    struct wl_display *dpy,
    struct wl_surface *surface,
    uint32_t width,
    uint32_t height,
    uint32_t vk_format,
    uint32_t image_count,
    int use_vsync,
    int opaque,
    int force_shm) {
    if (!dpy || !surface || width == 0 || height == 0) {
        return NULL;
    }
    if (image_count < 2) {
        image_count = 2;
    }
    if (image_count > VROOOM_MAX_WSI_IMAGES) {
        image_count = VROOOM_MAX_WSI_IMAGES;
    }

    uint32_t bpp = vk_format_bpp(vk_format);
    uint64_t stride64 = (((uint64_t)width * (uint64_t)bpp) + 63ULL) & ~63ULL;
    if (stride64 < 64ULL) {
        stride64 = 64ULL;
    }
    if (stride64 > (uint64_t)INT32_MAX) {
        return NULL;
    }

    VrooomWlSwapchain *sc = (VrooomWlSwapchain *)calloc(1, sizeof(VrooomWlSwapchain));
    if (!sc) {
        return NULL;
    }
    sc->dpy = dpy;
    sc->surface = surface;
    sc->width = width;
    sc->height = height;
    sc->bpp = bpp;
    sc->stride = (uint32_t)stride64;
    sc->image_count = image_count;
    sc->use_vsync = use_vsync;
    for (uint32_t i = 0; i < VROOOM_MAX_WSI_IMAGES; i++) {
        sc->images[i].memfd = -1;
        sc->images[i].dmabuf_fd = -1;
    }

    sc->queue = wl_display_create_queue(dpy);
    if (!sc->queue) {
        vrooom_wl_swapchain_destroy(sc);
        return NULL;
    }
    sc->dpy_wrapper = (struct wl_display *)wl_proxy_create_wrapper(dpy);
    sc->surface_wrapper = (struct wl_surface *)wl_proxy_create_wrapper(surface);
    if (!sc->dpy_wrapper || !sc->surface_wrapper) {
        vrooom_wl_swapchain_destroy(sc);
        return NULL;
    }
    wl_proxy_set_queue((struct wl_proxy *)sc->dpy_wrapper, sc->queue);
    wl_proxy_set_queue((struct wl_proxy *)sc->surface_wrapper, sc->queue);

    sc->registry = wl_display_get_registry(sc->dpy_wrapper);
    if (!sc->registry) {
        vrooom_wl_swapchain_destroy(sc);
        return NULL;
    }
    wl_registry_add_listener(sc->registry, &kRegListener, sc);
    if (wl_display_roundtrip_queue(dpy, sc->queue) < 0) {
        vrooom_wl_swapchain_destroy(sc);
        return NULL;
    }

    long ps_raw = sysconf(_SC_PAGESIZE);
    size_t page_sz = (ps_raw > 0) ? (size_t)ps_raw : 4096u;
    uint64_t raw_bytes64 = stride64 * (uint64_t)sc->height;
    uint64_t alloc64 = (raw_bytes64 + (uint64_t)page_sz - 1ULL) & ~((uint64_t)page_sz - 1ULL);
    if (alloc64 == 0 || alloc64 > (uint64_t)INT32_MAX) {
        vrooom_wl_swapchain_destroy(sc);
        return NULL;
    }
    size_t alloc_size = (size_t)alloc64;

    uint32_t drm_fourcc = 0;
    uint32_t shm_fmt = 0;
    map_vk_format(vk_format, opaque, &drm_fourcc, &shm_fmt);

    int udmabuf_dev = -1;
    if (!force_shm && sc->dmabuf != NULL) {
        udmabuf_dev = open("/dev/udmabuf", O_RDWR | O_CLOEXEC);
    }

    int try_dmabuf = (udmabuf_dev >= 0 && sc->dmabuf != NULL);
    int all_dmabuf = try_dmabuf;

    for (uint32_t i = 0; i < image_count; i++) {
        VrooomWlImage *img = &sc->images[i];
        img->stride = sc->stride;
        img->mapped_size = alloc_size;

        int mfd = memfd_create("vrooom-swapchain", MFD_CLOEXEC | MFD_ALLOW_SEALING);
        if (mfd < 0) {
            if (udmabuf_dev >= 0) close(udmabuf_dev);
            vrooom_wl_swapchain_destroy(sc);
            return NULL;
        }
        if (ftruncate(mfd, (off_t)alloc_size) != 0) {
            close(mfd);
            if (udmabuf_dev >= 0) close(udmabuf_dev);
            vrooom_wl_swapchain_destroy(sc);
            return NULL;
        }
        void *ptr = mmap(NULL, alloc_size, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
        if (ptr == MAP_FAILED) {
            close(mfd);
            if (udmabuf_dev >= 0) close(udmabuf_dev);
            vrooom_wl_swapchain_destroy(sc);
            return NULL;
        }
        img->memfd = mfd;
        img->mapped_ptr = ptr;

        struct wl_buffer *buf = NULL;
        if (try_dmabuf) {
            if (fcntl(mfd, F_ADD_SEALS, F_SEAL_SHRINK) == 0) {
                struct udmabuf_create req;
                memset(&req, 0, sizeof(req));
                req.memfd = (uint32_t)mfd;
                req.flags = UDMABUF_FLAGS_CLOEXEC;
                req.offset = 0;
                req.size = (uint64_t)alloc_size;
                int dmabuf_fd = ioctl(udmabuf_dev, UDMABUF_CREATE, &req);
                if (dmabuf_fd >= 0) {
                    DmabufCreateCtx ctx;
                    memset(&ctx, 0, sizeof(ctx));
                    struct zwp_linux_buffer_params_v1 *params =
                        zwp_linux_dmabuf_v1_create_params(sc->dmabuf);
                    if (params) {
                        zwp_linux_buffer_params_v1_add_listener(params, &kDmabufParamsListener, &ctx);
                        zwp_linux_buffer_params_v1_add(params, dmabuf_fd, 0, 0, sc->stride, 0, 0);
                        zwp_linux_buffer_params_v1_create(
                            params, (int32_t)width, (int32_t)height, drm_fourcc, 0);
                        if (wl_display_roundtrip_queue(dpy, sc->queue) < 0) {
                            ctx.failed = 1;
                        }
                        zwp_linux_buffer_params_v1_destroy(params);
                    } else {
                        ctx.failed = 1;
                    }
                    if (ctx.buffer && !ctx.failed) {
                        buf = ctx.buffer;
                        img->dmabuf_fd = dmabuf_fd;
                        img->is_dmabuf = 1;
                    } else {
                        close(dmabuf_fd);
                        try_dmabuf = 0;
                        all_dmabuf = 0;
                    }
                } else {
                    try_dmabuf = 0;
                    all_dmabuf = 0;
                }
            } else {
                try_dmabuf = 0;
                all_dmabuf = 0;
            }
        }

        if (!buf) {
            all_dmabuf = 0;
            if (!sc->shm) {
                if (udmabuf_dev >= 0) close(udmabuf_dev);
                vrooom_wl_swapchain_destroy(sc);
                return NULL;
            }
            struct wl_shm_pool *pool = wl_shm_create_pool(sc->shm, mfd, (int32_t)alloc_size);
            if (!pool) {
                if (udmabuf_dev >= 0) close(udmabuf_dev);
                vrooom_wl_swapchain_destroy(sc);
                return NULL;
            }
            buf = wl_shm_pool_create_buffer(
                pool, 0, (int32_t)width, (int32_t)height, (int32_t)sc->stride, shm_fmt);
            wl_shm_pool_destroy(pool);
            if (!buf) {
                if (udmabuf_dev >= 0) close(udmabuf_dev);
                vrooom_wl_swapchain_destroy(sc);
                return NULL;
            }
        }

        wl_buffer_add_listener(buf, &kBufListener, img);
        img->buffer = buf;
    }

    if (udmabuf_dev >= 0) {
        close(udmabuf_dev);
    }
    sc->using_dmabuf = all_dmabuf;
    return sc;
}

int vrooom_wl_swapchain_using_dmabuf(const VrooomWlSwapchain *sc) {
    return sc ? sc->using_dmabuf : 0;
}

uint32_t vrooom_wl_swapchain_get_image(
    const VrooomWlSwapchain *sc,
    uint32_t index,
    void **out_ptr,
    size_t *out_size,
    uint32_t *out_stride) {
    if (!sc || index >= sc->image_count) {
        return 0;
    }
    const VrooomWlImage *img = &sc->images[index];
    if (out_ptr) *out_ptr = img->mapped_ptr;
    if (out_size) *out_size = img->mapped_size;
    if (out_stride) *out_stride = img->stride;
    return 1;
}

// Returns 0 on success, 1 on timeout, -1 on error.
int vrooom_wl_swapchain_acquire(
    VrooomWlSwapchain *sc, uint64_t timeout_ns, uint32_t *out_index) {
    if (!sc || !out_index) {
        return -1;
    }
    uint64_t deadline_ns = UINT64_MAX;
    if (timeout_ns == 0) {
        deadline_ns = 0;
    } else if (timeout_ns != UINT64_MAX) {
        uint64_t now = mono_now_ns();
        deadline_ns = (UINT64_MAX - now > timeout_ns) ? (now + timeout_ns) : (UINT64_MAX - 1ULL);
    }

    if (wl_display_dispatch_queue_pending(sc->dpy, sc->queue) < 0) {
        return -1;
    }

    for (;;) {
        for (uint32_t k = 0; k < sc->image_count; k++) {
            uint32_t idx = (sc->next_idx + k) % sc->image_count;
            if (!sc->images[idx].busy) {
                sc->images[idx].busy = 1;
                sc->next_idx = (idx + 1) % sc->image_count;
                if (sc->images[idx].is_dmabuf) {
                    dmabuf_sync(
                        sc->images[idx].dmabuf_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW);
                }
                *out_index = idx;
                return 0;
            }
        }
        int r = wait_queue_event_until(sc, deadline_ns);
        if (r < 0) {
            return -1;
        }
        if (r == 0) {
            return 1; // timeout
        }
    }
}

void vrooom_wl_swapchain_release(VrooomWlSwapchain *sc, uint32_t index) {
    if (!sc || index >= sc->image_count) {
        return;
    }
    VrooomWlImage *img = &sc->images[index];
    if (img->busy) {
        if (img->is_dmabuf) {
            dmabuf_sync(img->dmabuf_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW);
        }
        img->busy = 0;
    }
}

int vrooom_wl_swapchain_present(VrooomWlSwapchain *sc, uint32_t index) {
    if (!sc || index >= sc->image_count) {
        return -1;
    }
    VrooomWlImage *img = &sc->images[index];

    if (img->is_dmabuf) {
        dmabuf_sync(img->dmabuf_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW);
    }

    // In FIFO mode, wait for the previous wl_surface.frame callback before committing next frame.
    if (sc->use_vsync) {
        if (wl_display_dispatch_queue_pending(sc->dpy, sc->queue) < 0) {
            return -1;
        }
        if (sc->frame_pending && !sc->frame_timed_out) {
            uint64_t frame_deadline = mono_now_ns() + 16ULL * 1000000ULL;
            while (sc->frame_pending) {
                int r = wait_queue_event_until(sc, frame_deadline);
                if (r < 0) {
                    return -1;
                }
                if (r == 0) {
                    sc->frame_timed_out = 1;
                    break;
                }
            }
        }
        if (!sc->frame_pending) {
            if (sc->frame_cb) {
                wl_callback_destroy(sc->frame_cb);
                sc->frame_cb = NULL;
            }
            sc->frame_pending = 1;
            sc->frame_cb = wl_surface_frame(sc->surface_wrapper);
            if (sc->frame_cb) {
                wl_callback_add_listener(sc->frame_cb, &kFrameListener, sc);
            } else {
                sc->frame_pending = 0;
            }
        }
    }

    wl_surface_attach(sc->surface_wrapper, img->buffer, 0, 0);
    if (wl_proxy_get_version((struct wl_proxy *)sc->surface) >= 4) {
        wl_surface_damage_buffer(
            sc->surface_wrapper, 0, 0, (int32_t)sc->width, (int32_t)sc->height);
    } else {
        wl_surface_damage(
            sc->surface_wrapper, 0, 0, (int32_t)sc->width, (int32_t)sc->height);
    }
    wl_surface_commit(sc->surface_wrapper);
    if (wl_display_flush(sc->dpy) < 0 && errno != EAGAIN) {
        return -1;
    }
    if (wl_display_dispatch_queue_pending(sc->dpy, sc->queue) < 0) {
        return -1;
    }
    return 0;
}

// ============================================================================
// Compositor Surface Format Probing (wl_shm + optional zwp_linux_dmabuf_v1)
// Bit 0: BGRA8, Bit 1: RGBA8, Bit 2: A2B10G10R10, Bit 3: R16G16B16A16_SFLOAT
// ============================================================================

typedef struct {
    struct wl_shm *shm;
    struct zwp_linux_dmabuf_v1 *dmabuf;
    uint32_t dmabuf_version;
    uint32_t mask;
    int check_dmabuf;
} WlFormatQueryCtx;

static void record_wl_format_bit(WlFormatQueryCtx *ctx, uint32_t fmt) {
    if (fmt == WL_SHM_FORMAT_ARGB8888 || fmt == WL_SHM_FORMAT_XRGB8888 ||
        fmt == DRM_FORMAT_ARGB8888 || fmt == DRM_FORMAT_XRGB8888) {
        ctx->mask |= 1u << 0;
    } else if (fmt == WL_SHM_FORMAT_ABGR8888 || fmt == WL_SHM_FORMAT_XBGR8888 ||
               fmt == DRM_FORMAT_ABGR8888 || fmt == DRM_FORMAT_XBGR8888) {
        ctx->mask |= 1u << 1;
    } else if (fmt == WL_SHM_FORMAT_ABGR2101010 || fmt == WL_SHM_FORMAT_XBGR2101010 ||
               fmt == DRM_FORMAT_ABGR2101010 || fmt == DRM_FORMAT_XBGR2101010) {
        ctx->mask |= 1u << 2;
    }
#ifdef WL_SHM_FORMAT_ABGR16161616F
    else if (fmt == WL_SHM_FORMAT_ABGR16161616F || fmt == WL_SHM_FORMAT_XBGR16161616F) {
        ctx->mask |= 1u << 3;
    }
#endif
#ifdef DRM_FORMAT_ABGR16161616F
    else if (fmt == DRM_FORMAT_ABGR16161616F || fmt == DRM_FORMAT_XBGR16161616F) {
        ctx->mask |= 1u << 3;
    }
#endif
    else if (fmt == 0x48344241u || fmt == 0x48344258u) { // 'AB4H' / 'XB4H'
        ctx->mask |= 1u << 3;
    }
}

static void query_shm_format(void *data, struct wl_shm *shm, uint32_t format) {
    (void)shm;
    record_wl_format_bit((WlFormatQueryCtx *)data, format);
}

static const struct wl_shm_listener kQueryShmListener = {
    .format = query_shm_format,
};

static void query_dmabuf_format(
    void *data, struct zwp_linux_dmabuf_v1 *dmabuf, uint32_t format) {
    (void)dmabuf;
    WlFormatQueryCtx *ctx = (WlFormatQueryCtx *)data;
    // v3+ compositors emit both deprecated `.format` (ignoring modifiers) and `.modifier`;
    // only accept linear-modifier formats via `query_dmabuf_modifier` when bound at v3+.
    if (ctx->dmabuf_version >= 3) {
        return;
    }
    record_wl_format_bit(ctx, format);
}

static void query_dmabuf_modifier(
    void *data,
    struct zwp_linux_dmabuf_v1 *dmabuf,
    uint32_t format,
    uint32_t modifier_hi,
    uint32_t modifier_lo) {
    (void)dmabuf;
    // Linear modifier (0) only — udmabuf exports linear buffers.
    if (modifier_hi == 0 && modifier_lo == 0) {
        record_wl_format_bit((WlFormatQueryCtx *)data, format);
    }
}

static const struct zwp_linux_dmabuf_v1_listener kQueryDmabufListener = {
    .format = query_dmabuf_format,
    .modifier = query_dmabuf_modifier,
};

static void query_reg_global(
    void *data,
    struct wl_registry *reg,
    uint32_t id,
    const char *iface,
    uint32_t version) {
    WlFormatQueryCtx *ctx = (WlFormatQueryCtx *)data;
    if (strcmp(iface, wl_shm_interface.name) == 0 && !ctx->shm) {
        ctx->shm = (struct wl_shm *)wl_registry_bind(reg, id, &wl_shm_interface, 1);
        if (ctx->shm) {
            wl_shm_add_listener(ctx->shm, &kQueryShmListener, ctx);
        }
    } else if (ctx->check_dmabuf &&
               strcmp(iface, zwp_linux_dmabuf_v1_interface.name) == 0 && !ctx->dmabuf) {
        uint32_t bind_ver = version < 3 ? version : 3;
        ctx->dmabuf_version = bind_ver;
        ctx->dmabuf = (struct zwp_linux_dmabuf_v1 *)wl_registry_bind(
            reg, id, &zwp_linux_dmabuf_v1_interface, bind_ver);
        if (ctx->dmabuf) {
            zwp_linux_dmabuf_v1_add_listener(ctx->dmabuf, &kQueryDmabufListener, ctx);
        }
    }
}

static void query_reg_global_remove(void *data, struct wl_registry *reg, uint32_t id) {
    (void)data;
    (void)reg;
    (void)id;
}

static const struct wl_registry_listener kQueryRegListener = {
    .global = query_reg_global,
    .global_remove = query_reg_global_remove,
};

uint32_t vrooom_wl_query_surface_formats(struct wl_display *dpy, int force_shm) {
    // Always guarantee bit 0 (BGRA8 / ARGB8888) as Wayland wl_shm spec baseline.
    if (!dpy || wl_display_get_error(dpy) != 0) {
        return 1u;
    }
    struct wl_event_queue *q = wl_display_create_queue(dpy);
    if (!q) {
        return 1u;
    }
    struct wl_display *dpy_w = (struct wl_display *)wl_proxy_create_wrapper(dpy);
    if (!dpy_w) {
        wl_event_queue_destroy(q);
        return 1u;
    }
    wl_proxy_set_queue((struct wl_proxy *)dpy_w, q);

    WlFormatQueryCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.mask = 1u;
    ctx.check_dmabuf = (!force_shm && access("/dev/udmabuf", R_OK | W_OK) == 0) ? 1 : 0;

    struct wl_registry *reg = wl_display_get_registry(dpy_w);
    if (reg) {
        wl_registry_add_listener(reg, &kQueryRegListener, &ctx);
        if (wl_display_roundtrip_queue(dpy, q) >= 0 && (ctx.shm || ctx.dmabuf)) {
            (void)wl_display_roundtrip_queue(dpy, q);
        }
        if (ctx.dmabuf) {
            zwp_linux_dmabuf_v1_destroy(ctx.dmabuf);
        }
        if (ctx.shm) {
            wl_shm_destroy(ctx.shm);
        }
        wl_registry_destroy(reg);
    }
    wl_proxy_wrapper_destroy(dpy_w);
    wl_event_queue_destroy(q);
    return ctx.mask;
}
