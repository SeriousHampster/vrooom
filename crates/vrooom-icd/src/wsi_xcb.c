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

// X11/XCB WSI backend for VROOOM (`VK_KHR_xcb_surface` + `VK_KHR_swapchain`):
// - Priority 1: MIT-SHM (`xcb_shm_attach` + `xcb_shm_put_image`) for fast zero-socket-copy
//   presentation on X11 and XWayland (e.g. Chrome `--ozone-platform=x11`).
// - Priority 2: Chunked `xcb_put_image` fallback when MIT-SHM is unavailable.
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ipc.h>
#include <sys/mman.h>
#include <sys/shm.h>
#include <unistd.h>
#include <xcb/shm.h>
#include <xcb/xcb.h>

#define VROOOM_MAX_WSI_IMAGES 8
#define VK_FORMAT_R8G8B8A8_UNORM 37
#define VK_FORMAT_R8G8B8A8_SRGB 43
#define VK_FORMAT_A2B10G10R10_UNORM_PACK32 64
#define VK_FORMAT_R16G16B16A16_SFLOAT 97

static inline uint8_t f16_to_u8_clamped(uint16_t h) {
    uint32_t sign = (h >> 15) & 1u;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    if (sign || (exp == 0 && mant == 0)) return 0u;
    if (exp == 31u) return mant ? 0u : 255u;
    uint32_t bits;
    if (exp == 0) {
        float f = (float)mant * (1.0f / (float)(1u << 24));
        int v = (int)(f * 255.0f + 0.5f);
        return (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
    }
    bits = ((exp + 112u) << 23) | (mant << 13);
    float f;
    memcpy(&f, &bits, sizeof(f));
    if (f <= 0.0f) return 0u;
    if (f >= 1.0f) return 255u;
    return (uint8_t)(f * 255.0f + 0.5f);
}

typedef struct {
    void *mapped_ptr;
    size_t mapped_size;
    uint32_t stride;
    int shmid;
    xcb_shm_seg_t shmseg;
    int is_shm;
} VrooomXcbImage;

typedef struct {
    xcb_connection_t *conn;
    xcb_window_t window;
    xcb_gcontext_t gc;
    uint8_t depth;
    uint32_t width;
    uint32_t height;
    uint32_t init_win_w;
    uint32_t init_win_h;
    uint32_t bpp;
    uint32_t stride;
    uint32_t image_count;
    uint32_t next_idx;
    int needs_rb_swizzle;
    int is_a2b10g10r10;
    int is_fp16;
    int using_shm;
    int has_scaling;
    uint32_t max_req_bytes;
    uint8_t *swizzle_buf;
    size_t swizzle_cap;
    VrooomXcbImage images[VROOOM_MAX_WSI_IMAGES];
} VrooomXcbSwapchain;

int vrooom_xcb_get_window_size(
    xcb_connection_t *conn,
    xcb_window_t window,
    uint32_t *out_w,
    uint32_t *out_h) {
    if (!conn || !window || xcb_connection_has_error(conn)) {
        return 0;
    }
    xcb_get_geometry_cookie_t cookie = xcb_get_geometry(conn, window);
    xcb_get_geometry_reply_t *reply = xcb_get_geometry_reply(conn, cookie, NULL);
    if (!reply) {
        return 0;
    }
    if (out_w) *out_w = reply->width > 0 ? reply->width : 1;
    if (out_h) *out_h = reply->height > 0 ? reply->height : 1;
    free(reply);
    return 1;
}

static int xcb_has_shm(xcb_connection_t *conn) {
    xcb_shm_query_version_cookie_t cookie = xcb_shm_query_version(conn);
    xcb_shm_query_version_reply_t *reply =
        xcb_shm_query_version_reply(conn, cookie, NULL);
    if (!reply) {
        return 0;
    }
    int ok = (reply->major_version > 0);
    free(reply);
    return ok;
}

static void destroy_xcb_image(xcb_connection_t *conn, VrooomXcbImage *img) {
    if (img->is_shm) {
        if (img->shmseg && conn && !xcb_connection_has_error(conn)) {
            xcb_shm_detach(conn, img->shmseg);
        }
        if (img->mapped_ptr && img->mapped_ptr != (void *)-1) {
            shmdt(img->mapped_ptr);
        }
        if (img->shmid >= 0) {
            shmctl(img->shmid, IPC_RMID, NULL);
        }
    } else if (img->mapped_ptr && img->mapped_size > 0) {
        munmap(img->mapped_ptr, img->mapped_size);
    }
    memset(img, 0, sizeof(*img));
    img->shmid = -1;
}

void vrooom_xcb_swapchain_destroy(VrooomXcbSwapchain *sc) {
    if (!sc) return;
    for (uint32_t i = 0; i < sc->image_count; i++) {
        destroy_xcb_image(sc->conn, &sc->images[i]);
    }
    if (sc->gc && sc->conn && !xcb_connection_has_error(sc->conn)) {
        xcb_free_gc(sc->conn, sc->gc);
        xcb_flush(sc->conn);
    }
    free(sc->swizzle_buf);
    free(sc);
}

VrooomXcbSwapchain *vrooom_xcb_swapchain_create(
    xcb_connection_t *conn,
    xcb_window_t window,
    uint32_t width,
    uint32_t height,
    uint32_t vk_format,
    uint32_t image_count,
    int has_scaling) {
    if (!conn || !window || width == 0 || height == 0 || xcb_connection_has_error(conn)) {
        return NULL;
    }
    if (image_count < 2) image_count = 2;
    if (image_count > VROOOM_MAX_WSI_IMAGES) image_count = VROOOM_MAX_WSI_IMAGES;

    xcb_get_geometry_cookie_t gc_cookie = xcb_get_geometry(conn, window);
    xcb_get_geometry_reply_t *geom = xcb_get_geometry_reply(conn, gc_cookie, NULL);
    uint8_t depth = 24;
    uint32_t init_win_w = width;
    uint32_t init_win_h = height;
    if (geom) {
        if (geom->depth > 0) {
            depth = geom->depth;
        }
        if (geom->width > 0 && geom->height > 0) {
            init_win_w = geom->width;
            init_win_h = geom->height;
        }
        free(geom);
    }

    int is_fp16 = (vk_format == VK_FORMAT_R16G16B16A16_SFLOAT);
    int is_a2b10g10r10 = (vk_format == VK_FORMAT_A2B10G10R10_UNORM_PACK32);
    uint32_t bpp = is_fp16 ? 8u : 4u;
    uint64_t stride64 = (((uint64_t)width * (uint64_t)bpp) + 63ULL) & ~63ULL;
    if (stride64 < 64ULL) stride64 = 64ULL;
    if (stride64 > (uint64_t)UINT32_MAX || width > 0x7FFFu || height > 0x7FFFu) {
        return NULL;
    }

    VrooomXcbSwapchain *sc = (VrooomXcbSwapchain *)calloc(1, sizeof(*sc));
    if (!sc) return NULL;
    sc->conn = conn;
    sc->window = window;
    sc->depth = depth;
    sc->width = width;
    sc->height = height;
    sc->init_win_w = init_win_w;
    sc->init_win_h = init_win_h;
    sc->bpp = bpp;
    sc->stride = (uint32_t)stride64;
    sc->image_count = image_count;
    sc->has_scaling = has_scaling;
    sc->is_a2b10g10r10 = is_a2b10g10r10;
    sc->is_fp16 = is_fp16;
    sc->needs_rb_swizzle =
        (vk_format == VK_FORMAT_R8G8B8A8_UNORM || vk_format == VK_FORMAT_R8G8B8A8_SRGB);

    uint32_t max_req_words = xcb_get_maximum_request_length(conn);
    sc->max_req_bytes = (max_req_words > 64u) ? (max_req_words * 4u - 256u) : 65536u;
    if (sc->max_req_bytes > 4u * 1024u * 1024u) {
        sc->max_req_bytes = 4u * 1024u * 1024u;
    }

    sc->gc = xcb_generate_id(conn);
    uint32_t gc_vals[1] = {0}; // graphics_exposures = 0
    xcb_create_gc(conn, sc->gc, window, XCB_GC_GRAPHICS_EXPOSURES, gc_vals);

    long ps_raw = sysconf(_SC_PAGESIZE);
    size_t page_sz = (ps_raw > 0) ? (size_t)ps_raw : 4096u;
    uint64_t raw_bytes64 = stride64 * (uint64_t)height;
    uint64_t alloc64 = (raw_bytes64 + (uint64_t)page_sz - 1ULL) & ~((uint64_t)page_sz - 1ULL);
    if (alloc64 == 0 || alloc64 > (uint64_t)SIZE_MAX) {
        vrooom_xcb_swapchain_destroy(sc);
        return NULL;
    }
    size_t alloc_size = (size_t)alloc64;

    // MIT-SHM works zero-copy only when the pixel layout matches the window's native X11 depth.
    // A2B10G10R10 requires software channel conversion on 24/32-bit X11 visuals (and RGB10A2
    // bit-repacking on 30-bit BGR10 visuals).
    int try_shm = (!sc->needs_rb_swizzle) && (!sc->is_fp16) && (!sc->is_a2b10g10r10)
                  && (depth == 24 || depth == 32)
                  && ((sc->stride / 4u) <= 0xFFFFu) && xcb_has_shm(conn);
    sc->using_shm = try_shm;

    for (uint32_t i = 0; i < image_count; i++) {
        VrooomXcbImage *img = &sc->images[i];
        img->shmid = -1;
        img->stride = sc->stride;
        img->mapped_size = alloc_size;

        int shm_ok = 0;
        if (try_shm) {
            int shmid = shmget(IPC_PRIVATE, alloc_size, IPC_CREAT | 0600);
            if (shmid >= 0) {
                void *ptr = shmat(shmid, NULL, 0);
                if (ptr != (void *)-1) {
                    xcb_shm_seg_t seg = xcb_generate_id(conn);
                    xcb_void_cookie_t ac = xcb_shm_attach_checked(conn, seg, (uint32_t)shmid, 0);
                    xcb_generic_error_t *err = xcb_request_check(conn, ac);
                    // Mark segment for auto-removal as soon as server & client detach.
                    shmctl(shmid, IPC_RMID, NULL);
                    if (!err) {
                        img->mapped_ptr = ptr;
                        img->shmid = -1; // already marked IPC_RMID
                        img->shmseg = seg;
                        img->is_shm = 1;
                        shm_ok = 1;
                    } else {
                        free(err);
                        shmdt(ptr);
                    }
                } else {
                    shmctl(shmid, IPC_RMID, NULL);
                }
            }
        }

        if (!shm_ok) {
            sc->using_shm = 0;
            void *ptr = mmap(NULL, alloc_size, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (ptr == MAP_FAILED || !ptr) {
                sc->image_count = i;
                vrooom_xcb_swapchain_destroy(sc);
                return NULL;
            }
            img->mapped_ptr = ptr;
            img->is_shm = 0;
        }
    }

    xcb_flush(conn);
    return sc;
}

int vrooom_xcb_swapchain_using_shm(const VrooomXcbSwapchain *sc) {
    return sc ? sc->using_shm : 0;
}

uint32_t vrooom_xcb_swapchain_get_image(
    const VrooomXcbSwapchain *sc,
    uint32_t index,
    void **out_ptr,
    size_t *out_size,
    uint32_t *out_stride) {
    if (!sc || index >= sc->image_count) return 0;
    const VrooomXcbImage *img = &sc->images[index];
    if (out_ptr) *out_ptr = img->mapped_ptr;
    if (out_size) *out_size = img->mapped_size;
    if (out_stride) *out_stride = img->stride;
    return 1;
}

int vrooom_xcb_swapchain_acquire(
    VrooomXcbSwapchain *sc,
    uint64_t timeout_ns,
    uint32_t *out_index) {
    (void)timeout_ns;
    if (!sc || !out_index || xcb_connection_has_error(sc->conn)) {
        return -1;
    }
    *out_index = sc->next_idx;
    sc->next_idx = (sc->next_idx + 1u) % sc->image_count;
    return 0;
}

int vrooom_xcb_swapchain_present(VrooomXcbSwapchain *sc, uint32_t index) {
    if (!sc || index >= sc->image_count || xcb_connection_has_error(sc->conn)) {
        return -1;
    }
    VrooomXcbImage *img = &sc->images[index];
    if (img->is_shm && !sc->needs_rb_swizzle && !sc->is_fp16 && !sc->is_a2b10g10r10 &&
        sc->depth != 30) {
        uint16_t total_w = (uint16_t)(sc->stride / 4u);
        xcb_shm_put_image(
            sc->conn,
            sc->window,
            sc->gc,
            total_w,
            (uint16_t)sc->height,
            0,
            0,
            (uint16_t)sc->width,
            (uint16_t)sc->height,
            0,
            0,
            sc->depth,
            XCB_IMAGE_FORMAT_Z_PIXMAP,
            0,
            img->shmseg,
            0);
    } else {
        uint32_t row_bytes = sc->width * 4u;
        uint32_t rows_per_chunk = sc->max_req_bytes / row_bytes;
        if (rows_per_chunk == 0) rows_per_chunk = 1;
        if (rows_per_chunk > sc->height) rows_per_chunk = sc->height;

        size_t chunk_bytes = (size_t)rows_per_chunk * (size_t)row_bytes;
        if (sc->swizzle_cap < chunk_bytes) {
            uint8_t *nb = (uint8_t *)realloc(sc->swizzle_buf, chunk_bytes);
            if (!nb) return -1;
            sc->swizzle_buf = nb;
            sc->swizzle_cap = chunk_bytes;
        }

        const uint8_t *src = (const uint8_t *)img->mapped_ptr;
        for (uint32_t y = 0; y < sc->height; y += rows_per_chunk) {
            uint32_t n_rows = sc->height - y;
            if (n_rows > rows_per_chunk) n_rows = rows_per_chunk;
            for (uint32_t r = 0; r < n_rows; r++) {
                const uint8_t *srow = src + (size_t)(y + r) * (size_t)sc->stride;
                uint8_t *drow = sc->swizzle_buf + (size_t)r * (size_t)row_bytes;
                if (sc->is_fp16) {
                    const uint16_t *hrow = (const uint16_t *)srow;
                    if (sc->depth == 30) {
                        uint32_t *dwrow = (uint32_t *)drow;
                        for (uint32_t x = 0; x < sc->width; x++) {
                            uint32_t r8 = f16_to_u8_clamped(hrow[x * 4 + 0]);
                            uint32_t g8 = f16_to_u8_clamped(hrow[x * 4 + 1]);
                            uint32_t b8 = f16_to_u8_clamped(hrow[x * 4 + 2]);
                            uint32_t r10 = (r8 << 2) | (r8 >> 6);
                            uint32_t g10 = (g8 << 2) | (g8 >> 6);
                            uint32_t b10 = (b8 << 2) | (b8 >> 6);
                            dwrow[x] = (0x3u << 30) | (r10 << 20) | (g10 << 10) | b10;
                        }
                    } else {
                        for (uint32_t x = 0; x < sc->width; x++) {
                            drow[x * 4 + 0] = f16_to_u8_clamped(hrow[x * 4 + 2]);
                            drow[x * 4 + 1] = f16_to_u8_clamped(hrow[x * 4 + 1]);
                            drow[x * 4 + 2] = f16_to_u8_clamped(hrow[x * 4 + 0]);
                            drow[x * 4 + 3] = f16_to_u8_clamped(hrow[x * 4 + 3]);
                        }
                    }
                } else if (sc->is_a2b10g10r10) {
                    const uint32_t *wrow = (const uint32_t *)srow;
                    if (sc->depth == 30) {
                        // X11 depth-30 TrueColor visuals typically use R[29:20] G[19:10] B[9:0].
                        uint32_t *dwrow = (uint32_t *)drow;
                        for (uint32_t x = 0; x < sc->width; x++) {
                            uint32_t w = wrow[x];
                            uint32_t r = w & 0x3FFu;
                            uint32_t g = (w >> 10) & 0x3FFu;
                            uint32_t b = (w >> 20) & 0x3FFu;
                            uint32_t a = (w >> 30) & 0x3u;
                            dwrow[x] = (a << 30) | (r << 20) | (g << 10) | b;
                        }
                    } else {
                        // Convert A2B10G10R10 (R[9:0], G[19:10], B[29:20], A[31:30]) -> 8-bit BGRA.
                        for (uint32_t x = 0; x < sc->width; x++) {
                            uint32_t w = wrow[x];
                            uint32_t r10 = w & 0x3FFu;
                            uint32_t g10 = (w >> 10) & 0x3FFu;
                            uint32_t b10 = (w >> 20) & 0x3FFu;
                            uint32_t a2 = (w >> 30) & 0x3u;
                            drow[x * 4 + 0] = (uint8_t)((b10 * 255u + 511u) / 1023u);
                            drow[x * 4 + 1] = (uint8_t)((g10 * 255u + 511u) / 1023u);
                            drow[x * 4 + 2] = (uint8_t)((r10 * 255u + 511u) / 1023u);
                            drow[x * 4 + 3] = (uint8_t)(a2 * 85u);
                        }
                    }
                } else if (sc->depth == 30) {
                    // Expand 8-bit RGBA/BGRA swapchain into depth-30 X11 R[29:20] G[19:10] B[9:0].
                    uint32_t *dwrow = (uint32_t *)drow;
                    for (uint32_t x = 0; x < sc->width; x++) {
                        uint32_t r8 = sc->needs_rb_swizzle ? srow[x * 4 + 0] : srow[x * 4 + 2];
                        uint32_t g8 = srow[x * 4 + 1];
                        uint32_t b8 = sc->needs_rb_swizzle ? srow[x * 4 + 2] : srow[x * 4 + 0];
                        uint32_t a2 = (uint32_t)srow[x * 4 + 3] >> 6;
                        uint32_t r10 = (r8 << 2) | (r8 >> 6);
                        uint32_t g10 = (g8 << 2) | (g8 >> 6);
                        uint32_t b10 = (b8 << 2) | (b8 >> 6);
                        dwrow[x] = (a2 << 30) | (r10 << 20) | (g10 << 10) | b10;
                    }
                } else if (sc->needs_rb_swizzle) {
                    for (uint32_t x = 0; x < sc->width; x++) {
                        drow[x * 4 + 0] = srow[x * 4 + 2];
                        drow[x * 4 + 1] = srow[x * 4 + 1];
                        drow[x * 4 + 2] = srow[x * 4 + 0];
                        drow[x * 4 + 3] = srow[x * 4 + 3];
                    }
                } else {
                    memcpy(drow, srow, row_bytes);
                }
            }
            xcb_put_image(
                sc->conn,
                XCB_IMAGE_FORMAT_Z_PIXMAP,
                sc->window,
                sc->gc,
                (uint16_t)sc->width,
                (uint16_t)n_rows,
                0,
                (int16_t)y,
                0,
                sc->depth,
                n_rows * row_bytes,
                sc->swizzle_buf);
        }
    }
    xcb_flush(sc->conn);

    // Check if the window was resized after swapchain creation (also syncs MIT-SHM with X server).
    if (!sc->has_scaling) {
        uint32_t cur_w = 0, cur_h = 0;
        if (vrooom_xcb_get_window_size(sc->conn, sc->window, &cur_w, &cur_h)) {
            if (cur_w != sc->init_win_w || cur_h != sc->init_win_h) {
                return 2; // VK_ERROR_OUT_OF_DATE_KHR
            }
        }
    } else if (img->is_shm) {
        // Ensure X server has finished reading the SHM segment before next acquire overwrites it.
        xcb_get_input_focus_reply_t *sync_rep =
            xcb_get_input_focus_reply(sc->conn, xcb_get_input_focus(sc->conn), NULL);
        free(sync_rep);
    }
    return 0;
}
