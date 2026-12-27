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

//! Window System Integration (WSI) & `VK_KHR_swapchain` for VROOOM:
//! - Priority 1: Wayland (`zwp_linux_dmabuf_v1` via zero-copy `/dev/udmabuf` with
//!   automatic `wl_shm` fallback, or forced `wl_shm` via `VROOOM_WSI_SHM=1`).
//! - Priority 2: Headless (`VK_EXT_headless_surface`) backed by page-aligned `mmap`.

use vrooom_sched::PoisonExt;
use core::ffi::c_void;
use std::collections::VecDeque;
use std::sync::{Condvar, Mutex};
#[cfg(not(target_os = "android"))]
use std::sync::OnceLock;

use vrooom_vk::{sys, GenHandle};

pub const VK_KHR_XLIB_SURFACE_EXTENSION_NAME: &str = "VK_KHR_xlib_surface";
pub const VK_KHR_XLIB_SURFACE_SPEC_VERSION: u32 = 6;

/// Bit-exact `VkIcdSurfaceXlib` layout from Khronos `vk_icd.h` (64-bit LP64).
#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct VkIcdSurfaceXlib {
    pub base: sys::VkIcdSurfaceBase,
    pub dpy: *mut c_void,
    pub window: libc::c_ulong,
}

/// Bit-exact `VkXlibSurfaceCreateInfoKHR` layout from Khronos `vulkan_xlib.h` (64-bit LP64).
#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct VkXlibSurfaceCreateInfoKHR {
    pub s_type: sys::VkStructureType,
    pub p_next: *const c_void,
    pub flags: sys::VkFlags,
    pub dpy: *mut c_void,
    pub window: libc::c_ulong,
}

/// Resolve an Xlib `Display*` to its underlying `xcb_connection_t*` via `XGetXCBConnection`
/// from `libX11-xcb.so.1` (loaded dynamically so no extra link-time Xlib dependency is required).
#[cfg(not(target_os = "android"))]
pub unsafe fn xlib_display_to_xcb(dpy: *mut c_void) -> *mut sys::xcb_connection_t {
    if dpy.is_null() {
        return core::ptr::null_mut();
    }
    type XGetXcbConnFn = unsafe extern "C" fn(*mut c_void) -> *mut sys::xcb_connection_t;
    static FN_CACHE: OnceLock<Option<XGetXcbConnFn>> = OnceLock::new();
    let func = *FN_CACHE.get_or_init(|| {
        let mut sym = libc::dlsym(libc::RTLD_DEFAULT, c"XGetXCBConnection".as_ptr());
        if sym.is_null() {
            let handle = libc::dlopen(
                c"libX11-xcb.so.1".as_ptr(),
                libc::RTLD_LAZY | libc::RTLD_LOCAL,
            );
            if !handle.is_null() {
                sym = libc::dlsym(handle, c"XGetXCBConnection".as_ptr());
            }
        }
        if sym.is_null() {
            None
        } else {
            Some(core::mem::transmute::<*mut c_void, XGetXcbConnFn>(sym))
        }
    });
    match func {
        Some(f) => f(dpy),
        None => core::ptr::null_mut(),
    }
}

pub const MAX_SWAPCHAINS: usize = 32;
pub const MAX_SWAPCHAIN_IMAGES: usize = 8;

#[cfg(not(target_os = "android"))]
#[repr(C)]
struct VrooomWlSwapchain {
    _opaque: [u8; 0],
}

#[cfg(not(target_os = "android"))]
#[repr(C)]
struct VrooomXcbSwapchain {
    _opaque: [u8; 0],
}

#[cfg(not(target_os = "android"))]
extern "C" {
    fn vrooom_xcb_get_window_size(
        conn: *mut sys::xcb_connection_t,
        window: sys::xcb_window_t,
        out_w: *mut u32,
        out_h: *mut u32,
    ) -> i32;

    fn vrooom_xcb_swapchain_create(
        conn: *mut sys::xcb_connection_t,
        window: sys::xcb_window_t,
        width: u32,
        height: u32,
        vk_format: u32,
        image_count: u32,
        has_scaling: i32,
    ) -> *mut VrooomXcbSwapchain;

    fn vrooom_xcb_swapchain_destroy(sc: *mut VrooomXcbSwapchain);

    fn vrooom_xcb_swapchain_using_shm(sc: *const VrooomXcbSwapchain) -> i32;

    fn vrooom_xcb_swapchain_get_image(
        sc: *const VrooomXcbSwapchain,
        index: u32,
        out_ptr: *mut *mut c_void,
        out_size: *mut usize,
        out_stride: *mut u32,
    ) -> u32;

    fn vrooom_xcb_swapchain_acquire(
        sc: *mut VrooomXcbSwapchain,
        timeout_ns: u64,
        out_index: *mut u32,
    ) -> i32;

    fn vrooom_xcb_swapchain_present(sc: *mut VrooomXcbSwapchain, index: u32) -> i32;
}

#[cfg(not(target_os = "android"))]
pub unsafe fn xcb_get_window_size(
    conn: *mut sys::xcb_connection_t,
    window: sys::xcb_window_t,
) -> Option<(u32, u32)> {
    let mut w = 0u32;
    let mut h = 0u32;
    if vrooom_xcb_get_window_size(conn, window, &mut w, &mut h) != 0 {
        Some((w.max(1), h.max(1)))
    } else {
        None
    }
}

#[cfg(not(target_os = "android"))]
extern "C" {
    fn vrooom_wl_swapchain_create(
        dpy: *mut sys::wl_display,
        surface: *mut sys::wl_surface,
        width: u32,
        height: u32,
        vk_format: u32,
        image_count: u32,
        use_vsync: i32,
        opaque: i32,
        force_shm: i32,
    ) -> *mut VrooomWlSwapchain;

    fn vrooom_wl_swapchain_destroy(sc: *mut VrooomWlSwapchain);

    fn vrooom_wl_swapchain_using_dmabuf(sc: *const VrooomWlSwapchain) -> i32;

    fn vrooom_wl_swapchain_get_image(
        sc: *const VrooomWlSwapchain,
        index: u32,
        out_ptr: *mut *mut c_void,
        out_size: *mut usize,
        out_stride: *mut u32,
    ) -> u32;

    fn vrooom_wl_swapchain_acquire(
        sc: *mut VrooomWlSwapchain,
        timeout_ns: u64,
        out_index: *mut u32,
    ) -> i32;

    fn vrooom_wl_swapchain_release(sc: *mut VrooomWlSwapchain, index: u32);

    fn vrooom_wl_swapchain_present(sc: *mut VrooomWlSwapchain, index: u32) -> i32;
}

pub struct SwapchainImageMemory {
    pub ptr: *mut u8,
    pub size: usize,
    pub stride: u32,
}

struct HeadlessSwapchain {
    ptrs: [*mut u8; MAX_SWAPCHAIN_IMAGES],
    sizes: [usize; MAX_SWAPCHAIN_IMAGES],
    count: usize,
    next_idx: usize,
}

impl Drop for HeadlessSwapchain {
    fn drop(&mut self) {
        for i in 0..self.count {
            if !self.ptrs[i].is_null() && self.sizes[i] > 0 {
                unsafe {
                    libc::munmap(self.ptrs[i] as *mut c_void, self.sizes[i]);
                }
            }
        }
    }
}

#[cfg(target_os = "android")]
struct AndroidWindowSwapchain {
    window: *mut crate::android::ANativeWindow,
    ptrs: [*mut u8; MAX_SWAPCHAIN_IMAGES],
    sizes: [usize; MAX_SWAPCHAIN_IMAGES],
    bpp: usize,
    stride: u32,
    width: u32,
    height: u32,
    count: usize,
    next_idx: usize,
}

#[cfg(target_os = "android")]
impl Drop for AndroidWindowSwapchain {
    fn drop(&mut self) {
        for i in 0..self.count {
            if !self.ptrs[i].is_null() && self.sizes[i] > 0 {
                unsafe {
                    libc::munmap(self.ptrs[i] as *mut c_void, self.sizes[i]);
                }
            }
        }
        if !self.window.is_null() {
            unsafe { crate::android::ANativeWindow_release(self.window) };
            self.window = core::ptr::null_mut();
        }
    }
}

enum SwapchainBackend {
    #[cfg(not(target_os = "android"))]
    Wayland(*mut VrooomWlSwapchain),
    #[cfg(not(target_os = "android"))]
    Xcb(*mut VrooomXcbSwapchain),
    #[cfg(target_os = "android")]
    Android(AndroidWindowSwapchain),
    Headless(HeadlessSwapchain),
}

impl Drop for SwapchainBackend {
    fn drop(&mut self) {
        match *self {
            #[cfg(not(target_os = "android"))]
            Self::Wayland(ptr) => {
                if !ptr.is_null() {
                    unsafe {
                        vrooom_wl_swapchain_destroy(ptr);
                    }
                }
            }
            #[cfg(not(target_os = "android"))]
            Self::Xcb(ptr) => {
                if !ptr.is_null() {
                    unsafe {
                        vrooom_xcb_swapchain_destroy(ptr);
                    }
                }
            }
            #[cfg(target_os = "android")]
            Self::Android(_) => {}
            Self::Headless(_) => {}
        }
    }
}

#[derive(Copy, Clone)]
pub struct PastTimingRecordExt {
    pub present_id: u64,
    pub target_time: u64,
    pub stage_mask: sys::VkPresentStageFlagsEXT,
    pub time_ns: u64,
    pub time_domain: sys::VkTimeDomainKHR,
    pub time_domain_id: u64,
}

pub struct SwapchainTimingState {
    pub last_present_id: u64,
    pub last_present_time_ns: u64,
    pub timing_queue_size: usize,
    pub past_google: VecDeque<sys::VkPastPresentationTimingGOOGLE>,
    pub past_ext: VecDeque<PastTimingRecordExt>,
    pub timing_props_counter: u64,
    pub time_domains_counter: u64,
    pub hdr_metadata: Option<sys::VkHdrMetadataEXT>,
    pub destroyed: bool,
}

impl Default for SwapchainTimingState {
    fn default() -> Self {
        Self {
            last_present_id: 0,
            last_present_time_ns: 0,
            timing_queue_size: 0,
            past_google: VecDeque::new(),
            past_ext: VecDeque::new(),
            timing_props_counter: 1,
            time_domains_counter: 1,
            hdr_metadata: None,
            destroyed: false,
        }
    }
}

pub struct SwapchainState {
    pub width: u32,
    pub height: u32,
    pub format: sys::VkFormat,
    pub image_count: usize,
    pub image_handles: [GenHandle; MAX_SWAPCHAIN_IMAGES],
    /// Backing `(base_va, byte_size)` spans for each swapchain image, retained directly on
    /// `SwapchainState` so `vkDestroySwapchainKHR` always scrubs them even if a client
    /// prematurely called `vkDestroyImage` on a swapchain image handle.
    pub image_spans: [(u64, u64); MAX_SWAPCHAIN_IMAGES],
    pub using_dmabuf: bool,
    backend: Mutex<SwapchainBackend>,
    pub timing: Mutex<SwapchainTimingState>,
    present_cv: Condvar,
}

impl Drop for SwapchainState {
    fn drop(&mut self) {
        if let Ok(mut t) = self.timing.lock() {
            t.destroyed = true;
            self.present_cv.notify_all();
        }
    }
}

unsafe impl Send for SwapchainState {}
unsafe impl Sync for SwapchainState {}

impl SwapchainState {
    #[cfg(not(target_os = "android"))]
    pub unsafe fn create_wayland(
        dpy: *mut sys::wl_display,
        surface: *mut sys::wl_surface,
        width: u32,
        height: u32,
        format: sys::VkFormat,
        requested_count: u32,
        present_mode: sys::VkPresentModeKHR,
        composite_alpha: sys::VkCompositeAlphaFlagBitsKHR,
    ) -> Option<(Self, Vec<SwapchainImageMemory>)> {
        let count = requested_count.clamp(2, MAX_SWAPCHAIN_IMAGES as u32);
        let use_vsync = i32::from(
            present_mode == sys::VK_PRESENT_MODE_FIFO_KHR
                || present_mode == sys::VK_PRESENT_MODE_FIFO_RELAXED_KHR,
        );
        let opaque = i32::from(composite_alpha == sys::VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR);
        let force_shm = i32::from(
            std::env::var("VROOOM_WSI_SHM")
                .ok()
                .as_deref()
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true")),
        );

        let raw = vrooom_wl_swapchain_create(
            dpy,
            surface,
            width,
            height,
            format as u32,
            count,
            use_vsync,
            opaque,
            force_shm,
        );
        if raw.is_null() {
            return None;
        }
        let using_dmabuf = vrooom_wl_swapchain_using_dmabuf(raw) != 0;

        let mut mems = Vec::with_capacity(count as usize);
        for i in 0..count {
            let mut ptr: *mut c_void = core::ptr::null_mut();
            let mut size: usize = 0;
            let mut stride: u32 = 0;
            if vrooom_wl_swapchain_get_image(raw, i, &mut ptr, &mut size, &mut stride) == 0
                || ptr.is_null()
            {
                vrooom_wl_swapchain_destroy(raw);
                return None;
            }
            mems.push(SwapchainImageMemory {
                ptr: ptr as *mut u8,
                size,
                stride,
            });
        }

        let sc = Self {
            width,
            height,
            format,
            image_count: count as usize,
            image_handles: [GenHandle::NULL; MAX_SWAPCHAIN_IMAGES],
            image_spans: [(0, 0); MAX_SWAPCHAIN_IMAGES],
            using_dmabuf,
            backend: Mutex::new(SwapchainBackend::Wayland(raw)),
            timing: Mutex::new(SwapchainTimingState::default()),
            present_cv: Condvar::new(),
        };
        Some((sc, mems))
    }

    #[cfg(not(target_os = "android"))]
    pub unsafe fn create_xcb(
        conn: *mut sys::xcb_connection_t,
        window: sys::xcb_window_t,
        width: u32,
        height: u32,
        format: sys::VkFormat,
        requested_count: u32,
        has_scaling: bool,
    ) -> Option<(Self, Vec<SwapchainImageMemory>)> {
        let count = requested_count.clamp(2, MAX_SWAPCHAIN_IMAGES as u32);
        let raw = vrooom_xcb_swapchain_create(
            conn,
            window,
            width,
            height,
            format as u32,
            count,
            i32::from(has_scaling),
        );
        if raw.is_null() {
            return None;
        }
        let using_shm = vrooom_xcb_swapchain_using_shm(raw) != 0;

        let mut mems = Vec::with_capacity(count as usize);
        for i in 0..count {
            let mut ptr: *mut c_void = core::ptr::null_mut();
            let mut size: usize = 0;
            let mut stride: u32 = 0;
            if vrooom_xcb_swapchain_get_image(raw, i, &mut ptr, &mut size, &mut stride) == 0
                || ptr.is_null()
            {
                vrooom_xcb_swapchain_destroy(raw);
                return None;
            }
            mems.push(SwapchainImageMemory {
                ptr: ptr as *mut u8,
                size,
                stride,
            });
        }

        let sc = Self {
            width,
            height,
            format,
            image_count: count as usize,
            image_handles: [GenHandle::NULL; MAX_SWAPCHAIN_IMAGES],
            image_spans: [(0, 0); MAX_SWAPCHAIN_IMAGES],
            using_dmabuf: using_shm,
            backend: Mutex::new(SwapchainBackend::Xcb(raw)),
            timing: Mutex::new(SwapchainTimingState::default()),
            present_cv: Condvar::new(),
        };
        Some((sc, mems))
    }

    #[cfg(target_os = "android")]
    pub unsafe fn create_android(
        window: *mut crate::android::ANativeWindow,
        width: u32,
        height: u32,
        format: sys::VkFormat,
        requested_count: u32,
    ) -> Option<(Self, Vec<SwapchainImageMemory>)> {
        if window.is_null() {
            return None;
        }
        let ahb_fmt = crate::android::vk_format_to_ahb_format(format) as i32;
        if crate::android::ANativeWindow_setBuffersGeometry(
            window,
            width as i32,
            height as i32,
            ahb_fmt,
        ) != 0
        {
            return None;
        }
        let count = (requested_count.clamp(2, MAX_SWAPCHAIN_IMAGES as u32)) as usize;
        let bpp = vrooom_vk::formats::format_info(format)
            .map(|fi| fi.block_size.max(1) as u32)
            .unwrap_or(4);
        let stride = (width.checked_mul(bpp)?.checked_add(63)? & !63).max(64);
        let raw_bytes = (stride as usize).checked_mul(height as usize)?;
        let alloc_size = crate::device::try_align_up_page(raw_bytes)?;
        // Acquire window reference only after fallible geometry/size checks succeed, so
        // `AndroidWindowSwapchain`'s `Drop` impl always balances `ANativeWindow_acquire`.
        crate::android::ANativeWindow_acquire(window);
        let mut aw = AndroidWindowSwapchain {
            window,
            ptrs: [core::ptr::null_mut(); MAX_SWAPCHAIN_IMAGES],
            sizes: [0; MAX_SWAPCHAIN_IMAGES],
            bpp: bpp as usize,
            stride,
            width,
            height,
            count: 0,
            next_idx: 0,
        };
        let mut mems = Vec::with_capacity(count);
        for i in 0..count {
            let ptr = libc::mmap(
                core::ptr::null_mut(),
                alloc_size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            );
            if ptr == libc::MAP_FAILED || ptr.is_null() {
                return None;
            }
            aw.ptrs[i] = ptr as *mut u8;
            aw.sizes[i] = alloc_size;
            aw.count = i + 1;
            mems.push(SwapchainImageMemory {
                ptr: ptr as *mut u8,
                size: alloc_size,
                stride,
            });
        }
        let sc = Self {
            width,
            height,
            format,
            image_count: count,
            image_handles: [GenHandle::NULL; MAX_SWAPCHAIN_IMAGES],
            image_spans: [(0, 0); MAX_SWAPCHAIN_IMAGES],
            using_dmabuf: false,
            backend: Mutex::new(SwapchainBackend::Android(aw)),
            timing: Mutex::new(SwapchainTimingState::default()),
            present_cv: Condvar::new(),
        };
        Some((sc, mems))
    }

    pub fn create_headless(
        width: u32,
        height: u32,
        format: sys::VkFormat,
        requested_count: u32,
    ) -> Option<(Self, Vec<SwapchainImageMemory>)> {
        let count = (requested_count.clamp(2, MAX_SWAPCHAIN_IMAGES as u32)) as usize;
        let bpp = vrooom_vk::formats::format_info(format)
            .map(|fi| fi.block_size.max(1) as u32)
            .unwrap_or(4);
        let stride = (width.checked_mul(bpp)?.checked_add(63)? & !63).max(64);
        let raw_bytes = (stride as usize).checked_mul(height as usize)?;
        let alloc_size = crate::device::try_align_up_page(raw_bytes)?;

        let mut hl = HeadlessSwapchain {
            ptrs: [core::ptr::null_mut(); MAX_SWAPCHAIN_IMAGES],
            sizes: [0; MAX_SWAPCHAIN_IMAGES],
            count: 0,
            next_idx: 0,
        };
        let mut mems = Vec::with_capacity(count);
        for i in 0..count {
            let ptr = unsafe {
                libc::mmap(
                    core::ptr::null_mut(),
                    alloc_size,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if ptr == libc::MAP_FAILED || ptr.is_null() {
                return None;
            }
            hl.ptrs[i] = ptr as *mut u8;
            hl.sizes[i] = alloc_size;
            hl.count = i + 1;
            mems.push(SwapchainImageMemory {
                ptr: ptr as *mut u8,
                size: alloc_size,
                stride,
            });
        }

        let sc = Self {
            width,
            height,
            format,
            image_count: count,
            image_handles: [GenHandle::NULL; MAX_SWAPCHAIN_IMAGES],
            image_spans: [(0, 0); MAX_SWAPCHAIN_IMAGES],
            using_dmabuf: false,
            backend: Mutex::new(SwapchainBackend::Headless(hl)),
            timing: Mutex::new(SwapchainTimingState::default()),
            present_cv: Condvar::new(),
        };
        Some((sc, mems))
    }

    pub fn acquire_next_image(&self, timeout_ns: u64) -> Result<u32, sys::VkResult> {
        let mut guard = self.backend.lock().unpoisoned();
        let _ = timeout_ns;
        match &mut *guard {
            #[cfg(not(target_os = "android"))]
            SwapchainBackend::Wayland(raw) => {
                let mut idx = 0u32;
                let rc = unsafe { vrooom_wl_swapchain_acquire(*raw, timeout_ns, &mut idx) };
                match rc {
                    0 => Ok(idx),
                    1 => Err(sys::VK_TIMEOUT),
                    _ => Err(sys::VK_ERROR_OUT_OF_DATE_KHR),
                }
            }
            #[cfg(not(target_os = "android"))]
            SwapchainBackend::Xcb(raw) => {
                let mut idx = 0u32;
                let rc = unsafe { vrooom_xcb_swapchain_acquire(*raw, timeout_ns, &mut idx) };
                match rc {
                    0 => Ok(idx),
                    _ => Err(sys::VK_ERROR_OUT_OF_DATE_KHR),
                }
            }
            #[cfg(target_os = "android")]
            SwapchainBackend::Android(aw) => {
                let idx = aw.next_idx as u32;
                aw.next_idx = (aw.next_idx + 1) % aw.count;
                Ok(idx)
            }
            SwapchainBackend::Headless(hl) => {
                let idx = hl.next_idx as u32;
                hl.next_idx = (hl.next_idx + 1) % hl.count;
                Ok(idx)
            }
        }
    }

    pub fn present(&self, image_index: u32) -> sys::VkResult {
        if (image_index as usize) >= self.image_count {
            return sys::VK_ERROR_OUT_OF_DATE_KHR;
        }
        let mut guard = self.backend.lock().unpoisoned();
        match &mut *guard {
            #[cfg(not(target_os = "android"))]
            SwapchainBackend::Wayland(raw) => {
                let rc = unsafe { vrooom_wl_swapchain_present(*raw, image_index) };
                if rc == 0 {
                    sys::VK_SUCCESS
                } else {
                    sys::VK_ERROR_OUT_OF_DATE_KHR
                }
            }
            #[cfg(not(target_os = "android"))]
            SwapchainBackend::Xcb(raw) => {
                let rc = unsafe { vrooom_xcb_swapchain_present(*raw, image_index) };
                if rc == 0 {
                    sys::VK_SUCCESS
                } else {
                    sys::VK_ERROR_OUT_OF_DATE_KHR
                }
            }
            #[cfg(target_os = "android")]
            SwapchainBackend::Android(aw) => {
                let idx = image_index as usize;
                let src = aw.ptrs[idx];
                if !aw.window.is_null() && !src.is_null() {
                    unsafe {
                        let mut buf: crate::android::ANativeWindowBuffer = core::mem::zeroed();
                        if crate::android::ANativeWindow_lock(
                            aw.window,
                            &mut buf,
                            core::ptr::null_mut(),
                        ) == 0
                        {
                            if !buf.bits.is_null() && buf.width > 0 && buf.height > 0 {
                                let copy_w = (aw.width as usize).min(buf.width as usize);
                                let copy_h = (aw.height as usize).min(buf.height as usize);
                                let bpp = aw.bpp.max(1);
                                let buf_vk_fmt =
                                    crate::android::ahb_format_to_vk_format(buf.format as u32);
                                let buf_bpp = vrooom_vk::formats::format_info(buf_vk_fmt)
                                    .map(|f| f.block_size as usize)
                                    .unwrap_or(0);
                                if buf_bpp == bpp {
                                    let dst_stride =
                                        (buf.stride.max(buf.width) as usize).saturating_mul(buf_bpp);
                                    let src_stride = aw.stride as usize;
                                    let row_bytes =
                                        (copy_w.saturating_mul(bpp)).min(src_stride).min(dst_stride);
                                    let dst_base = buf.bits as *mut u8;
                                    for y in 0..copy_h {
                                        core::ptr::copy_nonoverlapping(
                                            src.add(y * src_stride),
                                            dst_base.add(y * dst_stride),
                                            row_bytes,
                                        );
                                    }
                                }
                            }
                            let _ = crate::android::ANativeWindow_unlockAndPost(aw.window);
                        }
                    }
                }
                sys::VK_SUCCESS
            }
            SwapchainBackend::Headless(_) => sys::VK_SUCCESS,
        }
    }

    pub fn is_ext_timing_queue_full(&self) -> bool {
        let t = self.timing.lock().unpoisoned();
        t.timing_queue_size == 0 || t.past_ext.len() >= t.timing_queue_size
    }

    pub fn record_present(
        &self,
        present_id: Option<u64>,
        google_time: Option<(u32, u64)>,
        ext_timing: Option<(
            sys::VkPresentTimingInfoFlagsEXT,
            u64,
            u64,
            sys::VkPresentStageFlagsEXT,
        )>,
        now_ns: u64,
    ) {
        let mut t = self.timing.lock().unpoisoned();
        if let Some(id) = present_id {
            if id > t.last_present_id {
                t.last_present_id = id;
                self.present_cv.notify_all();
            }
        }
        let mut actual_present = now_ns.max(t.last_present_time_ns);
        if let Some((gid, desired)) = google_time {
            if t.past_google.len() >= 64 {
                t.past_google.pop_front();
            }
            let actual = actual_present.max(desired);
            actual_present = actual;
            t.past_google.push_back(sys::VkPastPresentationTimingGOOGLE {
                presentID: gid,
                desiredPresentTime: desired,
                actualPresentTime: actual,
                earliestPresentTime: actual,
                presentMargin: 1_000_000,
            });
        }
        if let Some((flags, target_time, time_domain_id, stage_mask)) = ext_timing {
            let eff_target = if (flags
                & sys::VK_PRESENT_TIMING_INFO_PRESENT_AT_RELATIVE_TIME_BIT_EXT)
                != 0
            {
                t.last_present_time_ns.saturating_add(target_time)
            } else {
                target_time
            };
            let actual = actual_present.max(eff_target);
            actual_present = actual;
            if t.timing_queue_size > 0 && stage_mask != 0 {
                while t.past_ext.len() >= t.timing_queue_size {
                    t.past_ext.pop_front();
                }
                let domain = match time_domain_id {
                    2 => sys::VK_TIME_DOMAIN_SWAPCHAIN_LOCAL_EXT,
                    3 => sys::VK_TIME_DOMAIN_PRESENT_STAGE_LOCAL_EXT,
                    _ => sys::VK_TIME_DOMAIN_CLOCK_MONOTONIC_EXT,
                };
                t.past_ext.push_back(PastTimingRecordExt {
                    present_id: present_id.unwrap_or(0),
                    target_time,
                    stage_mask,
                    time_ns: actual,
                    time_domain: domain,
                    time_domain_id: if time_domain_id == 0 { 1 } else { time_domain_id },
                });
            }
        }
        t.last_present_time_ns = actual_present;
    }

    pub fn mark_destroyed(&self) {
        let mut g = self.timing.lock().unpoisoned();
        g.destroyed = true;
        self.present_cv.notify_all();
    }

    pub fn wait_for_present(&self, present_id: u64, timeout_ns: u64) -> sys::VkResult {
        if present_id == 0 {
            return sys::VK_SUCCESS;
        }
        let mut g = self.timing.lock().unpoisoned();
        if g.last_present_id >= present_id {
            return sys::VK_SUCCESS;
        }
        if timeout_ns == 0 {
            return sys::VK_TIMEOUT;
        }
        if timeout_ns == u64::MAX {
            while g.last_present_id < present_id && !g.destroyed {
                g = self.present_cv.wait(g).unpoisoned();
            }
            return if g.last_present_id >= present_id {
                sys::VK_SUCCESS
            } else {
                sys::VK_ERROR_OUT_OF_DATE_KHR
            };
        }
        let dur = std::time::Duration::from_nanos(timeout_ns);
        let (guard, _) = self
            .present_cv
            .wait_timeout_while(g, dur, |st| st.last_present_id < present_id && !st.destroyed)
            .unpoisoned();
        if guard.last_present_id >= present_id {
            sys::VK_SUCCESS
        } else if guard.destroyed {
            sys::VK_ERROR_OUT_OF_DATE_KHR
        } else {
            sys::VK_TIMEOUT
        }
    }

    pub fn release_images(&self, indices: &[u32]) {
        #[cfg(not(target_os = "android"))]
        if let Ok(mut guard) = self.backend.lock() {
            if let SwapchainBackend::Wayland(raw) = &mut *guard {
                for &idx in indices {
                    unsafe {
                        vrooom_wl_swapchain_release(*raw, idx);
                    }
                }
            }
        }
        let _ = indices;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{offset_of, size_of};

    #[test]
    fn xlib_surface_abi_layouts_and_null_display() {
        assert_eq!(offset_of!(VkIcdSurfaceXlib, base), 0);
        assert_eq!(offset_of!(VkIcdSurfaceXlib, dpy), 8);
        assert_eq!(offset_of!(VkIcdSurfaceXlib, window), 16);
        assert_eq!(size_of::<VkIcdSurfaceXlib>(), 24);

        assert_eq!(offset_of!(VkXlibSurfaceCreateInfoKHR, s_type), 0);
        assert_eq!(offset_of!(VkXlibSurfaceCreateInfoKHR, p_next), 8);
        assert_eq!(offset_of!(VkXlibSurfaceCreateInfoKHR, flags), 16);
        assert_eq!(offset_of!(VkXlibSurfaceCreateInfoKHR, dpy), 24);
        assert_eq!(offset_of!(VkXlibSurfaceCreateInfoKHR, window), 32);
        assert_eq!(size_of::<VkXlibSurfaceCreateInfoKHR>(), 40);

        #[cfg(not(target_os = "android"))]
        unsafe {
            assert!(xlib_display_to_xcb(core::ptr::null_mut()).is_null());
        }
    }
}
