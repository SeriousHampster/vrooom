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

//! WSI surfaces, swapchains, present timing, deferred host ops, and acceleration structures.

use crate::*;

impl VrooomDriver {
    // ------------------------------------------------------------------------
    // WSI Surface Skeletons (Wayland Priority 1 + Headless Priority 2)
    // ------------------------------------------------------------------------

    pub(crate) unsafe fn create_headless_surface_ext(
        _instance: sys::VkInstance,
        _p_create_info: *const sys::VkHeadlessSurfaceCreateInfoEXT,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_surface: *mut sys::VkSurfaceKHR,
    ) -> sys::VkResult {
        if p_surface.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let surf = Box::new(VrooomSurface {
            headless: sys::VkIcdSurfaceHeadless {
                base: sys::VkIcdSurfaceBase {
                    platform: sys::VK_ICD_WSI_PLATFORM_HEADLESS,
                },
            },
        });
        *p_surface = Box::into_raw(surf) as sys::VkSurfaceKHR;
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn create_wayland_surface_khr(
        _instance: sys::VkInstance,
        p_create_info: *const sys::VkWaylandSurfaceCreateInfoKHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_surface: *mut sys::VkSurfaceKHR,
    ) -> sys::VkResult {
        if p_create_info.is_null() || p_surface.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let info = &*p_create_info;
        let surf = Box::new(VrooomSurface {
            wayland: sys::VkIcdSurfaceWayland {
                base: sys::VkIcdSurfaceBase {
                    platform: sys::VK_ICD_WSI_PLATFORM_WAYLAND,
                },
                display: info.display,
                surface: info.surface,
            },
        });
        *p_surface = Box::into_raw(surf) as sys::VkSurfaceKHR;
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn create_xcb_surface_khr(
        _instance: sys::VkInstance,
        p_create_info: *const sys::VkXcbSurfaceCreateInfoKHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_surface: *mut sys::VkSurfaceKHR,
    ) -> sys::VkResult {
        if p_create_info.is_null() || p_surface.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let info = &*p_create_info;
        let surf = Box::new(VrooomSurface {
            xcb: sys::VkIcdSurfaceXcb {
                base: sys::VkIcdSurfaceBase {
                    platform: sys::VK_ICD_WSI_PLATFORM_XCB,
                },
                connection: info.connection,
                window: info.window,
            },
        });
        *p_surface = Box::into_raw(surf) as sys::VkSurfaceKHR;
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn get_physical_device_xcb_presentation_support_khr(
        _physical_device: sys::VkPhysicalDevice,
        queue_family_index: u32,
        connection: *mut sys::xcb_connection_t,
        _visual_id: sys::xcb_visualid_t,
    ) -> sys::VkBool32 {
        if queue_family_index == 0 && !connection.is_null() {
            sys::VK_TRUE
        } else {
            sys::VK_FALSE
        }
    }

    pub(crate) unsafe fn destroy_surface_khr(
        _instance: sys::VkInstance,
        surface: sys::VkSurfaceKHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if !surface.is_null() {
            let boxed = Box::from_raw(surface as *mut VrooomSurface);
            #[cfg(target_os = "android")]
            if boxed.base.platform == sys::VK_ICD_WSI_PLATFORM_ANDROID
                && !boxed.android.window.is_null()
            {
                android::ANativeWindow_release(boxed.android.window);
            }
            drop(boxed);
        }
    }

    pub(crate) unsafe fn get_physical_device_wayland_presentation_support_khr(
        _physical_device: sys::VkPhysicalDevice,
        queue_family_index: u32,
        display: *mut sys::wl_display,
    ) -> sys::VkBool32 {
        if queue_family_index == 0 && !display.is_null() {
            sys::VK_TRUE
        } else {
            sys::VK_FALSE
        }
    }

    pub(crate) unsafe fn get_physical_device_surface_support_khr(
        _physical_device: sys::VkPhysicalDevice,
        queue_family_index: u32,
        surface: sys::VkSurfaceKHR,
        p_supported: *mut sys::VkBool32,
    ) -> sys::VkResult {
        if p_supported.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        *p_supported = if queue_family_index == 0 && !surface.is_null() {
            sys::VK_TRUE
        } else {
            sys::VK_FALSE
        };
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn get_physical_device_surface_capabilities_khr(
        _physical_device: sys::VkPhysicalDevice,
        surface: sys::VkSurfaceKHR,
        p_surface_capabilities: *mut sys::VkSurfaceCapabilitiesKHR,
    ) -> sys::VkResult {
        if surface.is_null() || p_surface_capabilities.is_null() {
            return sys::VK_ERROR_SURFACE_LOST_KHR;
        }
        let surf = &*(surface as *const VrooomSurface);
        #[cfg(not(target_os = "android"))]
        let cur_extent = if surf.base.platform == sys::VK_ICD_WSI_PLATFORM_XCB {
            if let Some((w, h)) = wsi::xcb_get_window_size(surf.xcb.connection, surf.xcb.window) {
                sys::VkExtent2D {
                    width: w,
                    height: h,
                }
            } else {
                sys::VkExtent2D {
                    width: u32::MAX,
                    height: u32::MAX,
                }
            }
        } else if surf.base.platform == sys::VK_ICD_WSI_PLATFORM_XLIB {
            let conn = wsi::xlib_display_to_xcb(surf.xlib.dpy);
            if let Some((w, h)) = wsi::xcb_get_window_size(conn, surf.xlib.window as sys::xcb_window_t)
            {
                sys::VkExtent2D {
                    width: w,
                    height: h,
                }
            } else {
                sys::VkExtent2D {
                    width: u32::MAX,
                    height: u32::MAX,
                }
            }
        } else {
            // Per VK_KHR_wayland_surface & VK_EXT_headless_surface, 0xFFFFFFFF lets the
            // application pick its window/xdg_toplevel extent when creating the swapchain.
            sys::VkExtent2D {
                width: u32::MAX,
                height: u32::MAX,
            }
        };
        #[cfg(target_os = "android")]
        let cur_extent = if surf.base.platform == sys::VK_ICD_WSI_PLATFORM_ANDROID
            && !surf.android.window.is_null()
        {
            let w = android::ANativeWindow_getWidth(surf.android.window);
            let h = android::ANativeWindow_getHeight(surf.android.window);
            if w > 0 && h > 0 {
                sys::VkExtent2D {
                    width: w as u32,
                    height: h as u32,
                }
            } else {
                sys::VkExtent2D {
                    width: u32::MAX,
                    height: u32::MAX,
                }
            }
        } else {
            sys::VkExtent2D {
                width: u32::MAX,
                height: u32::MAX,
            }
        };
        // Match Mesa's Wayland WSI (`WSI_WL_BUMPED_NUM_IMAGES = 4`) so compositors holding the
        // currently scanned-out buffer don't stall `vkAcquireNextImageKHR` in non-FIFO modes.
        #[cfg(not(target_os = "android"))]
        let min_image_count = if surf.base.platform == sys::VK_ICD_WSI_PLATFORM_WAYLAND {
            4
        } else {
            2
        };
        #[cfg(target_os = "android")]
        let min_image_count = 2;
        *p_surface_capabilities = sys::VkSurfaceCapabilitiesKHR {
            minImageCount: min_image_count,
            maxImageCount: wsi::MAX_SWAPCHAIN_IMAGES as u32,
            currentExtent: cur_extent,
            minImageExtent: sys::VkExtent2D {
                width: 1,
                height: 1,
            },
            maxImageExtent: sys::VkExtent2D {
                width: MAX_FB_DIM,
                height: MAX_FB_DIM,
            },
            maxImageArrayLayers: 1,
            supportedTransforms: sys::VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
            currentTransform: sys::VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
            supportedCompositeAlpha: sys::VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR
                | sys::VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
            supportedUsageFlags: sys::VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                | sys::VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                | sys::VK_IMAGE_USAGE_TRANSFER_DST_BIT
                | sys::VK_IMAGE_USAGE_SAMPLED_BIT,
        };
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn get_physical_device_surface_capabilities2_khr(
        physical_device: sys::VkPhysicalDevice,
        p_surface_info: *const sys::VkPhysicalDeviceSurfaceInfo2KHR,
        p_surface_capabilities: *mut sys::VkSurfaceCapabilities2KHR,
    ) -> sys::VkResult {
        if p_surface_info.is_null() || p_surface_capabilities.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let res = Self::get_physical_device_surface_capabilities_khr(
            physical_device,
            (*p_surface_info).surface,
            &mut (*p_surface_capabilities).surfaceCapabilities,
        );
        if res != sys::VK_SUCCESS {
            return res;
        }
        let caps = (*p_surface_capabilities).surfaceCapabilities;
        let mut queried_mode: Option<sys::VkPresentModeKHR> = None;
        walk_pnext((*p_surface_info).pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_SURFACE_PRESENT_MODE_KHR {
                let spm = &*(node as *const sys::VkSurfacePresentModeKHR);
                queried_mode = Some(spm.presentMode);
            }
        });
        const ALL_COMPAT_MODES: [sys::VkPresentModeKHR; 4] = [
            sys::VK_PRESENT_MODE_FIFO_KHR,
            sys::VK_PRESENT_MODE_IMMEDIATE_KHR,
            sys::VK_PRESENT_MODE_MAILBOX_KHR,
            sys::VK_PRESENT_MODE_FIFO_LATEST_READY_EXT,
        ];
        // Place the queried present mode first so truncated queries always include it.
        let mut compat_modes = [sys::VK_PRESENT_MODE_FIFO_KHR; 4];
        let mut compat_len = 0usize;
        if let Some(qm) = queried_mode {
            if ALL_COMPAT_MODES.contains(&qm) {
                compat_modes[compat_len] = qm;
                compat_len += 1;
            }
        }
        for &m in &ALL_COMPAT_MODES {
            if !compat_modes[..compat_len].contains(&m) {
                compat_modes[compat_len] = m;
                compat_len += 1;
            }
        }
        walk_pnext_mut((*p_surface_capabilities).pNext, |node| match (*node).sType {
            sys::VK_STRUCTURE_TYPE_SURFACE_PRESENT_SCALING_CAPABILITIES_KHR => {
                let sc = &mut *(node as *mut sys::VkSurfacePresentScalingCapabilitiesKHR);
                sc.supportedPresentScaling = sys::VK_PRESENT_SCALING_ONE_TO_ONE_BIT_KHR;
                sc.supportedPresentGravityX = sys::VK_PRESENT_GRAVITY_MIN_BIT_KHR;
                sc.supportedPresentGravityY = sys::VK_PRESENT_GRAVITY_MIN_BIT_KHR;
                sc.minScaledImageExtent = caps.minImageExtent;
                sc.maxScaledImageExtent = caps.maxImageExtent;
            }
            sys::VK_STRUCTURE_TYPE_SURFACE_PRESENT_MODE_COMPATIBILITY_KHR => {
                let pmc = &mut *(node as *mut sys::VkSurfacePresentModeCompatibilityKHR);
                if pmc.pPresentModes.is_null() {
                    pmc.presentModeCount = compat_len as u32;
                } else {
                    let n = (pmc.presentModeCount as usize).min(compat_len);
                    for k in 0..n {
                        *pmc.pPresentModes.add(k) = compat_modes[k];
                    }
                    pmc.presentModeCount = n as u32;
                }
            }
            sys::VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_PRESENT_ID_2_KHR => {
                let p = &mut *(node as *mut sys::VkSurfaceCapabilitiesPresentId2KHR);
                p.presentId2Supported = sys::VK_TRUE;
            }
            sys::VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_PRESENT_WAIT_2_KHR => {
                let p = &mut *(node as *mut sys::VkSurfaceCapabilitiesPresentWait2KHR);
                p.presentWait2Supported = sys::VK_TRUE;
            }
            sys::VK_STRUCTURE_TYPE_PRESENT_TIMING_SURFACE_CAPABILITIES_EXT => {
                let pt = &mut *(node as *mut sys::VkPresentTimingSurfaceCapabilitiesEXT);
                pt.presentTimingSupported = sys::VK_TRUE;
                pt.presentAtAbsoluteTimeSupported = sys::VK_TRUE;
                pt.presentAtRelativeTimeSupported = sys::VK_TRUE;
                pt.presentStageQueries = sys::VK_PRESENT_STAGE_QUEUE_OPERATIONS_END_BIT_EXT
                    | sys::VK_PRESENT_STAGE_REQUEST_DEQUEUED_BIT_EXT
                    | sys::VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT
                    | sys::VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_VISIBLE_BIT_EXT;
            }
            sys::VK_STRUCTURE_TYPE_IMAGE_USAGE_FLAGS_2_CREATE_INFO_KHR => {
                let u2 = &mut *(node as *mut sys::VkImageUsageFlags2CreateInfoKHR);
                u2.usage = caps.supportedUsageFlags as u64;
            }
            _ => {}
        });
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn get_physical_device_surface_formats_khr(
        _physical_device: sys::VkPhysicalDevice,
        _surface: sys::VkSurfaceKHR,
        p_surface_format_count: *mut u32,
        p_surface_formats: *mut sys::VkSurfaceFormatKHR,
    ) -> sys::VkResult {
        if p_surface_format_count.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        const FORMATS: [sys::VkSurfaceFormatKHR; 10] = [
            sys::VkSurfaceFormatKHR {
                format: sys::VK_FORMAT_B8G8R8A8_UNORM,
                colorSpace: sys::VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
            },
            sys::VkSurfaceFormatKHR {
                format: sys::VK_FORMAT_B8G8R8A8_SRGB,
                colorSpace: sys::VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
            },
            sys::VkSurfaceFormatKHR {
                format: sys::VK_FORMAT_R8G8B8A8_UNORM,
                colorSpace: sys::VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
            },
            sys::VkSurfaceFormatKHR {
                format: sys::VK_FORMAT_R8G8B8A8_SRGB,
                colorSpace: sys::VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
            },
            sys::VkSurfaceFormatKHR {
                format: sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32,
                colorSpace: sys::VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
            },
            sys::VkSurfaceFormatKHR {
                format: sys::VK_FORMAT_R16G16B16A16_SFLOAT,
                colorSpace: sys::VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT,
            },
            sys::VkSurfaceFormatKHR {
                format: sys::VK_FORMAT_R8G8B8A8_UNORM,
                colorSpace: sys::VK_COLOR_SPACE_DISPLAY_P3_NONLINEAR_EXT,
            },
            sys::VkSurfaceFormatKHR {
                format: sys::VK_FORMAT_R8G8B8A8_UNORM,
                colorSpace: sys::VK_COLOR_SPACE_BT709_NONLINEAR_EXT,
            },
            sys::VkSurfaceFormatKHR {
                format: sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32,
                colorSpace: sys::VK_COLOR_SPACE_HDR10_ST2084_EXT,
            },
            sys::VkSurfaceFormatKHR {
                format: sys::VK_FORMAT_R8G8B8A8_UNORM,
                colorSpace: sys::VK_COLOR_SPACE_PASS_THROUGH_EXT,
            },
        ];
        let total = FORMATS.len() as u32;
        if p_surface_formats.is_null() {
            *p_surface_format_count = total;
            return sys::VK_SUCCESS;
        }
        let cap = *p_surface_format_count;
        let n = cap.min(total);
        for i in 0..n as usize {
            *p_surface_formats.add(i) = FORMATS[i];
        }
        *p_surface_format_count = n;
        if n < total {
            sys::VK_INCOMPLETE
        } else {
            sys::VK_SUCCESS
        }
    }

    pub(crate) unsafe fn get_physical_device_surface_formats2_khr(
        _physical_device: sys::VkPhysicalDevice,
        p_surface_info: *const sys::VkPhysicalDeviceSurfaceInfo2KHR,
        p_surface_format_count: *mut u32,
        p_surface_formats: *mut sys::VkSurfaceFormat2KHR,
    ) -> sys::VkResult {
        if p_surface_info.is_null() || p_surface_format_count.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let mut raw = [sys::VkSurfaceFormatKHR::default(); 16];
        let mut count = if p_surface_formats.is_null() {
            0
        } else {
            (*p_surface_format_count).min(16)
        };
        let res = Self::get_physical_device_surface_formats_khr(
            _physical_device,
            (*p_surface_info).surface,
            &mut count,
            if p_surface_formats.is_null() {
                core::ptr::null_mut()
            } else {
                raw.as_mut_ptr()
            },
        );
        if !p_surface_formats.is_null() {
            for i in 0..count as usize {
                (*p_surface_formats.add(i)).surfaceFormat = raw[i];
            }
        }
        *p_surface_format_count = count;
        res
    }

    pub(crate) unsafe fn get_physical_device_surface_present_modes_khr(
        _physical_device: sys::VkPhysicalDevice,
        surface: sys::VkSurfaceKHR,
        p_present_mode_count: *mut u32,
        p_present_modes: *mut sys::VkPresentModeKHR,
    ) -> sys::VkResult {
        if p_present_mode_count.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        const ALL_MODES: [sys::VkPresentModeKHR; 4] = [
            sys::VK_PRESENT_MODE_FIFO_KHR,
            sys::VK_PRESENT_MODE_IMMEDIATE_KHR,
            sys::VK_PRESENT_MODE_MAILBOX_KHR,
            sys::VK_PRESENT_MODE_FIFO_LATEST_READY_EXT,
        ];
        const SURFACELESS_MODES: [sys::VkPresentModeKHR; 1] = [sys::VK_PRESENT_MODE_FIFO_KHR];
        let modes: &[sys::VkPresentModeKHR] = if surface.is_null() {
            &SURFACELESS_MODES
        } else {
            &ALL_MODES
        };
        let total = modes.len() as u32;
        if p_present_modes.is_null() {
            *p_present_mode_count = total;
            return sys::VK_SUCCESS;
        }
        let cap = *p_present_mode_count;
        let n = cap.min(total);
        for i in 0..n as usize {
            *p_present_modes.add(i) = modes[i];
        }
        *p_present_mode_count = n;
        if n < total {
            sys::VK_INCOMPLETE
        } else {
            sys::VK_SUCCESS
        }
    }

    pub(crate) unsafe fn get_device_group_present_capabilities_khr(
        _device: sys::VkDevice,
        p_device_group_present_capabilities: *mut sys::VkDeviceGroupPresentCapabilitiesKHR,
    ) -> sys::VkResult {
        if p_device_group_present_capabilities.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let out = &mut *p_device_group_present_capabilities;
        out.presentMask = [0; 32];
        out.presentMask[0] = 1;
        out.modes = sys::VK_DEVICE_GROUP_PRESENT_MODE_LOCAL_BIT_KHR;
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn get_device_group_surface_present_modes_khr(
        _device: sys::VkDevice,
        _surface: sys::VkSurfaceKHR,
        p_modes: *mut sys::VkDeviceGroupPresentModeFlagsKHR,
    ) -> sys::VkResult {
        if p_modes.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        *p_modes = sys::VK_DEVICE_GROUP_PRESENT_MODE_LOCAL_BIT_KHR;
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn get_physical_device_present_rectangles_khr(
        _physical_device: sys::VkPhysicalDevice,
        _surface: sys::VkSurfaceKHR,
        p_rect_count: *mut u32,
        p_rects: *mut sys::VkRect2D,
    ) -> sys::VkResult {
        if p_rect_count.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        if p_rects.is_null() {
            *p_rect_count = 1;
            return sys::VK_SUCCESS;
        }
        if *p_rect_count == 0 {
            return sys::VK_INCOMPLETE;
        }
        *p_rects = sys::VkRect2D {
            offset: sys::VkOffset2D { x: 0, y: 0 },
            extent: sys::VkExtent2D {
                width: 1,
                height: 1,
            },
        };
        *p_rect_count = 1;
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn create_swapchain_khr(
        device: sys::VkDevice,
        p_create_info: *const sys::VkSwapchainCreateInfoKHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_swapchain: *mut sys::VkSwapchainKHR,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_swapchain.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let ci = &*p_create_info;
        if ci.surface.is_null() || ci.imageExtent.width == 0 || ci.imageExtent.height == 0 {
            return sys::VK_ERROR_SURFACE_LOST_KHR;
        }
        let comp_res = check_image_compression_control(ci.pNext);
        if comp_res != sys::VK_SUCCESS {
            return comp_res;
        }
        let mut has_scaling = false;
        walk_pnext(ci.pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_SCALING_CREATE_INFO_KHR {
                let sc = &*(node as *const sys::VkSwapchainPresentScalingCreateInfoKHR);
                if sc.scalingBehavior != 0 {
                    has_scaling = true;
                }
            }
        });
        let _ = has_scaling;
        let surf = &*(ci.surface as *const VrooomSurface);
        let valid_swapchain_fmt = matches!(
            ci.imageFormat,
            sys::VK_FORMAT_B8G8R8A8_UNORM
                | sys::VK_FORMAT_B8G8R8A8_SRGB
                | sys::VK_FORMAT_R8G8B8A8_UNORM
                | sys::VK_FORMAT_R8G8B8A8_SRGB
                | sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32
                | sys::VK_FORMAT_R16G16B16A16_SFLOAT
        ) || (surf.base.platform == sys::VK_ICD_WSI_PLATFORM_HEADLESS
            && format_info(ci.imageFormat).is_some());
        if !valid_swapchain_fmt {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let created = match surf.base.platform {
            #[cfg(not(target_os = "android"))]
            sys::VK_ICD_WSI_PLATFORM_WAYLAND => SwapchainState::create_wayland(
                surf.wayland.display,
                surf.wayland.surface,
                ci.imageExtent.width,
                ci.imageExtent.height,
                ci.imageFormat,
                ci.minImageCount,
                ci.presentMode,
                ci.compositeAlpha,
            ),
            #[cfg(not(target_os = "android"))]
            sys::VK_ICD_WSI_PLATFORM_XCB => SwapchainState::create_xcb(
                surf.xcb.connection,
                surf.xcb.window,
                ci.imageExtent.width,
                ci.imageExtent.height,
                ci.imageFormat,
                ci.minImageCount,
                has_scaling,
            ),
            #[cfg(not(target_os = "android"))]
            sys::VK_ICD_WSI_PLATFORM_XLIB => {
                let conn = wsi::xlib_display_to_xcb(surf.xlib.dpy);
                SwapchainState::create_xcb(
                    conn,
                    surf.xlib.window as sys::xcb_window_t,
                    ci.imageExtent.width,
                    ci.imageExtent.height,
                    ci.imageFormat,
                    ci.minImageCount,
                    has_scaling,
                )
            }
            #[cfg(target_os = "android")]
            sys::VK_ICD_WSI_PLATFORM_ANDROID => SwapchainState::create_android(
                surf.android.window,
                ci.imageExtent.width,
                ci.imageExtent.height,
                ci.imageFormat,
                ci.minImageCount,
            ),
            sys::VK_ICD_WSI_PLATFORM_HEADLESS => SwapchainState::create_headless(
                ci.imageExtent.width,
                ci.imageExtent.height,
                ci.imageFormat,
                ci.minImageCount,
            ),
            _ => None,
        };
        let Some((mut sc, mems)) = created else {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        };
        if std::env::var_os("VROOOM_DEBUG_WSI").is_some() {
            eprintln!(
                "[vrooom-wsi] Created {}x{} swapchain ({} images, format={}, backend={})",
                sc.width,
                sc.height,
                sc.image_count,
                sc.format,
                match surf.base.platform {
                    sys::VK_ICD_WSI_PLATFORM_WAYLAND => {
                        if sc.using_dmabuf {
                            "udmabuf/zwp_linux_dmabuf_v1"
                        } else {
                            "wl_shm"
                        }
                    }
                    sys::VK_ICD_WSI_PLATFORM_XCB | sys::VK_ICD_WSI_PLATFORM_XLIB => {
                        if sc.using_dmabuf {
                            "xcb_shm"
                        } else {
                            "xcb_put_image"
                        }
                    }
                    _ => "headless",
                }
            );
        }

        // Register swapchain images directly in DevicePools.images backed by the zero-copy
        // udmabuf / wl_shm / headless mapped pointers!
        {
            let mut imgs = dev.pools.images.lock().unpoisoned();
            for (i, m) in mems.iter().enumerate() {
                let img_state = ImageState::new_swapchain(
                    sc.width,
                    sc.height,
                    sc.format,
                    m.stride,
                    m.ptr,
                    m.size as u64,
                    ci.imageUsage,
                );
                let Some((slot, gen)) = imgs.insert(img_state) else {
                    for prev in 0..i {
                        let h = sc.image_handles[prev];
                        imgs.remove(h.slot(), h.generation());
                    }
                    return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
                };
                sc.image_handles[i] = GenHandle::pack(HandleKind::Image, slot, gen);
                sc.image_spans[i] = (m.ptr as u64, m.size as u64);
            }
        }

        let img_handles = sc.image_handles;
        let img_cnt = sc.image_count;
        let mut scs = dev.pools.swapchains.lock().unpoisoned();
        let (slot, gen) = match scs.try_insert(Arc::new(sc)) {
            Ok(sg) => sg,
            Err(sc_arc) => {
                drop(scs);
                {
                    let mut imgs = dev.pools.images.lock().unpoisoned();
                    for &h in &img_handles[..img_cnt] {
                        imgs.remove(h.slot(), h.generation());
                    }
                }
                #[cfg(feature = "hardened")]
                {
                    for &(ptr, size) in &sc_arc.image_spans[..img_cnt] {
                        if ptr != 0 && size > 0 {
                            vrooom_jit::unregister_device_memory_range(ptr, size);
                            crate::entry::resources::scrub_freed_memory_range(dev, ptr, size, None);
                        }
                    }
                    dev.cp_shared.wait_cp_idle();
                    dev.pools.drain_hardened_host_readers();
                }
                #[cfg(not(feature = "hardened"))]
                for &(ptr, size) in &sc_arc.image_spans[..img_cnt] {
                    if ptr != 0 && size > 0 {
                        vrooom_jit::unregister_device_memory_range(ptr, size);
                    }
                }
                drop(sc_arc);
                return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
            }
        };
        *p_swapchain = GenHandle::pack(HandleKind::SwapchainKHR, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn get_swapchain_status_khr(
        _device: sys::VkDevice,
        swapchain: sys::VkSwapchainKHR,
    ) -> sys::VkResult {
        if swapchain.is_null() {
            sys::VK_ERROR_OUT_OF_DATE_KHR
        } else {
            sys::VK_SUCCESS
        }
    }

    pub(crate) unsafe fn destroy_swapchain_khr(
        device: sys::VkDevice,
        swapchain: sys::VkSwapchainKHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || swapchain.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(swapchain);
        dev.pools
            .remove_object_name(sys::VK_OBJECT_TYPE_SWAPCHAIN_KHR, h.0);
        if !h.matches_kind(HandleKind::SwapchainKHR) {
            return;
        }
        // Unpublish swapchain and its image handles FIRST, scrub any cached views/descriptors
        // pointing at their mapped backing memory, drain CP + host readers, invalidate caches,
        // and only THEN drop `SwapchainState` (which unmaps SHM/DMA-BUF backing storage).
        let removed = dev
            .pools
            .swapchains
            .lock()
            .unpoisoned()
            .remove(h.slot(), h.generation());
        if let Some(sc) = removed {
            sc.mark_destroyed();
            {
                let mut imgs = dev.pools.images.lock().unpoisoned();
                for i in 0..sc.image_count {
                    let ih = sc.image_handles[i];
                    dev.pools
                        .remove_object_name(sys::VK_OBJECT_TYPE_IMAGE, ih.0);
                    imgs.remove(ih.slot(), ih.generation());
                }
            }
            for &(ptr, size) in &sc.image_spans[..sc.image_count] {
                if ptr != 0 && size > 0 {
                    vrooom_jit::unregister_device_memory_range(ptr, size);
                    #[cfg(feature = "hardened")]
                    crate::entry::resources::scrub_freed_memory_range(dev, ptr, size, None);
                }
            }
            dev.pools.buffer_epoch.fetch_add(1, Ordering::Release);
            dev.pools.descriptor_epoch.fetch_add(1, Ordering::Release);
            dev.cp_shared.mem_free_epoch.fetch_add(1, Ordering::Release);
            dev.cp_shared.wait_cp_idle();
            #[cfg(feature = "hardened")]
            dev.pools.drain_hardened_host_readers();
            vrooom_jit::SharedCachePool::invalidate_textures_if_init();
            dev.cp_shared.graphics_arena.bump_track_epoch();
            drop(sc);
        }
    }

    pub(crate) unsafe fn get_swapchain_images_khr(
        device: sys::VkDevice,
        swapchain: sys::VkSwapchainKHR,
        p_swapchain_image_count: *mut u32,
        p_swapchain_images: *mut sys::VkImage,
    ) -> sys::VkResult {
        if device.is_null() || swapchain.is_null() || p_swapchain_image_count.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(swapchain);
        let scs = dev.pools.swapchains.lock().unpoisoned();
        let Some(sc) = scs.get(h.slot(), h.generation()) else {
            return sys::VK_ERROR_OUT_OF_DATE_KHR;
        };
        let total = sc.image_count as u32;
        if p_swapchain_images.is_null() {
            *p_swapchain_image_count = total;
            return sys::VK_SUCCESS;
        }
        let cap = *p_swapchain_image_count;
        let n = cap.min(total);
        for i in 0..n as usize {
            *p_swapchain_images.add(i) = sc.image_handles[i].into_raw_handle();
        }
        *p_swapchain_image_count = n;
        if n < total {
            sys::VK_INCOMPLETE
        } else {
            sys::VK_SUCCESS
        }
    }

    pub(crate) unsafe fn acquire_next_image_khr(
        device: sys::VkDevice,
        swapchain: sys::VkSwapchainKHR,
        timeout: u64,
        semaphore: sys::VkSemaphore,
        fence: sys::VkFence,
        p_image_index: *mut u32,
    ) -> sys::VkResult {
        if device.is_null() || swapchain.is_null() || p_image_index.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let sc_arc = {
            let h = GenHandle::from_raw_handle(swapchain);
            let scs = dev.pools.swapchains.lock().unpoisoned();
            scs.get(h.slot(), h.generation()).cloned()
        };
        let Some(sc) = sc_arc else {
            return sys::VK_ERROR_OUT_OF_DATE_KHR;
        };

        let idx = match sc.acquire_next_image(timeout) {
            Ok(i) => i,
            Err(res) => return res,
        };
        vrooom_jit::SharedCachePool::invalidate_textures_if_init();
        *p_image_index = idx;

        if !semaphore.is_null() {
            let sh = GenHandle::from_raw_handle(semaphore);
            let sems = dev.pools.semaphores.lock().unpoisoned();
            if let Some(sem) = sems.get(sh.slot(), sh.generation()) {
                sem.signal();
            }
        }
        if !fence.is_null() {
            let fh = GenHandle::from_raw_handle(fence);
            let fences = dev.pools.fences.lock().unpoisoned();
            if let Some(f) = fences.get(fh.slot(), fh.generation()) {
                f.signal();
            }
        }
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn acquire_next_image2_khr(
        device: sys::VkDevice,
        p_acquire_info: *const sys::VkAcquireNextImageInfoKHR,
        p_image_index: *mut u32,
    ) -> sys::VkResult {
        if p_acquire_info.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let ai = &*p_acquire_info;
        Self::acquire_next_image_khr(
            device,
            ai.swapchain,
            ai.timeout,
            ai.semaphore,
            ai.fence,
            p_image_index,
        )
    }

    pub(crate) unsafe fn queue_present_khr(
        queue: sys::VkQueue,
        p_present_info: *const sys::VkPresentInfoKHR,
    ) -> sys::VkResult {
        if queue.is_null() || p_present_info.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let q = &*(queue as *const VrooomQueue);
        let dev = &*q.device;
        let pi = &*p_present_info;
        perfetto::refresh_atrace();
        perfetto::maybe_flush_tls();
        let _trace_pres = perfetto::scope_frame(
            perfetto::Category::Api,
            perfetto::EventName::QueuePresent,
        );
        let pres_t0 = if stats::enabled() || stats::profile_enabled() {
            stats::prof_touch_origin(dev.cp_shared.scheduler.config.worker_threads);
            Some(std::time::Instant::now())
        } else {
            None
        };
        stats::STATS.presents.fetch_add(1, Ordering::Relaxed);

        // Wait on all wait semaphores first (released by CP after wait_all_work_idle()).
        {
        let _trace_sem = perfetto::scope_frame(
            perfetto::Category::Api,
            perfetto::EventName::PresentSemWait,
        );
        if pi.waitSemaphoreCount > 0 && !pi.pWaitSemaphores.is_null() {
            let n = pi.waitSemaphoreCount as usize;
            let mut stack_waits: [Option<Arc<SemaphoreState>>; 8] = Default::default();
            let mut extra_waits: Vec<Arc<SemaphoreState>> = Vec::new();
            let mut stack_len = 0usize;
            {
                let sems = dev.pools.semaphores.lock().unpoisoned();
                for i in 0..n {
                    let h = GenHandle::from_raw_handle(*pi.pWaitSemaphores.add(i));
                    if let Some(sem) = sems.get(h.slot(), h.generation()) {
                        if stack_len < 8 {
                            stack_waits[stack_len] = Some(Arc::clone(sem));
                            stack_len += 1;
                        } else {
                            extra_waits.push(Arc::clone(sem));
                        }
                    }
                }
            }
            for slot in &mut stack_waits[..stack_len] {
                if let Some(sem) = slot.take() {
                    sem.wait_and_consume(&dev.cp_shared.shutdown);
                }
            }
            for sem in extra_waits {
                sem.wait_and_consume(&dev.cp_shared.shutdown);
            }
        } else {
            let _ = Self::queue_wait_idle(queue);
        }
        }
        let _trace_wsi = perfetto::scope_frame(
            perfetto::Category::Api,
            perfetto::EventName::PresentWsi,
        );
        let wsi_t0 = if let Some(t0) = pres_t0 {
            if stats::profile_enabled() {
                stats::PROF
                    .present_sem_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                stats::PROF.presents.fetch_add(1, Ordering::Relaxed);
            }
            Some(std::time::Instant::now())
        } else {
            None
        };

        let mut present_fences: *const sys::VkFence = core::ptr::null();
        let mut present_fence_cnt = 0usize;
        let mut present_ids: *const u64 = core::ptr::null();
        let mut present_id_cnt = 0usize;
        let mut google_times: *const sys::VkPresentTimeGOOGLE = core::ptr::null();
        let mut google_time_cnt = 0usize;
        let mut ext_timings: *const sys::VkPresentTimingInfoEXT = core::ptr::null();
        let mut ext_timing_cnt = 0usize;
        walk_pnext(pi.pNext, |node| match (*node).sType {
            sys::VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_KHR => {
                let pf = &*(node as *const sys::VkSwapchainPresentFenceInfoKHR);
                present_fences = pf.pFences;
                present_fence_cnt = pf.swapchainCount as usize;
            }
            sys::VK_STRUCTURE_TYPE_PRESENT_ID_KHR => {
                let pid = &*(node as *const sys::VkPresentIdKHR);
                present_ids = pid.pPresentIds;
                present_id_cnt = pid.swapchainCount as usize;
            }
            sys::VK_STRUCTURE_TYPE_PRESENT_ID_2_KHR => {
                let pid = &*(node as *const sys::VkPresentId2KHR);
                present_ids = pid.pPresentIds;
                present_id_cnt = pid.swapchainCount as usize;
            }
            sys::VK_STRUCTURE_TYPE_PRESENT_TIMES_INFO_GOOGLE => {
                let gt = &*(node as *const sys::VkPresentTimesInfoGOOGLE);
                google_times = gt.pTimes;
                google_time_cnt = gt.swapchainCount as usize;
            }
            sys::VK_STRUCTURE_TYPE_PRESENT_TIMINGS_INFO_EXT => {
                let et = &*(node as *const sys::VkPresentTimingsInfoEXT);
                ext_timings = et.pTimingInfos;
                ext_timing_cnt = et.swapchainCount as usize;
            }
            _ => {}
        });

        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts);
        let now_ns = (ts.tv_sec as u64)
            .saturating_mul(1_000_000_000)
            .saturating_add(ts.tv_nsec as u64);

        let mut overall = sys::VK_SUCCESS;
        if !pi.pSwapchains.is_null() && !pi.pImageIndices.is_null() {
            for i in 0..pi.swapchainCount as usize {
                let sc_h = GenHandle::from_raw_handle(*pi.pSwapchains.add(i));
                let img_idx = *pi.pImageIndices.add(i);
                let sc_arc = {
                    let scs = dev.pools.swapchains.lock().unpoisoned();
                    scs.get(sc_h.slot(), sc_h.generation()).cloned()
                };
                let res = match sc_arc {
                    Some(sc) => {
                        let et = if !ext_timings.is_null() && i < ext_timing_cnt {
                            let e = &*ext_timings.add(i);
                            Some((e.flags, e.targetTime, e.timeDomainId, e.presentStageQueries))
                        } else {
                            None
                        };
                        if et.is_some_and(|(_, _, _, sm)| sm != 0) && sc.is_ext_timing_queue_full() {
                            sys::VK_ERROR_PRESENT_TIMING_QUEUE_FULL_EXT
                        } else {
                            let r = sc.present(img_idx);
                            if r == sys::VK_SUCCESS {
                                let pid = if !present_ids.is_null() && i < present_id_cnt {
                                    let v = *present_ids.add(i);
                                    (v != 0).then_some(v)
                                } else {
                                    None
                                };
                                let gt = if !google_times.is_null() && i < google_time_cnt {
                                    let g = &*google_times.add(i);
                                    Some((g.presentID, g.desiredPresentTime))
                                } else {
                                    None
                                };
                                sc.record_present(pid, gt, et, now_ns);
                            }
                            r
                        }
                    }
                    None => sys::VK_ERROR_OUT_OF_DATE_KHR,
                };
                if !present_fences.is_null() && i < present_fence_cnt {
                    let fh_raw = *present_fences.add(i);
                    if !fh_raw.is_null() {
                        let fh = GenHandle::from_raw_handle(fh_raw);
                        let fences = dev.pools.fences.lock().unpoisoned();
                        if let Some(f) = fences.get(fh.slot(), fh.generation()) {
                            f.signal();
                        }
                    }
                }
                if !pi.pResults.is_null() {
                    *pi.pResults.add(i) = res;
                }
                if res != sys::VK_SUCCESS && overall == sys::VK_SUCCESS {
                    overall = res;
                }
            }
        }
        if let Some(wt0) = wsi_t0 {
            if stats::profile_enabled() {
                stats::PROF
                    .present_wsi_ns
                    .fetch_add(wt0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }
        if let Some(t0) = pres_t0 {
            stats::STATS
                .present_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        stats::maybe_dump(&dev.pools);
        drop(_trace_wsi);
        drop(_trace_pres);
        perfetto::flush_current_thread();
        overall
    }

    pub(crate) unsafe fn release_swapchain_images_khr(
        device: sys::VkDevice,
        p_release_info: *const sys::VkReleaseSwapchainImagesInfoKHR,
    ) -> sys::VkResult {
        if device.is_null() || p_release_info.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let ri = &*p_release_info;
        let h = GenHandle::from_raw_handle(ri.swapchain);
        let sc_opt = dev
            .pools
            .swapchains
            .lock()
            .unpoisoned()
            .get(h.slot(), h.generation())
            .cloned();
        let Some(sc) = sc_opt else {
            return sys::VK_ERROR_OUT_OF_DATE_KHR;
        };
        if !ri.pImageIndices.is_null() && ri.imageIndexCount > 0 {
            let indices =
                core::slice::from_raw_parts(ri.pImageIndices, ri.imageIndexCount as usize);
            sc.release_images(indices);
        }
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn set_hdr_metadata_ext(
        device: sys::VkDevice,
        swapchain_count: u32,
        p_swapchains: *const sys::VkSwapchainKHR,
        p_metadata: *const sys::VkHdrMetadataEXT,
    ) {
        if device.is_null() || p_swapchains.is_null() || p_metadata.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let scs = dev.pools.swapchains.lock().unpoisoned();
        for i in 0..swapchain_count as usize {
            let h = GenHandle::from_raw_handle(*p_swapchains.add(i));
            if let Some(sc) = scs.get(h.slot(), h.generation()) {
                sc.timing.lock().unpoisoned().hdr_metadata = Some(*p_metadata.add(i));
            }
        }
    }

    pub(crate) unsafe fn wait_for_present_khr(
        device: sys::VkDevice,
        swapchain: sys::VkSwapchainKHR,
        present_id: u64,
        timeout: u64,
    ) -> sys::VkResult {
        if device.is_null() || swapchain.is_null() {
            return sys::VK_ERROR_OUT_OF_DATE_KHR;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(swapchain);
        let sc_opt = dev
            .pools
            .swapchains
            .lock()
            .unpoisoned()
            .get(h.slot(), h.generation())
            .cloned();
        match sc_opt {
            Some(sc) => sc.wait_for_present(present_id, timeout),
            None => sys::VK_ERROR_OUT_OF_DATE_KHR,
        }
    }

    pub(crate) unsafe fn wait_for_present2_khr(
        device: sys::VkDevice,
        swapchain: sys::VkSwapchainKHR,
        p_present_wait2_info: *const sys::VkPresentWait2InfoKHR,
    ) -> sys::VkResult {
        if p_present_wait2_info.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let info = &*p_present_wait2_info;
        Self::wait_for_present_khr(device, swapchain, info.presentId, info.timeout)
    }

    pub(crate) unsafe fn get_refresh_cycle_duration_google(
        device: sys::VkDevice,
        swapchain: sys::VkSwapchainKHR,
        p_display_timing_properties: *mut sys::VkRefreshCycleDurationGOOGLE,
    ) -> sys::VkResult {
        if device.is_null() || swapchain.is_null() || p_display_timing_properties.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        (*p_display_timing_properties).refreshDuration = 16_666_667; // 60 Hz
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn get_past_presentation_timing_google(
        device: sys::VkDevice,
        swapchain: sys::VkSwapchainKHR,
        p_presentation_timing_count: *mut u32,
        p_presentation_timings: *mut sys::VkPastPresentationTimingGOOGLE,
    ) -> sys::VkResult {
        if device.is_null() || swapchain.is_null() || p_presentation_timing_count.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(swapchain);
        let sc_opt = dev
            .pools
            .swapchains
            .lock()
            .unpoisoned()
            .get(h.slot(), h.generation())
            .cloned();
        let Some(sc) = sc_opt else {
            return sys::VK_ERROR_OUT_OF_DATE_KHR;
        };
        let mut t = sc.timing.lock().unpoisoned();
        let total = t.past_google.len() as u32;
        if p_presentation_timings.is_null() {
            *p_presentation_timing_count = total;
            return sys::VK_SUCCESS;
        }
        let cap = *p_presentation_timing_count;
        let n = cap.min(total);
        for i in 0..n as usize {
            if let Some(rec) = t.past_google.pop_front() {
                *p_presentation_timings.add(i) = rec;
            }
        }
        *p_presentation_timing_count = n;
        if n < total {
            sys::VK_INCOMPLETE
        } else {
            sys::VK_SUCCESS
        }
    }

    pub(crate) unsafe fn set_swapchain_present_timing_queue_size_ext(
        device: sys::VkDevice,
        swapchain: sys::VkSwapchainKHR,
        size: u32,
    ) -> sys::VkResult {
        if device.is_null() || swapchain.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(swapchain);
        let sc_opt = dev
            .pools
            .swapchains
            .lock()
            .unpoisoned()
            .get(h.slot(), h.generation())
            .cloned();
        let Some(sc) = sc_opt else {
            return sys::VK_ERROR_OUT_OF_DATE_KHR;
        };
        let mut t = sc.timing.lock().unpoisoned();
        let new_size = (size as usize).min(65536);
        if new_size < t.past_ext.len() {
            return sys::VK_NOT_READY;
        }
        t.timing_queue_size = new_size;
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn get_swapchain_timing_properties_ext(
        device: sys::VkDevice,
        swapchain: sys::VkSwapchainKHR,
        p_swapchain_timing_properties: *mut sys::VkSwapchainTimingPropertiesEXT,
        p_swapchain_timing_properties_counter: *mut u64,
    ) -> sys::VkResult {
        if device.is_null() || swapchain.is_null() || p_swapchain_timing_properties.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(swapchain);
        let sc_opt = dev
            .pools
            .swapchains
            .lock()
            .unpoisoned()
            .get(h.slot(), h.generation())
            .cloned();
        let Some(sc) = sc_opt else {
            return sys::VK_ERROR_OUT_OF_DATE_KHR;
        };
        let t = sc.timing.lock().unpoisoned();
        (*p_swapchain_timing_properties).refreshDuration = 16_666_667;
        (*p_swapchain_timing_properties).refreshInterval = 0;
        if !p_swapchain_timing_properties_counter.is_null() {
            *p_swapchain_timing_properties_counter = t.timing_props_counter;
        }
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn get_swapchain_time_domain_properties_ext(
        device: sys::VkDevice,
        swapchain: sys::VkSwapchainKHR,
        p_swapchain_time_domain_properties: *mut sys::VkSwapchainTimeDomainPropertiesEXT,
        p_time_domains_counter: *mut u64,
    ) -> sys::VkResult {
        if device.is_null() || swapchain.is_null() || p_swapchain_time_domain_properties.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(swapchain);
        let sc_opt = dev
            .pools
            .swapchains
            .lock()
            .unpoisoned()
            .get(h.slot(), h.generation())
            .cloned();
        let Some(sc) = sc_opt else {
            return sys::VK_ERROR_OUT_OF_DATE_KHR;
        };
        let t = sc.timing.lock().unpoisoned();
        if !p_time_domains_counter.is_null() {
            *p_time_domains_counter = t.time_domains_counter;
        }
        const DOMAINS: [sys::VkTimeDomainKHR; 3] = [
            sys::VK_TIME_DOMAIN_CLOCK_MONOTONIC_EXT,
            sys::VK_TIME_DOMAIN_SWAPCHAIN_LOCAL_EXT,
            sys::VK_TIME_DOMAIN_PRESENT_STAGE_LOCAL_EXT,
        ];
        const IDS: [u64; 3] = [1, 2, 3];
        let out = &mut *p_swapchain_time_domain_properties;
        if out.pTimeDomains.is_null() && out.pTimeDomainIds.is_null() {
            out.timeDomainCount = DOMAINS.len() as u32;
            return sys::VK_SUCCESS;
        }
        let cap = out.timeDomainCount as usize;
        let n = cap.min(DOMAINS.len());
        for i in 0..n {
            if !out.pTimeDomains.is_null() {
                *out.pTimeDomains.add(i) = DOMAINS[i];
            }
            if !out.pTimeDomainIds.is_null() {
                *out.pTimeDomainIds.add(i) = IDS[i];
            }
        }
        out.timeDomainCount = n as u32;
        if n < DOMAINS.len() {
            sys::VK_INCOMPLETE
        } else {
            sys::VK_SUCCESS
        }
    }

    pub(crate) unsafe fn get_past_presentation_timing_ext(
        device: sys::VkDevice,
        p_past_presentation_timing_info: *const sys::VkPastPresentationTimingInfoEXT,
        p_past_presentation_timing_properties: *mut sys::VkPastPresentationTimingPropertiesEXT,
    ) -> sys::VkResult {
        if device.is_null()
            || p_past_presentation_timing_info.is_null()
            || p_past_presentation_timing_properties.is_null()
        {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_past_presentation_timing_info;
        let out = &mut *p_past_presentation_timing_properties;
        let h = GenHandle::from_raw_handle(info.swapchain);
        let sc_opt = dev
            .pools
            .swapchains
            .lock()
            .unpoisoned()
            .get(h.slot(), h.generation())
            .cloned();
        let Some(sc) = sc_opt else {
            return sys::VK_ERROR_OUT_OF_DATE_KHR;
        };
        let mut t = sc.timing.lock().unpoisoned();
        out.timingPropertiesCounter = t.timing_props_counter;
        out.timeDomainsCounter = t.time_domains_counter;
        let total = t.past_ext.len() as u32;
        if out.pPresentationTimings.is_null() {
            out.presentationTimingCount = total;
            return sys::VK_SUCCESS;
        }
        let cap = out.presentationTimingCount;
        let n = cap.min(total);
        const ALL_STAGES: [sys::VkPresentStageFlagBitsEXT; 4] = [
            sys::VK_PRESENT_STAGE_QUEUE_OPERATIONS_END_BIT_EXT,
            sys::VK_PRESENT_STAGE_REQUEST_DEQUEUED_BIT_EXT,
            sys::VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT,
            sys::VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_VISIBLE_BIT_EXT,
        ];
        let mut any_stage_query = false;
        for i in 0..n as usize {
            if (*out.pPresentationTimings.add(i)).pPresentStages.is_null() {
                any_stage_query = true;
                break;
            }
        }
        for i in 0..n as usize {
            let rec_opt = if any_stage_query {
                t.past_ext.get(i).cloned()
            } else {
                t.past_ext.pop_front()
            };
            if let Some(rec) = rec_opt {
                let dst = &mut *out.pPresentationTimings.add(i);
                dst.presentId = rec.present_id;
                dst.targetTime = rec.target_time;
                dst.timeDomain = rec.time_domain;
                dst.timeDomainId = rec.time_domain_id;
                dst.reportComplete = sys::VK_TRUE;
                let mut filled = 0u32;
                if !dst.pPresentStages.is_null() {
                    let max_st = dst.presentStageCount;
                    for &st_bit in &ALL_STAGES {
                        if (rec.stage_mask & st_bit) != 0 && filled < max_st {
                            *dst.pPresentStages.add(filled as usize) = sys::VkPresentStageTimeEXT {
                                stage: st_bit,
                                time: rec.time_ns,
                            };
                            filled += 1;
                        }
                    }
                } else {
                    for &st_bit in &ALL_STAGES {
                        if (rec.stage_mask & st_bit) != 0 {
                            filled += 1;
                        }
                    }
                }
                dst.presentStageCount = filled;
            }
        }
        out.presentationTimingCount = n;
        if n < total {
            sys::VK_INCOMPLETE
        } else {
            sys::VK_SUCCESS
        }
    }

    // ========================================================================
    // VK_KHR_deferred_host_operations
    // ========================================================================

    pub(crate) unsafe fn create_deferred_operation_khr(
        device: sys::VkDevice,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_deferred_operation: *mut sys::VkDeferredOperationKHR,
    ) -> sys::VkResult {
        if device.is_null() || p_deferred_operation.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let mut ops = dev.pools.deferred_ops.lock().unpoisoned();
        let Some((slot, gen)) = ops.insert(Arc::new(DeferredOperationState::new())) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_deferred_operation =
            GenHandle::pack(HandleKind::DeferredOperationKHR, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn destroy_deferred_operation_khr(
        device: sys::VkDevice,
        operation: sys::VkDeferredOperationKHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || operation.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(operation);
        dev.pools
            .remove_object_name(sys::VK_OBJECT_TYPE_DEFERRED_OPERATION_KHR, h.0);
        if h.matches_kind(HandleKind::DeferredOperationKHR) {
            dev.pools
                .deferred_ops
                .lock()
                .unpoisoned()
                .remove(h.slot(), h.generation());
        }
    }

    pub(crate) unsafe fn get_deferred_operation_max_concurrency_khr(
        _device: sys::VkDevice,
        _operation: sys::VkDeferredOperationKHR,
    ) -> u32 {
        // Synchronous completion: 0 means the deferred operation is already complete.
        0
    }

    pub(crate) unsafe fn get_deferred_operation_result_khr(
        device: sys::VkDevice,
        operation: sys::VkDeferredOperationKHR,
    ) -> sys::VkResult {
        if device.is_null() || operation.is_null() {
            return sys::VK_SUCCESS;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(operation);
        let ops = dev.pools.deferred_ops.lock().unpoisoned();
        ops.get(h.slot(), h.generation())
            .map(|op| op.result.load(Ordering::Acquire))
            .unwrap_or(sys::VK_SUCCESS)
    }

    pub(crate) unsafe fn deferred_operation_join_khr(
        _device: sys::VkDevice,
        _operation: sys::VkDeferredOperationKHR,
    ) -> sys::VkResult {
        sys::VK_SUCCESS
    }

    // ========================================================================
    // VK_KHR_acceleration_structure
    // ========================================================================

    pub(crate) unsafe fn create_acceleration_structure_khr(
        device: sys::VkDevice,
        p_create_info: *const sys::VkAccelerationStructureCreateInfoKHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_acceleration_structure: *mut sys::VkAccelerationStructureKHR,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_acceleration_structure.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let ci = &*p_create_info;
        let buf_h = GenHandle::from_raw_handle(ci.buffer);
        // Note: Vulkan permits calling `vkCreateAccelerationStructureKHR` on a `VkBuffer` whose
        // memory will be bound later via `vkBindBufferMemory` (`m_creationBufferUnbounded` in CTS).
        // When unbound, store `ptr = null` and resolve dynamically via `resolve_as_ptr_size`.
        #[cfg(feature = "hardened")]
        let _host_r = dev.pools.hardened_host_read_lock.read().unpoisoned();
        let (ptr, as_size) = {
            let bufs = dev.pools.buffers.lock().unpoisoned();
            let Some(buf) = bufs.get(buf_h.slot(), buf_h.generation()) else {
                return sys::VK_ERROR_INITIALIZATION_FAILED;
            };
            if !buf.bound_ptr.is_null() && ci.offset <= buf.bound_size {
                (
                    buf.bound_ptr.add(ci.offset as usize),
                    ci.size.min(buf.bound_size - ci.offset),
                )
            } else {
                (core::ptr::null_mut(), ci.size)
            }
        };
        let mut pool = dev.pools.accel_structs.lock().unpoisoned();
        let Some((slot, gen)) = pool.insert(AccelerationStructureState {
            ptr,
            size: as_size,
            as_type: ci.type_ as u32,
            buffer: buf_h,
            offset: ci.offset,
        }) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        if !ptr.is_null() {
            vrooom_jit::register_as_range(ptr as u64, as_size);
        }
        *p_acceleration_structure =
            GenHandle::pack(HandleKind::AccelerationStructureKHR, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn create_acceleration_structure2_khr(
        device: sys::VkDevice,
        p_create_info: *const sys::VkAccelerationStructureCreateInfo2KHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_acceleration_structure: *mut sys::VkAccelerationStructureKHR,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_acceleration_structure.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let ci = &*p_create_info;
        let ptr = ci.addressRange.address as *mut u8;
        let as_size = ci.addressRange.size;
        #[cfg(feature = "hardened")]
        let _host_r = dev.pools.hardened_host_read_lock.read().unpoisoned();
        if !vrooom_jit::validate_device_addr_range(ptr as u64, as_size) {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let mut pool = dev.pools.accel_structs.lock().unpoisoned();
        let Some((slot, gen)) = pool.insert(AccelerationStructureState {
            ptr,
            size: as_size,
            as_type: ci.type_ as u32,
            buffer: GenHandle::NULL,
            offset: 0,
        }) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        vrooom_jit::register_as_range(ptr as u64, as_size);
        *p_acceleration_structure =
            GenHandle::pack(HandleKind::AccelerationStructureKHR, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn destroy_acceleration_structure_khr(
        device: sys::VkDevice,
        acceleration_structure: sys::VkAccelerationStructureKHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || acceleration_structure.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(acceleration_structure);
        dev.pools
            .remove_object_name(sys::VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR, h.0);
        if h.matches_kind(HandleKind::AccelerationStructureKHR) {
            // Remove handle and unregister AS range BEFORE waiting for CP idle so no concurrent
            // submit can observe the old handle after wait_cp_idle() returns.
            let removed = dev
                .pools
                .accel_structs
                .lock()
                .unpoisoned()
                .remove(h.slot(), h.generation());
            if let Some(a) = removed {
                let (p, _) = resolve_as_ptr_size(&dev.pools, &a);
                if !p.is_null() {
                    vrooom_jit::unregister_as_range(p as u64);
                }
            }
            dev.pools.descriptor_epoch.fetch_add(1, Ordering::Release);
            #[cfg(feature = "hardened")]
            dev.cp_shared.wait_cp_idle();
        }
    }

    pub(crate) unsafe fn get_acceleration_structure_build_sizes_khr(
        _device: sys::VkDevice,
        _build_type: sys::VkAccelerationStructureBuildTypeKHR,
        p_build_info: *const sys::VkAccelerationStructureBuildGeometryInfoKHR,
        p_max_primitive_counts: *const u32,
        p_size_info: *mut sys::VkAccelerationStructureBuildSizesInfoKHR,
    ) {
        if p_build_info.is_null() || p_size_info.is_null() {
            return;
        }
        let info = &*p_build_info;
        let mut total_prims = 0u64;
        if !p_max_primitive_counts.is_null() {
            for g in 0..info.geometryCount as usize {
                total_prims = total_prims.saturating_add(*p_max_primitive_counts.add(g) as u64);
            }
        }
        let is_tlas = info.type_ == sys::VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR
            || (info.geometryCount > 0 && {
                let g0 = if !info.pGeometries.is_null() {
                    Some(&*info.pGeometries)
                } else if !info.ppGeometries.is_null() && !(*info.ppGeometries).is_null() {
                    Some(&**info.ppGeometries)
                } else {
                    None
                };
                g0.is_some_and(|g| g.geometryType == sys::VK_GEOMETRY_TYPE_INSTANCES_KHR)
            });
        let (as_size, build_scratch, update_scratch) =
            vrooom_jit::rt::calc_build_sizes(is_tlas, total_prims);
        let out = &mut *p_size_info;
        out.accelerationStructureSize = as_size;
        out.buildScratchSize = build_scratch;
        out.updateScratchSize = update_scratch;
    }

    pub(crate) unsafe fn get_acceleration_structure_device_address_khr(
        device: sys::VkDevice,
        p_info: *const sys::VkAccelerationStructureDeviceAddressInfoKHR,
    ) -> sys::VkDeviceAddress {
        if device.is_null() || p_info.is_null() {
            return 0;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle((*p_info).accelerationStructure);
        let a_opt = {
            let pool = dev.pools.accel_structs.lock().unpoisoned();
            pool.get(h.slot(), h.generation()).copied()
        };
        a_opt
            .map(|a| resolve_as_ptr_size(&dev.pools, &a).0 as u64)
            .unwrap_or(0)
    }

    pub(crate) unsafe fn get_device_acceleration_structure_compatibility_khr(
        _device: sys::VkDevice,
        p_version_info: *const sys::VkAccelerationStructureVersionInfoKHR,
        p_compatibility: *mut sys::VkAccelerationStructureCompatibilityKHR,
    ) {
        if p_compatibility.is_null() {
            return;
        }
        let ok = if p_version_info.is_null() {
            false
        } else {
            vrooom_jit::rt::is_version_compatible((*p_version_info).pVersionData)
        };
        *p_compatibility = if ok {
            sys::VK_ACCELERATION_STRUCTURE_COMPATIBILITY_COMPATIBLE_KHR
        } else {
            sys::VK_ACCELERATION_STRUCTURE_COMPATIBILITY_INCOMPATIBLE_KHR
        };
    }

    pub(crate) unsafe fn cmd_build_acceleration_structures_khr(
        command_buffer: sys::VkCommandBuffer,
        info_count: u32,
        p_infos: *const sys::VkAccelerationStructureBuildGeometryInfoKHR,
        pp_build_range_infos: *const *const sys::VkAccelerationStructureBuildRangeInfoKHR,
    ) {
        if command_buffer.is_null()
            || info_count == 0
            || p_infos.is_null()
            || pp_build_range_infos.is_null()
        {
            return;
        }
        let entries =
            collect_as_build_entries(info_count, p_infos, Some(pp_build_range_infos), None, false);
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        cb.as_jobs.push(Arc::new(AsCmdJob::Build { entries }));
        let job_ptr = Arc::as_ptr(cb.as_jobs.last().unwrap()) as u64;
        let _ = cb.tokens.push_pod(
            CmdOpcode::BuildAccelerationStructuresKHR,
            0,
            &CmdAsJobPayload { job_ptr },
        );
    }

    pub(crate) unsafe fn cmd_build_acceleration_structures_indirect_khr(
        command_buffer: sys::VkCommandBuffer,
        info_count: u32,
        p_infos: *const sys::VkAccelerationStructureBuildGeometryInfoKHR,
        p_indirect_device_addresses: *const sys::VkDeviceAddress,
        p_indirect_strides: *const u32,
        _pp_max_primitive_counts: *const *const u32,
    ) {
        if command_buffer.is_null()
            || info_count == 0
            || p_infos.is_null()
            || p_indirect_device_addresses.is_null()
            || p_indirect_strides.is_null()
        {
            return;
        }
        let entries = collect_as_build_entries(
            info_count,
            p_infos,
            None,
            Some((p_indirect_device_addresses, p_indirect_strides)),
            false,
        );
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        cb.as_jobs.push(Arc::new(AsCmdJob::Build { entries }));
        let job_ptr = Arc::as_ptr(cb.as_jobs.last().unwrap()) as u64;
        let _ = cb.tokens.push_pod(
            CmdOpcode::BuildAccelerationStructuresIndirectKHR,
            0,
            &CmdAsJobPayload { job_ptr },
        );
    }

    pub(crate) unsafe fn cmd_copy_acceleration_structure_khr(
        command_buffer: sys::VkCommandBuffer,
        p_info: *const sys::VkCopyAccelerationStructureInfoKHR,
    ) {
        if command_buffer.is_null() || p_info.is_null() {
            return;
        }
        let info = &*p_info;
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        cb.as_jobs.push(Arc::new(AsCmdJob::Copy {
            src: GenHandle::from_raw_handle(info.src),
            dst: GenHandle::from_raw_handle(info.dst),
            mode: info.mode as u32,
        }));
        let job_ptr = Arc::as_ptr(cb.as_jobs.last().unwrap()) as u64;
        let _ = cb.tokens.push_pod(
            CmdOpcode::CopyAccelerationStructureKHR,
            0,
            &CmdAsJobPayload { job_ptr },
        );
    }

    pub(crate) unsafe fn cmd_copy_acceleration_structure_to_memory_khr(
        command_buffer: sys::VkCommandBuffer,
        p_info: *const sys::VkCopyAccelerationStructureToMemoryInfoKHR,
    ) {
        if command_buffer.is_null() || p_info.is_null() {
            return;
        }
        let info = &*p_info;
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        cb.as_jobs.push(Arc::new(AsCmdJob::CopyToMemory {
            src: GenHandle::from_raw_handle(info.src),
            dst_addr: info.dst.deviceAddress,
            is_host: false,
        }));
        let job_ptr = Arc::as_ptr(cb.as_jobs.last().unwrap()) as u64;
        let _ = cb.tokens.push_pod(
            CmdOpcode::CopyAccelerationStructureToMemoryKHR,
            0,
            &CmdAsJobPayload { job_ptr },
        );
    }

    pub(crate) unsafe fn cmd_copy_memory_to_acceleration_structure_khr(
        command_buffer: sys::VkCommandBuffer,
        p_info: *const sys::VkCopyMemoryToAccelerationStructureInfoKHR,
    ) {
        if command_buffer.is_null() || p_info.is_null() {
            return;
        }
        let info = &*p_info;
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        cb.as_jobs.push(Arc::new(AsCmdJob::CopyFromMemory {
            src_addr: info.src.deviceAddress,
            dst: GenHandle::from_raw_handle(info.dst),
            is_host: false,
        }));
        let job_ptr = Arc::as_ptr(cb.as_jobs.last().unwrap()) as u64;
        let _ = cb.tokens.push_pod(
            CmdOpcode::CopyMemoryToAccelerationStructureKHR,
            0,
            &CmdAsJobPayload { job_ptr },
        );
    }

    pub(crate) unsafe fn cmd_write_acceleration_structures_properties_khr(
        command_buffer: sys::VkCommandBuffer,
        acceleration_structure_count: u32,
        p_acceleration_structures: *const sys::VkAccelerationStructureKHR,
        query_type: sys::VkQueryType,
        query_pool: sys::VkQueryPool,
        first_query: u32,
    ) {
        if command_buffer.is_null()
            || acceleration_structure_count == 0
            || p_acceleration_structures.is_null()
            || query_pool.is_null()
        {
            return;
        }
        let Some(mut accel_structs) =
            try_vec_with_capacity(acceleration_structure_count as usize)
        else {
            return;
        };
        for i in 0..acceleration_structure_count as usize {
            accel_structs.push(GenHandle::from_raw_handle(*p_acceleration_structures.add(i)));
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        cb.as_jobs.push(Arc::new(AsCmdJob::WriteProperties {
            accel_structs,
            query_type,
            query_pool: GenHandle::from_raw_handle(query_pool),
            first_query,
        }));
        let job_ptr = Arc::as_ptr(cb.as_jobs.last().unwrap()) as u64;
        let _ = cb.tokens.push_pod(
            CmdOpcode::WriteAccelerationStructuresPropertiesKHR,
            0,
            &CmdAsJobPayload { job_ptr },
        );
    }

    pub(crate) unsafe fn build_acceleration_structures_khr(
        device: sys::VkDevice,
        deferred_operation: sys::VkDeferredOperationKHR,
        info_count: u32,
        p_infos: *const sys::VkAccelerationStructureBuildGeometryInfoKHR,
        pp_build_range_infos: *const *const sys::VkAccelerationStructureBuildRangeInfoKHR,
    ) -> sys::VkResult {
        if device.is_null() || p_infos.is_null() || pp_build_range_infos.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let entries =
            collect_as_build_entries(info_count, p_infos, Some(pp_build_range_infos), None, true);
        execute_as_cmd_job(&dev.pools, &AsCmdJob::Build { entries });
        finish_host_as_op(dev, deferred_operation)
    }

    pub(crate) unsafe fn copy_acceleration_structure_khr(
        device: sys::VkDevice,
        deferred_operation: sys::VkDeferredOperationKHR,
        p_info: *const sys::VkCopyAccelerationStructureInfoKHR,
    ) -> sys::VkResult {
        if device.is_null() || p_info.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_info;
        execute_as_cmd_job(
            &dev.pools,
            &AsCmdJob::Copy {
                src: GenHandle::from_raw_handle(info.src),
                dst: GenHandle::from_raw_handle(info.dst),
                mode: info.mode as u32,
            },
        );
        finish_host_as_op(dev, deferred_operation)
    }

    pub(crate) unsafe fn copy_acceleration_structure_to_memory_khr(
        device: sys::VkDevice,
        deferred_operation: sys::VkDeferredOperationKHR,
        p_info: *const sys::VkCopyAccelerationStructureToMemoryInfoKHR,
    ) -> sys::VkResult {
        if device.is_null() || p_info.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_info;
        execute_as_cmd_job(
            &dev.pools,
            &AsCmdJob::CopyToMemory {
                src: GenHandle::from_raw_handle(info.src),
                dst_addr: info.dst.hostAddress as u64,
                is_host: true,
            },
        );
        finish_host_as_op(dev, deferred_operation)
    }

    pub(crate) unsafe fn copy_memory_to_acceleration_structure_khr(
        device: sys::VkDevice,
        deferred_operation: sys::VkDeferredOperationKHR,
        p_info: *const sys::VkCopyMemoryToAccelerationStructureInfoKHR,
    ) -> sys::VkResult {
        if device.is_null() || p_info.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_info;
        execute_as_cmd_job(
            &dev.pools,
            &AsCmdJob::CopyFromMemory {
                src_addr: info.src.hostAddress as u64,
                dst: GenHandle::from_raw_handle(info.dst),
                is_host: true,
            },
        );
        finish_host_as_op(dev, deferred_operation)
    }

    pub(crate) unsafe fn write_acceleration_structures_properties_khr(
        device: sys::VkDevice,
        acceleration_structure_count: u32,
        p_acceleration_structures: *const sys::VkAccelerationStructureKHR,
        query_type: sys::VkQueryType,
        data_size: usize,
        p_data: *mut c_void,
        stride: usize,
    ) -> sys::VkResult {
        if device.is_null() || p_acceleration_structures.is_null() || p_data.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let bufs = dev.pools.buffers.lock().unpoisoned();
        let as_guard = dev.pools.accel_structs.lock().unpoisoned();
        let step = stride.max(core::mem::size_of::<u64>());
        let dst_bytes = p_data as *mut u8;
        for i in 0..acceleration_structure_count as usize {
            let Some(off) = i.checked_mul(step) else {
                break;
            };
            if off.checked_add(8).is_none_or(|end| end > data_size) {
                break;
            }
            let h = GenHandle::from_raw_handle(*p_acceleration_structures.add(i));
            let val = if let Some(a) = as_guard.get(h.slot(), h.generation()) {
                let (a_ptr, a_size) = resolve_as_ptr_size_with_bufs(a, &bufs);
                match query_type {
                    sys::VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR
                    | sys::VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SIZE_KHR => {
                        vrooom_jit::rt::query_compacted_size_bounded(a_ptr, a_size)
                    }
                    sys::VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR => {
                        vrooom_jit::rt::query_serialization_size_bounded(a_ptr, a_size)
                    }
                    sys::VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_BOTTOM_LEVEL_POINTERS_KHR => {
                        vrooom_jit::rt::query_serialization_blas_pointers_bounded(a_ptr, a_size)
                    }
                    _ => vrooom_jit::rt::query_compacted_size_bounded(a_ptr, a_size),
                }
            } else {
                0
            };
            core::ptr::write_unaligned(dst_bytes.add(off) as *mut u64, val);
        }
        sys::VK_SUCCESS
    }
}

pub(crate) unsafe fn finish_host_as_op(
    dev: &VrooomDevice,
    deferred_operation: sys::VkDeferredOperationKHR,
) -> sys::VkResult {
    if deferred_operation.is_null() {
        return sys::VK_SUCCESS;
    }
    let h = GenHandle::from_raw_handle(deferred_operation);
    if let Some(op) = dev
        .pools
        .deferred_ops
        .lock()
        .unpoisoned()
        .get(h.slot(), h.generation())
    {
        op.result.store(sys::VK_SUCCESS, Ordering::Release);
    }
    sys::VK_OPERATION_NOT_DEFERRED_KHR
}

pub(crate) unsafe fn collect_as_build_entries(
    info_count: u32,
    p_infos: *const sys::VkAccelerationStructureBuildGeometryInfoKHR,
    pp_ranges: Option<*const *const sys::VkAccelerationStructureBuildRangeInfoKHR>,
    indirect: Option<(*const sys::VkDeviceAddress, *const u32)>,
    is_host: bool,
) -> Vec<AsBuildEntry> {
    let read_const_addr = |u: sys::VkDeviceOrHostAddressConstKHR| -> u64 {
        if is_host {
            u.hostAddress as u64
        } else {
            u.deviceAddress
        }
    };
    let Some(mut entries) = try_vec_with_capacity(info_count as usize) else {
        return Vec::new();
    };
    for i in 0..info_count as usize {
        let info = &*p_infos.add(i);
        let dst_as = GenHandle::from_raw_handle(info.dstAccelerationStructure);
        let range_base = pp_ranges.and_then(|pp| {
            let p = *pp.add(i);
            if p.is_null() {
                None
            } else {
                Some(p)
            }
        });
        let ind_opt = indirect.map(|(addrs, strides)| (*addrs.add(i), *strides.add(i)));
        let is_tlas = info.type_ == sys::VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        let mut blas_geoms = Vec::new();
        let mut tlas_geoms = Vec::new();

        for g in 0..info.geometryCount as usize {
            let geom_opt = if !info.pGeometries.is_null() {
                Some(&*info.pGeometries.add(g))
            } else if !info.ppGeometries.is_null() {
                let gp = *info.ppGeometries.add(g);
                if gp.is_null() {
                    None
                } else {
                    Some(&*gp)
                }
            } else {
                None
            };
            let Some(geom) = geom_opt else {
                continue;
            };
            let range = range_base
                .map(|rb| *rb.add(g))
                .unwrap_or_else(sys::VkAccelerationStructureBuildRangeInfoKHR::default);
            match geom.geometryType {
                sys::VK_GEOMETRY_TYPE_TRIANGLES_KHR => {
                    let t = geom.geometry.triangles;
                    blas_geoms.push(vrooom_jit::rt::BlasGeomInput::Triangles {
                        geometry_index: g as u32,
                        geometry_flags: geom.flags,
                        vertex_format: t.vertexFormat as u32,
                        vertex_data: read_const_addr(t.vertexData),
                        vertex_stride: t.vertexStride,
                        max_vertex: t.maxVertex,
                        index_type: t.indexType as u32,
                        index_data: read_const_addr(t.indexData),
                        transform_data: read_const_addr(t.transformData),
                        primitive_count: range.primitiveCount,
                        primitive_offset: range.primitiveOffset,
                        first_vertex: range.firstVertex,
                        transform_offset: range.transformOffset,
                    });
                }
                sys::VK_GEOMETRY_TYPE_AABBS_KHR => {
                    let a = geom.geometry.aabbs;
                    blas_geoms.push(vrooom_jit::rt::BlasGeomInput::Aabbs {
                        geometry_index: g as u32,
                        geometry_flags: geom.flags,
                        data: read_const_addr(a.data),
                        stride: a.stride,
                        primitive_count: range.primitiveCount,
                        primitive_offset: range.primitiveOffset,
                    });
                }
                sys::VK_GEOMETRY_TYPE_INSTANCES_KHR => {
                    let inst = geom.geometry.instances;
                    tlas_geoms.push(vrooom_jit::rt::TlasGeomInput {
                        data: read_const_addr(inst.data),
                        array_of_pointers: inst.arrayOfPointers != 0,
                        primitive_count: range.primitiveCount,
                        primitive_offset: range.primitiveOffset,
                    });
                }
                _ => {}
            }
        }
        let entry_is_tlas = is_tlas || (!tlas_geoms.is_empty() && blas_geoms.is_empty());
        entries.push(AsBuildEntry {
            dst_as,
            is_tlas: entry_is_tlas,
            is_host,
            build_flags: info.flags,
            blas_geoms,
            tlas_geoms,
            indirect: ind_opt,
        });
    }
    entries
}

