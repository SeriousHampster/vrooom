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

//! Android Vulkan HAL (`hwvulkan.h`) and Android platform extensions for VROOOM:
//! - `hwvulkan.h` HAL module (`HMI`, `hwvulkan_module_t`, `hwvulkan_device_t`)
//! - `VK_ANDROID_native_buffer` (spec version 10)
//! - `VK_KHR_android_surface` (spec version 6)
//! - `VK_ANDROID_external_memory_android_hardware_buffer` (spec version 5)
//! - `VK_ANDROID_external_format_resolve` (spec version 1)
//!
//! All ABI structs, constants, format/usage translation tables, and external-format
//! YCbCr resolve routines compile unconditionally on both Linux and Android so host
//! unit tests validate ABI layouts and conversion semantics. Android NDK FFI bindings
//! (`libnativewindow`) and the exported `HMI` HAL symbol are gated on
//! `#[cfg(target_os = "android")]`.

use core::ffi::{c_char, c_int, c_void, CStr};
use vrooom_sched::PoisonExt;

use vrooom_vk::handles::HandleKind;
use vrooom_vk::{sys, GenHandle};

use crate::device::{DeviceMemoryState, VrooomDevice};
use crate::sync_file;

// ============================================================================
// Extension Names & Spec Versions
// ============================================================================

pub const VK_KHR_ANDROID_SURFACE_EXTENSION_NAME: &str = "VK_KHR_android_surface";
pub const VK_KHR_ANDROID_SURFACE_SPEC_VERSION: u32 = 6;

pub const VK_ANDROID_NATIVE_BUFFER_EXTENSION_NAME: &str = "VK_ANDROID_native_buffer";
pub const VK_ANDROID_NATIVE_BUFFER_SPEC_VERSION: u32 = 10;

pub const VK_ANDROID_EXTERNAL_MEMORY_AHB_EXTENSION_NAME: &str =
    "VK_ANDROID_external_memory_android_hardware_buffer";
pub const VK_ANDROID_EXTERNAL_MEMORY_AHB_SPEC_VERSION: u32 = 5;

pub const VK_ANDROID_EXTERNAL_FORMAT_RESOLVE_EXTENSION_NAME: &str =
    "VK_ANDROID_external_format_resolve";
pub const VK_ANDROID_EXTERNAL_FORMAT_RESOLVE_SPEC_VERSION: u32 = 1;

/// Returns the authoritative spec version for Android platform extensions that
/// are not emitted in host-Linux `vrooom_vk::extensions::extension_meta`.
pub fn android_extension_spec_version(name: &str) -> Option<u32> {
    match name {
        VK_KHR_ANDROID_SURFACE_EXTENSION_NAME => Some(VK_KHR_ANDROID_SURFACE_SPEC_VERSION),
        VK_ANDROID_NATIVE_BUFFER_EXTENSION_NAME => Some(VK_ANDROID_NATIVE_BUFFER_SPEC_VERSION),
        VK_ANDROID_EXTERNAL_MEMORY_AHB_EXTENSION_NAME => {
            Some(VK_ANDROID_EXTERNAL_MEMORY_AHB_SPEC_VERSION)
        }
        VK_ANDROID_EXTERNAL_FORMAT_RESOLVE_EXTENSION_NAME => {
            Some(VK_ANDROID_EXTERNAL_FORMAT_RESOLVE_SPEC_VERSION)
        }
        _ => None,
    }
}

// ============================================================================
// Android `<hardware/hardware.h>` & `<hardware/hwvulkan.h>` HAL ABI
// ============================================================================

const fn make_tag_constant(a: u8, b: u8, c: u8, d: u8) -> u32 {
    ((a as u32) << 24) | ((b as u32) << 16) | ((c as u32) << 8) | (d as u32)
}

pub const HARDWARE_MODULE_TAG: u32 = make_tag_constant(b'H', b'W', b'M', b'T');
pub const HARDWARE_DEVICE_TAG: u32 = make_tag_constant(b'H', b'W', b'D', b'T');
pub const HARDWARE_HAL_API_VERSION: u16 = 0x0100;
pub const HWVULKAN_MODULE_API_VERSION_0_1: u16 = 0x0001;
pub const HWVULKAN_DEVICE_API_VERSION_0_1: u32 = 0x0001_0000;
pub const HWVULKAN_DISPATCH_MAGIC: usize = 0x01CD_C0DE;

pub const HWVULKAN_HARDWARE_MODULE_ID_BYTES: &[u8] = b"vulkan\0";
pub const HWVULKAN_DEVICE_0_STR: &str = "vk0";
const VROOOM_HAL_NAME_BYTES: &[u8] = b"VROOOM Software Vulkan 1.4 HAL\0";
const VROOOM_HAL_AUTHOR_BYTES: &[u8] = b"VROOOM\0";

#[repr(C)]
pub struct HwModuleMethodsT {
    pub open: Option<
        unsafe extern "C" fn(
            module: *const HwModuleT,
            id: *const c_char,
            device: *mut *mut HwDeviceT,
        ) -> c_int,
    >,
}

#[repr(C)]
pub struct HwModuleT {
    pub tag: u32,
    pub module_api_version: u16,
    pub hal_api_version: u16,
    pub id: *const c_char,
    pub name: *const c_char,
    pub author: *const c_char,
    pub methods: *const HwModuleMethodsT,
    pub dso: *mut c_void,
    pub reserved: [usize; 32 - 7],
}

unsafe impl Sync for HwModuleT {}

#[repr(C)]
pub struct HwDeviceT {
    pub tag: u32,
    pub version: u32,
    pub module: *mut HwModuleT,
    pub reserved: [usize; 12],
    pub close: Option<unsafe extern "C" fn(device: *mut HwDeviceT) -> c_int>,
}

#[repr(C)]
pub struct HwVulkanModuleT {
    pub common: HwModuleT,
}

unsafe impl Sync for HwVulkanModuleT {}

#[repr(C)]
pub struct HwVulkanDeviceT {
    pub common: HwDeviceT,
    pub enumerate_instance_extension_properties: sys::PFN_vkEnumerateInstanceExtensionProperties,
    pub create_instance: sys::PFN_vkCreateInstance,
    pub get_instance_proc_addr: sys::PFN_vkGetInstanceProcAddr,
}

unsafe extern "C" fn hwvulkan_close_device(device: *mut HwDeviceT) -> c_int {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if !device.is_null() {
            let _ = Box::from_raw(device as *mut HwVulkanDeviceT);
        }
        0
    }))
    .unwrap_or(-libc::EFAULT)
}

unsafe extern "C" fn hal_enumerate_instance_extension_properties(
    p_layer_name: *const c_char,
    p_property_count: *mut u32,
    p_properties: *mut sys::VkExtensionProperties,
) -> sys::VkResult {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        <crate::VrooomDriver as vrooom_vk::dispatch::VulkanDriver>::enumerate_instance_extension_properties(
            p_layer_name,
            p_property_count,
            p_properties,
        )
    }))
    .unwrap_or(sys::VK_ERROR_INITIALIZATION_FAILED)
}

unsafe extern "C" fn hal_create_instance(
    p_create_info: *const sys::VkInstanceCreateInfo,
    p_allocator: *const sys::VkAllocationCallbacks,
    p_instance: *mut sys::VkInstance,
) -> sys::VkResult {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        <crate::VrooomDriver as vrooom_vk::dispatch::VulkanDriver>::create_instance(
            p_create_info,
            p_allocator,
            p_instance,
        )
    }))
    .unwrap_or(sys::VK_ERROR_INITIALIZATION_FAILED)
}

unsafe extern "C" fn hal_get_instance_proc_addr(
    instance: sys::VkInstance,
    p_name: *const c_char,
) -> sys::PFN_vkVoidFunction {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        crate::vk_icdGetInstanceProcAddr(instance, p_name)
    }))
    .unwrap_or(None)
}

/// Opens `hwvulkan_device_t` (`HWVULKAN_DEVICE_0 == "vk0"`).
pub unsafe extern "C" fn hwvulkan_open_device(
    module: *const HwModuleT,
    id: *const c_char,
    device: *mut *mut HwDeviceT,
) -> c_int {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if module.is_null() || id.is_null() || device.is_null() {
            return -libc::EINVAL;
        }
        let Ok(name) = CStr::from_ptr(id).to_str() else {
            return -libc::EINVAL;
        };
        if name != HWVULKAN_DEVICE_0_STR {
            return -libc::ENOENT;
        }
        let dev = Box::new(HwVulkanDeviceT {
            common: HwDeviceT {
                tag: HARDWARE_DEVICE_TAG,
                version: HWVULKAN_DEVICE_API_VERSION_0_1,
                module: module as *mut HwModuleT,
                reserved: [0; 12],
                close: Some(hwvulkan_close_device),
            },
            enumerate_instance_extension_properties: Some(
                hal_enumerate_instance_extension_properties,
            ),
            create_instance: Some(hal_create_instance),
            get_instance_proc_addr: Some(hal_get_instance_proc_addr),
        });
        *device = Box::into_raw(dev) as *mut HwDeviceT;
        0
    }))
    .unwrap_or(-libc::ENOMEM)
}

static HAL_MODULE_METHODS: HwModuleMethodsT = HwModuleMethodsT {
    open: Some(hwvulkan_open_device),
};

/// Constructs the static `hwvulkan_module_t` descriptor (`HAL_MODULE_INFO_SYM`).
pub const fn make_hwvulkan_module() -> HwVulkanModuleT {
    HwVulkanModuleT {
        common: HwModuleT {
            tag: HARDWARE_MODULE_TAG,
            module_api_version: HWVULKAN_MODULE_API_VERSION_0_1,
            hal_api_version: HARDWARE_HAL_API_VERSION,
            id: HWVULKAN_HARDWARE_MODULE_ID_BYTES.as_ptr() as *const c_char,
            name: VROOOM_HAL_NAME_BYTES.as_ptr() as *const c_char,
            author: VROOOM_HAL_AUTHOR_BYTES.as_ptr() as *const c_char,
            methods: &HAL_MODULE_METHODS as *const HwModuleMethodsT,
            dso: core::ptr::null_mut(),
            reserved: [0; 32 - 7],
        },
    }
}

/// Android `libhardware` HAL module entry point (`HAL_MODULE_INFO_SYM == HMI`).
/// Android's `libvulkan.so` loader resolves `"HMI"` via `dlsym` on `vulkan.<ro.hardware.vulkan>.so`.
#[cfg(target_os = "android")]
#[no_mangle]
pub static mut HMI: HwVulkanModuleT = make_hwvulkan_module();

// ============================================================================
// Android `<cutils/native_handle.h>` & `<android/hardware_buffer.h>` ABI
// ============================================================================

#[repr(C)]
pub struct NativeHandleT {
    pub version: c_int,
    pub num_fds: c_int,
    pub num_ints: c_int,
    // Followed in memory by `data: [c_int; num_fds + num_ints]`.
}

pub type BufferHandleT = *const NativeHandleT;

#[repr(C)]
pub struct ANativeWindow {
    _opaque: [u8; 0],
}

#[repr(C)]
pub struct AHardwareBuffer {
    _opaque: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ARect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct AHardwareBufferDesc {
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    pub format: u32,
    pub usage: u64,
    pub stride: u32,
    pub rfu0: u32,
    pub rfu1: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AHardwareBufferPlane {
    pub data: *mut c_void,
    pub pixel_stride: u32,
    pub row_stride: u32,
}

impl Default for AHardwareBufferPlane {
    fn default() -> Self {
        Self {
            data: core::ptr::null_mut(),
            pixel_stride: 0,
            row_stride: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct AHardwareBufferPlanes {
    pub plane_count: u32,
    pub planes: [AHardwareBufferPlane; 4],
}

// `AHardwareBuffer_Format` constants (`<android/hardware_buffer.h>` + HAL_PIXEL_FORMAT_*).
pub const AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM: u32 = 1;
pub const AHARDWAREBUFFER_FORMAT_R8G8B8X8_UNORM: u32 = 2;
pub const AHARDWAREBUFFER_FORMAT_R8G8B8_UNORM: u32 = 3;
pub const AHARDWAREBUFFER_FORMAT_R5G6B5_UNORM: u32 = 4;
pub const AHARDWAREBUFFER_FORMAT_B8G8R8A8_UNORM: u32 = 5; // HAL_PIXEL_FORMAT_BGRA_8888
pub const AHARDWAREBUFFER_FORMAT_R16G16B16A16_FLOAT: u32 = 0x16;
pub const AHARDWAREBUFFER_FORMAT_BLOB: u32 = 0x21;
pub const AHARDWAREBUFFER_FORMAT_Y8CB8CR8_420: u32 = 0x23;
pub const AHARDWAREBUFFER_FORMAT_R10G10B10A2_UNORM: u32 = 0x2b;
pub const AHARDWAREBUFFER_FORMAT_D16_UNORM: u32 = 0x30;
pub const AHARDWAREBUFFER_FORMAT_D24_UNORM: u32 = 0x31;
pub const AHARDWAREBUFFER_FORMAT_D24_UNORM_S8_UINT: u32 = 0x32;
pub const AHARDWAREBUFFER_FORMAT_D32_FLOAT: u32 = 0x33;
pub const AHARDWAREBUFFER_FORMAT_D32_FLOAT_S8_UINT: u32 = 0x34;
pub const AHARDWAREBUFFER_FORMAT_S8_UINT: u32 = 0x35;
pub const AHARDWAREBUFFER_FORMAT_YCBCR_P010: u32 = 0x36;
pub const AHARDWAREBUFFER_FORMAT_R8_UNORM: u32 = 0x38;
pub const AHARDWAREBUFFER_FORMAT_R16_UINT: u32 = 0x39;
pub const AHARDWAREBUFFER_FORMAT_R16G16_UINT: u32 = 0x3a;
pub const AHARDWAREBUFFER_FORMAT_R10G10B10A10_UNORM: u32 = 0x3b;
pub const HAL_PIXEL_FORMAT_YV12: u32 = 0x3231_5659;
pub const HAL_PIXEL_FORMAT_YCRCB_420_SP: u32 = 0x11;

// `AHardwareBuffer_UsageFlags` constants (`<android/hardware_buffer.h>`).
pub const AHARDWAREBUFFER_USAGE_CPU_READ_NEVER: u64 = 0;
pub const AHARDWAREBUFFER_USAGE_CPU_READ_RARELY: u64 = 2;
pub const AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN: u64 = 3;
pub const AHARDWAREBUFFER_USAGE_CPU_WRITE_NEVER: u64 = 0 << 4;
pub const AHARDWAREBUFFER_USAGE_CPU_WRITE_RARELY: u64 = 2 << 4;
pub const AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN: u64 = 3 << 4;
pub const AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE: u64 = 1 << 8;
pub const AHARDWAREBUFFER_USAGE_GPU_FRAMEBUFFER: u64 = 1 << 9;
pub const AHARDWAREBUFFER_USAGE_COMPOSER_OVERLAY: u64 = 1 << 11;
pub const AHARDWAREBUFFER_USAGE_PROTECTED_CONTENT: u64 = 1 << 14;
pub const AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER: u64 = 1 << 24;
pub const AHARDWAREBUFFER_USAGE_GPU_CUBE_MAP: u64 = 1 << 25;
pub const AHARDWAREBUFFER_USAGE_GPU_MIPMAP_COMPLETE: u64 = 1 << 26;
pub const AHARDWAREBUFFER_USAGE_FRONT_BUFFER: u64 = 1 << 32;

// Legacy gralloc0 bits (`<hardware/gralloc.h>`).
pub const GRALLOC_USAGE_SW_READ_OFTEN: i32 = 0x0000_0003;
pub const GRALLOC_USAGE_SW_WRITE_OFTEN: i32 = 0x0000_0030;
pub const GRALLOC_USAGE_HW_TEXTURE: i32 = 0x0000_0100;
pub const GRALLOC_USAGE_HW_RENDER: i32 = 0x0000_0200;

#[cfg(target_os = "android")]
#[repr(C)]
pub struct ANativeWindowBuffer {
    pub width: i32,
    pub height: i32,
    pub stride: i32,
    pub format: i32,
    pub bits: *mut c_void,
    pub reserved: [u32; 6],
}

#[cfg(target_os = "android")]
extern "C" {
    pub fn ANativeWindow_acquire(window: *mut ANativeWindow);
    pub fn ANativeWindow_release(window: *mut ANativeWindow);
    pub fn ANativeWindow_getWidth(window: *mut ANativeWindow) -> i32;
    pub fn ANativeWindow_getHeight(window: *mut ANativeWindow) -> i32;
    pub fn ANativeWindow_setBuffersGeometry(
        window: *mut ANativeWindow,
        width: i32,
        height: i32,
        format: i32,
    ) -> i32;
    pub fn ANativeWindow_lock(
        window: *mut ANativeWindow,
        out_buffer: *mut ANativeWindowBuffer,
        in_out_dirty_bounds: *mut ARect,
    ) -> i32;
    pub fn ANativeWindow_unlockAndPost(window: *mut ANativeWindow) -> i32;

    pub fn AHardwareBuffer_allocate(
        desc: *const AHardwareBufferDesc,
        out_buffer: *mut *mut AHardwareBuffer,
    ) -> c_int;
    pub fn AHardwareBuffer_acquire(buffer: *mut AHardwareBuffer);
    pub fn AHardwareBuffer_release(buffer: *mut AHardwareBuffer);
    pub fn AHardwareBuffer_describe(
        buffer: *const AHardwareBuffer,
        out_desc: *mut AHardwareBufferDesc,
    );
    pub fn AHardwareBuffer_lock(
        buffer: *mut AHardwareBuffer,
        usage: u64,
        fence: i32,
        rect: *const ARect,
        out_virtual_address: *mut *mut c_void,
    ) -> c_int;
    pub fn AHardwareBuffer_lockPlanes(
        buffer: *mut AHardwareBuffer,
        usage: u64,
        fence: i32,
        rect: *const ARect,
        out_planes: *mut AHardwareBufferPlanes,
    ) -> c_int;
    pub fn AHardwareBuffer_unlock(buffer: *mut AHardwareBuffer, fence: *mut i32) -> c_int;
    pub fn AHardwareBuffer_getNativeHandle(buffer: *const AHardwareBuffer) -> BufferHandleT;
}

// ============================================================================
// Vulkan Android Extension Structs (`vulkan_android.h`, `vk_android_native_buffer.h`)
// ============================================================================

// `VK_ANDROID_native_buffer` structure types (extension #11).
pub const VK_STRUCTURE_TYPE_NATIVE_BUFFER_ANDROID: sys::VkStructureType = 1_000_010_000;
pub const VK_STRUCTURE_TYPE_SWAPCHAIN_IMAGE_CREATE_INFO_ANDROID: sys::VkStructureType =
    1_000_010_001;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENTATION_PROPERTIES_ANDROID: sys::VkStructureType =
    1_000_010_002;
pub const VK_STRUCTURE_TYPE_GRALLOC_USAGE_INFO_ANDROID: sys::VkStructureType = 1_000_010_003;
pub const VK_STRUCTURE_TYPE_GRALLOC_USAGE_INFO_2_ANDROID: sys::VkStructureType = 1_000_010_004;

pub const VK_SWAPCHAIN_IMAGE_USAGE_SHARED_BIT_ANDROID: u32 = 0x0000_0001;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct VkNativeBufferUsage2ANDROID {
    pub consumer: u64,
    pub producer: u64,
}

/// Prefix layout of `VkNativeBufferANDROID` (safe for all `VK_ANDROID_native_buffer`
/// versions 7..10 without reading past the struct end on older Android loaders that omit `usage3`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkNativeBufferANDROID {
    pub s_type: sys::VkStructureType,
    pub p_next: *const c_void,
    pub handle: BufferHandleT,
    pub stride: c_int,
    pub format: c_int,
    pub usage: c_int,
    pub usage2: VkNativeBufferUsage2ANDROID,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkSwapchainImageCreateInfoANDROID {
    pub s_type: sys::VkStructureType,
    pub p_next: *const c_void,
    pub usage: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkPhysicalDevicePresentationPropertiesANDROID {
    pub s_type: sys::VkStructureType,
    pub p_next: *mut c_void,
    pub shared_image: sys::VkBool32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkGrallocUsageInfoANDROID {
    pub s_type: sys::VkStructureType,
    pub p_next: *const c_void,
    pub format: sys::VkFormat,
    pub image_usage: sys::VkImageUsageFlags,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkGrallocUsageInfo2ANDROID {
    pub s_type: sys::VkStructureType,
    pub p_next: *const c_void,
    pub format: sys::VkFormat,
    pub image_usage: sys::VkImageUsageFlags,
    pub swapchain_image_usage: u32,
}

// `VK_KHR_android_surface` (`vulkan_android.h`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkAndroidSurfaceCreateInfoKHR {
    pub s_type: sys::VkStructureType,
    pub p_next: *const c_void,
    pub flags: sys::VkFlags,
    pub window: *mut ANativeWindow,
}

/// Matches `VkIcdSurfaceAndroid` from `vk_icd.h` (base at offset 0).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkIcdSurfaceAndroid {
    pub base: sys::VkIcdSurfaceBase,
    pub window: *mut ANativeWindow,
}

// `VK_ANDROID_external_memory_android_hardware_buffer` (`vulkan_android.h`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkAndroidHardwareBufferUsageANDROID {
    pub s_type: sys::VkStructureType,
    pub p_next: *mut c_void,
    pub android_hardware_buffer_usage: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkAndroidHardwareBufferPropertiesANDROID {
    pub s_type: sys::VkStructureType,
    pub p_next: *mut c_void,
    pub allocation_size: sys::VkDeviceSize,
    pub memory_type_bits: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkAndroidHardwareBufferFormatPropertiesANDROID {
    pub s_type: sys::VkStructureType,
    pub p_next: *mut c_void,
    pub format: sys::VkFormat,
    pub external_format: u64,
    pub format_features: sys::VkFormatFeatureFlags,
    pub sampler_ycbcr_conversion_components: sys::VkComponentMapping,
    pub suggested_ycbcr_model: sys::VkSamplerYcbcrModelConversion,
    pub suggested_ycbcr_range: sys::VkSamplerYcbcrRange,
    pub suggested_x_chroma_offset: sys::VkChromaLocation,
    pub suggested_y_chroma_offset: sys::VkChromaLocation,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkAndroidHardwareBufferFormatProperties2ANDROID {
    pub s_type: sys::VkStructureType,
    pub p_next: *mut c_void,
    pub format: sys::VkFormat,
    pub external_format: u64,
    pub format_features: sys::VkFormatFeatureFlags2,
    pub sampler_ycbcr_conversion_components: sys::VkComponentMapping,
    pub suggested_ycbcr_model: sys::VkSamplerYcbcrModelConversion,
    pub suggested_ycbcr_range: sys::VkSamplerYcbcrRange,
    pub suggested_x_chroma_offset: sys::VkChromaLocation,
    pub suggested_y_chroma_offset: sys::VkChromaLocation,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkImportAndroidHardwareBufferInfoANDROID {
    pub s_type: sys::VkStructureType,
    pub p_next: *const c_void,
    pub buffer: *mut AHardwareBuffer,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkMemoryGetAndroidHardwareBufferInfoANDROID {
    pub s_type: sys::VkStructureType,
    pub p_next: *const c_void,
    pub memory: sys::VkDeviceMemory,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkExternalFormatANDROID {
    pub s_type: sys::VkStructureType,
    pub p_next: *mut c_void,
    pub external_format: u64,
}

// `VK_ANDROID_external_format_resolve` (`vulkan_android.h`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkPhysicalDeviceExternalFormatResolveFeaturesANDROID {
    pub s_type: sys::VkStructureType,
    pub p_next: *mut c_void,
    pub external_format_resolve: sys::VkBool32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkPhysicalDeviceExternalFormatResolvePropertiesANDROID {
    pub s_type: sys::VkStructureType,
    pub p_next: *mut c_void,
    pub null_color_attachment_with_external_format_resolve: sys::VkBool32,
    pub external_format_resolve_chroma_offset_x: sys::VkChromaLocation,
    pub external_format_resolve_chroma_offset_y: sys::VkChromaLocation,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkAndroidHardwareBufferFormatResolvePropertiesANDROID {
    pub s_type: sys::VkStructureType,
    pub p_next: *mut c_void,
    pub color_attachment_format: sys::VkFormat,
}

// ============================================================================
// Format & Usage Translation Tables
// ============================================================================

/// Maps an `AHardwareBuffer_Format` / `HAL_PIXEL_FORMAT_*` value to a Vulkan `VkFormat`.
/// Returns `VK_FORMAT_UNDEFINED` for external-only formats (such as `Y8Cb8Cr8_420` / `YV12`)
/// per `VK_ANDROID_external_memory_android_hardware_buffer`.
pub fn ahb_format_to_vk_format(ahb_fmt: u32) -> sys::VkFormat {
    match ahb_fmt {
        AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM | AHARDWAREBUFFER_FORMAT_R8G8B8X8_UNORM => {
            sys::VK_FORMAT_R8G8B8A8_UNORM
        }
        AHARDWAREBUFFER_FORMAT_R8G8B8_UNORM => sys::VK_FORMAT_R8G8B8_UNORM,
        AHARDWAREBUFFER_FORMAT_R5G6B5_UNORM => sys::VK_FORMAT_R5G6B5_UNORM_PACK16,
        AHARDWAREBUFFER_FORMAT_B8G8R8A8_UNORM => sys::VK_FORMAT_B8G8R8A8_UNORM,
        AHARDWAREBUFFER_FORMAT_R16G16B16A16_FLOAT => sys::VK_FORMAT_R16G16B16A16_SFLOAT,
        AHARDWAREBUFFER_FORMAT_R10G10B10A2_UNORM => sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32,
        AHARDWAREBUFFER_FORMAT_D16_UNORM => sys::VK_FORMAT_D16_UNORM,
        AHARDWAREBUFFER_FORMAT_D24_UNORM => sys::VK_FORMAT_X8_D24_UNORM_PACK32,
        AHARDWAREBUFFER_FORMAT_D24_UNORM_S8_UINT => sys::VK_FORMAT_D24_UNORM_S8_UINT,
        AHARDWAREBUFFER_FORMAT_D32_FLOAT => sys::VK_FORMAT_D32_SFLOAT,
        AHARDWAREBUFFER_FORMAT_D32_FLOAT_S8_UINT => sys::VK_FORMAT_D32_SFLOAT_S8_UINT,
        AHARDWAREBUFFER_FORMAT_S8_UINT => sys::VK_FORMAT_S8_UINT,
        AHARDWAREBUFFER_FORMAT_R8_UNORM => sys::VK_FORMAT_R8_UNORM,
        AHARDWAREBUFFER_FORMAT_R16_UINT => sys::VK_FORMAT_R16_UINT,
        AHARDWAREBUFFER_FORMAT_R16G16_UINT => sys::VK_FORMAT_R16G16_UINT,
        _ => sys::VK_FORMAT_UNDEFINED,
    }
}

/// Returns `true` if `ahb_fmt` is a multi-planar YCbCr `AHardwareBuffer_Format`.
pub const fn is_ycbcr_ahb_format(ahb_fmt: u32) -> bool {
    matches!(
        ahb_fmt,
        AHARDWAREBUFFER_FORMAT_Y8CB8CR8_420
            | HAL_PIXEL_FORMAT_YV12
            | HAL_PIXEL_FORMAT_YCRCB_420_SP
            | AHARDWAREBUFFER_FORMAT_YCBCR_P010
    )
}

/// Maps an external format ID (from `VkExternalFormatANDROID.externalFormat`) to the
/// internal YCbCr `VkFormat` used by VROOOM's software image/sampler pipeline.
pub fn external_format_to_internal_vk_format(ext_fmt: u64) -> sys::VkFormat {
    match ext_fmt as u32 {
        AHARDWAREBUFFER_FORMAT_Y8CB8CR8_420 | HAL_PIXEL_FORMAT_YCRCB_420_SP => {
            sys::VK_FORMAT_G8_B8R8_2PLANE_420_UNORM
        }
        HAL_PIXEL_FORMAT_YV12 => sys::VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM,
        AHARDWAREBUFFER_FORMAT_YCBCR_P010 => {
            sys::VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16
        }
        other => {
            let f = ahb_format_to_vk_format(other);
            if f != sys::VK_FORMAT_UNDEFINED {
                f
            } else {
                sys::VK_FORMAT_G8_B8R8_2PLANE_420_UNORM
            }
        }
    }
}

/// Maps a Vulkan `VkFormat` to the corresponding `AHardwareBuffer_Format` (for export/WSI).
pub fn vk_format_to_ahb_format(vk_fmt: sys::VkFormat) -> u32 {
    match vk_fmt {
        sys::VK_FORMAT_R8G8B8A8_UNORM | sys::VK_FORMAT_R8G8B8A8_SRGB => {
            AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM
        }
        sys::VK_FORMAT_B8G8R8A8_UNORM | sys::VK_FORMAT_B8G8R8A8_SRGB => {
            AHARDWAREBUFFER_FORMAT_B8G8R8A8_UNORM
        }
        sys::VK_FORMAT_R8G8B8_UNORM | sys::VK_FORMAT_R8G8B8_SRGB => {
            AHARDWAREBUFFER_FORMAT_R8G8B8_UNORM
        }
        sys::VK_FORMAT_R5G6B5_UNORM_PACK16 => AHARDWAREBUFFER_FORMAT_R5G6B5_UNORM,
        sys::VK_FORMAT_R16G16B16A16_SFLOAT => AHARDWAREBUFFER_FORMAT_R16G16B16A16_FLOAT,
        sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 => AHARDWAREBUFFER_FORMAT_R10G10B10A2_UNORM,
        sys::VK_FORMAT_D16_UNORM => AHARDWAREBUFFER_FORMAT_D16_UNORM,
        sys::VK_FORMAT_X8_D24_UNORM_PACK32 => AHARDWAREBUFFER_FORMAT_D24_UNORM,
        sys::VK_FORMAT_D24_UNORM_S8_UINT => AHARDWAREBUFFER_FORMAT_D24_UNORM_S8_UINT,
        sys::VK_FORMAT_D32_SFLOAT => AHARDWAREBUFFER_FORMAT_D32_FLOAT,
        sys::VK_FORMAT_D32_SFLOAT_S8_UINT => AHARDWAREBUFFER_FORMAT_D32_FLOAT_S8_UINT,
        sys::VK_FORMAT_S8_UINT => AHARDWAREBUFFER_FORMAT_S8_UINT,
        sys::VK_FORMAT_R8_UNORM => AHARDWAREBUFFER_FORMAT_R8_UNORM,
        sys::VK_FORMAT_R16_UINT => AHARDWAREBUFFER_FORMAT_R16_UINT,
        sys::VK_FORMAT_R16G16_UINT => AHARDWAREBUFFER_FORMAT_R16G16_UINT,
        sys::VK_FORMAT_G8_B8R8_2PLANE_420_UNORM | sys::VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM => {
            AHARDWAREBUFFER_FORMAT_Y8CB8CR8_420
        }
        sys::VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16 => {
            AHARDWAREBUFFER_FORMAT_YCBCR_P010
        }
        _ => AHARDWAREBUFFER_FORMAT_BLOB,
    }
}

/// Computes `AHardwareBuffer_UsageFlags` for a Vulkan image (software ICD requires CPU access).
pub fn ahb_usage_from_vk_image_usage(
    create_flags: sys::VkImageCreateFlags,
    image_usage: sys::VkImageUsageFlags,
) -> u64 {
    let mut usage = 0u64;
    if (image_usage
        & (sys::VK_IMAGE_USAGE_SAMPLED_BIT
            | sys::VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT
            | sys::VK_IMAGE_USAGE_TRANSFER_SRC_BIT
            | sys::VK_IMAGE_USAGE_STORAGE_BIT))
        != 0
    {
        usage |= AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE | AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN;
    }
    if (image_usage
        & (sys::VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
            | sys::VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
            | sys::VK_IMAGE_USAGE_TRANSFER_DST_BIT
            | sys::VK_IMAGE_USAGE_STORAGE_BIT))
        != 0
    {
        usage |= AHARDWAREBUFFER_USAGE_GPU_FRAMEBUFFER
            | AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN
            | AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN;
    }
    if (create_flags & sys::VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) != 0 {
        usage |= AHARDWAREBUFFER_USAGE_GPU_CUBE_MAP;
    }
    if (create_flags & sys::VK_IMAGE_CREATE_PROTECTED_BIT) != 0 {
        usage |= AHARDWAREBUFFER_USAGE_PROTECTED_CONTENT;
    }
    if usage == 0 {
        usage = AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE | AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN;
    }
    usage
}

/// Computes legacy gralloc0 usage flags for `vkGetSwapchainGrallocUsageANDROID`.
pub fn gralloc0_usage_for_vk_image(image_usage: sys::VkImageUsageFlags) -> i32 {
    let mut u = GRALLOC_USAGE_SW_READ_OFTEN | GRALLOC_USAGE_SW_WRITE_OFTEN;
    if (image_usage
        & (sys::VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
            | sys::VK_IMAGE_USAGE_TRANSFER_DST_BIT
            | sys::VK_IMAGE_USAGE_STORAGE_BIT))
        != 0
    {
        u |= GRALLOC_USAGE_HW_RENDER;
    }
    if (image_usage
        & (sys::VK_IMAGE_USAGE_SAMPLED_BIT
            | sys::VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT
            | sys::VK_IMAGE_USAGE_TRANSFER_SRC_BIT))
        != 0
    {
        u |= GRALLOC_USAGE_HW_TEXTURE;
    }
    u
}

/// Computes gralloc1 `(consumer, producer)` usage flags for `vkGetSwapchainGrallocUsage2ANDROID`.
pub fn gralloc2_usage_for_vk_image(
    image_usage: sys::VkImageUsageFlags,
    swapchain_usage: u32,
) -> (u64, u64) {
    let mut consumer = 0u64;
    let mut producer = 0u64;
    if (image_usage
        & (sys::VK_IMAGE_USAGE_SAMPLED_BIT
            | sys::VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT
            | sys::VK_IMAGE_USAGE_TRANSFER_SRC_BIT
            | sys::VK_IMAGE_USAGE_STORAGE_BIT))
        != 0
    {
        consumer |= AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE | AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN;
    }
    if (image_usage
        & (sys::VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
            | sys::VK_IMAGE_USAGE_TRANSFER_DST_BIT
            | sys::VK_IMAGE_USAGE_STORAGE_BIT))
        != 0
    {
        producer |= AHARDWAREBUFFER_USAGE_GPU_FRAMEBUFFER
            | AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN
            | AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN;
    }
    if (swapchain_usage & VK_SWAPCHAIN_IMAGE_USAGE_SHARED_BIT_ANDROID) != 0 {
        producer |= AHARDWAREBUFFER_USAGE_FRONT_BUFFER;
    }
    if consumer == 0 && producer == 0 {
        producer = AHARDWAREBUFFER_USAGE_GPU_FRAMEBUFFER | AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN;
    }
    (consumer, producer)
}

/// Computes unified gralloc4/5 usage flags for `vkGetSwapchainGrallocUsage3ANDROID`.
pub fn gralloc3_usage_for_vk_image(info: &VkGrallocUsageInfoANDROID) -> u64 {
    let (c, p) = gralloc2_usage_for_vk_image(info.image_usage, 0);
    c | p
}

/// Computes bytes-per-pixel estimate for an `AHardwareBufferDesc` to determine `allocationSize`.
pub fn estimate_ahb_allocation_size(desc: &AHardwareBufferDesc) -> u64 {
    if desc.format == AHARDWAREBUFFER_FORMAT_BLOB {
        return (desc.width as u64).max(64);
    }
    let w = (desc.stride.max(desc.width) as u64).max(1);
    let h = (desc.height as u64).max(1);
    let layers = (desc.layers as u64).max(1);
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let wh = w.saturating_mul(h);
    let cwh = cw.saturating_mul(ch);
    let plane_bytes = match desc.format {
        AHARDWAREBUFFER_FORMAT_Y8CB8CR8_420
        | HAL_PIXEL_FORMAT_YV12
        | HAL_PIXEL_FORMAT_YCRCB_420_SP => wh.saturating_add(cwh.saturating_mul(2)),
        AHARDWAREBUFFER_FORMAT_YCBCR_P010 => {
            wh.saturating_mul(2).saturating_add(cwh.saturating_mul(4))
        }
        AHARDWAREBUFFER_FORMAT_R16G16B16A16_FLOAT | AHARDWAREBUFFER_FORMAT_D32_FLOAT_S8_UINT => {
            wh.saturating_mul(8)
        }
        AHARDWAREBUFFER_FORMAT_R8G8B8_UNORM => wh.saturating_mul(3),
        AHARDWAREBUFFER_FORMAT_R5G6B5_UNORM
        | AHARDWAREBUFFER_FORMAT_D16_UNORM
        | AHARDWAREBUFFER_FORMAT_R16_UINT => wh.saturating_mul(2),
        AHARDWAREBUFFER_FORMAT_S8_UINT | AHARDWAREBUFFER_FORMAT_R8_UNORM => wh,
        _ => wh.saturating_mul(4),
    };
    plane_bytes
        .saturating_mul(layers)
        .max(64)
        .saturating_add(63)
        & !63
}

/// Populates `VkAndroidHardwareBufferPropertiesANDROID` and chained
/// `VkAndroidHardwareBufferFormatProperties[2]ANDROID` /
/// `VkAndroidHardwareBufferFormatResolvePropertiesANDROID` from an `AHardwareBufferDesc`.
pub unsafe fn fill_ahb_properties_from_desc(
    desc: &AHardwareBufferDesc,
    p_properties: *mut VkAndroidHardwareBufferPropertiesANDROID,
) {
    let props = &mut *p_properties;
    props.allocation_size = estimate_ahb_allocation_size(desc);
    props.memory_type_bits = if (desc.usage & AHARDWAREBUFFER_USAGE_PROTECTED_CONTENT) != 0 {
        2
    } else {
        1
    };

    let vk_fmt = ahb_format_to_vk_format(desc.format);
    let is_ycbcr = matches!(
        desc.format,
        AHARDWAREBUFFER_FORMAT_Y8CB8CR8_420
            | HAL_PIXEL_FORMAT_YV12
            | HAL_PIXEL_FORMAT_YCRCB_420_SP
            | AHARDWAREBUFFER_FORMAT_YCBCR_P010
    );
    let external_format = if vk_fmt == sys::VK_FORMAT_UNDEFINED {
        (desc.format as u64).max(1)
    } else {
        desc.format as u64
    };
    let features2: sys::VkFormatFeatureFlags2 = if is_ycbcr {
        (sys::VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT
            | sys::VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT
            | sys::VK_FORMAT_FEATURE_SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER_BIT
            | sys::VK_FORMAT_FEATURE_MIDPOINT_CHROMA_SAMPLES_BIT
            | sys::VK_FORMAT_FEATURE_COSITED_CHROMA_SAMPLES_BIT
            | sys::VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT
            | sys::VK_FORMAT_FEATURE_TRANSFER_SRC_BIT
            | sys::VK_FORMAT_FEATURE_TRANSFER_DST_BIT) as u64
    } else {
        (sys::VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT
            | sys::VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT
            | sys::VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT
            | sys::VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT
            | sys::VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT
            | sys::VK_FORMAT_FEATURE_TRANSFER_SRC_BIT
            | sys::VK_FORMAT_FEATURE_TRANSFER_DST_BIT
            | sys::VK_FORMAT_FEATURE_BLIT_SRC_BIT
            | sys::VK_FORMAT_FEATURE_BLIT_DST_BIT) as u64
    };
    let identity = sys::VkComponentMapping {
        r: sys::VK_COMPONENT_SWIZZLE_IDENTITY,
        g: sys::VK_COMPONENT_SWIZZLE_IDENTITY,
        b: sys::VK_COMPONENT_SWIZZLE_IDENTITY,
        a: sys::VK_COMPONENT_SWIZZLE_IDENTITY,
    };
    let model = if is_ycbcr {
        sys::VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709
    } else {
        sys::VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY
    };
    let range = if is_ycbcr {
        sys::VK_SAMPLER_YCBCR_RANGE_ITU_NARROW
    } else {
        sys::VK_SAMPLER_YCBCR_RANGE_ITU_FULL
    };

    let mut cur = props.p_next as *mut sys::VkBaseOutStructure;
    let align = core::mem::align_of::<sys::VkBaseOutStructure>();
    let mut hops = 0usize;
    while !cur.is_null() && hops < vrooom_vk::MAX_PNEXT_CHAIN_DEPTH {
        if !(cur as usize).is_multiple_of(align) {
            break;
        }
        hops += 1;
        match (*cur).sType {
            sys::VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_ANDROID => {
                let fp = &mut *(cur as *mut VkAndroidHardwareBufferFormatPropertiesANDROID);
                fp.format = vk_fmt;
                fp.external_format = external_format;
                fp.format_features = features2 as sys::VkFormatFeatureFlags;
                fp.sampler_ycbcr_conversion_components = identity;
                fp.suggested_ycbcr_model = model;
                fp.suggested_ycbcr_range = range;
                fp.suggested_x_chroma_offset = sys::VK_CHROMA_LOCATION_MIDPOINT;
                fp.suggested_y_chroma_offset = sys::VK_CHROMA_LOCATION_MIDPOINT;
            }
            sys::VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_2_ANDROID => {
                let fp = &mut *(cur as *mut VkAndroidHardwareBufferFormatProperties2ANDROID);
                fp.format = vk_fmt;
                fp.external_format = external_format;
                fp.format_features = features2;
                fp.sampler_ycbcr_conversion_components = identity;
                fp.suggested_ycbcr_model = model;
                fp.suggested_ycbcr_range = range;
                fp.suggested_x_chroma_offset = sys::VK_CHROMA_LOCATION_MIDPOINT;
                fp.suggested_y_chroma_offset = sys::VK_CHROMA_LOCATION_MIDPOINT;
            }
            sys::VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_RESOLVE_PROPERTIES_ANDROID => {
                let rp = &mut *(cur as *mut VkAndroidHardwareBufferFormatResolvePropertiesANDROID);
                rp.color_attachment_format = if vk_fmt != sys::VK_FORMAT_UNDEFINED {
                    vk_fmt
                } else if desc.format == AHARDWAREBUFFER_FORMAT_YCBCR_P010 {
                    sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32
                } else {
                    sys::VK_FORMAT_R8G8B8A8_UNORM
                };
            }
            _ => {}
        }
        cur = (*cur).pNext;
    }
}

// ============================================================================
// External Format Resolve: RGBA8 -> YCbCr 4:2:0 Downsample (`VK_ANDROID_external_format_resolve`)
// ============================================================================

/// Resolves an RGBA8 linear color attachment (`src_rgba`, `src_stride` bytes/row) into a
/// 2-plane NV12 (`G8_B8R8_2PLANE_420_UNORM`) external-format YCbCr attachment using
/// 2×2 box-filter chroma downsampling (midpoint chroma location) per
/// `VK_ANDROID_external_format_resolve` (`VK_RESOLVE_MODE_EXTERNAL_FORMAT_DOWNSAMPLE_ANDROID`).
pub unsafe fn resolve_rgba8_to_nv12_ycbcr(
    src_rgba: *const u8,
    src_stride: usize,
    dst_y: *mut u8,
    dst_y_stride: usize,
    dst_uv: *mut u8,
    dst_uv_stride: usize,
    width: u32,
    height: u32,
    ycbcr_model: sys::VkSamplerYcbcrModelConversion,
    ycbcr_range: sys::VkSamplerYcbcrRange,
) {
    if src_rgba.is_null() || dst_y.is_null() || dst_uv.is_null() || width == 0 || height == 0 {
        return;
    }
    let (kr, kb) = match ycbcr_model {
        sys::VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601 => (0.299f32, 0.114f32),
        sys::VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_2020 => (0.2627f32, 0.0593f32),
        _ => (0.2126f32, 0.0722f32), // BT.709 default
    };
    let kg = 1.0 - kr - kb;
    let narrow = ycbcr_range == sys::VK_SAMPLER_YCBCR_RANGE_ITU_NARROW;
    let rgb_to_ycbcr = |r: f32, g: f32, b: f32| -> (u8, u8, u8) {
        let y = kr * r + kg * g + kb * b;
        let cb = (b - y) / (2.0 * (1.0 - kb));
        let cr = (r - y) / (2.0 * (1.0 - kr));
        let (yo, cbo, cro) = if narrow {
            (
                (16.0 + 219.0 * y).round().clamp(0.0, 255.0) as u8,
                (128.0 + 224.0 * cb).round().clamp(0.0, 255.0) as u8,
                (128.0 + 224.0 * cr).round().clamp(0.0, 255.0) as u8,
            )
        } else {
            (
                (255.0 * y).round().clamp(0.0, 255.0) as u8,
                (128.0 + 255.0 * cb).round().clamp(0.0, 255.0) as u8,
                (128.0 + 255.0 * cr).round().clamp(0.0, 255.0) as u8,
            )
        };
        (yo, cbo, cro)
    };

    const INV255: f32 = 1.0 / 255.0;
    let w = width as usize;
    let h = height as usize;
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    if w.checked_mul(4).is_none_or(|min_s| src_stride < min_s)
        || dst_y_stride < w
        || cw
            .checked_mul(2)
            .is_none_or(|min_uv| dst_uv_stride < min_uv)
        || (h - 1).checked_mul(src_stride).is_none()
        || (h - 1).checked_mul(dst_y_stride).is_none()
        || (ch - 1).checked_mul(dst_uv_stride).is_none()
    {
        return;
    }

    // Plane 0: full-resolution Y.
    for y in 0..h {
        let srow = src_rgba.add(y * src_stride);
        let drow = dst_y.add(y * dst_y_stride);
        for x in 0..w {
            let p = srow.add(x * 4);
            let r = *p as f32 * INV255;
            let g = *p.add(1) as f32 * INV255;
            let b = *p.add(2) as f32 * INV255;
            let (yv, _, _) = rgb_to_ycbcr(r, g, b);
            *drow.add(x) = yv;
        }
    }

    // Plane 1: 2×2 box-downsampled interleaved CbCr (midpoint chroma offset).
    for cy in 0..ch {
        let y0 = cy * 2;
        let y1 = (y0 + 1).min(h - 1);
        let srow0 = src_rgba.add(y0 * src_stride);
        let srow1 = src_rgba.add(y1 * src_stride);
        let drow = dst_uv.add(cy * dst_uv_stride);
        for cx in 0..cw {
            let x0 = cx * 2;
            let x1 = (x0 + 1).min(w - 1);
            let p00 = srow0.add(x0 * 4);
            let p10 = srow0.add(x1 * 4);
            let p01 = srow1.add(x0 * 4);
            let p11 = srow1.add(x1 * 4);
            let r = (*p00 as f32 + *p10 as f32 + *p01 as f32 + *p11 as f32) * (0.25 * INV255);
            let g =
                (*p00.add(1) as f32 + *p10.add(1) as f32 + *p01.add(1) as f32 + *p11.add(1) as f32)
                    * (0.25 * INV255);
            let b =
                (*p00.add(2) as f32 + *p10.add(2) as f32 + *p01.add(2) as f32 + *p11.add(2) as f32)
                    * (0.25 * INV255);
            let (_, cb, cr) = rgb_to_ycbcr(r, g, b);
            *drow.add(cx * 2) = cb;
            *drow.add(cx * 2 + 1) = cr;
        }
    }
}

/// Resolves a linear color attachment (`VK_FORMAT_R8G8B8A8_UNORM` or
/// `VK_FORMAT_A2B10G10R10_UNORM_PACK32`) directly into an Android external-format YCbCr
/// 4:2:0 target per `VK_ANDROID_external_format_resolve`:
/// - Direct channel mapping (`Cr = R`, `Y = G`, `Cb = B`) with no color-matrix transform.
/// - 2×2 box-filter midpoint chroma downsampling on `(Cb, Cr)`.
/// - Supports both 8-bit 4:2:0 (`Y8Cb8Cr8_420` / NV12 / I420 / YV12) and 10-bit `YCbCr_P010`
///   (10-bit values stored in the upper 10 bits of 16-bit LE lanes) using exact AHB plane
///   pointers, row strides, and pixel strides.
pub unsafe fn resolve_color_to_external_ycbcr_planes(
    src_ptr: *const u8,
    src_stride: usize,
    src_format: sys::VkFormat,
    dst_ptrs: [*mut u8; 3],
    dst_sizes: [usize; 3],
    dst_row_strides: [usize; 3],
    dst_pixel_strides: [usize; 3],
    dst_is_p010: bool,
    width: u32,
    height: u32,
    min_x: u32,
    min_y: u32,
    max_x: u32,
    max_y: u32,
) {
    if src_ptr.is_null()
        || dst_ptrs[0].is_null()
        || dst_ptrs[1].is_null()
        || dst_ptrs[2].is_null()
        || width == 0
        || height == 0
    {
        return;
    }
    let x0 = min_x.min(width) as usize;
    let x1 = max_x.min(width) as usize;
    let y0 = min_y.min(height) as usize;
    let y1 = max_y.min(height) as usize;
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let w = width as usize;
    let h = height as usize;
    let (y_ptr, cb_ptr, cr_ptr) = (dst_ptrs[0], dst_ptrs[1], dst_ptrs[2]);
    let (y_rs, cb_rs, cr_rs) = (dst_row_strides[0], dst_row_strides[1], dst_row_strides[2]);
    let (y_ps, cb_ps, cr_ps) = (
        dst_pixel_strides[0].max(if dst_is_p010 { 2 } else { 1 }),
        dst_pixel_strides[1].max(if dst_is_p010 { 2 } else { 1 }),
        dst_pixel_strides[2].max(if dst_is_p010 { 2 } else { 1 }),
    );
    let elem_b = if dst_is_p010 { 2usize } else { 1usize };
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let plane_ok = |pw: usize, ph: usize, ps: usize, rs: usize, sz: usize| -> bool {
        if pw == 0 || ph == 0 {
            return true;
        }
        let Some(row_span) = (pw - 1).checked_mul(ps).and_then(|o| o.checked_add(elem_b)) else {
            return false;
        };
        if rs < row_span {
            return false;
        }
        (ph - 1)
            .checked_mul(rs)
            .and_then(|o| o.checked_add(row_span))
            .is_some_and(|need| sz >= need)
    };
    if w.checked_mul(4).is_none_or(|min_s| src_stride < min_s)
        || !plane_ok(w, h, y_ps, y_rs, dst_sizes[0])
        || !plane_ok(cw, ch, cb_ps, cb_rs, dst_sizes[1])
        || !plane_ok(cw, ch, cr_ps, cr_rs, dst_sizes[2])
        || (h - 1).checked_mul(src_stride).is_none()
    {
        return;
    }

    if dst_is_p010 {
        let read_rgb10 = |x: usize, y: usize| -> (u32, u32, u32) {
            let p = src_ptr.add(y * src_stride + x * 4);
            if src_format == sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 {
                let word = (p as *const u32).read_unaligned();
                (word & 0x3FF, (word >> 10) & 0x3FF, (word >> 20) & 0x3FF)
            } else {
                let r = (*p as u32 * 1023 + 127) / 255;
                let g = (*p.add(1) as u32 * 1023 + 127) / 255;
                let b = (*p.add(2) as u32 * 1023 + 127) / 255;
                (r, g, b)
            }
        };
        for y in y0..y1 {
            let drow = y_ptr.add(y * y_rs);
            for x in x0..x1 {
                let (_, g10, _) = read_rgb10(x, y);
                (drow.add(x * y_ps) as *mut u16).write_unaligned((g10 as u16) << 6);
            }
        }
        let cx0 = x0 / 2;
        let cx1 = x1.div_ceil(2);
        let cy0 = y0 / 2;
        let cy1 = y1.div_ceil(2);
        for cy in cy0..cy1 {
            let py0 = (cy * 2).min(h - 1);
            let py1 = (py0 + 1).min(h - 1);
            let cb_row = cb_ptr.add(cy * cb_rs);
            let cr_row = cr_ptr.add(cy * cr_rs);
            for cx in cx0..cx1 {
                let px0 = (cx * 2).min(w - 1);
                let px1 = (px0 + 1).min(w - 1);
                let (r00, _, b00) = read_rgb10(px0, py0);
                let (r10, _, b10) = read_rgb10(px1, py0);
                let (r01, _, b01) = read_rgb10(px0, py1);
                let (r11, _, b11) = read_rgb10(px1, py1);
                let cb10 = (b00 + b10 + b01 + b11 + 2) >> 2;
                let cr10 = (r00 + r10 + r01 + r11 + 2) >> 2;
                (cb_row.add(cx * cb_ps) as *mut u16).write_unaligned((cb10 as u16) << 6);
                (cr_row.add(cx * cr_ps) as *mut u16).write_unaligned((cr10 as u16) << 6);
            }
        }
    } else {
        let read_rgb8 = |x: usize, y: usize| -> (u32, u32, u32) {
            let p = src_ptr.add(y * src_stride + x * 4);
            if src_format == sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 {
                let word = (p as *const u32).read_unaligned();
                let r = ((word & 0x3FF) * 255 + 511) / 1023;
                let g = (((word >> 10) & 0x3FF) * 255 + 511) / 1023;
                let b = (((word >> 20) & 0x3FF) * 255 + 511) / 1023;
                (r, g, b)
            } else {
                (*p as u32, *p.add(1) as u32, *p.add(2) as u32)
            }
        };
        for y in y0..y1 {
            let drow = y_ptr.add(y * y_rs);
            for x in x0..x1 {
                let (_, g8, _) = read_rgb8(x, y);
                *drow.add(x * y_ps) = g8 as u8;
            }
        }
        let cx0 = x0 / 2;
        let cx1 = x1.div_ceil(2);
        let cy0 = y0 / 2;
        let cy1 = y1.div_ceil(2);
        for cy in cy0..cy1 {
            let py0 = (cy * 2).min(h - 1);
            let py1 = (py0 + 1).min(h - 1);
            let cb_row = cb_ptr.add(cy * cb_rs);
            let cr_row = cr_ptr.add(cy * cr_rs);
            for cx in cx0..cx1 {
                let px0 = (cx * 2).min(w - 1);
                let px1 = (px0 + 1).min(w - 1);
                let (r00, _, b00) = read_rgb8(px0, py0);
                let (r10, _, b10) = read_rgb8(px1, py0);
                let (r01, _, b01) = read_rgb8(px0, py1);
                let (r11, _, b11) = read_rgb8(px1, py1);
                *cb_row.add(cx * cb_ps) = ((b00 + b10 + b01 + b11 + 2) >> 2) as u8;
                *cr_row.add(cx * cr_ps) = ((r00 + r10 + r01 + r11 + 2) >> 2) as u8;
            }
        }
    }
}

// ============================================================================
// Vulkan Android Entrypoints (wired via `vkGetInstanceProcAddr` / `vkGetDeviceProcAddr`)
// ============================================================================

pub unsafe extern "system" fn vk_get_swapchain_gralloc_usage_android(
    _device: sys::VkDevice,
    _format: sys::VkFormat,
    image_usage: sys::VkImageUsageFlags,
    gralloc_usage: *mut c_int,
) -> sys::VkResult {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if gralloc_usage.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        *gralloc_usage = gralloc0_usage_for_vk_image(image_usage);
        sys::VK_SUCCESS
    }))
    .unwrap_or(sys::VK_ERROR_INITIALIZATION_FAILED)
}

pub unsafe extern "system" fn vk_get_swapchain_gralloc_usage2_android(
    _device: sys::VkDevice,
    _format: sys::VkFormat,
    image_usage: sys::VkImageUsageFlags,
    swapchain_image_usage: u32,
    gralloc_consumer_usage: *mut u64,
    gralloc_producer_usage: *mut u64,
) -> sys::VkResult {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if gralloc_consumer_usage.is_null() || gralloc_producer_usage.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let (c, p) = gralloc2_usage_for_vk_image(image_usage, swapchain_image_usage);
        *gralloc_consumer_usage = c;
        *gralloc_producer_usage = p;
        sys::VK_SUCCESS
    }))
    .unwrap_or(sys::VK_ERROR_INITIALIZATION_FAILED)
}

pub unsafe extern "system" fn vk_get_swapchain_gralloc_usage3_android(
    _device: sys::VkDevice,
    gralloc_usage_info: *const VkGrallocUsageInfoANDROID,
    gralloc_usage: *mut u64,
) -> sys::VkResult {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if gralloc_usage_info.is_null() || gralloc_usage.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        *gralloc_usage = gralloc3_usage_for_vk_image(&*gralloc_usage_info);
        sys::VK_SUCCESS
    }))
    .unwrap_or(sys::VK_ERROR_INITIALIZATION_FAILED)
}

pub unsafe extern "system" fn vk_get_swapchain_gralloc_usage4_android(
    _device: sys::VkDevice,
    gralloc_usage_info: *const VkGrallocUsageInfo2ANDROID,
    gralloc_usage: *mut u64,
) -> sys::VkResult {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if gralloc_usage_info.is_null() || gralloc_usage.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let info = &*gralloc_usage_info;
        let (c, p) = gralloc2_usage_for_vk_image(info.image_usage, info.swapchain_image_usage);
        *gralloc_usage = c | p;
        sys::VK_SUCCESS
    }))
    .unwrap_or(sys::VK_ERROR_INITIALIZATION_FAILED)
}

// Linux `<linux/dma-buf.h>` `DMA_BUF_IOCTL_SYNC` (`_IOW('b', 0, struct dma_buf_sync)`).
#[repr(C)]
struct DmaBufSync {
    flags: u64,
}
const DMA_BUF_SYNC_READ: u64 = 1 << 0;
const DMA_BUF_SYNC_WRITE: u64 = 1 << 1;
const DMA_BUF_SYNC_RW: u64 = DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE;
const DMA_BUF_SYNC_START: u64 = 0 << 2;
const DMA_BUF_SYNC_END: u64 = 1 << 2;
const DMA_BUF_IOCTL_SYNC: libc::c_ulong = 0x4008_6200;
#[cfg(target_env = "gnu")]
type DmaBufIoctlReq = libc::c_ulong;
#[cfg(not(target_env = "gnu"))]
type DmaBufIoctlReq = libc::c_int;

/// Issues `DMA_BUF_IOCTL_SYNC` on a raw dma-buf FD (`end=false` invalidates CPU cache before
/// CPU access; `end=true` flushes CPU cache to DRAM for display/HWC/external consumers).
pub unsafe fn dmabuf_sync_fd(fd: i32, end: bool) {
    if fd < 0 {
        return;
    }
    let sync = DmaBufSync {
        flags: DMA_BUF_SYNC_RW
            | if end {
                DMA_BUF_SYNC_END
            } else {
                DMA_BUF_SYNC_START
            },
    };
    loop {
        let rc = libc::ioctl(fd, DMA_BUF_IOCTL_SYNC as DmaBufIoctlReq, &sync);
        if rc == 0 {
            break;
        }
        let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
        if err != libc::EINTR && err != libc::EAGAIN {
            break;
        }
    }
}

unsafe fn sync_native_image_dmabuf(dev: &VrooomDevice, image: sys::VkImage, end: bool) {
    if image.is_null() {
        return;
    }
    let img_h = GenHandle::from_raw_handle(image);
    if !img_h.matches_kind(HandleKind::Image) {
        return;
    }
    let mems_to_sync = {
        let imgs = dev.pools.images.lock().unpoisoned();
        imgs.get(img_h.slot(), img_h.generation())
            .map(|im| im.unique_bound_mems())
    };
    let Some(mem_handles) = mems_to_sync else {
        return;
    };
    let mut fds = [None; 5];
    {
        let mems = dev.pools.memories.lock().unpoisoned();
        for (slot, mh) in mem_handles.into_iter().enumerate() {
            if let Some(mh) = mh {
                fds[slot] = mems.get(mh.slot(), mh.generation()).and_then(|m| m.fd);
            }
        }
    }
    for fd in fds.into_iter().flatten() {
        dmabuf_sync_fd(fd, end);
    }
}

/// `vkAcquireImageANDROID`: takes ownership of `native_fence_fd` (waits & closes it),
/// begins CPU dma-buf cache sync, then signals `semaphore` and/or `fence`.
pub unsafe extern "system" fn vk_acquire_image_android(
    device: sys::VkDevice,
    image: sys::VkImage,
    native_fence_fd: c_int,
    semaphore: sys::VkSemaphore,
    fence: sys::VkFence,
) -> sys::VkResult {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if device.is_null() {
            if native_fence_fd >= 0 {
                libc::close(native_fence_fd);
            }
            return sys::VK_ERROR_DEVICE_LOST;
        }
        // Wait for compositor/producer fence before handing buffer back to the app.
        if native_fence_fd >= 0 {
            let _ = sync_file::sync_file_wait(native_fence_fd, 5000);
            libc::close(native_fence_fd);
        }
        let dev = &*(device as *const VrooomDevice);
        // Invalidate CPU cache for non-coherent ARM64 dma-bufs and RO texture tile cache before access.
        sync_native_image_dmabuf(dev, image, false);
        vrooom_jit::SharedCachePool::invalidate_textures_if_init();
        if !semaphore.is_null() {
            let h = GenHandle::from_raw_handle(semaphore);
            if h.matches_kind(HandleKind::Semaphore) {
                let guard = dev.pools.semaphores.lock().unpoisoned();
                if let Some(sem) = guard.get(h.slot(), h.generation()) {
                    sem.signal();
                }
            }
        }
        if !fence.is_null() {
            let h = GenHandle::from_raw_handle(fence);
            if h.matches_kind(HandleKind::Fence) {
                let guard = dev.pools.fences.lock().unpoisoned();
                if let Some(f) = guard.get(h.slot(), h.generation()) {
                    f.signal();
                }
            }
        }
        sys::VK_SUCCESS
    }))
    .unwrap_or(sys::VK_ERROR_DEVICE_LOST)
}

/// `vkQueueSignalReleaseImageANDROID`: waits on `p_wait_semaphores`, drains all pending
/// queue work on CPU, flushes dma-buf CPU cache for display scanout, and returns
/// `*p_native_fence_fd = -1` (already-signaled sync fd per `VK_ANDROID_native_buffer`).
pub unsafe extern "system" fn vk_queue_signal_release_image_android(
    queue: sys::VkQueue,
    wait_semaphore_count: u32,
    p_wait_semaphores: *const sys::VkSemaphore,
    image: sys::VkImage,
    p_native_fence_fd: *mut c_int,
) -> sys::VkResult {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if queue.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let q = &*(queue as *const crate::device::VrooomQueue);
        let dev = &*q.device;
        if wait_semaphore_count > 0 {
            if let Some(sems) =
                crate::checked_raw_slice(p_wait_semaphores, wait_semaphore_count as usize)
            {
                for &sem_h in sems {
                    let h = GenHandle::from_raw_handle(sem_h);
                    if h.matches_kind(HandleKind::Semaphore) {
                        let sem = {
                            let guard = dev.pools.semaphores.lock().unpoisoned();
                            guard.get(h.slot(), h.generation()).cloned()
                        };
                        if let Some(s) = sem {
                            s.wait_and_consume(&dev.cp_shared.shutdown);
                        }
                    }
                }
            }
        }
        // Wait for all in-flight command buffers / raster workers to finish writing the native buffer.
        let _ = <crate::VrooomDriver as vrooom_vk::dispatch::VulkanDriver>::queue_wait_idle(queue);
        // Flush CPU cache lines to DRAM so non-coherent ARM64 display/HWC scanout sees the rendered frame.
        sync_native_image_dmabuf(dev, image, true);
        if !p_native_fence_fd.is_null() {
            *p_native_fence_fd = -1;
        }
        sys::VK_SUCCESS
    }))
    .unwrap_or(sys::VK_ERROR_DEVICE_LOST)
}

/// `vkCreateAndroidSurfaceKHR`: wraps an `ANativeWindow*` in a `VkIcdSurfaceAndroid`.
pub unsafe extern "system" fn vk_create_android_surface_khr(
    instance: sys::VkInstance,
    p_create_info: *const VkAndroidSurfaceCreateInfoKHR,
    _p_allocator: *const sys::VkAllocationCallbacks,
    p_surface: *mut sys::VkSurfaceKHR,
) -> sys::VkResult {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if instance.is_null() || p_create_info.is_null() || p_surface.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let ci = &*p_create_info;
        if ci.window.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        #[cfg(target_os = "android")]
        ANativeWindow_acquire(ci.window);

        let surf = Box::new(crate::VrooomSurface {
            android: VkIcdSurfaceAndroid {
                base: sys::VkIcdSurfaceBase {
                    platform: sys::VK_ICD_WSI_PLATFORM_ANDROID,
                },
                window: ci.window,
            },
        });
        *p_surface = Box::into_raw(surf) as sys::VkSurfaceKHR;
        sys::VK_SUCCESS
    }))
    .unwrap_or(sys::VK_ERROR_OUT_OF_HOST_MEMORY)
}

/// `vkGetAndroidHardwareBufferPropertiesANDROID`.
pub unsafe extern "system" fn vk_get_android_hardware_buffer_properties_android(
    device: sys::VkDevice,
    buffer: *const AHardwareBuffer,
    p_properties: *mut VkAndroidHardwareBufferPropertiesANDROID,
) -> sys::VkResult {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if device.is_null() || buffer.is_null() || p_properties.is_null() {
            return sys::VK_ERROR_INVALID_EXTERNAL_HANDLE;
        }
        #[cfg(target_os = "android")]
        {
            let mut desc = AHardwareBufferDesc::default();
            AHardwareBuffer_describe(buffer, &mut desc);
            fill_ahb_properties_from_desc(&desc, p_properties);
            sys::VK_SUCCESS
        }
        #[cfg(not(target_os = "android"))]
        {
            // On non-Android hosts `buffer` is not a real NDK AHardwareBuffer.
            let _ = (device, buffer, p_properties);
            sys::VK_ERROR_INVALID_EXTERNAL_HANDLE
        }
    }))
    .unwrap_or(sys::VK_ERROR_INVALID_EXTERNAL_HANDLE)
}

/// `vkGetMemoryAndroidHardwareBufferANDROID`.
pub unsafe extern "system" fn vk_get_memory_android_hardware_buffer_android(
    device: sys::VkDevice,
    p_info: *const VkMemoryGetAndroidHardwareBufferInfoANDROID,
    p_buffer: *mut *mut AHardwareBuffer,
) -> sys::VkResult {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if device.is_null() || p_info.is_null() || p_buffer.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        #[cfg(target_os = "android")]
        {
            let dev = &*(device as *const VrooomDevice);
            let h = GenHandle::from_raw_handle((*p_info).memory);
            let guard = dev.pools.memories.lock().unpoisoned();
            let Some(mem) = guard.get(h.slot(), h.generation()) else {
                return sys::VK_ERROR_INVALID_EXTERNAL_HANDLE;
            };
            if mem.ahb.is_null() {
                return sys::VK_ERROR_INVALID_EXTERNAL_HANDLE;
            }
            let ahb = mem.ahb as *mut AHardwareBuffer;
            AHardwareBuffer_acquire(ahb);
            *p_buffer = ahb;
            sys::VK_SUCCESS
        }
        #[cfg(not(target_os = "android"))]
        {
            let _ = (device, p_info, p_buffer);
            sys::VK_ERROR_INVALID_EXTERNAL_HANDLE
        }
    }))
    .unwrap_or(sys::VK_ERROR_INVALID_EXTERNAL_HANDLE)
}

/// Imports a native Android `buffer_handle_t` (gralloc handle with dma-buf/ashmem fd at `data[0]`)
/// into a `DeviceMemoryState` via `mmap(MAP_SHARED)`.
pub unsafe fn import_native_buffer_handle(
    handle: BufferHandleT,
    min_size: usize,
) -> Option<DeviceMemoryState> {
    if handle.is_null() {
        return None;
    }
    let nh = &*handle;
    if nh.num_fds <= 0 {
        return None;
    }
    let fds_ptr = (handle as *const u8).add(core::mem::size_of::<NativeHandleT>()) as *const c_int;
    let raw_fd = *fds_ptr;
    if raw_fd < 0 {
        return None;
    }
    // Duplicate FD so Vrooom does not close gralloc's owned descriptor.
    let dup_fd = libc::fcntl(raw_fd, libc::F_DUPFD_CLOEXEC, 0);
    if dup_fd < 0 {
        return None;
    }
    let Some(mut mem) = DeviceMemoryState::import_fd(min_size, dup_fd) else {
        libc::close(dup_fd);
        return None;
    };
    mem.is_uncached_external = true;
    Some(mem)
}

/// Decides whether `import_ahb_memory` should try `AHardwareBuffer_lock` / `lockPlanes` before
/// falling back to direct `dma-buf` `mmap(PROT_READ | PROT_WRITE, MAP_SHARED)`.
///
/// Crucially, `AHardwareBuffer_lock(CPU_READ_OFTEN)` without `CPU_WRITE` causes minigbm / gralloc
/// to map `/dev/dri/renderD128` as `PROT_READ` (`r--`) ONLY. SurfaceFlinger routinely allocates
/// readback / region-sampling / screenshot render targets with `GPU_FRAMEBUFFER | CPU_READ_*` and
/// NO `CPU_WRITE_*` (GPU writes, CPU reads back). Locking such buffers read-only causes
/// `SIGSEGV (SEGV_ACCERR)` as soon as VROOOM flushes rendered pixels to the attachment.
///
/// Returns `(prefer_lock_first, lock_usage)`:
/// - When `has_cpu_write` is true, `lock` requests `CPU_WRITE_OFTEN` (plus `CPU_READ_OFTEN` if
///   requested), yielding a writable `rw-` mapping.
/// - When `!has_cpu_write`, single-plane buffers (and writable YCbCr targets) MUST go through
///   `import_native_buffer_handle` (`mmap(PROT_READ | PROT_WRITE, MAP_SHARED)` + `DMA_BUF_IOCTL_SYNC`)
///   so VROOOM gets a writable `rw-` mapping; only read-only multi-planar YCbCr (`has_cpu_read &&
///   !may_gpu_write`) prefers `lockPlanes(CPU_READ_OFTEN)` first for per-plane pointers/strides.
#[cfg_attr(not(target_os = "android"), allow(dead_code))]
pub(crate) fn ahb_lock_strategy(desc: &AHardwareBufferDesc) -> (bool, u64) {
    const AHARDWAREBUFFER_USAGE_CPU_READ_MASK: u64 = 0x0F;
    const AHARDWAREBUFFER_USAGE_CPU_WRITE_MASK: u64 = 0xF0;
    let has_cpu_read = (desc.usage & AHARDWAREBUFFER_USAGE_CPU_READ_MASK) != 0;
    let has_cpu_write = (desc.usage & AHARDWAREBUFFER_USAGE_CPU_WRITE_MASK) != 0;
    let is_ycbcr = is_ycbcr_ahb_format(desc.format);
    let may_gpu_write = (desc.usage
        & (AHARDWAREBUFFER_USAGE_GPU_FRAMEBUFFER
            | AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER
            | AHARDWAREBUFFER_USAGE_COMPOSER_OVERLAY))
        != 0;
    let mut lock_usage = 0u64;
    if has_cpu_read {
        lock_usage |= AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN;
    }
    if has_cpu_write {
        lock_usage |= AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN;
    }
    if lock_usage == 0 {
        lock_usage = AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN;
    }
    let prefer_lock_first = has_cpu_write || (is_ycbcr && has_cpu_read && !may_gpu_write);
    (prefer_lock_first, lock_usage)
}

/// Imports an `AHardwareBuffer*` into a `DeviceMemoryState`.
///
/// For buffers allocated with `CPU_WRITE` (or read-only multi-planar YUV textures), locks via
/// `AHardwareBuffer_lockPlanes` (YUV) or `AHardwareBuffer_lock` (RGB/blob).
/// For GPU-only and `GPU_FRAMEBUFFER | CPU_READ_*` (no `CPU_WRITE_*`) buffers, maps the
/// underlying `dma-buf` FD directly via `AHardwareBuffer_getNativeHandle` + `mmap(PROT_READ |
/// PROT_WRITE, MAP_SHARED)` so VROOOM always has a writable mapping with `DMA_BUF_IOCTL_SYNC`
/// coherency (falling back to read-only `AHardwareBuffer_lock` only if direct `dma-buf` mmap fails).
#[cfg(target_os = "android")]
pub unsafe fn import_ahb_memory(
    ahb: *mut AHardwareBuffer,
    alloc_size: usize,
) -> Option<DeviceMemoryState> {
    import_ahb_memory_inner(ahb, alloc_size, false)
}

#[cfg_attr(not(target_os = "android"), allow(dead_code))]
pub(crate) fn ahb_plane_byte_extent(
    desc: &AHardwareBufferDesc,
    plane_idx: usize,
    row_stride: u32,
    pixel_stride: u32,
) -> Option<usize> {
    let w = desc.width.max(1) as usize;
    let h = desc.height.max(1) as usize;
    let layers = desc.layers.max(1) as usize;
    let elem_b = if desc.format == AHARDWAREBUFFER_FORMAT_YCBCR_P010 {
        2usize
    } else {
        1usize
    };
    let (pw, ph) = if plane_idx == 0 {
        (w, h)
    } else {
        (w.div_ceil(2), h.div_ceil(2))
    };
    let ps = (pixel_stride as usize).max(elem_b);
    let rs = row_stride as usize;
    let row_span = (pw - 1).checked_mul(ps)?.checked_add(elem_b)?;
    if rs < row_span {
        return None;
    }
    let layer_bytes = ph.checked_mul(rs)?;
    let extra_layers = (layers - 1).checked_mul(layer_bytes)?;
    let last_layer = (ph - 1).checked_mul(rs)?.checked_add(row_span)?;
    extra_layers.checked_add(last_layer)
}

#[cfg(target_os = "android")]
unsafe fn import_ahb_memory_inner(
    ahb: *mut AHardwareBuffer,
    alloc_size: usize,
    prefer_dmabuf_first: bool,
) -> Option<DeviceMemoryState> {
    if ahb.is_null() {
        return None;
    }
    let mut desc = AHardwareBufferDesc::default();
    AHardwareBuffer_describe(ahb, &mut desc);
    let est_size = estimate_ahb_allocation_size(&desc) as usize;
    let size = if est_size > 0 {
        if alloc_size == 0 {
            est_size
        } else {
            alloc_size.min(est_size)
        }
    } else {
        alloc_size
    };
    const AHARDWAREBUFFER_USAGE_CPU_READ_MASK: u64 = 0x0F;
    let has_cpu_read = (desc.usage & AHARDWAREBUFFER_USAGE_CPU_READ_MASK) != 0;
    let (strategy_lock_first, lock_usage) = ahb_lock_strategy(&desc);
    let prefer_lock_first = !prefer_dmabuf_first && strategy_lock_first;

    let try_lock = |usage: u64| -> Option<DeviceMemoryState> {
        let mut locked_planes = [crate::device::AhbLockedPlane::default(); 3];
        let mut locked_plane_count = 0u8;
        let mut vaddr: *mut c_void = core::ptr::null_mut();

        if is_ycbcr_ahb_format(desc.format) {
            let mut planes = AHardwareBufferPlanes::default();
            let rc = AHardwareBuffer_lockPlanes(ahb, usage, -1, core::ptr::null(), &mut planes);
            if rc == 0 {
                let cnt = (planes.plane_count as usize).min(3);
                let all_non_null = cnt > 0 && (0..cnt).all(|i| !planes.planes[i].data.is_null());
                if all_non_null {
                    for i in 0..cnt {
                        locked_planes[i] = crate::device::AhbLockedPlane {
                            ptr: planes.planes[i].data as *mut u8,
                            row_stride: planes.planes[i].row_stride,
                            pixel_stride: planes.planes[i].pixel_stride,
                        };
                    }
                    locked_plane_count = cnt as u8;
                    vaddr = planes.planes[0].data;
                } else {
                    let _ = AHardwareBuffer_unlock(ahb, core::ptr::null_mut());
                }
            }
        }
        if vaddr.is_null() {
            let rc = AHardwareBuffer_lock(ahb, usage, -1, core::ptr::null(), &mut vaddr);
            if rc == 0 && vaddr.is_null() {
                let _ = AHardwareBuffer_unlock(ahb, core::ptr::null_mut());
            }
            if rc != 0 || vaddr.is_null() {
                let mut planes = AHardwareBufferPlanes::default();
                let prc =
                    AHardwareBuffer_lockPlanes(ahb, usage, -1, core::ptr::null(), &mut planes);
                if prc == 0 {
                    let cnt = (planes.plane_count as usize).min(3);
                    let all_non_null =
                        cnt > 0 && (0..cnt).all(|i| !planes.planes[i].data.is_null());
                    if all_non_null {
                        for i in 0..cnt {
                            locked_planes[i] = crate::device::AhbLockedPlane {
                                ptr: planes.planes[i].data as *mut u8,
                                row_stride: planes.planes[i].row_stride,
                                pixel_stride: planes.planes[i].pixel_stride,
                            };
                        }
                        locked_plane_count = cnt as u8;
                        vaddr = planes.planes[0].data;
                    } else {
                        let _ = AHardwareBuffer_unlock(ahb, core::ptr::null_mut());
                    }
                }
            }
        }
        if vaddr.is_null() {
            return None;
        }
        // Expand lock_size to cover height-/page-aligned YUV chroma planes returned by
        // AHardwareBuffer_lockPlanes while rejecting non-contiguous VA gaps.
        let mut lock_size = size;
        if locked_plane_count > 0 && !locked_planes[0].ptr.is_null() {
            let base0 = locked_planes[0].ptr as usize;
            let max_rel = est_size
                .max(size)
                .saturating_mul(4)
                .saturating_add(16 * 1024 * 1024);
            let mut contiguous = true;
            for i in 0..locked_plane_count as usize {
                let p_addr = locked_planes[i].ptr as usize;
                let Some(span) = ahb_plane_byte_extent(
                    &desc,
                    i,
                    locked_planes[i].row_stride,
                    locked_planes[i].pixel_stride,
                ) else {
                    contiguous = false;
                    break;
                };
                if p_addr < base0 || (p_addr - base0) > max_rel {
                    contiguous = false;
                    break;
                }
                if let Some(end) = (p_addr - base0).checked_add(span) {
                    lock_size = lock_size.max(end);
                } else {
                    contiguous = false;
                    break;
                }
            }
            if !contiguous {
                let _ = AHardwareBuffer_unlock(ahb, core::ptr::null_mut());
                return None;
            }
        }
        AHardwareBuffer_acquire(ahb);
        Some(DeviceMemoryState::from_ahb_planes(
            vaddr as *mut u8,
            lock_size,
            ahb as *mut c_void,
            locked_planes,
            locked_plane_count,
            desc.format,
            desc.stride,
            true,
            None,
        ))
    };

    if prefer_lock_first {
        if let Some(mem) = try_lock(lock_usage) {
            return Some(mem);
        }
    }

    // Map underlying dma-buf FD with `PROT_READ | PROT_WRITE` (handles GPU-only buffers and
    // `GPU_FRAMEBUFFER | CPU_READ_*` readback targets without `CPU_WRITE`).
    let nh = AHardwareBuffer_getNativeHandle(ahb);
    if let Some(mut mem) = import_native_buffer_handle(nh, size) {
        let dmabuf_fd = mem.fd;
        if let Some(fd) = dmabuf_fd {
            dmabuf_sync_fd(fd, false);
        }
        AHardwareBuffer_acquire(ahb);
        mem.ahb = ahb as *mut c_void;
        mem.ahb_locked = false;
        mem.ahb_format = desc.format;
        mem.ahb_stride_pixels = desc.stride;
        mem.memory_object_id = ahb as u64;
        mem.is_uncached_external =
            desc.format != AHARDWAREBUFFER_FORMAT_BLOB && !is_ycbcr_ahb_format(desc.format);
        // For multi-planar YCbCr buffers (e.g. YV12 / NV12 / P010) imported via direct rw-
        // dma-buf mmap, probe `AHardwareBuffer_lockPlanes` briefly to capture gralloc's exact
        // per-plane byte offsets and strides (Y, Cb, Cr) and rebase them onto our writable
        // `mem.ptr` before unlocking.
        if is_ycbcr_ahb_format(desc.format) {
            let mut planes = AHardwareBufferPlanes::default();
            let probe_usage = if has_cpu_read {
                AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN
            } else {
                lock_usage
            };
            if AHardwareBuffer_lockPlanes(ahb, probe_usage, -1, core::ptr::null(), &mut planes) == 0
            {
                if planes.plane_count > 0 && !planes.planes[0].data.is_null() {
                    let base0 = planes.planes[0].data as usize;
                    let cnt = (planes.plane_count as usize).min(3);
                    let mut valid = true;
                    for i in 0..cnt {
                        if planes.planes[i].data.is_null() {
                            valid = false;
                            break;
                        }
                        let p_addr = planes.planes[i].data as usize;
                        let span = ahb_plane_byte_extent(
                            &desc,
                            i,
                            planes.planes[i].row_stride,
                            planes.planes[i].pixel_stride,
                        );
                        if p_addr < base0
                            || span.is_none_or(|sp| {
                                (p_addr - base0)
                                    .checked_add(sp)
                                    .is_none_or(|e| e > mem.size)
                            })
                        {
                            valid = false;
                            break;
                        }
                        mem.ahb_planes[i] = crate::device::AhbLockedPlane {
                            ptr: mem.ptr.add(p_addr - base0),
                            row_stride: planes.planes[i].row_stride,
                            pixel_stride: planes.planes[i].pixel_stride,
                        };
                    }
                    if valid {
                        mem.ahb_plane_count = cnt as u8;
                    } else {
                        mem.ahb_planes = [crate::device::AhbLockedPlane::default(); 3];
                        mem.ahb_plane_count = 0;
                    }
                }
                let _ = AHardwareBuffer_unlock(ahb, core::ptr::null_mut());
            }
        }
        return Some(mem);
    }

    // Last-resort fallback when direct dma-buf mmap is unavailable.
    if !prefer_lock_first && (has_cpu_read || prefer_dmabuf_first) {
        return try_lock(lock_usage);
    }
    None
}

/// Allocates a new exportable `AHardwareBuffer` (`BLOB` or dedicated image format) and wraps it
/// in a `DeviceMemoryState`.
#[cfg(target_os = "android")]
pub unsafe fn allocate_exportable_ahb_memory(
    width: u32,
    height: u32,
    layers: u32,
    vk_format: sys::VkFormat,
    usage: u64,
    alloc_size: usize,
) -> Option<DeviceMemoryState> {
    let is_image = width > 0 && height > 0 && vk_format != sys::VK_FORMAT_UNDEFINED;
    let desc = if is_image {
        AHardwareBufferDesc {
            width,
            height,
            layers: layers.max(1),
            format: vk_format_to_ahb_format(vk_format),
            usage: usage
                | AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN
                | AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN,
            stride: 0,
            rfu0: 0,
            rfu1: 0,
        }
    } else {
        let blob_w = u32::try_from(alloc_size.max(64)).ok()?;
        AHardwareBufferDesc {
            width: blob_w,
            height: 1,
            layers: 1,
            format: AHARDWAREBUFFER_FORMAT_BLOB,
            usage: AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER
                | AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN
                | AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN,
            stride: 0,
            rfu0: 0,
            rfu1: 0,
        }
    };
    let mut ahb: *mut AHardwareBuffer = core::ptr::null_mut();
    if AHardwareBuffer_allocate(&desc, &mut ahb) != 0 || ahb.is_null() {
        return None;
    }
    // Prefer rw dma-buf mmap + DMA_BUF_IOCTL_SYNC on exportable AHBs so exporting via
    // vkGetMemoryAndroidHardwareBufferANDROID does not hand out a permanently CPU-locked buffer.
    let mem = import_ahb_memory_inner(ahb, alloc_size, true);
    // `import_ahb_memory_inner` acquired its own reference; drop the initial ref from allocate().
    AHardwareBuffer_release(ahb);
    mem
}

/// Unlocks and releases an `AHardwareBuffer` owned by `DeviceMemoryState`.
#[cfg(target_os = "android")]
pub unsafe fn release_ahb_memory(ahb: *mut c_void) {
    if !ahb.is_null() {
        let ptr = ahb as *mut AHardwareBuffer;
        let _ = AHardwareBuffer_unlock(ptr, core::ptr::null_mut());
        AHardwareBuffer_release(ptr);
    }
}

/// Releases an `AHardwareBuffer` reference without unlocking (used for dma-buf mmap imports).
#[cfg(target_os = "android")]
pub unsafe fn release_ahb_ref_only(ahb: *mut c_void) {
    if !ahb.is_null() {
        AHardwareBuffer_release(ahb as *mut AHardwareBuffer);
    }
}

/// Resolves Android extension instance-level entrypoints (`vkCreateAndroidSurfaceKHR`).
pub unsafe fn lookup_android_instance_proc(name: &str) -> sys::PFN_vkVoidFunction {
    match name {
        "vkCreateAndroidSurfaceKHR" => {
            core::mem::transmute::<*const c_void, sys::PFN_vkVoidFunction>(
                vk_create_android_surface_khr as *const c_void,
            )
        }
        _ => None,
    }
}

/// Resolves Android extension device-level entrypoints (`VK_ANDROID_native_buffer`,
/// `VK_ANDROID_external_memory_android_hardware_buffer`).
pub unsafe fn lookup_android_device_proc(
    name: &str,
    has_ext: impl Fn(&str) -> bool,
) -> sys::PFN_vkVoidFunction {
    let anb = || has_ext(VK_ANDROID_NATIVE_BUFFER_EXTENSION_NAME) || has_ext("VK_KHR_swapchain");
    let ahb = || has_ext(VK_ANDROID_EXTERNAL_MEMORY_AHB_EXTENSION_NAME);
    match name {
        "vkGetSwapchainGrallocUsageANDROID" if anb() => {
            core::mem::transmute::<*const c_void, sys::PFN_vkVoidFunction>(
                vk_get_swapchain_gralloc_usage_android as *const c_void,
            )
        }
        "vkGetSwapchainGrallocUsage2ANDROID" if anb() => {
            core::mem::transmute::<*const c_void, sys::PFN_vkVoidFunction>(
                vk_get_swapchain_gralloc_usage2_android as *const c_void,
            )
        }
        "vkGetSwapchainGrallocUsage3ANDROID" if anb() => {
            core::mem::transmute::<*const c_void, sys::PFN_vkVoidFunction>(
                vk_get_swapchain_gralloc_usage3_android as *const c_void,
            )
        }
        "vkGetSwapchainGrallocUsage4ANDROID" if anb() => {
            core::mem::transmute::<*const c_void, sys::PFN_vkVoidFunction>(
                vk_get_swapchain_gralloc_usage4_android as *const c_void,
            )
        }
        "vkAcquireImageANDROID" if anb() => core::mem::transmute::<
            *const c_void,
            sys::PFN_vkVoidFunction,
        >(vk_acquire_image_android as *const c_void),
        "vkQueueSignalReleaseImageANDROID" if anb() => {
            core::mem::transmute::<*const c_void, sys::PFN_vkVoidFunction>(
                vk_queue_signal_release_image_android as *const c_void,
            )
        }
        "vkGetAndroidHardwareBufferPropertiesANDROID" if ahb() => {
            core::mem::transmute::<*const c_void, sys::PFN_vkVoidFunction>(
                vk_get_android_hardware_buffer_properties_android as *const c_void,
            )
        }
        "vkGetMemoryAndroidHardwareBufferANDROID" if ahb() => {
            core::mem::transmute::<*const c_void, sys::PFN_vkVoidFunction>(
                vk_get_memory_android_hardware_buffer_android as *const c_void,
            )
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hwvulkan_hal_abi_and_open_close_roundtrip() {
        // Verify exact 64-bit ABI layout matching `<hardware/hardware.h>` & `<hardware/hwvulkan.h>`.
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(core::mem::size_of::<HwModuleT>(), 248);
            assert_eq!(core::mem::size_of::<HwDeviceT>(), 120);
            assert_eq!(core::mem::size_of::<HwVulkanModuleT>(), 248);
            assert_eq!(core::mem::size_of::<HwVulkanDeviceT>(), 144);
        }
        assert_eq!(HARDWARE_MODULE_TAG, 0x4857_4D54);
        assert_eq!(HARDWARE_DEVICE_TAG, 0x4857_4454);
        assert_eq!(HWVULKAN_DISPATCH_MAGIC, sys::ICD_LOADER_MAGIC as usize);

        let module = make_hwvulkan_module();
        assert_eq!(module.common.tag, HARDWARE_MODULE_TAG);
        assert_eq!(
            module.common.module_api_version,
            HWVULKAN_MODULE_API_VERSION_0_1
        );
        assert_eq!(module.common.hal_api_version, HARDWARE_HAL_API_VERSION);

        let mut dev_ptr: *mut HwDeviceT = core::ptr::null_mut();
        unsafe {
            let open_fn = (*module.common.methods).open.unwrap();
            // Wrong device ID must fail with -ENOENT.
            assert_eq!(
                open_fn(&module.common, c"bad".as_ptr(), &mut dev_ptr),
                -libc::ENOENT
            );
            // Valid HWVULKAN_DEVICE_0 ("vk0") must succeed and populate all 3 Vulkan loader hooks.
            assert_eq!(open_fn(&module.common, c"vk0".as_ptr(), &mut dev_ptr), 0);
            assert!(!dev_ptr.is_null());
            let vk_dev = &*(dev_ptr as *const HwVulkanDeviceT);
            assert_eq!(vk_dev.common.tag, HARDWARE_DEVICE_TAG);
            assert_eq!(vk_dev.common.version, HWVULKAN_DEVICE_API_VERSION_0_1);
            assert!(vk_dev.enumerate_instance_extension_properties.is_some());
            assert!(vk_dev.create_instance.is_some());
            assert!(vk_dev.get_instance_proc_addr.is_some());
            let close_fn = vk_dev.common.close.unwrap();
            assert_eq!(close_fn(dev_ptr), 0);
        }
    }

    #[test]
    fn ahb_format_and_gralloc_usage_mappings() {
        assert_eq!(
            ahb_format_to_vk_format(AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM),
            sys::VK_FORMAT_R8G8B8A8_UNORM
        );
        assert_eq!(
            ahb_format_to_vk_format(AHARDWAREBUFFER_FORMAT_R16G16B16A16_FLOAT),
            sys::VK_FORMAT_R16G16B16A16_SFLOAT
        );
        assert_eq!(
            ahb_format_to_vk_format(AHARDWAREBUFFER_FORMAT_R10G10B10A2_UNORM),
            sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32
        );
        assert_eq!(
            ahb_format_to_vk_format(AHARDWAREBUFFER_FORMAT_Y8CB8CR8_420),
            sys::VK_FORMAT_UNDEFINED
        );
        assert_eq!(
            external_format_to_internal_vk_format(AHARDWAREBUFFER_FORMAT_Y8CB8CR8_420 as u64),
            sys::VK_FORMAT_G8_B8R8_2PLANE_420_UNORM
        );
        assert_eq!(
            vk_format_to_ahb_format(sys::VK_FORMAT_R8G8B8A8_SRGB),
            AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM
        );

        let desc = AHardwareBufferDesc {
            width: 1920,
            height: 1080,
            layers: 1,
            format: AHARDWAREBUFFER_FORMAT_Y8CB8CR8_420,
            usage: AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE,
            stride: 1920,
            rfu0: 0,
            rfu1: 0,
        };
        let mut resolve_props = VkAndroidHardwareBufferFormatResolvePropertiesANDROID {
            s_type:
                sys::VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_RESOLVE_PROPERTIES_ANDROID,
            p_next: core::ptr::null_mut(),
            color_attachment_format: sys::VK_FORMAT_UNDEFINED,
        };
        let mut fmt_props = VkAndroidHardwareBufferFormatPropertiesANDROID {
            s_type: sys::VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_ANDROID,
            p_next: (&mut resolve_props
                as *mut VkAndroidHardwareBufferFormatResolvePropertiesANDROID)
                as *mut c_void,
            format: sys::VK_FORMAT_R8G8B8A8_UNORM,
            external_format: 0,
            format_features: 0,
            sampler_ycbcr_conversion_components: sys::VkComponentMapping::default(),
            suggested_ycbcr_model: 0,
            suggested_ycbcr_range: 0,
            suggested_x_chroma_offset: 0,
            suggested_y_chroma_offset: 0,
        };
        let mut props = VkAndroidHardwareBufferPropertiesANDROID {
            s_type: sys::VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID,
            p_next: (&mut fmt_props as *mut VkAndroidHardwareBufferFormatPropertiesANDROID)
                as *mut c_void,
            allocation_size: 0,
            memory_type_bits: 0,
        };
        unsafe { fill_ahb_properties_from_desc(&desc, &mut props) };
        assert_eq!(props.allocation_size, (1920 * 1080 * 3 / 2 + 63) & !63);
        assert_eq!(props.memory_type_bits, 1);
        assert_eq!(fmt_props.format, sys::VK_FORMAT_UNDEFINED);
        assert_eq!(
            fmt_props.external_format,
            AHARDWAREBUFFER_FORMAT_Y8CB8CR8_420 as u64
        );
        assert_eq!(
            resolve_props.color_attachment_format,
            sys::VK_FORMAT_R8G8B8A8_UNORM
        );
        assert_ne!(
            fmt_props.format_features & sys::VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT,
            0,
            "external-format YCbCr AHBs must advertise COLOR_ATTACHMENT_BIT for VK_ANDROID_external_format_resolve"
        );
        assert_ne!(
            fmt_props.format_features
                & sys::VK_FORMAT_FEATURE_SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER_BIT,
            0
        );

        let (cons, prod) = gralloc2_usage_for_vk_image(
            sys::VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | sys::VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_SWAPCHAIN_IMAGE_USAGE_SHARED_BIT_ANDROID,
        );
        assert_ne!(cons & AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, 0);
        assert_ne!(prod & AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, 0);
        assert_ne!(prod & AHARDWAREBUFFER_USAGE_FRONT_BUFFER, 0);

        // Regression test: SurfaceFlinger readback / RegionSampling targets have
        // `GPU_FRAMEBUFFER | CPU_READ_*` without `CPU_WRITE_*`. Locking them read-only maps
        // `/dev/dri/renderD128` as `r--` and SIGSEGVs on rasterizer flush, so they MUST prefer
        // direct `dma-buf` `mmap(PROT_READ | PROT_WRITE)`.
        let sf_readback = AHardwareBufferDesc {
            width: 64,
            height: 64,
            layers: 1,
            format: AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM,
            usage: AHARDWAREBUFFER_USAGE_GPU_FRAMEBUFFER | AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN,
            stride: 64,
            rfu0: 0,
            rfu1: 0,
        };
        assert!(!ahb_lock_strategy(&sf_readback).0);

        // Writable CPU+GPU buffers still prefer `AHardwareBuffer_lock(CPU_READ | CPU_WRITE)`.
        let cpu_rw = AHardwareBufferDesc {
            usage: AHARDWAREBUFFER_USAGE_GPU_FRAMEBUFFER
                | AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN
                | AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN,
            ..sf_readback
        };
        let (prefer_rw, usage_rw) = ahb_lock_strategy(&cpu_rw);
        assert!(prefer_rw);
        assert_ne!(usage_rw & AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, 0);

        // Read-only multi-planar YCbCr textures prefer `lockPlanes` for per-plane strides.
        let yuv_ro = AHardwareBufferDesc {
            format: AHARDWAREBUFFER_FORMAT_Y8CB8CR8_420,
            usage: AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE | AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN,
            ..sf_readback
        };
        assert!(ahb_lock_strategy(&yuv_ro).0);
    }

    #[test]
    fn external_format_resolve_rgba8_to_nv12_roundtrip() {
        // Pure white (255,255,255) in ITU_NARROW BT.709 -> Y=235, Cb=128, Cr=128.
        let src = [255u8; 4 * 4 * 4]; // 4x4 RGBA8
        let mut dst_y = [0u8; 4 * 4];
        let mut dst_uv = [0u8; 4 * 2];
        unsafe {
            resolve_rgba8_to_nv12_ycbcr(
                src.as_ptr(),
                16,
                dst_y.as_mut_ptr(),
                4,
                dst_uv.as_mut_ptr(),
                4,
                4,
                4,
                sys::VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
                sys::VK_SAMPLER_YCBCR_RANGE_ITU_NARROW,
            );
        }
        assert!(dst_y.iter().all(|&y| y == 235));
        assert!(dst_uv.iter().all(|&c| c == 128));

        // Undersized destination plane buffer must return without writing out of bounds.
        let mut tiny_y = [0x5Au8; 4];
        let mut tiny_cb = [0x5Au8; 2];
        let mut tiny_cr = [0x5Au8; 2];
        unsafe {
            resolve_color_to_external_ycbcr_planes(
                src.as_ptr(),
                16,
                sys::VK_FORMAT_R8G8B8A8_UNORM,
                [
                    tiny_y.as_mut_ptr(),
                    tiny_cb.as_mut_ptr(),
                    tiny_cr.as_mut_ptr(),
                ],
                [tiny_y.len(), tiny_cb.len(), tiny_cr.len()],
                [4, 2, 2],
                [1, 1, 1],
                false,
                4,
                4,
                0,
                0,
                4,
                4,
            );
        }
        assert!(tiny_y.iter().all(|&b| b == 0x5A));
        assert!(tiny_cb.iter().all(|&b| b == 0x5A));
        assert!(tiny_cr.iter().all(|&b| b == 0x5A));

        // Exact-page-multiple NV12 (1920x1088) and P010 (3840x2160) Cr plane extent must
        // fit within the exact tightly packed dma-buf size without off-by-comp_bytes overflow.
        let nv12_1088 = AHardwareBufferDesc {
            width: 1920,
            height: 1088,
            layers: 1,
            format: AHARDWAREBUFFER_FORMAT_Y8CB8CR8_420,
            usage: 0,
            stride: 1920,
            rfu0: 0,
            rfu1: 0,
        };
        let nv12_total = 1920 * 1088 + 1920 * 544; // 3_133_440 = 765 * 4096
        let cr_off_nv12 = 1920 * 1088 + 1;
        let cr_span_nv12 = ahb_plane_byte_extent(&nv12_1088, 2, 1920, 2).unwrap();
        assert_eq!(cr_off_nv12 + cr_span_nv12, nv12_total);

        let p010_4k = AHardwareBufferDesc {
            width: 3840,
            height: 2160,
            layers: 1,
            format: AHARDWAREBUFFER_FORMAT_YCBCR_P010,
            usage: 0,
            stride: 3840,
            rfu0: 0,
            rfu1: 0,
        };
        let p010_total = 7680 * 2160 + 7680 * 1080; // 24_883_200 = 6075 * 4096
        let cr_off_p010 = 7680 * 2160 + 2;
        let cr_span_p010 = ahb_plane_byte_extent(&p010_4k, 2, 7680, 4).unwrap();
        assert_eq!(cr_off_p010 + cr_span_p010, p010_total);
    }
}
