# VROOOM Android Vulkan 1.4 HAL & Platform Guide

## Overview

VROOOM ships as an Android vendor Vulkan 1.4 SP-HAL (`vulkan.vrooom.so`,
installed to `/vendor/lib64/hw/vulkan.vrooom.so`) targeting compliance with:

- **Vulkan 1.4** mandatory features & limits (`VkConformanceVersion = 0.0.0.0` until formal CTS certification; `compile_multilib: "64"` 64-bit only)
- **`VP_ANDROID_baseline_2022`** & **`VP_ANDROID_vulkan_profile_2025`**
- **`VP_ANDROID_15_minimums`** & **`VP_ANDROID_16_minimums`**
- **`VP_ANDROID_17_requirements`** & **`VP_ANDROID_18_requirements`**

## HAL & SP-HAL Integration (`hwvulkan.h`)

`crates/vrooom-icd/src/android.rs` exports the `libhardware` `HMI` (`HAL_MODULE_INFO_SYM`)
symbol when built for `target_os = "android"`:

- `HMI.common.tag = HARDWARE_MODULE_TAG` (`'HWMT'`)
- `HMI.common.id = "vulkan"` (`HWVULKAN_HARDWARE_MODULE_ID`)
- `HMI.common.methods->open(..., "vk0", ...)` allocates a `hwvulkan_device_t` wired to
  VROOOM's `vkEnumerateInstanceExtensionProperties`, `vkCreateInstance`, and
  `vk_icdGetInstanceProcAddr` (all dispatchable handles begin with `HWVULKAN_DISPATCH_MAGIC = 0x01CDC0DE`).
- Also exports `vk_icdGetInstanceProcAddr`, `vk_icdNegotiateLoaderICDInterfaceVersion`, and
  `vk_icdGetPhysicalDeviceProcAddr` (restricted via `android/vulkan.vrooom.map.txt`) so
  Android's bare-ICD loader path (`LoadBareIcd`) also works.
- Built via `rust_ffi_static` (`prefer_rlib: true`) wrapped in `cc_library_shared` (`stl: "none"`),
  so Rust `libstd`, Cranelift, and all VROOOM crates are statically linked into `vulkan.vrooom.so`.
  Its only dynamic dependencies are Bionic/LL-NDK libraries (`libc`, `libm`, `libdl`, `liblog`,
  `libnativewindow`) — no extra vendor shared libraries need `same_process_hal_file` labels.

### Generic AOSP Product Integration

1. **Product makefile** (e.g., `device/<vendor>/<board>/device.mk`):
   ```makefile
   USE_VROOOM ?= false
   ifeq ($(USE_VROOOM),true)
       PRODUCT_PACKAGES += vulkan.vrooom
       PRODUCT_VENDOR_PROPERTIES += ro.hardware.vulkan=vrooom
       # VROOOM (Cranelift) JIT-compiles shaders, so processes loading the
       # Vulkan SP-HAL need execmem (same dev-only setting used by software rasterizers).
       PRODUCT_REQUIRES_INSECURE_EXECMEM_FOR_SW_RASTERIZER := true
   endif
   ```
2. **SELinux `file_contexts`**:
   ```text
   /vendor/lib(64)?/hw/vulkan\.vrooom\.so      u:object_r:same_process_hal_file:s0
   ```
3. Ensure no vendor `.rc` script unconditionally overrides `ro.hardware.vulkan` at boot
   (use `PRODUCT_VENDOR_PROPERTIES += ro.hardware.vulkan?=<default>`).

## Android Platform Extensions & Kernel Interop

| Component | Details |
|---|---|
| `VK_ANDROID_native_buffer` (v10) | `vkGetSwapchainGrallocUsage{,2,3,4}ANDROID` (requesting CPU read/write + GPU framebuffer/texture gralloc flags), `vkAcquireImageANDROID` (waits & closes incoming `sync_file` FD + `DMA_BUF_IOCTL_SYNC` start), `vkQueueSignalReleaseImageANDROID` (drains queue, flushes non-coherent ARM64 DMA-BUF via `DMA_BUF_IOCTL_SYNC` end, returns `-1`), `VkNativeBufferANDROID` stride/FD import in `vkCreateImage` & `vkBindImageMemory2`, `VkPhysicalDevicePresentationPropertiesANDROID` (`sharedImage = VK_TRUE`). Android's `libvulkan.so` maps `VK_ANDROID_native_buffer` to `VK_KHR_swapchain` and owns WSI surface extensions, so VROOOM omits duplicate WSI extension names on `target_os = "android"`. |
| `VK_ANDROID_external_memory_android_hardware_buffer` (v5) | `vkGetAndroidHardwareBufferPropertiesANDROID`, `vkGetMemoryAndroidHardwareBufferANDROID`, `AHardwareBuffer_lock`/`lockPlanes` import & `AHardwareBuffer_allocate` export in `vkAllocateMemory`, `VkAndroidHardwareBufferUsageANDROID`, `VkExternalFormatANDROID`. |
| `VK_ANDROID_external_format_resolve` (v1) | `VkPhysicalDeviceExternalFormatResolveFeaturesANDROID` (`VK_TRUE`), `VkPhysicalDeviceExternalFormatResolvePropertiesANDROID` (midpoint chroma, `nullColorAttachmentWithExternalFormatResolve = VK_FALSE`), `VkAndroidHardwareBufferFormatResolvePropertiesANDROID` (`VK_FORMAT_R8G8B8A8_UNORM`), and `VK_RESOLVE_MODE_EXTERNAL_FORMAT_DOWNSAMPLE_ANDROID` RGBA8 → NV12 2×2 chroma downsample resolver. |
| Kernel `sync_file` (`crates/vrooom-icd/src/sync_file.rs`) | `<linux/sync_file.h>` UAPI ioctls (`SYNC_IOC_MERGE`, `SYNC_IOC_FILE_INFO`, `SYNC_IOC_SET_DEADLINE`) + `EINTR`-safe `poll(2)` waiting. |
| 16KB Page Size (`TARGET_BOOTS_16K`) | Runtime `sysconf(_SC_PAGESIZE)` alignment in `DeviceMemoryState`, `FenceState`, `SemaphoreState`, and WSI mappings; `cc_library_shared` applies 16KB ELF segment alignment automatically. |

## Building & Standalone Smoke Testing in AOSP

Place VROOOM under `external/vrooom` in an AOSP tree (providing the Cranelift crates
and `libfearless_simd_vrooom` referenced in `Android.bp`), then build the HAL and standalone test targets via Soong:

```bash
m vulkan.vrooom vrooom_android_smoke \
  vrooom_vk_test vrooom_spirv_test vrooom_sched_test vrooom_cmd_test \
  vrooom_rast_test vrooom_rop_test vrooom_tex_test vrooom_jit_test vrooom_icd_test
```

Push and run `vrooom_android_smoke` on any 64-bit Android device over ADB without
modifying `/vendor`:

```bash
adb push "$ANDROID_PRODUCT_OUT/vendor/lib64/hw/vulkan.vrooom.so" /data/local/tmp/
adb push "$ANDROID_PRODUCT_OUT/system/bin/vrooom_android_smoke" /data/local/tmp/
adb shell /data/local/tmp/vrooom_android_smoke
```

`vrooom_android_smoke` loads `/data/local/tmp/vulkan.vrooom.so` directly via `dlopen` and
validates:
1. `HMI` HAL ABI & Vulkan 1.4 physical device / extensions
2. AArch64 Cranelift compute JIT (`W^X` + icache coherence) & SSBO dispatch
3. AArch64 NEON graphics rasterizer + VS/FS JIT + pixel readback
4. Android `AHardwareBuffer` + `VK_ANDROID_native_buffer` + `VK_KHR_external_fence_fd` interop

### Tips for Running Full Android UI on a Software Vulkan Driver

When bringing up a full Android UI on a `userdebug` device with a software Vulkan driver:
- Disable expensive multi-tap window blurs:
  ```bash
  adb shell settings put global disable_window_blurs 1
  adb shell setprop persist.sys.sf.disable_blurs 1
  ```
- Increase ANR/watchdog timeouts before restarting the UI (`stop && start`):
  ```bash
  adb shell setprop ro.hw_timeout_multiplier 100
  ```
- For testing compute/ML or OpenCL-over-Vulkan workloads that skip `VK_PHYSICAL_DEVICE_TYPE_CPU`
  adapters, set `VROOOM_DEVICE_TYPE=integrated` (or `discrete`, `virtual`, `other`; default `cpu`)
  in the test process environment.

## CPU / SIMD Baseline

Matches `docs/DESIGN.md` (`fearless_simd 1.4` across `vrooom-rop`, `vrooom-tex`, and `vrooom-rast`):
- **`aarch64-linux-android`**: 64-bit ARMv8.0-A baseline (`compile_multilib: "64"`, `use_colocated_libcalls=false` for 64-bit ASLR). Cranelift emits portable 128-bit NEON SIMD for shaders, and all hot runtime kernels (`vrooom-tex`, `vrooom-rop`, `vrooom-rast`) run native ARMv8.0-A NEON with zero runtime dispatch overhead.
- **`x86_64-linux-android`**: SSE2 baseline with runtime SSE4.2 / AVX2+FMA / AVX-512 dispatch via `fearless_simd`.
