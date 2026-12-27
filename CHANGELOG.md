# Changelog

All notable changes to **VROOOM** (**V**ulkan **R**ust **O**ut-**o**f-**O**rder **M**achine) are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) (`0.y.z` while pre-1.0).

## [Unreleased]

## [0.1.0] - 2026-12-27

First public release of VROOOM, a 64-bit pure-Rust (+ minimal C Wayland/XCB/Xlib WSI) software Vulkan 1.4 Installable Client Driver (`libvulkan_vrooom.so` on Linux, `vulkan.vrooom.so` on 64-bit Android).

### Highlights
- **Vulkan 1.4 Spec-Driven ICD (`vrooom-vk`, `vrooom-icd`)**: Khronos Loader <-> ICD v7 ABI with panic-safe FFI trampolines, 64-bit generational handles, pre-allocated object pools, direct-threaded command buffer replay (`vrooom-cmd`), 8K super-tile scheduler (`vrooom-sched`), and up to 64 GiB host heap / 16 GiB per-allocation cap (`VK_EXT_memory_budget`).
- **Cranelift Wide-Wave SIMD JIT (`vrooom-spirv`, `vrooom-jit`)**: Configurable logical wave widths (`W ∈ {4, 16, 64}`), variable compute subgroup sizes (`4/8/16/32/64` via `VK_EXT_subgroup_size_control`), SIMD integer dot products & ML ops, width-aware 8/16/32/64-bit `OpIAddCarry`/`OpISubBorrow`, `VK_KHR_shader_untyped_pointers` (with `OpCopyMemorySized`), `VK_KHR_buffer_device_address`, `VK_KHR_ray_query` / `VK_KHR_acceleration_structure`, `VK_KHR_pipeline_binary`, exact subnormal FP16 specialization-constant rounding, and shared multi-buffered W^X `JitArenaPool` with SHA-256 caching and epoch reclamation.
- **Portable SIMD Rasterizer, ROP & Textures (`vrooom-rast`, `vrooom-rop`, `vrooom-tex`)**: 100% portable `fearless_simd 1.4` runtime kernels (0 SIMD `core::arch` calls workspace-wide; x86-64 SSE2/SSE4.2/AVX2/AVX-512 and AArch64 NEON), watertight `i128` clipping & vertex snapping, 4× MSAA with programmable sample locations and fast-clear compression, conservative Hi-Z, `depthBounds`, `multiViewport` (16 viewports), `shaderOutputLayer`, Geometry Shaders, Transform Feedback, `VK_EXT_extended_dynamic_state3` (`depthClampEnable`, `polygonMode`), `VK_EXT_border_color_swizzle`, `VK_KHR_dynamic_rendering_local_read`, BC1–BC7 / ASTC LDR / ETC2 / YCbCr decoding, anisotropic LOD ratio parity in `OpImageQueryLod`, and 64 KiB read-only texture caching.
- **Desktop, Headless & Android WSI**: Wayland (`zwp_linux_dmabuf_v1` + `wl_shm`), X11 (`VK_KHR_xcb_surface` + `VK_KHR_xlib_surface`, `MIT-SHM` + `xcb_put_image`), `VK_EXT_headless_surface` (with optional pure-offscreen Linux build via `--no-default-features` removing all Wayland/XCB build and runtime dependencies), and Android 18 SP-HAL (`VK_ANDROID_native_buffer`, AHardwareBuffer, `sync_file`).
- **Hardening, Tracing & Fuzzing**: Pre-JIT structural SPIR-V validation (`validate_for_jit`) plus defense-in-depth JIT guards (`InterpolateAtOffset`, short stage-block `OpStore`, subgroup/image/ray-query operand checks), optional `--features hardened` runtime BDA/AS/texture/loop-fuel checks and fd-seal validation, optional `--features perfetto` `.pftrace`/`traced`/ATrace profiling with `VK_EXT_debug_utils` label forwarding, and a 5-target `cargo-fuzz` suite under `fuzz/`.

### Known Limitations
- **Khronos Conformance**: Not yet formally certified by Khronos; `VkPhysicalDeviceDriverProperties::conformanceVersion` and `VkPhysicalDeviceVulkan12Properties::conformanceVersion` strictly report `0.0.0.0` per Vulkan §4.1.
- **Unsupported Optional Features**: Tessellation shaders, `shaderFloat64`, sparse resources, `samplerFilterMinmax`, `textureCompressionASTC_HDR`, and smooth/stippled-smooth lines are not advertised.
- **Unadvertised Stub Extensions**: `VK_KHR_device_fault`, `VK_EXT_device_fault`, `VK_EXT_hdr_metadata`, and `VK_EXT_present_timing` are not advertised on desktop Linux (Android's `libvulkan` provides `VK_EXT_present_timing` on top of VROOOM's `VK_KHR_calibrated_timestamps`).
- **Very Large Shaders**: Shaders with 100K+ SPIR-V instructions can still incur high Cranelift compile-time RSS; block-local SSA lowering and `VkPipelineCache` codegen persistence are scheduled for `v0.2.0`.
- **MSRV**: Rust `1.96.0` (required by `cranelift-* 0.136`).
