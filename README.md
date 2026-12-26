# VROOOM — **V**ulkan **R**ust **O**ut-**o**f-**O**rder **M**achine

> *"No OOM in VROOOM."*

**VROOOM** is a 64-bit software Vulkan 1.4 Installable Client Driver (ICD) written in Rust (+ minimal C Wayland/XCB/Xlib WSI), powered by **Cranelift** for wide-wave SIMD shader & sampler JIT compilation, portable **`fearless_simd`** runtime kernels, and direct-threaded command buffer replay.

## Key Architectural Pillars

- **Spec-Driven Boilerplate**: Uses official Khronos submodules (`Vulkan-Headers`, `SPIRV-Headers`, `vulkan-object`, `Vulkan-Loader`, `Vulkan-Tools`) with `bindgen` + Khronos `BaseGenerator` (`VulkanObject`) to generate C-ABI bindings, ICD v7 dispatch tables, panic-safe trampolines, `vkCmd*` token opcodes, format tables, and SPIR-V grammar tables.
- **Bounded Allocation & Shared Multi-Buffered JIT Arena**: Pre-allocated generational object pools, lazy `StateRing` & demand-zero `TriangleSetupPool` slabs, 64B-aligned chained command token slabs, 512B bin blocks, 128B cache-line-padded lock-free rings, 64 GiB heap / 16 GiB allocation cap, and a shared per-device W^X `JitArenaPool` with SHA-256 content-addressed shader/sampler caching and epoch reclamation (routing OOM cleanly to `VK_ERROR_OUT_OF_HOST_MEMORY`).
- **Out-of-Order Multicore Scheduler**: Per-device Command Processor (CP) thread + fixed-size worker pool (`SuperTileScheduler` supporting up to 8K render targets, `ParallelGeomBatch`, dedicated `ComputeUnit`s with 64 KiB LDS) with adaptive backpressure ("join the party").
- **Configurable Wide-Wave SIMD & Variable Subgroups via Cranelift**: Logical wave widths (`W ∈ {4, 16, 64}` — 1 quad, 4×4 half-tile, or full 8×8 tile) lowered to 128-bit Cranelift `F32X4`/`I32X4` vectors, variable compute subgroup sizes (`4/8/16/32/64` via `VK_EXT_subgroup_size_control`), SIMD integer dot-product (`OpSDot`/`*AccSat`) & ML compute ops, `depthBounds`, 4× MSAA, `multiViewport` (16 viewports), Geometry Shaders, Transform Feedback, BC1–BC7/ASTC/ETC2/YCbCr, `VK_EXT_memory_budget`, and `VK_KHR_ray_query` / `VK_KHR_acceleration_structure`.
- **Desktop & Android WSI**: Wayland (`VK_KHR_wayland_surface`, `zwp_linux_dmabuf_v1` + `wl_shm` fallback), X11 (`VK_KHR_xcb_surface` & `VK_KHR_xlib_surface`, `MIT-SHM` + `xcb_put_image`), `VK_EXT_headless_surface` for CI/CTS, and Android 18 SP-HAL (`vulkan.vrooom.so`).
- **Optional Cargo Features**: `--features hardened` (best-effort runtime BDA/AS/texture/loop-fuel bounds and validation checks), `--features perfetto` (standalone `.pftrace`, `traced` ProducerPort IPC, `VK_EXT_debug_utils` label/marker forwarding, and Android ATrace), and `--features workload-hist` (texture/ROP profiling histograms).

See [docs/DESIGN.md](docs/DESIGN.md) for the full architecture, [AGENTS.md](AGENTS.md) for the 9-crate module map and invariants, or explore the interactive 3D [**VROOOM Explainer for Humans**](docs/explainer/index.html) (`docs/explainer/index.html` — built with Three.js, light/dark themes, and live GPU pipeline animations).

## Quick Start (Linux Host)

Pre-generated Vulkan 1.4 / SPIR-V bindings are checked into the repo, so you do **not** need git submodules just to build and test VROOOM.

### Prerequisites
- Rust toolchain (`cargo`, `rustc`)
- `clang`, `wayland-scanner`, `wayland-protocols`, `libwayland-dev`, `libxcb1-dev`, `libxcb-shm0-dev`
- For E2E tests / inspection: `libvulkan-dev`, `vulkan-tools` (`vulkaninfo`), `glslang-tools` (`glslangValidator`)

### 1. Build the Release ICD & Run Unit Tests
```bash
cargo build --workspace --release
cargo test --workspace --release
```

### 2. Generate the ICD Manifest & Verify with `vulkaninfo`
```bash
sed -e "s|@LIBRARY_PATH@|$PWD/target/release/libvulkan_vrooom.so|g" \
    -e "s|@API_VERSION@|1.4.369|g" \
    vrooom_icd.json.in > vrooom_icd_release.json

VK_DRIVER_FILES=$PWD/vrooom_icd_release.json vulkaninfo --summary
```

### 3. Run Local C E2E Test Suite
```bash
./scripts/run_vk_tests.sh --driver vrooom --suite local
# Optional: test all three wave widths (4, 16, 64) or compare with Lavapipe:
./scripts/run_vk_tests.sh --driver both --suite local --wave-width 64
```

### 4. Android Build & Standalone Smoke Test
See [docs/ANDROID.md](docs/ANDROID.md) for AOSP `Android.bp` integration, Vulkan HAL (`vulkan.vrooom.so`) setup, and running `vrooom_android_smoke` on an Android device.

### Optional: Regenerate Spec-Driven Bindings
Requires `--recursive` submodules (`Vulkan-Headers`, `SPIRV-Headers`, `vulkan-object`) and `bindgen`:
```bash
./scripts/codegen.sh
```

## Contributing & Security

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines and [SECURITY.md](SECURITY.md) for vulnerability reporting.

Eligibility for the [Google Open Source Software Vulnerability Rewards Program](https://bughunters.google.com/open-source-security) is determined by the [Google Open Source Software Vulnerability Reward Program Rules](https://bughunters.google.com/about/rules/open-source/google-open-source-software-vulnerability-reward-program-rules).

## License

VROOOM is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.

This is an experimental project and not an officially supported Google product.
