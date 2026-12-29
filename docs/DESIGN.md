# VROOOM — Architecture & Design Document

> **VROOOM**: **V**ulkan **R**ust **O**ut-**o**f-**O**rder **M**achine *(Subtitle: "No OOM in VROOOM")*
- **Repository:** `https://github.com/google/vrooom`
> **Status:** `v0.1.x` Post-Release Development (Hardened Vulkan 1.4 Implementation, Portable `fearless_simd`)
> **Target:** Pure-Rust (+ optional C Wayland/XCB/Xlib WSI, or pure-Rust `--no-default-features` headless Linux) 64-bit Software Vulkan 1.4 Installable Client Driver (ICD) with Cranelift Wide-Wave SIMD Shader & Sampler JIT and Portable `fearless_simd` Runtime Kernels

---

## 1. Goals & Core Design Principles

1. **Real Spec-Driven Vulkan 1.4 ICD**: Implements the Khronos Vulkan Loader ↔ ICD v7 ABI (`libvulkan_vrooom.so` + `vrooom_icd.json`) on Linux and the AOSP `hwvulkan.h` SP-HAL (`vulkan.vrooom.so`) on 64-bit Android so unmodified Vulkan 1.0–1.4 workloads (`vulkaninfo`, `vkcube`, `vkQuake`, Chromium/ANGLE, Skia/SurfaceFlinger, `VK-GL-CTS`, `Vulkan-Samples`) run via `VK_DRIVER_FILES` or `ro.hardware.vulkan=vrooom`.
   - **Spec Honesty**: Until formal Khronos CTS certification is completed, `VkPhysicalDeviceDriverProperties::conformanceVersion` and `VkPhysicalDeviceVulkan12Properties::conformanceVersion` report `0.0.0.0` per Vulkan §4.1.
   - **64-bit Only**: `vrooom-vk` enforces `#[cfg(target_pointer_width = "64")]` at compile time (`Android.bp` specifies `compile_multilib: "64"`).
2. **Bounded Steady-State Allocation & Explicit OOM Routing**:
   - Hot-path execution uses pre-allocated fixed-size generational object pools (`SlotPool` with FIFO free queue and fallible `try_insert`), lazy `StateRing` & demand-zero `TriangleSetupPool` slabs, 64-byte-aligned chained command token slabs (`TokenChunk` with fallible `try_new_with_dispatch` and `oom_or_overflow` propagation to `vkEndCommandBuffer`), 512-byte zero-paged `BinBlockPool` slabs (`BIN_BLOCK_POOL_CAP = 65536`), and 128-byte cache-line-padded bounded lock-free ring buffers (`BoundedRing`, `MagazineIndexPool`).
   - Device memory advertises up to a 64 GiB host heap with up to a 16 GiB per-allocation cap (`host_max_allocation_size()`), and host allocation failures (JIT slab `mmap`, shader/sampler compile OOM, command buffer slab overflow, descriptor/memory/swapchain pool exhaustion) return `VK_ERROR_OUT_OF_HOST_MEMORY` rather than panicking or aborting.
3. **Out-of-Order Multicore Execution with Adaptive Backpressure**:
   - Dedicated Command Processor (CP) thread per `VkDevice` consuming a per-queue FIFO submission ring with strict completion ordering (`submit_seq` contiguous watermark + `completed_epoch`).
   - Fixed-size worker pool (`1..=255` workers) serving Parallel Geometry (`ParallelGeomBatch`), Super-Tile Rasterization + Fragment Shading + ROP (`SuperTileScheduler`), Dedicated Compute Units (`ComputeUnit`), and Parallel Transfers (`ParallelTransferBatch`).
   - **Adaptive Role-Switching ("Join the Party")**: When tile/bin pools or backend queues reach high-water pressure, workers prioritize draining tiles/backend work before accepting new upstream geometry, preventing deadlock without unbounded queues.
4. **Shared Multi-Buffered Cranelift JIT Arena (`JitArenaPool`)**:
   - **Shaders & Specialized Samplers**: SPIR-V stages (Compute, Vertex, Geometry, Fragment) and specialized texture sampler helpers are compiled via Cranelift (`cranelift-*` 0.136) into a **shared per-device `JitArenaPool`** using segregated W^X `mmap` slabs (`Executable`, `ReadOnly`, `Writable`) rather than leaking a `JITModule` per shader.
   - **SHA-256 Content-Addressed Caching**: Compiled shaders are deduplicated by FIPS 180-4 SHA-256 over `(stage, SPIR-V words, entry point, specialization constants, binding remap, ISA config)`. `JITModule` metadata is dropped immediately after relocating bytes into an arena slab and issuing an `Arc`-refcounted `JitCodeLease`.
   - **Double-Buffered Quiescent Epoch Reclamation**: Standby slabs rotate cleanly once all referencing leases drop and CP quiescence advances the retirement epoch (plus explicit AArch64 icache flush + `membarrier(MEMBARRIER_CMD_PRIVATE_EXPEDITED)`).
5. **Direct-Threaded Command Buffer Replay**:
   - `vkCmd*` recording emits 64-byte-aligned packets in `TokenChunk` slabs paired with pre-resolved handler function pointers (`CmdFnPtr`), executing repeated command buffers via bounded direct-threaded tail dispatch (`run_threaded`) with secondary CB recursion depth bounded (`MAX_EXEC_DEPTH = 8`).
6. **Wayland, XCB, Xlib, Headless & Android WSI**:
   - Linux desktop: Wayland (`VK_KHR_wayland_surface`, `zwp_linux_dmabuf_v1` with `DMA_BUF_IOCTL_SYNC` coherency + `wl_shm` fallback), X11 (`VK_KHR_xcb_surface` & `VK_KHR_xlib_surface`, `MIT-SHM` + `xcb_put_image` fallback with FP16→BGRA8 presentation), and `VK_EXT_headless_surface`.
   - Android: `VK_ANDROID_native_buffer` (v10), `VK_ANDROID_external_memory_android_hardware_buffer` (v5), `VK_ANDROID_external_format_resolve` (v1), and kernel `sync_file` interop (`SYNC_IOC_MERGE`, `SYNC_IOC_FILE_INFO`, `SYNC_IOC_SET_DEADLINE`).
7. **9-Crate Modular Architecture**:
   - `vrooom-vk`, `vrooom-spirv`, `vrooom-sched`, `vrooom-cmd`, `vrooom-rast`, `vrooom-rop` (zero Cranelift/WSI/`libc`), `vrooom-tex` (zero Cranelift/WSI), `vrooom-jit` (`compiler/` submodules), and `vrooom-icd` (`entry/`, `device/`, `graphics/` submodules). See `AGENTS.md` for the full crate & module map.

---

## 2. Vulkan Loader ↔ ICD Interface & Panic Firewall

- **ICD v7 Entry Points (`crates/vrooom-icd/src/lib.rs`)**:
  - `vk_icdNegotiateLoaderICDInterfaceVersion` (rejects version `0`, negotiates up to v7), `vk_icdGetInstanceProcAddr`, `vk_icdGetPhysicalDeviceProcAddr`, `vkGetDeviceProcAddr`.
- **Dispatchable Handles** (`VkInstance`, `VkPhysicalDevice`, `VkDevice`, `VkQueue`, `VkCommandBuffer`): Pinned `#[repr(C)]` structs whose first word is `VK_LOADER_DATA` initialized to `ICD_LOADER_MAGIC` (`0x01CDC0DE`).
- **Non-Dispatchable Handles**: 64-bit generational handles `(gen: 24b | kind: 8b | slot: 32b)` backed by per-device FIFO `SlotPool`s (`0 == VK_NULL_HANDLE`).
- **Panic Firewall**: All generated `extern "system" fn` trampolines, manual `vk_icd*` exports, Android `HMI` / HAL entry points, and worker job/tile closures wrap execution in `std::panic::catch_unwind` so Rust panics never unwind across C FFI boundaries or kill worker threads silently.

---

## 3. Spec-Driven Codegen (`scripts/`)

- `bindgen` on `scripts/wrapper.h` (`third_party/Vulkan-Headers/include/vulkan/{vulkan.h,vk_icd.h}`) → `crates/vrooom-vk/src/generated/sys.rs`.
- `scripts/gen_vk.py` subclassing `third_party/vulkan-object`'s `BaseGenerator` on `vk.xml` → `dispatch.rs`, `cmd_opcodes.rs`, `formats.rs`, `extensions.rs`, `handles.rs`.
- `scripts/gen_spirv.py` on `SPIRV-Headers` unified JSON grammars → `crates/vrooom-spirv/src/generated/grammar.rs`.

---

## 4. Pipeline, Memory Hierarchy & Multicore Scheduler

```
vkCmd* → TokenChunk (64B-aligned slabs, direct-threaded CmdFnPtr) → vkQueueSubmit
  → Per-Device CP Thread (strict per-queue FIFO + timeline/binary/fence wait queue)
    ├─► ParallelGeomBatch (VS/GS W-wide + 18-vert Clip/Cull + per-shard 8K super-tile bucketing)
    │     └─► BinBlockPool (512B blocks, 63 tri indices/block) → SuperTileScheduler (S32 or S64)
    │           └─► Exclusive Super-Tile Owner Worker (32×32 or 64×64):
    │                 ├─► SuperTileCache (L1 local + ScreenTileQuarterPool + SharedCachePool)
    │                 ├─► Coarse & Per-8×8-Tile Hi-Z (conservative (-inf,+inf) zero-paged)
    │                 ├─► Monomorphized 1× / 4× MSAA Rasterizer (i128 det, 8-bit subpixel)
    │                 ├─► Early-Z → Pull-Model FS Wave (W ∈ {4,16,64}) → Late DS → Wave ROP
    │                 └─► Direct-from-Cache 4× MSAA Resolve / Fast-Clear Plane Resolve
    ├─► ComputeUnit Array (per-worker 64 KiB LDS + 2 MiB coroutine spill slab)
    └─► ParallelTransferBatch (band-split clears, blits, copies, MSAA resolves)
```

### 4.1 8K Super-Tile Scheduler (`crates/vrooom-sched/src/tile_sched.rs`)
- Supports up to **8192 × 8192** render targets (`MAX_TILES = 1,048,576` 8×8 tiles; `MAX_SUPER_TILES = 16,384` at `S64` or `65,536` at `S32`, configurable via `VROOOM_SUPER_TILE=32|64`, default `32`).
- Wait-free singly-linked intrusive FIFO queues per super-tile (`128 B` `CachePadded` headers) with a self-healing lock-free 2-tier bitmask tree (`L0`/`L1`/`L2`).
- **Exclusive Super-Tile Ownership**: At most one worker owns a super-tile at any moment (`ReleaseGuard` guarantees release even across unwind), eliminating locks/atomics inside tile caches, `HiZTable`, `MsaaPackedTable`, and `FastClearPlane`.
- **Stall Recovery**: If `BinBlockPool` (`65,536` blocks) nears exhaustion on huge draws, the CP thread drains in-flight super-tiles mid-draw and recycles magazines cleanly.

### 4.2 Tile & Shared Cache Hierarchy (`graphics/tile_cache.rs`, `vrooom-rop`, `vrooom-tex/src/shared_cache.rs`)
- **`SuperTileCache` + Unified 4-Quarter Planner**: Allocates 1, 2, or 4 quarters (`256 B / 512 B / 1024 B` per 8×8 tile) across up to 8 MRTs and depth/stencil (`1×` and `4× MSAA`), persisting hot super-tiles across draws via `ScreenTileQuarterPool` (`VROOOM_SCREEN_TILE_CACHE_MB`, default `64` MiB).
- **`SharedCachePool` (`crates/vrooom-tex/src/shared_cache.rs`)**: Global 64 KiB chunk pool (`VROOOM_SHARED_CACHE_MB`, default `64` MiB, max `256` MiB) serving both overflow render-target tiles and **uncached read-only texture caching** (e.g., ARM64/Android gralloc DMA-BUF textures). Texture cache tags are 64-byte aligned, keyed on full `(64-bit gen, base_va, tile_xy, bpp, src_stride, img_wh)`, use zero-atomic hit fast paths, and protect active pins with `TAG_EVICTING` CAS before `MADV_DONTNEED` reclamation (`discard_idle_textures`).
- **Fast-Clear & MSAA Packed Compression**: `FastClearPlane` defers full-tile clears until first touch or pass end; fallback direct-framebuffer writes materialize pending super-tiles immediately via `FastClearPlane::resolve_supertile` and clear `MsaaPackedTable` bits. 4× MSAA `TileMsaa4` / `TileMsaa4S8` keeps fully covered opaque pixels single-sample packed (`s0`) and resolves directly from cache.

### 4.3 Memory-Ordering Contracts & Lock Hierarchy
- **Worker & CP Sleep / Wake Dekker Protocol**: Workers increment `sleeping_workers` (`SeqCst`), execute `fence(SeqCst)`, and re-verify all ring `approx_len()` + `has_ready_tiles()` before waiting on `wake_cv`. Producers enqueue (`Release`), execute `fence(SeqCst)`, and inspect `sleeping_workers` (`SeqCst`) before notifying `wake_cv` — mathematically eliminating lost wakeups on ARM64 / weak memory models. The CP thread (`cp_sleeping`) and idle waiters (`idle_waiters` in `wait_until_seq` / `device_wait_idle`) enforce the same `SeqCst` + `fence(SeqCst)` Dekker protocol and guard against `shutdown`.
- **Lock Ordering (Strict Hierarchy — Never Invert)**:
  1. `CommandQueue` / `CpShared::queue_lock` (submission intake)
  2. `DevicePools::*` individual pool mutexes (never hold two pool locks in conflicting order; `desc_sets` / `images` / `buffers` / `memories` are acquired leaf-only)
  3. `JitArenaPool` internal mutex (released *before* compiling shaders/samplers; never held across Cranelift codegen)
  4. `WakeNotify` / `FenceState` / `SemaphoreState` condvar mutexes (leaf locks only)
- **Descriptors, Bindless & `VK_EXT_descriptor_buffer`**: Descriptor bindings use compact pure-POD `DescriptorImageBinding` (128 B), `DescriptorSamplerBinding` (64 B), and `DescriptorBufferBinding` (16 B) layouts backed by a static `CODEC_TABLE` (zero function pointers in descriptor memory). Traditional sets scale to 1M slots per resource plane via 2-level 256-slot paged Copy-on-Write storage (`DescriptorSetExt`) with O(1) Page-0 dynamic buffers, lock-free compute slot reuse, lazy CoW `inline_ubo` (`Option<Arc<[u8; 1024]>>`), and uniformity-aware bindless JIT + portable `fearless_simd` dynamic quad/wave texture dispatch. `VK_EXT_mutable_descriptor_type` (including `HOST_ONLY_POOL_BIT_EXT`) and `VK_EXT_descriptor_buffer` (Option-A pipeline-flag specialized JIT, `bufferlessPushDescriptors = VK_TRUE`, driver-owned embedded/layout immutable samplers, `*2EXT` maintenance6 commands, and TOCTOU-safe atomic stack-copy sanitization under `--features hardened`) reuse the same pure-POD ABI.

---

## 5. Wide-Wave SIMD JIT, Geometry, MSAA, Textures & Ray Tracing

### 5.1 Configurable Wide-Wave SIMD (`W ∈ {4, 16, 64}`), Variable Compute Subgroups & Cranelift Compiler (`vrooom-jit`)
- Logical wave width `W` (`VROOOM_WAVE_WIDTH`, default `64`) lowers to `W/4` 128-bit Cranelift `F32X4`/`I32X4` strips so every 4-lane strip is a 2×2 pixel quad and default Vulkan subgroup (`subgroupSize = 4`).
- **Variable Compute Subgroup Sizes (`VK_EXT_subgroup_size_control`)**: Compute pipelines support `minSubgroupSize = 4`, `maxSubgroupSize = 64` (`4 | 8 | 16 | 32 | 64`), `maxComputeWorkgroupSubgroups = 256`, `requiredSubgroupSize`, `ALLOW_VARYING_SUBGROUP_SIZE_BIT` (optionally tuned via `VROOOM_VARYING_SUBGROUP_SIZE`), and `REQUIRE_FULL_SUBGROUPS_BIT`, executing via Tier 2a (`!has_cross_strip_subgroup_ops`, strip-local zero-yield execution) or Tier 2b (`has_cross_strip_subgroup_ops`, scratch-backed cross-strip reductions with synchronized structured loops).
- **ML & Compute SIMD Lowering**: Pure-Cranelift SIMD `OpSDot`/`OpUDot`/`OpSUDot` and saturating `*AccSat`, `<= 4 ULP` SIMD `tanh`, const `OpBitField{U,S}Extract`, SIMD `OpBitcast` pack/unpack, const shifts & pow2 `UDiv`/`UMod`, coalesced vector SSBO/LDS/UBO loads, 1D `[N,1,1]` compute IDs, FP16 sNaN-preserving conversion + `RoundingModeRTE`/`DenormPreserve` float controls, and 1-workgroup inline CP dispatch.
- **SPIR-V Correctness**: Full 64-bit `OpSwitch` decoding, safe integer division (`INT_MIN / -1` and div-by-zero guarded against `SIGFPE`), true floor-modulus `OpSMod`, two-phase snapshot/commit `OpPhi` edge copies (handling cyclic swaps), `fs_killed_mask_var` preserving helper & demoted lanes across `OpFunctionCall`, `OpVectorShuffle` `undef` (`0xFFFF_FFFF`) handling, `OpControlBarrier` workgroup-only coroutine lowering (`subgroupBarrier()` stays inline without yielding), heterogeneous `OpCompositeInsert`, and `EarlyFragmentTests` execution mode tracking.
- **Pull-Model Fragment Interpolation & Watertight Clipping**: `vrooom-rast` uses `i128` edge/determinant math (overflow-free up to ±32,000 px), safe 18-vertex clipping (`MAX_CLIP_POLY_VERTS = 18` for 6 frustum + 8 `ClipDistance` planes) with viewport projection and fixed-point snapping matched bit-identically between clipped and unclipped triangles so shared edges remain watertight, preserving `Flat` provoking-vertex attributes and `NoPerspective` screen-space interpolation (`s = t * nxt.w / dst.w`), `PostTransformCache` + SOA vertex pretransform (`pretransform_wave_soa`), portable `fearless_simd` perspective varying pre-evaluation (`wave_interp.rs`, backing `FastPerspNoDepth`), and `TriangleSetup::is_line` gating line stipple strictly to lines.
- **Geometry Shaders, Multi-Viewport & Transform Feedback**: Full GS invocations, adjacency topologies, layered/multiview rendering, **`multiViewport`** (up to 16 viewports/scissors + `shaderOutputViewportIndex`), **`shaderOutputLayer`** (VS/GS `gl_Layer` selects the framebuffer array layer; out-of-range layers are discarded), multi-stream rasterization (`rasterization_stream`), and `VK_EXT_transform_feedback`.

### 5.2 4× MSAA, ROP, Depth/Stencil, Depth Bounds & Hi-Z (`crates/vrooom-rop`)
- **4× MSAA**: Monomorphized `MSAA = false | true` rasterizer (`crates/vrooom-rast/src/edges.rs`, spill-free `fearless_simd` edge stepping + SWAR Morton coverage packing), 8-bit subpixel precision, programmable sample locations (`VK_EXT_sample_locations`), sample-rate shading (per-sample edge repetition + interior coalescing when safe), and `alphaToCoverage` / `alphaToOne` (strictly disabled on integer color attachments per Vulkan §27.6).
- **ROP, Blending & Blits**: Portable `fearless_simd 1.4` kernels with unaligned-safe byte-slice loads/stores (`S::u8s::from_slice`/`store_slice` + `.bitcast()`), float blending disabled on integer color formats (`VK_FORMAT_*_{UINT,SINT}`), `NaN`/`Inf`-safe `is_noop_alpha_over_wave`, `VK_FORMAT_A8_UNORM` + full-format `VkLogicOp` support on both 1× and 4× MSAA, portable RGBA8↔BGRA8 & 2×2 box downsample blits (`vrooom-rop/src/blit.rs`), and 16,384-entry `LINEAR_TO_SRGB_LUT` (`<= 1` 8-bit ULP).
- **Depth/Stencil, Depth Bounds & Conservative Hi-Z**: Full Vulkan **`depthBounds`** testing (`depth_bounds.rs`, static & dynamic `vkCmdSetDepthBoundsTestEnable`/`vkCmdSetDepthBounds` across 1×/4× MSAA and Graphics Pipeline Libraries); `f64` `D16`/`D24` quantization applied consistently across clears, fast-clear arming, depth comparisons, and Hi-Z updates; unclamped center depth + per-sample `dz_s[s]` clamped *after* offset; zero-paged `HiZTile` XOR-encoded so all-zero memory decodes to `(-inf, +inf)`; partial border 8×8 tiles and `NaN` depth writes poison Hi-Z conservatively; Hi-Z and Early-Z are gated off when `fs.has_mem_writes && !fs.early_fragment_tests` or when fragment subgroup ops require lane participation.

### 5.3 Texture Sampling, Compression & Ray Tracing (`crates/vrooom-tex`, `sampler_jit.rs`, `rt.rs`)
- **Specialized Sampler JIT & Portable Wave Samplers**: Unlocked compilation into `JitArenaPool` with entry bounds checks, 64-bit wrap math, per-shader cap (64 entries with epoch retirement), portable `fearless_simd` wave/quad samplers (`Avx512`/`Avx2`/`Sse4_2`/`Sse2`/`Neon`), and full fallback supporting `1D`/`2D`/`3D`/`Cube`/array, mipmaps (clamped `mipLodBias` on both implicit and explicit LOD per Vulkan §16.7.1), anisotropy, gather, `QueryLod`, **`BC1–BC7`** (`textureCompressionBC`, `bc.rs`), `ASTC` LDR, `ETC2`/`EAC` (heap-allocated thread-local block caches with per-wave last-block reuse), and multi-plane `YCbCr` (`BT.601`/`BT.709`/`BT.2020`).
- **Ray Tracing (`VK_KHR_acceleration_structure`, `VK_KHR_ray_query`)**: 2-wide SAH BVH (`BVH2`), fixed-stack iterative DFS construction, singular TLAS transform rejection, validated AS serialization/deserialization, watertight IEEE slab `intersect_aabb` (Ize 2013 `tmax` ULP guard + exact `±0.0` axis containment), and object-space Woop–Benthin–Wald watertight triangle intersection (Vulkan §38.4.2).

### 5.4 Security Posture, Untrusted Inputs & Optional Perfetto Tracing
- **Two-Mode Security Posture**:
  - **Default build**: Optimized for trusted local workloads (games, benchmarks, CI) while keeping pre-JIT structural SPIR-V validation (`SpirvModule::validate_for_jit`, memoized type/empty-struct/composite node budgets and scalar width validation), per-strip coroutine `saved_phase` sentinels preventing stale spill-frame deserialization, pointer-provenance checks on `Function`/`Private` locals (`OpLoad`/`OpStore`/`OpCopyMemory`/`OpBitcast`/`OpConvertUToPtr`), `OpImageTexelPointer` runtime `bpp` bounds, `Op*DotAccSat` & `OpImage*` component bounds, and secondary-CB snapshot safety always enabled.
  - **`--features hardened`**: Enables runtime BDA & acceleration-structure range validation (`validate_device_addr_range` / `validate_as_ptr`) across host commands, shader loads/stores/atomics, and BVH/AS builds; subgroup-synchronized loop fuel (spilled across `OpControlBarrier`); per-workgroup spill & subgroup-scratch zeroing; pointer-leak prevention (`OpConvertPtrToU`/`OpBitcast`/`OpPtrDiff`/cross-alloc `OpPtrEqual`); texture plane bounds checks (`wave_level_info` & fast paths); CP quiescence before slab removal or memory rebind; and `vkFreeMemory` binding invalidation.
- **`VK_KHR_pipeline_binary` (`pipeline_bin.rs`)**: Keys include SHA-256 + target arch/ABI version; decoder validates remaining byte length before every `Vec::with_capacity`, validates strict booleans/UTF-8, rejects trailing bytes, and preserves `rasterization_stream`.
- **External Memory / Sync FDs**: `fstat` validates shared-memory fence/timeline sizes before `mmap`; `import_fd` rejects 0-byte regular files and closes duplicated FDs on failure; `sync_file` handles `EINTR` and Android `-1` merge semantics safely.
- **Optional Perfetto Tracing (`--features perfetto`)**: Compiled out completely by default. When enabled, provides lock-free 40B POD tracing, standalone `.pftrace` recording, pure-Rust `traced` ProducerPort + SharedMemoryABI v1 IPC (with `F_SEAL_SHRINK` verification on received `memfd`s, `MSG_NOSIGNAL` datagram wakeups, ELF `.fini_array` clean teardown safe under `dlclose`), native `GpuRenderStageEvent`, **`VK_EXT_debug_utils`** label/marker/object-name forwarding to Perfetto & ATrace, and Android ATrace bridge.

---

## 6. Target CPU / SIMD Baseline (`fearless_simd 1.4`)

All hot runtime SIMD kernels across `vrooom-rop`, `vrooom-tex`, `vrooom-rast`, and image blits are written once in portable **`fearless_simd 1.4`** (**0 SIMD `core::arch` calls workspace-wide**, zero transitive crate bloat):
- **x86-64**: Portable SSE2 baseline with runtime-dispatched **SSE4.2**, **AVX2 + FMA**, and **AVX-512** (`fearless_simd::Level::new()`).
- **AArch64 (Android / ChromeOS ARM64 / Apple Silicon)**: ARMv8.0-A 64-bit baseline (NEON unconditionally enabled with direct zero-branch dispatch, using `.max_precise()`/`.min_precise()` for IEEE NaN parity). Cranelift emits portable 128-bit NEON SIMD (`F32X4`/`I32X4`) for compiled shaders.

---

## 7. Environment Variables Reference

| Variable | Purpose |
|---|---|
| `VROOOM_THREADS` | Worker thread count (`1..=255`; default `(cores - 1).clamp(1, 32)`). |
| `VROOOM_WAVE_WIDTH` | Logical wave width: `4`, `16`, or `64` (default `64`). |
| `VROOOM_VARYING_SUBGROUP_SIZE` | Optional compute subgroup size override (`4`, `8`, `16`, `32`, or `64`; default `4`) for pipelines created with `ALLOW_VARYING_SUBGROUP_SIZE_BIT` (ignored when `REQUIRE_FULL_SUBGROUPS_BIT` or explicit `requiredSubgroupSize` is set). |
| `VROOOM_SUPER_TILE` | Super-tile dimension in pixels: `32` or `64` (default `32`). |
| `VROOOM_SPIN_ITERS` | Adaptive worker spin iterations before Condvar sleep (default `32768`). |
| `VROOOM_SCREEN_TILE_CACHE_MB` | Persistent `ScreenTileQuarterPool` size in MiB (default `64`; `0` disables). |
| `VROOOM_SHARED_CACHE_MB` | Global `SharedCachePool` size in MiB for overflow RTs & uncached RO textures (default `64`, max `256`; `0` disables). |
| `VROOOM_SHARED_CACHE_DISCARD_ON_END` | `1`/`true`/`on` to `MADV_DONTNEED` idle texture cache pages on pass/barrier invalidation. |
| `VROOOM_FAST_F16` | `1` to enable fast FP16 arithmetic lowering in Cranelift shader JIT. |
| `VROOOM_VERIFY_IR` | `1` to run Cranelift IR verifier on every compiled shader. |
| `VROOOM_DUMP_CLIF` / `VROOOM_DUMP_ASM` | `1` to dump Cranelift IR / disassembled machine code for debugging. |
| `VROOOM_STATS` / `VROOOM_PROFILE` | `1` to print per-stage counters or nanosecond profiler summary on device drop. |
| `VROOOM_HIST` / `VROOOM_HIST_FILE` | Control texture/framebuffer workload histograms (requires `--features workload-hist`; `VROOOM_HIST=0` disables, `periodic` prints periodically). |
| `VROOOM_KILL` | Pipeline kill stage for bottleneck attribution: `draw`, `vs`, `setup`, `bin`, `hiz`, `fs`, `ds`, or `tex` (`none`/`0`/`off` disables). |
| `VROOOM_WSI_SHM` | `1` to force `wl_shm`/SHM WSI path instead of DMA-BUF. |
| `VROOOM_DEVICE_TYPE` | Testing override for reported `VkPhysicalDeviceType`: `cpu` (default), `integrated`/`integrated_gpu`/`igpu`/`gpu`, `discrete`/`discrete_gpu`/`dgpu`, `virtual`/`virtual_gpu`/`vgpu`, or `other`. Useful when testing compute/ML or OpenCL-on-Vulkan runtimes that filter out `CPU` devices. |
| `VROOOM_DEBUG_WSI` / `VROOOM_TRACE_UNIMPL` | Enable WSI debug logs or unimplemented Vulkan entrypoint tracing whenever set (any value, including `=0`, enables). |
| `VROOOM_TRACE_FILE` | Standalone `.pftrace` output path (requires `--features perfetto`). |
| `VROOOM_TRACE_LEVEL` | Perfetto verbosity (`off\|0`, `frame\|coarse`, `tile` [default], or `all\|verbose`; requires `--features perfetto`). |
| `VROOOM_TRACE_MAX_MB` | Ring/file size cap in MiB for standalone `.pftrace` capture (`--features perfetto`). |
| `VROOOM_PERFETTO_SYSTEM` | Connect to system `traced` producer socket (`1` default; `0` disables; `--features perfetto`). |
| `PERFETTO_PRODUCER_SOCK_NAME` | Override Perfetto `traced` UNIX socket path (`--features perfetto`). |

---

## 8. Milestones & Current Status

- **M0–M4 (`v0.1.0` → `v0.1.1-dev`, Complete)**: Spec-driven Vulkan 1.4 / SPIR-V codegen, fixed pools & 8K super-tile scheduler, Wayland (`dma-buf` + `wl_shm`) + XCB/Xlib (`MIT-SHM`) + Headless (`--no-default-features`) + Android 18 SP-HAL (`vulkan.vrooom.so`) WSI, full graphics/compute pipelines, 8-MRT + 4× MSAA + `VK_EXT_sample_locations`, Geometry Shaders + Transform Feedback, `VK_EXT_extended_dynamic_state3` (`depthClampEnable`, `polygonMode`, `sampleMask`, `alphaToCoverageEnable`, `alphaToOneEnable`, `colorWriteMask`), `VK_EXT_color_write_enable`, `VK_EXT_multi_draw`, `VK_KHR_shader_clock`, `VK_EXT_border_color_swizzle`, `VK_KHR_dynamic_rendering_local_read`, `VK_EXT_mutable_descriptor_type`, `VK_EXT_descriptor_buffer` (128 B/64 B/16 B pure-POD ABI, `bufferlessPushDescriptors`, embedded immutable samplers, `*2EXT` maintenance6 commands, hardened atomic stack-copy sanitization), 2-level paged CoW 1M-slot bindless descriptors with uniformity-aware JIT, `VK_KHR_shader_untyped_pointers` (lowered in `vrooom-spirv` `ir/untyped.rs` in CFG RPO to typed pointer instructions with `OpBitcast` where an access changes type so layout, validation, and JIT see typed pointers only, plus `OpCopyMemorySized`), ASTC LDR / ETC2 / BC1–BC7 / YCbCr, `VK_KHR_ray_query` / `VK_KHR_acceleration_structure`, `VK_KHR_pipeline_binary`, direct-threaded command replay, persistent `ScreenTileQuarterPool` & `SharedCachePool`, shared multi-buffered `JitArenaPool` with SHA-256 caching and epoch reclamation, 9-crate modular architecture, full portable **`fearless_simd 1.4`** sweep (**0 SIMD `core::arch` workspace-wide**), `--features hardened` security mode, `--features perfetto` tracing & `traced` IPC, `multiViewport` (16), `shaderOutputLayer`, `depthBounds`, lazy `StateRing` / demand-zero `TriangleSetupPool` (`ZeroedArray<T, N>`) with single-projection indexed vertex cache & shared tile depth plane, variable compute subgroup sizes (`4/8/16/32/64`), large-shader Cranelift SSA lowering (block-local SSA values, `LocalStorage::Slot` stack slots, `CallConv::Tail` helper outlining, branchless guarded loads, and `VROOOM_COMPILE_PROFILE=1` + `examples/shadertoy/` benchmarks), SIMD integer dot/ML compute optimizations, `VK_EXT_memory_budget`, `VK_EXT/KHR_robustness2` (`robustBufferAccess2`, `robustImageAccess2`, `nullDescriptor`), and a 5-target `cargo-fuzz` suite.

### `v0.2.0` Roadmap — Complex Shader Workloads, DXVK & High-Throughput Execution

Planned clean-room architectural improvements for `v0.2.0` (maintaining 0 SIMD `core::arch` portability across x86-64 and ARM64 NEON and full `VROOOM_VERIFY_IR=1` soundness):

1. **Further Large-Shader Cranelift Optimization (DXVK / 100K+ Instruction Shaders)**:
   - Emit real scalar jumps for uniform branches and `OpSwitch` when all active lanes agree, and hoist lane-uniform buffer/descriptor loads out of per-strip loops (building on the `v0.1.1-dev` block-local SSA, `LocalStorage::Slot`, branchless guarded load, and `CallConv::Tail` helper outlining foundations).
   - Accelerate portable FP16 loads/stores (e.g., compact LUT / ~10-op branchless rounding) and single-instruction exact `NMin`/`NMax` lowering where IEEE/Vulkan semantics match across x86-64 and AArch64.
2. **Bindless & High-Frequency Descriptor / Texture Throughput**:
   - Portable `fearless_simd` multi-texel bindless texture sampling with wave-hoisted sampler/image setup cached on the shader stack.
   - Sparse descriptor-set storage for large descriptor arrays (storing only populated slots and updating in place without O(capacity) copies or scans).
3. **Raster, ROP & Scheduler Fast Paths**:
   - Solid-fill tile fast path (shade once and copy first finished tile) and masked whole-tile SIMD blending for partially covered tiles.
   - Adaptive idle worker spin-count tuning (reducing idle CPU burn and wakeup latency without regressing peak throughput) and long-run `JitArenaPool` / `SamplerHelperCache` LRU hygiene.
4. **Driver, Caching, Profiling & Ecosystem**:
   - Persistent compiled shader code in `VkPipelineCache` keyed by driver build identity, ABI version, and host CPU feature mask.
   - `VK_EXT_external_memory_host` for zero-copy host-pointer import (DXVK / Wine / multimedia interop).
   - `VROOOM_PERF_MAP=1` (`/tmp/perf-<pid>.map` JIT symbol export for Linux `perf`) alongside existing `VROOOM_COMPILE_PROFILE=1` phase profiling.
   - Broader DXVK / vkd3d-proton / Clvk workload enablement and continued progress toward Khronos Vulkan 1.4 CTS certification.
