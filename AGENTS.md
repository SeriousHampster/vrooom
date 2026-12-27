# VROOOM Agent & Contributor Guide

VROOOM (**Vulkan Rust Out-of-Order Machine**) is a pure-Rust software Vulkan 1.4 ICD using a Cranelift wide-wave SIMD JIT (`W = 4 | 16 | 64`), tile-based 2-level super-tile wave scheduling, pull-model barycentric fragment shading, and portable SIMD via `fearless_simd`.

## Workspace Crate Map (9 Crates)

| Crate | Path | Responsibility |
|-------|------|----------------|
| `vrooom-vk` | `crates/vrooom-vk` | Generated Vulkan C FFI bindings (`sys`), format metadata, `GenHandle` / `DispatchableHeader`, `CmdOpcode`, shared `color_math` (`f16` + sRGB LUTs). |
| `vrooom-spirv` | `crates/vrooom-spirv` | Zero-dep SPIR-V decoder, untyped-pointer lowering (`ir/untyped.rs`), specialization constant evaluator, memoized type layout/size/alignment, and pre-JIT structural validator (`validate_for_jit`). |
| `vrooom-sched` | `crates/vrooom-sched` | Lock-free `BoundedRing`, `SlotPool`, `ConcurrentSlab`, magazine index pools, Morton tile/super-tile math, and adaptive `WorkerPool` / `SuperTileScheduler`. |
| `vrooom-cmd` | `crates/vrooom-cmd` | 64B-aligned 128 KiB `TokenChunk` command streams, POD command payloads, and direct-threaded limited-tail-call command buffer execution. |
| `vrooom-rast` | `crates/vrooom-rast` | Guard-band / plane clipping (`clip.rs`), triangle setup & SOA vertex pretransform (`setup.rs`), portable `fearless_simd` half-space edge evaluation (`edges.rs`: 1×, spill-free 4× MSAA, subpixel, conservative super-tile), and SIMD perspective varying pre-evaluation (`wave_interp.rs`). |
| `vrooom-rop` | `crates/vrooom-rop` | Zero-WSI, zero-Cranelift color ROP, quad-linear tile caches (`TileU32`/`TileMsaa4`), 16 logic ops, Vulkan blending, depth/stencil (`D16`/`D24S8`/`D32F`/`D32S8`/`S8`), Hi-Z, fast clears, MSAA4 resolves, and image blit row helpers (`blit.rs`, `fearless_simd`). |
| `vrooom-tex` | `crates/vrooom-tex` | Zero-Cranelift texture/image sampling ABI (`DescriptorTable`), portable `fearless_simd` wave & quad samplers, shared 64 KiB 2D RO texture tile cache, BC1–BC7 (`bc.rs`), ETC2/ASTC/YCbCr decoders, and workload histograms. |
| `vrooom-jit` | `crates/vrooom-jit` | Cranelift SIMD4-strip shader compiler (`compiler/{mod,prepass,helpers,lower_core,wave_entry,structured_cf,ptr,mem_ops,alu,image,dot_atomic,subgroup,tests}.rs`), variable compute subgroup sizes (`4/8/16/32/64`), barrier coroutines with `saved_phase` sentinels, double-buffered `JitArenaPool`, `SamplerHelperCache`, BVH2 BLAS/TLAS & RayQuery (`rt.rs`), and hardened BDA/AS registries (`runtime.rs`). |
| `vrooom-icd` | `crates/vrooom-icd` | Vulkan ICD v7 entrypoints (`lib.rs` + `entry/{phys_dev,resources,descriptors,pipelines,cmd_record,cmd_misc,sync_debug,wsi_rt}.rs`), `multiViewport` (16), `shaderOutputLayer`, `depthBounds`, `VK_EXT_memory_budget` (64 GiB heap / 16 GiB alloc), `VK_EXT_subgroup_size_control`, `VK_EXT_debug_utils`→Perfetto, lazy `StateRing`, per-device CP & pools (`device/`), tile-based graphics engine (`graphics/`), WSI (Wayland/X11/Headless/Android HAL+AHB), optional Perfetto tracing & `traced` IPC. |

## Build & Test Commands

```bash
# Formatting & Clippy (matches CI; run before opening a PR)
cargo fmt --all -- --check
cargo fmt --manifest-path fuzz/Cargo.toml --all -- --check
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings

# Fast workspace check with all features & warnings-as-errors (matches CI)
RUSTFLAGS="-D warnings" cargo check --workspace --all-targets --all-features

# Unit tests (default + all features: hardened, perfetto, workload-hist)
RUSTFLAGS="-D warnings" cargo test --release --workspace
RUSTFLAGS="-D warnings" cargo test --release --workspace --all-features

# Debug unit tests (catches alignment/overflow assertions, e.g. from_raw_parts)
cargo test -p vrooom-vk -p vrooom-spirv -p vrooom-sched -p vrooom-cmd -p vrooom-rast -p vrooom-rop -p vrooom-tex

# Build release ICD & run the local C E2E smoke suite
cargo build --release -p vrooom-icd
./scripts/run_vk_tests.sh --driver vrooom --suite local

# Parallel Vulkan CTS sweep (stride 100 ≈ 10k cases in ~40s)
./scripts/run_cts.sh --driver vrooom --stride 100
```

## Critical Invariants & Rules

1. **SIMD Portability (`fearless_simd`)**:
   - Prefer portable `fearless_simd 1.4` kernels over hand-written `core::arch` intrinsics.
   - **NEON NaN Parity**: Always use `.max_precise()` / `.min_precise()` (emits `vmaxnmq_f32` / `vminnmq_f32` on AArch64) instead of `.max()` / `.min()` when clamping floats against non-NaN bounds. Canonicalize NaNs (`x.simd_eq(x).select(x, qnan)`) before `.min_precise()`/`.max_precise()` whenever inputs may contain signaling NaNs (`sNaN`), since AVX-512 `VRANGEPS` and AArch64 `FMINNM`/`FMAXNM` quiet `sNaN` instead of returning the non-NaN operand.
   - **No SIMD Closures Across `#[target_feature]`**: Never pass a closure taking or returning `S::f32s`/`S::i32s` vectors into a helper inside a `#[target_feature]` kernel (Rust closures cannot carry `#[inline(always)]` and cause vector ABI spills); use a struct + trait method marked `#[inline(always)]` instead.
   - **Unaligned Pointer Safety**: Never call `core::slice::from_raw_parts(_mut)` on `*const/*mut u32` or `*mut u64` derived from external framebuffer/attachment pointers; load/store through `&[u8]` / `&mut [u8]` and `.bitcast::<...>()` instead.
2. **Security Posture (Two Modes)**:
   - **Default**: Optimized for trusted local workloads (games, benchmarks, CI) while keeping structural SPIR-V validation, `tex_scratch_slot` bounds, `OpImageTexelPointer` pointee/bpp checks, and secondary-CB snapshot safety always on.
   - **`--features hardened`**: Enables runtime BDA/AS range validation (`validate_device_addr_range` / `validate_as_ptr`), BVH step/bounds checks, loop fuel (spilled across `OpControlBarrier`), pointer-leak prevention (`OpConvertPtrToU`/`OpBitcast`/`OpPtrDiff`), CP-idle before slab removal, and `vkFreeMemory` binding invalidation.
3. **Perfetto Tracing (`--features perfetto`)**:
   - Compiled out completely by default; enabled via `--features perfetto`.
   - Uses ELF `.fini_array` (not `libc::atexit`) on Linux/Android so `dlclose` never leaves a dangling callback, `MSG_NOSIGNAL` datagram socketpair for wakes, and `F_SEAL_SHRINK` verification on received SMB `memfd`s.
4. **Khronos Conformance Version**:
   - Never report a non-zero `VkConformanceVersion` until formally certified by Khronos (`0.0.0.0` only).
5. **Android / Soong (`Android.bp`)**:
   - Keep root `Android.bp` in sync whenever adding crates, dependencies (note `libfearless_simd_vrooom`), or `rust_test` targets.
6. **Watertight Geometry Across Clipping**:
   - Keep viewport projection and fixed-point vertex snapping bit-identical between unclipped fast paths (`precheck_triangle` / `pretransform_wave_soa`) and clipped/guard-band paths (`TriangleSetup::build_with_opts`) so adjacent clipped and unclipped triangles share exact edge coordinates without cracks or pixel overlap.
7. **Fast-Path, JIT-Inline, and Fallback Equivalency**:
   - **Single Source of Truth for Spec Semantics**: Extract shared Vulkan spec rules into a single helper or canonical constant reused by scalar fallbacks, SIMD fast paths, and JIT lowering — never re-encode subtle semantics independently across paths (e.g., `clamp_lod_bias` / `footprint_log2` / nearest-mip LOD rules, `robustness2` & null-descriptor zero/swizzle/alpha defaults, `B10G11R11` finite saturation, `D16`/`D24` quantization, format codecs, fast-clear materialization, and watertight vertex snapping).
   - **Strict Positive-Allowlist Guard Discipline**: Every SIMD fast path (`vrooom-rop`, `vrooom-tex`, `vrooom-rast`), specialized sampler (`sampler_jit.rs`), and Cranelift JIT-inline kernel (`compiler/image.rs`, `fast_*_nodepth_fn`) MUST validate an explicit positive allowlist and bail cleanly to the generic fallback on ANY unsupported state: unexpected `bpp`, strided plane views (`plane_pixel_strides[0] > bpp`), null descriptors, non-identity swizzles, custom/integer border colors, active fast-clear planes (unless tile-aware), wide MRT quarter-pool overflow, overlapping blit rects, MSAA/depth/stencil combinations, or unaligned spans.
   - **Mandatory Differential Testing**: Every fast path, SIMD kernel, and JIT-inline lowering MUST have a unit test comparing its output bit-for-bit (or within documented ULP tolerance) against the generic/scalar fallback across normal and adversarial boundary inputs:
     - OOB accesses, truncated backings (`size == 0` / `< plane_end`), and null descriptors (`VK_EXT/KHR_robustness2`),
     - `qNaN`, `sNaN`, `±Inf`, `±0.0`, large coordinates (`±2^30`), and finite overflow/subnormals,
     - 1-byte misaligned pointers (`ptr.add(1)`), sub-vector tail widths (`count < 4`), and border non-clobbering,
     - Partial execution/write masks, strided views, active vs. inactive fast-clear planes, and all wave widths (`W ∈ {4, 16, 64}`) / subgroup sizes.
   - **Coupled Update Rule**: Whenever a Vulkan spec fix or bug fix touches a fallback path, grep for and update every corresponding fast path, SIMD kernel, and JIT-inline emitter in the same PR (e.g., `scalar_ops.rs` <-> `quad_fast.rs` <-> `wave_simd.rs` <-> `sampler_jit.rs` <-> `compiler/image.rs`, and `vrooom-rop/src/rop/formats.rs` <-> `vrooom-tex/src/texture/formats.rs`). Never fix only the fallback and leave a specialized path silently divergent.
8. **Governance, Security Scrutiny & Feature Coherence**:
   - External PRs must not modify `AGENTS.md` or add alternative agent-instruction files (`CLAUDE.md`, `GEMINI.md`, `.cursorrules`, `.github/copilot-instructions.md`); any change to `AGENTS.md`, `.github/workflows/`, `crates/vrooom-icd/build.rs`, or `scripts/` requires explicit human maintainer review and prompt-injection / CI-escalation scrutiny.
   - Never weaken or bypass `validate_for_jit()`, `--features hardened` checks, `nm -D` 3-symbol export checks, `VkConformanceVersion == 0.0.0.0`, or CI lint gates to satisfy a test.
   - Keep `DEVICE_EXTENSIONS`, `fill_feature_struct_node` / `validate_device_create_features`, and `tools/vrooom_compat_layer/vrooom_compat_layer.c` in 1:1 lockstep whenever changing extensions or features.
