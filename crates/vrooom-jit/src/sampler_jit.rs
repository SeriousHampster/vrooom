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

//! Cranelift-JIT specialized texture sampler helper cache keyed by descriptor state
//! (`format + filtering + wrap mode + mip/LOD/dref flags`).
//!
//! Shaders NEVER recompile when different textures or samplers are bound: each static
//! fetch site in a compiled shader performs an indirect call to a refcounted
//! `Arc<CompiledSamplerHelper>` whose native code has format decoding, wrap math, and
//! nearest/bilinear/trilinear filtering hard-baked with zero per-pixel state branches.
//!
//! Cache lifetime: `SamplerHelperCache` stores `Weak<CompiledSamplerHelper>`, while each
//! compiled shader retains `Arc<CompiledSamplerHelper>` for every fetch specialization it
//! uses. When all shaders using a specialization are destroyed, its JIT code is freed.

use core::mem::offset_of;
use core::sync::atomic::{AtomicU64, Ordering};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};
use vrooom_sched::PoisonExt;

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{types, AbiParam, InstBuilder, MemFlagsData, Value};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module, ModuleError};

use crate::compiler::CompileError;
use crate::jit_arena::{cached_native_isa, JitArenaPool, JitCodeLease, Sha256};
use crate::runtime::{
    empty_img_dir_ptr, DescriptorImageBinding, DescriptorSamplerBinding, DescriptorSetExt,
    DescriptorTable, WaveSampleFn, DESC_PAGE_MASK, DESC_PAGE_SHIFT, IMG_CHROMA_UNCACHED_RO,
    MAX_BINDINGS_PER_SET, MAX_DESCRIPTOR_SETS,
};
use crate::shared_cache::SharedCachePool;
use crate::texture::{
    select_sample_2d_single_mip_fast, select_wave_cached_rgba8, swizzle_source,
    vrooom_sample_2d_mip_rgba8_fast, vrooom_sample_2d_mip_rgba8_swizzled,
    vrooom_sample_2d_single_mip_cached, vrooom_sample_2d_single_mip_swizzled,
    vrooom_sample_wave_fallback, vrooom_sample_wave_kill, SwizzleSource, SAMPLE_FLAG_ARRAYED,
    SAMPLE_FLAG_BIAS, SAMPLE_FLAG_CONST_OFFSET, SAMPLE_FLAG_DREF, SAMPLE_FLAG_EXPLICIT_LOD,
};

// VkFormat numeric constants matching vulkan_core.h
const VK_FORMAT_A8_UNORM: u32 = 1000470001;
const VK_FORMAT_R8_UNORM: u32 = 9;
const VK_FORMAT_R8G8_UNORM: u32 = 16;
const VK_FORMAT_R8G8B8A8_UNORM: u32 = 37;
const VK_FORMAT_R8G8B8A8_SRGB: u32 = 43;
const VK_FORMAT_B8G8R8A8_UNORM: u32 = 44;
const VK_FORMAT_B8G8R8A8_SRGB: u32 = 50;
const VK_FORMAT_A8B8G8R8_UNORM_PACK32: u32 = 51;
const VK_FORMAT_A8B8G8R8_SRGB_PACK32: u32 = 57;
const VK_FORMAT_A2B10G10R10_UNORM_PACK32: u32 = 64;
const VK_FORMAT_R32_SFLOAT: u32 = 100;
const VK_FORMAT_R32G32_SFLOAT: u32 = 103;
const VK_FORMAT_R32G32B32A32_SFLOAT: u32 = 109;
const VK_FORMAT_D32_SFLOAT: u32 = 126;
const VK_FORMAT_D24_UNORM_S8_UINT: u32 = 129;
const VK_FORMAT_X8_D24_UNORM_PACK32: u32 = 125;

// VkFilter / VkSamplerMipmapMode / VkSamplerAddressMode
const VK_FILTER_LINEAR: u32 = 1;
const VK_SAMPLER_MIPMAP_MODE_LINEAR: u32 = 1;
const VK_SAMPLER_ADDRESS_MODE_REPEAT: u32 = 0;
const VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT: u32 = 1;
const VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE: u32 = 2;
const VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER: u32 = 3;
const VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE: u32 = 4;

/// Static description of one texture sample site inside a compiled shader.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SampleSiteDesc {
    pub img_set: u8,
    pub img_binding: u32,
    pub samp_set: u8,
    pub samp_binding: u32,
    pub is_explicit_lod: bool,
    pub is_dref: bool,
    pub is_arrayed: bool,
    pub has_bias: bool,
    pub has_offset: bool,
    pub has_grad: bool,
    pub has_min_lod: bool,
    pub dim_kind: u8, // 0=2D, 1=1D, 2=3D, 3=Cube
}

/// Cache key capturing every descriptor & fetch-mode axis that alters sampler codegen.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct SamplerCacheKey {
    pub format: u32,
    pub is_stencil: bool,
    pub view_type: u32,
    pub swizzle: [u8; 4],
    pub mag_filter: u32,
    pub min_filter: u32,
    pub mipmap_mode: u32,
    pub address_u: u32,
    pub address_v: u32,
    pub border_color: u32,
    pub unnormalized: bool,
    pub compare_enable: bool,
    pub compare_op: u32,
    pub has_mips: bool,
    pub is_explicit_lod: bool,
    pub is_dref: bool,
    pub is_arrayed: bool,
    pub has_bias: bool,
    pub has_offset: bool,
    pub has_grad: bool,
    pub has_min_lod: bool,
    pub dim_kind: u8,
    pub anisotropy_enable: bool,
    pub ycbcr_enable: bool,
    pub layout_kind: u8,
    pub is_uncached_ro: bool,
    pub has_pixel_stride: bool,
    /// Non-zero view `base_mip` (unfolded synthetic descriptor; falls back to general runtime).
    pub has_base_mip: bool,
    /// The sampler's `border_swizzle` applies and names another mapping than the view swizzle.
    pub border_swizzle_mismatch: bool,
}

/// A `VkComponentMapping` with every `R`, `G`, `B`, `A` in its own position stored as `IDENTITY`.
#[inline]
fn canonical_swizzle(swizzle: [u8; 4]) -> [u8; 4] {
    core::array::from_fn(|i| {
        if usize::from(swizzle[i]) == i + 3 {
            0
        } else {
            swizzle[i]
        }
    })
}

impl SamplerCacheKey {
    pub fn from_bindings(
        img: &DescriptorImageBinding,
        samp: &DescriptorSamplerBinding,
        site: &SampleSiteDesc,
    ) -> Self {
        let is_stencil = img.format == 127 /* VK_FORMAT_S8_UINT */
            || ((img.aspect_mask & 0x4) != 0 && (img.aspect_mask & 0x2) == 0);
        let swizzle = canonical_swizzle(img.swizzle);
        let border_swizzle = canonical_swizzle(samp.border_swizzle);
        let border_swizzle_enable = samp.border_swizzle_enable != 0;
        Self {
            format: img.format,
            is_stencil,
            view_type: img.view_type as u32,
            swizzle,
            mag_filter: samp.mag_filter as u32,
            min_filter: samp.min_filter as u32,
            mipmap_mode: samp.mipmap_mode as u32,
            address_u: samp.address_u as u32,
            address_v: samp.address_v as u32,
            border_color: samp.border_color,
            unnormalized: samp.unnormalized != 0,
            compare_enable: samp.compare_enable != 0,
            compare_op: samp.compare_op as u32,
            has_mips: img.mip_count > 1,
            is_explicit_lod: site.is_explicit_lod,
            is_dref: site.is_dref,
            is_arrayed: site.is_arrayed,
            has_bias: site.has_bias,
            has_offset: site.has_offset,
            has_grad: site.has_grad,
            has_min_lod: site.has_min_lod,
            dim_kind: site.dim_kind,
            anisotropy_enable: samp.anisotropy_enable != 0 && samp.max_anisotropy > 1.0,
            ycbcr_enable: samp.ycbcr_enable != 0,
            layout_kind: img.layout_kind,
            is_uncached_ro: (img.chroma_flags & IMG_CHROMA_UNCACHED_RO) != 0
                && SharedCachePool::is_tex_cache_enabled()
                && SharedCachePool::try_global().is_some(),
            has_pixel_stride: img.plane0_pixel_stride > img.bpp,
            has_base_mip: img.base_mip != 0,
            border_swizzle_mismatch: border_swizzle_enable && border_swizzle != swizzle,
        }
    }

    /// Compute a deterministic 256-bit SHA-256 content tag for this image/sampler state key.
    pub fn state_hash(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"VROOOM-SAMPLER-SHA256-V1");
        h.update_u32(self.format);
        h.update_u8(u8::from(self.is_stencil));
        h.update_u32(self.view_type);
        h.update(&self.swizzle);
        h.update_u32(self.mag_filter);
        h.update_u32(self.min_filter);
        h.update_u32(self.mipmap_mode);
        h.update_u32(self.address_u);
        h.update_u32(self.address_v);
        h.update_u32(self.border_color);
        h.update_u8(u8::from(self.unnormalized));
        h.update_u8(u8::from(self.compare_enable));
        h.update_u32(self.compare_op);
        h.update_u8(u8::from(self.has_mips));
        h.update_u8(u8::from(self.is_explicit_lod));
        h.update_u8(u8::from(self.is_dref));
        h.update_u8(u8::from(self.is_arrayed));
        h.update_u8(u8::from(self.has_bias));
        h.update_u8(u8::from(self.has_offset));
        h.update_u8(u8::from(self.has_grad));
        h.update_u8(u8::from(self.has_min_lod));
        h.update_u8(self.dim_kind);
        h.update_u8(u8::from(self.anisotropy_enable));
        h.update_u8(u8::from(self.ycbcr_enable));
        h.update_u8(self.layout_kind);
        h.update_u8(u8::from(self.is_uncached_ro));
        h.update_u8(u8::from(self.has_pixel_stride));
        h.update_u8(u8::from(self.has_base_mip));
        h.update_u8(u8::from(self.border_swizzle_mismatch));
        h.finalize()
    }
}

pub use vrooom_tex::abi::{fallback_specialized_sample, SpecializedSampleFn};

/// Refcounted compiled texture sampler helper backed by the shared multi-buffered `JitArenaPool`.
pub struct CompiledSamplerHelper {
    _code: Option<JitCodeLease>,
    pub key: SamplerCacheKey,
    pub state_hash: [u8; 32],
    pub entry_fn: SpecializedSampleFn,
    pub wave_fn: WaveSampleFn,
    /// True iff `entry_fn` is a Cranelift-JIT compiled kernel backed by `_code`.
    pub is_jit_specialized: bool,
    /// True iff `entry_fn` uses either a specialized Rust-SIMD kernel or Cranelift-JIT kernel.
    pub is_fast_path: bool,
}

unsafe impl Send for CompiledSamplerHelper {}
unsafe impl Sync for CompiledSamplerHelper {}

/// Maximum cached sampler references retained per compiled shader before evicting into
/// the double-buffered epoch retirement bin.
pub const MAX_BOUND_SAMPLERS_PER_SHADER: usize = 64;

/// Device-wide compiled sampler helper cache backed by a shared [`JitArenaPool`].
///
/// - Holds `Weak<CompiledSamplerHelper>` entries keyed by `SamplerCacheKey` (tagged by SHA-256
///   image/sampler state hash) so identical sampler states across shaders share one allocation.
/// - Compiles outside the global mutex so worker threads never stall on cold compiles.
/// - Uses double-buffered epoch retirement (`retire_bins[epoch & 1]`) when evicting shader
///   references so raw function pointers remain valid across all in-flight waves until quiescent.
pub struct SamplerHelperCache {
    arena: Arc<JitArenaPool>,
    entries: Mutex<HashMap<SamplerCacheKey, Weak<CompiledSamplerHelper>>>,
    compile_count: AtomicU64,
    retire_bins: Mutex<[Vec<Arc<CompiledSamplerHelper>>; 2]>,
    retire_epoch: AtomicU64,
}

impl Default for SamplerHelperCache {
    fn default() -> Self {
        Self {
            arena: Arc::clone(JitArenaPool::default_global()),
            entries: Mutex::new(HashMap::new()),
            compile_count: AtomicU64::new(0),
            retire_bins: Mutex::new([Vec::new(), Vec::new()]),
            retire_epoch: AtomicU64::new(0),
        }
    }
}

impl SamplerHelperCache {
    pub fn new() -> Arc<Self> {
        Self::new_with_arena(Arc::clone(JitArenaPool::default_global()))
    }

    pub fn new_with_arena(arena: Arc<JitArenaPool>) -> Arc<Self> {
        Arc::new(Self {
            arena,
            entries: Mutex::new(HashMap::new()),
            compile_count: AtomicU64::new(0),
            retire_bins: Mutex::new([Vec::new(), Vec::new()]),
            retire_epoch: AtomicU64::new(0),
        })
    }

    #[inline]
    pub fn arena(&self) -> &Arc<JitArenaPool> {
        &self.arena
    }

    /// Defer dropping an evicted `Arc<CompiledSamplerHelper>` until two quiescent epochs pass.
    pub fn retire_deferred(&self, helper: Arc<CompiledSamplerHelper>) {
        if let Ok(mut bins) = self.retire_bins.lock() {
            let idx = (self.retire_epoch.load(Ordering::Acquire) & 1) as usize;
            bins[idx].push(helper);
        }
    }

    /// Advance the double-buffered retirement epoch (call at quiescent `wait_all_idle` points),
    /// freeing previously retired sampler helpers so their JIT arena slabs can be reclaimed.
    pub fn advance_epoch(&self) {
        let to_drop = if let Ok(mut bins) = self.retire_bins.lock() {
            let next = self
                .retire_epoch
                .fetch_add(1, Ordering::AcqRel)
                .wrapping_add(1);
            let drain_idx = (next & 1) as usize;
            core::mem::take(&mut bins[drain_idx])
        } else {
            Vec::new()
        };
        drop(to_drop);
        if let Ok(mut g) = self.entries.lock() {
            if g.len() > 256 {
                g.retain(|_, w| w.strong_count() > 0);
            }
        }
    }

    /// Look up or Cranelift-compile a specialized sampler helper for `key`, and attach an
    /// `Arc` reference to `shader_refs` so the shader refcounts the compiled helper.
    pub fn get_or_compile_for_shader(
        &self,
        key: SamplerCacheKey,
        shader_refs: &Mutex<HashMap<SamplerCacheKey, Arc<CompiledSamplerHelper>>>,
    ) -> Arc<CompiledSamplerHelper> {
        // Fast path: shader already holds an Arc for this exact key.
        {
            let local = shader_refs.lock().unpoisoned();
            if let Some(h) = local.get(&key) {
                return Arc::clone(h);
            }
        }
        // Check shared device cache without holding the lock during Cranelift compilation!
        let existing = {
            let global = self.entries.lock().unpoisoned();
            global.get(&key).and_then(Weak::upgrade)
        };
        let helper = if let Some(h) = existing {
            h
        } else {
            // Compile OUTSIDE the mutex so concurrent threads never block on cold compiles.
            let compiled = Arc::new(compile_specialized_sampler(&self.arena, key));
            let mut global = self.entries.lock().unpoisoned();
            if let Some(winner) = global.get(&key).and_then(Weak::upgrade) {
                // Another thread compiled the same key concurrently; drop our duplicate cleanly.
                drop(global);
                drop(compiled);
                winner
            } else {
                if global.len() > 256 {
                    global.retain(|_, w| w.strong_count() > 0);
                }
                global.insert(key, Arc::downgrade(&compiled));
                self.compile_count.fetch_add(1, Ordering::Relaxed);
                compiled
            }
        };
        let mut local = shader_refs.lock().unpoisoned();
        if local.len() >= MAX_BOUND_SAMPLERS_PER_SHADER && !local.contains_key(&key) {
            // Bound per-shader sampler retention and move evicted helpers into the quiescent
            // epoch retirement bin so any in-flight raw fn pointers remain valid.
            if let Some(evict_key) = local.keys().next().copied() {
                if let Some(evicted) = local.remove(&evict_key) {
                    self.retire_deferred(evicted);
                }
            }
        }
        local.insert(key, Arc::clone(&helper));
        helper
    }

    pub fn live_entry_count(&self) -> usize {
        self.entries
            .lock()
            .unpoisoned()
            .values()
            .filter(|w| w.strong_count() > 0)
            .count()
    }

    pub fn total_compilations(&self) -> u64 {
        self.compile_count.load(Ordering::Relaxed)
    }
}

/// Vulkan §16.9.1: explicit-LOD sampling without explicit gradients disables anisotropy.
#[inline]
fn effective_anisotropy(key: &SamplerCacheKey) -> bool {
    key.anisotropy_enable && (!key.is_explicit_lod || key.has_grad)
}

/// True when the texture view has only a single mip level, anisotropy is inactive, and
/// `mag_filter == min_filter` — so LOD, bias, minLod, and gradients cannot alter either
/// the selected mip level (always `base_mip`) or the filter mode.
#[inline]
fn lod_is_noop_single_mip(key: &SamplerCacheKey) -> bool {
    !key.has_mips && !effective_anisotropy(key) && key.mag_filter == key.min_filter
}

/// True when every component of the view swizzle is a core `VkComponentSwizzle` value.
/// The quad samplers map components after filtering, which matches the per-texel mapping
/// for color results only: callers must also reject `is_dref`.
#[inline]
fn quad_swizzle_supported(key: &SamplerCacheKey) -> bool {
    key.swizzle.iter().all(|&s| s <= 6)
}

/// Returns true if `key` can be lowered to a pure straight-line Cranelift native kernel
/// with zero Rust FFI fallback calls.
fn can_jit_specialize_inline(key: &SamplerCacheKey) -> bool {
    let has_border = key.address_u == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
        || key.address_v == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    if key.is_uncached_ro
        || key.has_pixel_stride
        || key.has_base_mip
        || !lod_is_noop_single_mip(key)
        || key.is_stencil
        || key.ycbcr_enable
        || key.layout_kind != 0
        // The kernel maps border taps through the view swizzle.
        || (has_border && (!matches!(key.border_color, 0 | 2 | 4) || key.border_swizzle_mismatch))
        || key.is_dref
        || key.is_arrayed
        || key.has_offset
        || key.dim_kind != 0
        || key.view_type != 1
        || !quad_swizzle_supported(key)
    {
        return false;
    }
    let fmt_ok = matches!(
        key.format,
        VK_FORMAT_R8_UNORM
            | VK_FORMAT_R8G8_UNORM
            | VK_FORMAT_R8G8B8A8_UNORM
            | VK_FORMAT_B8G8R8A8_UNORM
            | VK_FORMAT_R32_SFLOAT
            | VK_FORMAT_R32G32_SFLOAT
            | VK_FORMAT_R32G32B32A32_SFLOAT
            | VK_FORMAT_D32_SFLOAT
            | VK_FORMAT_D24_UNORM_S8_UINT
            | VK_FORMAT_X8_D24_UNORM_PACK32
    );
    let addr_ok = matches!(
        key.address_u,
        VK_SAMPLER_ADDRESS_MODE_REPEAT
            | VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT
            | VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
            | VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
    ) && matches!(
        key.address_v,
        VK_SAMPLER_ADDRESS_MODE_REPEAT
            | VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT
            | VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
            | VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
    );
    fmt_ok && addr_ok
}

/// Returns a pre-monomorphized AVX2/SSE2 vectorized 4-lane Rust quad sampler for the
/// dominant single-mip 2D `RGBA8`/`BGRA8` (`UNORM` & `SRGB`) cases (faster than Cranelift's
/// scalar 4-lane loop with zero JIT compile latency).
fn select_fast_simd_single_mip(key: &SamplerCacheKey) -> Option<SpecializedSampleFn> {
    if key.has_pixel_stride
        || !lod_is_noop_single_mip(key)
        || key.is_stencil
        || key.ycbcr_enable
        || key.layout_kind != 0
        || key.border_color >= 1_000_287_003
        || key.is_dref
        || key.is_arrayed
        || key.has_offset
        || key.unnormalized
        || key.dim_kind != 0
        || key.view_type != 1
        || !quad_swizzle_supported(key)
        || key.address_u == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
        || key.address_v == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
    {
        return None;
    }
    let linear = key.mag_filter == VK_FILTER_LINEAR;
    let (bgra, srgb) = match key.format {
        VK_FORMAT_R8G8B8A8_UNORM | VK_FORMAT_A8B8G8R8_UNORM_PACK32 => (false, false),
        VK_FORMAT_B8G8R8A8_UNORM => (true, false),
        VK_FORMAT_R8G8B8A8_SRGB | VK_FORMAT_A8B8G8R8_SRGB_PACK32 => (false, true),
        VK_FORMAT_B8G8R8A8_SRGB => (true, true),
        _ => return None,
    };
    if key.swizzle != [0; 4] {
        return Some(if key.is_uncached_ro {
            match (bgra, srgb, linear) {
                (false, false, false) => {
                    vrooom_sample_2d_single_mip_swizzled::<false, false, false, true>
                }
                (false, false, true) => {
                    vrooom_sample_2d_single_mip_swizzled::<false, false, true, true>
                }
                (true, false, false) => {
                    vrooom_sample_2d_single_mip_swizzled::<true, false, false, true>
                }
                (true, false, true) => {
                    vrooom_sample_2d_single_mip_swizzled::<true, false, true, true>
                }
                (false, true, false) => {
                    vrooom_sample_2d_single_mip_swizzled::<false, true, false, true>
                }
                (false, true, true) => {
                    vrooom_sample_2d_single_mip_swizzled::<false, true, true, true>
                }
                (true, true, false) => {
                    vrooom_sample_2d_single_mip_swizzled::<true, true, false, true>
                }
                (true, true, true) => {
                    vrooom_sample_2d_single_mip_swizzled::<true, true, true, true>
                }
            }
        } else {
            match (bgra, srgb, linear) {
                (false, false, false) => {
                    vrooom_sample_2d_single_mip_swizzled::<false, false, false, false>
                }
                (false, false, true) => {
                    vrooom_sample_2d_single_mip_swizzled::<false, false, true, false>
                }
                (true, false, false) => {
                    vrooom_sample_2d_single_mip_swizzled::<true, false, false, false>
                }
                (true, false, true) => {
                    vrooom_sample_2d_single_mip_swizzled::<true, false, true, false>
                }
                (false, true, false) => {
                    vrooom_sample_2d_single_mip_swizzled::<false, true, false, false>
                }
                (false, true, true) => {
                    vrooom_sample_2d_single_mip_swizzled::<false, true, true, false>
                }
                (true, true, false) => {
                    vrooom_sample_2d_single_mip_swizzled::<true, true, false, false>
                }
                (true, true, true) => {
                    vrooom_sample_2d_single_mip_swizzled::<true, true, true, false>
                }
            }
        });
    }
    if key.is_uncached_ro {
        return Some(match (bgra, srgb, linear) {
            (false, false, false) => vrooom_sample_2d_single_mip_cached::<false, false, false>,
            (false, false, true) => vrooom_sample_2d_single_mip_cached::<false, false, true>,
            (true, false, false) => vrooom_sample_2d_single_mip_cached::<true, false, false>,
            (true, false, true) => vrooom_sample_2d_single_mip_cached::<true, false, true>,
            (false, true, false) => vrooom_sample_2d_single_mip_cached::<false, true, false>,
            (false, true, true) => vrooom_sample_2d_single_mip_cached::<false, true, true>,
            (true, true, false) => vrooom_sample_2d_single_mip_cached::<true, true, false>,
            (true, true, true) => vrooom_sample_2d_single_mip_cached::<true, true, true>,
        });
    }
    Some(select_sample_2d_single_mip_fast(bgra, srgb, linear))
}

/// Fast 4-lane vectorized quad sampler for mipmapped & anisotropic 2D `RGBA8`/`BGRA8`
/// (`UNORM` & `SRGB`), covering conditional/loop/compute samples that bypass wave batching.
fn select_fast_simd_mip_rgba8(key: &SamplerCacheKey) -> Option<SpecializedSampleFn> {
    if key.is_uncached_ro
        || key.has_pixel_stride
        || key.is_stencil
        || key.ycbcr_enable
        || key.layout_kind != 0
        || key.border_color >= 1_000_287_003
        || key.is_dref
        || key.is_arrayed
        || key.has_offset
        || key.has_grad
        || key.has_min_lod
        || key.unnormalized
        || key.dim_kind != 0
        || key.view_type != 1
        || !quad_swizzle_supported(key)
        || key.address_u == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
        || key.address_v == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
    {
        return None;
    }
    let (bgra, srgb) = match key.format {
        VK_FORMAT_R8G8B8A8_UNORM | VK_FORMAT_A8B8G8R8_UNORM_PACK32 => (false, false),
        VK_FORMAT_B8G8R8A8_UNORM => (true, false),
        VK_FORMAT_R8G8B8A8_SRGB | VK_FORMAT_A8B8G8R8_SRGB_PACK32 => (false, true),
        VK_FORMAT_B8G8R8A8_SRGB => (true, true),
        _ => return None,
    };
    if key.swizzle != [0; 4] {
        return Some(match (bgra, srgb) {
            (false, false) => vrooom_sample_2d_mip_rgba8_swizzled::<false, false>,
            (true, false) => vrooom_sample_2d_mip_rgba8_swizzled::<true, false>,
            (false, true) => vrooom_sample_2d_mip_rgba8_swizzled::<false, true>,
            (true, true) => vrooom_sample_2d_mip_rgba8_swizzled::<true, true>,
        });
    }
    Some(match (bgra, srgb) {
        (false, false) => vrooom_sample_2d_mip_rgba8_fast::<false, false>,
        (true, false) => vrooom_sample_2d_mip_rgba8_fast::<true, false>,
        (false, true) => vrooom_sample_2d_mip_rgba8_fast::<false, true>,
        (true, true) => vrooom_sample_2d_mip_rgba8_fast::<true, true>,
    })
}

fn select_fast_wave_sampler(key: &SamplerCacheKey) -> WaveSampleFn {
    if crate::texture::kill_tex_enabled() {
        return vrooom_sample_wave_kill;
    }
    if key.is_dref
        || key.has_pixel_stride
        || key.is_arrayed
        || key.ycbcr_enable
        || key.has_offset
        || key.has_grad
        || key.has_min_lod
        || key.unnormalized
        || key.swizzle != [0, 0, 0, 0]
    {
        return vrooom_sample_wave_fallback;
    }

    let has_border = key.address_u == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
        || key.address_v == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    if has_border && key.border_swizzle_mismatch {
        return vrooom_sample_wave_fallback;
    }
    let aniso_eff = effective_anisotropy(key);
    let single_mip_noop = lod_is_noop_single_mip(key);

    if has_border {
        let is_rgba8_like = matches!(
            key.format,
            VK_FORMAT_R8G8B8A8_UNORM
                | VK_FORMAT_A8B8G8R8_UNORM_PACK32
                | VK_FORMAT_B8G8R8A8_UNORM
                | VK_FORMAT_R8G8B8A8_SRGB
                | VK_FORMAT_A8B8G8R8_SRGB_PACK32
                | VK_FORMAT_B8G8R8A8_SRGB
        );
        if !matches!(key.border_color, 0 | 2 | 4)
            || key.dim_kind != 0
            || key.view_type != 1
            || key.layout_kind != 0
            || key.is_uncached_ro
            || aniso_eff
            || !is_rgba8_like
        {
            return vrooom_sample_wave_fallback;
        }
    }

    // Fast block-cached compressed 2D wave sampler for ASTC LDR and ETC2 8-bit formats.
    if !aniso_eff && !key.is_explicit_lod && key.dim_kind == 0 && key.view_type == 1 {
        if key.layout_kind == crate::runtime::IMG_LAYOUT_ASTC_LDR {
            if crate::astc::is_astc_srgb_le8_format(key.format) {
                return crate::texture::select_wave_compressed_8bit(true, true);
            }
            if crate::astc::is_astc_unorm_format(key.format) {
                return crate::texture::select_wave_compressed_8bit(true, false);
            }
        }
        if key.layout_kind == crate::runtime::IMG_LAYOUT_ETC2_EAC
            && crate::etc2::is_etc2_8bit_format(key.format)
        {
            return crate::texture::select_wave_compressed_8bit(
                false,
                crate::etc2::is_etc2_srgb_format(key.format),
            );
        }
        if key.layout_kind == crate::runtime::IMG_LAYOUT_BC
            && crate::bc::is_bc_8bit_format(key.format)
        {
            return crate::texture::select_wave_compressed_bc_8bit(crate::bc::is_bc_srgb_format(
                key.format,
            ));
        }
    }

    if key.layout_kind != 0 {
        return vrooom_sample_wave_fallback;
    }

    // 64 KiB 2D RO texture tile cache wave path (SIMD NEON / AVX2 with scalar fallback) for
    // uncached external RGBA8/BGRA8 textures (VM_IO AHB / /dev/dri/renderD128 / dma-buf).
    if key.is_uncached_ro {
        if single_mip_noop && key.dim_kind == 0 && key.view_type == 1 {
            let (bgra, srgb) = match key.format {
                VK_FORMAT_R8G8B8A8_UNORM | VK_FORMAT_A8B8G8R8_UNORM_PACK32 => (false, false),
                VK_FORMAT_B8G8R8A8_UNORM => (true, false),
                VK_FORMAT_R8G8B8A8_SRGB | VK_FORMAT_A8B8G8R8_SRGB_PACK32 => (false, true),
                VK_FORMAT_B8G8R8A8_SRGB => (true, true),
                _ => return vrooom_sample_wave_fallback,
            };
            let addr_mode = if key.address_u == VK_SAMPLER_ADDRESS_MODE_REPEAT
                && key.address_v == VK_SAMPLER_ADDRESS_MODE_REPEAT
            {
                0u8
            } else if key.address_u == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
                && key.address_v == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
            {
                1u8
            } else {
                2u8
            };
            return select_wave_cached_rgba8(
                bgra,
                srgb,
                key.mag_filter == VK_FILTER_LINEAR,
                addr_mode,
            );
        }
        return vrooom_sample_wave_fallback;
    }

    // Fast anisotropic 2D RGBA8/BGRA8 wave sampler (vectorized fast path for isotropic quads,
    // hoisted-mip SSE2 bilinear loop for anisotropic lanes).
    if aniso_eff {
        if key.dim_kind == 0 && key.view_type == 1 {
            let (bgra, srgb) = match key.format {
                VK_FORMAT_R8G8B8A8_UNORM | VK_FORMAT_A8B8G8R8_UNORM_PACK32 => (false, false),
                VK_FORMAT_B8G8R8A8_UNORM => (true, false),
                VK_FORMAT_R8G8B8A8_SRGB | VK_FORMAT_A8B8G8R8_SRGB_PACK32 => (false, true),
                VK_FORMAT_B8G8R8A8_SRGB => (true, true),
                _ => return vrooom_sample_wave_fallback,
            };
            return crate::texture::select_wave_rgba8_aniso(bgra, srgb);
        }
        return vrooom_sample_wave_fallback;
    }

    let addr_mode = if has_border {
        3u8
    } else if key.address_u == VK_SAMPLER_ADDRESS_MODE_REPEAT
        && key.address_v == VK_SAMPLER_ADDRESS_MODE_REPEAT
    {
        0u8
    } else if key.address_u == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
        && key.address_v == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
    {
        1u8
    } else {
        2u8
    };
    let mag_lin = key.mag_filter == VK_FILTER_LINEAR;
    let mip_lin = key.mipmap_mode == VK_SAMPLER_MIPMAP_MODE_LINEAR;
    if (key.format == VK_FORMAT_R8_UNORM || key.format == VK_FORMAT_A8_UNORM)
        && key.dim_kind == 0
        && key.view_type == 1
    {
        let is_alpha = key.format == VK_FORMAT_A8_UNORM;
        if single_mip_noop {
            return crate::texture::select_wave_2d_single_r8(is_alpha, mag_lin, addr_mode);
        }
        return crate::texture::select_wave_2d_mip_r8(is_alpha, mip_lin, addr_mode);
    }
    if key.format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 && key.dim_kind == 0 && key.view_type == 1 {
        if single_mip_noop {
            return crate::texture::select_wave_2d_single_a2b10g10r10(mag_lin, addr_mode);
        }
        return crate::texture::select_wave_2d_mip_a2b10g10r10(mip_lin, addr_mode);
    }
    let rgba8_opt = match key.format {
        VK_FORMAT_R8G8B8A8_UNORM | VK_FORMAT_A8B8G8R8_UNORM_PACK32 => Some((false, false)),
        VK_FORMAT_B8G8R8A8_UNORM => Some((true, false)),
        VK_FORMAT_R8G8B8A8_SRGB | VK_FORMAT_A8B8G8R8_SRGB_PACK32 => Some((false, true)),
        VK_FORMAT_B8G8R8A8_SRGB => Some((true, true)),
        _ => None,
    };
    if let Some((bgra, srgb)) = rgba8_opt {
        if key.dim_kind == 0 && key.view_type == 1 {
            if single_mip_noop {
                return crate::texture::select_wave_2d_single(bgra, srgb, mag_lin, addr_mode);
            }
            return crate::texture::select_wave_2d_mip(bgra, srgb, mip_lin, addr_mode);
        }
        if key.dim_kind == 3 && key.view_type == 3 {
            return crate::texture::select_wave_cube(bgra, srgb, mip_lin);
        }
    } else if key.dim_kind == 0 && key.view_type == 1 {
        if let Some(f) = crate::texture::select_wave_2d_generic_fmt(key.format, key.is_stencil) {
            return f;
        }
    }
    vrooom_sample_wave_fallback
}

static SAMPLER_PROF_LOG: std::sync::OnceLock<Mutex<Vec<(bool, SamplerCacheKey)>>> =
    std::sync::OnceLock::new();

fn sampler_profile_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VROOOM_PROFILE")
            .ok()
            .as_deref()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

pub fn dump_sampler_profile() {
    if !sampler_profile_enabled() {
        return;
    }
    eprintln!("=== [vrooom-profile] Compiled Sampler Keys ===");
    if let Some(m) = SAMPLER_PROF_LOG.get() {
        if let Ok(g) = m.lock() {
            for (is_fb, key) in g.iter() {
                eprintln!(
                    "  SAMP wave={} fmt={} swiz={:?} unnorm={} expl={} filt={}/{} mip={} mips={} addr={}/{} dim={} vt={} layout={} aniso={} uncached={}",
                    if *is_fb { "FALLBACK" } else { "FAST_SIMD" },
                    key.format,
                    key.swizzle,
                    key.unnormalized as u8,
                    key.is_explicit_lod as u8,
                    key.mag_filter,
                    key.min_filter,
                    key.mipmap_mode,
                    key.has_mips as u8,
                    key.address_u,
                    key.address_v,
                    key.dim_kind,
                    key.view_type,
                    key.layout_kind,
                    key.anisotropy_enable as u8,
                    key.is_uncached_ro as u8,
                );
            }
        }
    }
}

fn compile_specialized_sampler(
    arena: &Arc<JitArenaPool>,
    key: SamplerCacheKey,
) -> CompiledSamplerHelper {
    let state_hash = key.state_hash();
    let wave_fn = select_fast_wave_sampler(&key);
    if sampler_profile_enabled() {
        let is_fb = (wave_fn as usize) == (vrooom_sample_wave_fallback as *const () as usize);
        let log = SAMPLER_PROF_LOG.get_or_init(|| Mutex::new(Vec::new()));
        if let Ok(mut g) = log.lock() {
            if g.len() < 64 {
                g.push((is_fb, key));
            }
        }
    }
    if !crate::texture::kill_tex_enabled() {
        if let Some(entry_fn) = select_fast_simd_single_mip(&key) {
            return CompiledSamplerHelper {
                _code: None,
                key,
                state_hash,
                entry_fn,
                wave_fn,
                is_jit_specialized: false,
                is_fast_path: true,
            };
        }
        if let Some(entry_fn) = select_fast_simd_mip_rgba8(&key) {
            return CompiledSamplerHelper {
                _code: None,
                key,
                state_hash,
                entry_fn,
                wave_fn,
                is_jit_specialized: false,
                is_fast_path: true,
            };
        }
        if can_jit_specialize_inline(&key) {
            if let Ok((lease, entry_fn)) = build_cranelift_sampler_kernel(arena, key) {
                return CompiledSamplerHelper {
                    _code: Some(lease),
                    key,
                    state_hash,
                    entry_fn,
                    wave_fn,
                    is_jit_specialized: true,
                    is_fast_path: true,
                };
            }
        }
    }
    CompiledSamplerHelper {
        _code: None,
        key,
        state_hash,
        entry_fn: fallback_specialized_sample,
        wave_fn,
        is_jit_specialized: false,
        is_fast_path: false,
    }
}

fn border_rgba(border: u32, fmt: u32) -> [f32; 4] {
    let raw = match border {
        0 | 1 => [0.0, 0.0, 0.0, 0.0],
        2 | 3 => [0.0, 0.0, 0.0, 1.0],
        4 | 5 => [1.0, 1.0, 1.0, 1.0],
        _ => [0.0, 0.0, 0.0, 1.0],
    };
    if fmt == VK_FORMAT_A8_UNORM {
        return [0.0, 0.0, 0.0, raw[3]];
    }
    let n = match fmt {
        VK_FORMAT_R8_UNORM
        | VK_FORMAT_R32_SFLOAT
        | VK_FORMAT_D32_SFLOAT
        | VK_FORMAT_D24_UNORM_S8_UINT
        | VK_FORMAT_X8_D24_UNORM_PACK32 => 1,
        VK_FORMAT_R8G8_UNORM | VK_FORMAT_R32G32_SFLOAT => 2,
        _ => 4,
    };
    let mut out = [0.0, 0.0, 0.0, 1.0];
    out[..n].copy_from_slice(&raw[..n]);
    out
}

fn format_bpp(fmt: u32) -> i64 {
    match fmt {
        VK_FORMAT_R8_UNORM => 1,
        VK_FORMAT_R8G8_UNORM => 2,
        VK_FORMAT_R32G32_SFLOAT => 8,
        VK_FORMAT_R32G32B32A32_SFLOAT => 16,
        _ => 4,
    }
}

fn build_cranelift_sampler_kernel(
    arena: &Arc<JitArenaPool>,
    key: SamplerCacheKey,
) -> Result<(JitCodeLease, SpecializedSampleFn), CompileError> {
    let isa = cached_native_isa("speed")?;
    let (provider, lease_rx) = arena.make_provider();

    let mut jit_builder = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
    jit_builder.memory_provider(provider);
    #[cfg(feature = "workload-hist")]
    jit_builder.symbol(
        "vrooom_hist_record_raw",
        crate::hist::vrooom_hist_record_raw as *const u8,
    );
    let mut jit_module = JITModule::new(jit_builder);
    let ptr_ty = jit_module.target_config().pointer_type();

    let mut sig = jit_module.make_signature();
    sig.params.push(AbiParam::new(ptr_ty)); // desc
    sig.params.push(AbiParam::new(types::I32)); // img_sb
    sig.params.push(AbiParam::new(types::I32)); // samp_sb
    sig.params.push(AbiParam::new(ptr_ty)); // u4
    sig.params.push(AbiParam::new(ptr_ty)); // v4
    sig.params.push(AbiParam::new(ptr_ty)); // extra4
    sig.params.push(AbiParam::new(types::I32)); // flags
    sig.params.push(AbiParam::new(ptr_ty)); // out_rgba4

    let func_id = jit_module
        .declare_function("vrooom_jit_sampler_kernel", Linkage::Export, &sig)
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;

    #[cfg(feature = "workload-hist")]
    let hist_fid = {
        let mut hsig = jit_module.make_signature();
        hsig.params.push(AbiParam::new(types::I64));
        hsig.params.push(AbiParam::new(types::I64));
        hsig.params.push(AbiParam::new(types::I64));
        hsig.params.push(AbiParam::new(types::I64));
        jit_module
            .declare_function("vrooom_hist_record_raw", Linkage::Import, &hsig)
            .map_err(|e| CompileError::Cranelift(e.to_string()))?
    };

    let mut ctx = jit_module.make_context();
    ctx.func.signature = sig;

    {
        #[cfg(feature = "workload-hist")]
        let hist_fref = jit_module.declare_func_in_func(hist_fid, &mut ctx.func);
        let mut fb_ctx = FunctionBuilderContext::new();
        let mut fb = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
        let entry = fb.create_block();
        fb.append_block_params_for_function_params(entry);
        fb.switch_to_block(entry);
        fb.seal_block(entry);

        #[cfg(feature = "workload-hist")]
        {
            let mut k0 = (crate::hist::CAT_TEX_SAMPLE as u64)
                | ((crate::hist::SamplePath::QuadJit as u64) << 3)
                | ((key.dim_kind as u64 & 0xF) << 8)
                | ((key.format as u64) << 12);
            if key.mag_filter == 1 {
                k0 |= 1u64 << 44;
            }
            if key.min_filter == 1 {
                k0 |= 1u64 << 45;
            }
            if key.mipmap_mode == 1 {
                k0 |= 1u64 << 46;
            }
            if key.has_mips {
                k0 |= 1u64 << 47;
            }
            k0 |= ((key.address_u as u64) & 0x7) << 48;
            k0 |= ((key.address_v as u64) & 0x7) << 51;
            if key.is_explicit_lod {
                k0 |= 1u64 << 54;
            }
            if key.is_dref {
                k0 |= 1u64 << 55;
            }
            if key.anisotropy_enable {
                k0 |= 1u64 << 56;
            }
            if key.is_uncached_ro {
                k0 |= 1u64 << 57;
            }
            if key.has_bias {
                k0 |= 1u64 << 58;
            }
            if key.has_offset {
                k0 |= 1u64 << 59;
            }
            if key.has_grad {
                k0 |= 1u64 << 60;
            }
            k0 |= ((key.layout_kind as u64) & 0x3) << 61;
            if key.swizzle != [0; 4] {
                k0 |= 1u64 << 63;
            }
            let k1 = (key.unnormalized as u64)
                | ((key.has_min_lod as u64) << 1)
                | ((key.is_stencil as u64) << 2)
                | ((key.compare_enable as u64) << 3)
                | ((key.ycbcr_enable as u64) << 4);
            let v0 = fb.ins().iconst(types::I64, k0 as i64);
            let v1 = fb.ins().iconst(types::I64, k1 as i64);
            let vc = fb.ins().iconst(types::I64, 1);
            let vu = fb.ins().iconst(types::I64, 4);
            fb.ins().call(hist_fref, &[v0, v1, vc, vu]);
        }

        let params = fb.block_params(entry).to_vec();
        let desc_ptr = params[0];
        let img_sb = params[1];
        let u4_ptr = params[3];
        let v4_ptr = params[4];
        let out_ptr = params[7];

        let flags = MemFlagsData::trusted();

        // Validate `iset < MAX_DESCRIPTOR_SETS` and resolve either paged `set_ext[iset].images_dir`
        // (supporting arbitrary bindless bindings `0..1M`) or inline `desc.images[iset][ibind]`.
        let iset = fb.ins().ushr_imm_u(img_sb, 24);
        let ibind = fb.ins().band_imm_u(img_sb, 0x00FF_FFFF);
        let set_ok = fb
            .ins()
            .icmp_imm_u(IntCC::UnsignedLessThan, iset, MAX_DESCRIPTOR_SETS as i64);
        let null_blk = fb.create_block();
        let lookup_blk = fb.create_block();
        let body_blk = fb.create_block();
        fb.ins().brif(set_ok, lookup_blk, &[], null_blk, &[]);

        fb.switch_to_block(lookup_blk);
        fb.seal_block(lookup_blk);
        let iset64 = fb.ins().uextend(types::I64, iset);
        let ext_entry_off = fb
            .ins()
            .imul_imm_u(iset64, core::mem::size_of::<DescriptorSetExt>() as i64);
        let ext_base = fb
            .ins()
            .iadd_imm_u(desc_ptr, offset_of!(DescriptorTable, set_ext) as i64);
        let ext_ptr = fb.ins().iadd(ext_base, ext_entry_off);
        let ext_dir = fb.ins().load(
            ptr_ty,
            flags,
            ext_ptr,
            offset_of!(DescriptorSetExt, images_dir) as i32,
        );
        let ext_len = fb.ins().load(
            types::I32,
            flags,
            ext_ptr,
            offset_of!(DescriptorSetExt, images_len) as i32,
        );
        let has_ext = fb.ins().icmp_imm_u(IntCC::NotEqual, ext_dir, 0);
        let inline_len = fb.ins().iconst(types::I32, MAX_BINDINGS_PER_SET as i64);
        let eff_len = fb.ins().select(has_ext, ext_len, inline_len);
        let bind_ok = fb.ins().icmp(IntCC::UnsignedLessThan, ibind, eff_len);
        let zero_i32 = fb.ins().iconst(types::I32, 0);
        let safe_bind = fb.ins().select(bind_ok, ibind, zero_i32);
        let page_idx = fb.ins().ushr_imm_u(safe_bind, DESC_PAGE_SHIFT as i64);
        let slot_in_page = fb.ins().band_imm_u(safe_bind, DESC_PAGE_MASK as i64);
        let ext_valid = fb.ins().band(has_ext, bind_ok);
        let empty_dir = fb.ins().iconst(ptr_ty, empty_img_dir_ptr() as usize as i64);
        let safe_dir = fb.ins().select(ext_valid, ext_dir, empty_dir);
        let safe_page_idx = fb.ins().select(ext_valid, page_idx, zero_i32);
        let safe_page_u64 = fb.ins().uextend(types::I64, safe_page_idx);
        let dir_off = fb.ins().ishl_imm_u(safe_page_u64, 3);
        let dir_entry = fb.ins().iadd(safe_dir, dir_off);
        let page_ptr = fb.ins().load(ptr_ty, flags, dir_entry, 0);
        let slot_u64 = fb.ins().uextend(types::I64, slot_in_page);
        let ext_elem_off = fb.ins().imul_imm_u(
            slot_u64,
            core::mem::size_of::<DescriptorImageBinding>() as i64,
        );
        let ext_img_ptr = fb.ins().iadd(page_ptr, ext_elem_off);

        let safe_inline_bind = fb.ins().select(has_ext, zero_i32, safe_bind);
        let idx = fb.ins().imul_imm_u(iset, MAX_BINDINGS_PER_SET as i64);
        let flat_idx = fb.ins().iadd(idx, safe_inline_bind);
        let flat_idx64 = fb.ins().uextend(types::I64, flat_idx);
        let img_entry_off = fb.ins().imul_imm_u(
            flat_idx64,
            core::mem::size_of::<DescriptorImageBinding>() as i64,
        );
        let images_base = fb
            .ins()
            .iadd_imm_u(desc_ptr, offset_of!(DescriptorTable, images) as i64);
        let inline_img_ptr = fb.ins().iadd(images_base, img_entry_off);
        let img_ptr = fb.ins().select(has_ext, ext_img_ptr, inline_img_ptr);

        let data_ptr = fb.ins().load(
            ptr_ty,
            flags,
            img_ptr,
            offset_of!(DescriptorImageBinding, ptr) as i32,
        );
        let non_null = fb.ins().icmp_imm_u(IntCC::NotEqual, data_ptr, 0);
        let ok = fb.ins().band(bind_ok, non_null);
        fb.ins().brif(ok, body_blk, &[], null_blk, &[]);

        // A null descriptor returns zero in all four components.
        fb.switch_to_block(null_blk);
        let zero = fb.ins().f32const(0.0);
        for i in 0..16 {
            fb.ins().store(MemFlagsData::new(), zero, out_ptr, i * 4);
        }
        fb.ins().return_(&[]);

        // Specialized sampling body
        fb.switch_to_block(body_blk);
        fb.seal_block(body_blk);

        let width_u32 = fb.ins().load(
            types::I32,
            flags,
            img_ptr,
            offset_of!(DescriptorImageBinding, width) as i32,
        );
        let height_u32 = fb.ins().load(
            types::I32,
            flags,
            img_ptr,
            offset_of!(DescriptorImageBinding, height) as i32,
        );
        let base_layer = fb.ins().uload16(
            types::I32,
            flags,
            img_ptr,
            offset_of!(DescriptorImageBinding, base_layer) as i32,
        );
        let layer_stride = fb.ins().load(
            types::I64,
            flags,
            img_ptr,
            offset_of!(DescriptorImageBinding, layer_stride) as i32,
        );

        // `can_jit_specialize_inline` requires `!key.has_mips && !key.has_base_mip`, so relative
        // mip 0 always has byte offset 0 and stride `mip0_stride`.
        let one_i32 = fb.ins().iconst(types::I32, 1);
        let mw = fb.ins().umax(width_u32, one_i32);
        let mh = fb.ins().umax(height_u32, one_i32);
        let mw_f = fb.ins().fcvt_from_uint(types::F32, mw);
        let mh_f = fb.ins().fcvt_from_uint(types::F32, mh);

        let stride_u32 = fb.ins().load(
            types::I32,
            flags,
            img_ptr,
            offset_of!(DescriptorImageBinding, mip0_stride) as i32,
        );
        let stride_u64 = fb.ins().uextend(types::I64, stride_u32);

        let base_layer64 = fb.ins().uextend(types::I64, base_layer);
        let layer_off = fb.ins().imul(base_layer64, layer_stride);
        let layer_hi = fb.ins().umulhi(base_layer64, layer_stride);
        let no_wrap_layer = fb.ins().icmp_imm_u(IntCC::Equal, layer_hi, 0);
        let tot_off = layer_off;
        let img_size = fb.ins().load(
            types::I64,
            flags,
            img_ptr,
            offset_of!(DescriptorImageBinding, size) as i32,
        );
        let bpp = format_bpp(key.format);

        // Validate non-zero dimensions and full mip-level byte bounds before any unchecked texel load.
        let w_nz = fb.ins().icmp_imm_u(IntCC::NotEqual, width_u32, 0);
        let h_nz = fb.ins().icmp_imm_u(IntCC::NotEqual, height_u32, 0);
        let dims_ok = fb.ins().band(w_nz, h_nz);
        let mh_m1 = fb.ins().iadd_imm_s(mh, -1);
        let mh_m1_64 = fb.ins().uextend(types::I64, mh_m1);
        let mw_64 = fb.ins().uextend(types::I64, mw);
        let last_row_off = fb.ins().imul(mh_m1_64, stride_u64);
        let row_bytes = if bpp == 1 {
            mw_64
        } else {
            fb.ins().imul_imm_u(mw_64, bpp)
        };
        let level_bytes = fb.ins().iadd(last_row_off, row_bytes);
        let no_wrap_level =
            fb.ins()
                .icmp(IntCC::UnsignedGreaterThanOrEqual, level_bytes, last_row_off);
        let end_off = fb.ins().iadd(tot_off, level_bytes);
        let no_wrap1 = fb
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, tot_off, layer_off);
        let no_wrap2 = fb
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, end_off, tot_off);
        let in_size = fb
            .ins()
            .icmp(IntCC::UnsignedLessThanOrEqual, end_off, img_size);
        let b_ok0 = fb.ins().band(no_wrap_layer, no_wrap_level);
        let b_ok1 = fb.ins().band(no_wrap1, no_wrap2);
        let b_ok2 = fb.ins().band(in_size, dims_ok);
        let b_ok3 = fb.ins().band(b_ok0, b_ok1);
        let bounds_ok = fb.ins().band(b_ok3, b_ok2);
        let sample_blk = fb.create_block();
        let oob_blk = fb.create_block();
        fb.ins().brif(bounds_ok, sample_blk, &[], oob_blk, &[]);

        // Non-null descriptor whose backing bounds fail returns `robust_oob_texel(img, false)`:
        // `[0, 0, 0, 0]` for alpha-bearing formats and `[0, 0, 0, 1]` for formats without alpha.
        fb.switch_to_block(oob_blk);
        fb.seal_block(oob_blk);
        let oob_has_alpha = matches!(
            key.format,
            VK_FORMAT_R8G8B8A8_UNORM
                | VK_FORMAT_B8G8R8A8_UNORM
                | VK_FORMAT_R32G32B32A32_SFLOAT
                | VK_FORMAT_A8_UNORM
        );
        let oob_zero = fb.ins().f32const(0.0);
        let oob_alpha = fb.ins().f32const(if oob_has_alpha { 0.0 } else { 1.0 });
        let oob = [oob_zero, oob_zero, oob_zero, oob_alpha];
        let oob = emit_swizzle(&mut fb, oob, key.swizzle);
        for i in 0..16 {
            fb.ins()
                .store(MemFlagsData::new(), oob[i as usize / 4], out_ptr, i * 4);
        }
        fb.ins().return_(&[]);

        fb.switch_to_block(sample_blk);
        fb.seal_block(sample_blk);
        let level_ptr = fb.ins().iadd(data_ptr, tot_off);

        let is_linear = key.mag_filter == VK_FILTER_LINEAR;
        let border = border_rgba(key.border_color, key.format);

        // Unroll all 4 lanes of the 2×2 quad with zero format/filter/wrap branches!
        for lane in 0..4i32 {
            let u = fb
                .ins()
                .load(types::F32, MemFlagsData::new(), u4_ptr, lane * 4);
            let v = fb
                .ins()
                .load(types::F32, MemFlagsData::new(), v4_ptr, lane * 4);
            let (fu, fv) = if key.unnormalized {
                (u, v)
            } else {
                (fb.ins().fmul(u, mw_f), fb.ins().fmul(v, mh_f))
            };

            let rgba = if !is_linear {
                let fl_u = fb.ins().floor(fu);
                let fl_v = fb.ins().floor(fv);
                let ix = fb.ins().fcvt_to_sint_sat(types::I32, fl_u);
                let iy = fb.ins().fcvt_to_sint_sat(types::I32, fl_v);
                emit_fetch_tap(
                    &mut fb,
                    key.format,
                    bpp,
                    key.address_u,
                    key.address_v,
                    border,
                    level_ptr,
                    stride_u64,
                    mw,
                    mh,
                    ix,
                    iy,
                )
            } else {
                let half = fb.ins().f32const(0.5);
                let zero_f = fb.ins().f32const(0.0);
                let su = fb.ins().fsub(fu, half);
                let sv = fb.ins().fsub(fv, half);
                let fl_u = fb.ins().floor(su);
                let fl_v = fb.ins().floor(sv);
                let fx_raw = fb.ins().fsub(su, fl_u);
                let fy_raw = fb.ins().fsub(sv, fl_v);
                let fx_ok = fb.ins().fcmp(FloatCC::Equal, fx_raw, fx_raw);
                let fy_ok = fb.ins().fcmp(FloatCC::Equal, fy_raw, fy_raw);
                let fx = fb.ins().select(fx_ok, fx_raw, zero_f);
                let fy = fb.ins().select(fy_ok, fy_raw, zero_f);
                let x0 = fb.ins().fcvt_to_sint_sat(types::I32, fl_u);
                let y0 = fb.ins().fcvt_to_sint_sat(types::I32, fl_v);
                // Saturate `x0 + 1` so `+Inf` (`i32::MAX`) never wraps to `i32::MIN`.
                let max_m1 = fb.ins().iconst(types::I32, i32::MAX as i64 - 1);
                let x0_c = fb.ins().smin(x0, max_m1);
                let y0_c = fb.ins().smin(y0, max_m1);
                let x1 = fb.ins().iadd_imm_u(x0_c, 1);
                let y1 = fb.ins().iadd_imm_u(y0_c, 1);

                let c00 = emit_fetch_tap(
                    &mut fb,
                    key.format,
                    bpp,
                    key.address_u,
                    key.address_v,
                    border,
                    level_ptr,
                    stride_u64,
                    mw,
                    mh,
                    x0,
                    y0,
                );
                let c10 = emit_fetch_tap(
                    &mut fb,
                    key.format,
                    bpp,
                    key.address_u,
                    key.address_v,
                    border,
                    level_ptr,
                    stride_u64,
                    mw,
                    mh,
                    x1,
                    y0,
                );
                let c01 = emit_fetch_tap(
                    &mut fb,
                    key.format,
                    bpp,
                    key.address_u,
                    key.address_v,
                    border,
                    level_ptr,
                    stride_u64,
                    mw,
                    mh,
                    x0,
                    y1,
                );
                let c11 = emit_fetch_tap(
                    &mut fb,
                    key.format,
                    bpp,
                    key.address_u,
                    key.address_v,
                    border,
                    level_ptr,
                    stride_u64,
                    mw,
                    mh,
                    x1,
                    y1,
                );

                let mut blended = [c00[0]; 4];
                for c in 0..4 {
                    let d_top = fb.ins().fsub(c10[c], c00[c]);
                    let top = fb.ins().fma(fx, d_top, c00[c]);
                    let d_bot = fb.ins().fsub(c11[c], c01[c]);
                    let bot = fb.ins().fma(fx, d_bot, c01[c]);
                    let d_y = fb.ins().fsub(bot, top);
                    blended[c] = fb.ins().fma(fy, d_y, top);
                }
                blended
            };

            let rgba = emit_swizzle(&mut fb, rgba, key.swizzle);
            for c in 0..4i32 {
                fb.ins().store(
                    MemFlagsData::new(),
                    rgba[c as usize],
                    out_ptr,
                    (c * 4 + lane) * 4,
                );
            }
        }

        fb.ins().return_(&[]);
        fb.seal_block(null_blk);
        fb.finalize(jit_module.target_config());
    }

    jit_module
        .define_function(func_id, &mut ctx)
        .map_err(|e| match e {
            ModuleError::Allocation { err } => CompileError::OutOfMemory(err.to_string()),
            other => CompileError::Cranelift(format!("sampler define_function failed: {other:?}")),
        })?;
    jit_module.clear_context(&mut ctx);
    jit_module.finalize_definitions().map_err(|e| match e {
        ModuleError::Allocation { err } => CompileError::OutOfMemory(err.to_string()),
        other => CompileError::Cranelift(other.to_string()),
    })?;

    let code_ptr = jit_module.get_finalized_function(func_id);
    let lease = lease_rx.take(arena);
    drop(jit_module);
    let entry_fn: SpecializedSampleFn = unsafe { core::mem::transmute(code_ptr) };
    Ok((lease, entry_fn))
}

/// Map a filtered color through the view swizzle. An identity swizzle emits no instructions.
fn emit_swizzle(fb: &mut FunctionBuilder<'_>, rgba: [Value; 4], swizzle: [u8; 4]) -> [Value; 4] {
    core::array::from_fn(|i| match swizzle_source(swizzle[i], i) {
        SwizzleSource::Zero => fb.ins().f32const(0.0),
        SwizzleSource::One => fb.ins().f32const(1.0),
        SwizzleSource::Channel(c) => rgba[c],
    })
}

/// Emit baked-in address wrapping returning `(wrapped_coord, is_in_bounds_i8)`.
/// Uses 64-bit signed arithmetic for `REPEAT` / `MIRRORED_REPEAT` so `coord == i32::MIN`
/// and `size << 1` can never trap or overflow 32-bit signed integers.
fn emit_wrap_coord(
    fb: &mut FunctionBuilder<'_>,
    coord: Value,
    size: Value,
    mode: u32,
) -> (Value, Option<Value>) {
    let zero = fb.ins().iconst(types::I32, 0);
    let max_i = fb.ins().iadd_imm_s(size, -1);
    match mode {
        VK_SAMPLER_ADDRESS_MODE_REPEAT => {
            let c64 = fb.ins().sextend(types::I64, coord);
            let s64 = fb.ins().uextend(types::I64, size);
            let z64 = fb.ins().iconst(types::I64, 0);
            let rem = fb.ins().srem(c64, s64);
            let neg = fb.ins().icmp(IntCC::SignedLessThan, rem, z64);
            let fixed = fb.ins().iadd(rem, s64);
            let res64 = fb.ins().select(neg, fixed, rem);
            let res = fb.ins().ireduce(types::I32, res64);
            (res, None)
        }
        VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT => {
            let c64 = fb.ins().sextend(types::I64, coord);
            let s64 = fb.ins().uextend(types::I64, size);
            let z64 = fb.ins().iconst(types::I64, 0);
            let period = fb.ins().ishl_imm_u(s64, 1);
            let rem = fb.ins().srem(c64, period);
            let neg = fb.ins().icmp(IntCC::SignedLessThan, rem, z64);
            let fixed = fb.ins().iadd(rem, period);
            let r = fb.ins().select(neg, fixed, rem);
            let over = fb.ins().icmp(IntCC::SignedGreaterThanOrEqual, r, s64);
            let p_minus_1 = fb.ins().iadd_imm_s(period, -1);
            let mirrored = fb.ins().isub(p_minus_1, r);
            let res64 = fb.ins().select(over, mirrored, r);
            let res = fb.ins().ireduce(types::I32, res64);
            (res, None)
        }
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER => {
            let ge0 = fb.ins().icmp(IntCC::SignedGreaterThanOrEqual, coord, zero);
            let lt_s = fb.ins().icmp(IntCC::SignedLessThan, coord, size);
            let in_b = fb.ins().band(ge0, lt_s);
            let min_c = fb.ins().smin(coord, max_i);
            let clamped = fb.ins().smax(zero, min_c);
            (clamped, Some(in_b))
        }
        VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE => {
            // addr_ok currently excludes mode 4. Keep its reflection explicit in case
            // inline specialization is enabled for mirror-clamp in the future.
            let sign = fb.ins().sshr_imm_u(coord, 31);
            let mirrored = fb.ins().bxor(coord, sign);
            let min_c = fb.ins().smin(mirrored, max_i);
            let clamped = fb.ins().smax(zero, min_c);
            (clamped, None)
        }
        _ => {
            // CLAMP_TO_EDGE
            let min_c = fb.ins().smin(coord, max_i);
            let clamped = fb.ins().smax(zero, min_c);
            (clamped, None)
        }
    }
}

/// Emit baked-in single-texel fetch + format decode (zero runtime format switches!).
#[allow(clippy::too_many_arguments)]
fn emit_fetch_tap(
    fb: &mut FunctionBuilder<'_>,
    format: u32,
    bpp: i64,
    addr_u: u32,
    addr_v: u32,
    border: [f32; 4],
    level_ptr: Value,
    stride_u64: Value,
    mw: Value,
    mh: Value,
    ix: Value,
    iy: Value,
) -> [Value; 4] {
    let (wx, bx_opt) = emit_wrap_coord(fb, ix, mw, addr_u);
    let (wy, by_opt) = emit_wrap_coord(fb, iy, mh, addr_v);

    let wx64 = fb.ins().uextend(types::I64, wx);
    let wy64 = fb.ins().uextend(types::I64, wy);
    let row_off = fb.ins().imul(wy64, stride_u64);
    let col_off = if bpp == 1 {
        wx64
    } else {
        fb.ins().imul_imm_u(wx64, bpp)
    };
    let tot = fb.ins().iadd(row_off, col_off);
    let addr = fb.ins().iadd(level_ptr, tot);

    let flags = MemFlagsData::new();
    let inv255 = fb.ins().f32const(1.0 / 255.0);
    let zero_f = fb.ins().f32const(0.0);
    let one_f = fb.ins().f32const(1.0);

    let texel = match format {
        VK_FORMAT_R8_UNORM => {
            let b0 = fb.ins().uload8(types::I32, flags, addr, 0);
            let f0 = fb.ins().fcvt_from_uint(types::F32, b0);
            let r = fb.ins().fmul(f0, inv255);
            [r, zero_f, zero_f, one_f]
        }
        VK_FORMAT_R8G8_UNORM => {
            let b0 = fb.ins().uload8(types::I32, flags, addr, 0);
            let b1 = fb.ins().uload8(types::I32, flags, addr, 1);
            let f0 = fb.ins().fcvt_from_uint(types::F32, b0);
            let f1 = fb.ins().fcvt_from_uint(types::F32, b1);
            let r = fb.ins().fmul(f0, inv255);
            let g = fb.ins().fmul(f1, inv255);
            [r, g, zero_f, one_f]
        }
        VK_FORMAT_R8G8B8A8_UNORM | VK_FORMAT_B8G8R8A8_UNORM => {
            let packed = fb.ins().load(types::I32, flags, addr, 0);
            let c0_i = fb.ins().band_imm_u(packed, 0xFF);
            let sh1 = fb.ins().ushr_imm_u(packed, 8);
            let c1_i = fb.ins().band_imm_u(sh1, 0xFF);
            let sh2 = fb.ins().ushr_imm_u(packed, 16);
            let c2_i = fb.ins().band_imm_u(sh2, 0xFF);
            let c3_i = fb.ins().ushr_imm_u(packed, 24);
            let f0 = fb.ins().fcvt_from_uint(types::F32, c0_i);
            let f1 = fb.ins().fcvt_from_uint(types::F32, c1_i);
            let f2 = fb.ins().fcvt_from_uint(types::F32, c2_i);
            let f3 = fb.ins().fcvt_from_uint(types::F32, c3_i);
            let c0 = fb.ins().fmul(f0, inv255);
            let c1 = fb.ins().fmul(f1, inv255);
            let c2 = fb.ins().fmul(f2, inv255);
            let c3 = fb.ins().fmul(f3, inv255);
            if format == VK_FORMAT_B8G8R8A8_UNORM {
                [c2, c1, c0, c3]
            } else {
                [c0, c1, c2, c3]
            }
        }
        VK_FORMAT_R32_SFLOAT | VK_FORMAT_D32_SFLOAT => {
            let r = fb.ins().load(types::F32, flags, addr, 0);
            [r, zero_f, zero_f, one_f]
        }
        VK_FORMAT_R32G32_SFLOAT => {
            let r = fb.ins().load(types::F32, flags, addr, 0);
            let g = fb.ins().load(types::F32, flags, addr, 4);
            [r, g, zero_f, one_f]
        }
        VK_FORMAT_R32G32B32A32_SFLOAT => {
            let r = fb.ins().load(types::F32, flags, addr, 0);
            let g = fb.ins().load(types::F32, flags, addr, 4);
            let b = fb.ins().load(types::F32, flags, addr, 8);
            let a = fb.ins().load(types::F32, flags, addr, 12);
            [r, g, b, a]
        }
        VK_FORMAT_D24_UNORM_S8_UINT | VK_FORMAT_X8_D24_UNORM_PACK32 => {
            let packed = fb.ins().load(types::I32, flags, addr, 0);
            let d24 = fb.ins().band_imm_u(packed, 0x00FF_FFFF);
            let d24_max = fb.ins().f32const(16_777_215.0);
            let f_d24 = fb.ins().fcvt_from_uint(types::F32, d24);
            let z = fb.ins().fdiv(f_d24, d24_max);
            [z, zero_f, zero_f, one_f]
        }
        _ => [zero_f, zero_f, zero_f, one_f],
    };

    let in_bounds = match (bx_opt, by_opt) {
        (Some(bx), Some(by)) => Some(fb.ins().band(bx, by)),
        (Some(bx), None) => Some(bx),
        (None, Some(by)) => Some(by),
        (None, None) => None,
    };

    if let Some(in_b) = in_bounds {
        let mut out = texel;
        for c in 0..4 {
            let bc = fb.ins().f32const(border[c]);
            out[c] = fb.ins().select(in_b, texel[c], bc);
        }
        out
    } else {
        texel
    }
}

/// Silence unused import warnings if `FloatCC` is used in future shadow compare kernels.
const _: fn() = || {
    let _ = FloatCC::LessThan;
    let _ = (
        SAMPLE_FLAG_EXPLICIT_LOD,
        SAMPLE_FLAG_DREF,
        SAMPLE_FLAG_BIAS,
        SAMPLE_FLAG_CONST_OFFSET,
        SAMPLE_FLAG_ARRAYED,
    );
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampler_cache_specializes_and_refcounts_per_shader() {
        let cache = SamplerHelperCache::new();
        let shader_a = Mutex::new(HashMap::new());
        let shader_b = Mutex::new(HashMap::new());

        let mut tex_px = [
            255u8, 0, 0, 255, // (0,0) Red
            0, 255, 0, 255, // (1,0) Green
            0, 0, 255, 255, // (0,1) Blue
            255, 255, 255, 255, // (1,1) White
        ];
        let mut desc = DescriptorTable::default();
        desc.images[0][0] = DescriptorImageBinding {
            ptr: tex_px.as_mut_ptr(),
            size: tex_px.len() as u64,
            width: 2,
            height: 2,
            depth: 1,
            format: VK_FORMAT_R8G8B8A8_UNORM,
            bpp: 4,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
            view_type: 1,
            swizzle: [0; 4],
            aspect_mask: 0,
            layer_stride: tex_px.len() as u64,
            mip0_stride: 8,
            ..Default::default()
        };
        desc.samplers[0][0] = DescriptorSamplerBinding {
            mag_filter: VK_FILTER_LINEAR as u8,
            min_filter: VK_FILTER_LINEAR as u8,
            mipmap_mode: 0,
            address_u: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE as u8,
            address_v: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE as u8,
            ..Default::default()
        };
        let site = SampleSiteDesc {
            img_set: 0,
            img_binding: 0,
            samp_set: 0,
            samp_binding: 0,
            is_explicit_lod: false,
            is_dref: false,
            is_arrayed: false,
            has_bias: false,
            has_offset: false,
            has_grad: false,
            has_min_lod: false,
            dim_kind: 0,
        };
        let key = SamplerCacheKey::from_bindings(&desc.images[0][0], &desc.samplers[0][0], &site);

        let h1 = cache.get_or_compile_for_shader(key, &shader_a);
        assert!(h1.is_fast_path, "expected specialized fast-path sampler");
        assert_eq!(cache.total_compilations(), 1);
        assert_eq!(cache.live_entry_count(), 1);

        // Second shader using the same descriptor state shares the compiled helper with 0 recompiles!
        let h2 = cache.get_or_compile_for_shader(key, &shader_b);
        assert!(Arc::ptr_eq(&h1, &h2));
        assert_eq!(cache.total_compilations(), 1);

        // Sample exact center (0.5, 0.5) of 2×2 bilinear texture -> average of R,G,B,W = (0.5, 0.5, 0.5, 1.0)!
        let u4 = [0.5f32, 0.25, 0.75, 0.5];
        let v4 = [0.5f32, 0.25, 0.75, 0.5];
        let mut out = [0.0f32; 16];
        unsafe {
            (h1.entry_fn)(
                &desc,
                0,
                0,
                u4.as_ptr(),
                v4.as_ptr(),
                core::ptr::null(),
                0,
                out.as_mut_ptr(),
            );
        }
        assert!((out[0] - 0.5).abs() < 1e-4);
        assert!((out[4] - 0.5).abs() < 1e-4);
        assert!((out[8] - 0.5).abs() < 1e-4);
        assert!((out[12] - 1.0).abs() < 1e-4);
        // Lane 1 at (0.25, 0.25) is texel (0,0) center -> pure Red (1, 0, 0, 1)!
        assert!((out[1] - 1.0).abs() < 1e-4);
        assert!((out[5] - 0.0).abs() < 1e-4);
        assert!((out[9] - 0.0).abs() < 1e-4);

        // Drop all shader references -> Weak cache auto-reclaims!
        drop(h1);
        drop(h2);
        shader_a.lock().unwrap().clear();
        shader_b.lock().unwrap().clear();
        assert_eq!(cache.live_entry_count(), 0);
    }

    fn r32_linear_key(
        desc: &mut DescriptorTable,
        tex_px: &mut [f32; 4],
        address: u32,
    ) -> SamplerCacheKey {
        desc.images[0][0] = DescriptorImageBinding {
            ptr: tex_px.as_mut_ptr() as *mut u8,
            size: (tex_px.len() * 4) as u64,
            width: 2,
            height: 2,
            depth: 1,
            format: VK_FORMAT_R32_SFLOAT,
            bpp: 4,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
            view_type: 1,
            swizzle: [0; 4],
            aspect_mask: 0,
            layer_stride: (tex_px.len() * 4) as u64,
            mip0_stride: 8,
            ..Default::default()
        };
        desc.samplers[0][0] = DescriptorSamplerBinding {
            mag_filter: VK_FILTER_LINEAR as u8,
            min_filter: VK_FILTER_LINEAR as u8,
            mipmap_mode: 0,
            address_u: address as u8,
            address_v: address as u8,
            border_color: 2, // OPAQUE_BLACK
            ..Default::default()
        };
        let site = SampleSiteDesc {
            img_set: 0,
            img_binding: 0,
            samp_set: 0,
            samp_binding: 0,
            is_explicit_lod: false,
            is_dref: false,
            is_arrayed: false,
            has_bias: false,
            has_offset: false,
            has_grad: false,
            has_min_lod: false,
            dim_kind: 0,
        };
        SamplerCacheKey::from_bindings(&desc.images[0][0], &desc.samplers[0][0], &site)
    }

    #[test]
    fn mirror_clamp_jit_kernel() {
        let arena = JitArenaPool::new();
        let mut tex_px = [1.0f32, 2.0, 3.0, 4.0];
        let mut desc = DescriptorTable::default();
        let key = r32_linear_key(
            &mut desc,
            &mut tex_px,
            VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE,
        );
        // Exercise the emitter directly while the production selector excludes this mode.
        assert!(!can_jit_specialize_inline(&key));
        let (_lease, sample) = build_cranelift_sampler_kernel(&arena, key).unwrap();
        let u = [-0.75f32, -0.25, 1.25, -2.25];
        let v = [0.25f32; 4];
        let mut out = [0.0; 16];
        unsafe {
            sample(
                &desc,
                0,
                0,
                u.as_ptr(),
                v.as_ptr(),
                core::ptr::null(),
                0,
                out.as_mut_ptr(),
            );
        }
        assert_eq!(&out[..4], &[2.0, 1.0, 2.0, 2.0]);
    }

    #[test]
    fn sampler_cache_cranelift_jit_arena_and_reclaim() {
        let arena = JitArenaPool::new();
        let cache = SamplerHelperCache::new_with_arena(Arc::clone(&arena));
        let shader_refs = Mutex::new(HashMap::new());

        let mut tex_px = [1.0f32, 2.0, 3.0, 4.0];
        let mut desc = DescriptorTable::default();
        let key = r32_linear_key(
            &mut desc,
            &mut tex_px,
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        );
        let h = cache.get_or_compile_for_shader(key, &shader_refs);
        assert!(
            h.is_jit_specialized,
            "expected Cranelift JIT kernel for R32F CLAMP_TO_BORDER"
        );
        assert!(arena.stats().total_live_allocs >= 1);

        let u4 = [0.5f32, 0.25, 2.0, -1.0];
        let v4 = [0.5f32, 0.25, 0.5, 0.5];
        let mut out = [0.0f32; 16];
        unsafe {
            (h.entry_fn)(
                &desc,
                0,
                0,
                u4.as_ptr(),
                v4.as_ptr(),
                core::ptr::null(),
                0,
                out.as_mut_ptr(),
            );
        }
        assert!(
            (out[0] - 2.5).abs() < 1e-4,
            "center avg should be 2.5, got {}",
            out[0]
        );
        assert!(
            (out[1] - 1.0).abs() < 1e-4,
            "(0,0) texel should be 1.0, got {}",
            out[1]
        );
        assert!(
            (out[2] - 0.0).abs() < 1e-4,
            "border clamp should be 0.0, got {}",
            out[2]
        );

        // Drop all references -> JIT arena slab allocation count must drop cleanly to 0!
        drop(h);
        shader_refs.lock().unwrap().clear();
        assert_eq!(cache.live_entry_count(), 0);
        arena.reclaim_retired();
        assert_eq!(arena.stats().total_live_allocs, 0);

        // Strided linear plane view (e.g. R8_UNORM with plane_pixel_strides[0] == 2) must
        // bypass inline JIT / fast wave samplers and step by pixel_stride == 2 cleanly.
        let mut interleaved = [10u8, 250, 20, 250, 30, 250, 40, 250]; // 2x2 Cb(even), Cr(odd)
        let mut desc_s = Box::new(DescriptorTable::default());
        desc_s.images[0][0] = DescriptorImageBinding {
            ptr: interleaved.as_mut_ptr(),
            size: interleaved.len() as u64,
            width: 2,
            height: 2,
            depth: 1,
            format: VK_FORMAT_R8_UNORM,
            bpp: 1,
            view_type: 1,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
            layer_stride: interleaved.len() as u64,
            mip0_stride: 4, // 2 texels * pixel_stride 2
            plane0_pixel_stride: 2,
            ..Default::default()
        };
        desc_s.samplers[0][0] = DescriptorSamplerBinding {
            mag_filter: 0, // NEAREST
            min_filter: 0, // NEAREST
            mipmap_mode: 0,
            address_u: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE as u8,
            address_v: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE as u8,
            ..Default::default()
        };
        let site = SampleSiteDesc {
            img_set: 0,
            img_binding: 0,
            samp_set: 0,
            samp_binding: 0,
            is_explicit_lod: false,
            is_dref: false,
            is_arrayed: false,
            has_bias: false,
            has_offset: false,
            has_grad: false,
            has_min_lod: false,
            dim_kind: 0,
        };
        let key_s =
            SamplerCacheKey::from_bindings(&desc_s.images[0][0], &desc_s.samplers[0][0], &site);
        assert!(key_s.has_pixel_stride);
        assert!(!can_jit_specialize_inline(&key_s));
        assert!(select_fast_simd_single_mip(&key_s).is_none());
        let hs = cache.get_or_compile_for_shader(key_s, &shader_refs);
        assert!(!hs.is_jit_specialized);
        assert!(!hs.is_fast_path);
        let us = [0.25f32, 0.75, 0.25, 0.75];
        let vs = [0.25f32, 0.25, 0.75, 0.75];
        let mut out_s = [0.0f32; 16];
        unsafe {
            (hs.entry_fn)(
                &*desc_s,
                0,
                0,
                us.as_ptr(),
                vs.as_ptr(),
                core::ptr::null(),
                0,
                out_s.as_mut_ptr(),
            );
        }
        for (i, exp) in [10.0f32, 20.0, 30.0, 40.0].iter().enumerate() {
            assert!(
                (out_s[i] - exp / 255.0).abs() < 1e-4,
                "strided R8_UNORM lane {i}: expected {}, got {}",
                exp / 255.0,
                out_s[i]
            );
        }
        // Wave sampler must also read the strided texels (not solid black!).
        let mut req = vrooom_tex::abi::TexWaveRequest {
            img: &desc_s.images[0][0],
            samp: &desc_s.samplers[0][0],
            lane_count: 4,
            flags: 0,
            lod_offset: 0.0,
            active_quad_mask: 0x1,
            _pad0: 0,
            _pad: [0; 8],
            data: [[0.0; vrooom_tex::abi::MAX_WAVE_LANES]; 4],
        };
        req.data[0][..4].copy_from_slice(&us);
        req.data[1][..4].copy_from_slice(&vs);
        unsafe { (hs.wave_fn)(&mut req) };
        for (i, exp) in [10.0f32, 20.0, 30.0, 40.0].iter().enumerate() {
            assert!(
                (req.data[0][i] - exp / 255.0).abs() < 1e-4,
                "strided wave R8_UNORM lane {i}: expected {}, got {}",
                exp / 255.0,
                req.data[0][i]
            );
        }
        drop(hs);
        shader_refs.lock().unwrap().clear();
    }

    #[test]
    fn cranelift_sampler_d24_exact_and_oob_alpha_and_int_border_fallback() {
        let cache = SamplerHelperCache::new();
        let shader_refs = Mutex::new(HashMap::new());
        let site = SampleSiteDesc {
            img_set: 0,
            img_binding: 0,
            samp_set: 0,
            samp_binding: 0,
            is_dref: false,
            is_arrayed: false,
            has_offset: false,
            is_explicit_lod: false,
            has_bias: false,
            has_grad: false,
            has_min_lod: false,
            dim_kind: 0,
        };

        // 1. D24_UNORM_S8_UINT `0x00FF_FFFE` must decode to `< 1.0` bit-exact with reference.
        let mut d24_tex = [0x00FF_FFFEu32; 4];
        let mut desc = Box::new(DescriptorTable::default());
        desc.images[0][0] = DescriptorImageBinding {
            ptr: d24_tex.as_mut_ptr() as *mut u8,
            size: core::mem::size_of_val(&d24_tex) as u64,
            width: 2,
            height: 2,
            depth: 1,
            format: VK_FORMAT_D24_UNORM_S8_UINT,
            bpp: 4,
            mip_count: 1,
            layer_count: 1,
            view_type: 1,
            mip0_stride: 8,
            ..Default::default()
        };
        desc.samplers[0][0] = DescriptorSamplerBinding {
            mag_filter: 0,
            min_filter: 0,
            address_u: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE as u8,
            address_v: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE as u8,
            ..Default::default()
        };
        let key_d24 =
            SamplerCacheKey::from_bindings(&desc.images[0][0], &desc.samplers[0][0], &site);
        assert!(can_jit_specialize_inline(&key_d24));
        let h_d24 = cache.get_or_compile_for_shader(key_d24, &shader_refs);
        assert!(h_d24.is_jit_specialized);
        let uv = [0.25f32; 4];
        let mut out = [0.0f32; 16];
        unsafe {
            (h_d24.entry_fn)(
                &*desc,
                0,
                0,
                uv.as_ptr(),
                uv.as_ptr(),
                core::ptr::null(),
                0,
                out.as_mut_ptr(),
            );
        }
        let expected = ((0x00FF_FFFEu32 as f64) / 16_777_215.0) as f32;
        assert_eq!(out[0].to_bits(), expected.to_bits());
        assert!(out[0] < 1.0);
        assert_eq!(out[12], 1.0);

        // 2. Truncated backing (`size == 0`) with non-alpha format (`R8_UNORM`) must return alpha = 1.0;
        //    alpha-bearing format (`RGBA8_UNORM`) must return alpha = 0.0.
        for (fmt, bpp, exp_alpha) in [
            (VK_FORMAT_R8_UNORM, 1u8, 1.0f32),
            (VK_FORMAT_R8G8B8A8_UNORM, 4u8, 0.0f32),
        ] {
            let mut d = Box::new(DescriptorTable::default());
            d.images[0][0] = DescriptorImageBinding {
                ptr: d24_tex.as_mut_ptr() as *mut u8,
                size: 0, // truncated!
                width: 2,
                height: 2,
                depth: 1,
                format: fmt,
                bpp,
                mip_count: 1,
                layer_count: 1,
                view_type: 1,
                mip0_stride: 2 * u32::from(bpp),
                ..Default::default()
            };
            d.samplers[0][0] = desc.samplers[0][0];
            let k = SamplerCacheKey::from_bindings(&d.images[0][0], &d.samplers[0][0], &site);
            let h = cache.get_or_compile_for_shader(k, &shader_refs);
            let mut o = [-1.0f32; 16];
            unsafe {
                (h.entry_fn)(
                    &*d,
                    0,
                    0,
                    uv.as_ptr(),
                    uv.as_ptr(),
                    core::ptr::null(),
                    0,
                    o.as_mut_ptr(),
                );
            }
            for lane in 0..4 {
                assert_eq!(o[lane], 0.0);
                assert_eq!(o[4 + lane], 0.0);
                assert_eq!(o[8 + lane], 0.0);
                assert_eq!(
                    o[12 + lane],
                    exp_alpha,
                    "truncated backing fmt={fmt} lane={lane} alpha mismatch"
                );
            }
        }

        // 3. INT border colors (1, 3, 5) with CLAMP_TO_BORDER must not use float-only fast paths.
        desc.samplers[0][0].address_u = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER as u8;
        desc.samplers[0][0].border_color = 3; // VK_BORDER_COLOR_INT_OPAQUE_BLACK
        let key_int_border =
            SamplerCacheKey::from_bindings(&desc.images[0][0], &desc.samplers[0][0], &site);
        assert!(!can_jit_specialize_inline(&key_int_border));

        shader_refs.lock().unwrap().clear();
    }

    #[test]
    fn cranelift_sampler_nonfinite_linear_matches_scalar() {
        let cache = SamplerHelperCache::new();
        let shader_refs = Mutex::new(HashMap::new());
        // Use R8G8_UNORM so `SamplerHelperCache` compiles via Cranelift `build_cranelift_sampler_kernel`
        // (not the pre-monomorphized RGBA8 Rust fast path).
        let mut tex = [0x40u8, 0x80, 0x20, 0xC0, 0xA0, 0x10, 0xE0, 0x60]; // 2x2 R8G8_UNORM
        let site = SampleSiteDesc {
            img_set: 0,
            img_binding: 0,
            samp_set: 0,
            samp_binding: 0,
            is_explicit_lod: false,
            is_dref: false,
            is_arrayed: false,
            has_bias: false,
            has_offset: false,
            has_grad: false,
            has_min_lod: false,
            dim_kind: 0,
        };
        let test_uvs: &[([f32; 4], [f32; 4])] = &[
            (
                [
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    f32::NAN,
                    f32::from_bits(0x7FA0_0001),
                ],
                [
                    f32::NEG_INFINITY,
                    f32::INFINITY,
                    0.5,
                    f32::from_bits(0x7FA0_0001),
                ],
            ),
            ([1.0e9, -1.0e9, 0.25, 0.75], [-1.0e9, 1.0e9, 0.75, 0.25]),
        ];
        for &addr in &[
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        ] {
            let mut desc = Box::new(DescriptorTable::default());
            desc.images[0][0] = DescriptorImageBinding {
                ptr: tex.as_mut_ptr(),
                size: tex.len() as u64,
                width: 2,
                height: 2,
                depth: 1,
                format: VK_FORMAT_R8G8_UNORM,
                bpp: 2,
                mip_count: 1,
                layer_count: 1,
                view_type: 1,
                mip0_stride: 4,
                ..Default::default()
            };
            desc.samplers[0][0] = DescriptorSamplerBinding {
                mag_filter: VK_FILTER_LINEAR as u8,
                min_filter: VK_FILTER_LINEAR as u8,
                address_u: addr as u8,
                address_v: addr as u8,
                border_color: 2, // FLOAT_OPAQUE_BLACK
                ..Default::default()
            };
            let key =
                SamplerCacheKey::from_bindings(&desc.images[0][0], &desc.samplers[0][0], &site);
            assert!(can_jit_specialize_inline(&key));
            let helper = cache.get_or_compile_for_shader(key, &shader_refs);
            assert!(
                helper.is_jit_specialized,
                "expected Cranelift-compiled sampler kernel for R8G8_UNORM addr={addr}"
            );
            for &(u4, v4) in test_uvs {
                let mut out_jit = [-1.0f32; 16];
                let mut out_ref = [-1.0f32; 16];
                let zero4 = [0.0f32; 4];
                unsafe {
                    (helper.entry_fn)(
                        &*desc,
                        0,
                        0,
                        u4.as_ptr(),
                        v4.as_ptr(),
                        zero4.as_ptr(),
                        0,
                        out_jit.as_mut_ptr(),
                    );
                    vrooom_tex::texture::vrooom_sample_2d_quad(
                        &*desc,
                        0,
                        0,
                        u4.as_ptr(),
                        v4.as_ptr(),
                        zero4.as_ptr(),
                        vrooom_tex::texture::SAMPLE_FLAG_CONST_OFFSET,
                        out_ref.as_mut_ptr(),
                    );
                }
                for i in 0..16 {
                    assert!(
                        !out_jit[i].is_nan(),
                        "Cranelift sampler produced NaN addr={addr} i={i}"
                    );
                    assert!(
                        !out_ref[i].is_nan(),
                        "Scalar sampler produced NaN addr={addr} i={i}"
                    );
                    assert!(
                        (out_jit[i] - out_ref[i]).abs() < 1e-4,
                        "Cranelift vs scalar mismatch addr={addr} i={i}: jit={} ref={}",
                        out_jit[i],
                        out_ref[i]
                    );
                }
            }
        }
        shader_refs.lock().unwrap().clear();
    }

    #[test]
    fn border_color_swizzle_jit_vs_scalar_and_gather_differential() {
        const VK_FILTER_NEAREST: u32 = 0;
        const VK_FORMAT_R8G8B8A8_UINT: u32 = 41;
        const VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK: u32 = 2;
        const VK_BORDER_COLOR_FLOAT_CUSTOM_EXT: u32 = 1_000_287_003;
        const VK_BORDER_COLOR_INT_CUSTOM_EXT: u32 = 1_000_287_004;
        const VK_IMAGE_ASPECT_COLOR_BIT: u32 = 0x1;
        const VK_IMAGE_ASPECT_STENCIL_BIT: u32 = 0x4;

        let cache = SamplerHelperCache::new();
        let shader_refs = Mutex::new(HashMap::new());
        let site = SampleSiteDesc {
            img_set: 0,
            img_binding: 0,
            samp_set: 0,
            samp_binding: 0,
            is_explicit_lod: false,
            is_dref: false,
            is_arrayed: false,
            has_bias: false,
            has_offset: false,
            has_grad: false,
            has_min_lod: false,
            dim_kind: 0,
        };

        let mut tex_4b = [128u8; 4 * 4];
        let mut tex_1b = [128u8; 4];
        let oob_u = [-0.5f32, 1.5, -2.0, 2.5];
        let oob_v = [-0.5f32, 1.5, 0.5, 0.5];
        let zero4 = [0.0f32; 4];

        // Cover RGBA8, BGRA8, R8, A8, D24S8-stencil, INT_CUSTOM, and FLOAT_CUSTOM with both
        // non-identity sampler border swizzle (must bail from inline JIT/wave fast paths and match
        // scalar + gather) and identity border swizzle.
        #[allow(clippy::type_complexity)]
        let cases: &[(u32, u32, u32, u32, [u32; 4], [u8; 4], bool, [u32; 4])] = &[
            (
                VK_FORMAT_R8G8B8A8_UNORM,
                4,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK,
                [0; 4],
                [6, 5, 4, 3], // A, B, G, R -> [1, 0, 0, 0]
                true,
                [
                    1.0f32.to_bits(),
                    0.0f32.to_bits(),
                    0.0f32.to_bits(),
                    0.0f32.to_bits(),
                ],
            ),
            (
                VK_FORMAT_R8G8B8A8_UNORM,
                4,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK,
                [0; 4],
                [3, 4, 5, 6], // identity -> inline JIT & wave fast paths remain eligible
                false,
                [
                    0.0f32.to_bits(),
                    0.0f32.to_bits(),
                    0.0f32.to_bits(),
                    1.0f32.to_bits(),
                ],
            ),
            (
                VK_FORMAT_B8G8R8A8_UNORM,
                4,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK,
                [0; 4],
                [4, 6, 2, 1], // G, A, ONE, ZERO -> [0, 1, 1, 0]
                true,
                [
                    0.0f32.to_bits(),
                    1.0f32.to_bits(),
                    1.0f32.to_bits(),
                    0.0f32.to_bits(),
                ],
            ),
            (
                VK_FORMAT_R8_UNORM,
                1,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
                [
                    0.25f32.to_bits(),
                    0.5f32.to_bits(),
                    0.75f32.to_bits(),
                    1.0f32.to_bits(),
                ],
                [6, 3, 2, 1], // A, R, ONE, ZERO -> [1.0, 0.25, 1.0, 0.0]
                true,
                [
                    1.0f32.to_bits(),
                    0.25f32.to_bits(),
                    1.0f32.to_bits(),
                    0.0f32.to_bits(),
                ],
            ),
            (
                VK_FORMAT_A8_UNORM,
                1,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
                [
                    0.1f32.to_bits(),
                    0.2f32.to_bits(),
                    0.3f32.to_bits(),
                    0.9f32.to_bits(),
                ],
                [6, 5, 4, 3], // A, B, G, R -> [0.9, 0.0, 0.0, 0.0]
                true,
                [
                    0.9f32.to_bits(),
                    0.0f32.to_bits(),
                    0.0f32.to_bits(),
                    0.0f32.to_bits(),
                ],
            ),
            (
                VK_FORMAT_D24_UNORM_S8_UINT,
                4,
                VK_IMAGE_ASPECT_STENCIL_BIT,
                VK_BORDER_COLOR_INT_CUSTOM_EXT,
                [7, 13, 29, 41],
                [3, 4, 5, 6], // identity -> [7, 0, 0, 1]
                false,
                [7, 0, 0, 1],
            ),
            (
                VK_FORMAT_D24_UNORM_S8_UINT,
                4,
                VK_IMAGE_ASPECT_STENCIL_BIT,
                VK_BORDER_COLOR_INT_CUSTOM_EXT,
                [7, 13, 29, 41],
                [6, 3, 2, 1], // A, R, ONE, ZERO -> [1, 7, 1, 0]
                true,
                [1, 7, 1, 0],
            ),
            (
                VK_FORMAT_R8G8B8A8_UINT,
                4,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_BORDER_COLOR_INT_CUSTOM_EXT,
                [11, 22, 33, 44],
                [6, 5, 4, 3], // A, B, G, R -> [44, 33, 22, 11]
                true,
                [44, 33, 22, 11],
            ),
            (
                VK_FORMAT_R8G8B8A8_UNORM,
                4,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
                [
                    0.125f32.to_bits(),
                    0.25f32.to_bits(),
                    0.5f32.to_bits(),
                    0.75f32.to_bits(),
                ],
                [5, 4, 3, 6], // B, G, R, A -> [0.5, 0.25, 0.125, 0.75]
                true,
                [
                    0.5f32.to_bits(),
                    0.25f32.to_bits(),
                    0.125f32.to_bits(),
                    0.75f32.to_bits(),
                ],
            ),
        ];

        for &(
            fmt,
            bpp,
            aspect_mask,
            border_color,
            custom_border,
            border_swizzle,
            expect_non_id,
            expected_bits,
        ) in cases
        {
            let (ptr, size) = if bpp == 1 {
                (tex_1b.as_mut_ptr(), tex_1b.len() as u64)
            } else {
                (tex_4b.as_mut_ptr(), tex_4b.len() as u64)
            };
            let mut desc = Box::new(DescriptorTable::default());
            desc.images[0][0] = DescriptorImageBinding {
                ptr,
                size,
                width: 2,
                height: 2,
                depth: 1,
                format: fmt,
                bpp: bpp as u8,
                aspect_mask: aspect_mask as u8,
                mip_count: 1,
                layer_count: 1,
                view_type: 1,
                mip0_stride: 2 * bpp,
                ..Default::default()
            };
            desc.samplers[0][0] = DescriptorSamplerBinding {
                mag_filter: VK_FILTER_NEAREST as u8,
                min_filter: VK_FILTER_NEAREST as u8,
                address_u: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER as u8,
                address_v: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER as u8,
                border_color,
                custom_border,
                border_swizzle_enable: 1,
                border_swizzle,
                ..Default::default()
            };

            let key =
                SamplerCacheKey::from_bindings(&desc.images[0][0], &desc.samplers[0][0], &site);
            assert_eq!(key.border_swizzle_mismatch, expect_non_id, "fmt={fmt}");
            if expect_non_id {
                assert!(
                    !can_jit_specialize_inline(&key),
                    "non-identity border_swizzle must bail from inline JIT (fmt={fmt})"
                );
            }
            let helper = cache.get_or_compile_for_shader(key, &shader_refs);
            if expect_non_id {
                assert!(!helper.is_jit_specialized);
            }

            let mut out_helper = [0.0f32; 16];
            let mut out_scalar = [0.0f32; 16];
            unsafe {
                (helper.entry_fn)(
                    &*desc,
                    0,
                    0,
                    oob_u.as_ptr(),
                    oob_v.as_ptr(),
                    zero4.as_ptr(),
                    0,
                    out_helper.as_mut_ptr(),
                );
                vrooom_tex::texture::vrooom_sample_2d_quad(
                    &*desc,
                    0,
                    0,
                    oob_u.as_ptr(),
                    oob_v.as_ptr(),
                    zero4.as_ptr(),
                    0,
                    out_scalar.as_mut_ptr(),
                );
            }
            for i in 0..16 {
                assert_eq!(
                    out_helper[i].to_bits(),
                    out_scalar[i].to_bits(),
                    "helper vs scalar border_swizzle mismatch fmt={fmt} i={i}"
                );
            }

            // Wave sampler must match scalar too.
            let mut req = vrooom_tex::abi::TexWaveRequest {
                img: &desc.images[0][0],
                samp: &desc.samplers[0][0],
                lane_count: 4,
                flags: 0,
                lod_offset: 0.0,
                active_quad_mask: 0x1,
                _pad0: 0,
                _pad: [0; 8],
                data: [[0.0; vrooom_tex::abi::MAX_WAVE_LANES]; 4],
            };
            req.data[0][..4].copy_from_slice(&oob_u);
            req.data[1][..4].copy_from_slice(&oob_v);
            unsafe { (helper.wave_fn)(&mut req) };

            // Differential check against explicit ground-truth bits, `border_color_for_image`,
            // wave sampler, and `vrooom_image_gather_quad`.
            let expected = vrooom_tex::texture::border_color_for_image(
                &desc.images[0][0],
                &desc.samplers[0][0],
            );
            for ch in 0..4usize {
                assert_eq!(
                    expected[ch].to_bits(),
                    expected_bits[ch],
                    "border_color_for_image ground-truth mismatch fmt={fmt} ch={ch}"
                );
                for lane in 0..4usize {
                    assert_eq!(
                        out_scalar[ch * 4 + lane].to_bits(),
                        expected_bits[ch],
                        "sample border_swizzle mismatch fmt={fmt} ch={ch} lane={lane}"
                    );
                    assert_eq!(
                        req.data[ch][lane].to_bits(),
                        expected_bits[ch],
                        "wave border_swizzle mismatch fmt={fmt} ch={ch} lane={lane}"
                    );
                }
                let mut out_gather = [0.0f32; 16];
                let comp_flags = (ch as u32) << 12;
                vrooom_tex::texture::vrooom_image_gather_quad(
                    &*desc,
                    0,
                    0,
                    oob_u.as_ptr(),
                    oob_v.as_ptr(),
                    zero4.as_ptr(),
                    comp_flags,
                    out_gather.as_mut_ptr(),
                );
                for tap in 0..4usize {
                    for lane in 0..4usize {
                        assert_eq!(
                            out_gather[tap * 4 + lane].to_bits(),
                            expected_bits[ch],
                            "gather border_swizzle mismatch fmt={fmt} ch={ch} tap={tap} lane={lane}"
                        );
                    }
                }
            }
        }
        shader_refs.lock().unwrap().clear();
    }

    /// Mip chain of `size`×`size` texels with tight mip 0 (`size * bpp`) and canonical
    /// 64-byte-aligned row strides/offsets for mips `>= 1`, populated with distinct bytes.
    fn swizzle_texels(size: u32, bpp: u32, mips: u32) -> Vec<u8> {
        let mut off = u64::from(size) * u64::from(size * bpp);
        if mips > 1 {
            off = (off + 63) & !63;
            for m in 1..mips {
                let dim = (size >> m).max(1);
                let stride = ((dim * bpp + 63) & !63).max(64);
                off = (off + u64::from(stride) * u64::from(dim) + 63) & !63;
            }
        }
        (0..off as u32)
            .map(|i| (i * 37 + (i / bpp) * 11 + 5) as u8)
            .collect()
    }

    fn swizzle_table(
        texels: *mut u8,
        len: usize,
        (format, bpp): (u32, u32),
        (size, mips): (u32, u32),
        swizzle: [u8; 4],
        samp: DescriptorSamplerBinding,
    ) -> Box<DescriptorTable> {
        let mip0_stride = size * bpp;
        let mut table = Box::new(DescriptorTable::default());
        let mut img = DescriptorImageBinding {
            ptr: texels,
            size: len as u64,
            width: size,
            height: size,
            format,
            bpp: bpp as u8,
            mip_count: mips as u8,
            swizzle,
            mip0_stride,
            ..Default::default()
        };
        let mut off = u64::from(size) * u64::from(mip0_stride);
        if mips > 1 {
            off = (off + 63) & !63;
            for m in 1..mips {
                let dim = (size >> m).max(1);
                let stride = ((dim * bpp + 63) & !63).max(64);
                img.set_mip_offset(m, off);
                off = (off + u64::from(stride) * u64::from(dim) + 63) & !63;
            }
        }
        img.layer_stride = off;
        table.images[0][0] = img;
        table.samplers[0][0] = samp;
        table
    }

    fn swizzle_sampler(filter: u32, trilinear: bool, address: u32) -> DescriptorSamplerBinding {
        DescriptorSamplerBinding {
            mag_filter: filter as u8,
            min_filter: filter as u8,
            mipmap_mode: u8::from(trilinear),
            address_u: address as u8,
            address_v: address as u8,
            max_lod: 16.0,
            ..Default::default()
        }
    }

    const SWIZZLE_SITE: SampleSiteDesc = SampleSiteDesc {
        img_set: 0,
        img_binding: 0,
        samp_set: 0,
        samp_binding: 0,
        is_explicit_lod: false,
        is_dref: false,
        is_arrayed: false,
        has_bias: false,
        has_offset: false,
        has_grad: false,
        has_min_lod: false,
        dim_kind: 0,
    };

    fn swizzle_call(
        f: SpecializedSampleFn,
        table: &DescriptorTable,
        (u, v): ([f32; 4], [f32; 4]),
        extra: [f32; 4],
        flags: u32,
    ) -> [f32; 16] {
        let mut out = [f32::from_bits(0xDEAD_BEEF); 16];
        unsafe {
            f(
                table,
                0,
                0,
                u.as_ptr(),
                v.as_ptr(),
                extra.as_ptr(),
                flags,
                out.as_mut_ptr(),
            );
        }
        out
    }

    /// 2×2 quad with exactly representable derivatives, so quad and per-lane LOD agree.
    fn swizzle_quad(u: f32, v: f32, step: f32) -> ([f32; 4], [f32; 4]) {
        ([u, u + step, u, u + step], [v, v, v + step, v + step])
    }

    /// Independent restatement of `VkComponentSwizzle` for one SoA quad result.
    fn swizzle_expected(identity: &[f32; 16], swizzle: [u8; 4]) -> [f32; 16] {
        core::array::from_fn(|i| match swizzle[i / 4] {
            0 => identity[i],
            1 => 0.0,
            2 => 1.0,
            s => identity[(s as usize - 3) * 4 + i % 4],
        })
    }

    /// The specialized sampler must equal the permuted identity-view result bit for bit and
    /// the generic scalar sampler within `tolerance` (constants bit for bit, NaN for NaN).
    fn assert_swizzle_parity(
        table: &mut DescriptorTable,
        site: &SampleSiteDesc,
        uv: ([f32; 4], [f32; 4]),
        extra: [f32; 4],
        flags: u32,
    ) -> [f32; 16] {
        let cache = SamplerHelperCache::new();
        let refs = Mutex::new(HashMap::new());
        let swizzle = table.images[0][0].swizzle;
        // The SIMD quad kernel decodes sRGB with a polynomial that is within 3.5e-4 of the
        // table the scalar sampler uses (see `simd_srgb_ch_accuracy_and_roundtrip`).
        let srgb = matches!(table.images[0][0].format, 43 | 50 | 57);
        let tolerance = if srgb { 3.51e-4 } else { 1e-6 };
        let key = SamplerCacheKey::from_bindings(&table.images[0][0], &table.samplers[0][0], site);
        let helper = cache.get_or_compile_for_shader(key, &refs);
        assert!(
            helper.is_fast_path,
            "swizzle {swizzle:?} fell back: {key:?}"
        );
        let fast = swizzle_call(helper.entry_fn, table, uv, extra, flags);
        let scalar = swizzle_call(fallback_specialized_sample, table, uv, extra, flags);

        table.images[0][0].swizzle = [0; 4];
        let key = SamplerCacheKey::from_bindings(&table.images[0][0], &table.samplers[0][0], site);
        let helper = cache.get_or_compile_for_shader(key, &refs);
        let identity = swizzle_call(helper.entry_fn, table, uv, extra, flags);
        table.images[0][0].swizzle = swizzle;

        let expected = swizzle_expected(&identity, swizzle);
        for i in 0..16 {
            let ctx = format!(
                "swizzle {swizzle:?} component {} lane {} uv {uv:?}",
                i / 4,
                i % 4
            );
            assert_eq!(
                fast[i].to_bits(),
                expected[i].to_bits(),
                "permuted identity: {ctx}"
            );
            if matches!(swizzle[i / 4], 1 | 2) {
                assert_eq!(fast[i].to_bits(), scalar[i].to_bits(), "constant: {ctx}");
            } else {
                assert!(
                    (fast[i].is_nan() && scalar[i].is_nan())
                        || fast[i] == scalar[i] // infinities
                        || (fast[i] - scalar[i]).abs() <= tolerance,
                    "scalar: {ctx}: {} vs {}",
                    fast[i],
                    scalar[i]
                );
            }
        }
        fast
    }

    /// Single-mip (nearest/bilinear) and mipmapped (nearest/trilinear) parity for `formats`.
    fn swizzle_parity_sweep(formats: &[(u32, u32)], swizzles: &[[u8; 4]]) {
        for &(format, bpp) in formats {
            // Only the RGBA8 family has a mipmapped quad fast path.
            let rgba8 = matches!(format, 37 | 43 | 44 | 50 | 51 | 57);
            for &swizzle in swizzles {
                for filter in [0, VK_FILTER_LINEAR] {
                    for mips in if rgba8 { &[1u32, 4][..] } else { &[1u32][..] } {
                        let mut texels = swizzle_texels(8, bpp, *mips);
                        let samp = swizzle_sampler(filter, filter != 0, 0);
                        let mut table = swizzle_table(
                            texels.as_mut_ptr(),
                            texels.len(),
                            (format, bpp),
                            (8, *mips),
                            swizzle,
                            samp,
                        );
                        for step in [0.0625, 0.1875, 0.25, 0.4375] {
                            for (u, v) in [(0.15625, 0.34375), (-1.25, 2.6875)] {
                                let uv = swizzle_quad(u, v, step);
                                assert_swizzle_parity(&mut table, &SWIZZLE_SITE, uv, [0.0; 4], 0);
                            }
                        }
                    }
                }
            }
        }
    }

    const SWIZZLE_RGBA8_FORMATS: [(u32, u32); 6] = [
        (VK_FORMAT_R8G8B8A8_UNORM, 4),
        (VK_FORMAT_B8G8R8A8_UNORM, 4),
        (VK_FORMAT_A8B8G8R8_UNORM_PACK32, 4),
        (VK_FORMAT_R8G8B8A8_SRGB, 4),
        (VK_FORMAT_B8G8R8A8_SRGB, 4),
        (VK_FORMAT_A8B8G8R8_SRGB_PACK32, 4),
    ];

    #[test]
    fn quad_swizzle_identity_keeps_entrypoints() {
        for swizzle in [[0; 4], [3, 4, 5, 6], [3, 0, 5, 0]] {
            for linear in [false, true] {
                let filter = u32::from(linear);
                let mut texels = swizzle_texels(8, 4, 4);
                let mut table = swizzle_table(
                    texels.as_mut_ptr(),
                    texels.len(),
                    (VK_FORMAT_R8G8B8A8_UNORM, 4),
                    (8, 1),
                    swizzle,
                    swizzle_sampler(filter, true, 0),
                );
                let key = |t: &DescriptorTable| {
                    SamplerCacheKey::from_bindings(
                        &t.images[0][0],
                        &t.samplers[0][0],
                        &SWIZZLE_SITE,
                    )
                };
                assert_eq!(key(&table).swizzle, [0; 4]);
                assert_eq!(
                    select_fast_simd_single_mip(&key(&table)).map(|f| f as usize),
                    Some(select_sample_2d_single_mip_fast(false, false, linear) as usize)
                );
                table.images[0][0].mip_count = 4;
                assert_eq!(
                    select_fast_simd_mip_rgba8(&key(&table)).map(|f| f as usize),
                    Some(vrooom_sample_2d_mip_rgba8_fast::<false, false> as *const () as usize)
                );
            }
        }
        swizzle_parity_sweep(&SWIZZLE_RGBA8_FORMATS, &[[0; 4], [3, 4, 5, 6]]);
    }

    #[test]
    fn quad_swizzle_constants_and_nan_texels() {
        let swizzles = [[1, 2, 1, 2], [2, 1, 3, 1], [1, 0, 0, 2], [2, 2, 2, 2]];
        swizzle_parity_sweep(&SWIZZLE_RGBA8_FORMATS, &swizzles);

        for filter in [0, VK_FILTER_LINEAR] {
            for swizzle in [[2, 1, 3, 4], [6, 5, 1, 2], [3, 3, 2, 1]] {
                let mut texels = [0.25f32; 16];
                texels[0] = f32::NAN;
                texels[5] = f32::from_bits(0x7FA0_0001);
                texels[10] = f32::INFINITY;
                texels[15] = -0.0;
                let mut table = swizzle_table(
                    texels.as_mut_ptr().cast(),
                    64,
                    (VK_FORMAT_R32G32B32A32_SFLOAT, 16),
                    (2, 1),
                    swizzle,
                    swizzle_sampler(filter, false, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE),
                );
                // Texel centers, one lane per texel of the 2×2 image.
                let uv = ([0.25, 0.75, 0.25, 0.75], [0.25, 0.25, 0.75, 0.75]);
                assert_swizzle_parity(&mut table, &SWIZZLE_SITE, uv, [0.0; 4], 0);
                if filter == 0 {
                    // Lane `n` reads the special value planted in channel `n` of texel `n`.
                    table.images[0][0].swizzle = [0; 4];
                    let t = assert_swizzle_parity(&mut table, &SWIZZLE_SITE, uv, [0.0; 4], 0);
                    assert!(t[0].is_nan() && t[5].is_nan());
                    assert_eq!(t[10], f32::INFINITY);
                    assert_eq!(t[15].to_bits(), (-0.0f32).to_bits());
                }
            }
        }
    }

    #[test]
    fn quad_swizzle_duplicate_channel() {
        let swizzles = [[3, 3, 3, 3], [4, 4, 4, 5], [6, 6, 6, 6], [5, 5, 3, 3]];
        swizzle_parity_sweep(&SWIZZLE_RGBA8_FORMATS, &swizzles);
        // Missing components read as (0, 0, 0, 1) before the mapping is applied.
        let formats = [
            (VK_FORMAT_R8_UNORM, 1),
            (VK_FORMAT_R8G8_UNORM, 2),
            (VK_FORMAT_D24_UNORM_S8_UINT, 4),
        ];
        let swizzles = [
            [3, 3, 3, 3],
            [4, 4, 4, 5],
            [6, 5, 4, 3],
            [3, 3, 3, 2],
            [1, 1, 1, 3],
        ];
        swizzle_parity_sweep(&formats, &swizzles);
    }

    #[test]
    fn quad_swizzle_bgra_swap() {
        swizzle_parity_sweep(
            &SWIZZLE_RGBA8_FORMATS,
            &[[5, 4, 3, 6], [5, 0, 3, 0], [5, 4, 3, 2]],
        );

        // An RGBA8 view with R and B swapped reads the same bytes as an identity BGRA8 view.
        let mut texels = swizzle_texels(8, 4, 1);
        let samp = swizzle_sampler(VK_FILTER_LINEAR, false, 0);
        let mut table = swizzle_table(
            texels.as_mut_ptr(),
            texels.len(),
            (VK_FORMAT_R8G8B8A8_UNORM, 4),
            (8, 1),
            [5, 4, 3, 6],
            samp,
        );
        let uv = swizzle_quad(0.15625, 0.34375, 0.0625);
        let swapped = assert_swizzle_parity(&mut table, &SWIZZLE_SITE, uv, [0.0; 4], 0);
        table.images[0][0].format = VK_FORMAT_B8G8R8A8_UNORM;
        table.images[0][0].swizzle = [0; 4];
        let bgra = assert_swizzle_parity(&mut table, &SWIZZLE_SITE, uv, [0.0; 4], 0);
        assert_eq!(swapped.map(f32::to_bits), bgra.map(f32::to_bits));
    }

    #[test]
    fn quad_swizzle_dref_and_unsupported_state_fall_back() {
        let mut texels = swizzle_texels(8, 4, 4);
        for mips in [1, 4] {
            let table = swizzle_table(
                texels.as_mut_ptr(),
                texels.len(),
                (VK_FORMAT_D32_SFLOAT, 4),
                (8, mips),
                [3, 3, 3, 2],
                swizzle_sampler(VK_FILTER_LINEAR, true, 0),
            );
            let base = SamplerCacheKey::from_bindings(
                &table.images[0][0],
                &table.samplers[0][0],
                &SWIZZLE_SITE,
            );
            let no_quad_path = |key: SamplerCacheKey, what: &str| {
                for format in [VK_FORMAT_D32_SFLOAT, VK_FORMAT_R8G8B8A8_UNORM] {
                    let key = SamplerCacheKey { format, ..key };
                    assert!(select_fast_simd_single_mip(&key).is_none(), "{what}");
                    assert!(select_fast_simd_mip_rgba8(&key).is_none(), "{what}");
                    assert!(!can_jit_specialize_inline(&key), "{what}");
                }
            };
            no_quad_path(
                SamplerCacheKey {
                    is_dref: true,
                    ..base
                },
                "dref",
            );
            no_quad_path(
                SamplerCacheKey {
                    is_arrayed: true,
                    ..base
                },
                "arrayed",
            );
            no_quad_path(
                SamplerCacheKey {
                    ycbcr_enable: true,
                    ..base
                },
                "ycbcr",
            );
            no_quad_path(
                SamplerCacheKey {
                    has_offset: true,
                    ..base
                },
                "offset",
            );
            no_quad_path(
                SamplerCacheKey {
                    is_stencil: true,
                    ..base
                },
                "stencil",
            );
            no_quad_path(
                SamplerCacheKey {
                    has_pixel_stride: true,
                    ..base
                },
                "pixel stride",
            );
            no_quad_path(
                SamplerCacheKey {
                    swizzle: [7, 0, 0, 0],
                    ..base
                },
                "invalid swizzle",
            );
            assert!(select_fast_simd_mip_rgba8(&SamplerCacheKey {
                format: VK_FORMAT_R8G8B8A8_UNORM,
                has_grad: true,
                ..base
            })
            .is_none());
            assert_eq!(
                select_fast_wave_sampler(&base) as usize,
                vrooom_sample_wave_fallback as *const () as usize
            );
        }
    }

    #[test]
    fn quad_swizzle_integer_constants() {
        const VK_FORMAT_R8G8B8A8_UINT: u32 = 41;
        let mut texels = [7u8, 8, 9, 10];
        let table = swizzle_table(
            texels.as_mut_ptr(),
            4,
            (VK_FORMAT_R8G8B8A8_UINT, 4),
            (1, 1),
            [2, 1, 3, 5],
            swizzle_sampler(0, false, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE),
        );
        let cache = SamplerHelperCache::new();
        let refs = Mutex::new(HashMap::new());
        let key = SamplerCacheKey::from_bindings(
            &table.images[0][0],
            &table.samplers[0][0],
            &SWIZZLE_SITE,
        );
        let helper = cache.get_or_compile_for_shader(key, &refs);
        assert!(!helper.is_fast_path);
        let uv = ([0.5; 4], [0.5; 4]);
        let out = swizzle_call(helper.entry_fn, &table, uv, [0.0; 4], 0).map(f32::to_bits);
        assert_eq!(out, [1, 1, 1, 1, 0, 0, 0, 0, 7, 7, 7, 7, 9, 9, 9, 9]);
    }

    /// With `border_swizzle_enable` the scalar sampler maps border texels through the sampler's
    /// `border_swizzle` instead of the view swizzle. The kernel maps every tap through the view
    /// swizzle, so it may only be used when the two name the same mapping.
    fn border_color_swizzle_cases() {
        let argb = [6, 3, 4, 5];
        // (view swizzle, border swizzle, kernel allowed)
        let cases = [
            // Identity sampler swizzle on a swizzled view.
            (argb, [0; 4], false),
            (argb, [3, 4, 5, 6], false),
            ([5, 4, 3, 2], [0; 4], false),
            // Different mappings.
            (argb, [5, 4, 3, 6], false),
            ([0; 4], argb, false),
            // The same mapping, also when spelled differently.
            ([0; 4], [3, 4, 5, 6], true),
            (argb, argb, true),
            ([3, 3, 3, 3], [0, 3, 3, 3], true),
            ([5, 4, 3, 2], [5, 4, 3, 2], true),
        ];
        let cache = SamplerHelperCache::new();
        let refs = Mutex::new(HashMap::new());
        // Every helper stays alive, so a cache key that ignored the sampler mapping would reuse one.
        let mut alive = Vec::new();
        for (format, bpp) in [
            (VK_FORMAT_R8G8B8A8_UNORM, 4),
            (VK_FORMAT_B8G8R8A8_UNORM, 4),
            (VK_FORMAT_R8_UNORM, 1),
            (VK_FORMAT_R8G8_UNORM, 2),
        ] {
            let mut texels = swizzle_texels(8, bpp, 1);
            // Opaque black first: it shows a wrong mapping most directly.
            for border_color in [2, 0, 4] {
                for filter in [0, VK_FILTER_LINEAR] {
                    for (swizzle, border_swizzle, kernel) in cases {
                        let mut samp =
                            swizzle_sampler(filter, false, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER);
                        samp.border_color = border_color;
                        samp.border_swizzle_enable = 1;
                        samp.border_swizzle = border_swizzle;
                        let table = swizzle_table(
                            texels.as_mut_ptr(),
                            texels.len(),
                            (format, bpp),
                            (8, 1),
                            swizzle,
                            samp,
                        );
                        let key = SamplerCacheKey::from_bindings(
                            &table.images[0][0],
                            &table.samplers[0][0],
                            &SWIZZLE_SITE,
                        );
                        let helper = cache.get_or_compile_for_shader(key, &refs);
                        let ctx = format!(
                            "format {format} border {border_color} view {swizzle:?} sampler {border_swizzle:?}"
                        );
                        // Fully inside, straddling the edge, and fully outside.
                        for (u, v) in [(0.5, 0.5), (-0.03125, 0.96875), (-2.0, 3.0)] {
                            let uv = swizzle_quad(u, v, 0.0625);
                            let out = swizzle_call(helper.entry_fn, &table, uv, [0.0; 4], 0);
                            let scalar =
                                swizzle_call(fallback_specialized_sample, &table, uv, [0.0; 4], 0);
                            for i in 0..16 {
                                assert!(
                                    (out[i] - scalar[i]).abs() <= 1e-6,
                                    "{ctx} uv {uv:?} component {} lane {}: {} vs {}",
                                    i / 4,
                                    i % 4,
                                    out[i],
                                    scalar[i]
                                );
                            }
                        }
                        assert_eq!(helper.is_jit_specialized, kernel, "{ctx}");
                        alive.push(helper);
                    }
                }
            }
        }
        // Distinct keys carry distinct content tags.
        for (i, a) in alive.iter().enumerate() {
            for b in &alive[..i] {
                assert_eq!(a.key == b.key, a.state_hash == b.state_hash);
            }
        }
    }

    #[test]
    fn quad_swizzle_border() {
        border_color_swizzle_cases();
        for (format, bpp) in [
            (VK_FORMAT_R8G8B8A8_UNORM, 4),
            (VK_FORMAT_B8G8R8A8_UNORM, 4),
            (VK_FORMAT_R8_UNORM, 1),
            (VK_FORMAT_R8G8_UNORM, 2),
        ] {
            let mut texels = swizzle_texels(8, bpp, 1);
            for border_color in [0, 2, 4] {
                for filter in [0, VK_FILTER_LINEAR] {
                    for swizzle in [[6, 5, 4, 3], [2, 3, 1, 6], [3, 3, 3, 3], [5, 4, 3, 2]] {
                        let mut samp =
                            swizzle_sampler(filter, false, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER);
                        samp.border_color = border_color;
                        let mut table = swizzle_table(
                            texels.as_mut_ptr(),
                            texels.len(),
                            (format, bpp),
                            (8, 1),
                            swizzle,
                            samp,
                        );
                        // Fully inside, straddling the edge, and fully outside.
                        for (u, v) in [(0.5, 0.5), (-0.03125, 0.96875), (-2.0, 3.0)] {
                            let uv = swizzle_quad(u, v, 0.0625);
                            assert_swizzle_parity(&mut table, &SWIZZLE_SITE, uv, [0.0; 4], 0);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn quad_swizzle_cache_key_separates_views() {
        for (format, bpp) in [(VK_FORMAT_R8G8B8A8_UNORM, 4), (VK_FORMAT_R8G8_UNORM, 2)] {
            let mut texels = swizzle_texels(8, bpp, 1);
            let cache = SamplerHelperCache::new();
            let refs = Mutex::new(HashMap::new());
            let uv = swizzle_quad(0.15625, 0.34375, 0.0625);
            let mut seen: Vec<(Arc<CompiledSamplerHelper>, [u32; 16])> = Vec::new();
            for swizzle in [[0; 4], [4, 3, 0, 0], [2, 3, 1, 4]] {
                let table = swizzle_table(
                    texels.as_mut_ptr(),
                    texels.len(),
                    (format, bpp),
                    (8, 1),
                    swizzle,
                    swizzle_sampler(VK_FILTER_LINEAR, false, 0),
                );
                let key = SamplerCacheKey::from_bindings(
                    &table.images[0][0],
                    &table.samplers[0][0],
                    &SWIZZLE_SITE,
                );
                let helper = cache.get_or_compile_for_shader(key, &refs);
                let out = swizzle_call(helper.entry_fn, &table, uv, [0.0; 4], 0);
                let scalar = swizzle_call(fallback_specialized_sample, &table, uv, [0.0; 4], 0);
                for i in 0..16 {
                    assert!(
                        (out[i] - scalar[i]).abs() <= 1e-6,
                        "format {format} {swizzle:?}"
                    );
                }
                let out = out.map(f32::to_bits);
                for (other, other_out) in &seen {
                    assert!(!Arc::ptr_eq(&helper, other));
                    assert_ne!(helper.state_hash, other.state_hash);
                    assert_ne!(&out, other_out);
                }
                seen.push((helper, out));
            }
        }
    }

    #[test]
    fn quad_swizzle_null_and_truncated_backing_apply_mapping_once() {
        let mut texels = swizzle_texels(8, 4, 4);
        let swizzle = [2, 3, 4, 1];
        let uv = swizzle_quad(0.15625, 0.34375, 0.1875);
        for (format, bpp) in [
            (VK_FORMAT_R8G8B8A8_UNORM, 4),
            (VK_FORMAT_B8G8R8A8_SRGB, 4),
            (VK_FORMAT_R8_UNORM, 1),
            (VK_FORMAT_R32G32B32A32_SFLOAT, 16),
        ] {
            for chroma_flags in [0, IMG_CHROMA_UNCACHED_RO] {
                if chroma_flags != 0 && !matches!(format, 37 | 50) {
                    continue;
                }
                let mut table = swizzle_table(
                    texels.as_mut_ptr(),
                    0,
                    (format, bpp),
                    (8, 1),
                    swizzle,
                    swizzle_sampler(VK_FILTER_LINEAR, true, 0),
                );
                table.images[0][0].chroma_flags = chroma_flags;
                // The mapping sees zero texels: only ONE yields 1, and R stays 0 behind it.
                let out = assert_swizzle_parity(&mut table, &SWIZZLE_SITE, uv, [0.0; 4], 0);
                assert_eq!(out[..4], [1.0; 4]);
                assert_eq!(out[4..], [0.0; 12]);

                // A null descriptor is zero in every component, before any mapping.
                let key = SamplerCacheKey::from_bindings(
                    &table.images[0][0],
                    &table.samplers[0][0],
                    &SWIZZLE_SITE,
                );
                let cache = SamplerHelperCache::new();
                let helper = cache.get_or_compile_for_shader(key, &Mutex::new(HashMap::new()));
                table.images[0][0].ptr = core::ptr::null_mut();
                let out = swizzle_call(helper.entry_fn, &table, uv, [0.0; 4], 0);
                assert_eq!(out.map(f32::to_bits), [0; 16]);
            }
        }

        // Trilinear between a valid mip 0 and a truncated mip 1, then a null mipmapped view.
        for format in [VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_B8G8R8A8_SRGB] {
            let mut table = swizzle_table(
                texels.as_mut_ptr(),
                8 * 8 * 4,
                (format, 4),
                (8, 4),
                swizzle,
                swizzle_sampler(VK_FILTER_LINEAR, true, 0),
            );
            assert_swizzle_parity(&mut table, &SWIZZLE_SITE, uv, [0.0; 4], 0);
            let key = SamplerCacheKey::from_bindings(
                &table.images[0][0],
                &table.samplers[0][0],
                &SWIZZLE_SITE,
            );
            let sample = select_fast_simd_mip_rgba8(&key).expect("mipmapped quad path");
            table.images[0][0].ptr = core::ptr::null_mut();
            let out = swizzle_call(sample, &table, uv, [0.0; 4], 0);
            assert_eq!(out.map(f32::to_bits), [0; 16]);
        }
    }

    #[test]
    fn quad_swizzle_uncached_tile_cache() {
        // 256×256 spans four 128×128 cache tiles.
        let mut texels = swizzle_texels(256, 4, 1);
        SharedCachePool::invalidate_textures_if_init();
        for format in [VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_B8G8R8A8_SRGB] {
            for filter in [0, VK_FILTER_LINEAR] {
                for swizzle in [[5, 4, 3, 2], [2, 3, 1, 6], [4, 4, 4, 4]] {
                    let mut table = swizzle_table(
                        texels.as_mut_ptr(),
                        texels.len(),
                        (format, 4),
                        (256, 1),
                        swizzle,
                        swizzle_sampler(filter, false, 0),
                    );
                    table.images[0][0].chroma_flags = IMG_CHROMA_UNCACHED_RO;
                    let key = SamplerCacheKey::from_bindings(
                        &table.images[0][0],
                        &table.samplers[0][0],
                        &SWIZZLE_SITE,
                    );
                    assert!(key.is_uncached_ro);
                    // Must select the tile-cached swizzled variant, not the raw uncached one.
                    let selected = select_fast_simd_single_mip(&key).expect("fast simd single mip");
                    let bgra = format == VK_FORMAT_B8G8R8A8_SRGB;
                    let srgb = format == VK_FORMAT_B8G8R8A8_SRGB;
                    let linear = filter == VK_FILTER_LINEAR;
                    let expected_fn: SpecializedSampleFn = match (bgra, srgb, linear) {
                        (false, false, false) => {
                            vrooom_sample_2d_single_mip_swizzled::<false, false, false, true>
                        }
                        (false, false, true) => {
                            vrooom_sample_2d_single_mip_swizzled::<false, false, true, true>
                        }
                        (true, true, false) => {
                            vrooom_sample_2d_single_mip_swizzled::<true, true, false, true>
                        }
                        (true, true, true) => {
                            vrooom_sample_2d_single_mip_swizzled::<true, true, true, true>
                        }
                        _ => unreachable!(),
                    };
                    assert_eq!(selected as usize, expected_fn as usize);
                    // Inside one tile, straddling all four tiles, and wrapping around the edge.
                    for origin in [32.5 / 256.0, 127.5 / 256.0, 255.5 / 256.0] {
                        let uv = swizzle_quad(origin, origin, 1.0 / 256.0);
                        assert_swizzle_parity(&mut table, &SWIZZLE_SITE, uv, [0.0; 4], 0);
                    }
                }
            }
        }
    }

    #[test]
    fn quad_swizzle_lod_aniso_and_adversarial_coords() {
        let swizzles = [[5, 4, 3, 2], [2, 3, 3, 1], [6, 6, 6, 6]];
        for format in [VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_B8G8R8A8_SRGB] {
            for swizzle in swizzles {
                // One leading byte leaves every texel misaligned.
                let mut texels = vec![0u8];
                texels.extend(swizzle_texels(8, 4, 4));
                let len = texels.len() - 1;
                let ptr = unsafe { texels.as_mut_ptr().add(1) };
                let samp = swizzle_sampler(VK_FILTER_LINEAR, true, 0);
                let mut table = swizzle_table(ptr, len, (format, 4), (8, 4), swizzle, samp);
                let uv = swizzle_quad(0.15625, 0.34375, 0.0625);

                let explicit = SampleSiteDesc {
                    is_explicit_lod: true,
                    ..SWIZZLE_SITE
                };
                for lods in [[0.0; 4], [1.25; 4], [-1.0, 0.5, 1.75, 9.0]] {
                    let flags = SAMPLE_FLAG_EXPLICIT_LOD;
                    assert_swizzle_parity(&mut table, &explicit, uv, lods, flags);
                }
                let bias = SampleSiteDesc {
                    has_bias: true,
                    ..SWIZZLE_SITE
                };
                for biases in [[1.5; 4], [0.0, 0.5, 1.75, -3.0]] {
                    assert_swizzle_parity(&mut table, &bias, uv, biases, SAMPLE_FLAG_BIAS);
                }
                table.samplers[0][0].anisotropy_enable = 1;
                table.samplers[0][0].max_anisotropy = 4.0;
                let stretched = ([0.125, 0.625, 0.125, 0.625], [0.25, 0.25, 0.3125, 0.3125]);
                assert_swizzle_parity(&mut table, &SWIZZLE_SITE, stretched, [0.0; 4], 0);
                table.samplers[0][0].anisotropy_enable = 0;

                // REPEAT has no meaningful texel for coordinates beyond the i32 range.
                table.images[0][0].mip_count = 1;
                table.samplers[0][0].address_u = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE as u8;
                for u in [
                    [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0],
                    [
                        f32::from_bits(0x7FA0_0001),
                        1.0e30,
                        1_073_741_824.0,
                        -1_073_741_824.0,
                    ],
                ] {
                    let uv = (u, [0.375; 4]);
                    assert_swizzle_parity(&mut table, &SWIZZLE_SITE, uv, [0.0; 4], 0);
                }
            }
        }
    }
}
