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

//! Optional compile-time (`--features workload-hist`) zero-contention runtime histograms
//! covering:
//! 1. Texture sampling (`OpImageSample*`: format, filter, mip, address mode, flags, fast vs fallback path)
//! 2. Image fetch / gather / read / write (`OpImageFetch`, `OpImageGather`, `OpImageRead`, `OpImageWrite`, `subpassLoad`)
//! 3. Framebuffer / ROP / Depth-Stencil / Clear / Resolve / Blit access modes
//!
//! When the `workload-hist` Cargo feature is disabled (the default), every recording helper
//! compiles to an empty `#[inline(always)]` no-op with zero runtime or code-size overhead.

use crate::abi::{DescriptorImageBinding, DescriptorSamplerBinding, TexWaveRequest};

pub const CAT_TEX_SAMPLE: u8 = 1;
pub const CAT_IMG_OP: u8 = 2;
pub const CAT_FB_OP: u8 = 3;

/// Execution path classification for `OpImageSample*`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SamplePath {
    WaveSimd = 0,
    WaveAniso = 1,
    WaveCompressed = 2,
    WaveCachedRo = 3,
    InlineJit = 4,
    QuadSimd = 5,
    QuadJit = 6,
    QuadFast = 7,
    WaveFallbackUnsupported = 8,
    WaveFallbackNonUniform = 9,
    QuadGeneric = 10,
}

impl SamplePath {
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::WaveSimd,
            1 => Self::WaveAniso,
            2 => Self::WaveCompressed,
            3 => Self::WaveCachedRo,
            4 => Self::InlineJit,
            5 => Self::QuadSimd,
            6 => Self::QuadJit,
            7 => Self::QuadFast,
            8 => Self::WaveFallbackUnsupported,
            9 => Self::WaveFallbackNonUniform,
            _ => Self::QuadGeneric,
        }
    }

    pub const fn is_fast(self) -> bool {
        !matches!(
            self,
            Self::WaveFallbackUnsupported | Self::WaveFallbackNonUniform | Self::QuadGeneric
        )
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::WaveSimd => "WAVE_SIMD",
            Self::WaveAniso => "WAVE_ANISO",
            Self::WaveCompressed => "WAVE_COMP",
            Self::WaveCachedRo => "WAVE_RO_CACHE",
            Self::InlineJit => "INLINE_JIT",
            Self::QuadSimd => "QUAD_SIMD",
            Self::QuadJit => "QUAD_JIT",
            Self::QuadFast => "QUAD_FAST",
            Self::WaveFallbackUnsupported => "FB_WAVE_UNSUP",
            Self::WaveFallbackNonUniform => "FB_WAVE_NONUNI",
            Self::QuadGeneric => "FB_QUAD_GEN",
        }
    }
}

/// Operation kind for `CAT_IMG_OP`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ImgOpKind {
    Fetch = 0,
    Gather = 1,
    Read = 2,
    Write = 3,
    SubpassLoad = 4,
}

impl ImgOpKind {
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Fetch,
            1 => Self::Gather,
            2 => Self::Read,
            3 => Self::Write,
            _ => Self::SubpassLoad,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Fetch => "FETCH",
            Self::Gather => "GATHER",
            Self::Read => "READ",
            Self::Write => "WRITE",
            Self::SubpassLoad => "SUBPASS",
        }
    }
}

/// Execution path classification for `CAT_IMG_OP`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ImgOpPath {
    InlineJit = 0,
    QuadFast = 1,
    Generic = 2,
}

impl ImgOpPath {
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::InlineJit,
            1 => Self::QuadFast,
            _ => Self::Generic,
        }
    }

    pub const fn is_fast(self) -> bool {
        !matches!(self, Self::Generic)
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::InlineJit => "INLINE_JIT",
            Self::QuadFast => "QUAD_FAST",
            Self::Generic => "FALLBACK_GEN",
        }
    }
}

/// Operation kind for `CAT_FB_OP`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FbOpKind {
    RopColor = 0,
    RopDs = 1,
    ClearColor = 2,
    ClearDs = 3,
    ResolveColor = 4,
    ResolveDs = 5,
    Blit = 6,
}

impl FbOpKind {
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::RopColor,
            1 => Self::RopDs,
            2 => Self::ClearColor,
            3 => Self::ClearDs,
            4 => Self::ResolveColor,
            5 => Self::ResolveDs,
            _ => Self::Blit,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::RopColor => "ROP_COLOR",
            Self::RopDs => "ROP_DS",
            Self::ClearColor => "CLEAR_COLOR",
            Self::ClearDs => "CLEAR_DS",
            Self::ResolveColor => "RESOLVE_COLOR",
            Self::ResolveDs => "RESOLVE_DS",
            Self::Blit => "BLIT",
        }
    }
}

/// Execution path classification for `CAT_FB_OP`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FbPath {
    TileCacheFast = 0,
    TileCacheGen = 1,
    Msaa4TileCache = 2,
    DirectFbFast = 3,
    DirectFbGen = 4,
    Msaa4DirectFb = 5,
    FastClearArm = 6,
    FastClearResolve = 7,
    EagerClearPar = 8,
    EagerClearInline = 9,
    DirectResolveCache = 10,
    ResolveFast = 11,
    ResolveGeneric = 12,
    BlitFast = 13,
    BlitGeneric = 14,
    DirtyClearPar = 15,
    StencilSkip = 16,
}

impl FbPath {
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::TileCacheFast,
            1 => Self::TileCacheGen,
            2 => Self::Msaa4TileCache,
            3 => Self::DirectFbFast,
            4 => Self::DirectFbGen,
            5 => Self::Msaa4DirectFb,
            6 => Self::FastClearArm,
            7 => Self::FastClearResolve,
            8 => Self::EagerClearPar,
            9 => Self::EagerClearInline,
            10 => Self::DirectResolveCache,
            11 => Self::ResolveFast,
            12 => Self::ResolveGeneric,
            13 => Self::BlitFast,
            14 => Self::BlitGeneric,
            15 => Self::DirtyClearPar,
            _ => Self::StencilSkip,
        }
    }

    pub const fn is_fast(self) -> bool {
        !matches!(
            self,
            Self::TileCacheGen
                | Self::DirectFbGen
                | Self::Msaa4DirectFb
                | Self::EagerClearPar
                | Self::EagerClearInline
                | Self::ResolveGeneric
                | Self::BlitGeneric
        )
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::TileCacheFast => "TILE_FAST",
            Self::TileCacheGen => "TILE_GEN",
            Self::Msaa4TileCache => "MSAA4_TILE",
            Self::DirectFbFast => "DIRECT_FAST",
            Self::DirectFbGen => "DIRECT_GEN",
            Self::Msaa4DirectFb => "MSAA4_DIRECT",
            Self::FastClearArm => "FAST_CLR_ARM",
            Self::FastClearResolve => "FAST_CLR_RES",
            Self::EagerClearPar => "EAGER_CLR_PAR",
            Self::EagerClearInline => "EAGER_CLR_SER",
            Self::DirectResolveCache => "DIR_RES_CACHE",
            Self::ResolveFast => "RESOLVE_FAST",
            Self::ResolveGeneric => "RESOLVE_GEN",
            Self::BlitFast => "BLIT_FAST",
            Self::BlitGeneric => "BLIT_GEN",
            Self::DirtyClearPar => "DIRTY_CLR_PAR",
            Self::StencilSkip => "STENCIL_SKIP",
        }
    }
}

/// Pack a `CAT_TEX_SAMPLE` key from runtime image + sampler bindings and sample flags.
#[inline(always)]
pub fn pack_tex_sample_key(
    path: SamplePath,
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    flags: u32,
) -> (u64, u64) {
    use crate::abi::IMG_CHROMA_UNCACHED_RO;
    use crate::texture::{
        SAMPLE_FLAG_ARRAYED, SAMPLE_FLAG_BIAS, SAMPLE_FLAG_CONST_OFFSET, SAMPLE_FLAG_DIM_1D,
        SAMPLE_FLAG_DIM_3D, SAMPLE_FLAG_DIM_CUBE, SAMPLE_FLAG_DREF, SAMPLE_FLAG_EXPLICIT_LOD,
        SAMPLE_FLAG_HAS_GRAD, SAMPLE_FLAG_HAS_MIN_LOD,
    };

    let dim_code: u64 = match img.view_type {
        0 => 1, // 1D
        2 => 2, // 3D
        3 => 3, // Cube
        4 => 4, // 1DArray
        5 => 5, // 2DArray
        6 => 6, // CubeArray
        7 => 7, // Buffer
        _ => {
            if (flags & SAMPLE_FLAG_DIM_CUBE) != 0 {
                if (flags & SAMPLE_FLAG_ARRAYED) != 0 {
                    6
                } else {
                    3
                }
            } else if (flags & SAMPLE_FLAG_DIM_3D) != 0 {
                2
            } else if (flags & SAMPLE_FLAG_DIM_1D) != 0 {
                if (flags & SAMPLE_FLAG_ARRAYED) != 0 {
                    4
                } else {
                    1
                }
            } else if (flags & SAMPLE_FLAG_ARRAYED) != 0 {
                5
            } else {
                0 // 2D
            }
        }
    };

    let swiz_non_id = !((img.swizzle[0] == 0 || img.swizzle[0] == 3)
        && (img.swizzle[1] == 0 || img.swizzle[1] == 4)
        && (img.swizzle[2] == 0 || img.swizzle[2] == 5)
        && (img.swizzle[3] == 0 || img.swizzle[3] == 6));

    let layout_bits = (img.layout_kind as u64).min(3);
    let au = (samp.address_u as u64).min(7);
    let av = (samp.address_v as u64).min(7);

    let mut k0 = (CAT_TEX_SAMPLE as u64)
        | ((path as u64) << 3)
        | ((dim_code & 0xF) << 8)
        | ((img.format as u64) << 12);

    if samp.mag_filter == 1 {
        k0 |= 1u64 << 44;
    }
    if samp.min_filter == 1 {
        k0 |= 1u64 << 45;
    }
    if samp.mipmap_mode == 1 {
        k0 |= 1u64 << 46;
    }
    if img.mip_count > 1 {
        k0 |= 1u64 << 47;
    }
    k0 |= (au & 0x7) << 48;
    k0 |= (av & 0x7) << 51;
    if (flags & SAMPLE_FLAG_EXPLICIT_LOD) != 0 {
        k0 |= 1u64 << 54;
    }
    if (flags & SAMPLE_FLAG_DREF) != 0 {
        k0 |= 1u64 << 55;
    }
    if samp.anisotropy_enable != 0 && samp.max_anisotropy > 1.0 {
        k0 |= 1u64 << 56;
    }
    if (img.chroma_flags & IMG_CHROMA_UNCACHED_RO) != 0 {
        k0 |= 1u64 << 57;
    }
    if (flags & SAMPLE_FLAG_BIAS) != 0 {
        k0 |= 1u64 << 58;
    }
    if (flags & SAMPLE_FLAG_CONST_OFFSET) != 0 {
        k0 |= 1u64 << 59;
    }
    if (flags & SAMPLE_FLAG_HAS_GRAD) != 0 {
        k0 |= 1u64 << 60;
    }
    k0 |= (layout_bits & 0x3) << 61;
    if swiz_non_id {
        k0 |= 1u64 << 63;
    }

    let mut k1 = 0u64;
    if samp.unnormalized != 0 {
        k1 |= 1 << 0;
    }
    if (flags & SAMPLE_FLAG_HAS_MIN_LOD) != 0 {
        k1 |= 1 << 1;
    }
    let is_stencil =
        img.format == 127 || ((img.aspect_mask & 0x4) != 0 && (img.aspect_mask & 0x2) == 0);
    if is_stencil {
        k1 |= 1 << 2;
    }
    if samp.compare_enable != 0 {
        k1 |= 1 << 3;
    }
    if samp.ycbcr_enable != 0 {
        k1 |= 1 << 4;
    }
    (k0, k1)
}

/// Pack a `CAT_IMG_OP` key for fetch/gather/read/write/subpassLoad.
#[inline(always)]
pub fn pack_img_op_key(
    op: ImgOpKind,
    path: ImgOpPath,
    format: u32,
    samples: u32,
    dim_code: u8,
    is_stencil: bool,
    uncached: bool,
    has_lod: bool,
    swizzled: bool,
    layout_kind: u8,
) -> (u64, u64) {
    let mut k0 = (CAT_IMG_OP as u64)
        | ((path as u64) << 3)
        | (((op as u64) & 0xF) << 8)
        | ((format as u64) << 12);
    k0 |= ((samples.min(15) as u64) & 0xF) << 44;
    k0 |= ((dim_code.min(15) as u64) & 0xF) << 48;
    if is_stencil {
        k0 |= 1u64 << 52;
    }
    if uncached {
        k0 |= 1u64 << 53;
    }
    if has_lod {
        k0 |= 1u64 << 54;
    }
    if swizzled {
        k0 |= 1u64 << 55;
    }
    k0 |= ((layout_kind.min(3) as u64) & 0x3) << 56;
    (k0, 0)
}

/// Pack a `CAT_FB_OP` key for ROP, clear, resolve, or blit.
#[inline(always)]
pub fn pack_fb_op_key(
    op: FbOpKind,
    path: FbPath,
    format: u32,
    samples: u32,
    mode: u8,
    uncached: bool,
    extra_flag: bool,
) -> (u64, u64) {
    let mut k0 = (CAT_FB_OP as u64)
        | ((path as u64) << 3)
        | (((op as u64) & 0xF) << 8)
        | ((format as u64) << 12);
    k0 |= ((samples.min(15) as u64) & 0xF) << 44;
    k0 |= ((mode.min(63) as u64) & 0x3F) << 48;
    if uncached {
        k0 |= 1u64 << 54;
    }
    if extra_flag {
        k0 |= 1u64 << 55;
    }
    (k0, 0)
}

#[cfg(feature = "workload-hist")]
mod enabled {
    use super::*;
    use core::sync::atomic::{AtomicU64, Ordering};
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};

    const SLOTS: usize = 2048;
    const SLOT_MASK: usize = SLOTS - 1;

    struct HistSlot {
        k0: AtomicU64,
        k1: AtomicU64,
        calls: AtomicU64,
        units: AtomicU64,
    }

    impl HistSlot {
        const fn zero() -> Self {
            Self {
                k0: AtomicU64::new(0),
                k1: AtomicU64::new(0),
                calls: AtomicU64::new(0),
                units: AtomicU64::new(0),
            }
        }
    }

    struct ThreadHist {
        slots: Box<[HistSlot; SLOTS]>,
        overflow: Mutex<HashMap<(u64, u64), (u64, u64)>>,
    }

    impl ThreadHist {
        fn new() -> Arc<Self> {
            let mut v = Vec::with_capacity(SLOTS);
            for _ in 0..SLOTS {
                v.push(HistSlot::zero());
            }
            let slots: Box<[HistSlot; SLOTS]> = v.into_boxed_slice().try_into().ok().unwrap();
            let arc = Arc::new(Self {
                slots,
                overflow: Mutex::new(HashMap::new()),
            });
            REGISTRY
                .get_or_init(|| Mutex::new(Vec::new()))
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(Arc::clone(&arc));
            arc
        }

        #[inline(always)]
        fn record(&self, k0: u64, k1: u64, calls: u64, units: u64) {
            if k0 == 0 {
                return;
            }
            let mut idx = (mix64(k0 ^ k1.wrapping_mul(0x9E37_79B9_7F4A_7C15)) as usize) & SLOT_MASK;
            for _ in 0..32 {
                let s = &self.slots[idx];
                let cur0 = s.k0.load(Ordering::Relaxed);
                if cur0 == k0 && s.k1.load(Ordering::Relaxed) == k1 {
                    s.calls.store(
                        s.calls.load(Ordering::Relaxed).wrapping_add(calls),
                        Ordering::Relaxed,
                    );
                    s.units.store(
                        s.units.load(Ordering::Relaxed).wrapping_add(units),
                        Ordering::Relaxed,
                    );
                    return;
                }
                if cur0 == 0 {
                    s.k1.store(k1, Ordering::Relaxed);
                    s.calls.store(calls, Ordering::Relaxed);
                    s.units.store(units, Ordering::Relaxed);
                    s.k0.store(k0, Ordering::Release);
                    return;
                }
                idx = (idx + 1) & SLOT_MASK;
            }
            let mut ov = self.overflow.lock().unwrap_or_else(|e| e.into_inner());
            let e = ov.entry((k0, k1)).or_insert((0, 0));
            e.0 = e.0.wrapping_add(calls);
            e.1 = e.1.wrapping_add(units);
        }
    }

    static REGISTRY: OnceLock<Mutex<Vec<Arc<ThreadHist>>>> = OnceLock::new();
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    static ATEXIT_INSTALLED: core::sync::atomic::AtomicBool =
        core::sync::atomic::AtomicBool::new(false);
    static DUMPED_ON_EXIT: core::sync::atomic::AtomicBool =
        core::sync::atomic::AtomicBool::new(false);
    static LAST_PERIODIC_MS: AtomicU64 = AtomicU64::new(0);
    static START_INSTANT: OnceLock<std::time::Instant> = OnceLock::new();

    extern "C" fn hist_atexit_dump() {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if !DUMPED_ON_EXIT.swap(true, Ordering::AcqRel) {
                dump_workload_histograms();
            }
        }));
    }

    pub fn dump_workload_histograms_on_drop() {
        if !DUMPED_ON_EXIT.swap(true, Ordering::AcqRel) {
            dump_workload_histograms();
        }
    }

    /// Periodic snapshot (every 2s) to `VROOOM_HIST_FILE` (or stderr when `VROOOM_HIST=periodic`)
    /// so processes that exit via `_exit()` / `SIGTERM` (e.g. Chrome GPU process) still emit
    /// an up-to-date histogram.
    #[inline]
    pub fn maybe_dump_periodic() {
        let start = START_INSTANT.get_or_init(std::time::Instant::now);
        let now_ms = start.elapsed().as_millis() as u64;
        let prev = LAST_PERIODIC_MS.load(Ordering::Relaxed);
        if now_ms.saturating_sub(prev) < 2000 {
            return;
        }
        if LAST_PERIODIC_MS
            .compare_exchange(prev, now_ms, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            if std::env::var("VROOOM_HIST_FILE")
                .ok()
                .is_some_and(|p| !p.is_empty())
                || std::env::var("VROOOM_HIST").ok().as_deref() == Some("periodic")
            {
                dump_workload_histograms();
            }
        }
    }

    // Use ELF `.fini_array` on Linux/Android so histogram dump runs cleanly on BOTH `dlclose`
    // and normal process exit, avoiding dangling `libc::atexit` callbacks after `dlclose`.
    #[used]
    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[link_section = ".fini_array"]
    static VROOOM_HIST_FINI: extern "C" fn() = hist_atexit_dump;

    thread_local! {
        static LOCAL_HIST: Arc<ThreadHist> = {
            #[cfg(not(any(target_os = "linux", target_os = "android")))]
            if !ATEXIT_INSTALLED.swap(true, Ordering::AcqRel) {
                unsafe {
                    libc::atexit(hist_atexit_dump);
                }
            }
            ThreadHist::new()
        };
    }

    #[inline(always)]
    fn mix64(mut x: u64) -> u64 {
        x ^= x >> 30;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }

    #[inline(always)]
    pub fn record_raw(k0: u64, k1: u64, calls: u64, units: u64) {
        let _ = LOCAL_HIST.try_with(|h| h.record(k0, k1, calls, units));
    }

    pub unsafe extern "C" fn vrooom_hist_record_raw(k0: u64, k1: u64, calls: u64, units: u64) {
        record_raw(k0, k1, calls, units);
    }

    pub unsafe extern "C" fn vrooom_hist_inline_sample(
        img: *const DescriptorImageBinding,
        samp: *const DescriptorSamplerBinding,
        flags: u32,
    ) {
        if !img.is_null() && !samp.is_null() {
            record_quad_sample(SamplePath::InlineJit, &*img, &*samp, flags);
        }
    }

    pub unsafe extern "C" fn vrooom_hist_inline_img_op(
        op: u32,
        img: *const DescriptorImageBinding,
        has_lod: u32,
    ) {
        if !img.is_null() {
            record_img_op(
                ImgOpKind::from_u8(op as u8),
                ImgOpPath::InlineJit,
                &*img,
                has_lod != 0,
                4,
            );
        }
    }

    #[inline(always)]
    pub unsafe fn record_wave_sample(req: *const TexWaveRequest, path: SamplePath) {
        if req.is_null() {
            return;
        }
        let r = &*req;
        if r.img.is_null() || r.samp.is_null() {
            return;
        }
        let n_quads = ((r.lane_count as usize).min(64)) >> 2;
        let valid_qmask = if n_quads >= 16 {
            r.active_quad_mask
        } else {
            r.active_quad_mask & ((1u16 << n_quads) - 1)
        };
        let lanes = (valid_qmask.count_ones() as u64) * 4;
        if lanes == 0 {
            return;
        }
        let (k0, k1) = pack_tex_sample_key(path, &*r.img, &*r.samp, r.flags);
        record_raw(k0, k1, 1, lanes);
    }

    #[inline(always)]
    pub fn record_quad_sample(
        path: SamplePath,
        img: &DescriptorImageBinding,
        samp: &DescriptorSamplerBinding,
        flags: u32,
    ) {
        let (k0, k1) = pack_tex_sample_key(path, img, samp, flags);
        record_raw(k0, k1, 1, 4);
    }

    #[inline(always)]
    pub fn record_img_op(
        op: ImgOpKind,
        path: ImgOpPath,
        img: &DescriptorImageBinding,
        has_lod: bool,
        lanes: u64,
    ) {
        let is_stencil =
            img.format == 127 || ((img.aspect_mask & 0x4) != 0 && (img.aspect_mask & 0x2) == 0);
        let swizzled = !((img.swizzle[0] == 0 || img.swizzle[0] == 3)
            && (img.swizzle[1] == 0 || img.swizzle[1] == 4)
            && (img.swizzle[2] == 0 || img.swizzle[2] == 5)
            && (img.swizzle[3] == 0 || img.swizzle[3] == 6));
        let dim_code = (img.view_type as u8).min(15);
        let uncached = (img.chroma_flags & crate::abi::IMG_CHROMA_UNCACHED_RO) != 0;
        let (k0, k1) = pack_img_op_key(
            op,
            path,
            img.format,
            img.samples.max(1),
            dim_code,
            is_stencil,
            uncached,
            has_lod,
            swizzled,
            img.layout_kind,
        );
        record_raw(k0, k1, 1, lanes);
    }

    #[inline(always)]
    pub fn record_fb_op(
        op: FbOpKind,
        path: FbPath,
        format: u32,
        samples: u32,
        mode: u8,
        uncached: bool,
        extra_flag: bool,
        calls: u64,
        units: u64,
    ) {
        let (k0, k1) = pack_fb_op_key(op, path, format, samples, mode, uncached, extra_flag);
        record_raw(k0, k1, calls, units);
    }

    fn fmt_name(fmt: u32) -> String {
        let s = match fmt {
            0 => "UNDEFINED",
            2 => "R4G4B4A4_UNORM",
            3 => "B4G4R4A4_UNORM",
            4 => "R5G6B5_UNORM",
            5 => "B5G6R5_UNORM",
            6 => "R5G5B5A1_UNORM",
            8 => "A1R5G5B5_UNORM",
            9 => "R8_UNORM",
            10 => "R8_SNORM",
            13 => "R8_UINT",
            14 => "R8_SINT",
            15 => "R8_SRGB",
            16 => "R8G8_UNORM",
            17 => "R8G8_SNORM",
            20 => "R8G8_UINT",
            21 => "R8G8_SINT",
            22 => "R8G8_SRGB",
            37 => "R8G8B8A8_UNORM",
            38 => "R8G8B8A8_SNORM",
            41 => "R8G8B8A8_UINT",
            42 => "R8G8B8A8_SINT",
            43 => "R8G8B8A8_SRGB",
            44 => "B8G8R8A8_UNORM",
            45 => "B8G8R8A8_SNORM",
            50 => "B8G8R8A8_SRGB",
            51 => "A8B8G8R8_UNORM",
            57 => "A8B8G8R8_SRGB",
            58 => "A2R10G10B10_UNORM",
            64 => "A2B10G10R10_UNORM",
            68 => "A2B10G10R10_UINT",
            70 => "R16_UNORM",
            71 => "R16_SNORM",
            74 => "R16_UINT",
            75 => "R16_SINT",
            76 => "R16_SFLOAT",
            77 => "R16G16_UNORM",
            78 => "R16G16_SNORM",
            81 => "R16G16_UINT",
            82 => "R16G16_SINT",
            83 => "R16G16_SFLOAT",
            91 => "R16G16B16A16_UNORM",
            92 => "R16G16B16A16_SNORM",
            95 => "R16G16B16A16_UINT",
            96 => "R16G16B16A16_SINT",
            97 => "R16G16B16A16_SFLOAT",
            98 => "R32_UINT",
            99 => "R32_SINT",
            100 => "R32_SFLOAT",
            101 => "R32G32_UINT",
            102 => "R32G32_SINT",
            103 => "R32G32_SFLOAT",
            107 => "R32G32B32A32_UINT",
            108 => "R32G32B32A32_SINT",
            109 => "R32G32B32A32_SFLOAT",
            122 => "B10G11R11_UFLOAT",
            123 => "E5B9G9R9_UFLOAT",
            124 => "D16_UNORM",
            125 => "X8_D24_UNORM",
            126 => "D32_SFLOAT",
            127 => "S8_UINT",
            128 => "D16_UNORM_S8_UINT",
            129 => "D24_UNORM_S8_UINT",
            130 => "D32_SFLOAT_S8_UINT",
            131..=146 => return format!("BC({fmt})"),
            147..=156 => return format!("ETC2/EAC({fmt})"),
            157..=184 => return format!("ASTC({fmt})"),
            1000470001 => "A8_UNORM",
            _ => return format!("FMT_{fmt}"),
        };
        s.to_string()
    }

    fn addr_name(a: u64) -> &'static str {
        match a {
            0 => "REP",
            1 => "MIR",
            2 => "CLM",
            3 => "BRD",
            4 => "MCL",
            _ => "?",
        }
    }

    fn dim_name(d: u64) -> &'static str {
        match d {
            0 => "2D",
            1 => "1D",
            2 => "3D",
            3 => "CUBE",
            4 => "1DArr",
            5 => "2DArr",
            6 => "CubeArr",
            7 => "BUF",
            _ => "?",
        }
    }

    fn view_type_name(vt: u64) -> &'static str {
        match vt {
            0 => "1D",
            1 => "2D",
            2 => "3D",
            3 => "CUBE",
            4 => "1DArr",
            5 => "2DArr",
            6 => "CubeArr",
            7 => "BUF",
            _ => "2D",
        }
    }

    fn rop_mode_name(m: u8) -> &'static str {
        match m {
            0 => "OPAQUE",
            1 => "OPAQUE_MASK",
            2 => "ALPHA_OVER",
            3 => "PREMUL_OVER",
            4 => "ADDITIVE",
            5 => "GENERIC_BLEND",
            6 => "LOGIC_OP",
            7 => "ALPHA_SAME",
            8 => "ALPHA_RGB",
            _ => "OTHER_BLEND",
        }
    }

    fn clear_mode_name(m: u8) -> &'static str {
        match m {
            1 => "COLOR",
            2 => "DEPTH",
            3 => "STENCIL",
            4 => "DEPTH+STENCIL",
            _ => "OTHER",
        }
    }

    pub fn dump_workload_histograms() {
        if std::env::var("VROOOM_HIST").ok().as_deref() == Some("0") {
            return;
        }
        let Some(reg) = REGISTRY.get() else {
            return;
        };
        let shards = reg.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let mut agg: HashMap<(u64, u64), (u64, u64)> = HashMap::new();
        for sh in &shards {
            for s in sh.slots.iter() {
                let k0 = s.k0.load(Ordering::Acquire);
                if k0 == 0 {
                    continue;
                }
                let k1 = s.k1.load(Ordering::Relaxed);
                let c = s.calls.load(Ordering::Relaxed);
                let u = s.units.load(Ordering::Relaxed);
                let e = agg.entry((k0, k1)).or_insert((0, 0));
                e.0 = e.0.saturating_add(c);
                e.1 = e.1.saturating_add(u);
            }
            if let Ok(ov) = sh.overflow.lock() {
                for (&(k0, k1), &(c, u)) in ov.iter() {
                    let e = agg.entry((k0, k1)).or_insert((0, 0));
                    e.0 = e.0.saturating_add(c);
                    e.1 = e.1.saturating_add(u);
                }
            }
        }
        if agg.is_empty() {
            return;
        }

        let mut tex_rows: Vec<(u64, u64, u64, u64)> = Vec::new();
        let mut img_rows: Vec<(u64, u64, u64, u64)> = Vec::new();
        let mut fb_rows: Vec<(u64, u64, u64, u64)> = Vec::new();
        for ((k0, k1), (calls, units)) in agg {
            match (k0 & 0x7) as u8 {
                CAT_TEX_SAMPLE => tex_rows.push((k0, k1, calls, units)),
                CAT_IMG_OP => img_rows.push((k0, k1, calls, units)),
                CAT_FB_OP => fb_rows.push((k0, k1, calls, units)),
                _ => {}
            }
        }
        tex_rows.sort_by_key(|a| std::cmp::Reverse(a.3));
        img_rows.sort_by_key(|a| std::cmp::Reverse(a.3));
        fb_rows.sort_by_key(|a| std::cmp::Reverse(a.3));

        let mut out = String::new();
        use core::fmt::Write as _;

        // 1. Texture Sampling
        if !tex_rows.is_empty() {
            let tot_lanes: u64 = tex_rows.iter().map(|r| r.3).sum();
            let fast_lanes: u64 = tex_rows
                .iter()
                .filter(|r| SamplePath::from_u8(((r.0 >> 3) & 0x1F) as u8).is_fast())
                .map(|r| r.3)
                .sum();
            let fast_pct = if tot_lanes > 0 {
                (fast_lanes as f64) * 100.0 / (tot_lanes as f64)
            } else {
                0.0
            };
            let _ = writeln!(
                out,
                "=== [vrooom-hist] Texture Sampling (OpImageSample*: total={:.2}M lanes | FAST={:.1}% | FALLBACK={:.1}%) ===",
                tot_lanes as f64 / 1e6,
                fast_pct,
                100.0 - fast_pct
            );
            for (k0, k1, calls, lanes) in tex_rows.iter().take(32) {
                let path = SamplePath::from_u8(((k0 >> 3) & 0x1F) as u8);
                let dim = (k0 >> 8) & 0xF;
                let fmt = ((k0 >> 12) & 0xFFFF_FFFF) as u32;
                let mag_l = ((k0 >> 44) & 1) != 0;
                let min_l = ((k0 >> 45) & 1) != 0;
                let mip_l = ((k0 >> 46) & 1) != 0;
                let has_mips = ((k0 >> 47) & 1) != 0;
                let au = (k0 >> 48) & 0x7;
                let av = (k0 >> 51) & 0x7;
                let expl = ((k0 >> 54) & 1) != 0;
                let dref = ((k0 >> 55) & 1) != 0;
                let aniso = ((k0 >> 56) & 1) != 0;
                let uncached = ((k0 >> 57) & 1) != 0;
                let bias = ((k0 >> 58) & 1) != 0;
                let off = ((k0 >> 59) & 1) != 0;
                let grad = ((k0 >> 60) & 1) != 0;
                let lay = (k0 >> 61) & 0x3;
                let swiz = ((k0 >> 63) & 1) != 0;
                let unnorm = (k1 & 1) != 0;
                let min_lod = ((k1 >> 1) & 1) != 0;
                let stencil = ((k1 >> 2) & 1) != 0;
                let pct = if tot_lanes > 0 {
                    (*lanes as f64) * 100.0 / (tot_lanes as f64)
                } else {
                    0.0
                };
                let mut fl = String::new();
                if expl {
                    fl.push_str(" expl");
                }
                if dref {
                    fl.push_str(" dref");
                }
                if aniso {
                    fl.push_str(" aniso");
                }
                if bias {
                    fl.push_str(" bias");
                }
                if off {
                    fl.push_str(" off");
                }
                if grad {
                    fl.push_str(" grad");
                }
                if min_lod {
                    fl.push_str(" minlod");
                }
                if unnorm {
                    fl.push_str(" unnorm");
                }
                if uncached {
                    fl.push_str(" uncached");
                }
                if swiz {
                    fl.push_str(" swiz");
                }
                if stencil {
                    fl.push_str(" stencil");
                }
                if lay == 1 {
                    fl.push_str(" ASTC");
                }
                if lay == 2 {
                    fl.push_str(" ETC2");
                }
                if lay == 3 {
                    fl.push_str(" YCBCR");
                }
                let _ = writeln!(
                    out,
                    "  {:5.1}% | {:14} | {:20} {:7} filt={}{}/{} mips={} addr={}/{} | calls={:>9} lanes={:>8.2}M{}",
                    pct,
                    path.name(),
                    fmt_name(fmt),
                    dim_name(dim),
                    if mag_l { 'L' } else { 'N' },
                    if min_l { 'L' } else { 'N' },
                    if mip_l { 'L' } else { 'N' },
                    has_mips as u8,
                    addr_name(au),
                    addr_name(av),
                    calls,
                    *lanes as f64 / 1e6,
                    fl,
                );
            }
        }

        // 2. Image Fetch / Gather / Read / Write
        if !img_rows.is_empty() {
            let tot_lanes: u64 = img_rows.iter().map(|r| r.3).sum();
            let fast_lanes: u64 = img_rows
                .iter()
                .filter(|r| ImgOpPath::from_u8(((r.0 >> 3) & 0x1F) as u8).is_fast())
                .map(|r| r.3)
                .sum();
            let fast_pct = if tot_lanes > 0 {
                (fast_lanes as f64) * 100.0 / (tot_lanes as f64)
            } else {
                0.0
            };
            let _ = writeln!(
                out,
                "=== [vrooom-hist] Image Fetch/Gather/Load/Store (total={:.2}M lanes | FAST={:.1}% | FALLBACK={:.1}%) ===",
                tot_lanes as f64 / 1e6,
                fast_pct,
                100.0 - fast_pct
            );
            for (k0, _k1, calls, lanes) in img_rows.iter().take(32) {
                let path = ImgOpPath::from_u8(((k0 >> 3) & 0x1F) as u8);
                let op = ImgOpKind::from_u8(((k0 >> 8) & 0xF) as u8);
                let fmt = ((k0 >> 12) & 0xFFFF_FFFF) as u32;
                let samples = ((k0 >> 44) & 0xF).max(1);
                let vt = (k0 >> 48) & 0xF;
                let stencil = ((k0 >> 52) & 1) != 0;
                let uncached = ((k0 >> 53) & 1) != 0;
                let has_lod = ((k0 >> 54) & 1) != 0;
                let swiz = ((k0 >> 55) & 1) != 0;
                let pct = if tot_lanes > 0 {
                    (*lanes as f64) * 100.0 / (tot_lanes as f64)
                } else {
                    0.0
                };
                let mut fl = String::new();
                if stencil {
                    fl.push_str(" stencil");
                }
                if has_lod {
                    fl.push_str(" lod");
                }
                if uncached {
                    fl.push_str(" uncached");
                }
                if swiz {
                    fl.push_str(" swiz");
                }
                let _ = writeln!(
                    out,
                    "  {:5.1}% | {:7} {:12} | {:20} {:5} {:>2}x | calls={:>9} lanes={:>8.2}M{}",
                    pct,
                    op.name(),
                    path.name(),
                    fmt_name(fmt),
                    view_type_name(vt),
                    samples,
                    calls,
                    *lanes as f64 / 1e6,
                    fl,
                );
            }
        }

        // 3. Framebuffer / ROP / Clear / Resolve / Blit
        if !fb_rows.is_empty() {
            let _ = writeln!(
                out,
                "=== [vrooom-hist] Framebuffer / ROP / Clear / Resolve / Blit ==="
            );
            for op_kind in [
                FbOpKind::RopColor,
                FbOpKind::RopDs,
                FbOpKind::ClearColor,
                FbOpKind::ClearDs,
                FbOpKind::ResolveColor,
                FbOpKind::ResolveDs,
                FbOpKind::Blit,
            ] {
                let matching: Vec<_> = fb_rows
                    .iter()
                    .filter(|r| ((r.0 >> 8) & 0xF) as u8 == op_kind as u8)
                    .collect();
                if matching.is_empty() {
                    continue;
                }
                let tot_u: u64 = matching.iter().map(|r| r.3).sum();
                let fast_u: u64 = matching
                    .iter()
                    .filter(|r| FbPath::from_u8(((r.0 >> 3) & 0x1F) as u8).is_fast())
                    .map(|r| r.3)
                    .sum();
                let fast_pct = if tot_u > 0 {
                    (fast_u as f64) * 100.0 / (tot_u as f64)
                } else {
                    0.0
                };
                let unit_lbl = match op_kind {
                    FbOpKind::RopColor | FbOpKind::RopDs => "waves",
                    FbOpKind::ClearColor | FbOpKind::ClearDs => "Mpx",
                    FbOpKind::ResolveColor | FbOpKind::ResolveDs | FbOpKind::Blit => "Mpx",
                };
                let _ = writeln!(out, "  --- {} (FAST={:.1}%) ---", op_kind.name(), fast_pct);
                for (k0, _k1, calls, units) in matching.iter().take(16) {
                    let path = FbPath::from_u8(((k0 >> 3) & 0x1F) as u8);
                    let fmt = ((k0 >> 12) & 0xFFFF_FFFF) as u32;
                    let samples = ((k0 >> 44) & 0xF).max(1);
                    let mode = ((k0 >> 48) & 0x3F) as u8;
                    let uncached = ((k0 >> 54) & 1) != 0;
                    let extra = ((k0 >> 55) & 1) != 0;
                    let pct = if tot_u > 0 {
                        (*units as f64) * 100.0 / (tot_u as f64)
                    } else {
                        0.0
                    };
                    let mode_s = match op_kind {
                        FbOpKind::RopColor => rop_mode_name(mode),
                        FbOpKind::ClearColor | FbOpKind::ClearDs => clear_mode_name(mode),
                        FbOpKind::Blit => {
                            if mode == 1 {
                                "LINEAR"
                            } else {
                                "NEAREST"
                            }
                        }
                        FbOpKind::RopDs => match mode {
                            1 => "D_ONLY",
                            2 => "S_ONLY",
                            3 => "D+S",
                            _ => "NONE",
                        },
                        _ => "-",
                    };
                    let mut fl = String::new();
                    if uncached {
                        fl.push_str(" uncached");
                    }
                    if extra {
                        match op_kind {
                            FbOpKind::RopColor | FbOpKind::RopDs => fl.push_str(" fc_or_pack"),
                            FbOpKind::ClearColor | FbOpKind::ClearDs => fl.push_str(" deferred"),
                            _ => fl.push_str(" fast"),
                        }
                    }
                    if unit_lbl == "waves" {
                        let _ = writeln!(
                            out,
                            "    {:5.1}% | {:13} | {:20} {:>2}x {:13} | waves={:>9} px={:>8.2}M{}",
                            pct,
                            path.name(),
                            fmt_name(fmt),
                            samples,
                            mode_s,
                            calls,
                            *units as f64 / 1e6,
                            fl,
                        );
                    } else {
                        let _ = writeln!(
                            out,
                            "    {:5.1}% | {:13} | {:20} {:>2}x {:13} | calls={:>9} px={:>8.2}M{}",
                            pct,
                            path.name(),
                            fmt_name(fmt),
                            samples,
                            mode_s,
                            calls,
                            *units as f64 / 1e6,
                            fl,
                        );
                    }
                }
            }
        }

        if let Ok(path) = std::env::var("VROOOM_HIST_FILE") {
            if !path.is_empty() {
                let _ = std::fs::write(&path, &out);
                return;
            }
        }
        eprint!("{out}");
    }
}

#[cfg(feature = "workload-hist")]
pub use enabled::*;

#[cfg(not(feature = "workload-hist"))]
#[inline(always)]
pub fn record_raw(_k0: u64, _k1: u64, _calls: u64, _units: u64) {}

#[cfg(not(feature = "workload-hist"))]
#[inline(always)]
pub unsafe fn record_wave_sample(_req: *const TexWaveRequest, _path: SamplePath) {}

#[cfg(not(feature = "workload-hist"))]
#[inline(always)]
pub fn record_quad_sample(
    _path: SamplePath,
    _img: &DescriptorImageBinding,
    _samp: &DescriptorSamplerBinding,
    _flags: u32,
) {
}

#[cfg(not(feature = "workload-hist"))]
#[inline(always)]
pub fn record_img_op(
    _op: ImgOpKind,
    _path: ImgOpPath,
    _img: &DescriptorImageBinding,
    _has_lod: bool,
    _lanes: u64,
) {
}

#[cfg(not(feature = "workload-hist"))]
#[inline(always)]
pub fn record_fb_op(
    _op: FbOpKind,
    _path: FbPath,
    _format: u32,
    _samples: u32,
    _mode: u8,
    _uncached: bool,
    _extra_flag: bool,
    _calls: u64,
    _units: u64,
) {
}

#[cfg(not(feature = "workload-hist"))]
#[inline(always)]
pub fn dump_workload_histograms() {}

#[cfg(not(feature = "workload-hist"))]
#[inline(always)]
pub fn dump_workload_histograms_on_drop() {}

#[cfg(not(feature = "workload-hist"))]
#[inline(always)]
pub fn maybe_dump_periodic() {}
