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

//! Lock-free 8K×8K ready-bitmask tile & super-tile schedulers, wait-free intrusive
//! FIFO super-tile queues (`8192×8192` / `64×64` = `16,384` super-tiles; `8×8` = `1,048,576` tiles),
//! slim `WaveStatePool`, and tunable `32×32` / `64×64` Morton super-tile addressing.

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::{CachePadded, MagazineIndexPool};

pub const MAX_FB_DIM: u32 = 8192;
pub const TILE_PX: u32 = 8;
pub const TILE_GRID_DIM: u32 = MAX_FB_DIM / TILE_PX; // 1,024
pub const MAX_TILES: usize = (TILE_GRID_DIM as usize) * (TILE_GRID_DIM as usize); // 1,048,576
pub const L0_WORDS: usize = MAX_TILES / 64; // 16,384
pub const L1_WORDS: usize = L0_WORDS / 64; // 256
pub const L2_WORDS: usize = L1_WORDS / 64; // 4
pub const NONE_IDX: u32 = u32::MAX;

pub const SUPER_TILE_PX: u32 = 64;
pub const SUPER_TILE_GRID_DIM: u32 = MAX_FB_DIM / SUPER_TILE_PX; // 128 (64×64 grid)
pub const MAX_SUPER_TILE_GRID_DIM: u32 = MAX_FB_DIM / 32; // 256 (32×32 grid)
pub const MAX_SUPER_TILES: usize =
    (MAX_SUPER_TILE_GRID_DIM as usize) * (MAX_SUPER_TILE_GRID_DIM as usize); // 65,536 (fits in u16!)
pub const ST_L0_WORDS: usize = MAX_SUPER_TILES / 64; // 1,024
pub const ST_L1_WORDS: usize = ST_L0_WORDS / 64; // 16 (fits in single u64 l2 root!)
/// 63 triangle refs × 8 B + 8 B header = 512 B exact (`4 × 128 B` cache lines, zero tail padding).
pub const BIN_BLOCK_TRIS: usize = 63;

/// Owned, heap-allocated `[T; N]` that starts out zeroed, with untouched pages left to the OS.
///
/// `Box<[T; N]>` cannot provide this for cache-line-aligned `T`: when a layout asks for more than
/// the `malloc` alignment, the system allocator's `alloc_zeroed` is `posix_memalign` + `memset`, which
/// faults in every page. This type requests only word alignment (served by `calloc`, so by untouched
/// `mmap` pages at these sizes) plus enough padding to align the array itself.
pub struct ZeroedArray<T, const N: usize> {
    array: core::ptr::NonNull<[T; N]>,
    /// Start of the allocation described by `Self::LAYOUT` (dangling when `[T; N]` is zero-sized).
    base: core::ptr::NonNull<u8>,
}

// SAFETY: `ZeroedArray` uniquely owns its `[T; N]`, exactly like `Box<[T; N]>`.
unsafe impl<T: Send, const N: usize> Send for ZeroedArray<T, N> {}
unsafe impl<T: Sync, const N: usize> Sync for ZeroedArray<T, N> {}

impl<T, const N: usize> ZeroedArray<T, N> {
    /// At most `malloc`'s guaranteed alignment on every supported target.
    const BASE_ALIGN: usize = core::mem::align_of::<usize>();

    const LAYOUT: std::alloc::Layout = {
        let padding = core::mem::align_of::<T>().saturating_sub(Self::BASE_ALIGN);
        match core::mem::size_of::<[T; N]>().checked_add(padding) {
            Some(size) => match std::alloc::Layout::from_size_align(size, Self::BASE_ALIGN) {
                Ok(layout) => layout,
                Err(_) => panic!("ZeroedArray too large"),
            },
            None => panic!("ZeroedArray too large"),
        }
    };
}

impl<T, const N: usize> core::ops::Deref for ZeroedArray<T, N> {
    type Target = [T; N];

    #[inline(always)]
    fn deref(&self) -> &[T; N] {
        // SAFETY: `array` is aligned, initialized and owned by `self`.
        unsafe { self.array.as_ref() }
    }
}

impl<T, const N: usize> core::ops::DerefMut for ZeroedArray<T, N> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [T; N] {
        // SAFETY: as for `deref`, and `&mut self` makes the borrow unique.
        unsafe { self.array.as_mut() }
    }
}

impl<T, const N: usize> Drop for ZeroedArray<T, N> {
    fn drop(&mut self) {
        struct DeallocGuard {
            base: *mut u8,
            layout: std::alloc::Layout,
        }
        impl Drop for DeallocGuard {
            fn drop(&mut self) {
                // SAFETY: `base` came from `alloc_zeroed(layout)` with non-zero size.
                unsafe { std::alloc::dealloc(self.base, self.layout) };
            }
        }

        // Guard ensures backing memory is still freed if `T::drop` unwinds (matching `Box`).
        let _dealloc = (core::mem::size_of::<[T; N]>() != 0).then(|| DeallocGuard {
            base: self.base.as_ptr(),
            layout: Self::LAYOUT,
        });
        // SAFETY: `array` is still initialized and owned by `self`; `_dealloc` drops after.
        unsafe {
            core::ptr::drop_in_place(self.array.as_ptr());
        }
    }
}

/// Fallibly allocate a zero-initialized array whose untouched pages stay OS demand-zeroed instead
/// of eagerly faulting physical RAM at `vkCreateDevice` (see [`ZeroedArray`]).
/// Returns `None` on allocation failure so callers can surface `VK_ERROR_OUT_OF_HOST_MEMORY`.
///
/// # Safety
/// All-zero bytes must be a valid bit pattern for `T`.
pub unsafe fn try_box_zeroed_array<T, const N: usize>() -> Option<ZeroedArray<T, N>> {
    if core::mem::size_of::<[T; N]>() == 0 {
        return Some(ZeroedArray {
            array: core::ptr::NonNull::dangling(),
            base: core::ptr::NonNull::dangling(),
        });
    }
    let base = core::ptr::NonNull::new(std::alloc::alloc_zeroed(ZeroedArray::<T, N>::LAYOUT))?;
    // `LAYOUT` reserves `align_of::<T>() - BASE_ALIGN` spare bytes, the most this can skip.
    let skip = base.as_ptr().addr().wrapping_neg() & (core::mem::align_of::<T>() - 1);
    Some(ZeroedArray {
        array: base.add(skip).cast(),
        base,
    })
}

/// Infallible [`try_box_zeroed_array`]: aborts through `handle_alloc_error` when out of memory.
///
/// # Safety
/// All-zero bytes must be a valid bit pattern for `T`.
pub unsafe fn box_zeroed_array<T, const N: usize>() -> ZeroedArray<T, N> {
    try_box_zeroed_array::<T, N>()
        .unwrap_or_else(|| std::alloc::handle_alloc_error(ZeroedArray::<T, N>::LAYOUT))
}

/// Tunable super-tile size for rasterizer sharding & refcount amortization.
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum SuperTileSize {
    /// 32×32 px = 4×4 grid of 8×8 tiles (16-bit slice inside a Morton L0 word).
    #[default]
    S32 = 32,
    /// 64×64 px = 8×8 grid of 8×8 tiles (1 exact L0 `u64` word).
    S64 = 64,
}

impl SuperTileSize {
    #[inline(always)]
    pub const fn tile_shift(self) -> u32 {
        match self {
            Self::S32 => 4, // 2^4 = 16 tiles
            Self::S64 => 6, // 2^6 = 64 tiles
        }
    }

    #[inline(always)]
    pub const fn px(self) -> i32 {
        match self {
            Self::S32 => 32,
            Self::S64 => 64,
        }
    }

    #[inline(always)]
    pub const fn px_shift(self) -> u32 {
        match self {
            Self::S32 => 5,
            Self::S64 => 6,
        }
    }

    #[inline(always)]
    pub const fn tiles_per_side(self) -> u32 {
        match self {
            Self::S32 => 4,
            Self::S64 => 8,
        }
    }

    #[inline(always)]
    pub const fn tiles_shift(self) -> u32 {
        match self {
            Self::S32 => 2,
            Self::S64 => 3,
        }
    }

    #[inline(always)]
    pub const fn grid_dim(self) -> u32 {
        match self {
            Self::S32 => MAX_FB_DIM / 32, // 256
            Self::S64 => MAX_FB_DIM / 64, // 128
        }
    }

    #[inline(always)]
    pub const fn sub_tiles(self) -> usize {
        match self {
            Self::S32 => 16,
            Self::S64 => 64,
        }
    }

    #[inline(always)]
    pub const fn full_sub_mask(self) -> u64 {
        match self {
            Self::S32 => 0xFFFF,
            Self::S64 => u64::MAX,
        }
    }

    /// Number of 16 KiB quarters needed in `ScreenTileQuarterPool` for `q_units` (defined in
    /// 64×64 units: 1q=16KiB, 2q=32KiB, 4q=64KiB). At `32×32` (16 sub-tiles = 1/4 area), every
    /// layout (even 4× MSAA = 16 KiB) fits in a single 16 KiB quarter!
    #[inline(always)]
    pub const fn screen_quarters_for(self, q_units: u8) -> u8 {
        match self {
            Self::S32 => {
                let q = (q_units + 3) >> 2;
                if q == 0 {
                    1
                } else {
                    q
                }
            }
            Self::S64 => q_units,
        }
    }

    pub fn from_env() -> Self {
        match std::env::var("VROOOM_SUPER_TILE").ok().as_deref() {
            Some("64") => Self::S64,
            Some("32") => Self::S32,
            _ => Self::S32,
        }
    }
}

/// Tunable parameters for the tile & wave scheduler.
#[derive(Copy, Clone, Debug)]
pub struct TileSchedulerConfig {
    pub super_tile: SuperTileSize,
    /// Maximum waves a worker executes from one tile before returning to the scheduler.
    pub tile_quantum: u32,
    /// Tile queue depth threshold that promotes a tile into the Hot priority bitmask tier.
    pub hot_depth_threshold: u32,
}

impl Default for TileSchedulerConfig {
    fn default() -> Self {
        Self {
            super_tile: SuperTileSize::from_env(),
            tile_quantum: 16,
            hot_depth_threshold: 8,
        }
    }
}

// ============================================================================
// 2D Morton (Z-Order) Tile Indexing (10-bit X, 10-bit Y -> 20-bit tile_idx)
// ============================================================================

#[inline]
const fn part1by1_10(mut n: u32) -> u32 {
    n &= 0x3ff;
    n = (n | (n << 8)) & 0x00ff_00ff;
    n = (n | (n << 4)) & 0x0f0f_0f0f;
    n = (n | (n << 2)) & 0x3333_3333;
    n = (n | (n << 1)) & 0x5555_5555;
    n
}

#[inline]
const fn compact1by1_10(mut n: u32) -> u32 {
    n &= 0x5555_5555;
    n = (n | (n >> 1)) & 0x3333_3333;
    n = (n | (n >> 2)) & 0x0f0f_0f0f;
    n = (n | (n >> 4)) & 0x00ff_00ff;
    n = (n | (n >> 8)) & 0x0000_03ff;
    n
}

/// Encode 8×8 tile coordinates `(tx, ty)` in `0..1024` to a 20-bit Morton `tile_idx` in `0..1_048_576`.
#[inline]
pub const fn morton_tile_idx(tx: u32, ty: u32) -> usize {
    (part1by1_10(tx) | (part1by1_10(ty) << 1)) as usize
}

/// Decode a 20-bit Morton `tile_idx` back to 8×8 tile coordinates `(tx, ty)`.
#[inline]
pub const fn morton_tile_xy(tile_idx: usize) -> (u32, u32) {
    let idx = tile_idx as u32;
    (compact1by1_10(idx), compact1by1_10(idx >> 1))
}

/// Compute super-tile ID for rasterizer sharding (`super_tile_id % num_rast == rast_id`).
#[inline]
pub const fn super_tile_id(tile_idx: usize, super_tile: SuperTileSize) -> usize {
    tile_idx >> super_tile.tile_shift()
}

/// Encode super-tile coordinates `(stx, sty)` in `0..256` to a 16-bit Morton `st_idx` in `0..65_536`.
/// - For `64×64` (`0..128`): `morton_tile_idx(stx * 8 + sx, sty * 8 + sy) == (morton_st_idx(stx, sty) << 6) | morton_tile_idx(sx, sy)`.
/// - For `32×32` (`0..256`): `morton_tile_idx(stx * 4 + sx, sty * 4 + sy) == (morton_st_idx(stx, sty) << 4) | morton_tile_idx(sx, sy)`.
#[inline]
pub const fn morton_st_idx(stx: u32, sty: u32) -> usize {
    (part1by1_10(stx & 255) | (part1by1_10(sty & 255) << 1)) as usize
}

/// Decode a 16-bit Morton `st_idx` in `0..65_536` back to super-tile coordinates `(stx, sty)`.
#[inline]
pub const fn morton_st_xy(st_idx: usize) -> (u32, u32) {
    let idx = st_idx as u32;
    (compact1by1_10(idx) & 255, compact1by1_10(idx >> 1) & 255)
}

// ============================================================================
// Self-Healing Lock-Free 4-Level Bitmask Tree (1,048,576 tiles, 1024×1024)
// ============================================================================

#[inline]
fn pick_rotated_bit(mask: u64, hint: usize) -> usize {
    let rot = (hint & 63) as u32;
    let rotated = mask.rotate_right(rot);
    ((rotated.trailing_zeros() + rot) & 63) as usize
}

/// Lock-free 4-level 64-ary bitmask tree covering `1,048,576` tiles (`1024×1024` = `8K×8K`).
///
/// Invariant: If `l0[w]` has bit `b` set, `l1[w>>6]`, `l2[w>>12]`, and `l3` corresponding bits
/// are guaranteed to be set (or currently being repaired via SeqCst Dekker re-check).
pub struct TileBitmaskTree {
    l0: ZeroedArray<AtomicU64, L0_WORDS>,
    l1: ZeroedArray<CachePadded<AtomicU64>, L1_WORDS>,
    l2: ZeroedArray<CachePadded<AtomicU64>, L2_WORDS>,
    l3: CachePadded<AtomicU64>,
}

impl TileBitmaskTree {
    pub fn new_boxed() -> Self {
        Self {
            l0: unsafe { box_zeroed_array::<AtomicU64, L0_WORDS>() },
            l1: unsafe { box_zeroed_array::<CachePadded<AtomicU64>, L1_WORDS>() },
            l2: unsafe { box_zeroed_array::<CachePadded<AtomicU64>, L2_WORDS>() },
            l3: CachePadded(AtomicU64::new(0)),
        }
    }

    /// Mark `tile_idx` ready. In steady state upper levels are read-only Shared loads.
    #[inline]
    pub fn set_bit(&self, tile_idx: usize) {
        debug_assert!(tile_idx < MAX_TILES);
        let l0_idx = tile_idx >> 6;
        let l0_bit = 1u64 << (tile_idx & 63);
        let l1_idx = l0_idx >> 6;
        let l1_bit = 1u64 << (l0_idx & 63);
        let l2_idx = l1_idx >> 6;
        let l2_bit = 1u64 << (l1_idx & 63);
        let l3_bit = 1u64 << l2_idx;

        self.l0[l0_idx].fetch_or(l0_bit, Ordering::SeqCst);
        if (self.l1[l1_idx].load(Ordering::SeqCst) & l1_bit) == 0 {
            self.l1[l1_idx].fetch_or(l1_bit, Ordering::SeqCst);
        }
        if (self.l2[l2_idx].load(Ordering::SeqCst) & l2_bit) == 0 {
            self.l2[l2_idx].fetch_or(l2_bit, Ordering::SeqCst);
        }
        if (self.l3.load(Ordering::SeqCst) & l3_bit) == 0 {
            self.l3.fetch_or(l3_bit, Ordering::SeqCst);
        }
    }

    #[inline]
    fn try_clear_l3_bit(&self, l2_idx: usize) {
        let l3_bit = 1u64 << l2_idx;
        self.l3.fetch_and(!l3_bit, Ordering::SeqCst);
        if self.l2[l2_idx].load(Ordering::SeqCst) != 0 {
            self.l3.fetch_or(l3_bit, Ordering::SeqCst);
        }
    }

    #[inline]
    fn try_clear_l2_bit(&self, l2_idx: usize, l1_idx: usize) {
        let l2_bit = 1u64 << (l1_idx & 63);
        let prev2 = self.l2[l2_idx].fetch_and(!l2_bit, Ordering::SeqCst);
        if self.l1[l1_idx].load(Ordering::SeqCst) != 0 {
            self.l2[l2_idx].fetch_or(l2_bit, Ordering::SeqCst);
            let l3_bit = 1u64 << l2_idx;
            if (self.l3.load(Ordering::SeqCst) & l3_bit) == 0 {
                self.l3.fetch_or(l3_bit, Ordering::SeqCst);
            }
            return;
        }
        if (prev2 & !l2_bit) == 0 {
            self.try_clear_l3_bit(l2_idx);
        }
    }

    #[inline]
    fn try_clear_l1_bit(&self, l2_idx: usize, l1_idx: usize, l0_idx: usize) {
        let l1_bit = 1u64 << (l0_idx & 63);
        let prev1 = self.l1[l1_idx].fetch_and(!l1_bit, Ordering::SeqCst);
        if self.l0[l0_idx].load(Ordering::SeqCst) != 0 {
            self.l1[l1_idx].fetch_or(l1_bit, Ordering::SeqCst);
            let l2_bit = 1u64 << (l1_idx & 63);
            if (self.l2[l2_idx].load(Ordering::SeqCst) & l2_bit) == 0 {
                self.l2[l2_idx].fetch_or(l2_bit, Ordering::SeqCst);
            }
            let l3_bit = 1u64 << l2_idx;
            if (self.l3.load(Ordering::SeqCst) & l3_bit) == 0 {
                self.l3.fetch_or(l3_bit, Ordering::SeqCst);
            }
            return;
        }
        if (prev1 & !l1_bit) == 0 {
            self.try_clear_l2_bit(l2_idx, l1_idx);
        }
    }

    /// Atomically claim one ready `tile_idx`, rotating probes by `worker_hint`
    /// to spread workers across screen regions with zero thundering herd.
    pub fn claim_any(&self, worker_hint: usize) -> Option<usize> {
        loop {
            let root = self.l3.load(Ordering::Acquire);
            if root == 0 {
                return None;
            }
            let l2_idx = pick_rotated_bit(root, worker_hint);
            let upper = self.l2[l2_idx].load(Ordering::Acquire);
            if upper == 0 {
                self.try_clear_l3_bit(l2_idx);
                continue;
            }
            let l1_sub = pick_rotated_bit(upper, worker_hint.wrapping_mul(3));
            let l1_idx = (l2_idx << 6) | l1_sub;
            let mid = self.l1[l1_idx].load(Ordering::Acquire);
            if mid == 0 {
                self.try_clear_l2_bit(l2_idx, l1_idx);
                continue;
            }
            let l0_sub = pick_rotated_bit(mid, worker_hint.wrapping_mul(7));
            let l0_idx = (l1_idx << 6) | l0_sub;
            let mut leaf = self.l0[l0_idx].load(Ordering::Acquire);
            if leaf == 0 {
                self.try_clear_l1_bit(l2_idx, l1_idx, l0_idx);
                continue;
            }
            while leaf != 0 {
                let bit_pos = pick_rotated_bit(leaf, worker_hint);
                let mask = 1u64 << bit_pos;
                let prev = self.l0[l0_idx].fetch_and(!mask, Ordering::SeqCst);
                if (prev & mask) != 0 {
                    if (prev & !mask) == 0 {
                        self.try_clear_l1_bit(l2_idx, l1_idx, l0_idx);
                    }
                    return Some((l0_idx << 6) | bit_pos);
                }
                leaf = prev & !mask;
            }
            self.try_clear_l1_bit(l2_idx, l1_idx, l0_idx);
        }
    }

    pub fn is_empty(&self) -> bool {
        self.l3.load(Ordering::SeqCst) == 0
    }
}

// ============================================================================
// Slim WaveState Pool & Intrusive Singly-Linked FIFO Tile Queues
// ============================================================================

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum WaveKind {
    Fragment = 0,
    Compute = 1,
    Vertex = 2,
}

/// Compact per-wave scheduling & seed record (~128 B).
/// Large save/resume register spill slabs live in a separate pool (`spill_slot`)
/// and are only allocated for shaders with `OpControlBarrier` / suspension points.
#[repr(C, align(64))]
pub struct WaveState {
    /// Intrusive singly-linked next slot index for tile/stage FIFO queues (`NONE_IDX` = tail).
    pub next: AtomicU32,
    pub kind: WaveKind,
    pub phase_id: u16,
    pub spill_slot: u32,
    pub state_slot: u32,
    pub tile_idx: u32,
    pub prim_id: u32,
    pub draw_seq: u32,
    pub exec_mask: u64,
    pub live_mask: u64,
    pub workgroup_id: [u32; 3],
    pub local_linear_base: u32,
}

impl Default for WaveState {
    fn default() -> Self {
        Self {
            next: AtomicU32::new(NONE_IDX),
            kind: WaveKind::Fragment,
            phase_id: 0,
            spill_slot: NONE_IDX,
            state_slot: 0,
            tile_idx: 0,
            prim_id: 0,
            draw_seq: 0,
            exec_mask: 0,
            live_mask: 0,
            workgroup_id: [0; 3],
            local_linear_base: 0,
        }
    }
}

/// Fixed-capacity pool of `WaveState` slots recycled through a 2-level per-worker 64-entry
/// magazine pool backed by a lock-free central batch ring.
pub struct WaveStatePool<const CAP: usize> {
    slots: Box<[UnsafeCell<WaveState>; CAP]>,
    free: MagazineIndexPool<CAP>,
}

unsafe impl<const CAP: usize> Send for WaveStatePool<CAP> {}
unsafe impl<const CAP: usize> Sync for WaveStatePool<CAP> {}

impl<const CAP: usize> WaveStatePool<CAP> {
    pub fn new_boxed() -> Self {
        let mut v: Vec<UnsafeCell<WaveState>> = Vec::with_capacity(CAP);
        for _ in 0..CAP {
            v.push(UnsafeCell::new(WaveState::default()));
        }
        let raw = Box::into_raw(v.into_boxed_slice()) as *mut [UnsafeCell<WaveState>; CAP];
        Self {
            slots: unsafe { Box::from_raw(raw) },
            free: MagazineIndexPool::new_boxed(),
        }
    }

    #[inline]
    pub fn alloc(&self) -> Option<u32> {
        let idx = self.free.alloc_central()?;
        unsafe {
            (*self.slots[idx as usize].get())
                .next
                .store(NONE_IDX, Ordering::Relaxed);
        }
        Some(idx)
    }

    /// Allocate a wave state slot using `worker_id`'s exclusive local magazine.
    ///
    /// # Safety
    /// No other thread may concurrently access magazine `worker_id`.
    #[inline]
    pub unsafe fn alloc_local(&self, worker_id: usize) -> Option<u32> {
        let idx = unsafe { self.free.alloc_local(worker_id)? };
        unsafe {
            (*self.slots[idx as usize].get())
                .next
                .store(NONE_IDX, Ordering::Relaxed);
        }
        Some(idx)
    }

    #[inline]
    pub fn free(&self, idx: u32) {
        self.free.free_central(idx);
    }

    /// Free a wave state slot into `worker_id`'s exclusive local magazine.
    ///
    /// # Safety
    /// No other thread may concurrently access magazine `worker_id`.
    #[inline]
    pub unsafe fn free_local(&self, worker_id: usize, idx: u32) {
        unsafe { self.free.free_local(worker_id, idx) };
    }

    /// Flush `worker_id`'s exclusive local magazine to the central pool.
    ///
    /// # Safety
    /// No other thread may concurrently access magazine `worker_id`.
    #[inline]
    pub unsafe fn flush_local(&self, worker_id: usize) {
        unsafe { self.free.flush_local(worker_id) };
    }

    #[inline]
    pub fn free_count(&self) -> usize {
        self.free.approx_free()
    }

    /// Mutable access to an exclusively-owned wave slot (before publishing to a queue).
    ///
    /// # Safety
    /// Caller must hold exclusive ownership of `idx`.
    #[allow(clippy::mut_from_ref)]
    #[inline]
    pub unsafe fn get_mut(&self, idx: u32) -> &mut WaveState {
        &mut *self.slots[idx as usize].get()
    }

    /// Shared access to a wave slot.
    ///
    /// # Safety
    /// Caller must ensure no concurrent mutable alias to payload fields of `idx`.
    #[inline]
    pub unsafe fn get(&self, idx: u32) -> &WaveState {
        &*self.slots[idx as usize].get()
    }
}

// Per-tile ownership state machine (prevents lost wakeups and duplicate tile claims).
const TILE_IDLE: u32 = 0;
const TILE_QUEUED: u32 = 1;
const TILE_OWNED: u32 = 2;
const TILE_OWNED_DIRTY: u32 = 3;

/// Compact 16-byte per-tile intrusive FIFO run queue (`262,144 × 16 B = 4 MiB`).
#[repr(C)]
struct TileQueueHeader {
    head: AtomicU32,
    tail: AtomicU32,
    depth: AtomicU32,
    state: AtomicU32,
}

impl TileQueueHeader {
    fn new() -> Self {
        Self {
            head: AtomicU32::new(NONE_IDX),
            tail: AtomicU32::new(NONE_IDX),
            depth: AtomicU32::new(0),
            state: AtomicU32::new(TILE_IDLE),
        }
    }
}

/// Complete 4K×4K / 8×8 tile run-queue table + 2-tier lock-free `64^3` bitmask scheduler.
pub struct TileRunScheduler<const WAVE_CAP: usize> {
    pub config: TileSchedulerConfig,
    pub waves: WaveStatePool<WAVE_CAP>,
    tiles: Box<[TileQueueHeader; MAX_TILES]>,
    hot_tree: TileBitmaskTree,
    normal_tree: TileBitmaskTree,
}

impl<const WAVE_CAP: usize> TileRunScheduler<WAVE_CAP> {
    pub fn new_boxed(config: TileSchedulerConfig) -> Self {
        let mut tv: Vec<TileQueueHeader> = Vec::with_capacity(MAX_TILES);
        for _ in 0..MAX_TILES {
            tv.push(TileQueueHeader::new());
        }
        let tiles_raw = Box::into_raw(tv.into_boxed_slice()) as *mut [TileQueueHeader; MAX_TILES];
        Self {
            config,
            waves: WaveStatePool::new_boxed(),
            tiles: unsafe { Box::from_raw(tiles_raw) },
            hot_tree: TileBitmaskTree::new_boxed(),
            normal_tree: TileBitmaskTree::new_boxed(),
        }
    }

    #[inline]
    fn publish_ready(&self, tile_idx: usize, depth: u32) {
        if depth >= self.config.hot_depth_threshold {
            self.hot_tree.set_bit(tile_idx);
        } else {
            self.normal_tree.set_bit(tile_idx);
        }
    }

    /// Wait-free append of `wave_idx` at the tail of `tile_idx`'s ordered FIFO queue.
    pub fn enqueue_wave(&self, tile_idx: usize, wave_idx: u32) {
        debug_assert!(tile_idx < MAX_TILES);
        let tile = &self.tiles[tile_idx];
        unsafe {
            self.waves
                .get(wave_idx)
                .next
                .store(NONE_IDX, Ordering::Relaxed);
        }

        let prev = tile.tail.swap(wave_idx, Ordering::AcqRel);
        if prev == NONE_IDX {
            tile.head.store(wave_idx, Ordering::Release);
        } else {
            unsafe {
                self.waves.get(prev).next.store(wave_idx, Ordering::Release);
            }
        }
        let new_depth = tile.depth.fetch_add(1, Ordering::SeqCst) + 1;

        // Transition tile state atomically so the wave is guaranteed to be discovered.
        loop {
            let st = tile.state.load(Ordering::SeqCst);
            match st {
                TILE_IDLE => {
                    if tile
                        .state
                        .compare_exchange_weak(
                            TILE_IDLE,
                            TILE_QUEUED,
                            Ordering::SeqCst,
                            Ordering::Relaxed,
                        )
                        .is_ok()
                    {
                        self.publish_ready(tile_idx, new_depth);
                        break;
                    }
                }
                TILE_QUEUED => {
                    // Promote to hot tree if depth crossed threshold while waiting.
                    if new_depth == self.config.hot_depth_threshold {
                        self.hot_tree.set_bit(tile_idx);
                    }
                    break;
                }
                TILE_OWNED => {
                    if tile
                        .state
                        .compare_exchange_weak(
                            TILE_OWNED,
                            TILE_OWNED_DIRTY,
                            Ordering::SeqCst,
                            Ordering::Relaxed,
                        )
                        .is_ok()
                    {
                        break;
                    }
                }
                TILE_OWNED_DIRTY => break,
                _ => unreachable!(),
            }
        }
    }

    /// Claim the highest-priority ready unclaimed tile (`Hot` tier first, then `Normal`).
    pub fn claim_tile(&self, worker_hint: usize) -> Option<usize> {
        loop {
            let tile_idx = self
                .hot_tree
                .claim_any(worker_hint)
                .or_else(|| self.normal_tree.claim_any(worker_hint))?;

            let tile = &self.tiles[tile_idx];
            if tile
                .state
                .compare_exchange(TILE_QUEUED, TILE_OWNED, Ordering::SeqCst, Ordering::Acquire)
                .is_ok()
            {
                return Some(tile_idx);
            }
            // Stale duplicate bit (e.g., tile was promoted to Hot and claimed there first).
        }
    }

    /// Pop the oldest wave from an exclusively owned tile (`claim_tile` holder only).
    pub fn pop_wave(&self, tile_idx: usize) -> Option<u32> {
        let tile = &self.tiles[tile_idx];
        if tile.depth.load(Ordering::Acquire) == 0 {
            return None;
        }
        // Wait briefly if producer just swapped tail from NONE and is storing head.
        let h = loop {
            let v = tile.head.load(Ordering::Acquire);
            if v != NONE_IDX {
                break v;
            }
            if tile.depth.load(Ordering::Acquire) == 0 {
                return None;
            }
            core::hint::spin_loop();
        };

        let next = unsafe { self.waves.get(h).next.load(Ordering::Acquire) };
        if next != NONE_IDX {
            tile.head.store(next, Ordering::Release);
            tile.depth.fetch_sub(1, Ordering::AcqRel);
            return Some(h);
        }

        // Possibly the sole element in the queue.
        tile.head.store(NONE_IDX, Ordering::Release);
        if tile
            .tail
            .compare_exchange(h, NONE_IDX, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            tile.depth.fetch_sub(1, Ordering::AcqRel);
            return Some(h);
        }

        // A producer swapped `tail` from `h` -> `new_wave` concurrently; wait for link.
        let linked_next = loop {
            let n = unsafe { self.waves.get(h).next.load(Ordering::Acquire) };
            if n != NONE_IDX {
                break n;
            }
            core::hint::spin_loop();
        };
        tile.head.store(linked_next, Ordering::Release);
        tile.depth.fetch_sub(1, Ordering::AcqRel);
        Some(h)
    }

    /// Release exclusive ownership of `tile_idx` after draining up to `tile_quantum` waves.
    /// Automatically re-queues the tile if more waves remain or arrived concurrently.
    pub fn release_tile(&self, tile_idx: usize) {
        let tile = &self.tiles[tile_idx];
        let rem = tile.depth.load(Ordering::SeqCst);
        if rem > 0 {
            tile.state.store(TILE_QUEUED, Ordering::SeqCst);
            self.publish_ready(tile_idx, rem);
            return;
        }
        match tile
            .state
            .compare_exchange(TILE_OWNED, TILE_IDLE, Ordering::SeqCst, Ordering::SeqCst)
        {
            Ok(_) => {}
            Err(TILE_OWNED_DIRTY) => {
                // Producer appended concurrently; re-arm as QUEUED so no wave is stranded.
                let cur_depth = tile.depth.load(Ordering::SeqCst).max(1);
                tile.state.store(TILE_QUEUED, Ordering::SeqCst);
                self.publish_ready(tile_idx, cur_depth);
            }
            Err(_) => {}
        }
    }

    /// Drain up to `tile_quantum` oldest-first waves from a claimed tile, recycling each
    /// wave slot back into `self.waves` after `exec` runs, then release the tile.
    pub fn run_tile_quantum(&self, tile_idx: usize, mut exec: impl FnMut(&WaveState)) -> u32 {
        let mut ran = 0u32;
        while ran < self.config.tile_quantum {
            let Some(wave_idx) = self.pop_wave(tile_idx) else {
                break;
            };
            unsafe {
                exec(self.waves.get(wave_idx));
            }
            self.waves.free(wave_idx);
            ran += 1;
        }
        self.release_tile(tile_idx);
        ran
    }

    pub fn trees_empty(&self) -> bool {
        self.hot_tree.is_empty() && self.normal_tree.is_empty()
    }
}

// ============================================================================
// 64×64 Super-Tile Binning Scheduler (4,096 Cache-Line-Aligned Bins + 2-Level Bitmask)
// ============================================================================

/// Lightweight 8-byte triangle reference stored inside a 64×64 super-tile `BinBlock`.
#[repr(C)]
#[derive(Copy, Clone, Default, Debug)]
pub struct BinTriRef {
    pub tri_idx: u32,
    pub state_slot: u32,
}

/// Fixed-capacity chunk of up to `BIN_BLOCK_TRIS` (63) triangle references queued to a single
/// super-tile (exact 512 B = 4 × 128 B cache lines, zero tail padding).
/// `next_p1` stores `0` for NONE and `blk_idx + 1` for a linked successor so all-zero memory is
/// a valid idle `BinBlock` (zero-paged at device creation via `alloc_zeroed`).
#[repr(C, align(128))]
pub struct BinBlock {
    pub next_p1: AtomicU32,
    pub len: u32,
    pub entries: [BinTriRef; BIN_BLOCK_TRIS],
}

impl Default for BinBlock {
    fn default() -> Self {
        Self {
            next_p1: AtomicU32::new(0),
            len: 0,
            entries: [BinTriRef::default(); BIN_BLOCK_TRIS],
        }
    }
}

/// Pool of `BinBlock`s recycled through per-worker 64-entry alloc/free magazines.
pub struct BinBlockPool<const CAP: usize> {
    slots: ZeroedArray<UnsafeCell<BinBlock>, CAP>,
    free: MagazineIndexPool<CAP>,
}

unsafe impl<const CAP: usize> Send for BinBlockPool<CAP> {}
unsafe impl<const CAP: usize> Sync for BinBlockPool<CAP> {}

impl<const CAP: usize> BinBlockPool<CAP> {
    pub fn new_boxed() -> Self {
        Self::try_new_boxed().expect("BinBlockPool allocation failed")
    }

    pub fn try_new_boxed() -> Option<Self> {
        let slots = unsafe { try_box_zeroed_array::<UnsafeCell<BinBlock>, CAP>()? };
        Some(Self {
            slots,
            free: MagazineIndexPool::new_boxed(),
        })
    }

    /// Allocate a bin block using `worker_id`'s exclusive local magazine.
    ///
    /// # Safety
    /// No other thread may concurrently access magazine `worker_id`.
    #[inline]
    pub unsafe fn alloc_local(&self, worker_id: usize) -> Option<u32> {
        let idx = unsafe { self.free.alloc_local(worker_id)? };
        unsafe {
            let blk = &mut *self.slots.get_unchecked(idx as usize).get();
            blk.next_p1.store(0, Ordering::Relaxed);
            blk.len = 0;
        }
        Some(idx)
    }

    /// Free a bin block into `worker_id`'s exclusive local magazine.
    ///
    /// # Safety
    /// No other thread may concurrently access magazine `worker_id`.
    #[inline]
    pub unsafe fn free_local(&self, worker_id: usize, idx: u32) {
        unsafe { self.free.free_local(worker_id, idx) };
    }

    /// Flush `worker_id`'s exclusive local magazine to the central pool.
    ///
    /// # Safety
    /// No other thread may concurrently access magazine `worker_id`.
    #[inline]
    pub unsafe fn flush_local(&self, worker_id: usize) {
        unsafe { self.free.flush_local(worker_id) };
    }

    #[inline]
    pub fn free_count(&self) -> usize {
        self.free.approx_free()
    }

    /// # Safety
    /// Caller must hold exclusive ownership of `idx`.
    #[allow(clippy::mut_from_ref)]
    #[inline]
    pub unsafe fn get_mut(&self, idx: u32) -> &mut BinBlock {
        &mut *self.slots[idx as usize].get()
    }

    /// # Safety
    /// Caller must ensure no concurrent mutable alias to `entries`/`len` of `idx`.
    #[inline]
    pub unsafe fn get(&self, idx: u32) -> &BinBlock {
        &*self.slots[idx as usize].get()
    }
}

/// Lock-free 3-level bitmask tree covering all 16,384 super-tiles (`8K×8K`, ~16 KiB, zero false sharing).
pub struct SuperTileBitmaskTree {
    l0: ZeroedArray<CachePadded<AtomicU64>, ST_L0_WORDS>,
    l1: ZeroedArray<CachePadded<AtomicU64>, ST_L1_WORDS>,
    l2: CachePadded<AtomicU64>,
}

impl SuperTileBitmaskTree {
    pub fn new_boxed() -> Self {
        Self::try_new_boxed().expect("SuperTileBitmaskTree allocation failed")
    }

    pub fn try_new_boxed() -> Option<Self> {
        Some(Self {
            l0: unsafe { try_box_zeroed_array::<CachePadded<AtomicU64>, ST_L0_WORDS>()? },
            l1: unsafe { try_box_zeroed_array::<CachePadded<AtomicU64>, ST_L1_WORDS>()? },
            l2: CachePadded(AtomicU64::new(0)),
        })
    }

    #[inline]
    pub fn set_bit(&self, st_idx: usize) {
        debug_assert!(st_idx < MAX_SUPER_TILES);
        let l0_idx = st_idx >> 6;
        let l0_bit = 1u64 << (st_idx & 63);
        let l1_idx = l0_idx >> 6;
        let l1_bit = 1u64 << (l0_idx & 63);
        let l2_bit = 1u64 << l1_idx;
        self.l0[l0_idx].fetch_or(l0_bit, Ordering::SeqCst);
        if (self.l1[l1_idx].load(Ordering::SeqCst) & l1_bit) == 0 {
            self.l1[l1_idx].fetch_or(l1_bit, Ordering::SeqCst);
        }
        if (self.l2.load(Ordering::SeqCst) & l2_bit) == 0 {
            self.l2.fetch_or(l2_bit, Ordering::SeqCst);
        }
    }

    #[inline]
    fn try_clear_l2_bit(&self, l1_idx: usize) {
        let l2_bit = 1u64 << l1_idx;
        self.l2.fetch_and(!l2_bit, Ordering::SeqCst);
        if self.l1[l1_idx].load(Ordering::SeqCst) != 0 {
            self.l2.fetch_or(l2_bit, Ordering::SeqCst);
        }
    }

    #[inline]
    fn try_clear_l1_bit(&self, l1_idx: usize, l0_idx: usize) {
        let l1_bit = 1u64 << (l0_idx & 63);
        let prev1 = self.l1[l1_idx].fetch_and(!l1_bit, Ordering::SeqCst);
        if self.l0[l0_idx].load(Ordering::SeqCst) != 0 {
            self.l1[l1_idx].fetch_or(l1_bit, Ordering::SeqCst);
            let l2_bit = 1u64 << l1_idx;
            if (self.l2.load(Ordering::SeqCst) & l2_bit) == 0 {
                self.l2.fetch_or(l2_bit, Ordering::SeqCst);
            }
            return;
        }
        if (prev1 & !l1_bit) == 0 {
            self.try_clear_l2_bit(l1_idx);
        }
    }

    pub fn claim_any(&self, worker_hint: usize) -> Option<usize> {
        loop {
            let root = self.l2.load(Ordering::Acquire);
            if root == 0 {
                return None;
            }
            let l1_idx = pick_rotated_bit(root, worker_hint);
            let mid = self.l1[l1_idx].load(Ordering::Acquire);
            if mid == 0 {
                self.try_clear_l2_bit(l1_idx);
                continue;
            }
            let l0_sub = pick_rotated_bit(mid, worker_hint.wrapping_mul(3));
            let l0_idx = (l1_idx << 6) | l0_sub;
            let mut leaf = self.l0[l0_idx].load(Ordering::Acquire);
            if leaf == 0 {
                self.try_clear_l1_bit(l1_idx, l0_idx);
                continue;
            }
            while leaf != 0 {
                let bit_pos = pick_rotated_bit(leaf, worker_hint.wrapping_mul(7));
                let mask = 1u64 << bit_pos;
                let prev = self.l0[l0_idx].fetch_and(!mask, Ordering::SeqCst);
                if (prev & mask) != 0 {
                    if (prev & !mask) == 0 {
                        self.try_clear_l1_bit(l1_idx, l0_idx);
                    }
                    return Some((l0_idx << 6) | bit_pos);
                }
                leaf = prev & !mask;
            }
            self.try_clear_l1_bit(l1_idx, l0_idx);
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.l2.load(Ordering::SeqCst) == 0
    }

    #[inline]
    pub fn is_empty_relaxed(&self) -> bool {
        self.l2.load(Ordering::Relaxed) == 0
    }
}

/// Cache-line-aligned per-super-tile intrusive FIFO queue (`65,536 × 128 B = 8 MiB` virtual, zero-paged).
/// `head_p1` / `tail_p1` store `0` for empty and `blk_idx + 1` for a valid block so all-zero
/// memory is a valid idle queue (`TILE_IDLE == 0`).
#[repr(C, align(128))]
struct SuperTileQueueHeader {
    head_p1: AtomicU32,
    tail_p1: AtomicU32,
    depth: AtomicU32,
    state: AtomicU32,
}

/// Lock-free 64×64 super-tile scheduler (16,384 bins covering 8K×8K).
/// Preserves strict per-pixel Vulkan draw order while giving the owning worker exclusive
/// lock-free access to all 64 inner 8×8 sub-tiles and their Hi-Z metadata in L1 cache.
pub struct SuperTileScheduler<const BLOCK_CAP: usize> {
    pub blocks: BinBlockPool<BLOCK_CAP>,
    pub block_quantum: u32,
    bins: ZeroedArray<SuperTileQueueHeader, MAX_SUPER_TILES>,
    ready_tree: SuperTileBitmaskTree,
}

impl<const BLOCK_CAP: usize> SuperTileScheduler<BLOCK_CAP> {
    pub fn new_boxed(block_quantum: u32) -> Self {
        Self::try_new_boxed(block_quantum).expect("SuperTileScheduler allocation failed")
    }

    pub fn try_new_boxed(block_quantum: u32) -> Option<Self> {
        Some(Self {
            blocks: BinBlockPool::try_new_boxed()?,
            block_quantum: block_quantum.max(1),
            bins: unsafe { try_box_zeroed_array::<SuperTileQueueHeader, MAX_SUPER_TILES>()? },
            ready_tree: SuperTileBitmaskTree::try_new_boxed()?,
        })
    }

    /// Wait-free append of a populated `BinBlock` to super-tile `st_idx`'s FIFO queue.
    pub fn enqueue_block(&self, st_idx: usize, blk_idx: u32) {
        debug_assert!(st_idx < MAX_SUPER_TILES);
        let bin = &self.bins[st_idx];
        let blk_p1 = blk_idx + 1;
        unsafe {
            self.blocks.get(blk_idx).next_p1.store(0, Ordering::Relaxed);
        }
        let prev_p1 = bin.tail_p1.swap(blk_p1, Ordering::AcqRel);
        if prev_p1 == 0 {
            bin.head_p1.store(blk_p1, Ordering::Release);
        } else {
            unsafe {
                self.blocks
                    .get(prev_p1 - 1)
                    .next_p1
                    .store(blk_p1, Ordering::Release);
            }
        }
        bin.depth.fetch_add(1, Ordering::SeqCst);

        let mut st = bin.state.load(Ordering::SeqCst);
        loop {
            match st {
                TILE_IDLE => {
                    match bin.state.compare_exchange_weak(
                        TILE_IDLE,
                        TILE_QUEUED,
                        Ordering::SeqCst,
                        Ordering::SeqCst,
                    ) {
                        Ok(_) => {
                            self.ready_tree.set_bit(st_idx);
                            break;
                        }
                        Err(cur) => st = cur,
                    }
                }
                TILE_QUEUED | TILE_OWNED_DIRTY => break,
                TILE_OWNED => {
                    match bin.state.compare_exchange_weak(
                        TILE_OWNED,
                        TILE_OWNED_DIRTY,
                        Ordering::SeqCst,
                        Ordering::SeqCst,
                    ) {
                        Ok(_) => break,
                        Err(cur) => st = cur,
                    }
                }
                _ => unreachable!(),
            }
        }
    }

    pub fn claim_supertile(&self, worker_hint: usize) -> Option<usize> {
        loop {
            let st_idx = self.ready_tree.claim_any(worker_hint)?;
            let bin = &self.bins[st_idx];
            if bin
                .state
                .compare_exchange(TILE_QUEUED, TILE_OWNED, Ordering::SeqCst, Ordering::Acquire)
                .is_ok()
            {
                return Some(st_idx);
            }
        }
    }

    pub fn pop_block(&self, st_idx: usize) -> Option<u32> {
        let bin = &self.bins[st_idx];
        if bin.depth.load(Ordering::Acquire) == 0 {
            return None;
        }
        let mut spins = 0u32;
        let h_p1 = loop {
            let v = bin.head_p1.load(Ordering::Acquire);
            if v != 0 {
                break v;
            }
            if bin.depth.load(Ordering::Acquire) == 0 {
                return None;
            }
            spins = spins.wrapping_add(1);
            if spins < 64 {
                core::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        };
        let h = h_p1 - 1;

        let next_p1 = unsafe { self.blocks.get(h).next_p1.load(Ordering::Acquire) };
        if next_p1 != 0 {
            bin.head_p1.store(next_p1, Ordering::Release);
            bin.depth.fetch_sub(1, Ordering::AcqRel);
            return Some(h);
        }

        bin.head_p1.store(0, Ordering::Release);
        if bin
            .tail_p1
            .compare_exchange(h_p1, 0, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            bin.depth.fetch_sub(1, Ordering::AcqRel);
            return Some(h);
        }

        let mut link_spins = 0u32;
        let linked_next_p1 = loop {
            let n = unsafe { self.blocks.get(h).next_p1.load(Ordering::Acquire) };
            if n != 0 {
                break n;
            }
            link_spins = link_spins.wrapping_add(1);
            if link_spins < 64 {
                core::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        };
        bin.head_p1.store(linked_next_p1, Ordering::Release);
        bin.depth.fetch_sub(1, Ordering::AcqRel);
        Some(h)
    }

    pub fn release_supertile(&self, st_idx: usize) {
        let bin = &self.bins[st_idx];
        loop {
            let rem = bin.depth.load(Ordering::SeqCst);
            if rem > 0 {
                bin.state.store(TILE_QUEUED, Ordering::SeqCst);
                self.ready_tree.set_bit(st_idx);
                return;
            }
            match bin.state.compare_exchange(
                TILE_OWNED,
                TILE_IDLE,
                Ordering::SeqCst,
                Ordering::Acquire,
            ) {
                Ok(_) => return,
                Err(TILE_OWNED_DIRTY) => {
                    // Clear DIRTY back to OWNED and re-check `depth` so we never spuriously
                    // re-queue an empty super-tile whose enqueued block was already drained.
                    bin.state.store(TILE_OWNED, Ordering::SeqCst);
                    continue;
                }
                Err(_) => return,
            }
        }
    }

    /// Drain up to `block_quantum` FIFO `BinBlock`s from an exclusively owned super-tile,
    /// recycling each block into `worker_id`'s 64-entry local free magazine.
    /// # Safety
    /// No other thread may concurrently access magazine `worker_id`.
    pub unsafe fn run_supertile_quantum(
        &self,
        st_idx: usize,
        worker_id: usize,
        mut exec: impl FnMut(&[BinTriRef]),
    ) -> u32 {
        struct ReleaseGuard<'a, const CAP: usize> {
            sched: &'a SuperTileScheduler<CAP>,
            st_idx: usize,
        }
        impl<const CAP: usize> Drop for ReleaseGuard<'_, CAP> {
            fn drop(&mut self) {
                self.sched.release_supertile(self.st_idx);
            }
        }
        let _guard = ReleaseGuard {
            sched: self,
            st_idx,
        };
        let mut ran = 0u32;
        while ran < self.block_quantum {
            let Some(blk_idx) = self.pop_block(st_idx) else {
                break;
            };
            unsafe {
                let blk = self.blocks.get(blk_idx);
                let len = (blk.len as usize).min(BIN_BLOCK_TRIS);
                exec(&blk.entries[..len]);
                self.blocks.free_local(worker_id, blk_idx);
            }
            ran += 1;
        }
        ran
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ready_tree.is_empty()
    }

    #[inline]
    pub fn is_empty_relaxed(&self) -> bool {
        self.ready_tree.is_empty_relaxed()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize};
    use std::sync::Arc;
    use std::thread;

    #[test]
    fn zeroed_array_is_aligned_zeroed_and_dropped() {
        // Odd sizes too, so that the allocator returns differently aligned blocks.
        fn check<T, const N: usize>() {
            let arrays: Vec<ZeroedArray<T, N>> =
                (0..8).map(|_| unsafe { box_zeroed_array() }).collect();
            for a in &arrays {
                assert_eq!(a.as_ptr().addr() % core::mem::align_of::<T>(), 0);
                let bytes = unsafe {
                    core::slice::from_raw_parts(
                        a.as_ptr().cast::<u8>(),
                        core::mem::size_of_val(&**a),
                    )
                };
                assert!(bytes.iter().all(|&b| b == 0));
            }
        }
        #[repr(align(128))]
        struct AlignedZst;

        check::<u8, 3>();
        check::<u16, 4097>();
        check::<CachePadded<AtomicU64>, 1>();
        check::<CachePadded<AtomicU64>, 1023>();
        check::<BinBlock, 5>();
        check::<CachePadded<AtomicU64>, MAX_SUPER_TILES>();
        check::<u64, 0>();
        assert_eq!(core::mem::size_of::<AlignedZst>(), 0);
        assert_eq!(core::mem::align_of::<AlignedZst>(), 128);
        check::<AlignedZst, 7>();

        // Elements stay writable up to the last one and are dropped with the array.
        // `Option<Box<_>>` is guaranteed to represent `None` as all-zero bytes.
        let shared = Arc::new(());
        let mut a = unsafe { box_zeroed_array::<CachePadded<Option<Box<Arc<()>>>>, 33>() };
        for slot in a.iter_mut() {
            assert!(slot.0.is_none());
            slot.0 = Some(Box::new(Arc::clone(&shared)));
        }
        assert_eq!(Arc::strong_count(&shared), 34);
        drop(a);
        assert_eq!(Arc::strong_count(&shared), 1);

        // A panicking element drop still drops remaining elements and frees the backing allocation.
        #[cfg(panic = "unwind")]
        {
            struct PanicOnFirst(Option<Box<(Arc<AtomicUsize>, bool)>>);
            impl Drop for PanicOnFirst {
                fn drop(&mut self) {
                    if let Some(inner) = self.0.take() {
                        inner.0.fetch_add(1, Ordering::Relaxed);
                        if inner.1 {
                            panic!("intentional drop unwind");
                        }
                    }
                }
            }
            let drops = Arc::new(AtomicUsize::new(0));
            let mut panicky = unsafe { box_zeroed_array::<PanicOnFirst, 4>() };
            for (i, slot) in panicky.iter_mut().enumerate() {
                slot.0 = Some(Box::new((Arc::clone(&drops), i == 1)));
            }
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(panicky)));
            assert!(res.is_err());
            assert_eq!(drops.load(Ordering::Relaxed), 4);
        }
    }

    #[test]
    fn morton_roundtrip_and_supertile_hierarchy() {
        for ty in [0u32, 1, 3, 4, 7, 8, 63, 64, 255, 511, 512, 767, 1023] {
            for tx in [0u32, 1, 3, 4, 7, 8, 63, 64, 255, 511, 512, 767, 1023] {
                let idx = morton_tile_idx(tx, ty);
                assert!(idx < MAX_TILES);
                assert_eq!(morton_tile_xy(idx), (tx, ty));
            }
        }
        // Verify 8K×8K super-tile Morton roundtrip & tile-hierarchy invariant for both 64×64 and 32×32.
        for sty in [0u32, 1, 31, 53, 63, 64, 95, 127] {
            for stx in [0u32, 1, 31, 53, 63, 64, 95, 127] {
                let st_idx = morton_st_idx(stx, sty);
                assert!(st_idx < MAX_SUPER_TILES);
                assert_eq!(morton_st_xy(st_idx), (stx, sty));
                for sy in [0u32, 3, 7] {
                    for sx in [0u32, 5, 7] {
                        assert_eq!(
                            morton_tile_idx(stx * 8 + sx, sty * 8 + sy),
                            (st_idx << 6) | morton_tile_idx(sx, sy)
                        );
                    }
                }
            }
        }
        for sty in [0u32, 1, 63, 127, 128, 191, 255] {
            for stx in [0u32, 1, 63, 127, 128, 191, 255] {
                let st_idx = morton_st_idx(stx, sty);
                assert!(st_idx < MAX_SUPER_TILES);
                assert_eq!(morton_st_xy(st_idx), (stx, sty));
                for sy in [0u32, 1, 3] {
                    for sx in [0u32, 2, 3] {
                        assert_eq!(
                            morton_tile_idx(stx * 4 + sx, sty * 4 + sy),
                            (st_idx << 4) | morton_tile_idx(sx, sy)
                        );
                    }
                }
            }
        }
        // All 16 tiles in the first 32x32 super-tile (tx in 0..4, ty in 0..4) map to 0..16.
        let mut seen32 = [false; 16];
        for ty in 0..4 {
            for tx in 0..4 {
                let idx = morton_tile_idx(tx, ty);
                assert!(idx < 16);
                assert_eq!(super_tile_id(idx, SuperTileSize::S32), 0);
                seen32[idx] = true;
            }
        }
        assert!(seen32.iter().all(|&b| b));

        // All 64 tiles in the first 64x64 super-tile (tx in 0..8, ty in 0..8) map to 0..64.
        for ty in 0..8 {
            for tx in 0..8 {
                let idx = morton_tile_idx(tx, ty);
                assert!(idx < 64);
                assert_eq!(super_tile_id(idx, SuperTileSize::S64), 0);
            }
        }
    }

    #[test]
    fn stress_test_tile_sharded_producers_and_16_workers_strict_fifo() {
        const NUM_RAST: usize = 4;
        const NUM_WORKERS: usize = 12;
        const TILES_PER_RAST: usize = 64;
        const WAVES_PER_TILE: u32 = 40;
        const TOTAL_WAVES: u64 = (NUM_RAST * TILES_PER_RAST) as u64 * (WAVES_PER_TILE as u64);

        let cfg = TileSchedulerConfig {
            super_tile: SuperTileSize::S32,
            tile_quantum: 7, // intentionally non-divisor of WAVES_PER_TILE to exercise re-queueing!
            hot_depth_threshold: 8,
        };
        let sched = Arc::new(TileRunScheduler::<4096>::new_boxed(cfg));
        let done_producing = Arc::new(AtomicBool::new(false));
        let total_executed = Arc::new(AtomicU64::new(0));

        // Per-tile monotonic draw_seq verifier (each tile must execute strictly 1..=WAVES_PER_TILE!).
        let last_seq: Arc<Vec<AtomicU32>> = Arc::new(
            (0..NUM_RAST * TILES_PER_RAST)
                .map(|_| AtomicU32::new(0))
                .collect(),
        );

        // Spawn 4 tile-sharded rasterizer threads (disjoint super-tiles -> strict draw order!)
        let mut p_handles = Vec::new();
        for rast_id in 0..NUM_RAST {
            let s = Arc::clone(&sched);
            p_handles.push(thread::spawn(move || {
                // Pick 64 tiles belonging to super-tiles owned by `rast_id`.
                let my_tiles: Vec<(usize, usize)> = (0..TILES_PER_RAST)
                    .map(|k| {
                        let st = rast_id + k * NUM_RAST;
                        let tile_idx = (st << 4) | (k & 15);
                        let verify_idx = rast_id * TILES_PER_RAST + k;
                        (tile_idx, verify_idx)
                    })
                    .collect();

                for seq in 1..=WAVES_PER_TILE {
                    for &(tile_idx, verify_idx) in &my_tiles {
                        let wave_idx = loop {
                            if let Some(w) = s.waves.alloc() {
                                break w;
                            }
                            thread::yield_now();
                        };
                        unsafe {
                            let w = s.waves.get_mut(wave_idx);
                            w.tile_idx = tile_idx as u32;
                            w.prim_id = verify_idx as u32;
                            w.draw_seq = seq;
                        }
                        s.enqueue_wave(tile_idx, wave_idx);
                    }
                }
            }));
        }

        // Spawn 12 worker threads claiming tiles from the 2-tier 64^3 bitmask trees
        let mut c_handles = Vec::new();
        for wid in 0..NUM_WORKERS {
            let s = Arc::clone(&sched);
            let done = Arc::clone(&done_producing);
            let exec_cnt = Arc::clone(&total_executed);
            let seqs = Arc::clone(&last_seq);
            c_handles.push(thread::spawn(move || loop {
                if let Some(tile_idx) = s.claim_tile(wid) {
                    let ran = s.run_tile_quantum(tile_idx, |w| {
                        let v_idx = w.prim_id as usize;
                        let prev = seqs[v_idx].swap(w.draw_seq, Ordering::SeqCst);
                        assert_eq!(
                            prev + 1,
                            w.draw_seq,
                            "OUT-OF-ORDER wave on tile {tile_idx}: prev={prev} got={}",
                            w.draw_seq
                        );
                    });
                    exec_cnt.fetch_add(ran as u64, Ordering::Relaxed);
                } else if done.load(Ordering::Acquire)
                    && exec_cnt.load(Ordering::Acquire) >= TOTAL_WAVES
                {
                    break;
                } else {
                    thread::yield_now();
                }
            }));
        }

        for h in p_handles {
            h.join().unwrap();
        }
        done_producing.store(true, Ordering::Release);
        for h in c_handles {
            h.join().unwrap();
        }

        assert_eq!(total_executed.load(Ordering::SeqCst), TOTAL_WAVES);
        for (i, s) in last_seq.iter().enumerate() {
            assert_eq!(
                s.load(Ordering::SeqCst),
                WAVES_PER_TILE,
                "tile {i} incomplete"
            );
        }
        assert_eq!(sched.waves.free_count(), 4096, "wave slot leak detected");
        assert!(sched.trees_empty(), "bitmask trees not cleanly drained");
    }

    #[test]
    fn supertile_scheduler_strict_fifo_and_magazine_recycling() {
        const NUM_STS: usize = 64;
        const BLOCKS_PER_ST: u32 = 30;
        const TOTAL_REFS: u64 = (NUM_STS as u64) * (BLOCKS_PER_ST as u64) * 8;

        let sched = Arc::new(SuperTileScheduler::<2048>::new_boxed(4));
        let done_prod = Arc::new(AtomicBool::new(false));
        let total_refs = Arc::new(AtomicU64::new(0));
        let last_seq: Arc<Vec<AtomicU32>> =
            Arc::new((0..NUM_STS).map(|_| AtomicU32::new(0)).collect());

        // Single CP producer pushing blocks across 64 super-tiles while 8 workers drain concurrently.
        let s_prod = Arc::clone(&sched);
        let prod = thread::spawn(move || {
            let cp_id = crate::CP_WORKER_ID;
            let mut next_seq = [1u32; NUM_STS];
            for _b in 0..BLOCKS_PER_ST {
                for st in 0..NUM_STS {
                    let blk_idx = loop {
                        // SAFETY: single producer owns `CP_WORKER_ID` exclusively.
                        if let Some(i) = unsafe { s_prod.blocks.alloc_local(cp_id) } {
                            break i;
                        }
                        thread::yield_now();
                    };
                    unsafe {
                        let blk = s_prod.blocks.get_mut(blk_idx);
                        blk.len = 8;
                        for k in 0..8 {
                            blk.entries[k] = BinTriRef {
                                tri_idx: next_seq[st],
                                state_slot: st as u32,
                            };
                            next_seq[st] += 1;
                        }
                    }
                    s_prod.enqueue_block(st, blk_idx);
                }
            }
            // SAFETY: single producer owns `CP_WORKER_ID` exclusively.
            unsafe { s_prod.blocks.flush_local(cp_id) };
        });

        let mut workers = Vec::new();
        for wid in 0..8usize {
            let s = Arc::clone(&sched);
            let done = Arc::clone(&done_prod);
            let refs = Arc::clone(&total_refs);
            let seqs = Arc::clone(&last_seq);
            workers.push(thread::spawn(move || loop {
                if let Some(st) = s.claim_supertile(wid) {
                    // SAFETY: each worker thread owns `wid` (0..8) exclusively.
                    unsafe {
                        s.run_supertile_quantum(st, wid, |entries| {
                            for e in entries {
                                let prev = seqs[st].swap(e.tri_idx, Ordering::SeqCst);
                                assert_eq!(prev + 1, e.tri_idx, "out-of-order super-tile {st}");
                                refs.fetch_add(1, Ordering::Relaxed);
                            }
                        });
                    }
                } else {
                    unsafe { s.blocks.flush_local(wid) };
                    if done.load(Ordering::Acquire) && refs.load(Ordering::Acquire) >= TOTAL_REFS {
                        break;
                    }
                    thread::yield_now();
                }
            }));
        }

        prod.join().unwrap();
        done_prod.store(true, Ordering::Release);
        for w in workers {
            w.join().unwrap();
        }
        assert_eq!(total_refs.load(Ordering::SeqCst), TOTAL_REFS);
        assert_eq!(sched.blocks.free_count(), 2048);
        assert!(sched.is_empty());
    }
}
