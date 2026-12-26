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

//! Zero-dynamic-allocation concurrency primitives and adaptive backpressure
//! scheduler for VROOOM (Vulkan Rust Out-of-Order Machine).

pub mod tile_sched;

pub use tile_sched::{
    box_zeroed_array, morton_st_idx, morton_st_xy, morton_tile_idx, morton_tile_xy, super_tile_id,
    try_box_zeroed_array, BinBlock, BinBlockPool, BinTriRef, SuperTileBitmaskTree,
    SuperTileScheduler, SuperTileSize, TileBitmaskTree, TileRunScheduler, TileSchedulerConfig,
    WaveKind, WaveState, WaveStatePool, BIN_BLOCK_TRIS, MAX_FB_DIM, MAX_SUPER_TILES,
    MAX_SUPER_TILE_GRID_DIM, MAX_TILES, NONE_IDX, ST_L0_WORDS, ST_L1_WORDS, SUPER_TILE_GRID_DIM,
    SUPER_TILE_PX, TILE_GRID_DIM, TILE_PX,
};

use core::cell::UnsafeCell;
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicBool, AtomicIsize, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, LockResult, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};

/// Recover the inner guard or value from a `std::sync::LockResult`, avoiding
/// cascading poison panics across FFI boundaries or worker threads.
pub trait PoisonExt<T> {
    fn unpoisoned(self) -> T;
}

impl<T> PoisonExt<T> for LockResult<T> {
    #[inline]
    fn unpoisoned(self) -> T {
        self.unwrap_or_else(|e| e.into_inner())
    }
}

/// Cache-line padded wrapper (`128 B` to eliminate both x86-64 L2 spatial-prefetcher pair
/// contention and ARM64 / Apple Silicon 128 B cache-line false sharing).
#[repr(align(128))]
#[derive(Debug, Default)]
pub struct CachePadded<T>(pub T);

impl<T> core::ops::Deref for CachePadded<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T> core::ops::DerefMut for CachePadded<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

/// Configurable logical SIMD wave width.
///
/// Decoupled from Cranelift's physical 128-bit (`F32X4`/`I32X4`) vector width so
/// each wave runs `W / 4` strips of 2x2 pixel quads (or vertices/compute lanes).
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum WaveWidth {
    /// 4 lanes = 1 quad (2x2), 1x F32X4.
    W4 = 4,
    /// 16 lanes = 4 quads (4x4 half-tile), 4x F32X4 (64 B per f32 attr = 1 cache line).
    W16 = 16,
    /// 64 lanes = 16 quads (full 8x8 tile!), 16x F32X4, native `u64` subgroup mask.
    W64 = 64,
}

impl WaveWidth {
    pub const fn lanes(self) -> usize {
        self as usize
    }

    pub const fn quads(self) -> usize {
        (self as usize) / 4
    }

    pub fn from_env() -> Self {
        match std::env::var("VROOOM_WAVE_WIDTH").ok().as_deref() {
            Some("4") => Self::W4,
            Some("16") => Self::W16,
            Some("64") => Self::W64,
            _ => Self::W64,
        }
    }
}

impl Default for WaveWidth {
    fn default() -> Self {
        Self::W64
    }
}

struct RingSlot<T> {
    seq: AtomicUsize,
    val: UnsafeCell<MaybeUninit<T>>,
}

/// Fixed-capacity, lock-free MPMC bounded ring buffer (Vyukov algorithm).
///
/// Allocates zero heap memory after construction; `CAP` must be a power of two >= 2.
pub struct BoundedRing<T, const CAP: usize> {
    slots: Box<[RingSlot<T>; CAP]>,
    enqueue_pos: CachePadded<AtomicUsize>,
    dequeue_pos: CachePadded<AtomicUsize>,
}

unsafe impl<T: Send, const CAP: usize> Send for BoundedRing<T, CAP> {}
unsafe impl<T: Send, const CAP: usize> Sync for BoundedRing<T, CAP> {}

impl<T, const CAP: usize> BoundedRing<T, CAP> {
    const ASSERT_POW2: () = assert!(CAP >= 2 && CAP.is_power_of_two(), "CAP must be power of two >= 2");
    const MASK: usize = CAP - 1;

    /// Allocate the fixed backing array once (e.g., at `vkCreateDevice` time).
    pub fn new_boxed() -> Self {
        let _ = Self::ASSERT_POW2;
        let mut vec: Vec<RingSlot<T>> = Vec::with_capacity(CAP);
        for i in 0..CAP {
            vec.push(RingSlot {
                seq: AtomicUsize::new(i),
                val: UnsafeCell::new(MaybeUninit::uninit()),
            });
        }
        let boxed_slice = vec.into_boxed_slice();
        let raw = Box::into_raw(boxed_slice) as *mut [RingSlot<T>; CAP];
        let slots = unsafe { Box::from_raw(raw) };
        Self {
            slots,
            enqueue_pos: CachePadded(AtomicUsize::new(0)),
            dequeue_pos: CachePadded(AtomicUsize::new(0)),
        }
    }

    #[inline]
    pub const fn capacity(&self) -> usize {
        CAP
    }

    #[inline]
    pub fn approx_len(&self) -> usize {
        // Load dequeue_pos before enqueue_pos and clamp signed difference so concurrent
        // consumer progress can never wrap unsigned subtraction to `CAP`.
        let deq = self.dequeue_pos.load(Ordering::Relaxed);
        let enq = self.enqueue_pos.load(Ordering::Relaxed);
        let diff = enq.wrapping_sub(deq) as isize;
        diff.clamp(0, CAP as isize) as usize
    }

    #[inline]
    pub fn fill_pct(&self) -> usize {
        (self.approx_len() * 100) / CAP
    }

    /// Attempt to push `value` without blocking or allocating.
    /// Returns `Err(value)` if the ring is full.
    pub fn try_push(&self, value: T) -> Result<(), T> {
        let mut pos = self.enqueue_pos.load(Ordering::Relaxed);
        loop {
            let slot = &self.slots[pos & Self::MASK];
            let seq = slot.seq.load(Ordering::Acquire);
            let diff = (seq as isize).wrapping_sub(pos as isize);
            if diff == 0 {
                match self.enqueue_pos.compare_exchange_weak(
                    pos,
                    pos.wrapping_add(1),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        unsafe {
                            (*slot.val.get()).write(value);
                        }
                        slot.seq.store(pos.wrapping_add(1), Ordering::Release);
                        return Ok(());
                    }
                    Err(next) => {
                        pos = next;
                        core::hint::spin_loop();
                    }
                }
            } else if diff < 0 {
                return Err(value);
            } else {
                core::hint::spin_loop();
                pos = self.enqueue_pos.load(Ordering::Relaxed);
            }
        }
    }

    /// Attempt to pop an item without blocking.
    pub fn try_pop(&self) -> Option<T> {
        let mut pos = self.dequeue_pos.load(Ordering::Relaxed);
        loop {
            let slot = &self.slots[pos & Self::MASK];
            let seq = slot.seq.load(Ordering::Acquire);
            let diff = (seq as isize).wrapping_sub(pos.wrapping_add(1) as isize);
            if diff == 0 {
                match self.dequeue_pos.compare_exchange_weak(
                    pos,
                    pos.wrapping_add(1),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        let val = unsafe { (*slot.val.get()).assume_init_read() };
                        slot.seq.store(pos.wrapping_add(CAP), Ordering::Release);
                        return Some(val);
                    }
                    Err(next) => {
                        pos = next;
                        core::hint::spin_loop();
                    }
                }
            } else if diff < 0 {
                return None;
            } else {
                core::hint::spin_loop();
                pos = self.dequeue_pos.load(Ordering::Relaxed);
            }
        }
    }
}

impl<T, const CAP: usize> Drop for BoundedRing<T, CAP> {
    fn drop(&mut self) {
        while self.try_pop().is_some() {}
    }
}

/// Runtime-capacity lock-free MPMC bounded ring buffer (Vyukov algorithm).
/// Allocates once at construction (`cap` must be a power of two >= 2); zero runtime allocs.
pub struct DynamicBoundedRing<T> {
    slots: Box<[RingSlot<T>]>,
    mask: usize,
    cap: usize,
    enqueue_pos: CachePadded<AtomicUsize>,
    dequeue_pos: CachePadded<AtomicUsize>,
}

unsafe impl<T: Send> Send for DynamicBoundedRing<T> {}
unsafe impl<T: Send> Sync for DynamicBoundedRing<T> {}

impl<T> DynamicBoundedRing<T> {
    pub fn new_boxed(cap: usize) -> Self {
        assert!(cap >= 2 && cap.is_power_of_two(), "cap must be power of two >= 2");
        let mut vec: Vec<RingSlot<T>> = Vec::with_capacity(cap);
        for i in 0..cap {
            vec.push(RingSlot {
                seq: AtomicUsize::new(i),
                val: UnsafeCell::new(MaybeUninit::uninit()),
            });
        }
        Self {
            slots: vec.into_boxed_slice(),
            mask: cap - 1,
            cap,
            enqueue_pos: CachePadded(AtomicUsize::new(0)),
            dequeue_pos: CachePadded(AtomicUsize::new(0)),
        }
    }

    #[inline]
    pub fn try_push(&self, value: T) -> Result<(), T> {
        let mut pos = self.enqueue_pos.load(Ordering::Relaxed);
        loop {
            let slot = unsafe { self.slots.get_unchecked(pos & self.mask) };
            let seq = slot.seq.load(Ordering::Acquire);
            let diff = (seq as isize).wrapping_sub(pos as isize);
            if diff == 0 {
                match self.enqueue_pos.compare_exchange_weak(
                    pos,
                    pos.wrapping_add(1),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        unsafe {
                            (*slot.val.get()).write(value);
                        }
                        slot.seq.store(pos.wrapping_add(1), Ordering::Release);
                        return Ok(());
                    }
                    Err(next) => {
                        pos = next;
                        core::hint::spin_loop();
                    }
                }
            } else if diff < 0 {
                return Err(value);
            } else {
                core::hint::spin_loop();
                pos = self.enqueue_pos.load(Ordering::Relaxed);
            }
        }
    }

    /// Spin-retry push for bounded rings whose capacity strictly exceeds the conserved number
    /// of in-flight tokens (handles transient Vyukov consumer preemption without dropping slots).
    #[inline]
    pub fn push_conserved(&self, mut value: T) {
        let mut spins = 0u32;
        loop {
            match self.try_push(value) {
                Ok(()) => return,
                Err(v) => {
                    value = v;
                    spins = spins.wrapping_add(1);
                    if spins < 64 {
                        core::hint::spin_loop();
                    } else {
                        thread::yield_now();
                    }
                }
            }
        }
    }

    #[inline]
    pub fn try_pop(&self) -> Option<T> {
        let mut pos = self.dequeue_pos.load(Ordering::Relaxed);
        loop {
            let slot = unsafe { self.slots.get_unchecked(pos & self.mask) };
            let seq = slot.seq.load(Ordering::Acquire);
            let diff = (seq as isize).wrapping_sub(pos.wrapping_add(1) as isize);
            if diff == 0 {
                match self.dequeue_pos.compare_exchange_weak(
                    pos,
                    pos.wrapping_add(1),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        let val = unsafe { (*slot.val.get()).assume_init_read() };
                        slot.seq.store(pos.wrapping_add(self.cap), Ordering::Release);
                        return Some(val);
                    }
                    Err(next) => {
                        pos = next;
                        core::hint::spin_loop();
                    }
                }
            } else if diff < 0 {
                return None;
            } else {
                core::hint::spin_loop();
                pos = self.dequeue_pos.load(Ordering::Relaxed);
            }
        }
    }
}

impl<T> Drop for DynamicBoundedRing<T> {
    fn drop(&mut self) {
        while self.try_pop().is_some() {}
    }
}

/// Magazine block size for per-worker 2-level index pools (64 indices per central transfer).
pub const MAG_BATCH: usize = 64;
/// Maximum distinct thread-exclusive worker magazine slots per device pool.
pub const MAX_MAG_WORKERS: usize = 256;
/// Dedicated magazine slot reserved exclusively for the per-device Command Processor thread.
pub const CP_WORKER_ID: usize = MAX_MAG_WORKERS - 1;

#[repr(align(128))]
struct WorkerMagazine {
    alloc_buf: [u32; MAG_BATCH],
    alloc_len: usize,
    free_buf: [u32; MAG_BATCH],
    free_len: usize,
}

impl WorkerMagazine {
    const fn new() -> Self {
        Self {
            alloc_buf: [0; MAG_BATCH],
            alloc_len: 0,
            free_buf: [0; MAG_BATCH],
            free_len: 0,
        }
    }
}

/// Two-level lock-free index pool:
/// - Fast path: per-worker 64-entry `alloc_buf` & `free_buf` magazines (zero atomics!).
/// - Central redistribution tier: lock-free batch ring moving 64 indices per CAS (`64x` less
///   contention) plus an overflow ring for partial magazines flushed when workers go idle.
pub struct MagazineIndexPool<const CAP: usize> {
    workers: Box<[CachePadded<UnsafeCell<WorkerMagazine>>; MAX_MAG_WORKERS]>,
    central_batches: DynamicBoundedRing<[u32; MAG_BATCH]>,
    central_overflow: DynamicBoundedRing<u32>,
    approx_free: CachePadded<AtomicIsize>,
}

unsafe impl<const CAP: usize> Send for MagazineIndexPool<CAP> {}
unsafe impl<const CAP: usize> Sync for MagazineIndexPool<CAP> {}

impl<const CAP: usize> MagazineIndexPool<CAP> {
    const ASSERT_VALID: () = assert!(
        CAP >= MAG_BATCH && CAP.is_power_of_two() && CAP < (u32::MAX as usize),
        "MagazineIndexPool CAP must be a power of two in [64, u32::MAX)"
    );

    pub fn new_boxed() -> Self {
        let _ = Self::ASSERT_VALID;
        let mut wv: Vec<CachePadded<UnsafeCell<WorkerMagazine>>> =
            Vec::with_capacity(MAX_MAG_WORKERS);
        for _ in 0..MAX_MAG_WORKERS {
            wv.push(CachePadded(UnsafeCell::new(WorkerMagazine::new())));
        }
        let workers_raw = Box::into_raw(wv.into_boxed_slice())
            as *mut [CachePadded<UnsafeCell<WorkerMagazine>>; MAX_MAG_WORKERS];

        let num_batches = CAP / MAG_BATCH;
        // 2x slack prevents transient Vyukov ring saturation under concurrent consumer preemption.
        let batch_ring_cap = (num_batches * 2).next_power_of_two().max(4);
        let central_batches = DynamicBoundedRing::new_boxed(batch_ring_cap);
        for b in 0..num_batches {
            let mut arr = [0u32; MAG_BATCH];
            let base = (b * MAG_BATCH) as u32;
            for i in 0..MAG_BATCH {
                arr[i] = base + (i as u32);
            }
            central_batches.push_conserved(arr);
        }
        let central_overflow = DynamicBoundedRing::new_boxed((CAP * 2).next_power_of_two());

        Self {
            workers: unsafe { Box::from_raw(workers_raw) },
            central_batches,
            central_overflow,
            approx_free: CachePadded(AtomicIsize::new(CAP as isize)),
        }
    }

    #[inline]
    pub fn approx_free(&self) -> usize {
        self.approx_free.load(Ordering::Relaxed).max(0) as usize
    }

    #[inline]
    fn push_full_batch(&self, batch: [u32; MAG_BATCH]) {
        if let Err(returned) = self.central_batches.try_push(batch) {
            for &v in &returned {
                self.central_overflow.push_conserved(v);
            }
        }
        self.approx_free
            .fetch_add(MAG_BATCH as isize, Ordering::Relaxed);
    }

    /// Allocate one slot using thread-exclusive worker magazine `worker_id` (0 atomics on hit;
    /// 1 central CAS per 64 allocations on refill).
    #[inline]
    pub fn alloc_local(&self, worker_id: usize) -> Option<u32> {
        if worker_id >= MAX_MAG_WORKERS {
            return self.alloc_central();
        }
        let mag = unsafe { &mut *self.workers[worker_id].get() };
        if mag.alloc_len > 0 {
            mag.alloc_len -= 1;
            return Some(mag.alloc_buf[mag.alloc_len]);
        }
        // Hot L1 reuse: pop directly from local free magazine with zero atomics & zero copies.
        if mag.free_len > 0 {
            mag.free_len -= 1;
            return Some(mag.free_buf[mag.free_len]);
        }
        // Refill 64 slots in a single central batch pop.
        if let Some(batch) = self.central_batches.try_pop() {
            self.approx_free
                .fetch_sub(MAG_BATCH as isize, Ordering::Relaxed);
            mag.alloc_buf = batch;
            mag.alloc_len = MAG_BATCH - 1;
            return Some(mag.alloc_buf[MAG_BATCH - 1]);
        }
        // Reclaim partial batches flushed to central overflow by idle workers.
        let mut n = 0usize;
        while n < MAG_BATCH {
            if let Some(v) = self.central_overflow.try_pop() {
                mag.alloc_buf[n] = v;
                n += 1;
            } else {
                break;
            }
        }
        if n > 0 {
            self.approx_free.fetch_sub(n as isize, Ordering::Relaxed);
            mag.alloc_len = n - 1;
            return Some(mag.alloc_buf[n - 1]);
        }
        None
    }

    /// Free one slot into thread-exclusive worker magazine `worker_id` (0 atomics until 64
    /// slots accumulate, then 1 central batch push).
    #[inline]
    pub fn free_local(&self, worker_id: usize, idx: u32) {
        if worker_id >= MAX_MAG_WORKERS {
            self.free_central(idx);
            return;
        }
        let mag = unsafe { &mut *self.workers[worker_id].get() };
        if mag.free_len < MAG_BATCH {
            mag.free_buf[mag.free_len] = idx;
            mag.free_len += 1;
            return;
        }
        let batch = mag.free_buf;
        mag.free_buf[0] = idx;
        mag.free_len = 1;
        self.push_full_batch(batch);
    }

    /// Return any locally cached indices in `worker_id`'s magazines back to the central tier
    /// so idle workers never strand slots under high occupancy.
    #[inline]
    pub fn flush_local(&self, worker_id: usize) {
        if worker_id >= MAX_MAG_WORKERS {
            return;
        }
        let mag = unsafe { &mut *self.workers[worker_id].get() };
        if mag.free_len == MAG_BATCH {
            let batch = mag.free_buf;
            mag.free_len = 0;
            self.push_full_batch(batch);
        }
        if mag.alloc_len == MAG_BATCH {
            let batch = mag.alloc_buf;
            mag.alloc_len = 0;
            self.push_full_batch(batch);
        }
        // Recombine partial alloc + free magazines into a full 64-entry batch whenever possible
        // so flushing preserves `central_batches` instead of shredding into `central_overflow`.
        let combined = mag.free_len + mag.alloc_len;
        if combined >= MAG_BATCH {
            let mut batch = [0u32; MAG_BATCH];
            let f = mag.free_len;
            batch[..f].copy_from_slice(&mag.free_buf[..f]);
            let need = MAG_BATCH - f;
            let rem = mag.alloc_len - need;
            batch[f..MAG_BATCH].copy_from_slice(&mag.alloc_buf[rem..mag.alloc_len]);
            mag.free_len = 0;
            mag.alloc_len = rem;
            self.push_full_batch(batch);
        }
        if mag.free_len > 0 {
            let n = mag.free_len;
            mag.free_len = 0;
            for i in 0..n {
                self.central_overflow.push_conserved(mag.free_buf[i]);
            }
            self.approx_free.fetch_add(n as isize, Ordering::Relaxed);
        }
        if mag.alloc_len > 0 {
            let n = mag.alloc_len;
            mag.alloc_len = 0;
            for i in 0..n {
                self.central_overflow.push_conserved(mag.alloc_buf[i]);
            }
            self.approx_free.fetch_add(n as isize, Ordering::Relaxed);
        }
    }

    /// Untagged central allocation fallback for callers without a dedicated `worker_id`.
    #[inline]
    pub fn alloc_central(&self) -> Option<u32> {
        if let Some(v) = self.central_overflow.try_pop() {
            self.approx_free.fetch_sub(1, Ordering::Relaxed);
            return Some(v);
        }
        if let Some(batch) = self.central_batches.try_pop() {
            self.approx_free.fetch_sub(1, Ordering::Relaxed);
            for i in 0..(MAG_BATCH - 1) {
                self.central_overflow.push_conserved(batch[i]);
            }
            return Some(batch[MAG_BATCH - 1]);
        }
        None
    }

    /// Untagged central free fallback for callers without a dedicated `worker_id`.
    #[inline]
    pub fn free_central(&self, idx: u32) {
        self.central_overflow.push_conserved(idx);
        self.approx_free.fetch_add(1, Ordering::Relaxed);
    }
}

/// Maximum slots supported by `SlotPool` (4M entries; fits comfortably within 32-bit `GenHandle` slot).
const MAX_SLOT_POOL_CAP: usize = 1 << 22;

/// Growable generational object pool for Vulkan non-dispatchable handles.
///
/// Reserves up to `CAP.min(256)` entries initially for low idle memory overhead, recycles freed
/// slots in O(1) via LIFO free-stack with zero allocations, and grows dynamically on demand
/// (up to `MAX_SLOT_POOL_CAP`) so heavy workloads like Chrome Skia texture caches never exhaust
/// fixed handle caps.
pub struct SlotPool<T, const CAP: usize> {
    entries: Vec<SlotEntry<T>>,
    free_queue: VecDeque<u32>,
    live: usize,
}

struct SlotEntry<T> {
    generation: u32,
    occupied: bool,
    initialized: bool,
    value: MaybeUninit<T>,
}

impl<T, const CAP: usize> SlotPool<T, CAP> {
    pub fn new_boxed() -> Self {
        let init_cap = CAP.min(256);
        Self {
            entries: Vec::with_capacity(init_cap),
            free_queue: VecDeque::with_capacity(init_cap),
            live: 0,
        }
    }

    pub fn insert(&mut self, value: T) -> Option<(u32, u32)> {
        self.try_insert(value).ok()
    }

    pub fn try_insert(&mut self, value: T) -> Result<(u32, u32), T> {
        if let Some(slot) = self.free_queue.pop_front() {
            let entry = &mut self.entries[slot as usize];
            debug_assert!(!entry.occupied);
            if entry.initialized {
                entry.initialized = false;
                unsafe { entry.value.assume_init_drop() };
            }
            entry.occupied = true;
            entry.value.write(value);
            entry.initialized = true;
            self.live += 1;
            return Ok((slot, entry.generation));
        }
        if self.entries.len() >= MAX_SLOT_POOL_CAP {
            return Err(value);
        }
        if self.entries.try_reserve(1).is_err() {
            return Err(value);
        }
        let slot = self.entries.len() as u32;
        self.entries.push(SlotEntry {
            generation: 1,
            occupied: true,
            initialized: true,
            value: MaybeUninit::new(value),
        });
        self.live += 1;
        Ok((slot, 1))
    }

    /// Allocate a slot, reusing an already-initialized recycled value in-place when available
    /// (avoiding zeroing/moving large structs across alloc/reset cycles), then calling `init`.
    pub fn alloc_reused<D, I>(&mut self, default_fn: D, init: I) -> Option<(u32, u32)>
    where
        D: FnOnce() -> T,
        I: FnOnce(&mut T),
    {
        if let Some(slot) = self.free_queue.pop_front() {
            let entry = &mut self.entries[slot as usize];
            debug_assert!(!entry.occupied);
            let val_ref = if entry.initialized {
                unsafe { entry.value.assume_init_mut() }
            } else {
                let def = default_fn();
                let r = entry.value.write(def);
                entry.initialized = true;
                r
            };
            init(val_ref);
            entry.occupied = true;
            self.live += 1;
            return Some((slot, entry.generation));
        }
        if self.entries.len() >= MAX_SLOT_POOL_CAP {
            return None;
        }
        if self.entries.try_reserve(1).is_err() {
            return None;
        }
        let slot = self.entries.len() as u32;
        let mut val = default_fn();
        init(&mut val);
        self.entries.push(SlotEntry {
            generation: 1,
            occupied: true,
            initialized: true,
            value: MaybeUninit::new(val),
        });
        self.live += 1;
        Some((slot, 1))
    }

    pub fn get(&self, slot: u32, generation: u32) -> Option<&T> {
        let entry = self.entries.get(slot as usize)?;
        if entry.occupied && entry.generation == generation {
            Some(unsafe { entry.value.assume_init_ref() })
        } else {
            None
        }
    }

    pub fn get_mut(&mut self, slot: u32, generation: u32) -> Option<&mut T> {
        let entry = self.entries.get_mut(slot as usize)?;
        if entry.occupied && entry.generation == generation {
            Some(unsafe { entry.value.assume_init_mut() })
        } else {
            None
        }
    }

    /// Borrow two distinct live slots simultaneously (`slot_a != slot_b`), returning
    /// `(None, None)` if `slot_a == slot_b`.
    pub fn get_two_mut(
        &mut self,
        slot_a: u32,
        gen_a: u32,
        slot_b: u32,
        gen_b: u32,
    ) -> (Option<&mut T>, Option<&mut T>) {
        let ia = slot_a as usize;
        let ib = slot_b as usize;
        if ia == ib || ia >= self.entries.len() || ib >= self.entries.len() {
            return (None, None);
        }
        let (ea, eb) = if ia < ib {
            let (left, right) = self.entries.split_at_mut(ib);
            (&mut left[ia], &mut right[0])
        } else {
            let (left, right) = self.entries.split_at_mut(ia);
            (&mut right[0], &mut left[ib])
        };
        let ra = if ea.occupied && ea.generation == gen_a {
            Some(unsafe { ea.value.assume_init_mut() })
        } else {
            None
        };
        let rb = if eb.occupied && eb.generation == gen_b {
            Some(unsafe { eb.value.assume_init_mut() })
        } else {
            None
        };
        (ra, rb)
    }

    pub fn remove(&mut self, slot: u32, generation: u32) -> Option<T> {
        let entry = self.entries.get_mut(slot as usize)?;
        if !entry.occupied || entry.generation != generation {
            return None;
        }
        entry.occupied = false;
        entry.initialized = false;
        // Increment 24-bit generation, skipping 0.
        entry.generation = (entry.generation.wrapping_add(1)) & 0x00ff_ffff;
        if entry.generation == 0 {
            entry.generation = 1;
        }
        let val = unsafe { entry.value.assume_init_read() };
        if self.free_queue.try_reserve(1).is_ok() {
            self.free_queue.push_back(slot);
        }
        self.live -= 1;
        Some(val)
    }

    /// Release a slot back to the free queue while keeping its backing value initialized
    /// after running `reset` in-place, for fast `alloc_reused` recycling.
    pub fn remove_recycle<R>(&mut self, slot: u32, generation: u32, reset: R) -> bool
    where
        R: FnOnce(&mut T),
    {
        let Some(entry) = self.entries.get_mut(slot as usize) else {
            return false;
        };
        if !entry.occupied || entry.generation != generation {
            return false;
        }
        entry.occupied = false;
        entry.generation = (entry.generation.wrapping_add(1)) & 0x00ff_ffff;
        if entry.generation == 0 {
            entry.generation = 1;
        }
        self.live -= 1;
        // Re-enqueue the slot even if `reset` panics so `live` and `free_queue` stay consistent.
        struct RecycleGuard<'a> {
            q: &'a mut VecDeque<u32>,
            slot: u32,
        }
        impl Drop for RecycleGuard<'_> {
            fn drop(&mut self) {
                if self.q.try_reserve(1).is_ok() {
                    self.q.push_back(self.slot);
                }
            }
        }
        let _guard = RecycleGuard {
            q: &mut self.free_queue,
            slot,
        };
        reset(unsafe { entry.value.assume_init_mut() });
        true
    }

    pub fn live_count(&self) -> usize {
        self.live
    }

    pub fn for_each_live_mut<F: FnMut(&mut T)>(&mut self, mut f: F) {
        for entry in self.entries.iter_mut() {
            if entry.occupied && entry.initialized {
                unsafe { f(entry.value.assume_init_mut()) };
            }
        }
    }
}

impl<T, const CAP: usize> Drop for SlotPool<T, CAP> {
    fn drop(&mut self) {
        for entry in self.entries.iter_mut() {
            if entry.initialized {
                entry.occupied = false;
                entry.initialized = false;
                unsafe { entry.value.assume_init_drop() };
            }
        }
    }
}

const SLAB_OCCUPIED_BIT: u32 = 1u32 << 31;
const SLAB_GEN_MASK: u32 = 0x00ff_ffff;

struct ConcurrentSlabSlot<T> {
    /// Bit 31 = occupied (1 = live, 0 = free); bits 23..0 = non-zero 24-bit generation.
    state: AtomicU32,
    /// True when `value` holds an initialized `T` (only mutated under `alloc` lock).
    initialized: UnsafeCell<bool>,
    value: UnsafeCell<MaybeUninit<T>>,
}

struct ConcurrentSlabAlloc {
    next_slot: u32,
    free_queue: VecDeque<u32>,
    live: usize,
}

/// Lock-free-read chunked generational object slab.
///
/// Chunks are heap-allocated on demand and NEVER moved or freed until `Drop`, so
/// `get_ref_lockfree` and `get_mut_lockfree` resolve `(slot, generation)` in two
/// acquire loads with zero mutex locks and zero atomic RMWs, while preserving full
/// 24-bit generational stale-handle detection.
pub struct ConcurrentSlab<T, const CHUNK_SHIFT: usize, const NUM_CHUNKS: usize> {
    chunks: Box<[AtomicPtr<ConcurrentSlabSlot<T>>]>,
    alloc: Mutex<ConcurrentSlabAlloc>,
    live_atomic: AtomicUsize,
}

unsafe impl<T: Send, const CHUNK_SHIFT: usize, const NUM_CHUNKS: usize> Send
    for ConcurrentSlab<T, CHUNK_SHIFT, NUM_CHUNKS>
{
}
unsafe impl<T: Send + Sync, const CHUNK_SHIFT: usize, const NUM_CHUNKS: usize> Sync
    for ConcurrentSlab<T, CHUNK_SHIFT, NUM_CHUNKS>
{
}

pub struct ConcurrentSlabGuard<'a, T, const CHUNK_SHIFT: usize, const NUM_CHUNKS: usize> {
    slab: &'a ConcurrentSlab<T, CHUNK_SHIFT, NUM_CHUNKS>,
    alloc: MutexGuard<'a, ConcurrentSlabAlloc>,
}

impl<T, const CHUNK_SHIFT: usize, const NUM_CHUNKS: usize>
    ConcurrentSlab<T, CHUNK_SHIFT, NUM_CHUNKS>
{
    const CHUNK_LEN: usize = 1usize << CHUNK_SHIFT;
    const CHUNK_MASK: u32 = (Self::CHUNK_LEN as u32) - 1;
    const MAX_SLOTS: usize = Self::CHUNK_LEN * NUM_CHUNKS;

    pub fn new_boxed() -> Self {
        let mut dir = Vec::with_capacity(NUM_CHUNKS);
        for _ in 0..NUM_CHUNKS {
            dir.push(AtomicPtr::new(core::ptr::null_mut()));
        }
        Self {
            chunks: dir.into_boxed_slice(),
            alloc: Mutex::new(ConcurrentSlabAlloc {
                next_slot: 0,
                free_queue: VecDeque::with_capacity(Self::CHUNK_LEN.min(256)),
                live: 0,
            }),
            live_atomic: AtomicUsize::new(0),
        }
    }

    #[inline]
    pub fn lock(
        &self,
    ) -> Result<
        ConcurrentSlabGuard<'_, T, CHUNK_SHIFT, NUM_CHUNKS>,
        PoisonError<ConcurrentSlabGuard<'_, T, CHUNK_SHIFT, NUM_CHUNKS>>,
    > {
        match self.alloc.lock() {
            Ok(alloc) => Ok(ConcurrentSlabGuard { slab: self, alloc }),
            Err(e) => Err(PoisonError::new(ConcurrentSlabGuard {
                slab: self,
                alloc: e.into_inner(),
            })),
        }
    }

    #[inline]
    pub fn live_count_lockfree(&self) -> usize {
        self.live_atomic.load(Ordering::Relaxed)
    }

    #[inline(always)]
    fn slot_ptr(&self, slot: u32) -> *const ConcurrentSlabSlot<T> {
        let chunk_idx = (slot >> CHUNK_SHIFT) as usize;
        if chunk_idx >= NUM_CHUNKS {
            return core::ptr::null();
        }
        let chunk_ptr = self.chunks[chunk_idx].load(Ordering::Acquire);
        if chunk_ptr.is_null() {
            return core::ptr::null();
        }
        unsafe { chunk_ptr.add((slot & Self::CHUNK_MASK) as usize) }
    }

    fn ensure_chunk(&self, chunk_idx: usize) -> Option<*mut ConcurrentSlabSlot<T>> {
        let existing = self.chunks[chunk_idx].load(Ordering::Relaxed);
        if !existing.is_null() {
            return Some(existing);
        }
        let mut slots = Vec::<ConcurrentSlabSlot<T>>::new();
        if slots.try_reserve_exact(Self::CHUNK_LEN).is_err() {
            return None;
        }
        for _ in 0..Self::CHUNK_LEN {
            slots.push(ConcurrentSlabSlot {
                state: AtomicU32::new(1),
                initialized: UnsafeCell::new(false),
                value: UnsafeCell::new(MaybeUninit::uninit()),
            });
        }
        let boxed = slots.into_boxed_slice();
        let raw = Box::into_raw(boxed) as *mut ConcurrentSlabSlot<T>;
        self.chunks[chunk_idx].store(raw, Ordering::Release);
        Some(raw)
    }

    /// Lock-free O(1) shared lookup by `(slot, generation)` — zero mutex, zero atomic RMW.
    ///
    /// # Safety
    /// Caller must ensure the object at `(slot, generation)` is not concurrently destroyed
    /// or mutably modified while the returned reference is live (guaranteed by Vulkan external
    /// synchronization for referenced buffers/views/samplers/templates during descriptor updates).
    #[inline(always)]
    pub unsafe fn get_ref_lockfree(&self, slot: u32, generation: u32) -> Option<&T> {
        let sp = self.slot_ptr(slot);
        if sp.is_null() {
            return None;
        }
        let entry = &*sp;
        if entry.state.load(Ordering::Acquire) == (SLAB_OCCUPIED_BIT | (generation & SLAB_GEN_MASK))
        {
            Some((*entry.value.get()).assume_init_ref())
        } else {
            None
        }
    }

    /// Lock-free O(1) exclusive lookup for externally-synchronized Vulkan objects (e.g.
    /// `VkDescriptorSet` during `vkUpdateDescriptorSets`, per Vulkan §14.2.5).
    ///
    /// # Safety
    /// Caller must guarantee exclusive access to `(slot, generation)` (no concurrent access
    /// to the same handle; concurrent access to distinct handles is safe).
    #[inline(always)]
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn get_mut_lockfree(&self, slot: u32, generation: u32) -> Option<&mut T> {
        let sp = self.slot_ptr(slot);
        if sp.is_null() {
            return None;
        }
        let entry = &*sp;
        if entry.state.load(Ordering::Acquire) == (SLAB_OCCUPIED_BIT | (generation & SLAB_GEN_MASK))
        {
            Some((*entry.value.get()).assume_init_mut())
        } else {
            None
        }
    }
}

impl<T, const CHUNK_SHIFT: usize, const NUM_CHUNKS: usize>
    ConcurrentSlabGuard<'_, T, CHUNK_SHIFT, NUM_CHUNKS>
{
    pub fn insert(&mut self, value: T) -> Option<(u32, u32)> {
        self.try_insert(value).ok()
    }

    pub fn try_insert(&mut self, value: T) -> Result<(u32, u32), T> {
        if let Some(slot) = self.alloc.free_queue.pop_front() {
            let chunk_idx = (slot >> CHUNK_SHIFT) as usize;
            let chunk_ptr = self.slab.chunks[chunk_idx].load(Ordering::Relaxed);
            let entry = unsafe { &*chunk_ptr.add((slot & ConcurrentSlab::<T, CHUNK_SHIFT, NUM_CHUNKS>::CHUNK_MASK) as usize) };
            let cur_state = entry.state.load(Ordering::Relaxed);
            debug_assert!((cur_state & SLAB_OCCUPIED_BIT) == 0);
            let gen = cur_state & SLAB_GEN_MASK;
            unsafe {
                if *entry.initialized.get() {
                    *entry.initialized.get() = false;
                    (*entry.value.get()).assume_init_drop();
                }
                (*entry.value.get()).write(value);
                *entry.initialized.get() = true;
            }
            entry.state.store(SLAB_OCCUPIED_BIT | gen, Ordering::Release);
            self.alloc.live += 1;
            self.slab.live_atomic.store(self.alloc.live, Ordering::Relaxed);
            return Ok((slot, gen));
        }
        let slot = self.alloc.next_slot;
        if (slot as usize) >= ConcurrentSlab::<T, CHUNK_SHIFT, NUM_CHUNKS>::MAX_SLOTS {
            return Err(value);
        }
        let chunk_idx = (slot >> CHUNK_SHIFT) as usize;
        let Some(chunk_ptr) = self.slab.ensure_chunk(chunk_idx) else {
            return Err(value);
        };
        let entry = unsafe {
            &*chunk_ptr.add(
                (slot & ConcurrentSlab::<T, CHUNK_SHIFT, NUM_CHUNKS>::CHUNK_MASK) as usize,
            )
        };
        unsafe {
            *entry.initialized.get() = true;
            (*entry.value.get()).write(value);
        }
        entry.state.store(SLAB_OCCUPIED_BIT | 1, Ordering::Release);
        self.alloc.next_slot = slot + 1;
        self.alloc.live += 1;
        self.slab.live_atomic.store(self.alloc.live, Ordering::Relaxed);
        Ok((slot, 1))
    }

    pub fn alloc_reused<D, I>(&mut self, default_fn: D, init: I) -> Option<(u32, u32)>
    where
        D: FnOnce() -> T,
        I: FnOnce(&mut T),
    {
        if let Some(slot) = self.alloc.free_queue.pop_front() {
            let chunk_idx = (slot >> CHUNK_SHIFT) as usize;
            let chunk_ptr = self.slab.chunks[chunk_idx].load(Ordering::Relaxed);
            let entry = unsafe {
                &*chunk_ptr.add(
                    (slot & ConcurrentSlab::<T, CHUNK_SHIFT, NUM_CHUNKS>::CHUNK_MASK) as usize,
                )
            };
            let cur_state = entry.state.load(Ordering::Relaxed);
            debug_assert!((cur_state & SLAB_OCCUPIED_BIT) == 0);
            let gen = cur_state & SLAB_GEN_MASK;
            unsafe {
                let val_ref = if *entry.initialized.get() {
                    (*entry.value.get()).assume_init_mut()
                } else {
                    let def = default_fn();
                    let r = (*entry.value.get()).write(def);
                    *entry.initialized.get() = true;
                    r
                };
                init(val_ref);
            }
            entry.state.store(SLAB_OCCUPIED_BIT | gen, Ordering::Release);
            self.alloc.live += 1;
            self.slab.live_atomic.store(self.alloc.live, Ordering::Relaxed);
            return Some((slot, gen));
        }
        let slot = self.alloc.next_slot;
        if (slot as usize) >= ConcurrentSlab::<T, CHUNK_SHIFT, NUM_CHUNKS>::MAX_SLOTS {
            return None;
        }
        let chunk_idx = (slot >> CHUNK_SHIFT) as usize;
        let chunk_ptr = self.slab.ensure_chunk(chunk_idx)?;
        let entry = unsafe {
            &*chunk_ptr.add(
                (slot & ConcurrentSlab::<T, CHUNK_SHIFT, NUM_CHUNKS>::CHUNK_MASK) as usize,
            )
        };
        let mut val = default_fn();
        init(&mut val);
        unsafe {
            *entry.initialized.get() = true;
            (*entry.value.get()).write(val);
        }
        entry.state.store(SLAB_OCCUPIED_BIT | 1, Ordering::Release);
        self.alloc.next_slot = slot + 1;
        self.alloc.live += 1;
        self.slab.live_atomic.store(self.alloc.live, Ordering::Relaxed);
        Some((slot, 1))
    }

    #[inline]
    pub fn get(&self, slot: u32, generation: u32) -> Option<&T> {
        unsafe { self.slab.get_ref_lockfree(slot, generation) }
    }

    #[inline]
    pub fn get_mut(&mut self, slot: u32, generation: u32) -> Option<&mut T> {
        unsafe { self.slab.get_mut_lockfree(slot, generation) }
    }

    pub fn remove(&mut self, slot: u32, generation: u32) -> Option<T> {
        let sp = self.slab.slot_ptr(slot);
        if sp.is_null() {
            return None;
        }
        let entry = unsafe { &*sp };
        let expected = SLAB_OCCUPIED_BIT | (generation & SLAB_GEN_MASK);
        if entry.state.load(Ordering::Relaxed) != expected {
            return None;
        }
        let mut next_gen = (generation.wrapping_add(1)) & SLAB_GEN_MASK;
        if next_gen == 0 {
            next_gen = 1;
        }
        entry.state.store(next_gen, Ordering::Release);
        let val = unsafe {
            *entry.initialized.get() = false;
            (*entry.value.get()).assume_init_read()
        };
        if self.alloc.free_queue.try_reserve(1).is_ok() {
            self.alloc.free_queue.push_back(slot);
        }
        self.alloc.live -= 1;
        self.slab.live_atomic.store(self.alloc.live, Ordering::Relaxed);
        Some(val)
    }

    pub fn remove_recycle<R>(&mut self, slot: u32, generation: u32, reset: R) -> bool
    where
        R: FnOnce(&mut T),
    {
        let sp = self.slab.slot_ptr(slot);
        if sp.is_null() {
            return false;
        }
        let entry = unsafe { &*sp };
        let expected = SLAB_OCCUPIED_BIT | (generation & SLAB_GEN_MASK);
        if entry.state.load(Ordering::Relaxed) != expected {
            return false;
        }
        let mut next_gen = (generation.wrapping_add(1)) & SLAB_GEN_MASK;
        if next_gen == 0 {
            next_gen = 1;
        }
        entry.state.store(next_gen, Ordering::Release);
        self.alloc.live -= 1;
        self.slab.live_atomic.store(self.alloc.live, Ordering::Relaxed);
        struct RecycleGuard<'a> {
            q: &'a mut VecDeque<u32>,
            slot: u32,
        }
        impl Drop for RecycleGuard<'_> {
            fn drop(&mut self) {
                if self.q.try_reserve(1).is_ok() {
                    self.q.push_back(self.slot);
                }
            }
        }
        let _guard = RecycleGuard {
            q: &mut self.alloc.free_queue,
            slot,
        };
        unsafe {
            reset((*entry.value.get()).assume_init_mut());
        }
        true
    }

    /// Phase 1 of two-phase lock-free retirement: unpublish `(slot, generation)` so no new
    /// `get_ref_lockfree` / `get_mut_lockfree` / `for_each_live_mut` call can observe it,
    /// while leaving `entry.value` untouched and withholding `slot` from `free_queue` until
    /// in-flight lock-free readers drain and [`finish_detached_remove`] or
    /// [`finish_detached_recycle`] is called.
    pub fn detach(&mut self, slot: u32, generation: u32) -> bool {
        let sp = self.slab.slot_ptr(slot);
        if sp.is_null() {
            return false;
        }
        let entry = unsafe { &*sp };
        let expected = SLAB_OCCUPIED_BIT | (generation & SLAB_GEN_MASK);
        if entry.state.load(Ordering::Relaxed) != expected {
            return false;
        }
        let mut next_gen = (generation.wrapping_add(1)) & SLAB_GEN_MASK;
        if next_gen == 0 {
            next_gen = 1;
        }
        entry.state.store(next_gen, Ordering::Release);
        self.alloc.live -= 1;
        self.slab.live_atomic.store(self.alloc.live, Ordering::Relaxed);
        true
    }

    /// Phase 2 of two-phase retirement (owning remove): move the value out of a slot
    /// previously unpublished by [`detach`] and return `slot` to `free_queue`.
    ///
    /// # Safety
    /// Caller must ensure `slot` was detached by a prior [`detach`] call (and not yet finished)
    /// and that all lock-free references borrowed prior to [`detach`] have ended.
    pub unsafe fn finish_detached_remove(&mut self, slot: u32) -> Option<T> {
        let sp = self.slab.slot_ptr(slot);
        if sp.is_null() {
            return None;
        }
        let entry = &*sp;
        debug_assert!((entry.state.load(Ordering::Relaxed) & SLAB_OCCUPIED_BIT) == 0);
        if !*entry.initialized.get() {
            return None;
        }
        *entry.initialized.get() = false;
        let val = (*entry.value.get()).assume_init_read();
        if self.alloc.free_queue.try_reserve(1).is_ok() {
            self.alloc.free_queue.push_back(slot);
        }
        Some(val)
    }

    /// Phase 2 of two-phase retirement (recycled remove): run `reset` on a slot previously
    /// unpublished by [`detach`] and return `slot` to `free_queue`.
    ///
    /// # Safety
    /// Caller must ensure `slot` was detached by a prior [`detach`] call (and not yet finished)
    /// and that all lock-free references borrowed prior to [`detach`] have ended.
    pub unsafe fn finish_detached_recycle<R>(&mut self, slot: u32, reset: R)
    where
        R: FnOnce(&mut T),
    {
        let sp = self.slab.slot_ptr(slot);
        if sp.is_null() {
            return;
        }
        let entry = &*sp;
        debug_assert!((entry.state.load(Ordering::Relaxed) & SLAB_OCCUPIED_BIT) == 0);
        if !*entry.initialized.get() {
            return;
        }
        struct RecycleGuard<'a> {
            q: &'a mut VecDeque<u32>,
            slot: u32,
        }
        impl Drop for RecycleGuard<'_> {
            fn drop(&mut self) {
                if self.q.try_reserve(1).is_ok() {
                    self.q.push_back(self.slot);
                }
            }
        }
        let _guard = RecycleGuard {
            q: &mut self.alloc.free_queue,
            slot,
        };
        reset((*entry.value.get()).assume_init_mut());
    }

    #[inline]
    pub fn live_count(&self) -> usize {
        self.alloc.live
    }

    /// Visit every currently-occupied slot immutably while holding the slab's lock.
    ///
    /// Unlike [`for_each_live_mut`], this only hands out shared `&T` references so it never
    /// creates `&mut T` aliasing against concurrent lock-free readers (`get_ref_lockfree`)
    /// when interior mutability (e.g. `RwLock` inside `T`) synchronizes mutations.
    pub fn for_each_live_ref<F: FnMut(&T)>(&self, mut f: F) {
        let total = self.alloc.next_slot as usize;
        let chunk_len = ConcurrentSlab::<T, CHUNK_SHIFT, NUM_CHUNKS>::CHUNK_LEN;
        let mut visited = 0usize;
        for chunk_idx in 0..NUM_CHUNKS {
            if visited >= total {
                break;
            }
            let chunk_ptr = self.slab.chunks[chunk_idx].load(Ordering::Acquire);
            if chunk_ptr.is_null() {
                visited += chunk_len;
                continue;
            }
            let n = chunk_len.min(total - visited);
            for i in 0..n {
                let entry = unsafe { &*chunk_ptr.add(i) };
                if (entry.state.load(Ordering::Acquire) & SLAB_OCCUPIED_BIT) != 0 {
                    unsafe {
                        if *entry.initialized.get() {
                            f((*entry.value.get()).assume_init_ref());
                        }
                    }
                }
            }
            visited += n;
        }
    }

    /// Visit every currently-occupied slot mutably while holding the slab's exclusive guard.
    pub fn for_each_live_mut<F: FnMut(&mut T)>(&mut self, mut f: F) {
        let total = self.alloc.next_slot as usize;
        let chunk_len = ConcurrentSlab::<T, CHUNK_SHIFT, NUM_CHUNKS>::CHUNK_LEN;
        let mut visited = 0usize;
        for chunk_idx in 0..NUM_CHUNKS {
            if visited >= total {
                break;
            }
            let chunk_ptr = self.slab.chunks[chunk_idx].load(Ordering::Acquire);
            if chunk_ptr.is_null() {
                visited += chunk_len;
                continue;
            }
            let n = chunk_len.min(total - visited);
            for i in 0..n {
                let entry = unsafe { &*chunk_ptr.add(i) };
                if (entry.state.load(Ordering::Acquire) & SLAB_OCCUPIED_BIT) != 0 {
                    unsafe {
                        if *entry.initialized.get() {
                            f((*entry.value.get()).assume_init_mut());
                        }
                    }
                }
            }
            visited += n;
        }
    }
}

impl<T, const CHUNK_SHIFT: usize, const NUM_CHUNKS: usize> Drop
    for ConcurrentSlab<T, CHUNK_SHIFT, NUM_CHUNKS>
{
    fn drop(&mut self) {
        let chunk_len = Self::CHUNK_LEN;
        for dir_slot in self.chunks.iter_mut() {
            let raw = *dir_slot.get_mut();
            if !raw.is_null() {
                let slice_ptr = core::ptr::slice_from_raw_parts_mut(raw, chunk_len);
                let mut boxed = unsafe { Box::from_raw(slice_ptr) };
                for entry in boxed.iter_mut() {
                    if *entry.initialized.get_mut() {
                        *entry.initialized.get_mut() = false;
                        unsafe { entry.value.get_mut().assume_init_drop() };
                    }
                }
            }
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PipelineStage {
    BackendShader,
    TileRaster,
    Geometry,
    Transfer,
}

#[derive(Copy, Clone, Debug)]
pub struct SchedulerConfig {
    pub worker_threads: usize,
    pub wave_width: WaveWidth,
    /// When `backend_shader` fill % >= `high_water_pct`, rasterizer/geometry workers
    /// switch to draining `backend_shader` ("join the party").
    pub high_water_pct: usize,
    /// Hysteresis release threshold for backpressure mode.
    pub low_water_pct: usize,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        let cores = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        // Reserve 1 core for the per-device Command Processor thread, cap default at 32
        // to avoid cross-CCD/NUMA contention when multi-device apps (e.g. Chrome Skia+ANGLE)
        // run concurrently; override anytime via VROOOM_THREADS.
        let default_workers = (cores.saturating_sub(1)).clamp(1, 32);
        // Clamp strictly below `CP_WORKER_ID` (255) so worker `idx` can NEVER alias CP's magazine!
        let max_workers = MAX_MAG_WORKERS - 1;
        let worker_threads = std::env::var("VROOOM_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|n| n.clamp(1, max_workers))
            .unwrap_or(default_workers);

        Self {
            worker_threads,
            wave_width: WaveWidth::from_env(),
            high_water_pct: 75,
            low_water_pct: 40,
        }
    }
}

/// Fixed-size job descriptor flowing through the bounded stage rings.
#[derive(Copy, Clone, Debug)]
pub struct StageJob {
    pub epoch: u64,
    pub stage: PipelineStage,
    pub payload_index: u32,
    pub count: u32,
}

pub const QUEUE_CAP: usize = 4096;

/// Callback invoked by worker threads to execute a popped `StageJob`, receiving `(worker_id, job)`.
pub type JobExecutor = Arc<dyn Fn(usize, StageJob) + Send + Sync>;

/// Optional callbacks connecting worker threads to the lock-free `TileRunScheduler` / `SuperTileScheduler`.
#[derive(Clone)]
pub struct TileWorkerHooks {
    /// Claim and execute one tile/super-tile quantum for `worker_id`. Returns `true` if work ran.
    pub run_one_tile: Arc<dyn Fn(usize) -> bool + Send + Sync>,
    /// SeqCst check returning `true` if any tile ready-bitmask tree has work pending.
    pub has_ready_tiles: Arc<dyn Fn() -> bool + Send + Sync>,
    /// Relaxed check used inside the adaptive spin loop to avoid 32K SeqCst barriers/idle cycle.
    pub has_ready_tiles_relaxed: Arc<dyn Fn() -> bool + Send + Sync>,
    /// Returns `true` when fragment pools are >= 75% full so workers immediately pivot to
    /// draining fragment tiles ("join the party").
    pub under_pressure: Arc<dyn Fn() -> bool + Send + Sync>,
    /// Flush per-worker 64-entry alloc/free magazines back to central pools when going idle.
    pub flush_worker_caches: Arc<dyn Fn(usize) + Send + Sync>,
}

/// Shared fixed-ring pipeline scheduler for a single `VkDevice`.
pub static GLOBAL_WORKER_SPIN_NS: AtomicU64 = AtomicU64::new(0);
pub static GLOBAL_WORKER_SLEEP_NS: AtomicU64 = AtomicU64::new(0);
pub static GLOBAL_WORKER_SLEEP_COUNT: AtomicU64 = AtomicU64::new(0);

pub struct DeviceScheduler {
    pub config: SchedulerConfig,
    pub backend_shader: BoundedRing<StageJob, QUEUE_CAP>,
    pub tile_raster: BoundedRing<StageJob, QUEUE_CAP>,
    pub geometry: BoundedRing<StageJob, QUEUE_CAP>,
    pub transfer: BoundedRing<StageJob, QUEUE_CAP>,
    backend_pressure: CachePadded<AtomicBool>,
    in_flight_jobs: CachePadded<AtomicU64>,
    completed_jobs: CachePadded<AtomicU64>,
    sleeping_workers: CachePadded<AtomicUsize>,
    drain_waiters: CachePadded<AtomicUsize>,
    shutdown: AtomicBool,
    wake_lock: Mutex<u64>,
    wake_cv: Condvar,
    drain_lock: Mutex<()>,
    drain_cv: Condvar,
    profile: bool,
    spin_iters: u32,
    pub worker_spin_ns: AtomicU64,
    pub worker_sleep_ns: AtomicU64,
    pub worker_sleep_count: AtomicU64,
}

impl DeviceScheduler {
    pub fn new(mut config: SchedulerConfig) -> Arc<Self> {
        config.worker_threads = config.worker_threads.clamp(1, MAX_MAG_WORKERS - 1);
        let profile = std::env::var("VROOOM_PROFILE")
            .ok()
            .as_deref()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let spin_iters = std::env::var("VROOOM_SPIN_ITERS")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(32768);
        Arc::new(Self {
            config,
            backend_shader: BoundedRing::new_boxed(),
            tile_raster: BoundedRing::new_boxed(),
            geometry: BoundedRing::new_boxed(),
            transfer: BoundedRing::new_boxed(),
            backend_pressure: CachePadded(AtomicBool::new(false)),
            in_flight_jobs: CachePadded(AtomicU64::new(0)),
            completed_jobs: CachePadded(AtomicU64::new(0)),
            sleeping_workers: CachePadded(AtomicUsize::new(0)),
            drain_waiters: CachePadded(AtomicUsize::new(0)),
            shutdown: AtomicBool::new(false),
            wake_lock: Mutex::new(0),
            wake_cv: Condvar::new(),
            drain_lock: Mutex::new(()),
            drain_cv: Condvar::new(),
            profile,
            spin_iters,
            worker_spin_ns: AtomicU64::new(0),
            worker_sleep_ns: AtomicU64::new(0),
            worker_sleep_count: AtomicU64::new(0),
        })
    }

    /// Update hysteresis backpressure flag and report whether non-backend workers
    /// must immediately join the backend shader pool.
    #[inline]
    pub fn backend_under_pressure(&self) -> bool {
        let pct = self.backend_shader.fill_pct();
        let cur = self.backend_pressure.load(Ordering::Relaxed);
        if pct >= self.config.high_water_pct {
            if !cur {
                self.backend_pressure.store(true, Ordering::Relaxed);
            }
            true
        } else if pct <= self.config.low_water_pct {
            if cur {
                self.backend_pressure.store(false, Ordering::Relaxed);
            }
            false
        } else {
            cur
        }
    }

    /// Current number of enqueued or actively-executing worker jobs across all stages.
    #[inline]
    pub fn in_flight_count(&self) -> u64 {
        self.in_flight_jobs.load(Ordering::Acquire)
    }

    pub fn enqueue(&self, job: StageJob) -> Result<(), StageJob> {
        self.in_flight_jobs.fetch_add(1, Ordering::AcqRel);
        let res = match job.stage {
            PipelineStage::BackendShader => self.backend_shader.try_push(job),
            PipelineStage::TileRaster => self.tile_raster.try_push(job),
            PipelineStage::Geometry => self.geometry.try_push(job),
            PipelineStage::Transfer => self.transfer.try_push(job),
        };
        if res.is_err()
            && self.in_flight_jobs.fetch_sub(1, Ordering::SeqCst) == 1
            && self.drain_waiters.load(Ordering::SeqCst) > 0
        {
            let _g = self.drain_lock.lock().unpoisoned();
            self.drain_cv.notify_all();
        }
        res
    }

    /// Notify idle workers after enqueuing a batch of jobs (skips mutex if all workers awake).
    pub fn wake_all(&self) {
        core::sync::atomic::fence(Ordering::SeqCst);
        if self.sleeping_workers.load(Ordering::SeqCst) > 0 {
            let mut g = self.wake_lock.lock().unpoisoned();
            *g = g.wrapping_add(1);
            self.wake_cv.notify_all();
        }
    }

    /// Notify at most `count` sleeping workers (avoids thundering-herd wakeups on small dispatches
    /// where only 1 or a few workgroups are enqueued).
    pub fn wake_n(&self, count: usize) {
        if count == 0 {
            return;
        }
        core::sync::atomic::fence(Ordering::SeqCst);
        let sleeping = self.sleeping_workers.load(Ordering::SeqCst);
        if sleeping == 0 {
            return;
        }
        let mut g = self.wake_lock.lock().unpoisoned();
        *g = g.wrapping_add(1);
        if count >= sleeping {
            self.wake_cv.notify_all();
        } else {
            for _ in 0..count {
                self.wake_cv.notify_one();
            }
        }
    }

    /// Cheap relaxed check for whether any worker thread is currently parked in futex wait.
    #[inline]
    pub fn has_sleeping_workers_relaxed(&self) -> bool {
        self.sleeping_workers.load(Ordering::Relaxed) > 0
    }

    /// Configured number of worker threads in this pool.
    #[inline]
    pub fn worker_count(&self) -> usize {
        self.config.worker_threads
    }

    /// Mark a job popped directly by a producer under backpressure as completed.
    pub fn finish_inline_job(&self) {
        self.completed_jobs.fetch_add(1, Ordering::Release);
        if self.in_flight_jobs.fetch_sub(1, Ordering::SeqCst) == 1
            && self.drain_waiters.load(Ordering::SeqCst) > 0
        {
            let _g = self.drain_lock.lock().unpoisoned();
            self.drain_cv.notify_all();
        }
    }

    /// Wait until all currently enqueued in-flight worker jobs have completed
    /// (used at pipeline barriers and fence retirement).
    pub fn wait_all_idle(&self) {
        if self.in_flight_jobs.load(Ordering::Acquire) == 0 {
            return;
        }
        for _ in 0..self.spin_iters {
            core::hint::spin_loop();
            if self.in_flight_jobs.load(Ordering::Acquire) == 0 {
                return;
            }
        }
        let mut g = self.drain_lock.lock().unpoisoned();
        self.drain_waiters.fetch_add(1, Ordering::SeqCst);
        while self.in_flight_jobs.load(Ordering::SeqCst) > 0 {
            g = self.drain_cv.wait(g).unpoisoned();
        }
        self.drain_waiters.fetch_sub(1, Ordering::Relaxed);
    }

    /// Downstream-first adaptive job selection:
    /// 1. Under backend pressure, ALWAYS drain `backend_shader` first.
    /// 2. Otherwise check preferred stage, falling back downstream-first.
    pub fn pop_next(&self, preferred: PipelineStage) -> Option<StageJob> {
        if self.backend_under_pressure() {
            if let Some(j) = self.backend_shader.try_pop() {
                return Some(j);
            }
        }
        let try_stage = |s: PipelineStage| match s {
            PipelineStage::BackendShader => self.backend_shader.try_pop(),
            PipelineStage::TileRaster => self.tile_raster.try_pop(),
            PipelineStage::Geometry => self.geometry.try_pop(),
            PipelineStage::Transfer => self.transfer.try_pop(),
        };
        if let Some(j) = try_stage(preferred) {
            return Some(j);
        }
        self.backend_shader
            .try_pop()
            .or_else(|| self.tile_raster.try_pop())
            .or_else(|| self.geometry.try_pop())
            .or_else(|| self.transfer.try_pop())
    }

    pub fn spawn_workers(self: &Arc<Self>, executor: JobExecutor) -> WorkerPool {
        self.spawn_workers_with_tiles(executor, None)
    }

    pub fn spawn_workers_with_tiles(
        self: &Arc<Self>,
        executor: JobExecutor,
        tiles: Option<TileWorkerHooks>,
    ) -> WorkerPool {
        let mut handles = Vec::with_capacity(self.config.worker_threads);
        for idx in 0..self.config.worker_threads {
            let sched = Arc::clone(self);
            let exec = Arc::clone(&executor);
            let tiles_clone = tiles.clone();
            // Soft affinity split: ~60% backend shader, ~25% rasterizer, ~15% geometry
            let preferred = if idx % 10 < 6 {
                PipelineStage::BackendShader
            } else if idx % 10 < 8 {
                PipelineStage::TileRaster
            } else {
                PipelineStage::Geometry
            };
            let handle = thread::Builder::new()
                .name(format!("vrooom-w{idx}"))
                .spawn(move || {
                    while !sched.shutdown.load(Ordering::Acquire) {
                        let tile_pressure = tiles_clone
                            .as_ref()
                            .is_some_and(|t| (t.under_pressure)());
                        // When NOT under tile memory pressure and CP is synchronously blocked
                        // inside a parallel geometry batch, prioritize joining `sched.geometry`
                        // over `run_one_tile` so workers rapidly clear the CP-blocking barrier.
                        let urgent_geom = !tile_pressure && sched.geometry.approx_len() > 0;
                        if !urgent_geom && (tile_pressure || preferred == PipelineStage::BackendShader)
                        {
                            if let Some(ref t) = tiles_clone {
                                let tile_res = std::panic::catch_unwind(
                                    std::panic::AssertUnwindSafe(|| (t.run_one_tile)(idx)),
                                );
                                match tile_res {
                                    Ok(true) => continue,
                                    Ok(false) => {}
                                    Err(payload) => {
                                        eprintln!(
                                            "[vrooom] worker {idx} caught panic in fast-path tile: {payload:?}"
                                        );
                                    }
                                }
                            }
                        }
                        let popped = if urgent_geom {
                            sched.geometry.try_pop().or_else(|| sched.pop_next(preferred))
                        } else {
                            sched.pop_next(preferred)
                        };
                        if let Some(job) = popped {
                            let exec_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                                || (exec)(idx, job),
                            ));
                            if let Err(payload) = exec_res {
                                eprintln!(
                                    "[vrooom] worker {idx} caught panic in stage {:?}: {:?}",
                                    job.stage, payload
                                );
                            }
                            if sched.in_flight_jobs.fetch_sub(1, Ordering::SeqCst) == 1
                                && sched.drain_waiters.load(Ordering::SeqCst) > 0
                            {
                                let _g = sched.drain_lock.lock().unpoisoned();
                                sched.drain_cv.notify_all();
                            }
                            continue;
                        }
                        if let Some(ref t) = tiles_clone {
                            let tile_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                                || (t.run_one_tile)(idx),
                            ));
                            match tile_res {
                                Ok(true) => continue,
                                Ok(false) => {}
                                Err(payload) => {
                                    eprintln!("[vrooom] worker {idx} caught panic in tile: {payload:?}");
                                }
                            }
                        }
                        // Brief adaptive spin before touching wake_lock / Condvar so active
                        // frames avoid 32-way mutex/futex thrashing between CP and workers.
                        let spin_t0 = if sched.profile {
                            Some(std::time::Instant::now())
                        } else {
                            None
                        };
                        let mut found_work = false;
                        let max_spin = sched.spin_iters;
                        let yield_start = max_spin.saturating_sub(4);
                        for spin in 0..max_spin {
                            if spin == 8 {
                                // Only return local magazines during short spins when central pools
                                // are actually under pressure; flushing unconditionally shreds
                                // `central_batches` into contended per-index `central_overflow`.
                                if let Some(ref t) = tiles_clone {
                                    if (t.under_pressure)() {
                                        (t.flush_worker_caches)(idx);
                                    }
                                }
                            }
                            if sched.shutdown.load(Ordering::Relaxed)
                                || tiles_clone
                                    .as_ref()
                                    .is_some_and(|t| (t.has_ready_tiles_relaxed)())
                                || sched.backend_shader.approx_len() > 0
                                || sched.geometry.approx_len() > 0
                                || sched.transfer.approx_len() > 0
                            {
                                found_work = true;
                                break;
                            }
                            if spin < yield_start {
                                core::hint::spin_loop();
                            } else {
                                thread::yield_now();
                            }
                        }
                        if let Some(t0) = spin_t0 {
                            let dt = t0.elapsed().as_nanos() as u64;
                            sched.worker_spin_ns.fetch_add(dt, Ordering::Relaxed);
                            GLOBAL_WORKER_SPIN_NS.fetch_add(dt, Ordering::Relaxed);
                        }
                        if found_work {
                            continue;
                        }
                        if let Some(ref t) = tiles_clone {
                            (t.flush_worker_caches)(idx);
                        }
                        let seq = sched.wake_lock.lock().unpoisoned();
                        sched.sleeping_workers.fetch_add(1, Ordering::SeqCst);
                        // Formal Dekker StoreLoad barrier pairing with `wake_all()`'s SeqCst
                        // fence + `sleeping_workers.load(SeqCst)` so Relaxed `approx_len()`
                        // cannot hoist before our sleeping announcement on ARM64 / Apple Silicon.
                        core::sync::atomic::fence(Ordering::SeqCst);
                        let tiles_ready = tiles_clone
                            .as_ref()
                            .is_some_and(|t| (t.has_ready_tiles)());
                        if !sched.shutdown.load(Ordering::Acquire)
                            && sched.backend_shader.approx_len() == 0
                            && sched.tile_raster.approx_len() == 0
                            && sched.geometry.approx_len() == 0
                            && sched.transfer.approx_len() == 0
                            && !tiles_ready
                        {
                            let sleep_t0 = if sched.profile {
                                Some(std::time::Instant::now())
                            } else {
                                None
                            };
                            let guard = sched.wake_cv.wait(seq).unpoisoned();
                            sched.sleeping_workers.fetch_sub(1, Ordering::SeqCst);
                            if let Some(t0) = sleep_t0 {
                                let dt = t0.elapsed().as_nanos() as u64;
                                sched.worker_sleep_ns.fetch_add(dt, Ordering::Relaxed);
                                sched.worker_sleep_count.fetch_add(1, Ordering::Relaxed);
                                GLOBAL_WORKER_SLEEP_NS.fetch_add(dt, Ordering::Relaxed);
                                GLOBAL_WORKER_SLEEP_COUNT.fetch_add(1, Ordering::Relaxed);
                            }
                            drop(guard);
                        } else {
                            sched.sleeping_workers.fetch_sub(1, Ordering::SeqCst);
                            drop(seq);
                        }
                    }
                })
                .expect("failed to spawn vrooom worker thread");
            handles.push(handle);
        }
        WorkerPool {
            sched: Arc::clone(self),
            handles,
        }
    }

    pub fn completed_jobs(&self) -> u64 {
        self.completed_jobs.load(Ordering::Acquire)
    }
}

pub struct WorkerPool {
    sched: Arc<DeviceScheduler>,
    handles: Vec<JoinHandle<()>>,
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        self.sched.shutdown.store(true, Ordering::Release);
        {
            let mut g = self.sched.wake_lock.lock().unpoisoned();
            *g = g.wrapping_add(1);
            self.sched.wake_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_ring_mpmc_integrity() {
        let ring = Arc::new(BoundedRing::<usize, 256>::new_boxed());
        let producers = 4;
        let per_prod = 2000;

        let mut p_handles = Vec::new();
        for p in 0..producers {
            let r = Arc::clone(&ring);
            p_handles.push(thread::spawn(move || {
                for i in 0..per_prod {
                    let v = p * per_prod + i;
                    while r.try_push(v).is_err() {
                        thread::yield_now();
                    }
                }
            }));
        }

        let total = producers * per_prod;
        let consumed = Arc::new(AtomicUsize::new(0));
        let sum = Arc::new(AtomicUsize::new(0));
        let mut c_handles = Vec::new();
        for _ in 0..4 {
            let r = Arc::clone(&ring);
            let c = Arc::clone(&consumed);
            let s = Arc::clone(&sum);
            c_handles.push(thread::spawn(move || loop {
                if let Some(v) = r.try_pop() {
                    s.fetch_add(v, Ordering::Relaxed);
                    c.fetch_add(1, Ordering::Relaxed);
                } else if c.load(Ordering::Relaxed) >= total {
                    break;
                } else {
                    thread::yield_now();
                }
            }));
        }

        for h in p_handles {
            h.join().unwrap();
        }
        for h in c_handles {
            h.join().unwrap();
        }
        assert_eq!(consumed.load(Ordering::Relaxed), total);
        let expected_sum = (total * (total - 1)) / 2;
        assert_eq!(sum.load(Ordering::Relaxed), expected_sum);
    }

    #[test]
    fn slot_pool_generational_protection() {
        let mut pool = SlotPool::<u32, 4>::new_boxed();
        let (s0, g0) = pool.insert(100).unwrap();
        assert_eq!(pool.get(s0, g0), Some(&100));
        assert_eq!(pool.remove(s0, g0), Some(100));
        // Stale generation must fail even after slot reuse.
        let (s1, g1) = pool.insert(200).unwrap();
        assert_eq!(s0, s1);
        assert_ne!(g0, g1);
        assert_eq!(pool.get(s0, g0), None);
        assert_eq!(pool.get(s1, g1), Some(&200));
        // Grow dynamically past initial CAP=4 without returning None.
        let mut extra = Vec::new();
        for i in 0..16u32 {
            extra.push(pool.insert(300 + i).unwrap());
        }
        assert_eq!(pool.live_count(), 17);
        for (i, &(s, g)) in extra.iter().enumerate() {
            assert_eq!(pool.get(s, g), Some(&(300 + i as u32)));
        }
    }

    #[test]
    fn slot_pool_recycle_and_get_two_mut() {
        let mut pool = SlotPool::<(u32, u32), 4>::new_boxed();
        let (s0, g0) = pool.alloc_reused(|| (0, 0), |v| *v = (10, 100)).unwrap();
        let (s1, g1) = pool.alloc_reused(|| (0, 0), |v| *v = (20, 200)).unwrap();
        assert_eq!(pool.live_count(), 2);

        // Same-slot get_two_mut returns (None, None).
        assert_eq!(pool.get_two_mut(s0, g0, s0, g0), (None, None));
        // Distinct slots borrow simultaneously in either order.
        {
            let (a, b) = pool.get_two_mut(s0, g0, s1, g1);
            let a = a.unwrap();
            let b = b.unwrap();
            b.0 += a.0;
        }
        assert_eq!(pool.get(s1, g1), Some(&(30, 200)));
        {
            let (a, b) = pool.get_two_mut(s1, g1, s0, g0);
            let a = a.unwrap();
            let b = b.unwrap();
            b.1 += a.1;
        }
        assert_eq!(pool.get(s0, g0), Some(&(10, 300)));

        // Recycle s0 in-place: preserves untouched field (v.1 == 300), bumps generation.
        assert!(pool.remove_recycle(s0, g0, |v| v.0 = 0));
        assert_eq!(pool.get(s0, g0), None);
        assert_eq!(pool.live_count(), 1);

        let (s2, g2) = pool
            .alloc_reused(|| panic!("must reuse recycled slot without default_fn"), |v| v.0 = 77)
            .unwrap();
        assert_eq!(s2, s0);
        assert_ne!(g2, g0);
        assert_eq!(pool.get(s2, g2), Some(&(77, 300)));
    }

    #[test]
    fn concurrent_slab_lockfree_reads_recycle_and_multithread() {
        // Chunk size = 16 (shift 4), up to 16 chunks = 256 slots.
        let slab = Arc::new(ConcurrentSlab::<(u32, u32), 4, 16>::new_boxed());
        let mut handles = Vec::new();
        // Cross multiple chunk boundaries (40 > 16).
        {
            let mut g = slab.lock().unwrap();
            for i in 0..40u32 {
                handles.push(g.insert((i, i * 10)).unwrap());
            }
            assert_eq!(g.live_count(), 40);
        }
        assert_eq!(slab.live_count_lockfree(), 40);

        // Concurrent lock-free readers while another thread allocates/recycles distinct slots.
        let reader_slab = Arc::clone(&slab);
        let reader_handles = handles.clone();
        let reader = thread::spawn(move || {
            for _ in 0..1000 {
                for (i, &(s, gen)) in reader_handles.iter().enumerate() {
                    let v = unsafe { reader_slab.get_ref_lockfree(s, gen) }.unwrap();
                    assert_eq!(*v, (i as u32, (i as u32) * 10));
                }
            }
        });

        let mut extra = Vec::new();
        for _ in 0..20 {
            let mut g = slab.lock().unwrap();
            for j in 0..32u32 {
                extra.push(
                    g.alloc_reused(|| (0, 999), |v| v.0 = j + 1000)
                        .unwrap(),
                );
            }
            for (s, gen) in extra.drain(..) {
                assert!(g.remove_recycle(s, gen, |v| v.0 = 0));
                // Stale generation must fail lock-free lookup!
                assert_eq!(unsafe { slab.get_ref_lockfree(s, gen) }, None);
            }
        }
        reader.join().unwrap();

        // Verify recycled slot kept its untouched field `v.1 == 999`.
        let (s_new, g_new) = slab
            .lock()
            .unwrap()
            .alloc_reused(|| panic!("must reuse recycled slot"), |v| v.0 = 42)
            .unwrap();
        assert_eq!(unsafe { slab.get_ref_lockfree(s_new, g_new) }, Some(&(42, 999)));
    }

    #[test]
    fn backpressure_promotes_rasterizer_to_backend() {
        let cfg = SchedulerConfig {
            worker_threads: 1,
            wave_width: WaveWidth::W16,
            high_water_pct: 75,
            low_water_pct: 40,
        };
        let sched = DeviceScheduler::new(cfg);
        sched
            .tile_raster
            .try_push(StageJob {
                epoch: 1,
                stage: PipelineStage::TileRaster,
                payload_index: 99,
                count: 1,
            })
            .unwrap();
        // Fill backend_shader to 80%
        let target = (QUEUE_CAP * 80) / 100;
        for i in 0..target {
            sched
                .backend_shader
                .try_push(StageJob {
                    epoch: 1,
                    stage: PipelineStage::BackendShader,
                    payload_index: i as u32,
                    count: 1,
                })
                .unwrap();
        }
        assert!(sched.backend_under_pressure());
        // Even a worker preferring TileRaster must pop BackendShader first under pressure!
        let next = sched.pop_next(PipelineStage::TileRaster).unwrap();
        assert_eq!(next.stage, PipelineStage::BackendShader);
    }

    #[test]
    fn magazine_index_pool_16_thread_stress_no_loss_or_dup() {
        const CAP: usize = 4096;
        let pool = Arc::new(MagazineIndexPool::<CAP>::new_boxed());
        let ring = Arc::new(BoundedRing::<u32, CAP>::new_boxed());
        let total_ops = 40_000usize;
        let produced = Arc::new(AtomicUsize::new(0));
        let consumed = Arc::new(AtomicUsize::new(0));

        // 4 producer threads alloc_local -> push to ring; 12 consumer threads pop -> free_local.
        let mut handles = Vec::new();
        for p in 0..4usize {
            let pool = Arc::clone(&pool);
            let ring = Arc::clone(&ring);
            let prod = Arc::clone(&produced);
            handles.push(thread::spawn(move || {
                let per_p = total_ops / 4;
                for _ in 0..per_p {
                    let idx = loop {
                        if let Some(i) = pool.alloc_local(p) {
                            break i;
                        }
                        thread::yield_now();
                    };
                    while ring.try_push(idx).is_err() {
                        thread::yield_now();
                    }
                    prod.fetch_add(1, Ordering::Relaxed);
                }
                pool.flush_local(p);
            }));
        }
        for c in 0..12usize {
            let wid = 4 + c;
            let pool = Arc::clone(&pool);
            let ring = Arc::clone(&ring);
            let cons = Arc::clone(&consumed);
            handles.push(thread::spawn(move || loop {
                if let Some(idx) = ring.try_pop() {
                    pool.free_local(wid, idx);
                    cons.fetch_add(1, Ordering::Relaxed);
                } else {
                    pool.flush_local(wid);
                    if cons.load(Ordering::Acquire) >= total_ops {
                        break;
                    }
                    thread::yield_now();
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(consumed.load(Ordering::Relaxed), total_ops);

        // Drain all CAP indices and confirm every single unique index 0..CAP is intact.
        let mut seen = vec![false; CAP];
        let mut count = 0usize;
        while let Some(idx) = pool.alloc_local(0) {
            assert!(!seen[idx as usize], "duplicate index {idx}");
            seen[idx as usize] = true;
            count += 1;
        }
        assert_eq!(count, CAP);
    }

    #[test]
    fn bounded_ring_approx_len_never_underflows_concurrent() {
        let ring = Arc::new(BoundedRing::<u32, 64>::new_boxed());
        let done = Arc::new(AtomicBool::new(false));
        let r_prod = Arc::clone(&ring);
        let d_prod = Arc::clone(&done);
        let prod = thread::spawn(move || {
            for i in 0..20_000u32 {
                while r_prod.try_push(i).is_err() {
                    let len = r_prod.approx_len();
                    assert!(len <= 64, "approx_len underflowed/exceeded cap: {len}");
                    core::hint::spin_loop();
                }
            }
            d_prod.store(true, Ordering::Release);
        });
        let r_cons = Arc::clone(&ring);
        let d_cons = Arc::clone(&done);
        let cons = thread::spawn(move || {
            let mut n = 0u32;
            while n < 20_000 {
                let len = r_cons.approx_len();
                assert!(len <= 64, "approx_len underflowed/exceeded cap: {len}");
                if r_cons.try_pop().is_some() {
                    n += 1;
                } else if d_cons.load(Ordering::Acquire) {
                    core::hint::spin_loop();
                }
            }
        });
        prod.join().unwrap();
        cons.join().unwrap();
        assert_eq!(ring.approx_len(), 0);
    }

    #[test]
    fn slot_pool_fifo_reuse_and_try_insert() {
        let mut pool = SlotPool::<u32, 4>::new_boxed();
        let (s0, g0) = pool.try_insert(10).unwrap();
        let (s1, g1) = pool.try_insert(20).unwrap();
        assert_eq!(pool.remove(s0, g0), Some(10));
        assert_eq!(pool.remove(s1, g1), Some(20));
        // FIFO free queue must hand back s0 first (NOT LIFO s1), delaying ABA slot reuse.
        let (r0, rg0) = pool.try_insert(30).unwrap();
        let (r1, rg1) = pool.try_insert(40).unwrap();
        assert_eq!(r0, s0);
        assert_eq!(r1, s1);
        assert_ne!(rg0, g0);
        assert_ne!(rg1, g1);
    }

    #[cfg(panic = "unwind")]
    #[test]
    fn slot_pool_and_concurrent_slab_do_not_double_drop_on_drop_panic() {
        use std::sync::atomic::AtomicUsize;

        #[derive(Debug)]
        struct PanicDrop {
            drops: Arc<AtomicUsize>,
            panic_on_drop: bool,
        }
        impl Drop for PanicDrop {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::SeqCst);
                if self.panic_on_drop {
                    panic!("intentional drop panic");
                }
            }
        }

        // 1. SlotPool: panic while dropping a recycled initialized entry in try_insert
        let drops = Arc::new(AtomicUsize::new(0));
        let pool = std::sync::Mutex::new(SlotPool::<PanicDrop, 4>::new_boxed());
        {
            let mut g = pool.lock().unwrap();
            let (s, gen) = g
                .try_insert(PanicDrop {
                    drops: Arc::clone(&drops),
                    panic_on_drop: true,
                })
                .unwrap();
            // remove_recycle leaves `initialized = true` so the next `try_insert` drops it.
            assert!(g.remove_recycle(s, gen, |_| {}));
        }
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut g = pool.lock().unwrap();
            let _ = g.try_insert(PanicDrop {
                drops: Arc::clone(&drops),
                panic_on_drop: false,
            });
        }));
        assert!(res.is_err());
        drop(pool);
        // Must have dropped the panicking element ONCE, plus the uninserted replacement ONCE = 2.
        assert_eq!(drops.load(Ordering::SeqCst), 2);

        // 2. ConcurrentSlab: same scenario via remove_recycle + try_insert
        let drops2 = Arc::new(AtomicUsize::new(0));
        let slab = ConcurrentSlab::<PanicDrop, 4, 4>::new_boxed();
        {
            let mut g = slab.lock().unwrap();
            let (s, gen) = g
                .try_insert(PanicDrop {
                    drops: Arc::clone(&drops2),
                    panic_on_drop: true,
                })
                .unwrap();
            assert!(g.remove_recycle(s, gen, |_| {}));
        }
        let res2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut g = slab.lock().unwrap();
            let _ = g.try_insert(PanicDrop {
                drops: Arc::clone(&drops2),
                panic_on_drop: false,
            });
        }));
        assert!(res2.is_err());
        drop(slab);
        assert_eq!(drops2.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn concurrent_slab_two_phase_detach_withholds_slot_until_finish() {
        let slab = ConcurrentSlab::<String, 4, 4>::new_boxed();
        let (s0, g0) = slab.lock().unwrap().try_insert("alpha".to_string()).unwrap();
        let (s1, g1) = slab.lock().unwrap().try_insert("beta".to_string()).unwrap();

        // Simulate an in-flight lock-free reader borrowing s0 and s1 before detach.
        let r0: &String = unsafe { slab.get_ref_lockfree(s0, g0).unwrap() };
        let r1: &String = unsafe { slab.get_ref_lockfree(s1, g1).unwrap() };
        assert_eq!(r0.as_str(), "alpha");
        assert_eq!(r1.as_str(), "beta");

        // Phase 1: detach both slots. New lock-free lookups fail, double-detach fails,
        // for_each_live_mut skips them, and concurrent inserts do NOT reuse s0 or s1.
        {
            let mut g = slab.lock().unwrap();
            assert!(g.detach(s0, g0));
            assert!(!g.detach(s0, g0));
            assert!(g.detach(s1, g1));
            assert_eq!(g.live_count(), 0);
            assert!(unsafe { slab.get_ref_lockfree(s0, g0) }.is_none());
            assert!(unsafe { slab.get_ref_lockfree(s1, g1) }.is_none());
            let mut visited = 0usize;
            g.for_each_live_mut(|_| visited += 1);
            assert_eq!(visited, 0);
            let (s2, _) = g.try_insert("gamma".to_string()).unwrap();
            assert_ne!(s2, s0);
            assert_ne!(s2, s1);
        }
        // In-flight references borrowed prior to detach remain valid until quiesce ends.
        assert_eq!(r0.as_str(), "alpha");
        assert_eq!(r1.as_str(), "beta");

        // Phase 2 (after readers finish): reclaim s0 via finish_detached_remove and s1 via
        // finish_detached_recycle; subsequent inserts reuse s0 then s1 with bumped generations.
        let mut g = slab.lock().unwrap();
        assert_eq!(unsafe { g.finish_detached_remove(s0) }.as_deref(), Some("alpha"));
        unsafe {
            g.finish_detached_recycle(s1, |v| {
                v.clear();
                v.push_str("recycled");
            });
        }
        let (re0, reg0) = g.try_insert("delta".to_string()).unwrap();
        assert_eq!(re0, s0);
        assert_ne!(reg0, g0);
        let mut saw_recycled = false;
        let (re1, reg1) = g
            .alloc_reused(String::new, |v| {
                saw_recycled = v == "recycled";
                v.push_str("_ok");
            })
            .unwrap();
        assert_eq!(re1, s1);
        assert_ne!(reg1, g1);
        assert!(saw_recycled);

        // Verify for_each_live_ref visits only occupied slots without creating &mut aliasing.
        let mut seen = Vec::new();
        g.for_each_live_ref(|v| seen.push(v.clone()));
        seen.sort();
        assert_eq!(seen, vec!["delta", "gamma", "recycled_ok"]);
    }
}
