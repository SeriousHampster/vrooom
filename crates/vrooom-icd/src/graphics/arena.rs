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

//! Fixed-size `GraphicsArena`, `InBandClearPool`, parallel transfer bands, and
//! super-tile rasterization/clear execution.

use super::*;
use crate::state_ring::StateRing;
use vrooom_sched::PoisonExt;

// ============================================================================
// GraphicsArena: Lock-Free 64×64 Super-Tile Scheduler + Separate TriangleSetupPool
// ============================================================================

#[repr(C, align(64))]
pub struct InBandClearCmd {
    pub rect: PixelRect,
    pub att: ActiveAttachment,
    pub aspect_mask: u32,
    pub color_slot: u8,
    pub clear_stencil: u8,
    pub clear_depth: f32,
    pub clear_color: [f32; 4],
    pub refcount: AtomicU32,
}

impl Default for InBandClearCmd {
    fn default() -> Self {
        Self {
            rect: PixelRect::default(),
            att: ActiveAttachment::default(),
            aspect_mask: 0,
            color_slot: 0,
            clear_stencil: 0,
            clear_depth: 1.0,
            clear_color: [0.0; 4],
            refcount: AtomicU32::new(0),
        }
    }
}

pub struct InBandClearPool {
    pub(super) slots: Box<[UnsafeCell<InBandClearCmd>; IN_BAND_CLEAR_POOL_CAP]>,
    pub(super) indices: MagazineIndexPool<IN_BAND_CLEAR_POOL_CAP>,
}

unsafe impl Send for InBandClearPool {}
unsafe impl Sync for InBandClearPool {}

impl InBandClearPool {
    pub fn new_boxed() -> Self {
        let mut v: Vec<UnsafeCell<InBandClearCmd>> = Vec::with_capacity(IN_BAND_CLEAR_POOL_CAP);
        for _ in 0..IN_BAND_CLEAR_POOL_CAP {
            v.push(UnsafeCell::new(InBandClearCmd::default()));
        }
        let raw = Box::into_raw(v.into_boxed_slice())
            as *mut [UnsafeCell<InBandClearCmd>; IN_BAND_CLEAR_POOL_CAP];
        Self {
            slots: unsafe { Box::from_raw(raw) },
            indices: MagazineIndexPool::new_boxed(),
        }
    }

    /// # Safety
    /// No other thread may concurrently access magazine `worker_id`.
    #[inline]
    pub unsafe fn alloc_local(&self, worker_id: usize) -> Option<u32> {
        unsafe { self.indices.alloc_local(worker_id) }
    }

    #[allow(clippy::mut_from_ref)]
    #[inline]
    pub unsafe fn get_mut(&self, idx: u32) -> &mut InBandClearCmd {
        &mut *self.slots[idx as usize].get()
    }

    #[inline]
    pub unsafe fn get(&self, idx: u32) -> &InBandClearCmd {
        &*self.slots[idx as usize].get()
    }

    /// # Safety
    /// No other thread may concurrently access magazine `worker_id`.
    #[inline]
    pub unsafe fn release_ref_local(&self, worker_id: usize, idx: u32) {
        let prev = unsafe {
            (*self.slots[idx as usize].get())
                .refcount
                .fetch_sub(1, Ordering::AcqRel)
        };
        if prev == 1 {
            unsafe {
                self.indices.free_local(worker_id, idx);
                if self.indices.approx_free() < (IN_BAND_CLEAR_POOL_CAP / 2) {
                    self.indices.flush_local(worker_id);
                }
            }
        }
    }

    /// # Safety
    /// No other thread may concurrently access magazine `worker_id`.
    #[inline]
    pub unsafe fn flush_local(&self, worker_id: usize) {
        unsafe { self.indices.flush_local(worker_id) };
    }
}

pub struct GraphicsArena {
    pub st_size: SuperTileSize,
    pub st_sched: SuperTileScheduler<BIN_BLOCK_POOL_CAP>,
    pub tri_pool: TriangleSetupPool<TRI_POOL_CAP>,
    pub clear_pool: InBandClearPool,
    pub hiz: HiZTable,
    pub fast_clear: FastClearTable,
    pub color_packed: MsaaPackedTable,
    pub depth_packed: MsaaPackedTable,
    pub subpass_dirty: SubpassDirtyTracker,
    pub stencil_dirty: StencilDirtyTracker,
    pub track_epoch: AtomicU64,
    pub screen_cache: ScreenTileCacheManager,
    pub geom_batch: ParallelGeomBatch,
    pub transfer_batch: ParallelTransferBatch,
    states: StateRing<GraphicsDrawState, GRAPHICS_STATE_RING_CAP>,
    pub(super) in_flight_tile_waves: CachePadded<AtomicU64>,
    pub(super) tile_drain_waiters: CachePadded<AtomicUsize>,
    pub(super) spin_iters: u32,
    pub(super) tile_drain_lock: Mutex<()>,
    pub(super) tile_drain_cv: Condvar,
}

unsafe impl Send for GraphicsArena {}
unsafe impl Sync for GraphicsArena {}

/// How many triangles ahead `run_one_supertile` prefetches within a `BinBlock`.
const TRI_PREFETCH_DISTANCE: usize = 3;

impl GraphicsArena {
    pub fn try_new() -> Option<Arc<Self>> {
        let st_size = SuperTileSize::from_env();
        let spin_iters = std::env::var("VROOOM_SPIN_ITERS")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(vrooom_sched::DEFAULT_SPIN_ITERS);

        Some(Arc::new(Self {
            st_size,
            st_sched: SuperTileScheduler::try_new_boxed(8)?,
            tri_pool: TriangleSetupPool::new_boxed(),
            clear_pool: InBandClearPool::new_boxed(),
            hiz: HiZTable::new_boxed_with_size(st_size),
            fast_clear: FastClearTable::new_boxed_with_size(st_size),
            color_packed: MsaaPackedTable::new_boxed(),
            depth_packed: MsaaPackedTable::new_boxed(),
            subpass_dirty: SubpassDirtyTracker::new_boxed_with_size(st_size),
            stencil_dirty: StencilDirtyTracker::new_boxed_with_size(st_size),
            track_epoch: AtomicU64::new(1),
            screen_cache: ScreenTileCacheManager::from_env_with_size(st_size),
            geom_batch: ParallelGeomBatch::new(),
            transfer_batch: ParallelTransferBatch::new(),
            states: StateRing::new(),
            in_flight_tile_waves: CachePadded(AtomicU64::new(0)),
            tile_drain_waiters: CachePadded(AtomicUsize::new(0)),
            spin_iters,
            tile_drain_lock: Mutex::new(()),
            tile_drain_cv: Condvar::new(),
        }))
    }

    /// Bump invalidation epoch from any thread (e.g. `vkDestroyImage`/`vkFreeMemory`).
    #[inline]
    pub fn bump_track_epoch(&self) {
        self.track_epoch.fetch_add(1, Ordering::Release);
    }

    #[inline]
    pub fn current_track_epoch(&self) -> u64 {
        self.track_epoch.load(Ordering::Acquire)
    }

    /// Invalidate tracked Hi-Z / MSAA packed tables matching `ptr` (CP thread only, while idle).
    #[inline]
    pub fn invalidate_tracked_ptr(&self, ptr: *const u8) {
        self.color_packed.invalidate_ptr(ptr);
        self.depth_packed.invalidate_ptr(ptr);
        self.hiz.invalidate_ptr(ptr);
        self.subpass_dirty.invalidate_ptr(ptr);
        self.stencil_dirty.invalidate_ptr(ptr);
    }

    /// Worker entry point for `PipelineStage::Transfer` parallel resolve bands.
    pub fn execute_transfer_job(&self, _expected_gen: u32) {
        let tb = &self.transfer_batch;
        tb.active_helpers.fetch_add(1, Ordering::SeqCst);
        if tb.active_gen.load(Ordering::SeqCst) != 0 {
            self.run_transfer_bands_inner();
        }
        tb.active_helpers.fetch_sub(1, Ordering::Release);
    }

    /// Steal and execute horizontal 8px-aligned bands of the active `TransferTask` until empty.
    pub fn run_transfer_bands_inner(&self) {
        let tb = &self.transfer_batch;
        let task = unsafe { *tb.task.get() };
        let band_rows = unsafe { *tb.band_rows.get() }.max(8);
        let num_bands = unsafe { *tb.num_bands.get() };
        let prof_on = crate::stats::profile_enabled();
        let t_prof = if prof_on {
            Some(std::time::Instant::now())
        } else {
            None
        };
        loop {
            let b = tb.next_band.fetch_add(1, Ordering::AcqRel);
            if b >= num_bands {
                break;
            }
            match task {
                TransferTask::None => {}
                TransferTask::ResolveColor {
                    src,
                    dst,
                    area,
                    use_fc,
                    use_pt,
                } => {
                    let y0 = area.min_y + (b as i32) * band_rows;
                    let y1 = (y0 + band_rows).min(area.max_y);
                    if y0 < y1 {
                        let sub = PixelRect {
                            min_x: area.min_x,
                            min_y: y0,
                            max_x: area.max_x,
                            max_y: y1,
                        };
                        let fc = if use_fc {
                            Some(&self.fast_clear.color)
                        } else {
                            None
                        };
                        let pt = if use_pt {
                            Some(&self.color_packed)
                        } else {
                            None
                        };
                        unsafe {
                            resolve_color_attachment_msaa4(&src, &dst, sub, fc, pt);
                        }
                    }
                }
                TransferTask::ResolveImageRegion {
                    src_ptr,
                    src_stride,
                    src_sample_stride,
                    src_samples,
                    src_format,
                    src_bpp,
                    src_x0,
                    src_y0,
                    dst_ptr,
                    dst_stride,
                    dst_format,
                    dst_bpp,
                    dst_x0,
                    dst_y0,
                    width,
                    height,
                } => {
                    let row0 = (b as usize) * (band_rows as usize);
                    let row1 = (row0 + (band_rows as usize)).min(height);
                    if row0 < row1 {
                        unsafe {
                            resolve_image_region_msaa4(
                                src_ptr,
                                src_stride,
                                src_sample_stride,
                                src_samples,
                                src_format,
                                src_bpp,
                                src_x0,
                                src_y0 + row0,
                                dst_ptr,
                                dst_stride,
                                dst_format,
                                dst_bpp,
                                dst_x0,
                                dst_y0 + row0,
                                width,
                                row1 - row0,
                            );
                        }
                    }
                }
                TransferTask::ResolveDepthStencil {
                    src,
                    dst,
                    area,
                    depth_mode,
                    stencil_mode,
                    use_fc,
                } => {
                    let y0 = area.min_y + (b as i32) * band_rows;
                    let y1 = (y0 + band_rows).min(area.max_y);
                    if y0 < y1 {
                        let sub = PixelRect {
                            min_x: area.min_x,
                            min_y: y0,
                            max_x: area.max_x,
                            max_y: y1,
                        };
                        let fc = if use_fc {
                            Some(&self.fast_clear.depth)
                        } else {
                            None
                        };
                        unsafe {
                            resolve_depth_stencil_attachment_msaa4(
                                &src,
                                &dst,
                                sub,
                                depth_mode,
                                stencil_mode,
                                fc,
                            );
                        }
                    }
                }
                TransferTask::ClearColor { att, area, rgba } => {
                    let y0 = area.min_y + (b as i32) * band_rows;
                    let y1 = (y0 + band_rows).min(area.max_y);
                    if y0 < y1 {
                        let sub = PixelRect {
                            min_x: area.min_x,
                            min_y: y0,
                            max_x: area.max_x,
                            max_y: y1,
                        };
                        clear_color_attachment_fast(&att, sub, rgba);
                    }
                }
                TransferTask::ClearColorDirtyTiles { att, area, rgba } => {
                    let y0 = area.min_y + (b as i32) * band_rows;
                    let y1 = (y0 + band_rows).min(area.max_y);
                    if y0 < y1 {
                        let sub = PixelRect {
                            min_x: area.min_x,
                            min_y: y0,
                            max_x: area.max_x,
                            max_y: y1,
                        };
                        unsafe {
                            self.subpass_dirty
                                .clear_dirty_tiles_in_band(&att, sub, rgba);
                        }
                    }
                }
                TransferTask::ClearStencilDirtyTiles { att, area, stencil } => {
                    let y0 = area.min_y + (b as i32) * band_rows;
                    let y1 = (y0 + band_rows).min(area.max_y);
                    if y0 < y1 {
                        let sub = PixelRect {
                            min_x: area.min_x,
                            min_y: y0,
                            max_x: area.max_x,
                            max_y: y1,
                        };
                        unsafe {
                            self.stencil_dirty
                                .clear_dirty_tiles_in_band(&att, sub, stencil);
                        }
                    }
                }
                TransferTask::ResolveFastClear { is_depth, area } => {
                    let y0 = area.min_y + (b as i32) * band_rows;
                    let y1 = (y0 + band_rows).min(area.max_y);
                    if y0 < y1 {
                        let sub = PixelRect {
                            min_x: area.min_x,
                            min_y: y0,
                            max_x: area.max_x,
                            max_y: y1,
                        };
                        unsafe {
                            if is_depth {
                                self.fast_clear.depth.resolve_band(sub);
                            } else {
                                self.fast_clear.color.resolve_band(sub);
                            }
                        }
                    }
                }
                TransferTask::ClearDepthStencil {
                    att,
                    area,
                    clear_depth,
                    depth,
                    clear_stencil,
                    stencil,
                } => {
                    let y0 = area.min_y + (b as i32) * band_rows;
                    let y1 = (y0 + band_rows).min(area.max_y);
                    if y0 < y1 {
                        let sub = PixelRect {
                            min_x: area.min_x,
                            min_y: y0,
                            max_x: area.max_x,
                            max_y: y1,
                        };
                        clear_depth_stencil_attachment(
                            &att,
                            sub,
                            clear_depth,
                            depth,
                            clear_stencil,
                            stencil,
                        );
                    }
                }
                TransferTask::FlushScreenTileCaches { opts } => {
                    let total = unsafe { *tb.flush_count.get() } as usize;
                    let chunk = unsafe { *tb.flush_chunk_size.get() }.max(1) as usize;
                    let i0 = (b as usize) * chunk;
                    let i1 = (i0 + chunk).min(total);
                    for i in i0..i1 {
                        let st_idx = unsafe { *tb.flush_st_indices[i].get() } as usize;
                        unsafe {
                            self.screen_cache.flush_slot(st_idx, opts);
                        }
                    }
                }
            }
            tb.remaining_bands.fetch_sub(1, Ordering::Release);
        }
        if let Some(t0) = t_prof {
            let dt = t0.elapsed().as_nanos() as u64;
            match task {
                TransferTask::ClearColor { .. } | TransferTask::ClearColorDirtyTiles { .. } => {
                    crate::stats::PROF
                        .xfer_clear_color_ns
                        .fetch_add(dt, Ordering::Relaxed);
                }
                TransferTask::ClearDepthStencil { .. }
                | TransferTask::ClearStencilDirtyTiles { .. }
                | TransferTask::ResolveFastClear { .. } => {
                    crate::stats::PROF
                        .xfer_clear_ds_ns
                        .fetch_add(dt, Ordering::Relaxed);
                }
                TransferTask::ResolveColor { .. }
                | TransferTask::ResolveImageRegion { .. }
                | TransferTask::ResolveDepthStencil { .. } => {
                    crate::stats::PROF
                        .xfer_resolve_ns
                        .fetch_add(dt, Ordering::Relaxed);
                }
                TransferTask::FlushScreenTileCaches { .. } => {
                    crate::stats::PROF
                        .xfer_flush_cache_ns
                        .fetch_add(dt, Ordering::Relaxed);
                }
                TransferTask::None => {}
            }
        }
    }

    #[allow(clippy::mut_from_ref)]
    pub unsafe fn state_mut(&self, slot: usize) -> &mut GraphicsDrawState {
        self.states.prepare(slot)
    }

    /// Release retained descriptor references across `0..count` at a quiescent CP point.
    ///
    /// # Safety
    /// Caller must be the CP thread with zero in-flight tile workers reading `0..count`.
    #[inline]
    pub unsafe fn clear_desc_refs_prefix(&self, count: usize) {
        self.states.clear_prefix(count, |st| st.clear_desc_refs());
    }

    #[inline]
    pub unsafe fn state_ref(&self, slot: usize) -> &GraphicsDrawState {
        self.states.read(slot)
    }

    /// Increment in-flight work counter before publishing `count` super-tile `BinBlock`s.
    #[inline]
    pub fn add_in_flight_work(&self, count: u64) {
        self.in_flight_tile_waves.fetch_add(count, Ordering::AcqRel);
    }

    /// Cheap relaxed load of currently in-flight super-tile `BinBlock` count.
    #[inline]
    pub fn in_flight_work_relaxed(&self) -> u64 {
        self.in_flight_tile_waves.load(Ordering::Relaxed)
    }

    /// Flush per-worker 64-entry local alloc/free magazines back to central pools ONLY when
    /// a pool drops below 50% free so steady-state workers keep L1-hot zero-atomic magazines.
    #[inline]
    pub fn flush_worker_caches(&self, worker_id: usize) {
        // SAFETY: `worker_id` is exclusively owned by the calling worker / CP thread.
        unsafe {
            if self.st_sched.blocks.free_count() < (BIN_BLOCK_POOL_CAP / 2) {
                self.st_sched.blocks.flush_local(worker_id);
            }
            if self.tri_pool.free_count() < (TRI_POOL_CAP / 2) {
                self.tri_pool.flush_local(worker_id);
            }
            self.clear_pool.flush_local(worker_id);
        }
    }

    /// True when fragment bin-block or triangle pools are >= 75% occupied (backpressure trigger).
    #[inline]
    pub fn wave_pool_under_pressure(&self) -> bool {
        self.st_sched.blocks.free_count() < (BIN_BLOCK_POOL_CAP / 4)
            || self.tri_pool.free_count() < (TRI_POOL_CAP / 4)
    }

    #[inline]
    pub fn has_ready_tiles(&self) -> bool {
        !self.st_sched.is_empty()
    }

    #[inline]
    pub fn has_ready_tiles_relaxed(&self) -> bool {
        !self.st_sched.is_empty_relaxed()
    }

    /// Wait until all in-flight fragment super-tiles have completed FS + ROP.
    pub fn wait_tiles_idle(&self) {
        if self.in_flight_tile_waves.load(Ordering::Acquire) == 0 {
            return;
        }
        for _ in 0..self.spin_iters {
            core::hint::spin_loop();
            if self.in_flight_tile_waves.load(Ordering::Acquire) == 0 {
                return;
            }
        }
        let mut g = self.tile_drain_lock.lock().unpoisoned();
        self.tile_drain_waiters.fetch_add(1, Ordering::SeqCst);
        while self.in_flight_tile_waves.load(Ordering::SeqCst) > 0 {
            g = self.tile_drain_cv.wait(g).unpoisoned();
        }
        self.tile_drain_waiters.fetch_sub(1, Ordering::Relaxed);
    }

    /// Claim one ready 64×64 super-tile and execute its FIFO quantum.
    #[inline]
    pub fn run_one_tile(&self, worker_hint: usize) -> bool {
        self.run_one_supertile(worker_hint)
    }

    /// Claim one ready 64×64 super-tile and execute up to `block_quantum` FIFO `BinBlock`s
    /// (up to 512 triangles) completely lock-free in L1 cache across all 64 inner 8×8 sub-tiles.
    pub fn run_one_supertile(&self, worker_id: usize) -> bool {
        let Some(st_idx) = self.st_sched.claim_supertile(worker_id) else {
            return false;
        };
        let prof_t0 = if crate::stats::profile_enabled() {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let trace_st_t0 = if crate::perfetto::level_enabled(crate::perfetto::TraceLevel::Tile) {
            crate::perfetto::now_ns()
        } else {
            0
        };
        let (stx, sty) = morton_st_xy(st_idx);
        let st_px = self.st_size.px();
        let tps = self.st_size.tiles_per_side() as i32;
        let st_px_x = (stx as i32) * st_px;
        let st_px_y = (sty as i32) * st_px;
        let st_tx0 = (stx as i32) * tps;
        let st_ty0 = (sty as i32) * tps;
        let st_tx1 = st_tx0 + tps;
        let st_ty1 = st_ty0 + tps;
        let stats_on = crate::stats::enabled();
        let kill = crate::stats::kill_stage();

        // Persistent per-worker initialized MRT (8 RTs + dual-source src1) & depth scratch
        // (zero 9.2 KiB per-super-tile memset, always valid f32 memory with zero MaybeUninit UB).
        let (out_color_ptr, out_depth_ptr) = WORKER_WAVE_SCRATCH.with(|cell| unsafe {
            let slot = &mut *cell.get();
            let ws = slot.get_or_insert_with(|| {
                Box::new(WorkerWaveScratch {
                    out_color: AlignedF32([0.0f32; (MAX_COLOR_ATTACHMENTS + 1) * 4 * 64]),
                    out_depth: AlignedF32([0.0f32; 64]),
                })
            });
            (ws.out_color.0.as_mut_ptr(), ws.out_depth.0.as_mut_ptr())
        });

        let mut stat_tiles = 0u64;
        let mut stat_waves_enq = 0u64;
        let mut stat_hiz_rej = 0u64;
        let mut stat_ez_rej = 0u64;
        let mut stat_fs_ran = 0u64;
        let mut stat_ds_surv = 0u64;

        let st_size = self.st_size;

        struct SuperTileGuard<'a> {
            arena: &'a GraphicsArena,
            st_idx: usize,
            popped_blocks: u32,
            released: bool,
        }
        impl Drop for SuperTileGuard<'_> {
            fn drop(&mut self) {
                if !self.released {
                    self.arena.st_sched.release_supertile(self.st_idx);
                    self.released = true;
                }
                if self.popped_blocks > 0 {
                    let n = self.popped_blocks as u64;
                    if self
                        .arena
                        .in_flight_tile_waves
                        .fetch_sub(n, Ordering::SeqCst)
                        == n
                        && self.arena.tile_drain_waiters.load(Ordering::SeqCst) > 0
                    {
                        let _g = self.arena.tile_drain_lock.lock().unpoisoned();
                        self.arena.tile_drain_cv.notify_all();
                    }
                }
            }
        }
        struct CacheCleanupGuard<'a> {
            arena: &'a GraphicsArena,
            cache: &'a mut SuperTileCache,
            screen_st_idx: Option<usize>,
        }
        impl Drop for CacheCleanupGuard<'_> {
            fn drop(&mut self) {
                if let Some(st_idx) = self.screen_st_idx {
                    if self.cache.has_any_active() && !self.cache.resident_marked {
                        self.cache.resident_marked = true;
                        self.arena.screen_cache.mark_resident(st_idx);
                    }
                } else {
                    self.cache.flush_all();
                }
            }
        }
        struct ActiveBlockGuard<'a> {
            arena: &'a GraphicsArena,
            worker_id: usize,
            blk_idx: u32,
            entries: &'a [vrooom_sched::BinTriRef],
            next_unreleased: usize,
        }
        impl Drop for ActiveBlockGuard<'_> {
            fn drop(&mut self) {
                for entry in &self.entries[self.next_unreleased..] {
                    if entry.tri_idx == IN_BAND_CLEAR_TRI_IDX {
                        // SAFETY: `worker_id` is exclusive to this tile worker / CP thread.
                        unsafe {
                            self.arena
                                .clear_pool
                                .release_ref_local(self.worker_id, entry.state_slot);
                        }
                    } else {
                        // SAFETY: `worker_id` is exclusive to this tile worker / CP thread.
                        unsafe {
                            self.arena
                                .tri_pool
                                .release_ref_local(self.worker_id, entry.tri_idx);
                        }
                    }
                }
                // SAFETY: `worker_id` is exclusive to this tile worker / CP thread.
                unsafe {
                    self.arena
                        .st_sched
                        .blocks
                        .free_local(self.worker_id, self.blk_idx);
                }
            }
        }

        let mut st_guard = SuperTileGuard {
            arena: self,
            st_idx,
            popped_blocks: 0,
            released: false,
        };

        let mut run_blocks = |cache: &mut SuperTileCache, popped_blocks: &mut u32| {
            while *popped_blocks < self.st_sched.block_quantum {
                let Some(blk_idx) = self.st_sched.pop_block(st_idx) else {
                    break;
                };
                *popped_blocks += 1;
                let entries = unsafe {
                    let blk = self.st_sched.blocks.get(blk_idx);
                    let len = (blk.len as usize).min(blk.entries.len());
                    &blk.entries[..len]
                };
                let mut blk_guard = ActiveBlockGuard {
                    arena: self,
                    worker_id,
                    blk_idx,
                    entries,
                    next_unreleased: 0,
                };
                #[cfg(all(test, panic = "unwind"))]
                if TEST_PANIC_IN_SUPERTILE.with(|c| c.replace(false)) {
                    panic!("simulated supertile worker unwind");
                }
                for i in 0..entries.len() {
                    let entry = blk_guard.entries[i];
                    // Triangles are written by whichever worker ran their geometry shard, so
                    // their slots are usually cold here.
                    if let Some(next) = blk_guard.entries.get(i + TRI_PREFETCH_DISTANCE) {
                        if next.tri_idx != IN_BAND_CLEAR_TRI_IDX {
                            self.tri_pool.prefetch(next.tri_idx);
                        }
                    }
                    if entry.tri_idx == IN_BAND_CLEAR_TRI_IDX {
                        self.exec_in_band_clear_in_supertile(
                            cache,
                            worker_id,
                            st_idx,
                            stx,
                            sty,
                            st_px_x,
                            st_px_y,
                            st_tx0,
                            st_ty0,
                            entry.state_slot,
                        );
                        blk_guard.next_unreleased = i + 1;
                        // SAFETY: `worker_id` is exclusive to this tile worker / CP thread.
                        unsafe {
                            self.clear_pool
                                .release_ref_local(worker_id, entry.state_slot);
                        }
                        continue;
                    }
                    let state = unsafe { self.state_ref(entry.state_slot as usize) };
                    let tri = unsafe { self.tri_pool.get(entry.tri_idx) };

                    if let Some(ref pipe) = state.pipeline {
                        match (state.rasterization_samples > 1, st_size) {
                            (true, SuperTileSize::S32) => self.render_tri_in_supertile::<true, 32>(
                                cache,
                                worker_id,
                                st_idx,
                                stx,
                                sty,
                                st_px_x,
                                st_px_y,
                                st_tx0,
                                st_ty0,
                                st_tx1,
                                st_ty1,
                                state,
                                pipe,
                                tri,
                                out_color_ptr,
                                out_depth_ptr,
                                stats_on,
                                kill,
                                &mut stat_tiles,
                                &mut stat_waves_enq,
                                &mut stat_hiz_rej,
                                &mut stat_ez_rej,
                                &mut stat_fs_ran,
                                &mut stat_ds_surv,
                            ),
                            (true, SuperTileSize::S64) => self.render_tri_in_supertile::<true, 64>(
                                cache,
                                worker_id,
                                st_idx,
                                stx,
                                sty,
                                st_px_x,
                                st_px_y,
                                st_tx0,
                                st_ty0,
                                st_tx1,
                                st_ty1,
                                state,
                                pipe,
                                tri,
                                out_color_ptr,
                                out_depth_ptr,
                                stats_on,
                                kill,
                                &mut stat_tiles,
                                &mut stat_waves_enq,
                                &mut stat_hiz_rej,
                                &mut stat_ez_rej,
                                &mut stat_fs_ran,
                                &mut stat_ds_surv,
                            ),
                            (false, SuperTileSize::S32) => self
                                .render_tri_in_supertile::<false, 32>(
                                    cache,
                                    worker_id,
                                    st_idx,
                                    stx,
                                    sty,
                                    st_px_x,
                                    st_px_y,
                                    st_tx0,
                                    st_ty0,
                                    st_tx1,
                                    st_ty1,
                                    state,
                                    pipe,
                                    tri,
                                    out_color_ptr,
                                    out_depth_ptr,
                                    stats_on,
                                    kill,
                                    &mut stat_tiles,
                                    &mut stat_waves_enq,
                                    &mut stat_hiz_rej,
                                    &mut stat_ez_rej,
                                    &mut stat_fs_ran,
                                    &mut stat_ds_surv,
                                ),
                            (false, SuperTileSize::S64) => self
                                .render_tri_in_supertile::<false, 64>(
                                    cache,
                                    worker_id,
                                    st_idx,
                                    stx,
                                    sty,
                                    st_px_x,
                                    st_px_y,
                                    st_tx0,
                                    st_ty0,
                                    st_tx1,
                                    st_ty1,
                                    state,
                                    pipe,
                                    tri,
                                    out_color_ptr,
                                    out_depth_ptr,
                                    stats_on,
                                    kill,
                                    &mut stat_tiles,
                                    &mut stat_waves_enq,
                                    &mut stat_hiz_rej,
                                    &mut stat_ez_rej,
                                    &mut stat_fs_ran,
                                    &mut stat_ds_surv,
                                ),
                        }
                    }

                    blk_guard.next_unreleased = i + 1;
                    // SAFETY: `worker_id` is exclusive to this tile worker / CP thread.
                    unsafe { self.tri_pool.release_ref_local(worker_id, entry.tri_idx) };
                }
                drop(blk_guard);
            }
        };

        if self.screen_cache.is_enabled() {
            // We hold exclusive `TILE_OWNED` ownership of `st_idx`, so `slots[st_idx]` is race-free.
            let slot_cell = unsafe { &mut *self.screen_cache.slots[st_idx].get() };
            let use_screen = slot_cell.as_ref().is_some_and(|c| c.has_any_active())
                || self.screen_cache.quarters.has_free();
            if use_screen {
                let cache = slot_cell.get_or_insert_with(|| self.screen_cache.new_cache());
                {
                    let cache_guard = CacheCleanupGuard {
                        arena: self,
                        cache,
                        screen_st_idx: Some(st_idx),
                    };
                    run_blocks(cache_guard.cache, &mut st_guard.popped_blocks);
                }
                self.st_sched.release_supertile(st_idx);
                st_guard.released = true;
            } else {
                // Quarter pool exhausted and `st_idx` not yet resident: fall back cleanly to
                // per-worker L1 cache (flush before releasing `TILE_OWNED`).
                self.screen_cache.mark_overflow();
                WORKER_SUPERTILE_CACHE.with(|cell| {
                    let cache_slot = unsafe { &mut *cell.get() };
                    let cache = cache_slot
                        .get_or_insert_with(|| SuperTileCache::new_boxed_with_size(st_size));
                    cache.st_size = st_size;
                    {
                        let cache_guard = CacheCleanupGuard {
                            arena: self,
                            cache,
                            screen_st_idx: None,
                        };
                        run_blocks(cache_guard.cache, &mut st_guard.popped_blocks);
                    }
                    self.st_sched.release_supertile(st_idx);
                    st_guard.released = true;
                });
            }
        } else {
            WORKER_SUPERTILE_CACHE.with(|cell| {
                let cache_slot = unsafe { &mut *cell.get() };
                let cache =
                    cache_slot.get_or_insert_with(|| SuperTileCache::new_boxed_with_size(st_size));
                cache.st_size = st_size;
                {
                    let cache_guard = CacheCleanupGuard {
                        arena: self,
                        cache,
                        screen_st_idx: None,
                    };
                    run_blocks(cache_guard.cache, &mut st_guard.popped_blocks);
                }
                // Flush all dirty 8×8 quad-linear tiles strictly BEFORE releasing `TILE_OWNED`!
                self.st_sched.release_supertile(st_idx);
                st_guard.released = true;
            });
        }
        let ran_blocks = st_guard.popped_blocks;

        if let Some(t0) = prof_t0 {
            crate::stats::prof_record_gfx_claim(t0.elapsed().as_nanos() as u64);
        }
        if trace_st_t0 != 0 {
            crate::perfetto::record_span(
                crate::perfetto::TraceLevel::Tile,
                crate::perfetto::Category::Worker,
                crate::perfetto::EventName::SuperTile,
                trace_st_t0,
                crate::perfetto::now_ns(),
                ((stx as u64) << 32) | (sty as u64),
                ((ran_blocks as u64) << 32) | stat_waves_enq,
            );
        }
        if stats_on {
            if stat_tiles > 0 {
                crate::stats::STATS
                    .tiles_claimed
                    .fetch_add(stat_tiles, Ordering::Relaxed);
            }
            if stat_waves_enq > 0 {
                crate::stats::STATS
                    .waves_enq
                    .fetch_add(stat_waves_enq, Ordering::Relaxed);
            }
            if stat_hiz_rej > 0 {
                crate::stats::STATS
                    .waves_hiz_rej
                    .fetch_add(stat_hiz_rej, Ordering::Relaxed);
            }
            if stat_ez_rej > 0 {
                crate::stats::STATS
                    .waves_ez_rej
                    .fetch_add(stat_ez_rej, Ordering::Relaxed);
            }
            if stat_fs_ran > 0 {
                crate::stats::STATS
                    .waves_fs_ran
                    .fetch_add(stat_fs_ran, Ordering::Relaxed);
            }
            if stat_ds_surv > 0 {
                crate::stats::STATS
                    .waves_ds_surv
                    .fetch_add(stat_ds_surv, Ordering::Relaxed);
            }
        }

        drop(st_guard);
        true
    }

    /// Execute an in-band `vkCmdClearAttachments` inside a single owned super-tile in strict
    /// FIFO submission order, updating `SuperTileCache` + `HiZ` in-place with zero global
    /// barrier drain and zero DRAM round-trips.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn exec_in_band_clear_in_supertile(
        &self,
        cache: &mut SuperTileCache,
        worker_id: usize,
        st_idx: usize,
        stx: u32,
        sty: u32,
        st_px_x: i32,
        st_px_y: i32,
        st_tx0: i32,
        st_ty0: i32,
        clear_slot: u32,
    ) {
        let cmd = unsafe { self.clear_pool.get(clear_slot) };
        let st_px = self.st_size.px();
        let tps = self.st_size.tiles_per_side() as i32;
        let st_rect = cmd.rect.intersect(PixelRect {
            min_x: st_px_x,
            min_y: st_px_y,
            max_x: st_px_x + st_px,
            max_y: st_px_y + st_px,
        });
        if st_rect.is_empty() || cmd.att.ptr.is_null() {
            return;
        }
        let att = cmd.att;
        let sub_x0 = ((st_rect.min_x - st_px_x) >> 3).clamp(0, tps);
        let sub_y0 = ((st_rect.min_y - st_px_y) >> 3).clamp(0, tps);
        let sub_x1 = ((st_rect.max_x - st_px_x + 7) >> 3).clamp(0, tps);
        let sub_y1 = ((st_rect.max_y - st_px_y + 7) >> 3).clamp(0, tps);

        if (cmd.aspect_mask & sys::VK_IMAGE_ASPECT_COLOR_BIT) != 0 {
            let mut slot_idx = cmd.color_slot as usize;
            if let Some(existing) = cache.color_slots.iter().position(|s| {
                !s.base_ptr.is_null()
                    && s.st_x == st_px_x
                    && s.st_y == st_px_y
                    && s.att.ptr == att.ptr
                    && s.att.format == att.format
                    && s.att.samples == att.samples
            }) {
                slot_idx = existing;
            }
            let bound = if slot_idx < MAX_CACHED_COLOR_SLOTS {
                if let Some((q_units, tile_bpp)) = cached_color_tile_layout(att.format, att.samples)
                {
                    let fc_opt = if cmd.color_slot == 0
                        && (is_cached_color_32_format(att.format)
                            || att.format == sys::VK_FORMAT_R8_UNORM)
                    {
                        Some(&self.fast_clear.color)
                    } else {
                        None
                    };
                    // Reuse an already-bound slot's quarter assignment if matching; otherwise
                    // ensure `q_start + q_units <= 4` before using LocalTilePools::color_pool
                    // (routing wide MRT formats like RGBA32F/RGBA16F to the shared pool so we
                    // never write past `color_pool` into `depth_pool`).
                    let cur_slot = &cache.color_slots[slot_idx];
                    let (use_shared, q_start) = if !cur_slot.base_ptr.is_null()
                        && cur_slot.st_x == st_px_x
                        && cur_slot.st_y == st_px_y
                        && cur_slot.q_units == q_units
                        && cur_slot.tile_bpp == tile_bpp
                        && cur_slot.att.ptr == att.ptr
                        && cur_slot.att.format == att.format
                        && cur_slot.att.samples == att.samples
                    {
                        (cur_slot.shared_chunk_plus1 != 0, cur_slot.q_start)
                    } else if slot_idx < 4 && (slot_idx as u8).saturating_add(q_units) <= 4 {
                        (false, slot_idx as u8)
                    } else {
                        (true, 0)
                    };
                    unsafe {
                        cache.bind_color_slot(
                            slot_idx,
                            q_start,
                            q_units,
                            tile_bpp,
                            use_shared,
                            worker_id,
                            st_idx,
                            stx,
                            sty,
                            st_px_x,
                            st_px_y,
                            att,
                            fc_opt,
                            true,
                            core::ptr::null(),
                        )
                    }
                } else {
                    false
                }
            } else {
                false
            };

            if !bound {
                cache.flush_color_matching_ptr(att.ptr);
                if cmd.color_slot == 0 || slot_idx == 0 {
                    unsafe {
                        self.fast_clear
                            .color
                            .resolve_supertile(st_idx, st_px_x, st_px_y, &att);
                    }
                }
                clear_color_attachment_fast(&att, st_rect, cmd.clear_color);
                return;
            }

            let tile_bpp = cache.color_slots[slot_idx].tile_bpp as usize;
            let mut px_tmpl = [0u8; 16];
            write_color_pixel_fast(px_tmpl.as_mut_ptr(), att.format, cmd.clear_color);
            for sy in sub_y0..sub_y1 {
                let tile_px_y = st_px_y + sy * 8;
                let y_full = st_rect.min_y <= tile_px_y && st_rect.max_y >= tile_px_y + 8;
                for sx in sub_x0..sub_x1 {
                    let tile_px_x = st_px_x + sx * 8;
                    let full_tile =
                        y_full && st_rect.min_x <= tile_px_x && st_rect.max_x >= tile_px_x + 8;
                    let sub_idx = (sy * tps + sx) as usize;
                    let interior = is_tile_interior(tile_px_x, tile_px_y, att.width, att.height);
                    unsafe {
                        let tile_ptr = cache.get_color_tile_ptr_mut(
                            slot_idx, sub_idx, tile_px_x, tile_px_y, interior, full_tile,
                        );
                        if full_tile {
                            match tile_bpp {
                                1 => core::ptr::write_bytes(tile_ptr, px_tmpl[0], 64),
                                2 => {
                                    let w = u16::from_ne_bytes([px_tmpl[0], px_tmpl[1]]);
                                    core::slice::from_raw_parts_mut(tile_ptr as *mut u16, 64)
                                        .fill(w);
                                }
                                4 => {
                                    let w = u32::from_ne_bytes([
                                        px_tmpl[0], px_tmpl[1], px_tmpl[2], px_tmpl[3],
                                    ]);
                                    (*(tile_ptr as *mut TileU32)).fill(w);
                                }
                                8 => {
                                    let w = u64::from_ne_bytes(px_tmpl[0..8].try_into().unwrap());
                                    core::slice::from_raw_parts_mut(tile_ptr as *mut u64, 64)
                                        .fill(w);
                                }
                                16 => {
                                    let w = u128::from_ne_bytes(px_tmpl);
                                    core::slice::from_raw_parts_mut(tile_ptr as *mut u128, 64)
                                        .fill(w);
                                }
                                _ => {}
                            }
                        } else {
                            for lane in 0..64usize {
                                let (qx, qy) = Z_ORDER_QUAD_OFFSETS[lane >> 2];
                                let px = tile_px_x + (qx as i32) + ((lane & 1) as i32);
                                let py = tile_px_y + (qy as i32) + (((lane >> 1) & 1) as i32);
                                if px >= st_rect.min_x
                                    && px < st_rect.max_x
                                    && py >= st_rect.min_y
                                    && py < st_rect.max_y
                                {
                                    core::ptr::copy_nonoverlapping(
                                        px_tmpl.as_ptr(),
                                        tile_ptr.add(lane * tile_bpp),
                                        tile_bpp,
                                    );
                                }
                            }
                        }
                        cache.mark_color_slot_dirty(slot_idx, sub_idx);
                    }
                }
            }
            return;
        }

        let do_d =
            (cmd.aspect_mask & sys::VK_IMAGE_ASPECT_DEPTH_BIT) != 0 && format_has_depth(att.format);
        let do_s = (cmd.aspect_mask & sys::VK_IMAGE_ASPECT_STENCIL_BIT) != 0
            && format_has_stencil(att.format);
        if !do_d && !do_s {
            return;
        }
        let d_clamped = cmd.clear_depth.clamp(0.0, 1.0);
        let s8 = cmd.clear_stencil;

        let bound =
            if let Some((dq_units, dbpp)) = cached_depth_tile_layout(att.format, att.samples) {
                let fc_opt = if is_cached_depth_32_format(att.format)
                    || att.format == sys::VK_FORMAT_D32_SFLOAT_S8_UINT
                    || att.format == sys::VK_FORMAT_S8_UINT
                {
                    Some(&self.fast_clear.depth)
                } else {
                    None
                };
                unsafe {
                    cache.bind_depth(
                        dq_units,
                        dbpp,
                        worker_id,
                        st_idx,
                        stx,
                        sty,
                        st_px_x,
                        st_px_y,
                        att,
                        fc_opt,
                        false,
                        core::ptr::null(),
                    )
                }
            } else {
                false
            };

        if !bound {
            cache.unbind_depth_if_loaded();
            unsafe {
                self.fast_clear
                    .depth
                    .resolve_supertile(st_idx, st_px_x, st_px_y, &att);
            }
            clear_depth_stencil_attachment(&att, st_rect, do_d, d_clamped, do_s, s8 as u32);
            if do_s {
                for sy in sub_y0..sub_y1 {
                    for sx in sub_x0..sub_x1 {
                        let sub_idx = (sy * tps + sx) as usize;
                        unsafe {
                            self.stencil_dirty.mark_dirty(st_idx, sub_idx);
                        }
                    }
                }
            }
            if do_d {
                let full_st = st_rect.min_x <= st_px_x
                    && st_rect.min_y <= st_px_y
                    && st_rect.max_x >= st_px_x + st_px
                    && st_rect.max_y >= st_px_y + st_px;
                for sy in sub_y0..sub_y1 {
                    let tile_px_y = st_px_y + sy * 8;
                    let y_full = st_rect.min_y <= tile_px_y && st_rect.max_y >= tile_px_y + 8;
                    for sx in sub_x0..sub_x1 {
                        let tile_px_x = st_px_x + sx * 8;
                        let full_tile =
                            y_full && st_rect.min_x <= tile_px_x && st_rect.max_x >= tile_px_x + 8;
                        let tile_idx = morton_tile_idx((st_tx0 + sx) as u32, (st_ty0 + sy) as u32);
                        unsafe {
                            self.hiz
                                .update_tile(tile_idx, d_clamped, d_clamped, full_tile);
                        }
                    }
                }
                unsafe {
                    self.hiz
                        .update_supertile(st_idx, d_clamped, d_clamped, full_st);
                }
            }
            return;
        }

        let full_aspects =
            (!format_has_depth(att.format) || do_d) && (!format_has_stencil(att.format) || do_s);
        let full_st = st_rect.min_x <= st_px_x
            && st_rect.min_y <= st_px_y
            && st_rect.max_x >= st_px_x + st_px
            && st_rect.max_y >= st_px_y + st_px;
        let d32_bits = d_clamped.to_bits();
        let d24_bits = quantize_d24(d_clamped);
        let d16_bits = quantize_d16(d_clamped);

        for sy in sub_y0..sub_y1 {
            let tile_px_y = st_px_y + sy * 8;
            let y_full = st_rect.min_y <= tile_px_y && st_rect.max_y >= tile_px_y + 8;
            for sx in sub_x0..sub_x1 {
                let tile_px_x = st_px_x + sx * 8;
                let full_tile =
                    y_full && st_rect.min_x <= tile_px_x && st_rect.max_x >= tile_px_x + 8;
                let sub_idx = (sy * tps + sx) as usize;
                let interior = is_tile_interior(tile_px_x, tile_px_y, att.width, att.height);
                unsafe {
                    let tile_ptr = cache.get_depth_tile_ptr_mut(
                        sub_idx,
                        tile_px_x,
                        tile_px_y,
                        interior,
                        full_tile && full_aspects,
                    );
                    if full_tile {
                        match att.format {
                            sys::VK_FORMAT_D32_SFLOAT => {
                                (*(tile_ptr as *mut TileU32)).fill(d32_bits);
                            }
                            sys::VK_FORMAT_X8_D24_UNORM_PACK32 => {
                                (*(tile_ptr as *mut TileU32)).fill(d24_bits);
                            }
                            sys::VK_FORMAT_D24_UNORM_S8_UINT => {
                                let t = &mut *(tile_ptr as *mut TileU32);
                                if do_d && do_s {
                                    t.fill(d24_bits | ((s8 as u32) << 24));
                                } else if do_d {
                                    for w in &mut t.0 {
                                        *w = (*w & 0xFF00_0000) | d24_bits;
                                    }
                                } else {
                                    let sb = (s8 as u32) << 24;
                                    for w in &mut t.0 {
                                        *w = (*w & 0x00FF_FFFF) | sb;
                                    }
                                }
                            }
                            sys::VK_FORMAT_D16_UNORM => {
                                core::slice::from_raw_parts_mut(tile_ptr as *mut u16, 64)
                                    .fill(d16_bits);
                            }
                            sys::VK_FORMAT_S8_UINT => {
                                core::ptr::write_bytes(tile_ptr, s8, 64);
                            }
                            sys::VK_FORMAT_D32_SFLOAT_S8_UINT => {
                                let s = core::slice::from_raw_parts_mut(tile_ptr as *mut u64, 64);
                                if do_d && do_s {
                                    s.fill((d32_bits as u64) | ((s8 as u64) << 32));
                                } else if do_d {
                                    for w in s {
                                        *w = (*w & 0xFFFF_FFFF_0000_0000) | (d32_bits as u64);
                                    }
                                } else {
                                    let sb = (s8 as u64) << 32;
                                    for w in s {
                                        *w = (*w & 0x0000_0000_FFFF_FFFF) | sb;
                                    }
                                }
                            }
                            _ => {}
                        }
                    } else {
                        for lane in 0..64usize {
                            let (qx, qy) = Z_ORDER_QUAD_OFFSETS[lane >> 2];
                            let px = tile_px_x + (qx as i32) + ((lane & 1) as i32);
                            let py = tile_px_y + (qy as i32) + (((lane >> 1) & 1) as i32);
                            if px < st_rect.min_x
                                || px >= st_rect.max_x
                                || py < st_rect.min_y
                                || py >= st_rect.max_y
                            {
                                continue;
                            }
                            match att.format {
                                sys::VK_FORMAT_D32_SFLOAT => {
                                    (*(tile_ptr as *mut TileU32)).0[lane] = d32_bits;
                                }
                                sys::VK_FORMAT_X8_D24_UNORM_PACK32 => {
                                    (*(tile_ptr as *mut TileU32)).0[lane] = d24_bits;
                                }
                                sys::VK_FORMAT_D24_UNORM_S8_UINT => {
                                    let w = &mut (*(tile_ptr as *mut TileU32)).0[lane];
                                    if do_d && do_s {
                                        *w = d24_bits | ((s8 as u32) << 24);
                                    } else if do_d {
                                        *w = (*w & 0xFF00_0000) | d24_bits;
                                    } else {
                                        *w = (*w & 0x00FF_FFFF) | ((s8 as u32) << 24);
                                    }
                                }
                                sys::VK_FORMAT_D16_UNORM => {
                                    *(tile_ptr as *mut u16).add(lane) = d16_bits;
                                }
                                sys::VK_FORMAT_S8_UINT => {
                                    *tile_ptr.add(lane) = s8;
                                }
                                sys::VK_FORMAT_D32_SFLOAT_S8_UINT => {
                                    let w = &mut *(tile_ptr as *mut u64).add(lane);
                                    if do_d && do_s {
                                        *w = (d32_bits as u64) | ((s8 as u64) << 32);
                                    } else if do_d {
                                        *w = (*w & 0xFFFF_FFFF_0000_0000) | (d32_bits as u64);
                                    } else {
                                        *w = (*w & 0x0000_0000_FFFF_FFFF) | ((s8 as u64) << 32);
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    cache.depth_slot.dirty |= 1u64 << sub_idx;
                    if do_s {
                        self.stencil_dirty.mark_dirty(st_idx, sub_idx);
                    }
                    if do_d {
                        let tile_idx = morton_tile_idx((st_tx0 + sx) as u32, (st_ty0 + sy) as u32);
                        self.hiz
                            .update_tile(tile_idx, d_clamped, d_clamped, full_tile);
                    }
                }
            }
        }
        if do_d {
            unsafe {
                self.hiz
                    .update_supertile(st_idx, d_clamped, d_clamped, full_st);
            }
        }
    }

    /// Monomorphized per-triangle super-tile rasterization & shading loop.
    ///
    /// - `MSAA = false`: zero-overhead compact 16 KiB single-sample fast path.
    /// - `MSAA = true`: 4× MSAA with 64-byte quad-cache-line `TileMsaa4` color/Z caches,
    ///   single-sample packed interior compression, and optional sample-rate shading.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn render_tri_in_supertile<const MSAA: bool, const ST_PX: i32>(
        &self,
        cache: &mut SuperTileCache,
        worker_id: usize,
        st_idx: usize,
        stx: u32,
        sty: u32,
        st_px_x: i32,
        st_px_y: i32,
        st_tx0: i32,
        st_ty0: i32,
        st_tx1: i32,
        st_ty1: i32,
        state: &GraphicsDrawState,
        pipe: &GraphicsPipelineState,
        tri: &TriangleSetup,
        out_color_ptr: *mut f32,
        out_depth_ptr: *mut f32,
        stats_on: bool,
        kill: crate::stats::KillStage,
        stat_tiles: &mut u64,
        stat_waves_enq: &mut u64,
        stat_hiz_rej: &mut u64,
        stat_ez_rej: &mut u64,
        stat_fs_ran: &mut u64,
        stat_ds_surv: &mut u64,
    ) {
        let n_samples = if MSAA {
            state.rasterization_samples.clamp(1, 4)
        } else {
            1
        };
        let valid_sm = (1u32 << n_samples) - 1;
        if (state.sample_mask & valid_sm) == 0 {
            return;
        }

        let clip_rect = if state.viewport_count > 1 {
            let vi = tri.viewport_index as usize;
            let idx = if vi < state.viewport_count as usize {
                vi
            } else {
                0
            };
            state.clip_rects[idx]
        } else {
            state.clip_rect
        };
        let (tb_x0, tb_y0, tb_x1, tb_y1) = tri.bbox.tile_bounds();
        let tx0 = tb_x0.max(st_tx0);
        let ty0 = tb_y0.max(st_ty0);
        let tx1 = tb_x1.min(st_tx1);
        let ty1 = tb_y1.min(st_ty1);
        if !(tx0 < tx1 && ty0 < ty1) {
            return;
        }

        let depth_att = state.depth_target;
        let color_count = state.color_target_count.min(MAX_COLOR_ATTACHMENTS);
        let fs_color_mask = pipe.fs.as_ref().map(|fs| fs.color_output_mask).unwrap_or(0);
        let has_ds_buf = !depth_att.ptr.is_null();
        let has_depth = has_ds_buf && format_has_depth(depth_att.format);
        let fs_writes_depth = pipe.fs.as_ref().is_some_and(|fs| fs.writes_depth);
        let fs_uses_discard = pipe.fs.as_ref().is_some_and(|fs| fs.uses_discard);
        let fs_has_mem_writes = pipe.fs.as_ref().is_some_and(|fs| fs.has_mem_writes);
        let fs_early_frag_tests = pipe.fs.as_ref().is_some_and(|fs| fs.early_fragment_tests);
        let can_hiz = has_depth
            && state.depth_test_enable
            && (!fs_writes_depth || fs_early_frag_tests)
            && !state.disable_hiz
            && (!fs_has_mem_writes || fs_early_frag_tests);

        // Bind local L1 / shared-pool super-tile caches for up to all 8 MRTs + depth/stencil.
        let mut cached_color_mask = 0u8;
        for rt in 0..color_count {
            let att = state.color_targets[rt];
            if att.ptr.is_null() || (state.color_blends[rt].write_mask & 0xF) == 0 {
                continue;
            }
            let plan = state.color_cache_plans[rt];
            if plan.is_cached() && ((MSAA && plan.is_msaa) || (!MSAA && !plan.is_msaa)) {
                let is_c32 = is_cached_color_32_format(att.format);
                let fc_opt = if rt == 0 && (is_c32 || att.format == sys::VK_FORMAT_R8_UNORM) {
                    Some(&self.fast_clear.color)
                } else {
                    None
                };
                let pt = if MSAA && rt == 0 && is_c32 && !state.disable_packed_table {
                    &self.color_packed as *const MsaaPackedTable
                } else {
                    core::ptr::null()
                };
                let bound = unsafe {
                    cache.bind_color_slot(
                        plan.slot as usize,
                        plan.q_start,
                        plan.q_units,
                        plan.bpp,
                        plan.use_shared_pool,
                        worker_id,
                        st_idx,
                        stx,
                        sty,
                        st_px_x,
                        st_px_y,
                        att,
                        fc_opt,
                        if rt == 0 && is_c32 {
                            state.color0_replicate_packed
                        } else {
                            true
                        },
                        pt,
                    )
                };
                if bound {
                    cached_color_mask |= 1u8 << rt;
                } else {
                    cache.flush_color_matching_ptr(att.ptr);
                    if let Some(fc) = fc_opt {
                        unsafe {
                            fc.resolve_supertile(st_idx, st_px_x, st_px_y, &att);
                        }
                    }
                    if !pt.is_null() {
                        let tps = self.st_size.tiles_per_side() as i32;
                        let needs_rep = rt == 0 && is_c32 && !state.color0_replicate_packed;
                        unsafe {
                            (*pt).replicate_and_clear_supertile(
                                &att, st_tx0, st_ty0, tps, needs_rep,
                            );
                        }
                    }
                    if self.screen_cache.is_enabled() {
                        self.screen_cache.mark_overflow();
                    }
                }
            } else {
                cache.flush_color_matching_ptr(att.ptr);
                if rt == 0 {
                    unsafe {
                        self.fast_clear
                            .color
                            .resolve_supertile(st_idx, st_px_x, st_px_y, &att);
                    }
                    if MSAA && !state.disable_packed_table && is_cached_color_32_format(att.format)
                    {
                        let tps = self.st_size.tiles_per_side() as i32;
                        unsafe {
                            self.color_packed.replicate_and_clear_supertile(
                                &att,
                                st_tx0,
                                st_ty0,
                                tps,
                                !state.color0_replicate_packed,
                            );
                        }
                    }
                    if self.screen_cache.is_enabled() {
                        self.screen_cache.mark_overflow();
                    }
                }
            }
        }
        let use_depth_cache = if has_ds_buf
            && !state.depth_cache_disabled
            && ((MSAA && depth_att.samples == 4) || (!MSAA && depth_att.samples <= 1))
        {
            if let Some((dq_units, dbpp)) =
                cached_depth_tile_layout(depth_att.format, depth_att.samples)
            {
                let fc_opt = if is_cached_depth_32_format(depth_att.format)
                    || depth_att.format == sys::VK_FORMAT_D32_SFLOAT_S8_UINT
                    || depth_att.format == sys::VK_FORMAT_S8_UINT
                {
                    Some(&self.fast_clear.depth)
                } else {
                    None
                };
                let pt = if MSAA && !state.disable_packed_table {
                    &self.depth_packed as *const MsaaPackedTable
                } else {
                    core::ptr::null()
                };
                let bound = unsafe {
                    cache.bind_depth(
                        dq_units,
                        dbpp,
                        worker_id,
                        st_idx,
                        stx,
                        sty,
                        st_px_x,
                        st_px_y,
                        depth_att,
                        fc_opt,
                        state.depth_replicate_packed,
                        pt,
                    )
                };
                if !bound {
                    if let Some(fc) = fc_opt {
                        unsafe {
                            fc.resolve_supertile(st_idx, st_px_x, st_px_y, &depth_att);
                        }
                    }
                    if !pt.is_null() {
                        let tps = self.st_size.tiles_per_side() as i32;
                        unsafe {
                            (*pt).replicate_and_clear_supertile(
                                &depth_att,
                                st_tx0,
                                st_ty0,
                                tps,
                                !state.depth_replicate_packed,
                            );
                        }
                    }
                    if self.screen_cache.is_enabled() {
                        self.screen_cache.mark_overflow();
                    }
                }
                bound
            } else {
                cache.unbind_depth_if_loaded();
                unsafe {
                    self.fast_clear
                        .depth
                        .resolve_supertile(st_idx, st_px_x, st_px_y, &depth_att);
                }
                if MSAA && !state.disable_packed_table && depth_att.samples > 1 {
                    let tps = self.st_size.tiles_per_side() as i32;
                    unsafe {
                        self.depth_packed.replicate_and_clear_supertile(
                            &depth_att,
                            st_tx0,
                            st_ty0,
                            tps,
                            !state.depth_replicate_packed,
                        );
                    }
                }
                false
            }
        } else {
            if has_ds_buf {
                cache.unbind_depth_if_loaded();
                unsafe {
                    self.fast_clear
                        .depth
                        .resolve_supertile(st_idx, st_px_x, st_px_y, &depth_att);
                }
                if MSAA && !state.disable_packed_table && depth_att.samples > 1 {
                    let tps = self.st_size.tiles_per_side() as i32;
                    unsafe {
                        self.depth_packed.replicate_and_clear_supertile(
                            &depth_att,
                            st_tx0,
                            st_ty0,
                            tps,
                            !state.depth_replicate_packed,
                        );
                    }
                }
            }
            false
        };

        // Coarse 64×64 Super-Tile Hi-Z reject: rejects all 64 inner tiles in 3ns!
        let tri_stencil_face = if tri.is_front_facing != 0 {
            &state.stencil_front
        } else {
            &state.stencil_back
        };
        let stencil_allows_ez =
            !state.stencil_test_enable || stencil_face_allows_early_z_reject(tri_stencil_face);
        if kill != crate::stats::KillStage::AfterBin && can_hiz && stencil_allows_ez {
            let t_hiz = if stats_on {
                Some(std::time::Instant::now())
            } else {
                None
            };
            let bx0 = tri.bbox.min_x.max(st_px_x);
            let by0 = tri.bbox.min_y.max(st_px_y);
            let bx1 = tri.bbox.max_x.min(st_px_x + ST_PX);
            let by1 = tri.bbox.max_y.min(st_px_y + ST_PX);
            let depth_res_r = match state.depth_target.format {
                sys::VK_FORMAT_D16_UNORM | sys::VK_FORMAT_D16_UNORM_S8_UINT => 1.0f32 / 65_535.0,
                _ => 1.0f32 / 16_777_215.0,
            };
            let (sz_min_raw, sz_max_raw) = if MSAA || state.sample_locations_custom {
                tri.box_depth_bounds_msaa(bx0, by0, bx1, by1, depth_res_r)
            } else {
                tri.box_depth_bounds(bx0, by0, bx1, by1, depth_res_r)
            };
            let sz_min = crate::depth_stencil::quantize_depth_for_format(
                state.depth_target.format,
                sz_min_raw,
            );
            let sz_max = crate::depth_stencil::quantize_depth_for_format(
                state.depth_target.format,
                sz_max_raw,
            );
            let st_hiz_res = unsafe {
                self.hiz
                    .test_supertile(st_idx, state.depth_compare_op, sz_min, sz_max)
            };
            if st_hiz_res == HiZResult::TrivialReject {
                if let Some(t0) = t_hiz {
                    let skipped_tiles = ((tx1 - tx0) * (ty1 - ty0)) as u64;
                    *stat_waves_enq += skipped_tiles;
                    *stat_hiz_rej += skipped_tiles;
                    crate::stats::STATS
                        .worker_hiz_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                return;
            }
            if let Some(t0) = t_hiz {
                crate::stats::STATS
                    .worker_hiz_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }

        // Super-tile trivial accept: skips per-tile edge eval for interior tiles!
        let st_tps: i32 = ST_PX / 8;
        let st_full = (tx1 - tx0 == st_tps && ty1 - ty0 == st_tps)
            && (if MSAA || state.sample_locations_custom {
                evaluate_supertile_generic::<true, ST_PX>(
                    &tri.edges,
                    clip_rect,
                    st_px_x,
                    st_px_y,
                    &state.sample_locations,
                )
            } else {
                evaluate_supertile_generic::<false, ST_PX>(
                    &tri.edges,
                    clip_rect,
                    st_px_x,
                    st_px_y,
                    &state.sample_locations,
                )
            }) == SuperTileCover::Full;

        let wave_width = state.wave_width;
        let quads_per_wave = (wave_width as usize) / 4;
        let wave_mask_bits = if wave_width == 64 {
            u64::MAX
        } else {
            (1u64 << wave_width) - 1
        };
        let wave_quad_mask = if quads_per_wave >= 16 {
            0xFFFFu16
        } else {
            ((1u32 << quads_per_wave) - 1) as u16
        };

        let mut st_wrote_depth = false;
        let mut st_written_min = f32::INFINITY;
        let mut st_written_max = f32::NEG_INFINITY;
        let mut full_tiles_written = 0u32;
        let prof_on = crate::stats::profile_enabled();
        let mut prof_waves = 0u64;
        let prof_t0 = if prof_on {
            Some(std::time::Instant::now())
        } else {
            None
        };

        // Precompute linear per-tile depth bounds plane in `f64` once per triangle per super-tile
        // so per-tile Hi-Z avoids `f32` cancellation on steep clamped triangles, runs in ~5 scalar
        // FP ops (no 4× eval_depth_at or round_ties_even), and rejects occluded tiles BEFORE
        // `evaluate_tile_8x8` rasterization.
        let hiz_active = can_hiz && kill != crate::stats::KillStage::AfterBin;
        let hiz_pre_rast = hiz_active && stencil_allows_ez;
        let (hiz_z_start_00, hiz_dz_tx, hiz_dz_ty, hiz_z_min_off, hiz_z_max_off, hiz_plane_finite) =
            if hiz_active {
                let (off0, span) = if MSAA || state.sample_locations_custom {
                    (0.0f64, 8.0f64)
                } else {
                    (0.5f64, 7.0f64)
                };
                let db1_dx64 = tri.db1_dx as f64;
                let db1_dy64 = tri.db1_dy as f64;
                let db2_dx64 = tri.db2_dx as f64;
                let db2_dy64 = tri.db2_dy as f64;
                let dz10_64 = tri.dz10 as f64;
                let dz20_64 = tri.dz20 as f64;
                let dz_dx64 = db1_dx64 * dz10_64 + db2_dx64 * dz20_64;
                let dz_dy64 = db1_dy64 * dz10_64 + db2_dy64 * dz20_64;
                let dz_tx = dz_dx64 * 8.0;
                let dz_ty = dz_dy64 * 8.0;
                let span_x = dz_dx64 * span;
                let span_y = dz_dy64 * span;
                let z_min_off = span_x.min(0.0) + span_y.min(0.0);
                let z_max_off = span_x.max(0.0) + span_y.max(0.0);
                let dx0 = (tx0 * 8) as f64 + off0 - tri.x0 as f64;
                let dy0 = (ty0 * 8) as f64 + off0 - tri.y0 as f64;
                let z_start = tri.z0 as f64
                    + (dx0 * db1_dx64 + dy0 * db1_dy64) * dz10_64
                    + (dx0 * db2_dx64 + dy0 * db2_dy64) * dz20_64;
                let finite = z_start.is_finite()
                    && dz_tx.is_finite()
                    && dz_ty.is_finite()
                    && z_min_off.is_finite()
                    && z_max_off.is_finite();
                (z_start, dz_tx, dz_ty, z_min_off, z_max_off, finite)
            } else {
                (0.0, 0.0, 0.0, 0.0, 0.0, false)
            };
        let (hiz_is_unorm, hiz_base_margin) = match state.depth_target.format {
            sys::VK_FORMAT_D24_UNORM_S8_UINT | sys::VK_FORMAT_X8_D24_UNORM_PACK32 => {
                (true, 1.5f64 / 16_777_215.0)
            }
            sys::VK_FORMAT_D16_UNORM | sys::VK_FORMAT_D16_UNORM_S8_UINT => {
                (true, 1.5f64 / 65_535.0)
            }
            _ => (false, 1.0f64 / 16_777_215.0),
        };
        let hiz_clamp_active = tri.z_clamp_min.is_finite();
        let hiz_clamp_min = tri.z_clamp_min as f64;
        let hiz_clamp_max = tri.z_clamp_max as f64;
        let hiz_slope_scale = hiz_dz_tx.abs() + hiz_dz_ty.abs();
        let hiz_f64_cancel_err =
            (tri.z0.abs() as f64 + tri.dz10.abs() as f64 + tri.dz20.abs() as f64) * 1e-12;
        let eval_tile_hiz = |tile_idx: usize, z00: f64| -> HiZResult {
            let (tz_min, tz_max) = if hiz_plane_finite {
                let z_lo_raw = z00 + hiz_z_min_off;
                let z_hi_raw = z00 + hiz_z_max_off;
                if z_lo_raw.is_finite() && z_hi_raw.is_finite() {
                    // Widen by unclamped f32 plane-evaluation error BEFORE clamping so steep
                    // depth-clamped triangles never collapse `scale` or cross clamp boundaries.
                    let unclamped_scale = z00.abs().max(z_lo_raw.abs()).max(z_hi_raw.abs());
                    let plane_err = (unclamped_scale + hiz_slope_scale) * 2e-6 + hiz_f64_cancel_err;
                    let mut z_lo = z_lo_raw - plane_err;
                    let mut z_hi = z_hi_raw + plane_err;
                    if hiz_clamp_active {
                        z_lo = z_lo.clamp(hiz_clamp_min, hiz_clamp_max);
                        z_hi = z_hi.clamp(hiz_clamp_min, hiz_clamp_max);
                    }
                    let post_margin = hiz_base_margin + z_lo.abs().max(z_hi.abs()) * 1e-6;
                    if hiz_is_unorm {
                        (
                            (z_lo.clamp(0.0, 1.0) - post_margin).max(0.0) as f32,
                            (z_hi.clamp(0.0, 1.0) + post_margin).min(1.0) as f32,
                        )
                    } else {
                        ((z_lo - post_margin) as f32, (z_hi + post_margin) as f32)
                    }
                } else {
                    (f32::NEG_INFINITY, f32::INFINITY)
                }
            } else {
                (f32::NEG_INFINITY, f32::INFINITY)
            };
            unsafe {
                self.hiz
                    .test_tile(tile_idx, state.depth_compare_op, tz_min, tz_max)
            }
        };

        for ty in ty0..ty1 {
            let tile_px_y = ty * 8;
            let z_row = hiz_z_start_00 + ((ty - ty0) as f64) * hiz_dz_ty;
            for tx in tx0..tx1 {
                let tile_px_x = tx * 8;
                let tile_idx = morton_tile_idx(tx as u32, ty as u32);
                let z00 = z_row + ((tx - tx0) as f64) * hiz_dz_tx;

                // Pre-rasterization per-8×8-tile Hi-Z check (zero atomics under ST_OWNED!).
                let tile_hiz_res = if hiz_pre_rast {
                    let t_hiz = if stats_on {
                        Some(std::time::Instant::now())
                    } else {
                        None
                    };
                    let res = eval_tile_hiz(tile_idx, z00);
                    if let Some(t0) = t_hiz {
                        crate::stats::STATS
                            .worker_hiz_ns
                            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                    if res == HiZResult::TrivialReject {
                        if stats_on {
                            *stat_waves_enq += 1;
                            *stat_hiz_rej += 1;
                        }
                        continue;
                    }
                    res
                } else {
                    HiZResult::Indeterminate
                };

                let (tile_exec, tile_live, mut tile_msaa) = if MSAA {
                    let mut eval = if st_full {
                        TileEvalMsaa4::FULL
                    } else {
                        evaluate_tile_8x8_msaa4(
                            &tri.edges,
                            clip_rect,
                            tile_px_x,
                            tile_px_y,
                            &state.sample_locations,
                        )
                    };
                    let sm = (state.sample_mask & valid_sm) as u8;
                    if sm != 0xF && eval.live_mask != 0 {
                        let mut new_live = 0u64;
                        let mut new_exec = 0u64;
                        let mut m = eval.live_mask;
                        while m != 0 {
                            let lane = m.trailing_zeros() as usize;
                            m &= m - 1;
                            let c = eval.sample_cov[lane] & sm;
                            eval.sample_cov[lane] = c;
                            if c != 0 {
                                new_live |= 1u64 << lane;
                                new_exec |= 0xFu64 << (lane & !3);
                            }
                        }
                        eval.live_mask = new_live;
                        eval.exec_mask = new_exec;
                        eval.interior_quad_mask = 0;
                    }
                    (eval.exec_mask, eval.live_mask, eval)
                } else {
                    let (ex, lv) = if st_full {
                        (u64::MAX, u64::MAX)
                    } else if state.sample_locations_custom {
                        evaluate_tile_8x8_subpixel(
                            &tri.edges,
                            clip_rect,
                            tile_px_x,
                            tile_px_y,
                            state.sample_locations.offsets_q8[0].0,
                            state.sample_locations.offsets_q8[0].1,
                        )
                    } else {
                        evaluate_tile_8x8(&tri.edges, clip_rect, tile_px_x, tile_px_y)
                    };
                    (ex, lv, TileEvalMsaa4::EMPTY)
                };

                if tile_live == 0 {
                    continue;
                }
                if kill == crate::stats::KillStage::AfterBin {
                    if stats_on {
                        *stat_tiles += 1;
                    }
                    continue;
                }
                if stats_on {
                    *stat_tiles += 1;
                }

                // When stencil prevents early-Z rejection, still query Hi-Z for TrivialAccept
                // / TrivialReject hints to the depth/stencil ROP stage.
                let tile_hiz_res = if hiz_active && !hiz_pre_rast {
                    let t_hiz = if stats_on {
                        Some(std::time::Instant::now())
                    } else {
                        None
                    };
                    let res = eval_tile_hiz(tile_idx, z00);
                    if let Some(t0) = t_hiz {
                        crate::stats::STATS
                            .worker_hiz_ns
                            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                    res
                } else {
                    tile_hiz_res
                };

                let mut tile_wrote_depth = false;
                let mut tile_z_min = f32::INFINITY;
                let mut tile_z_max = f32::NEG_INFINITY;
                let mut tile_written_count = 0u32;

                let mut quad_base = 0usize;
                while quad_base < 16 {
                    let shift = (quad_base * 4) as u32;
                    let w_exec = (tile_exec >> shift) & wave_mask_bits;
                    let w_live = (tile_live >> shift) & wave_mask_bits;
                    if w_live != 0 {
                        if stats_on {
                            *stat_waves_enq += 1;
                        }
                        if prof_on {
                            prof_waves += 1;
                        }
                        let sub_idx =
                            ((ty - st_ty0) as usize) * (st_tps as usize) + ((tx - st_tx0) as usize);
                        let ds_res = if MSAA {
                            let w_int =
                                (tile_msaa.interior_quad_mask >> quad_base) & wave_quad_mask;
                            self.execute_fragment_wave_msaa4_inline(
                                cache,
                                st_idx,
                                sub_idx,
                                tile_idx,
                                cached_color_mask,
                                use_depth_cache,
                                state,
                                pipe,
                                tri,
                                tile_px_x,
                                tile_px_y,
                                quad_base as u32,
                                w_exec,
                                w_live,
                                w_int,
                                &mut tile_msaa.sample_cov,
                                tile_hiz_res,
                                can_hiz,
                                fs_uses_discard,
                                color_count,
                                fs_color_mask,
                                out_color_ptr,
                                out_depth_ptr,
                                stats_on,
                                stat_ez_rej,
                                stat_fs_ran,
                                stat_ds_surv,
                                kill,
                            )
                        } else {
                            self.execute_fragment_wave_inline(
                                cache,
                                st_idx,
                                sub_idx,
                                cached_color_mask,
                                use_depth_cache,
                                state,
                                pipe,
                                tri,
                                tile_px_x,
                                tile_px_y,
                                quad_base as u32,
                                w_exec,
                                w_live,
                                tile_hiz_res,
                                can_hiz,
                                fs_uses_discard,
                                color_count,
                                fs_color_mask,
                                out_color_ptr,
                                out_depth_ptr,
                                stats_on,
                                stat_ez_rej,
                                stat_fs_ran,
                                stat_ds_surv,
                                kill,
                            )
                        };
                        if let Some((zmin, zmax, cnt)) = ds_res {
                            tile_wrote_depth = true;
                            tile_z_min = tile_z_min.min(zmin);
                            tile_z_max = tile_z_max.max(zmax);
                            tile_written_count += cnt;
                        }
                    }
                    quad_base += quads_per_wave;
                }

                if tile_wrote_depth {
                    let full_tile = tile_written_count == if MSAA { 64 * n_samples } else { 64 };
                    unsafe {
                        self.hiz
                            .update_tile(tile_idx, tile_z_min, tile_z_max, full_tile);
                    }
                    st_wrote_depth = true;
                    st_written_min = st_written_min.min(tile_z_min);
                    st_written_max = st_written_max.max(tile_z_max);
                    if full_tile {
                        full_tiles_written += 1;
                    }
                }
            }
        }

        if st_wrote_depth {
            unsafe {
                self.hiz.update_supertile(
                    st_idx,
                    st_written_min,
                    st_written_max,
                    full_tiles_written == (st_tps * st_tps) as u32,
                );
            }
        }
        if let Some(t0) = prof_t0 {
            if prof_waves > 0 {
                let (fs_addr, dual_src, sr, sites, fast_aff, varyings) =
                    if let Some(ref fs) = pipe.fs {
                        (
                            fs.entry_fn as usize,
                            fs.writes_dual_src,
                            fs.forces_sample_rate()
                                || (state.sample_shading_enable && state.min_sample_shading > 0.25),
                            fs.sample_sites.len().min(255) as u8,
                            fs.fast_affine_nodepth_fn.is_some(),
                            fs.input_varying_scalars.min(255) as u8,
                        )
                    } else {
                        (0, false, false, 0, false, 0)
                    };
                let (rt0_fmt, blend_en, src_c, dst_c, src_a, dst_a, wm) = if color_count > 0 {
                    let b = state.color_blends[0];
                    (
                        state.color_targets[0].format as u32,
                        b.enable,
                        b.src_color as u32,
                        b.dst_color as u32,
                        b.src_alpha as u32,
                        b.dst_alpha as u32,
                        (b.write_mask & 0xF) as u8,
                    )
                } else {
                    (0, false, 0, 0, 0, 0, 0)
                };
                crate::stats::record_fs_wave_prof(
                    crate::stats::FsProfKey {
                        fs_addr,
                        msaa4: MSAA,
                        rt0_fmt,
                        blend_en,
                        src_c,
                        dst_c,
                        src_a,
                        dst_a,
                        wm,
                        dual_src,
                        discard: fs_uses_discard,
                        sr,
                        sites,
                        fast_aff,
                        varyings,
                    },
                    prof_waves,
                    t0.elapsed().as_nanos() as u64,
                );
            }
        }
    }
}

#[cfg(all(test, panic = "unwind"))]
thread_local! {
    static TEST_PANIC_IN_SUPERTILE: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

#[cfg(all(test, panic = "unwind"))]
mod unwind_tests {
    use super::*;

    #[test]
    fn supertile_unwind_releases_ownership_block_and_in_flight_counter() {
        let arena = GraphicsArena::try_new().expect("alloc arena");
        let clear_slot = unsafe { arena.clear_pool.alloc_local(0).expect("alloc clear slot") };
        unsafe {
            let cmd = arena.clear_pool.get_mut(clear_slot);
            *cmd = InBandClearCmd::default();
            cmd.refcount.store(1, Ordering::Release);
        }
        let blk_idx = unsafe { arena.st_sched.blocks.alloc_local(0).expect("alloc block") };
        unsafe {
            let blk = arena.st_sched.blocks.get_mut(blk_idx);
            blk.len = 1;
            blk.entries[0] = vrooom_sched::BinTriRef {
                tri_idx: IN_BAND_CLEAR_TRI_IDX,
                state_slot: clear_slot,
            };
        }
        arena.add_in_flight_work(1);
        arena.st_sched.enqueue_block(0, blk_idx);

        TEST_PANIC_IN_SUPERTILE.with(|c| c.set(true));
        let res =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| arena.run_one_supertile(0)));
        assert!(res.is_err(), "expected simulated supertile panic");

        // `wait_tiles_idle()` must return immediately (in_flight_tile_waves decremented to 0).
        assert_eq!(arena.in_flight_work_relaxed(), 0);
        arena.wait_tiles_idle();

        // Super-tile 0 must NOT be stranded in TILE_OWNED: pushing a fresh block must succeed
        // and execute cleanly without deadlocking.
        let blk_idx2 = unsafe { arena.st_sched.blocks.alloc_local(0).expect("alloc block 2") };
        unsafe {
            let blk = arena.st_sched.blocks.get_mut(blk_idx2);
            blk.len = 0;
        }
        arena.add_in_flight_work(1);
        arena.st_sched.enqueue_block(0, blk_idx2);
        assert!(arena.run_one_supertile(0));
        assert_eq!(arena.in_flight_work_relaxed(), 0);
        arena.wait_tiles_idle();
    }
}
