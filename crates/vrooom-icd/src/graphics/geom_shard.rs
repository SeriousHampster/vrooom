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

//! Parallel geometry-sharding (VS execution, clipping, triangle setup, and tile binning).

use super::*;

#[inline(always)]
fn read_shard_index_raw(params: &GeomBatchParams, elem_idx: u64) -> (u32, bool) {
    if params.ib_ptr.is_null() {
        return (0, false);
    }
    if params.ib_type == sys::VK_INDEX_TYPE_UINT8 as u32 {
        if elem_idx >= params.ib_size {
            return (0, false);
        }
        let v = unsafe { *params.ib_ptr.add(elem_idx as usize) };
        (v as u32, params.prim_restart && v == u8::MAX)
    } else if params.ib_type == sys::VK_INDEX_TYPE_UINT16 as u32 {
        let off = elem_idx.saturating_mul(2);
        if off.checked_add(2).is_none_or(|e| e > params.ib_size) {
            return (0, false);
        }
        let v = unsafe { core::ptr::read_unaligned(params.ib_ptr.add(off as usize) as *const u16) };
        (v as u32, params.prim_restart && v == u16::MAX)
    } else {
        let off = elem_idx.saturating_mul(4);
        if off.checked_add(4).is_none_or(|e| e > params.ib_size) {
            return (0, false);
        }
        let v = unsafe { core::ptr::read_unaligned(params.ib_ptr.add(off as usize) as *const u32) };
        (v, params.prim_restart && v == u32::MAX)
    }
}

#[inline(always)]
fn read_shard_vidx(params: &GeomBatchParams, elem_idx: u64) -> i64 {
    if !params.indexed {
        return elem_idx as i64;
    }
    let (raw, _) = read_shard_index_raw(params, elem_idx);
    (raw as i64) + (params.base_vertex as i64)
}

#[inline(always)]
fn shard_rast_opts(params: &GeomBatchParams, prim_id: u32) -> RasterOptions {
    RasterOptions {
        depth_clamp: params.depth_clamp,
        depth_bias_enable: params.depth_bias_enable,
        depth_bias_constant: params.depth_bias_constant,
        depth_bias_slope: params.depth_bias_slope,
        depth_bias_clamp: params.depth_bias_clamp,
        depth_res_r: params.depth_res_r,
        prim_id,
        layer: 0,
        viewport_index: 0,
    }
}

#[inline(always)]
fn run_shard_vs_wave(
    pipe: &GraphicsPipelineState,
    state: &GraphicsDrawState,
    params: &GeomBatchParams,
    scratch: &mut GeomWorkerScratch,
    lanes: usize,
    instance_index: u32,
    stat_verts: &mut u64,
) {
    let exec_mask = if lanes == 64 {
        u64::MAX
    } else {
        (1u64 << lanes) - 1
    };
    let mut vs_ctx = VertexWaveContext {
        wave_width: state.wave_width,
        instance_index,
        exec_mask,
        vertex_indices: scratch.vertex_indices.0.as_ptr(),
        in_attrs: scratch.in_attrs.0.as_ptr(),
        out_pos: scratch.out_pos.0.as_mut_ptr(),
        out_attrs: scratch.out_attrs.0.as_mut_ptr(),
        descriptors: params.desc_ptr_for_vs,
        push_constants: state.push_constants.as_ptr(),
        push_constants_size: state.push_constants_size,
        base_vertex: params.base_vertex,
        base_instance: params.first_instance,
        draw_index: params.draw_index,
        out_point_size: scratch.out_point_size.0.as_mut_ptr(),
        out_clip_dist: scratch.out_clip_dist.0.as_mut_ptr(),
        out_cull_dist: scratch.out_cull_dist.0.as_mut_ptr(),
        out_viewport_index: core::ptr::null_mut(),
        out_layer: core::ptr::null_mut(),
        view_index: if pipe.pre_raster_view_index_from_device_index {
            0
        } else {
            state.view_index
        },
    };
    unsafe { (pipe.vs.entry_fn)(&mut vs_ctx) };
    *stat_verts += lanes as u64;
}

impl GraphicsArena {
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn clip_and_bin_shard_tri(
        &self,
        worker_id: usize,
        params: &GeomBatchParams,
        c0: &ClipVertex,
        c1: &ClipVertex,
        c2: &ClipVertex,
        prim_id: u32,
        flat_mask: u128,
        nopersp_mask: u128,
        clip_poly: &mut [ClipVertex],
        buckets: &mut [Vec<BinEmit>; NUM_BIN_BUCKETS],
        bucket_mask: &mut u32,
        stat_clip_out: &mut u64,
        stat_cull_empty: &mut u64,
        stat_surv: &mut u64,
    ) {
        let active_varyings = params.active_varyings;
        let rast_opts = shard_rast_opts(params, prim_id);
        let poly_n = clip_triangle_vulkan_guard_band(
            c0,
            c1,
            c2,
            active_varyings,
            params.depth_clamp,
            params.viewport.negative_one_to_one,
            0,
            0,
            flat_mask,
            nopersp_mask,
            clip_poly,
        );
        if poly_n < 3 {
            *stat_clip_out += 1;
            return;
        }
        for fi in 1..poly_n - 1 {
            let tri_idx = self.alloc_tri_slot_worker(worker_id);
            let survived = unsafe {
                self.tri_pool.get_mut(tri_idx).build_with_opts(
                    &clip_poly[0],
                    &clip_poly[fi],
                    &clip_poly[fi + 1],
                    &params.viewport,
                    params.clip_rect,
                    params.cull_mode,
                    params.front_face,
                    active_varyings,
                    &rast_opts,
                )
            };
            if survived {
                self.emit_tri_to_shard_buckets(
                    worker_id,
                    tri_idx,
                    params.clip_rect,
                    params.kill_after_setup,
                    buckets,
                    bucket_mask,
                );
                *stat_surv += 1;
            } else {
                self.tri_pool.free_local(worker_id, tri_idx);
                *stat_cull_empty += 1;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn emit_soa_wave_tri_shard(
        &self,
        worker_id: usize,
        params: &GeomBatchParams,
        scratch: &GeomWorkerScratch,
        l0: usize,
        l1: usize,
        l2: usize,
        prim_id: u32,
        flat_mask: u128,
        nopersp_mask: u128,
        clip_poly: &mut [ClipVertex],
        buckets: &mut [Vec<BinEmit>; NUM_BIN_BUCKETS],
        bucket_mask: &mut u32,
        stat_clip_out: &mut u64,
        stat_cull_empty: &mut u64,
        stat_surv: &mut u64,
    ) {
        let oc0 = scratch.pre_wave.oc[l0];
        let oc1 = scratch.pre_wave.oc[l1];
        let oc2 = scratch.pre_wave.oc[l2];
        if (oc0 & oc1 & oc2) != 0 {
            *stat_clip_out += 1;
            return;
        }
        let active_varyings = params.active_varyings;
        if (oc0 | oc1 | oc2) == 0 {
            let Some(pre) = precheck_triangle_from_wave(
                &scratch.pre_wave,
                l0,
                l1,
                l2,
                params.clip_rect,
                params.cull_mode,
                params.front_face,
            ) else {
                *stat_cull_empty += 1;
                return;
            };
            let rast_opts = shard_rast_opts(params, prim_id);
            let tri_idx = self.alloc_tri_slot_worker(worker_id);
            unsafe {
                self.tri_pool.get_mut(tri_idx).fill_from_prechecked_soa(
                    &pre,
                    &scratch.out_attrs.0,
                    l0,
                    l1,
                    l2,
                    active_varyings,
                    &params.viewport,
                    &rast_opts,
                );
            }
            self.emit_tri_to_shard_buckets(
                worker_id,
                tri_idx,
                params.clip_rect,
                params.kill_after_setup,
                buckets,
                bucket_mask,
            );
            *stat_surv += 1;
        } else {
            let mut c0 = ClipVertex {
                pos: [
                    scratch.out_pos.0[l0],
                    scratch.out_pos.0[64 + l0],
                    scratch.out_pos.0[128 + l0],
                    scratch.out_pos.0[192 + l0],
                ],
                ..ClipVertex::default()
            };
            let mut c1 = ClipVertex {
                pos: [
                    scratch.out_pos.0[l1],
                    scratch.out_pos.0[64 + l1],
                    scratch.out_pos.0[128 + l1],
                    scratch.out_pos.0[192 + l1],
                ],
                ..ClipVertex::default()
            };
            let mut c2 = ClipVertex {
                pos: [
                    scratch.out_pos.0[l2],
                    scratch.out_pos.0[64 + l2],
                    scratch.out_pos.0[128 + l2],
                    scratch.out_pos.0[192 + l2],
                ],
                ..ClipVertex::default()
            };
            for c in 0..active_varyings {
                c0.varyings[c] = scratch.out_attrs.0[c * 64 + l0];
                c1.varyings[c] = scratch.out_attrs.0[c * 64 + l1];
                c2.varyings[c] = scratch.out_attrs.0[c * 64 + l2];
            }
            self.clip_and_bin_shard_tri(
                worker_id,
                params,
                &c0,
                &c1,
                &c2,
                prim_id,
                flat_mask,
                nopersp_mask,
                clip_poly,
                buckets,
                bucket_mask,
                stat_clip_out,
                stat_cull_empty,
                stat_surv,
            );
        }
    }
    #[inline]
    pub(super) fn alloc_tri_slot_worker(&self, worker_id: usize) -> u32 {
        if let Some(idx) = self.tri_pool.alloc_local(worker_id) {
            return idx;
        }
        self.alloc_tri_slot_worker_slow(worker_id)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn alloc_tri_slot_worker_slow(&self, worker_id: usize) -> u32 {
        if crate::stats::profile_enabled() {
            crate::stats::PROF
                .geom_alloc_slow_cnt
                .fetch_add(1, Ordering::Relaxed);
        }
        let mut stalls = 0u32;
        loop {
            if let Some(idx) = self.tri_pool.alloc_local(worker_id) {
                return idx;
            }
            // Return any locally cached bin blocks so sibling workers cannot starve on AB-BA magazines.
            self.st_sched.blocks.flush_local(worker_id);
            if !self.run_one_supertile(worker_id) {
                self.tri_pool.flush_local(worker_id);
                stalls = stalls.wrapping_add(1);
                if stalls < 64 {
                    core::hint::spin_loop();
                } else {
                    thread::yield_now();
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    pub(super) fn alloc_bin_block_worker_slow(&self, worker_id: usize) -> u32 {
        if crate::stats::profile_enabled() {
            crate::stats::PROF
                .geom_alloc_slow_cnt
                .fetch_add(1, Ordering::Relaxed);
        }
        let mut stalls = 0u32;
        loop {
            if let Some(idx) = self.st_sched.blocks.alloc_local(worker_id) {
                return idx;
            }
            self.tri_pool.flush_local(worker_id);
            if !self.run_one_supertile(worker_id) {
                self.st_sched.blocks.flush_local(worker_id);
                stalls = stalls.wrapping_add(1);
                if stalls < 64 {
                    core::hint::spin_loop();
                } else {
                    thread::yield_now();
                }
            }
        }
    }

    /// Pre-bin a directly-populated `tri_pool[tri_idx]` into this shard's 32 modulo super-tile
    /// buckets (`bucket = st_idx & 31`) in parallel across all geometry workers.
    #[inline]
    pub(super) fn emit_tri_to_shard_buckets(
        &self,
        worker_id: usize,
        tri_idx: u32,
        clip_rect: PixelRect,
        kill_after_setup: bool,
        buckets: &mut [Vec<BinEmit>; NUM_BIN_BUCKETS],
        bucket_mask: &mut u32,
    ) {
        match self.st_size {
            SuperTileSize::S32 => self.emit_tri_to_shard_buckets_sized::<32>(
                worker_id,
                tri_idx,
                clip_rect,
                kill_after_setup,
                buckets,
                bucket_mask,
            ),
            SuperTileSize::S64 => self.emit_tri_to_shard_buckets_sized::<64>(
                worker_id,
                tri_idx,
                clip_rect,
                kill_after_setup,
                buckets,
                bucket_mask,
            ),
        }
    }

    #[inline]
    pub(super) fn emit_tri_to_shard_buckets_sized<const ST_PX: i32>(
        &self,
        worker_id: usize,
        tri_idx: u32,
        clip_rect: PixelRect,
        kill_after_setup: bool,
        buckets: &mut [Vec<BinEmit>; NUM_BIN_BUCKETS],
        bucket_mask: &mut u32,
    ) {
        if kill_after_setup {
            self.tri_pool.free_local(worker_id, tri_idx);
            return;
        }
        let st_shift: u32 = if ST_PX == 32 { 5 } else { 6 };
        let st_grid: i32 = 8192 / ST_PX;
        let bbox = unsafe { self.tri_pool.get(tri_idx).bbox };
        let stx0 = (bbox.min_x >> st_shift).clamp(0, st_grid);
        let sty0 = (bbox.min_y >> st_shift).clamp(0, st_grid);
        let stx1 = ((bbox.max_x + (ST_PX - 1)) >> st_shift).clamp(0, st_grid);
        let sty1 = ((bbox.max_y + (ST_PX - 1)) >> st_shift).clamp(0, st_grid);
        let nx = (stx1 - stx0).max(0) as u32;
        let ny = (sty1 - sty0).max(0) as u32;
        let max_refs = nx * ny;

        if max_refs == 0 {
            self.tri_pool.free_local(worker_id, tri_idx);
        } else if max_refs == 1 {
            unsafe {
                self.tri_pool
                    .get(tri_idx)
                    .refcount
                    .store(1, Ordering::Release);
            }
            let st_idx = morton_st_idx(stx0 as u32, sty0 as u32);
            let b = st_idx & (NUM_BIN_BUCKETS - 1);
            buckets[b].push(BinEmit {
                st_idx: st_idx as u16,
                _pad: 0,
                tri_idx,
            });
            *bucket_mask |= 1u32 << b;
        } else if max_refs <= 64 {
            let edges = unsafe { self.tri_pool.get(tri_idx).edges };
            let mut st_list = [0u16; 64];
            let mut st_count = 0usize;
            for sty in sty0..sty1 {
                let st_px_y = sty * ST_PX;
                for stx in stx0..stx1 {
                    let st_px_x = stx * ST_PX;
                    if evaluate_supertile_conservative::<ST_PX>(&edges, clip_rect, st_px_x, st_px_y)
                        != SuperTileCover::Reject
                    {
                        st_list[st_count] = morton_st_idx(stx as u32, sty as u32) as u16;
                        st_count += 1;
                    }
                }
            }
            if st_count == 0 {
                self.tri_pool.free_local(worker_id, tri_idx);
            } else {
                unsafe {
                    self.tri_pool
                        .get(tri_idx)
                        .refcount
                        .store(st_count as u32, Ordering::Release);
                }
                for &st_u16 in &st_list[..st_count] {
                    let b = (st_u16 as usize) & (NUM_BIN_BUCKETS - 1);
                    buckets[b].push(BinEmit {
                        st_idx: st_u16,
                        _pad: 0,
                        tri_idx,
                    });
                    *bucket_mask |= 1u32 << b;
                }
            }
        } else {
            let edges = unsafe {
                let tri = self.tri_pool.get(tri_idx);
                tri.refcount.store(max_refs, Ordering::Release);
                tri.edges
            };
            let mut skipped = 0u32;
            for sty in sty0..sty1 {
                let st_px_y = sty * ST_PX;
                for stx in stx0..stx1 {
                    let st_px_x = stx * ST_PX;
                    if evaluate_supertile_conservative::<ST_PX>(&edges, clip_rect, st_px_x, st_px_y)
                        == SuperTileCover::Reject
                    {
                        skipped += 1;
                        continue;
                    }
                    let st_idx = morton_st_idx(stx as u32, sty as u32);
                    let b = st_idx & (NUM_BIN_BUCKETS - 1);
                    buckets[b].push(BinEmit {
                        st_idx: st_idx as u16,
                        _pad: 0,
                        tri_idx,
                    });
                    *bucket_mask |= 1u32 << b;
                }
            }
            if skipped > 0 {
                self.tri_pool
                    .release_refs_local(worker_id, tri_idx, skipped);
            }
        }
    }

    /// Phase B: Merge pre-binned `(st_idx, tri_idx)` entries for modulo bucket `bucket` across
    /// all shards `0..num_shards` in strict submission order, packing 63-tri `BinBlock`s and
    /// enqueuing them directly to `st_sched` completely lock-free across disjoint buckets.
    pub(super) fn execute_one_bin_bucket(
        &self,
        worker_id: usize,
        params: &GeomBatchParams,
        bucket: usize,
    ) {
        const BUCKET_STS: usize = MAX_SUPER_TILES / NUM_BIN_BUCKETS; // 2048 (65536 / 32)
        const DIRTY_WORDS: usize = BUCKET_STS / 64; // 32
        let num_shards = params.num_shards as usize;
        let bucket_bit = 1u32 << bucket;

        let mut any = false;
        for s in 0..num_shards {
            if (self.geom_batch.shard_bucket_masks[s].load(Ordering::Relaxed) & bucket_bit) != 0 {
                any = true;
                break;
            }
        }
        if !any {
            return;
        }

        // Disjoint bucket ownership guarantees exclusive mutable access to `bucket_open_blocks[bucket]`.
        let open_blocks = unsafe { &mut *self.geom_batch.bucket_open_blocks[bucket].get() };
        let mut dirty_locals = [0u16; BUCKET_STS];
        let mut dirty_bits = [0u64; DIRTY_WORDS];
        let mut dirty_count = 0usize;
        let mut pending_pub = [(0u16, 0u32); 16];
        let mut pending_pub_len = 0usize;
        let state_slot = params.state_slot as u32;

        // Publish all privately held full + open partial blocks in this bucket so no worker can
        // ever deadlock by hoarding unpublished blocks when `BIN_BLOCK_POOL_CAP` is under pressure.
        let flush_held_blocks = |open_blocks: &mut [u32; BUCKET_STS],
                                 dirty_locals: &mut [u16; BUCKET_STS],
                                 dirty_bits: &mut [u64; DIRTY_WORDS],
                                 dirty_count: &mut usize,
                                 pending_pub: &mut [(u16, u32); 16],
                                 pending_pub_len: &mut usize| {
            let mut partial_count = 0usize;
            for i in 0..*dirty_count {
                let l = dirty_locals[i] as usize;
                if open_blocks[l] != NONE_IDX {
                    partial_count += 1;
                }
            }
            let total_pub = *pending_pub_len + partial_count;
            if total_pub > 0 {
                self.add_in_flight_work(total_pub as u64);
                for &(st_u16, b_idx) in &pending_pub[..*pending_pub_len] {
                    self.st_sched.enqueue_block(st_u16 as usize, b_idx);
                }
                *pending_pub_len = 0;
                for i in 0..*dirty_count {
                    let l = dirty_locals[i] as usize;
                    let b_idx = open_blocks[l];
                    if b_idx != NONE_IDX {
                        open_blocks[l] = NONE_IDX;
                        self.st_sched.enqueue_block((l << 5) | bucket, b_idx);
                    }
                    dirty_bits[l >> 6] = 0;
                }
                *dirty_count = 0;
            }
        };

        for s in 0..num_shards {
            if (self.geom_batch.shard_bucket_masks[s].load(Ordering::Relaxed) & bucket_bit) == 0 {
                continue;
            }
            let slice = unsafe { &(&*self.geom_batch.shard_buckets[s].get())[bucket] };
            for &em in slice {
                let local = (em.st_idx as usize) >> 5;
                let mut blk_idx = open_blocks[local];
                if blk_idx == NONE_IDX {
                    blk_idx = match self.st_sched.blocks.alloc_local(worker_id) {
                        Some(idx) => idx,
                        None => {
                            // Deadlock-proof stall recovery: publish all privately held blocks in
                            // this bucket and flush local magazines before draining super-tiles.
                            flush_held_blocks(
                                open_blocks,
                                &mut dirty_locals,
                                &mut dirty_bits,
                                &mut dirty_count,
                                &mut pending_pub,
                                &mut pending_pub_len,
                            );
                            self.st_sched.blocks.flush_local(worker_id);
                            self.alloc_bin_block_worker_slow(worker_id)
                        }
                    };
                    open_blocks[local] = blk_idx;
                    let w = local >> 6;
                    let bit = 1u64 << (local & 63);
                    if (dirty_bits[w] & bit) == 0 {
                        dirty_bits[w] |= bit;
                        dirty_locals[dirty_count] = local as u16;
                        dirty_count += 1;
                    }
                }
                let full = unsafe {
                    let blk = self.st_sched.blocks.get_mut(blk_idx);
                    let pos = blk.len as usize;
                    blk.entries[pos] = BinTriRef {
                        tri_idx: em.tri_idx,
                        state_slot,
                    };
                    blk.len = (pos + 1) as u32;
                    (pos + 1) == BIN_BLOCK_TRIS
                };
                if full {
                    open_blocks[local] = NONE_IDX;
                    pending_pub[pending_pub_len] = (em.st_idx, blk_idx);
                    pending_pub_len += 1;
                    if pending_pub_len == pending_pub.len() {
                        self.add_in_flight_work(pending_pub_len as u64);
                        for &(st_u16, b_idx) in &pending_pub[..pending_pub_len] {
                            self.st_sched.enqueue_block(st_u16 as usize, b_idx);
                        }
                        pending_pub_len = 0;
                    }
                }
            }
        }

        flush_held_blocks(
            open_blocks,
            &mut dirty_locals,
            &mut dirty_bits,
            &mut dirty_count,
            &mut pending_pub,
            &mut pending_pub_len,
        );
    }

    /// Worker entrypoint for `PipelineStage::Geometry`: safely joins the currently active 2-phase
    /// geometry + binning batch via the SeqCst Dekker `(active_helpers, active_gen)` handshake.
    pub fn execute_geom_job(&self, worker_id: usize, _job_gen: u32) {
        self.geom_batch
            .active_helpers
            .fetch_add(1, Ordering::SeqCst);
        if self.geom_batch.active_gen.load(Ordering::SeqCst) != 0 {
            self.run_geom_shards_inner(worker_id);
        }
        self.geom_batch
            .active_helpers
            .fetch_sub(1, Ordering::Release);
    }

    /// Steal and execute Phase A (VS + clip + direct `tri_pool` setup + 32-bucket pre-bin)
    /// followed by Phase B (parallel 32-way super-tile `BinBlock` packing & enqueue).
    /// Called by both worker threads AND the CP thread (guaranteeing zero deadlock).
    pub fn run_geom_shards_inner(&self, worker_id: usize) {
        let params = unsafe { &*self.geom_batch.params.get() };
        let num_shards = params.num_shards;
        let record_stats = worker_id == CP_WORKER_ID && crate::stats::enabled();
        let prof_on = crate::stats::profile_enabled();
        let t_phase_a = if record_stats || prof_on {
            Some(std::time::Instant::now())
        } else {
            None
        };
        loop {
            let shard = self.geom_batch.next_shard.fetch_add(1, Ordering::AcqRel);
            if shard >= num_shards {
                break;
            }
            self.execute_one_geom_shard(worker_id, params, shard as usize);
            self.geom_batch
                .remaining_shards
                .fetch_sub(1, Ordering::AcqRel);
        }
        if prof_on {
            if let Some(t0) = t_phase_a {
                crate::stats::PROF
                    .geom_phase_a_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }
        if params.kill_after_vs || params.kill_after_setup {
            if record_stats {
                if let Some(t0) = t_phase_a {
                    crate::stats::STATS
                        .cp_vs_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
            }
            return;
        }
        if self.tri_pool.free_count() < 2048 {
            self.tri_pool.flush_local(worker_id);
        }
        let t_wait = if prof_on {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let mut spin = 0u32;
        while self.geom_batch.remaining_shards.load(Ordering::Acquire) > 0 {
            spin = spin.wrapping_add(1);
            if spin < 256 {
                for _ in 0..8 {
                    core::hint::spin_loop();
                }
            } else if self.tri_pool.free_count() < 2048 {
                if !self.run_one_supertile(worker_id) {
                    for _ in 0..16 {
                        core::hint::spin_loop();
                    }
                    thread::yield_now();
                }
            } else {
                for _ in 0..16 {
                    core::hint::spin_loop();
                }
                thread::yield_now();
            }
        }
        if let Some(tw) = t_wait {
            crate::stats::PROF
                .geom_wait_shards_ns
                .fetch_add(tw.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        if record_stats {
            if let Some(t0) = t_phase_a {
                crate::stats::STATS
                    .cp_vs_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }
        let t_phase_b = if record_stats || prof_on {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let num_buckets = NUM_BIN_BUCKETS as u32;
        loop {
            let bucket = self
                .geom_batch
                .next_bin_bucket
                .fetch_add(1, Ordering::AcqRel);
            if bucket >= num_buckets {
                break;
            }
            self.execute_one_bin_bucket(worker_id, params, bucket as usize);
            self.geom_batch
                .remaining_bin_buckets
                .fetch_sub(1, Ordering::AcqRel);
        }
        if let Some(t0) = t_phase_b {
            let dt = t0.elapsed().as_nanos() as u64;
            if record_stats {
                crate::stats::STATS
                    .cp_bin_ns
                    .fetch_add(dt, Ordering::Relaxed);
            }
            if prof_on {
                crate::stats::PROF
                    .geom_phase_b_ns
                    .fetch_add(dt, Ordering::Relaxed);
            }
        }
    }

    pub(super) fn execute_one_geom_shard(
        &self,
        worker_id: usize,
        params: &GeomBatchParams,
        shard_id: usize,
    ) {
        let state = unsafe { self.state_ref(params.state_slot) };
        let Some(ref pipe) = state.pipeline else {
            self.geom_batch.shard_bucket_masks[shard_id].store(0, Ordering::Release);
            return;
        };

        let rel_start = (shard_id as u32).saturating_mul(params.shard_tris);
        if rel_start >= params.chunk_tri_count {
            self.geom_batch.shard_bucket_masks[shard_id].store(0, Ordering::Release);
            return;
        }
        let rel_end = (rel_start + params.shard_tris).min(params.chunk_tri_count);
        let tri_start = params.chunk_tri_base + rel_start;
        let tri_end = params.chunk_tri_base + rel_end;
        let active_varyings = params.active_varyings;
        let wave_width = state.wave_width;
        let depth_clamp = params.depth_clamp;
        let neg1_to_1 = params.viewport.negative_one_to_one;
        let buckets = unsafe { &mut *self.geom_batch.shard_buckets[shard_id].get() };
        for b in buckets.iter_mut() {
            b.clear();
        }
        let mut bucket_mask = 0u32;
        let mut stat_verts = 0u64;
        let mut stat_clip_out = 0u64;
        let mut stat_cull_empty = 0u64;
        let mut stat_surv = 0u64;

        let (flat_mask, nopersp_mask) = pipe
            .fs
            .as_ref()
            .map(|fs| (fs.flat_varying_mask, fs.nopersp_varying_mask))
            .unwrap_or((0, 0));
        // Persistent per-worker initialized clip buffer (zero per-shard memset, zero UB).
        let clip_poly_ptr: *mut ClipVertex = GEOM_CLIP_POLY.with(|cell| unsafe {
            let slot = &mut *cell.get();
            let buf = slot.get_or_insert_with(|| {
                Box::new([ClipVertex::default(); vrooom_rast::MAX_CLIP_POLY_VERTS])
            });
            buf.as_mut_ptr()
        });
        let clip_poly: &mut [ClipVertex] = unsafe {
            core::slice::from_raw_parts_mut(clip_poly_ptr, vrooom_rast::MAX_CLIP_POLY_VERTS)
        };

        GEOM_SCRATCH.with(|cell| {
            let mut opt = cell.borrow_mut();
            let scratch = opt.get_or_insert_with(|| Box::new(GeomWorkerScratch::new()));

            if params.instanced_mode {
                // Instanced parallel shard: `chunk_tri_base/count` & `shard_tris` carry instance ranges.
                let inst_start = tri_start;
                let inst_end = tri_end;
                let vpi = params.verts_per_inst as usize;
                let tpi = params.tris_per_inst as usize;
                if vpi < 3 || tpi == 0 || inst_start >= inst_end {
                    return;
                }

                let ww = (wave_width as usize).min(64);
                let max_batch = if !params.prim_restart && vpi <= ww {
                    if !pipe.vs.uses_instance_index && vpi <= ww / 2 {
                        (ww / vpi).max(1)
                    } else {
                        1
                    }
                } else {
                    0
                };

                if max_batch >= 1 {
                    // Single/multi-instance 64-lane SIMD wave batching (`vpi <= ww`): packs
                    // `max_batch` whole instances per AVX2 VS call and gathers per-vertex
                    // attributes ONCE per shard!
                    let mut base_vidxs = [0i64; 64];
                    for v in 0..vpi {
                        base_vidxs[v] =
                            read_shard_vidx(params, (params.first_elem as u64) + (v as u64));
                    }
                    for bi in 0..max_batch {
                        let off = bi * vpi;
                        for v in 0..vpi {
                            scratch.vertex_indices.0[off + v] = base_vidxs[v] as i32;
                            scratch.fetch_indices[off + v] = base_vidxs[v];
                        }
                    }
                    let mut per_vertex_ready = false;
                    let mut cur_inst = inst_start;
                    while cur_inst < inst_end {
                        let batch_insts = ((inst_end - cur_inst) as usize).min(max_batch);
                        let lanes = batch_insts * vpi;
                        gather_vertex_inputs_soa_descs_multi_inst(
                            &params.vertex_bindings,
                            &params.vertex_attrs,
                            params.vertex_attr_count,
                            &params.vbs,
                            &base_vidxs[..vpi],
                            vpi,
                            batch_insts,
                            if !per_vertex_ready {
                                max_batch
                            } else {
                                batch_insts
                            },
                            params.first_instance,
                            cur_inst,
                            !per_vertex_ready,
                            pipe.vs.input_loc_mask,
                            pipe.vs.input_int_loc_mask,
                            &mut scratch.in_attrs.0,
                        );
                        per_vertex_ready = true;
                        run_shard_vs_wave(
                            pipe,
                            state,
                            params,
                            scratch,
                            lanes,
                            params.first_instance.wrapping_add(cur_inst),
                            &mut stat_verts,
                        );

                        if !params.kill_after_vs {
                            pretransform_wave_soa(
                                &scratch.out_pos.0,
                                lanes,
                                &params.viewport,
                                depth_clamp,
                                neg1_to_1,
                                &mut scratch.pre_wave,
                            );
                            for bi in 0..batch_insts {
                                let base_l = bi * vpi;
                                for t in 0..tpi {
                                    let (l0, l1, l2) = if params.is_strip {
                                        let a = base_l + t;
                                        let b = base_l + t + 1;
                                        let c = base_l + t + 2;
                                        if (t & 1) == 0 {
                                            if params.provoking_vertex_last {
                                                (c, a, b)
                                            } else {
                                                (a, b, c)
                                            }
                                        } else if params.provoking_vertex_last {
                                            (c, b, a)
                                        } else {
                                            (a, c, b)
                                        }
                                    } else {
                                        let a = base_l + t * 3;
                                        if params.provoking_vertex_last {
                                            (a + 2, a, a + 1)
                                        } else {
                                            (a, a + 1, a + 2)
                                        }
                                    };
                                    self.emit_soa_wave_tri_shard(
                                        worker_id,
                                        params,
                                        scratch,
                                        l0,
                                        l1,
                                        l2,
                                        t as u32,
                                        flat_mask,
                                        nopersp_mask,
                                        clip_poly,
                                        buckets,
                                        &mut bucket_mask,
                                        &mut stat_clip_out,
                                        &mut stat_cull_empty,
                                        &mut stat_surv,
                                    );
                                }
                            }
                        }
                        cur_inst += batch_insts as u32;
                    }
                    return;
                }

                // General per-instance parallel path (`vpi > ww`): uses 2-vertex wave overlap
                // for strips so varying copies are completely skipped for clipped/culled tris!
                let strip_step = ww.saturating_sub(2).max(1) as u32;
                let list_step = ((ww / 3).max(1) * 3) as u32;
                for inst_off in inst_start..inst_end {
                    let instance_idx = params.first_instance.wrapping_add(inst_off);
                    let mut local_v = 0u32;
                    let total_v = params.verts_per_inst;
                    while local_v + 3 <= total_v {
                        let lanes = if params.is_strip {
                            ((total_v - local_v) as usize).min(ww)
                        } else {
                            ((total_v - local_v) as usize).min(list_step as usize)
                        };
                        for l in 0..lanes {
                            let vidx = read_shard_vidx(
                                params,
                                (params.first_elem as u64) + (local_v as u64) + (l as u64),
                            );
                            scratch.vertex_indices.0[l] = vidx as i32;
                            scratch.fetch_indices[l] = vidx;
                        }
                        gather_vertex_inputs_soa_descs(
                            &params.vertex_bindings,
                            &params.vertex_attrs,
                            params.vertex_attr_count,
                            &params.vbs,
                            &scratch.fetch_indices,
                            lanes,
                            params.first_instance,
                            inst_off,
                            pipe.vs.input_loc_mask,
                            pipe.vs.input_int_loc_mask,
                            &mut scratch.in_attrs.0,
                        );
                        run_shard_vs_wave(
                            pipe,
                            state,
                            params,
                            scratch,
                            lanes,
                            instance_idx,
                            &mut stat_verts,
                        );

                        if !params.kill_after_vs {
                            pretransform_wave_soa(
                                &scratch.out_pos.0,
                                lanes,
                                &params.viewport,
                                depth_clamp,
                                neg1_to_1,
                                &mut scratch.pre_wave,
                            );
                            let batch_tris = if params.is_strip {
                                lanes - 2
                            } else {
                                lanes / 3
                            };
                            let base_t = if params.is_strip {
                                local_v
                            } else {
                                local_v / 3
                            };
                            for ti in 0..batch_tris {
                                let t_idx = base_t + ti as u32;
                                let (l0, l1, l2) = if params.is_strip {
                                    let a = ti;
                                    let b = ti + 1;
                                    let c = ti + 2;
                                    if (t_idx & 1) == 0 {
                                        if params.provoking_vertex_last {
                                            (c, a, b)
                                        } else {
                                            (a, b, c)
                                        }
                                    } else if params.provoking_vertex_last {
                                        (c, b, a)
                                    } else {
                                        (a, c, b)
                                    }
                                } else {
                                    let b = ti * 3;
                                    if params.provoking_vertex_last {
                                        (b + 2, b, b + 1)
                                    } else {
                                        (b, b + 1, b + 2)
                                    }
                                };
                                self.emit_soa_wave_tri_shard(
                                    worker_id,
                                    params,
                                    scratch,
                                    l0,
                                    l1,
                                    l2,
                                    t_idx,
                                    flat_mask,
                                    nopersp_mask,
                                    clip_poly,
                                    buckets,
                                    &mut bucket_mask,
                                    &mut stat_clip_out,
                                    &mut stat_cull_empty,
                                    &mut stat_surv,
                                );
                            }
                        }
                        if params.is_strip {
                            if lanes < ww {
                                break;
                            }
                            local_v += strip_step;
                        } else {
                            local_v += lanes as u32;
                        }
                    }
                }
                return;
            }

            if params.indexed && !params.is_strip {
                // Indexed TRIANGLE_LIST with per-worker 2048-entry PostTransformCache!
                let inst_gen = scratch.begin_shard_cache();
                let mut elem_cursor = (params.first_elem as u64) + (tri_start as u64) * 3;
                let elem_limit = (params.first_elem as u64) + (tri_end as u64) * 3;
                let mut cur_prim_id = tri_start;
                let max_misses = (wave_width as usize).min(64);
                let mut chunk_tris = [(0u16, 0u16, 0u16, 0u32); 256];
                let mut miss_slots = [0u16; 64];

                while elem_cursor + 3 <= elem_limit {
                    let cur_pin = scratch.next_pin();
                    let mut chunk_tri_count = 0usize;
                    let mut miss_count = 0usize;

                    while elem_cursor + 3 <= elem_limit && chunk_tri_count < 256 {
                        let (r0, rst0) = read_shard_index_raw(params, elem_cursor);
                        let (r1, rst1) = read_shard_index_raw(params, elem_cursor + 1);
                        let (r2, rst2) = read_shard_index_raw(params, elem_cursor + 2);
                        if rst0 || rst1 || rst2 {
                            elem_cursor += 3;
                            cur_prim_id = cur_prim_id.wrapping_add(1);
                            continue;
                        }
                        let v0 = (r0 as i64) + (params.base_vertex as i64);
                        let v1 = (r1 as i64) + (params.base_vertex as i64);
                        let v2 = (r2 as i64) + (params.base_vertex as i64);
                        let s0 = (v0 as usize) & GEOM_CACHE_MASK;
                        let s1 = (v1 as usize) & GEOM_CACHE_MASK;
                        let s2 = (v2 as usize) & GEOM_CACHE_MASK;

                        if (s0 == s1 && v0 != v1)
                            || (s0 == s2 && v0 != v2)
                            || (s1 == s2 && v1 != v2)
                        {
                            // Rare hash collision inside one triangle: fall back to direct 3-vert VS.
                            if chunk_tri_count > 0 {
                                break;
                            }
                            scratch.vertex_indices.0[0] = v0 as i32;
                            scratch.vertex_indices.0[1] = v1 as i32;
                            scratch.vertex_indices.0[2] = v2 as i32;
                            scratch.fetch_indices[0] = v0;
                            scratch.fetch_indices[1] = v1;
                            scratch.fetch_indices[2] = v2;
                            gather_vertex_inputs_soa_descs(
                                &params.vertex_bindings,
                                &params.vertex_attrs,
                                params.vertex_attr_count,
                                &params.vbs,
                                &scratch.fetch_indices,
                                3,
                                params.first_instance,
                                params.inst_offset,
                                pipe.vs.input_loc_mask,
                                pipe.vs.input_int_loc_mask,
                                &mut scratch.in_attrs.0,
                            );
                            run_shard_vs_wave(
                                pipe,
                                state,
                                params,
                                scratch,
                                3,
                                params.first_instance.wrapping_add(params.inst_offset),
                                &mut stat_verts,
                            );
                            let pid = cur_prim_id;
                            cur_prim_id = cur_prim_id.wrapping_add(1);
                            elem_cursor += 3;
                            if params.kill_after_vs {
                                continue;
                            }
                            let mut cvs = [ClipVertex::default(); 3];
                            for k in 0..3 {
                                cvs[k].pos = [
                                    scratch.out_pos.0[k],
                                    scratch.out_pos.0[64 + k],
                                    scratch.out_pos.0[128 + k],
                                    scratch.out_pos.0[192 + k],
                                ];
                                for c in 0..active_varyings {
                                    cvs[k].varyings[c] = scratch.out_attrs.0[c * 64 + k];
                                }
                            }
                            let (a, b, c_idx) = if params.provoking_vertex_last {
                                (2, 0, 1)
                            } else {
                                (0, 1, 2)
                            };
                            self.clip_and_bin_shard_tri(
                                worker_id,
                                params,
                                &cvs[a],
                                &cvs[b],
                                &cvs[c_idx],
                                pid,
                                flat_mask,
                                nopersp_mask,
                                clip_poly,
                                buckets,
                                &mut bucket_mask,
                                &mut stat_clip_out,
                                &mut stat_cull_empty,
                                &mut stat_surv,
                            );
                            continue;
                        }

                        let tri_verts = [(v0, s0), (v1, s1), (v2, s2)];
                        let mut needed = 0usize;
                        let mut conflict = false;
                        for (idx_k, &(vk, sk)) in tri_verts.iter().enumerate() {
                            if (0..idx_k).any(|j| tri_verts[j].0 == vk) {
                                continue;
                            }
                            if scratch.vc_tag_gen[sk] == inst_gen && scratch.vc_tag_vidx[sk] == vk {
                                continue;
                            }
                            if scratch.vc_pin_gen[sk] == cur_pin {
                                conflict = true;
                                break;
                            }
                            needed += 1;
                        }
                        if conflict || miss_count + needed > max_misses {
                            break;
                        }
                        for &(vk, sk) in &tri_verts {
                            if scratch.vc_tag_gen[sk] == inst_gen && scratch.vc_tag_vidx[sk] == vk {
                                scratch.vc_pin_gen[sk] = cur_pin;
                            } else {
                                scratch.vc_tag_gen[sk] = inst_gen;
                                scratch.vc_tag_vidx[sk] = vk;
                                scratch.vc_pin_gen[sk] = cur_pin;
                                scratch.vertex_indices.0[miss_count] = vk as i32;
                                scratch.fetch_indices[miss_count] = vk;
                                miss_slots[miss_count] = sk as u16;
                                miss_count += 1;
                            }
                        }
                        chunk_tris[chunk_tri_count] = if params.provoking_vertex_last {
                            (s2 as u16, s0 as u16, s1 as u16, cur_prim_id)
                        } else {
                            (s0 as u16, s1 as u16, s2 as u16, cur_prim_id)
                        };
                        chunk_tri_count += 1;
                        cur_prim_id = cur_prim_id.wrapping_add(1);
                        elem_cursor += 3;
                    }

                    if miss_count > 0 {
                        gather_vertex_inputs_soa_descs(
                            &params.vertex_bindings,
                            &params.vertex_attrs,
                            params.vertex_attr_count,
                            &params.vbs,
                            &scratch.fetch_indices,
                            miss_count,
                            params.first_instance,
                            params.inst_offset,
                            pipe.vs.input_loc_mask,
                            pipe.vs.input_int_loc_mask,
                            &mut scratch.in_attrs.0,
                        );
                        run_shard_vs_wave(
                            pipe,
                            state,
                            params,
                            scratch,
                            miss_count,
                            params.first_instance.wrapping_add(params.inst_offset),
                            &mut stat_verts,
                        );
                        for l in 0..miss_count {
                            let s = miss_slots[l] as usize;
                            let p = [
                                scratch.out_pos.0[l],
                                scratch.out_pos.0[64 + l],
                                scratch.out_pos.0[128 + l],
                                scratch.out_pos.0[192 + l],
                            ];
                            scratch.vc_pos[s] = p;
                            scratch.vc_outcode[s] = clip_outcode_opts(p, depth_clamp, neg1_to_1);
                            let dst_v = &mut scratch.vc_varyings[s];
                            for c in 0..active_varyings {
                                dst_v[c] = scratch.out_attrs.0[c * 64 + l];
                            }
                        }
                    }

                    if params.kill_after_vs {
                        continue;
                    }

                    for ti in 0..chunk_tri_count {
                        let (s0_u, s1_u, s2_u, pid) = chunk_tris[ti];
                        let (s0, s1, s2) = (s0_u as usize, s1_u as usize, s2_u as usize);
                        let oc0 = scratch.vc_outcode[s0];
                        let oc1 = scratch.vc_outcode[s1];
                        let oc2 = scratch.vc_outcode[s2];
                        if (oc0 & oc1 & oc2) != 0 {
                            stat_clip_out += 1;
                            continue;
                        }
                        let p0 = scratch.vc_pos[s0];
                        let p1 = scratch.vc_pos[s1];
                        let p2 = scratch.vc_pos[s2];
                        if (oc0 | oc1 | oc2) == 0 {
                            let Some(pre) = precheck_triangle(
                                p0,
                                p1,
                                p2,
                                &params.viewport,
                                params.clip_rect,
                                params.cull_mode,
                                params.front_face,
                            ) else {
                                stat_cull_empty += 1;
                                continue;
                            };
                            let rast_opts = shard_rast_opts(params, pid);
                            let tri_idx = self.alloc_tri_slot_worker(worker_id);
                            unsafe {
                                self.tri_pool.get_mut(tri_idx).fill_from_prechecked(
                                    &pre,
                                    &scratch.vc_varyings[s0][..active_varyings],
                                    &scratch.vc_varyings[s1][..active_varyings],
                                    &scratch.vc_varyings[s2][..active_varyings],
                                    &params.viewport,
                                    &rast_opts,
                                );
                            }
                            self.emit_tri_to_shard_buckets(
                                worker_id,
                                tri_idx,
                                params.clip_rect,
                                params.kill_after_setup,
                                buckets,
                                &mut bucket_mask,
                            );
                            stat_surv += 1;
                        } else {
                            let mut c0 = ClipVertex {
                                pos: p0,
                                ..ClipVertex::default()
                            };
                            let mut c1 = ClipVertex {
                                pos: p1,
                                ..ClipVertex::default()
                            };
                            let mut c2 = ClipVertex {
                                pos: p2,
                                ..ClipVertex::default()
                            };
                            c0.varyings[..active_varyings]
                                .copy_from_slice(&scratch.vc_varyings[s0][..active_varyings]);
                            c1.varyings[..active_varyings]
                                .copy_from_slice(&scratch.vc_varyings[s1][..active_varyings]);
                            c2.varyings[..active_varyings]
                                .copy_from_slice(&scratch.vc_varyings[s2][..active_varyings]);
                            self.clip_and_bin_shard_tri(
                                worker_id,
                                params,
                                &c0,
                                &c1,
                                &c2,
                                pid,
                                flat_mask,
                                nopersp_mask,
                                clip_poly,
                                buckets,
                                &mut bucket_mask,
                                &mut stat_clip_out,
                                &mut stat_cull_empty,
                                &mut stat_surv,
                            );
                        }
                    }
                }
            } else if params.is_strip {
                // Non-indexed or indexed (no prim-restart) TRIANGLE_STRIP shard:
                // elements [first_elem + tri_start .. first_elem + tri_end + 2)
                // Uses 2-vertex wave overlap + AVX2 `pretransform_wave_soa` + zero-copy SOA setup!
                let v_start = (params.first_elem as u64) + (tri_start as u64);
                let v_total = (tri_end - tri_start) + 2;
                let max_lanes = (wave_width as usize).min(64);
                let strip_step = max_lanes.saturating_sub(2).max(1) as u32;
                let mut local_v = 0u32;

                while local_v + 3 <= v_total {
                    let lanes = ((v_total - local_v) as usize).min(max_lanes);
                    for l in 0..lanes {
                        let vidx = read_shard_vidx(params, v_start + (local_v as u64) + (l as u64));
                        scratch.vertex_indices.0[l] = vidx as i32;
                        scratch.fetch_indices[l] = vidx;
                    }
                    gather_vertex_inputs_soa_descs(
                        &params.vertex_bindings,
                        &params.vertex_attrs,
                        params.vertex_attr_count,
                        &params.vbs,
                        &scratch.fetch_indices,
                        lanes,
                        params.first_instance,
                        params.inst_offset,
                        pipe.vs.input_loc_mask,
                        pipe.vs.input_int_loc_mask,
                        &mut scratch.in_attrs.0,
                    );
                    run_shard_vs_wave(
                        pipe,
                        state,
                        params,
                        scratch,
                        lanes,
                        params.first_instance.wrapping_add(params.inst_offset),
                        &mut stat_verts,
                    );

                    if !params.kill_after_vs {
                        pretransform_wave_soa(
                            &scratch.out_pos.0,
                            lanes,
                            &params.viewport,
                            depth_clamp,
                            neg1_to_1,
                            &mut scratch.pre_wave,
                        );
                        let batch_tris = lanes - 2;
                        for ti in 0..batch_tris {
                            let k_global = tri_start + local_v + ti as u32;
                            let a = ti;
                            let b = ti + 1;
                            let c = ti + 2;
                            let (l0, l1, l2) = if (k_global & 1) == 0 {
                                if params.provoking_vertex_last {
                                    (c, a, b)
                                } else {
                                    (a, b, c)
                                }
                            } else if params.provoking_vertex_last {
                                (c, b, a)
                            } else {
                                (a, c, b)
                            };
                            self.emit_soa_wave_tri_shard(
                                worker_id,
                                params,
                                scratch,
                                l0,
                                l1,
                                l2,
                                k_global,
                                flat_mask,
                                nopersp_mask,
                                clip_poly,
                                buckets,
                                &mut bucket_mask,
                                &mut stat_clip_out,
                                &mut stat_cull_empty,
                                &mut stat_surv,
                            );
                        }
                    }
                    if lanes < max_lanes {
                        break;
                    }
                    local_v += strip_step;
                }
            } else {
                // Non-indexed TRIANGLE_LIST shard: triangles [tri_start .. tri_end) in waves of <= 21 tris (63 verts)
                let max_tris_per_wave = ((wave_width as usize).min(64) / 3).max(1);
                let mut cur_t = tri_start;
                while cur_t < tri_end {
                    let batch_tris = ((tri_end - cur_t) as usize).min(max_tris_per_wave);
                    let lanes = batch_tris * 3;
                    let base_v = (params.first_elem as u64) + (cur_t as u64) * 3;
                    for l in 0..lanes {
                        let vidx = (base_v + (l as u64)) as i64;
                        scratch.vertex_indices.0[l] = vidx as i32;
                        scratch.fetch_indices[l] = vidx;
                    }
                    gather_vertex_inputs_soa_descs(
                        &params.vertex_bindings,
                        &params.vertex_attrs,
                        params.vertex_attr_count,
                        &params.vbs,
                        &scratch.fetch_indices,
                        lanes,
                        params.first_instance,
                        params.inst_offset,
                        pipe.vs.input_loc_mask,
                        pipe.vs.input_int_loc_mask,
                        &mut scratch.in_attrs.0,
                    );
                    run_shard_vs_wave(
                        pipe,
                        state,
                        params,
                        scratch,
                        lanes,
                        params.first_instance.wrapping_add(params.inst_offset),
                        &mut stat_verts,
                    );

                    if params.kill_after_vs {
                        cur_t += batch_tris as u32;
                        continue;
                    }

                    pretransform_wave_soa(
                        &scratch.out_pos.0,
                        lanes,
                        &params.viewport,
                        depth_clamp,
                        neg1_to_1,
                        &mut scratch.pre_wave,
                    );
                    for ti in 0..batch_tris {
                        let b = ti * 3;
                        let (l0, l1, l2) = if params.provoking_vertex_last {
                            (b + 2, b, b + 1)
                        } else {
                            (b, b + 1, b + 2)
                        };
                        self.emit_soa_wave_tri_shard(
                            worker_id,
                            params,
                            scratch,
                            l0,
                            l1,
                            l2,
                            cur_t + ti as u32,
                            flat_mask,
                            nopersp_mask,
                            clip_poly,
                            buckets,
                            &mut bucket_mask,
                            &mut stat_clip_out,
                            &mut stat_cull_empty,
                            &mut stat_surv,
                        );
                    }
                    cur_t += batch_tris as u32;
                }
            }
        });

        unsafe {
            *self.geom_batch.stats[shard_id].get() =
                [stat_verts, stat_clip_out, stat_cull_empty, stat_surv];
        }
        self.geom_batch.shard_bucket_masks[shard_id].store(bucket_mask, Ordering::Release);
    }
}
